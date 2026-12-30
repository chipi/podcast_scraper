"""Pluggable storage backend for the raw-audio archive (#1199).

The #947 audio cache persists raw episode audio so reprocessing reuses it
instead of re-fetching from the (mutating / expiring) live feed. This module
lets that archive live on the **local filesystem** (default) or on **remote
object storage** (rclone-backed: a Hetzner Storage Box over SFTP, or any
S3-compatible / rclone remote), selected by ``audio_storage_backend``.

A backend is keyed by a POSIX ``rel_key`` — the sharded GUID path the audio
cache computes, e.g. ``sha256/aa/bb/<digest>.mp3`` — and does three things:

* ``exists(rel_key)`` — is the object present (non-empty)?
* ``upload(src_path, rel_key)`` — put a local file at the key (dedupe by
  existence); returns success.
* ``download(rel_key, dest_path)`` — fetch the object to a local file.

Everything above the backend (GUID hashing, extension probing, call-site
wiring) is transport-agnostic and lives in :mod:`audio_cache`.

Failure contract (the Deepgram lesson, #1195): a **misconfigured** remote fails
loud at construction — a missing rclone binary or an empty remote name raises
``StorageBackendError`` rather than silently falling through to "no archive".
An **individual** upload/download failure is logged at ERROR (visible, never
silent) but is best-effort per episode, so one transient rclone hiccup cannot
break ingestion.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from podcast_scraper.utils.corpus_walk import corpus_rglob
from podcast_scraper.utils.reason_text import cap_reason

logger = logging.getLogger(__name__)

# Default per-operation timeout for a single rclone invocation (seconds). A
# single-object copy of a ~50 MB episode is well under this; the ceiling guards
# against a hung network mount stalling the pipeline.
DEFAULT_RCLONE_TIMEOUT_S = 300
# One recursive listing of the whole archive: prod held 3,981 objects on 2026-12-29.
LIST_TIMEOUT_S = 1800

# Uploads (batch 4 item 216). Prod's 390 December uploads: a median of 4.2 s, and
# 2.47 GB and 2.92 GB files in 105.6 s and 57.1 s; the 10 that timed out were 11-126 MB, all in
# one night-time window (00:36-02:38Z). They were stalls, not large files, so rclone's own idle
# timeout ends a transfer that moves no data for this long, and the wall timeout is a backstop.
UPLOAD_IDLE_TIMEOUT_S = 60
# The wall timeout: the file's size at 5 Mbit/s, a rate far below every measured upload, with the
# old flat 300 s as its floor. The cap bounds what one episode can hold the pipeline for; the two
# largest December files finished in under 2% of it.
UPLOAD_MIN_BYTES_PER_S = 625_000
UPLOAD_TIMEOUT_FLOOR_S = DEFAULT_RCLONE_TIMEOUT_S
UPLOAD_TIMEOUT_CAP_S = 7200
# Stalls cluster in a window, so the waits between attempts are long enough to leave it.
UPLOAD_ATTEMPTS = 3
UPLOAD_BACKOFF_S = (60, 300)


def upload_timeout_s(size_bytes: int) -> int:
    """The wall timeout for uploading ``size_bytes``: see ``UPLOAD_MIN_BYTES_PER_S``."""
    scaled = -(-max(0, int(size_bytes)) // UPLOAD_MIN_BYTES_PER_S)
    return min(UPLOAD_TIMEOUT_CAP_S, max(UPLOAD_TIMEOUT_FLOOR_S, scaled))


#: What rclone prints when the remote named has no section in its config (v1.75.2): a
#: configuration error no retry can fix.
_NO_CONFIG_SECTION = "didn't find section in config file"


class StorageBackendError(RuntimeError):
    """A storage backend is misconfigured or unusable — raised loud, never swallowed."""


class _RemoteNotConfigured(StorageBackendError):
    """rclone has no config section for the remote: an upload stops at once, with no retry."""


@dataclass(frozen=True)
class ColdStat:
    """What a backend reports of one stored object: its bytes and its modification time as the
    backend prints it (RFC 3339 for rclone, ``""`` when it does not say)."""

    size: int
    modtime: str


@dataclass(frozen=True)
class Replaced:
    """What a replace wrote: the sha256 of the bytes now at the key, and the swap key that held
    the old object while it ran ("" when the key held nothing). The swap key is deleted when the
    replace succeeds, so it names no copy to restore from."""

    sha256: str
    swap_key: str


def file_sha256(path: str) -> str:
    """sha256 hex digest of the file at ``path``, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StorageBackend(ABC):
    """Key-addressed blob store for the raw-audio archive."""

    @abstractmethod
    def exists(self, rel_key: str) -> bool:
        """True if a non-empty object is stored at ``rel_key``."""

    @abstractmethod
    def upload(self, src_path: str, rel_key: str) -> bool:
        """Store ``src_path`` at ``rel_key`` (dedupe by existence). Return success."""

    @abstractmethod
    def download(self, rel_key: str, dest_path: str) -> bool:
        """Fetch the object at ``rel_key`` into ``dest_path``. Return success."""

    def size(self, rel_key: str) -> Optional[int]:
        """Bytes stored at ``rel_key``, or None if absent / unknowable (#1787 evict guard).

        The default is None (unknown) so a backend that can't cheaply stat is never *assumed*
        to match a local file — callers that delete on a size match must treat None as "cannot
        confirm" and keep the file. Local + rclone override with a real stat.
        """
        return None

    def list_sizes(self, prefix: str) -> Optional[Dict[str, int]]:
        """Every non-empty object under ``prefix``, key to size, from one listing; None when the
        backend cannot list. A caller that gets None probes each key instead."""
        return None

    def stat(self, rel_key: str) -> Optional[ColdStat]:
        """Size and modification time of the object at ``rel_key``, or None if absent or
        unknowable. Used for the receipt of a replace, which records what it overwrote."""
        return None

    def sha256_of(self, rel_key: str, scratch_dir: Optional[str] = None) -> Optional[str]:
        """sha256 of the stored object, or None when it cannot be read. The default downloads the
        object into a temporary directory under ``scratch_dir`` (the system temp dir when None),
        hashes it and deletes it; a backend that can say it cheaper overrides this."""
        if scratch_dir:
            os.makedirs(scratch_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ps-cold-hash-", dir=scratch_dir) as scratch:
            dest = os.path.join(scratch, "object")
            if not self.download(rel_key, dest):
                return None
            return file_sha256(dest)

    def replace(self, src_path: str, rel_key: str) -> Optional[Replaced]:
        """Overwrite the object at ``rel_key`` with ``src_path``, and return the sha256 of the
        bytes now stored with the backup key used, or None when nothing was written.

        Unlike ``upload`` this does NOT dedupe on existence: it is the only operation that
        changes an object already in the archive. An implementation writes to a temporary key and
        checks the stored size and content hash against the local file; copies the old object to a
        backup key; moves the temporary onto the key and checks it there; and only then deletes
        the backup. Any failure after the backup restores the old object. A backend that cannot do
        that raises ``StorageBackendError`` rather than writing less safely."""
        raise StorageBackendError(f"{type(self).__name__} cannot replace a stored object")

    def describe(self) -> str:
        """Short human label for logs."""
        return type(self).__name__


class LocalStorageBackend(StorageBackend):
    """Filesystem backend — the historical #947 behaviour, ``rel_key`` under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def describe(self) -> str:
        """Human label, e.g. ``local:/path/to/archive``."""
        return f"local:{self.root}"

    def _path(self, rel_key: str) -> Path:
        return self.root / rel_key

    def exists(self, rel_key: str) -> bool:
        """True if a non-empty file is stored at ``rel_key`` under the root."""
        p = self._path(rel_key)
        try:
            return p.is_file() and p.stat().st_size > 0
        except OSError:
            return False

    def upload(self, src_path: str, rel_key: str) -> bool:
        """Atomic-copy ``src_path`` to ``rel_key`` (dedupe by existence). Return success."""
        if not src_path or not os.path.isfile(src_path):
            return False
        try:
            if os.path.getsize(src_path) <= 0:
                return False
        except OSError:
            return False
        dest = self._path(rel_key)
        try:
            if dest.is_file() and dest.stat().st_size > 0:
                return True  # already archived (dedupe)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Stage to a sibling ``.tmp`` then atomic-rename so a partial or
            # racing write never leaves a torn archive file.
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            try:
                shutil.copy2(src_path, tmp)
                os.replace(tmp, dest)
            finally:
                # Don't leak a .tmp sibling on a mid-copy failure (review low/tmp-leak).
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
            return True
        except OSError as exc:
            logger.error("audio archive (local): failed to store %s -> %s: %s", src_path, dest, exc)
            return False

    def download(self, rel_key: str, dest_path: str) -> bool:
        """Copy the file at ``rel_key`` into ``dest_path``. Return success."""
        src = self._path(rel_key)
        try:
            if not (src.is_file() and src.stat().st_size > 0):
                return False
            os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
            shutil.copy2(src, dest_path)
            return True
        except OSError as exc:
            logger.error("audio archive (local): failed to fetch %s -> %s: %s", src, dest_path, exc)
            return False

    def size(self, rel_key: str) -> Optional[int]:
        """Bytes at ``rel_key`` under the root, or None if absent."""
        p = self._path(rel_key)
        try:
            if p.is_file():
                n = p.stat().st_size
                return n if n > 0 else None
        except OSError:
            return None
        return None

    def list_sizes(self, prefix: str) -> Optional[Dict[str, int]]:
        """Every non-empty file under ``prefix``, by its key relative to the root."""
        top = self._path(prefix)
        if not top.exists():
            return None
        sizes: Dict[str, int] = {}
        try:
            for path in corpus_rglob(top, "*"):
                if path.is_file():
                    n = path.stat().st_size
                    if n > 0:
                        sizes[path.relative_to(self.root).as_posix()] = n
        except OSError as exc:
            logger.warning("audio archive (local): listing %s failed: %s", top, exc)
            return None
        return sizes

    def stat(self, rel_key: str) -> Optional[ColdStat]:
        """Size and mtime (UTC, RFC 3339) of the file at ``rel_key``, or None if absent."""
        p = self._path(rel_key)
        try:
            if p.is_file() and p.stat().st_size > 0:
                st = p.stat()
                when = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
                return ColdStat(st.st_size, when.isoformat().replace("+00:00", "Z"))
        except OSError:
            return None
        return None

    def sha256_of(self, rel_key: str, scratch_dir: Optional[str] = None) -> Optional[str]:
        """sha256 of the file at ``rel_key``, or None if absent or unreadable. Hashed in place."""
        if self.stat(rel_key) is None:
            return None
        try:
            return file_sha256(str(self._path(rel_key)))
        except OSError:
            return None

    def replace(self, src_path: str, rel_key: str) -> Optional[Replaced]:
        """Copy ``src_path`` to a sibling temporary and check its size and sha256 against the
        source; copy the old file to a backup sibling; rename the temporary over ``rel_key`` and
        check the file there; delete the backup. A failure after the backup renames it back over
        the key and removes the temporary, so the old bytes are the result; a restore that fails
        raises ``StorageBackendError`` naming both files."""
        if not src_path or not os.path.isfile(src_path):
            return None
        dest = self._path(rel_key)
        if self.size(rel_key) is None:
            logger.error("audio archive (local): refusing to replace %s: it holds nothing", dest)
            return None
        stem = uuid.uuid4().hex[:8]
        tmp = dest.with_name(f"{dest.name}.{stem}.upload")
        backup = dest.with_name(f"{dest.name}.{stem}.backup")
        backed_up = False
        keep = False  # a failed restore leaves both files for the operator
        try:
            size = os.path.getsize(src_path)
            if size <= 0:
                return None
            want = file_sha256(src_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, tmp)
            if tmp.stat().st_size != size or file_sha256(str(tmp)) != want:
                logger.error("audio archive (local): replace of %s did not verify; kept old", dest)
                return None
            if dest.is_file():
                shutil.copyfile(dest, backup)
                backed_up = True
            try:
                os.replace(tmp, dest)
                if dest.stat().st_size != size or file_sha256(str(dest)) != want:
                    raise OSError("the file at the key is not the one written")
            except OSError as exc:
                logger.error("audio archive (local): replace of %s failed: %s", dest, exc)
                if backed_up:
                    try:
                        os.replace(backup, dest)
                    except OSError as restore_exc:
                        keep = True
                        raise StorageBackendError(
                            f"replace of {dest} failed ({exc}) and the old file could not be "
                            f"restored ({restore_exc}); the new bytes are at {tmp}, the old at "
                            f"{backup}"
                        ) from restore_exc
                    backed_up = False
                else:
                    dest.unlink(missing_ok=True)
                return None
            return Replaced(want, backup.name if backed_up else "")
        except OSError as exc:
            logger.error("audio archive (local): failed to replace %s: %s", dest, exc)
            return None
        finally:
            if not keep:
                tmp.unlink(missing_ok=True)
                backup.unlink(missing_ok=True)


# A command runner is injectable so tests can drive rclone deterministically
# without the binary (and CI never touches a real remote). Signature mirrors the
# subset of ``subprocess.run`` we use.
RcloneRunner = Callable[[Sequence[str], int], "subprocess.CompletedProcess"]


def _default_runner(args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
    return subprocess.run(  # noqa: S603 - args are built from config, never shell-interpolated
        list(args),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class RcloneStorageBackend(StorageBackend):
    """Remote backend that shells out to ``rclone``.

    Works against any configured rclone remote — a Hetzner Storage Box (SFTP) or
    an S3 / object-storage bucket — so the transport is chosen in ``rclone
    config`` on the host, not in application code, and no cloud SDK is a Python
    dependency. Credentials live in the rclone config, never in our config.
    """

    def __init__(
        self,
        remote: str,
        base_path: str = "",
        rclone_bin: str = "rclone",
        *,
        timeout_s: int = DEFAULT_RCLONE_TIMEOUT_S,
        extra_args: Optional[Sequence[str]] = None,
        runner: Optional[RcloneRunner] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not remote or not str(remote).strip():
            raise StorageBackendError(
                "audio_storage_backend='remote' requires audio_remote_rclone_remote "
                "(the rclone remote name); none was configured."
            )
        self.remote = str(remote).strip().rstrip(":")
        # Trailing slashes are noise; a LEADING one is meaning (#1802).
        #
        # This used to be `.strip("/")`, which removes both — turning an absolute path into a
        # relative one. That is right for a remote whose paths are root-relative (SFTP, S3), and
        # wrong for an rclone remote of `type=local`, which has no configurable root: there,
        # `remote:/abs/path` IS how you address an absolute location, and stripping the slash
        # silently re-points writes at the process CWD.
        #
        # It was not hypothetical. `tests/integration/archive/test_pipeline_offload_evict_e2e.py`
        # passes an absolute pytest `tmp_path` as `base_path` against a `type=local` remote —
        # a legitimate use — so every run wrote cold-store objects into the repo working tree,
        # reconstructing the tmp path as directories under the repo root. 2.7 MB of them reached
        # git before anyone noticed.
        #
        # Safe to change: no configuration uses an absolute base_path. `cloud_balanced.yaml` sets
        # `audio_remote_base_path: ""` (the storage-box jail root IS the archive dir) and the
        # field default is the relative `podcast-audio-archive`, so for every real remote the
        # behaviour is byte-identical.
        self.base_path = str(base_path or "").strip().rstrip("/")
        self.rclone_bin = rclone_bin or "rclone"
        self.timeout_s = int(timeout_s)
        self.extra_args: List[str] = list(extra_args or [])
        self._run = runner or _default_runner
        self._sleep = sleep
        self._clock = clock
        # Fail loud on a missing binary — never silently degrade to "no archive".
        # Skipped when a runner is injected (tests supply their own rclone).
        if runner is None and shutil.which(self.rclone_bin) is None:
            raise StorageBackendError(
                f"audio_storage_backend='remote' needs the '{self.rclone_bin}' binary on PATH; "
                "it was not found. Install rclone in the pipeline image / host."
            )

    def describe(self) -> str:
        """Human label, e.g. ``rclone:remote:base/path``."""
        return f"rclone:{self.remote}:{self.base_path}"

    def _target(self, rel_key: str) -> str:
        key = str(rel_key).strip().lstrip("/")
        path = f"{self.base_path}/{key}" if self.base_path else key
        return f"{self.remote}:{path}"

    def _rclone(self, *args: str, timeout: Optional[int] = None) -> "subprocess.CompletedProcess":
        cmd = [self.rclone_bin, *args, *self.extra_args]
        return self._run(cmd, timeout or self.timeout_s)

    def _lsjson_size(self, rel_key: str) -> Optional[int]:
        """Positive byte size of the object at ``rel_key`` via ``rclone lsjson``, else None.

        Shared by exists() + size(): any transport failure / non-zero rc / unparsable JSON
        returns None ("cannot confirm present"), so every failure falls to the SAFE direction
        (cache miss for reads, keep-the-file for the evict guard).
        """
        target = self._target(rel_key)
        try:
            proc = self._rclone("lsjson", "--no-modtime", "--files-only", target)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.error("audio archive (rclone): lsjson timed out/failed for %s: %s", target, exc)
            return None
        if proc.returncode != 0:
            # rclone exits non-zero when the object's parent doesn't exist — a normal cache miss.
            return None
        try:
            entries = json.loads(proc.stdout or "[]")
        except (ValueError, TypeError):
            return None
        for e in entries:
            if e.get("IsDir", False):
                continue
            n = e.get("Size", 0)
            if isinstance(n, int) and n > 0:
                return n
        return None

    def exists(self, rel_key: str) -> bool:
        """True if ``rclone lsjson`` reports a non-empty object at ``rel_key``."""
        return self._lsjson_size(rel_key) is not None

    def list_sizes(self, prefix: str) -> Optional[Dict[str, int]]:
        """One ``rclone lsjson -R`` of ``prefix``: key to size for each non-empty object. Any
        failure (timeout, non-zero exit, unparsable JSON) is None, so the caller probes per key:
        a remote whose prefix does not exist yet is also None, never an empty archive."""
        target = self._target(prefix)
        try:
            proc = self._rclone(
                "lsjson",
                "-R",
                "--no-modtime",
                "--files-only",
                target,
                timeout=max(self.timeout_s, LIST_TIMEOUT_S),
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("audio archive (rclone): listing %s failed: %s", target, exc)
            return None
        if proc.returncode != 0:
            logger.warning(
                "audio archive (rclone): listing %s exited %s: %s",
                target,
                proc.returncode,
                cap_reason(str(proc.stderr or ""), 200),
            )
            return None
        try:
            entries = json.loads(proc.stdout or "[]")
        except (ValueError, TypeError):
            return None
        if not isinstance(entries, list):
            return None
        base = str(prefix).strip().strip("/")
        sizes: Dict[str, int] = {}
        for e in entries:
            if not isinstance(e, dict) or e.get("IsDir", False):
                continue
            n, rel = e.get("Size", 0), e.get("Path")
            if isinstance(n, int) and n > 0 and isinstance(rel, str) and rel:
                sizes[f"{base}/{rel}" if base else rel] = n
        return sizes

    def size(self, rel_key: str) -> Optional[int]:
        """Positive byte size of the object at ``rel_key``, or None if absent/unknowable."""
        return self._lsjson_size(rel_key)

    def _lsjson_entry(self, rel_key: str, *flags: str) -> Optional[dict]:
        """The one non-empty file entry ``rclone lsjson`` lists at ``rel_key``, else None."""
        target = self._target(rel_key)
        try:
            proc = self._rclone("lsjson", "--files-only", *flags, target)
            entries = json.loads(proc.stdout or "[]") if proc.returncode == 0 else None
        except (subprocess.TimeoutExpired, OSError, ValueError, TypeError):
            return None
        for e in entries if isinstance(entries, list) else []:
            if isinstance(e, dict) and not e.get("IsDir", False):
                n = e.get("Size", 0)
                if isinstance(n, int) and n > 0:
                    return e
        return None

    def stat(self, rel_key: str) -> Optional[ColdStat]:
        """Size and modification time of the object at ``rel_key``, or None if absent."""
        entry = self._lsjson_entry(rel_key)
        if entry is None:
            return None
        return ColdStat(int(entry["Size"]), str(entry.get("ModTime", "")))

    def sha256_of(self, rel_key: str, scratch_dir: Optional[str] = None) -> Optional[str]:
        """sha256 of the stored object: the hash the remote reports when it has one, else the
        hash of the object downloaded (SFTP reports none unless the server runs ``sha256sum``).
        None when it cannot be read."""
        entry = self._lsjson_entry(rel_key, "--hash", "--hash-type", "sha256", "--no-modtime")
        if entry is None:
            return None
        reported = str((entry.get("Hashes") or {}).get("sha256") or "").strip().lower()
        if reported:
            return reported
        return super().sha256_of(rel_key, scratch_dir)

    def replace(self, src_path: str, rel_key: str) -> Optional[Replaced]:
        """Overwrite the object at ``rel_key`` with ``src_path`` without dedupe, keeping the old
        object until the new one is verified at the key (``_replace_attempt`` has the order).
        Return the stored sha256 and the backup key used, or None when every attempt failed, with
        the old object in place and the temporary and backup removed. Raises
        ``StorageBackendError`` naming both keys when the old object could not be restored."""
        if not src_path or not os.path.isfile(src_path):
            return None
        try:
            size = os.path.getsize(src_path)
            want = file_sha256(src_path)
        except OSError:
            return None
        if size <= 0:
            return None
        if self.size(rel_key) is None:
            logger.error(
                "audio archive (rclone): refusing to replace %s: the object's size cannot be read "
                "(absent, or the listing failed), so there is nothing to keep a backup of",
                self._target(rel_key),
            )
            return None
        wall = upload_timeout_s(size)
        for attempt in range(1, UPLOAD_ATTEMPTS + 1):
            try:
                backup = self._replace_attempt(src_path, rel_key, size, wall, attempt, want)
            except _RemoteNotConfigured as exc:
                logger.error(
                    "audio archive (rclone): remote %r is not configured, so %s was not "
                    "replaced and is not retried: %s",
                    self.remote,
                    self._target(rel_key),
                    exc,
                )
                return None
            if backup is not None:
                return Replaced(want, backup)
            if attempt < UPLOAD_ATTEMPTS:
                self._sleep(UPLOAD_BACKOFF_S[attempt - 1])
        logger.error(
            "audio archive (rclone): replace of %s with %s failed after %d attempts",
            self._target(rel_key),
            src_path,
            UPLOAD_ATTEMPTS,
        )
        return None

    def upload(self, src_path: str, rel_key: str) -> bool:
        """Put ``src_path`` at ``rel_key`` (dedupe by existence), in up to ``UPLOAD_ATTEMPTS``
        attempts. Each attempt uploads to a temporary key of its own, checks the stored size
        against the file, and only then moves it into place, so the real key never holds a part
        of a file. Return success."""
        if not src_path or not os.path.isfile(src_path):
            return False
        try:
            size = os.path.getsize(src_path)
        except OSError:
            return False
        if size <= 0:
            return False
        wall = upload_timeout_s(size)
        for attempt in range(1, UPLOAD_ATTEMPTS + 1):
            # Checked before every attempt: a concurrent upload of the same guid may have landed.
            if self.exists(rel_key):
                return True
            try:
                if self._upload_attempt(src_path, rel_key, size, wall, attempt):
                    return True
            except _RemoteNotConfigured as exc:
                logger.error(
                    "audio archive (rclone): remote %r is not configured, so %s was not "
                    "uploaded and is not retried: %s",
                    self.remote,
                    src_path,
                    exc,
                )
                return False
            if attempt < UPLOAD_ATTEMPTS:
                self._sleep(UPLOAD_BACKOFF_S[attempt - 1])
        logger.error(
            "audio archive (rclone): upload of %s -> %s failed after %d attempts",
            src_path,
            self._target(rel_key),
            UPLOAD_ATTEMPTS,
        )
        return False

    def _upload_attempt(
        self, src_path: str, rel_key: str, size: int, wall: int, attempt: int
    ) -> bool:
        staged = self._upload_temp(src_path, rel_key, size, wall, attempt)
        if staged is None:
            return False
        temp_key, suffix = staged
        target = self._target(rel_key)
        temp = self._target(temp_key)
        try:
            proc = self._rclone("moveto", temp, target)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.error(
                "audio archive (rclone): move into place failed, attempt %d %s: %s",
                attempt,
                target,
                exc,
            )
            self._discard(temp_key, suffix, attempt)
            return False
        if proc.returncode != 0:
            logger.error(
                "audio archive (rclone): move into place failed, attempt %d %s (rc=%s): %s",
                attempt,
                target,
                proc.returncode,
                cap_reason((proc.stderr or "").strip(), 400),
            )
            self._discard(temp_key, suffix, attempt)
            return False
        return True

    def _upload_temp(
        self,
        src_path: str,
        rel_key: str,
        size: int,
        wall: int,
        attempt: int,
        expect_sha256: Optional[str] = None,
    ) -> Optional[Tuple[str, str]]:
        """Upload ``src_path`` to a temporary key of its own and check what was stored: the size,
        and the sha256 when ``expect_sha256`` is given. ``(temp_key, partial suffix)`` when it
        holds the whole file, else None with the temporary and its partial removed."""
        target = self._target(rel_key)
        # Unique per attempt, so concurrent uploads of one guid never share a temporary object.
        temp_key = f"{str(rel_key).strip().lstrip('/')}.{uuid.uuid4().hex[:8]}.upload"
        temp = self._target(temp_key)
        # rclone (v1.75.2, the image's pin) uploads to `<name>.<8 hex><suffix>` and renames it
        # when done. Killed by our timeout it cannot clean up, and the partial stays in the
        # archive (prod, 2026-12-11: `2dd77cea….bin.931ee77b.partial`, batch 3 item 37). A suffix
        # of this upload's own lets a failure delete exactly its partial, never another upload's.
        # rclone refuses a suffix longer than 16 characters: `.` + 7 hex + `.partial` is 16.
        suffix = f".{uuid.uuid4().hex[:7]}.partial"
        idle = f"{UPLOAD_IDLE_TIMEOUT_S}s"
        started = self._clock()
        try:
            proc = self._rclone(
                "copyto",
                src_path,
                temp,
                "--partial-suffix",
                suffix,
                "--timeout",
                idle,
                timeout=wall,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            self._log_copy(attempt, size, started, "failed", target)
            logger.error(
                "audio archive (rclone): upload attempt %d timed out/failed %s -> %s: %s",
                attempt,
                src_path,
                target,
                exc,
            )
            self._discard(temp_key, suffix, attempt)
            return None
        how = "copied" if proc.returncode == 0 else "failed"
        self._log_copy(attempt, size, started, how, target)
        if proc.returncode != 0 and _NO_CONFIG_SECTION in (proc.stderr or ""):
            # Nothing reached the remote: rclone could not open it, so there is no partial.
            raise _RemoteNotConfigured(cap_reason((proc.stderr or "").strip(), 400))
        if proc.returncode != 0:
            logger.error(
                "audio archive (rclone): upload attempt %d failed %s -> %s (rc=%s): %s",
                attempt,
                src_path,
                target,
                proc.returncode,
                cap_reason((proc.stderr or "").strip(), 400),
            )
            self._discard(temp_key, suffix, attempt)
            return None
        stored = self.size(temp_key)
        if stored != size:
            logger.error(
                "audio archive (rclone): upload attempt %d stored %s bytes of %d for %s; not moved",
                attempt,
                stored,
                size,
                target,
            )
            self._discard(temp_key, suffix, attempt)
            return None
        if expect_sha256 is not None:
            stored_sha = self.sha256_of(temp_key)
            if stored_sha != expect_sha256:
                logger.error(
                    "audio archive (rclone): upload attempt %d stored sha256 %s, expected %s, "
                    "for %s; not moved",
                    attempt,
                    stored_sha,
                    expect_sha256,
                    target,
                )
                self._discard(temp_key, suffix, attempt)
                return None
        return temp_key, suffix

    def _log_copy(self, attempt: int, size: int, started: float, how: str, target: str) -> None:
        """One line per copy with the source file's size and the seconds rclone took, so
        throughput is read from the log rather than from the download-to-archived span (#2827).
        "copied" means rclone exited 0, before the size and checksum checks; on a failed copy
        the size is an upper bound on what reached the remote."""
        logger.info(
            "audio archive (rclone): attempt %d copy of a %d-byte file %s in %.1f s -> %s",
            attempt,
            size,
            how,
            self._clock() - started,
            target,
        )

    def _replace_attempt(
        self, src_path: str, rel_key: str, size: int, wall: int, attempt: int, want: str
    ) -> Optional[str]:
        """One attempt to put ``src_path`` over the object at ``rel_key``, keeping the old object
        until the new one is verified at the key. The order: the temporary is uploaded and its size
        and sha256 checked; the old object is copied server-side to a backup key; the temporary is
        moved onto the key (rclone deletes the old object first, then moves, so a failure between
        leaves no object at the key); the key's size and sha256 are checked; the backup is deleted.
        A failure after the backup restores the key from it and removes the temporary.

        Returns the backup key used, or None when the attempt failed with the old object in place
        (including when the key's size cannot be read: no old object is then proved or backed up).
        Raises ``StorageBackendError``, naming the temporary and the backup, when the restore
        itself failed: both are kept."""
        staged = self._upload_temp(src_path, rel_key, size, wall, attempt, expect_sha256=want)
        if staged is None:
            return None
        temp_key, suffix = staged
        target, temp = self._target(rel_key), self._target(temp_key)
        old_size = self.size(rel_key)
        if old_size is None:  # gone or unreadable since the check in replace()
            logger.error("audio archive (rclone): refusing to replace %s, size unknown", target)
            self._discard(temp_key, suffix, attempt)
            return None
        backup_key = f"{str(rel_key).strip().lstrip('/')}.{uuid.uuid4().hex[:8]}.backup"
        if not self._copy_server_side(rel_key, backup_key) or self.size(backup_key) != old_size:
            logger.error("audio archive (rclone): could not back up %s before the replace", target)
            self._delete_quietly(backup_key)
            self._discard(temp_key, suffix, attempt)
            return None
        problem = self._swap_problem(temp, target, rel_key, size, want, attempt)
        if problem is None:
            self._delete_quietly(backup_key)
            return backup_key
        logger.error("audio archive (rclone): replace of %s: %s", target, problem)
        if not self._move_ok(backup_key, rel_key):
            raise StorageBackendError(
                f"replace of {target} failed ({problem}) and the old object could not be "
                f"restored; the new bytes are kept at {temp}, the old at "
                f"{self._target(backup_key)}"
            )
        self._delete_quietly(backup_key)
        self._discard(temp_key, suffix, attempt)
        return None

    def _swap_problem(
        self, temp: str, target: str, rel_key: str, size: int, want: str, attempt: int
    ) -> Optional[str]:
        """Move ``temp`` onto ``target`` and check the key now holds the file: None when it does,
        else what went wrong."""
        try:
            proc = self._rclone("moveto", temp, target)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return f"the move failed on attempt {attempt}: {exc}"
        if proc.returncode != 0:
            return (
                f"the move failed on attempt {attempt} (rc={proc.returncode}): "
                f"{cap_reason((proc.stderr or '').strip(), 400)}"
            )
        stored = self.size(rel_key)
        if stored != size:
            return f"the key holds {stored} bytes after the move, expected {size}"
        stored_sha = self.sha256_of(rel_key)
        if stored_sha != want:
            return f"the key holds sha256 {stored_sha} after the move, expected {want}"
        return None

    def _copy_server_side(self, src_key: str, dst_key: str) -> bool:
        try:
            proc = self._rclone("copyto", self._target(src_key), self._target(dst_key))
        except (subprocess.TimeoutExpired, OSError):
            return False
        return proc.returncode == 0

    def _move_ok(self, src_key: str, dst_key: str) -> bool:
        try:
            proc = self._rclone("moveto", self._target(src_key), self._target(dst_key))
        except (subprocess.TimeoutExpired, OSError):
            return False
        return proc.returncode == 0

    def _delete_quietly(self, rel_key: str) -> None:
        try:
            proc = self._rclone("deletefile", self._target(rel_key))
            failed = proc.returncode != 0
        except (subprocess.TimeoutExpired, OSError):
            failed = True
        if failed:
            logger.error("audio archive (rclone): could not delete %s", self._target(rel_key))

    def _discard(self, temp_key: str, suffix: str, attempt: int) -> None:
        """Delete a failed attempt's temporary object, if it was written, and its partial."""
        if self.exists(temp_key):
            temp = self._target(temp_key)
            try:
                proc = self._rclone("deletefile", temp)
                failed = proc.returncode != 0
            except (subprocess.TimeoutExpired, OSError):
                failed = True
            if failed:
                logger.error("audio archive (rclone): could not delete the temporary %s", temp)
        self._remove_partial(temp_key, suffix, attempt)

    def _remove_partial(self, rel_key: str, suffix: str, attempt: int = 1) -> None:
        """Delete what a failed upload to ``rel_key`` left under its own partial *suffix*, and log
        what it removed, or that there was nothing. A failure here is logged with the path
        pattern, so the stray can be found by hand."""
        key = str(rel_key).strip().lstrip("/")
        folder, _, name = key.rpartition("/")
        # rclone filter globs treat * ? [ ] { } and \ as special; the archive's names are a hex
        # digest and an extension, escaped anyway so a name can never widen the match.
        pattern = "/" + re.sub(r"([*?\[\]{}\\])", r"\\\1", name) + ".*" + suffix
        where = self._target(folder) if folder else f"{self.remote}:{self.base_path}"
        scope = ("--include", pattern, "--max-depth", "1")
        found = self._list_partials(scope, where)
        if found == []:
            logger.info(
                "audio archive (rclone): no partial left by upload attempt %d of %s",
                attempt,
                name[:16],
            )
            return
        try:
            proc = self._rclone("delete", *scope, where)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.error(
                "audio archive (rclone): could not remove the failed upload's partial %s%s: %s",
                where,
                pattern,
                exc,
            )
            return
        if proc.returncode != 0:
            logger.error(
                "audio archive (rclone): could not remove the failed upload's partial %s%s "
                "(rc=%s): %s",
                where,
                pattern,
                proc.returncode,
                cap_reason((proc.stderr or "").strip(), 400),
            )
            return
        if found:
            logger.info(
                "audio archive (rclone): removed %d partial(s) of %s, %d bytes, upload attempt %d",
                len(found),
                name[:16],
                sum(found),
                attempt,
            )

    def _list_partials(self, scope: Sequence[str], where: str) -> Optional[List[int]]:
        """The sizes of the objects ``scope`` names in ``where``; None when the listing failed,
        in which case the delete still runs and only its failure is logged."""
        try:
            proc = self._rclone("lsjson", "--files-only", *scope, where)
            entries = json.loads(proc.stdout or "[]") if proc.returncode == 0 else None
        except (subprocess.TimeoutExpired, OSError, ValueError, TypeError):
            return None
        if not isinstance(entries, list):
            return None
        return [int(e.get("Size", 0) or 0) for e in entries if isinstance(e, dict)]

    def download(self, rel_key: str, dest_path: str) -> bool:
        """``rclone copyto`` the object at ``rel_key`` into ``dest_path``. Return success."""
        target = self._target(rel_key)
        try:
            os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
            proc = self._rclone("copyto", target, dest_path)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.error(
                "audio archive (rclone): download timed out/failed %s -> %s: %s",
                target,
                dest_path,
                exc,
            )
            return False
        if proc.returncode != 0:
            logger.error(
                "audio archive (rclone): download failed %s -> %s (rc=%s): %s",
                target,
                dest_path,
                proc.returncode,
                cap_reason((proc.stderr or "").strip(), 400),
            )
            return False
        try:
            return os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0
        except OSError:
            return False
