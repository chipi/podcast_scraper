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

import json
import logging
import os
import re
import shutil
import subprocess
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

# Default per-operation timeout for a single rclone invocation (seconds). A
# single-object copy of a ~50 MB episode is well under this; the ceiling guards
# against a hung network mount stalling the pipeline.
DEFAULT_RCLONE_TIMEOUT_S = 300


class StorageBackendError(RuntimeError):
    """A storage backend is misconfigured or unusable — raised loud, never swallowed."""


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

    def _rclone(self, *args: str) -> "subprocess.CompletedProcess":
        cmd = [self.rclone_bin, *args, *self.extra_args]
        return self._run(cmd, self.timeout_s)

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

    def size(self, rel_key: str) -> Optional[int]:
        """Positive byte size of the object at ``rel_key``, or None if absent/unknowable."""
        return self._lsjson_size(rel_key)

    def upload(self, src_path: str, rel_key: str) -> bool:
        """``rclone copyto`` ``src_path`` to ``rel_key`` (dedupe by existence). Return success."""
        if not src_path or not os.path.isfile(src_path):
            return False
        try:
            if os.path.getsize(src_path) <= 0:
                return False
        except OSError:
            return False
        if self.exists(rel_key):
            return True  # already archived (dedupe)
        target = self._target(rel_key)
        # rclone (v1.75.2, the image's pin) uploads to `<name>.<8 hex><suffix>` and renames it
        # when done. Killed by our timeout it cannot clean up, and the partial stays in the
        # archive (prod, 2026-12-11: `2dd77cea….bin.931ee77b.partial`, batch 3 item 37). A suffix
        # of this upload's own lets a failure delete exactly its partial, never another upload's.
        # rclone refuses a suffix longer than 16 characters: `.` + 7 hex + `.partial` is 16.
        suffix = f".{uuid.uuid4().hex[:7]}.partial"
        try:
            proc = self._rclone("copyto", src_path, target, "--partial-suffix", suffix)
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.error(
                "audio archive (rclone): upload timed out/failed %s -> %s: %s",
                src_path,
                target,
                exc,
            )
            self._remove_partial(rel_key, suffix)
            return False
        if proc.returncode != 0:
            logger.error(
                "audio archive (rclone): upload failed %s -> %s (rc=%s): %s",
                src_path,
                target,
                proc.returncode,
                (proc.stderr or "").strip()[:400],
            )
            self._remove_partial(rel_key, suffix)
            return False
        return True

    def _remove_partial(self, rel_key: str, suffix: str) -> None:
        """Delete what a failed upload to ``rel_key`` left under its own partial *suffix*. A
        failure here is logged with the path pattern, so the stray can be found by hand."""
        key = str(rel_key).strip().lstrip("/")
        folder, _, name = key.rpartition("/")
        # rclone filter globs treat * ? [ ] { } and \ as special; the archive's names are a hex
        # digest and an extension, escaped anyway so a name can never widen the match.
        pattern = "/" + re.sub(r"([*?\[\]{}\\])", r"\\\1", name) + ".*" + suffix
        where = self._target(folder) if folder else f"{self.remote}:{self.base_path}"
        try:
            proc = self._rclone("delete", where, "--include", pattern, "--max-depth", "1")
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
                (proc.stderr or "").strip()[:400],
            )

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
                (proc.stderr or "").strip()[:400],
            )
            return False
        try:
            return os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0
        except OSError:
            return False
