"""Item 76: ``StorageBackend.replace``, the one operation that overwrites a stored object.

``upload`` dedupes on key existence, so nothing could change a cold object. ``replace`` writes to a
temporary key, checks the stored size and sha256 against the local file, and only then moves it over
the old object. The rclone backend is driven by an in-memory runner, as in ``test_storage_backend``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from typing import Dict, List, Optional

import pytest

from podcast_scraper.utils import storage_backend
from podcast_scraper.utils.storage_backend import (
    ColdStat,
    LocalStorageBackend,
    RcloneStorageBackend,
    StorageBackend,
    StorageBackendError,
)

pytestmark = pytest.mark.unit

KEY = "sha256/ab/cd/abcd1234.mp3"
REAL = "testremote:archive/" + KEY
OLD = b"old-download"
NEW = b"the-latest-runs-original-bytes"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Rclone:
    """In-memory rclone. ``reported_sha`` overrides the hash lsjson reports for any object;
    ``remote_has_no_hash`` makes lsjson report none (SFTP without sha256sum); ``corrupt`` stores
    different bytes of the same length on upload; ``upload_rc`` fails every upload;
    ``move_rc`` fails every move, and ``move_drops_target`` removes the old object first, as rclone
    does when it moves over an existing one."""

    def __init__(self, **opts) -> None:
        self.store: Dict[str, bytes] = {REAL: OLD}
        self.calls: List[List[str]] = []
        self.opts = opts

    def __call__(self, args, timeout):
        args = list(args)
        self.calls.append(args)
        sub = args[1]
        done = lambda rc=0, out="", err="": subprocess.CompletedProcess(  # noqa: E731
            args, rc, out, err
        )
        if sub == "lsjson":
            if "--include" in args:
                return done(out="[]")
            if self.opts.get("list_rc_on_real") and args[-1] == REAL:
                return done(1, err="listing failed")
            data = self.store.get(args[-1])
            if data is None:
                return done(out="[]")
            entry = {"Size": len(data), "IsDir": False, "ModTime": "2026-08-25T03:00:00Z"}
            if "--hash" in args and not self.opts.get("remote_has_no_hash"):
                bad = self.opts.get("bad_hash_on_real") and args[-1] == REAL
                entry["Hashes"] = {
                    "sha256": "0" * 64 if bad else self.opts.get("reported_sha") or _sha(data)
                }
            return done(out=json.dumps([entry]))
        if sub == "copyto":
            a, b = args[2], args[3]
            if ":" in a and ":" in b:  # server-side copy, the backup of the old object
                if a not in self.store or self.opts.get("backup_rc"):
                    return done(1, err="backup failed")
                self.store[b] = self.store[a]
                return done()
            if ":" in b:
                if self.opts.get("upload_rc"):
                    return done(1, err="connection reset")
                with open(a, "rb") as fh:
                    data = fh.read()
                if self.opts.get("corrupt"):
                    data = bytes(x ^ 1 for x in data)
                self.store[b] = data
                return done()
            if a in self.store:
                with open(b, "wb") as fh:
                    fh.write(self.store[a])
                return done()
            return done(1, err="not found")
        if sub == "moveto":
            if args[2].endswith(".backup"):  # the restore of the old object
                if self.opts.get("restore_rc"):
                    return done(1, err="restore failed")
            else:
                if self.opts.get("move_drops_target"):
                    self.store.pop(args[3], None)
                if self.opts.get("move_rc"):
                    return done(1, err="move failed")
            self.store[args[3]] = self.store.pop(args[2])
            return done()
        if sub == "deletefile":
            self.store.pop(args[2], None)
            return done()
        if sub == "delete":
            return done()
        return done(1, err="unknown")

    def temporaries(self) -> List[str]:
        return [k for k in self.store if k != REAL]


def _be(fake: _Rclone) -> RcloneStorageBackend:
    return RcloneStorageBackend("testremote", "archive", runner=fake, sleep=lambda s: None)


def _src(tmp_path, data: bytes = NEW):
    path = tmp_path / "local.mp3"
    path.write_bytes(data)
    return path


class TestRcloneReplace:
    def test_the_new_bytes_land_over_the_old_object_and_the_hash_is_returned(self, tmp_path):
        fake = _Rclone()
        assert _be(fake).replace(str(_src(tmp_path)), KEY).sha256 == _sha(NEW)
        assert fake.store == {REAL: NEW}

    def test_the_move_is_made_only_after_the_remote_hash_matched(self, tmp_path):
        fake = _Rclone()
        _be(fake).replace(str(_src(tmp_path)), KEY)
        subs = [c[1] for c in fake.calls]
        hashed = next(i for i, c in enumerate(fake.calls) if "--hash" in c)
        assert subs.index("copyto") < hashed < subs.index("moveto")

    def test_a_hash_mismatch_leaves_the_old_object_and_removes_the_temporary(self, tmp_path):
        fake = _Rclone(reported_sha="0" * 64)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}
        assert not any(c[1] == "moveto" for c in fake.calls)

    def test_bytes_corrupted_in_transit_are_caught_by_the_hash_not_the_size(self, tmp_path):
        fake = _Rclone(corrupt=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}

    def test_a_failed_upload_leaves_the_old_object_and_no_temporary(self, tmp_path):
        fake = _Rclone(upload_rc=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}
        assert sum(1 for c in fake.calls if c[1] == "copyto") == storage_backend.UPLOAD_ATTEMPTS

    def test_a_remote_without_a_sha256_is_hashed_by_downloading_the_object(self, tmp_path):
        fake = _Rclone(remote_has_no_hash=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY).sha256 == _sha(NEW)
        assert fake.store == {REAL: NEW}

    def test_a_remote_without_a_sha256_still_catches_corrupted_bytes(self, tmp_path):
        fake = _Rclone(remote_has_no_hash=True, corrupt=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}

    def test_a_failed_move_that_left_the_old_object_removes_the_temporary(self, tmp_path):
        fake = _Rclone(move_rc=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}

    def test_a_move_that_fails_after_the_delete_ends_with_the_old_bytes_and_no_leftover(
        self, tmp_path
    ):
        fake = _Rclone(move_rc=True, move_drops_target=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}

    def test_a_failed_final_verification_restores_the_old_bytes(self, tmp_path):
        fake = _Rclone(bad_hash_on_real=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}

    def test_an_unknown_size_refuses_before_any_upload(self, tmp_path, caplog):
        # The listing fails while the object exists: the old bytes cannot be proved or backed up.
        fake = _Rclone(list_rc_on_real=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}
        assert not any(c[1] in ("copyto", "moveto") for c in fake.calls)
        assert "refus" in caplog.text

    def test_a_key_that_holds_nothing_is_refused_too(self, tmp_path):
        fake = _Rclone()
        del fake.store[REAL]
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {}
        assert not any(c[1] in ("copyto", "moveto") for c in fake.calls)

    def test_a_failed_backup_leaves_the_old_object_and_moves_nothing(self, tmp_path):
        fake = _Rclone(backup_rc=True)
        assert _be(fake).replace(str(_src(tmp_path)), KEY) is None
        assert fake.store == {REAL: OLD}
        assert not any(c[1] == "moveto" for c in fake.calls)

    def test_a_success_takes_a_backup_first_and_leaves_none(self, tmp_path):
        fake = _Rclone()
        assert _be(fake).replace(str(_src(tmp_path)), KEY)
        assert fake.store == {REAL: NEW}
        subs = [c[1] for c in fake.calls]
        backup = next(i for i, c in enumerate(fake.calls) if c[1] == "copyto" and ":" in c[2])
        assert backup < subs.index("moveto")

    def test_a_restore_that_fails_raises_naming_the_temporary_and_the_backup(self, tmp_path):
        fake = _Rclone(move_rc=True, move_drops_target=True, restore_rc=True)
        with pytest.raises(StorageBackendError) as err:
            _be(fake).replace(str(_src(tmp_path)), KEY)
        message = str(err.value)
        kept = sorted(k for k in fake.store if k != REAL)
        assert len(kept) == 2 and all(k.split(":", 1)[1] in message for k in kept)
        assert REAL not in fake.store
        assert {fake.store[k] for k in kept} == {OLD, NEW}

    def test_upload_still_dedupes_on_existence(self, tmp_path):
        fake = _Rclone()
        assert _be(fake).upload(str(_src(tmp_path)), KEY) is True
        assert fake.store == {REAL: OLD}

    def test_a_missing_or_empty_source_writes_nothing(self, tmp_path):
        fake = _Rclone()
        be = _be(fake)
        assert be.replace(str(tmp_path / "absent.mp3"), KEY) is None
        assert be.replace(str(_src(tmp_path, b"")), KEY) is None
        assert fake.store == {REAL: OLD} and fake.calls == []

    def test_stat_reports_the_size_and_modtime_of_the_stored_object(self):
        assert _be(_Rclone()).stat(KEY) == ColdStat(len(OLD), "2026-08-25T03:00:00Z")
        assert _be(_Rclone()).stat("sha256/zz/zz/none.mp3") is None


class TestLocalReplace:
    def _backend(self, tmp_path) -> LocalStorageBackend:
        be = LocalStorageBackend(tmp_path / "archive")
        old = tmp_path / "old.mp3"
        old.write_bytes(OLD)
        assert be.upload(str(old), KEY)
        return be

    def test_the_new_bytes_replace_the_old_file(self, tmp_path):
        be = self._backend(tmp_path)
        assert be.replace(str(_src(tmp_path)), KEY).sha256 == _sha(NEW)
        dest = tmp_path / "got.mp3"
        assert be.download(KEY, str(dest)) and dest.read_bytes() == NEW
        assert sorted(p.name for p in (tmp_path / "archive" / "sha256/ab/cd").iterdir()) == [
            "abcd1234.mp3"
        ]

    def test_a_copy_that_does_not_verify_leaves_the_old_file_and_no_temporary(
        self, tmp_path, monkeypatch
    ):
        be = self._backend(tmp_path)
        real = storage_backend.file_sha256
        monkeypatch.setattr(
            storage_backend, "file_sha256", lambda p: real(p) if p.endswith("local.mp3") else "bad"
        )
        assert be.replace(str(_src(tmp_path)), KEY) is None
        dest = tmp_path / "got.mp3"
        assert be.download(KEY, str(dest)) and dest.read_bytes() == OLD
        assert sorted(p.name for p in (tmp_path / "archive" / "sha256/ab/cd").iterdir()) == [
            "abcd1234.mp3"
        ]

    def _only_the_object(self, tmp_path):
        return sorted(p.name for p in (tmp_path / "archive" / "sha256/ab/cd").iterdir())

    def test_a_move_that_fails_after_the_old_file_went_restores_it(self, tmp_path, monkeypatch):
        be = self._backend(tmp_path)
        real = storage_backend.os.replace
        calls = []

        def broken(src, dst):
            calls.append(dst)
            if len(calls) == 1:
                os.unlink(dst)
                raise OSError("rename failed after the delete")
            return real(src, dst)

        monkeypatch.setattr(storage_backend.os, "replace", broken)
        assert be.replace(str(_src(tmp_path)), KEY) is None
        dest = tmp_path / "got.mp3"
        assert be.download(KEY, str(dest)) and dest.read_bytes() == OLD
        assert self._only_the_object(tmp_path) == ["abcd1234.mp3"]

    def test_a_failed_final_verification_restores_the_old_bytes(self, tmp_path, monkeypatch):
        be = self._backend(tmp_path)
        real = storage_backend.file_sha256
        final = str(tmp_path / "archive" / KEY)
        monkeypatch.setattr(
            storage_backend, "file_sha256", lambda p: "bad" if p == final else real(p)
        )
        assert be.replace(str(_src(tmp_path)), KEY) is None
        dest = tmp_path / "got.mp3"
        assert be.download(KEY, str(dest)) and dest.read_bytes() == OLD
        assert self._only_the_object(tmp_path) == ["abcd1234.mp3"]

    def test_a_key_that_holds_nothing_is_refused_and_nothing_is_created(self, tmp_path):
        be = LocalStorageBackend(tmp_path / "archive")
        assert be.replace(str(_src(tmp_path)), KEY) is None
        assert not (tmp_path / "archive" / KEY).exists()
        assert not list((tmp_path / "archive").rglob("*.upload"))

    def test_a_success_leaves_no_backup(self, tmp_path):
        be = self._backend(tmp_path)
        assert be.replace(str(_src(tmp_path)), KEY)
        assert self._only_the_object(tmp_path) == ["abcd1234.mp3"]

    def test_stat_reports_size_and_a_utc_modtime(self, tmp_path):
        st: Optional[ColdStat] = self._backend(tmp_path).stat(KEY)
        assert st is not None and st.size == len(OLD) and st.modtime.endswith("Z")


def test_a_backend_that_cannot_replace_refuses_loudly(tmp_path):
    class _Plain(StorageBackend):
        def exists(self, rel_key):
            return False

        def upload(self, src_path, rel_key):
            return True

        def download(self, rel_key, dest_path):
            return False

    with pytest.raises(StorageBackendError, match="cannot replace"):
        _Plain().replace(str(_src(tmp_path)), KEY)
    assert _Plain().stat(KEY) is None
