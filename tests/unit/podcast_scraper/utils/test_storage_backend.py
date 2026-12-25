"""#1199: pluggable local-vs-remote audio-archive backend.

The rclone backend is driven by an in-memory fake runner — CI never invokes the
real binary or touches a real remote (project rule: no paid/remote deps in CI).
"""

from __future__ import annotations

import json
import subprocess

import pytest

from podcast_scraper.utils import storage_backend
from podcast_scraper.utils.storage_backend import (
    LocalStorageBackend,
    RcloneStorageBackend,
    StorageBackendError,
    upload_timeout_s,
)

pytestmark = pytest.mark.unit

KEY = "sha256/ab/cd/abcd1234.mp3"


class TestLocalStorageBackend:
    def test_upload_exists_download_roundtrip(self, tmp_path):
        src = tmp_path / "src.mp3"
        src.write_bytes(b"audio-bytes")
        be = LocalStorageBackend(tmp_path / "archive")

        assert be.exists(KEY) is False
        assert be.upload(str(src), KEY) is True
        assert be.exists(KEY) is True

        dest = tmp_path / "out" / "got.mp3"
        assert be.download(KEY, str(dest)) is True
        assert dest.read_bytes() == b"audio-bytes"

    def test_upload_dedupes_existing(self, tmp_path):
        src = tmp_path / "src.mp3"
        src.write_bytes(b"one")
        be = LocalStorageBackend(tmp_path / "archive")
        assert be.upload(str(src), KEY) is True
        # A second upload of different bytes is a no-op: the key already exists.
        src.write_bytes(b"two-different")
        assert be.upload(str(src), KEY) is True
        got = tmp_path / "g.mp3"
        be.download(KEY, str(got))
        assert got.read_bytes() == b"one"

    def test_download_miss_and_empty_upload(self, tmp_path):
        be = LocalStorageBackend(tmp_path / "archive")
        assert be.download(KEY, str(tmp_path / "x.mp3")) is False
        empty = tmp_path / "empty.mp3"
        empty.write_bytes(b"")
        assert be.upload(str(empty), KEY) is False


class FakeRclone:
    """In-memory rclone stand-in. Remote targets contain ':'; local paths don't."""

    def __init__(self):
        self.store: dict[str, bytes] = {}
        self.calls: list[list[str]] = []

    def __call__(self, args, timeout):
        args = list(args)
        self.calls.append(args)
        sub = args[1]
        if sub == "lsjson":
            target = args[-1]
            if target in self.store:
                out = json.dumps([{"Size": len(self.store[target]), "IsDir": False}])
            else:
                out = "[]"
            return subprocess.CompletedProcess(args, 0, out, "")
        if sub == "copyto":
            a, b = args[2], args[3]
            if ":" in b:  # upload: local a -> remote b
                with open(a, "rb") as fh:
                    self.store[b] = fh.read()
                return subprocess.CompletedProcess(args, 0, "", "")
            # download: remote a -> local b
            if a in self.store:
                with open(b, "wb") as fh:
                    fh.write(self.store[a])
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 1, "", "not found")
        if sub == "moveto":
            a, b = args[2], args[3]
            if a not in self.store:
                return subprocess.CompletedProcess(args, 1, "", "not found")
            self.store[b] = self.store.pop(a)
            return subprocess.CompletedProcess(args, 0, "", "")
        if sub == "deletefile":
            self.store.pop(args[2], None)
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 1, "", "unknown")


class _PartialRclone(FakeRclone):
    """rclone's partial upload as v1.75.2 does it: the bytes go to
    ``<target>.<8 hex><--partial-suffix>`` and are renamed on success. ``fail="timeout"`` kills
    the upload (the partial stays, as SIGKILL leaves it); ``fail="rc"`` ends it non-zero with the
    partial left. ``delete <dir> --include /<glob> --max-depth 1`` removes what the glob names."""

    def __init__(self, fail):
        super().__init__()
        self.fail = fail

    def __call__(self, args, timeout):
        import fnmatch

        args = list(args)
        if args[1] == "copyto" and ":" in args[3]:
            self.calls.append(args)
            suffix = args[args.index("--partial-suffix") + 1] if "--partial-suffix" in args else ""
            if len(suffix) > 16:
                # rclone v1.75.2: "--partial-suffix: Expecting suffix length not greater than 16"
                return subprocess.CompletedProcess(args, 1, "", "suffix longer than 16")
            partial = f"{args[3]}.931ee77b{suffix or '.partial'}"
            self.store[partial] = b"half"
            if self.fail == "timeout":
                raise subprocess.TimeoutExpired(args, timeout)
            if self.fail == "rc":
                return subprocess.CompletedProcess(args, 1, "", "connection reset")
            del self.store[partial]
            with open(args[2], "rb") as fh:
                self.store[args[3]] = fh.read()
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[1] in ("delete", "lsjson") and "--include" in args:
            self.calls.append(args)
            folder, glob = args[-1], args[args.index("--include") + 1]
            assert glob.startswith("/") and args[args.index("--max-depth") + 1] == "1"
            hits = [
                k
                for k in self.store
                if k.startswith(folder + "/") and fnmatch.fnmatchcase(k[len(folder) :], glob)
            ]
            if args[1] == "lsjson":
                out = [{"Name": k.rsplit("/", 1)[1], "Size": len(self.store[k])} for k in hits]
                return subprocess.CompletedProcess(args, 0, json.dumps(out), "")
            for key in hits:
                del self.store[key]
            return subprocess.CompletedProcess(args, 0, "", "")
        return super().__call__(args, timeout)


class _ScriptedRclone(FakeRclone):
    """Each upload attempt follows the next entry of ``attempts``: ``"ok"``, ``"timeout"`` (the
    runner raises, as a killed rclone does), ``"rc"`` (non-zero exit), or ``"short"`` (exit 0
    with fewer bytes stored than the file has). ``fail_move`` makes every ``moveto`` exit
    non-zero; ``on_copy`` runs after each upload attempt, to stand in for a concurrent writer.
    Records each remote call's timeout."""

    def __init__(self, attempts, fail_move=False, on_copy=None):
        super().__init__()
        self.attempts = list(attempts)
        self.fail_move = fail_move
        self.on_copy = on_copy
        self.timeouts: list[tuple[str, int]] = []

    def __call__(self, args, timeout):
        args = list(args)
        self.timeouts.append((args[1], timeout))
        if args[1] == "copyto" and ":" in args[3]:
            self.calls.append(args)
            mode = self.attempts.pop(0) if self.attempts else "ok"
            with open(args[2], "rb") as fh:
                data = fh.read()
            if mode == "ok":
                self.store[args[3]] = data
            elif mode == "short":
                self.store[args[3]] = data[: len(data) // 2]
            if self.on_copy:
                self.on_copy(self)
            if mode == "timeout":
                raise subprocess.TimeoutExpired(args, timeout)
            if mode == "rc":
                return subprocess.CompletedProcess(args, 1, "", "connection reset")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[1] == "moveto" and self.fail_move:
            self.calls.append(args)
            return subprocess.CompletedProcess(args, 1, "", "move failed")
        if args[1] == "delete":
            self.calls.append(args)
            return subprocess.CompletedProcess(args, 0, "", "")
        return super().__call__(args, timeout)


REAL = "testremote:archive/" + KEY


class TestUploadTimeoutRetryAndPlacement:
    """batch 4 item 216: 10 cold-archive uploads timed out in December under a
    flat 300 s with no retry, and a timed-out upload could leave a partial object behind."""

    def _be(self, runner):
        self.slept: list[float] = []
        return RcloneStorageBackend("testremote", "archive", runner=runner, sleep=self.slept.append)

    def _src(self, tmp_path, size=1000):
        src = tmp_path / "s.mp3"
        src.write_bytes(b"a" * size)
        return src

    def test_the_upload_timeout_scales_with_size_between_a_floor_and_a_cap(self):
        floor, cap, rate = (
            storage_backend.UPLOAD_TIMEOUT_FLOOR_S,
            storage_backend.UPLOAD_TIMEOUT_CAP_S,
            storage_backend.UPLOAD_MIN_BYTES_PER_S,
        )
        assert upload_timeout_s(0) == floor
        assert upload_timeout_s(1) == floor
        mid = (floor + cap) // 2
        assert upload_timeout_s(mid * rate) == mid
        assert upload_timeout_s(cap * rate * 10) == cap

    def test_the_copy_gets_the_scaled_timeout_and_other_calls_keep_theirs(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(storage_backend, "UPLOAD_MIN_BYTES_PER_S", 10)
        size = (storage_backend.UPLOAD_TIMEOUT_FLOOR_S + 100) * 10
        fake = _ScriptedRclone(["ok"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path, size)), KEY) is True
        copies = [t for sub, t in fake.timeouts if sub == "copyto"]
        assert copies == [storage_backend.UPLOAD_TIMEOUT_FLOOR_S + 100]
        assert all(t == be.timeout_s for sub, t in fake.timeouts if sub != "copyto")

    def test_the_copy_ends_a_stalled_transfer_with_rclones_idle_timeout(self, tmp_path):
        """Prod, December: the 10 timeouts were stalls in one night-time window at ordinary sizes
        (11-126 MB), while 2.5-2.9 GB files finished in about a minute. rclone's ``--timeout`` ends
        a transfer that moves no data for that long; the wall timeout is only the backstop."""
        fake = _ScriptedRclone(["ok"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is True
        copy = next(c for c in fake.calls if c[1] == "copyto")
        assert copy[copy.index("--timeout") + 1] == f"{storage_backend.UPLOAD_IDLE_TIMEOUT_S}s"
        assert storage_backend.UPLOAD_IDLE_TIMEOUT_S < storage_backend.UPLOAD_TIMEOUT_FLOOR_S

    def test_each_copy_logs_its_bytes_and_seconds_whether_it_lands_or_not(self, tmp_path, caplog):
        """#2827: prod's December uploads could only be timed from the download line to the
        archived line, about 3-4 s of existence check included. Each copy now logs its own
        duration, so throughput in the stall window can be read directly."""
        ticks = iter([100.0, 107.5, 200.0, 212.25])
        fake = _ScriptedRclone(["rc", "ok"])
        be = RcloneStorageBackend(
            "testremote", "archive", runner=fake, sleep=lambda s: None, clock=lambda: next(ticks)
        )
        with caplog.at_level("INFO", logger="podcast_scraper.utils.storage_backend"):
            assert be.upload(str(self._src(tmp_path)), KEY) is True
        timed = [r.getMessage() for r in caplog.records if "a 1000-byte file" in r.getMessage()]
        assert len(timed) == 2
        assert "attempt 1" in timed[0] and "7.5 s" in timed[0] and "failed" in timed[0]
        assert "attempt 2" in timed[1] and "12.2 s" in timed[1] and "copied" in timed[1]

    def test_a_copy_cut_by_the_wall_timeout_logs_its_seconds_too(self, tmp_path, caplog):
        """The third exit of a copy: rclone killed by the wall timeout, or not started."""
        ticks = iter([100.0, 400.0, 500.0, 503.0])
        fake = _ScriptedRclone(["timeout", "ok"])
        be = RcloneStorageBackend(
            "testremote", "archive", runner=fake, sleep=lambda s: None, clock=lambda: next(ticks)
        )
        with caplog.at_level("INFO", logger="podcast_scraper.utils.storage_backend"):
            assert be.upload(str(self._src(tmp_path)), KEY) is True
        timed = [r.getMessage() for r in caplog.records if "a 1000-byte file" in r.getMessage()]
        assert len(timed) == 2
        assert "attempt 1" in timed[0] and "300.0 s" in timed[0] and "failed" in timed[0]
        assert "attempt 2" in timed[1] and "3.0 s" in timed[1] and "copied" in timed[1]

    def test_a_stall_cut_by_the_idle_timeout_is_retried(self, tmp_path):
        # rclone exits non-zero when its idle timeout fires; the next attempt lands.
        fake = _ScriptedRclone(["rc", "ok"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is True
        assert fake.store == {REAL: b"a" * 1000}

    def test_a_timed_out_attempt_is_retried_and_the_retry_lands(self, tmp_path):
        fake = _ScriptedRclone(["timeout", "ok"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is True
        assert fake.store == {REAL: b"a" * 1000}
        assert self.slept == [storage_backend.UPLOAD_BACKOFF_S[0]]

    def test_retries_give_up_after_the_last_attempt_and_leave_nothing(self, tmp_path):
        fake = _ScriptedRclone(["timeout", "rc", "timeout", "ok"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is False
        assert sum(1 for c in fake.calls if c[1] == "copyto") == storage_backend.UPLOAD_ATTEMPTS
        assert self.slept == list(storage_backend.UPLOAD_BACKOFF_S)
        assert fake.store == {}

    def test_each_attempt_uploads_to_its_own_temporary_key(self, tmp_path):
        fake = _ScriptedRclone(["rc", "rc", "ok"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is True
        targets = [c[3] for c in fake.calls if c[1] == "copyto"]
        assert len(set(targets)) == 3
        assert all(t.startswith(REAL + ".") and t != REAL for t in targets)

    def test_a_short_temporary_object_is_never_moved_into_place(self, tmp_path):
        fake = _ScriptedRclone(["short", "short", "short"])
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is False
        assert not any(c[1] == "moveto" for c in fake.calls)
        assert fake.store == {}

    def test_a_failed_move_leaves_the_real_key_intact_and_removes_the_temporary(self, tmp_path):
        def concurrent_writer(fake):
            fake.store.setdefault(REAL, b"another upload's bytes")

        fake = _ScriptedRclone(["ok"], fail_move=True, on_copy=concurrent_writer)
        be = self._be(fake)
        be.upload(str(self._src(tmp_path)), KEY)
        assert fake.store == {REAL: b"another upload's bytes"}

    def test_a_failed_move_with_nothing_at_the_key_leaves_nothing(self, tmp_path):
        fake = _ScriptedRclone(["ok", "ok", "ok"], fail_move=True)
        be = self._be(fake)
        assert be.upload(str(self._src(tmp_path)), KEY) is False
        assert fake.store == {}


class TestRcloneStorageBackend:
    def _be(self, runner, base="archive"):
        return RcloneStorageBackend("testremote", base, runner=runner, sleep=lambda s: None)

    def test_roundtrip_via_fake_rclone(self, tmp_path):
        fake = FakeRclone()
        be = self._be(fake)
        src = tmp_path / "src.mp3"
        src.write_bytes(b"remote-audio")

        assert be.exists(KEY) is False
        assert be.upload(str(src), KEY) is True
        assert be.exists(KEY) is True
        # target keying: remote:base/key
        assert "testremote:archive/" + KEY in fake.store

        dest = tmp_path / "out.mp3"
        assert be.download(KEY, str(dest)) is True
        assert dest.read_bytes() == b"remote-audio"

    def test_upload_dedupe_skips_copy(self, tmp_path):
        fake = FakeRclone()
        be = self._be(fake)
        src = tmp_path / "src.mp3"
        src.write_bytes(b"x")
        assert be.upload(str(src), KEY) is True
        n_copyto = sum(1 for c in fake.calls if c[1] == "copyto")
        assert be.upload(str(src), KEY) is True  # already exists -> dedupe
        n_copyto_after = sum(1 for c in fake.calls if c[1] == "copyto")
        assert n_copyto_after == n_copyto  # no second copyto

    def test_upload_failure_is_false_not_raise(self, tmp_path):
        def failing(args, timeout):
            if args[1] == "lsjson":
                return subprocess.CompletedProcess(args, 0, "[]", "")
            return subprocess.CompletedProcess(args, 1, "", "boom")

        be = self._be(failing)
        src = tmp_path / "s.mp3"
        src.write_bytes(b"y")
        assert be.upload(str(src), KEY) is False

    def test_a_timed_out_upload_removes_its_own_partial_and_no_other(self, tmp_path):
        """Batch 3 item 37: prod's archive kept ``2dd77cea….bin.931ee77b.partial`` after an upload
        timed out (2026-12-11). rclone v1.75.2 (the image's pin) uploads to
        ``<name>.<8 hex><partial-suffix>`` and renames; killed by the timeout it cannot clean up
        (measured locally on a ``:local:`` remote). Each upload names its own suffix, so the
        clean-up deletes that upload's partial and never another's."""
        fake = _PartialRclone(fail="timeout")
        be = self._be(fake)
        other = "testremote:archive/sha256/ab/cd/abcd1234.mp3.0a9a838d.partial"
        fake.store[other] = b"another upload's partial"
        src = tmp_path / "s.mp3"
        src.write_bytes(b"y" * 10)
        assert be.upload(str(src), KEY) is False
        assert sorted(fake.store) == [other]

    def test_a_failed_upload_removes_its_own_partial(self, tmp_path):
        fake = _PartialRclone(fail="rc")
        be = self._be(fake)
        src = tmp_path / "s.mp3"
        src.write_bytes(b"y" * 10)
        assert be.upload(str(src), KEY) is False
        assert fake.store == {}

    def test_removing_a_partial_logs_it_once_with_its_bytes_and_attempt(self, tmp_path, caplog):
        """#216: prod's 12-23 timeout left no `.partial`, but the clean-up logged nothing, so that
        was an inference. Each attempt's clean-up now says what it removed, or that there was
        nothing."""
        fake = _PartialRclone(fail="rc")
        be = self._be(fake)
        src = tmp_path / "s.mp3"
        src.write_bytes(b"y" * 10)
        with caplog.at_level("INFO", logger="podcast_scraper.utils.storage_backend"):
            be.upload(str(src), KEY)
        removed = [r.getMessage() for r in caplog.records if "removed 1 partial" in r.getMessage()]
        assert len(removed) == storage_backend.UPLOAD_ATTEMPTS
        assert "4 bytes" in removed[0] and "attempt 1" in removed[0]
        assert "abcd1234" in removed[0]

    def test_a_clean_up_with_nothing_to_remove_says_so_once(self, tmp_path, caplog):
        def failing(args, timeout):
            if args[1] == "lsjson":
                return subprocess.CompletedProcess(args, 0, "[]", "")
            return subprocess.CompletedProcess(args, 1, "", "boom")

        be = self._be(failing)
        src = tmp_path / "s.mp3"
        src.write_bytes(b"y")
        with caplog.at_level("INFO", logger="podcast_scraper.utils.storage_backend"):
            be.upload(str(src), KEY)
        nothing = [r for r in caplog.records if "no partial" in r.getMessage()]
        assert len(nothing) == storage_backend.UPLOAD_ATTEMPTS
        assert "attempt 1" in nothing[0].getMessage()

    def test_a_confirmed_upload_leaves_only_the_object(self, tmp_path):
        fake = _PartialRclone(fail=None)
        be = self._be(fake)
        src = tmp_path / "s.mp3"
        src.write_bytes(b"y" * 10)
        assert be.upload(str(src), KEY) is True
        assert sorted(fake.store) == ["testremote:archive/" + KEY]
        assert not any(c[1] == "delete" for c in fake.calls)

    def test_missing_binary_fails_loud(self):
        with pytest.raises(StorageBackendError, match="on PATH"):
            RcloneStorageBackend("r", "b", rclone_bin="rclone-does-not-exist-xyz")

    def test_empty_remote_fails_loud(self):
        with pytest.raises(StorageBackendError, match="rclone remote name"):
            RcloneStorageBackend("", runner=FakeRclone())

    def test_size_returns_stored_bytes_and_none_for_miss(self, tmp_path):
        # #1787 evict guard: size() must report the cold object's byte length, None if absent.
        fake = FakeRclone()
        be = self._be(fake)
        src = tmp_path / "s.mp3"
        src.write_bytes(b"twelve bytes")  # 12 bytes
        be.upload(str(src), KEY)
        assert be.size(KEY) == 12
        assert be.size("sha256/zz/zz/absent.mp3") is None  # cache miss -> None

    def test_lsjson_nonzero_rc_is_none(self):
        # A transport / parent-missing non-zero rc must fall to None (KEEP the file at evict).
        def failing(args, timeout):
            return subprocess.CompletedProcess(args, 1, "", "parent not found")

        be = self._be(failing)
        assert be.size(KEY) is None
        assert be.exists(KEY) is False

    def test_lsjson_unparsable_stdout_is_none(self):
        def garbled(args, timeout):
            return subprocess.CompletedProcess(args, 0, "not json", "")

        be = self._be(garbled)
        assert be.size(KEY) is None
        assert be.exists(KEY) is False

    def test_lsjson_timeout_is_none(self):
        def timing_out(args, timeout):
            raise subprocess.TimeoutExpired(cmd=list(args), timeout=timeout)

        be = self._be(timing_out)
        assert be.size(KEY) is None  # never raises

    def test_lsjson_ignores_dir_and_zero_size_entries(self):
        def dir_and_zero(args, timeout):
            out = json.dumps([{"Size": 0, "IsDir": True}, {"Size": 0, "IsDir": False}])
            return subprocess.CompletedProcess(args, 0, out, "")

        be = self._be(dir_and_zero)
        assert be.size(KEY) is None  # a dir or empty object is not a present object


class TestLocalSize:
    def test_local_size(self, tmp_path):
        be = LocalStorageBackend(tmp_path / "archive")
        src = tmp_path / "s.mp3"
        src.write_bytes(b"abcde")  # 5 bytes
        be.upload(str(src), KEY)
        assert be.size(KEY) == 5
        assert be.size("sha256/aa/bb/missing.mp3") is None

    def test_abc_default_size_is_none(self):
        # The base StorageBackend.size default is None ("cannot confirm") so an unknown backend
        # never lets the evict guard delete on an assumed match.
        from podcast_scraper.utils.storage_backend import StorageBackend

        class _Min(StorageBackend):
            def exists(self, rel_key):
                return True

            def upload(self, src_path, rel_key):
                return True

            def download(self, rel_key, dest_path):
                return True

        assert _Min().size("anything") is None


class TestAnAbsoluteBasePathStaysAbsolute:
    """A leading slash is meaning, not noise (#1802).

    `base_path` used to be `.strip("/")`, which removes BOTH ends — turning an absolute path
    into a relative one. Right for a remote whose paths are root-relative (SFTP, S3); wrong for
    an rclone remote of `type=local`, which has no configurable root. There `remote:/abs/path`
    is how you address an absolute location, and stripping the slash silently re-points every
    write at the process CWD.

    It was not hypothetical: the archive e2e tests pass an absolute pytest `tmp_path` against a
    `type=local` remote, so each run wrote cold-store objects into the repo working tree,
    rebuilding the tmp path as directories under the repo root. 2.7MB reached git before anyone
    noticed, and the mechanism recurred on every run.
    """

    @staticmethod
    def _target(base: str) -> str:
        from podcast_scraper.utils.storage_backend import RcloneStorageBackend

        # `runner=` matters: without it the constructor requires the rclone BINARY on PATH
        # (`shutil.which`), which CI's unit job does not have and my machine does. These tests
        # are about path construction only and must not need the real binary — the same
        # local-has-it / CI-does-not blindness that broke this suite twice already today.
        return RcloneStorageBackend(remote="r", base_path=base, runner=FakeRclone())._target(
            "sha256/aa/x.mp3"
        )

    def test_an_absolute_base_path_survives(self) -> None:
        assert self._target("/tmp/cold") == "r:/tmp/cold/sha256/aa/x.mp3"

    def test_a_relative_base_path_is_unchanged(self) -> None:
        """The shipped default. Behaviour here must be byte-identical to before the fix."""
        assert self._target("podcast-audio-archive") == "r:podcast-audio-archive/sha256/aa/x.mp3"

    def test_an_empty_base_path_is_unchanged(self) -> None:
        """What production actually sets (`cloud_balanced.yaml`: the jail root IS the archive)."""
        assert self._target("") == "r:sha256/aa/x.mp3"

    def test_a_trailing_slash_is_still_stripped(self) -> None:
        """Trailing slashes ARE noise — stripping them avoids a doubled separator."""
        assert self._target("archive/") == "r:archive/sha256/aa/x.mp3"
        assert self._target("/tmp/cold/") == "r:/tmp/cold/sha256/aa/x.mp3"

    def test_surrounding_whitespace_is_still_trimmed(self) -> None:
        assert self._target("  archive  ") == "r:archive/sha256/aa/x.mp3"
