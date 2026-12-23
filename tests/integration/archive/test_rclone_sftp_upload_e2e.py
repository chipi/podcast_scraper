"""Cold uploads over SFTP, against REAL rclone on both ends (#216).

Prod's cold store is an SFTP remote. The upload's placement (an attempt's temporary key, a size
check, ``rclone moveto`` into place) was otherwise checked only on a ``local`` remote. Here
``rclone serve sftp`` serves a temp directory on 127.0.0.1 and the backend talks to it as prod
talks to the storage box: no network beyond loopback, no new dependency.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Iterator, List, Sequence

import pytest

pytestmark = pytest.mark.integration

if shutil.which("rclone") is None:
    pytest.skip("rclone binary not on PATH", allow_module_level=True)

KEY = "sha256/ab/cd/abcd1234.mp3"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def sftp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "served"
    root.mkdir()
    port = _free_port()
    monkeypatch.setenv("RCLONE_CACHE_DIR", str(tmp_path / "rclone-cache"))
    obscured = subprocess.run(
        ["rclone", "obscure", "test-pass"], capture_output=True, text=True, check=True
    ).stdout.strip()
    server = subprocess.Popen(  # noqa: S603 - fixed argv
        [
            "rclone",
            "serve",
            "sftp",
            str(root),
            "--addr",
            f"127.0.0.1:{port}",
            "--user",
            "test-user",
            "--pass",
            "test-pass",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                if time.monotonic() > deadline or server.poll() is not None:
                    pytest.fail("rclone serve sftp did not start")
                time.sleep(0.1)
        for k, v in {
            "TYPE": "sftp",
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "USER": "test-user",
            "PASS": obscured,
        }.items():
            monkeypatch.setenv(f"RCLONE_CONFIG_BOXSFTP_{k}", v)
        yield root
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def _backend(runner=None):
    from podcast_scraper.utils.storage_backend import RcloneStorageBackend

    return RcloneStorageBackend("boxsftp", "archive", runner=runner, sleep=lambda s: None)


def _files(root: Path) -> List[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def _real_runner(args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
    from podcast_scraper.utils.storage_backend import _default_runner

    return _default_runner(args, timeout)


def test_a_good_upload_lands_at_the_real_key_and_nothing_else(sftp_root: Path, tmp_path: Path):
    src = tmp_path / "s.mp3"
    src.write_bytes(b"a" * 50_000)
    assert _backend().upload(str(src), KEY) is True
    assert _files(sftp_root) == ["archive/" + KEY]
    assert (sftp_root / "archive" / KEY).read_bytes() == src.read_bytes()


def test_a_short_upload_is_never_moved_into_place(sftp_root: Path, tmp_path: Path):
    src = tmp_path / "s.mp3"
    src.write_bytes(b"a" * 50_000)
    half = tmp_path / "half.mp3"
    half.write_bytes(b"a" * 25_000)

    def short_copy(args, timeout):
        args = list(args)
        if args[1] == "copyto" and args[2] == str(src):
            args[2] = str(half)
        return _real_runner(args, timeout)

    assert _backend(short_copy).upload(str(src), KEY) is False
    assert _files(sftp_root) == []


def test_a_failed_move_leaves_the_real_key_intact(sftp_root: Path, tmp_path: Path):
    real = sftp_root / "archive" / KEY
    src = tmp_path / "s.mp3"
    src.write_bytes(b"a" * 50_000)

    def failing_move(args, timeout):
        args = list(args)
        if args[1] == "copyto" and not real.exists():
            # A concurrent writer lands its object while this attempt uploads.
            real.parent.mkdir(parents=True, exist_ok=True)
            real.write_bytes(b"another upload's bytes")
        if args[1] == "moveto":
            return subprocess.CompletedProcess(args, 1, "", "move refused by the test")
        return _real_runner(args, timeout)

    _backend(failing_move).upload(str(src), KEY)
    assert _files(sftp_root) == ["archive/" + KEY]
    assert real.read_bytes() == b"another upload's bytes"


def _seed_old(sftp_root: Path, data: bytes) -> Path:
    old = sftp_root / "archive" / KEY
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(data)
    return old


def test_replace_overwrites_an_existing_object_and_leaves_no_temporary(
    sftp_root: Path, tmp_path: Path
):
    """Item 76: ``moveto`` of the verified temporary over an existing key, on SFTP."""
    import hashlib

    old = _seed_old(sftp_root, b"older download")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"b" * 60_000)
    sha = _backend().replace(str(src), KEY)
    assert sha.sha256 == hashlib.sha256(src.read_bytes()).hexdigest()
    assert old.read_bytes() == src.read_bytes()
    assert _files(sftp_root) == ["archive/" + KEY]


def test_replace_that_fails_the_hash_leaves_the_old_object_and_no_temporary(
    sftp_root: Path, tmp_path: Path
):
    old = _seed_old(sftp_root, b"older download")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"b" * 60_000)
    flipped = tmp_path / "flipped.mp3"
    flipped.write_bytes(b"c" * 60_000)

    def corrupt_copy(args, timeout):
        args = list(args)
        if args[1] == "copyto" and args[2] == str(src):
            args[2] = str(flipped)  # same size, other bytes: only the hash can tell
        return _real_runner(args, timeout)

    assert _backend(corrupt_copy).replace(str(src), KEY) is None
    assert old.read_bytes() == b"older download"
    assert _files(sftp_root) == ["archive/" + KEY]


def test_replace_whose_move_is_refused_leaves_the_old_object_and_no_temporary(
    sftp_root: Path, tmp_path: Path
):
    old = _seed_old(sftp_root, b"older download")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"b" * 60_000)

    def refused_move(args, timeout):
        if args[1] == "moveto" and args[2].endswith(".upload"):
            return subprocess.CompletedProcess(args, 1, "", "move refused by the test")
        return _real_runner(args, timeout)

    assert _backend(refused_move).replace(str(src), KEY) is None
    assert old.read_bytes() == b"older download"
    assert _files(sftp_root) == ["archive/" + KEY]


def test_rclone_moves_over_an_existing_object_by_deleting_it_first(sftp_root: Path, tmp_path: Path):
    """The window ``replace`` has to survive: observed with rclone v1.75.2 on SFTP, ``moveto``
    onto an existing key logs the old object ``Deleted`` and only then ``Moved``."""
    import podcast_scraper.utils.storage_backend as sb

    _seed_old(sftp_root, b"older download")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"b" * 60_000)
    log: List[str] = []

    def spy(args, timeout):
        args = list(args)
        if args[1] == "moveto":
            args.insert(2, "-vv")
        done = sb._default_runner(args, timeout)
        if args[1] == "moveto":
            log.extend(done.stderr.splitlines())
        return done

    assert _backend(spy).replace(str(src), KEY) is not None
    deleted = next(i for i, line in enumerate(log) if "abcd1234.mp3: Deleted" in line)
    moved = next(i for i, line in enumerate(log) if "Moved (server-side)" in line)
    assert deleted < moved


def _delete_then_fail(fail_restore: bool):
    """A runner whose move of the temporary onto the key deletes the old object, through rclone
    (the server caches listings, so a delete on its disk is unseen), then fails; with
    ``fail_restore`` the move of the backup back fails too."""

    def run(args, timeout):
        args = list(args)
        if args[1] == "moveto" and args[2].endswith(".upload"):
            _real_runner([args[0], "deletefile", args[3]], timeout)
            return subprocess.CompletedProcess(args, 1, "", "connection lost after the delete")
        if args[1] == "moveto" and args[2].endswith(".backup") and fail_restore:
            return subprocess.CompletedProcess(args, 1, "", "connection lost again")
        return _real_runner(args, timeout)

    return run


def test_replace_whose_move_fails_after_the_delete_ends_with_the_old_bytes(
    sftp_root: Path, tmp_path: Path
):
    """The gap: the move deleted the old object, then failed. The backup restores it; nothing else
    is left in the archive."""
    old = _seed_old(sftp_root, b"older download")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"b" * 60_000)
    assert _backend(_delete_then_fail(False)).replace(str(src), KEY) is None
    assert old.read_bytes() == b"older download"
    assert _files(sftp_root) == ["archive/" + KEY]


def test_replace_whose_restore_also_fails_keeps_the_new_bytes_and_the_old_ones(
    sftp_root: Path, tmp_path: Path
):
    from podcast_scraper.utils.storage_backend import StorageBackendError

    old = _seed_old(sftp_root, b"older download")
    src = tmp_path / "s.mp3"
    src.write_bytes(b"b" * 60_000)
    with pytest.raises(StorageBackendError) as err:
        _backend(_delete_then_fail(True)).replace(str(src), KEY)
    assert not old.exists()
    upload = [f for f in _files(sftp_root) if f.endswith(".upload")]
    backup = [f for f in _files(sftp_root) if f.endswith(".backup")]
    assert len(upload) == 1 and len(backup) == 1
    assert (sftp_root / upload[0]).read_bytes() == src.read_bytes()
    assert (sftp_root / backup[0]).read_bytes() == b"older download"
    assert upload[0].split("/", 1)[1] in str(err.value) and backup[0].split("/", 1)[1] in str(
        err.value
    )
