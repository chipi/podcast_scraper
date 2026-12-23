"""``archive strays`` against REAL rclone on a ``local`` remote (#216): the listing names the old
``.partial`` and ``.upload`` objects only, list-only deletes nothing, and ``--apply`` deletes
exactly what was listed."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

if shutil.which("rclone") is None:
    pytest.skip("rclone binary not on PATH", allow_module_level=True)


def _put(root: Path, rel: str, data: bytes, age_s: float) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    when = time.time() - age_s
    os.utime(path, (when, when))
    return path


def test_strays_lists_old_leftovers_and_apply_removes_only_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("RCLONE_CONFIG_LOCALARCHIVE_TYPE", "local")
    from podcast_scraper.archive.cli_handlers import parse_archive_argv, run_archive

    cold = tmp_path / "cold"
    day = 24 * 3600
    real = _put(cold, "sha256/aa/bb/real.mp3", b"audio", 3 * day)
    old_partial = _put(cold, "sha256/aa/bb/real.mp3.931ee77b.abc1234.partial", b"half", 2 * day)
    old_upload = _put(cold, "sha256/cc/dd/other.mp3.1a2b3c4d.upload", b"temp", 2 * day)
    new_partial = _put(cold, "sha256/cc/dd/other.mp3.0a9a838d.def5678.partial", b"live", 60)
    argv = ["strays", "--rclone-remote", "localarchive", "--base-path", str(cold)]

    assert run_archive(parse_archive_argv(argv)) == 0
    listed = capsys.readouterr().out
    assert "2 stray object(s), 8 bytes" in listed and "1 newer kept" in listed
    assert all(p.exists() for p in (real, old_partial, old_upload, new_partial))

    assert run_archive(parse_archive_argv(argv + ["--apply"])) == 0
    assert "removed 2, failed 0" in capsys.readouterr().out
    assert sorted(p.name for p in cold.rglob("*") if p.is_file()) == sorted(
        [real.name, new_partial.name]
    )
