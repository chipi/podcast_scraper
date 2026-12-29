"""A remote with no section in rclone's config fails the upload at once (batch 5 row 66).

Ingestion's Night C (2026-12-29) ran on a box with no rclone config. Each episode's upload logged
rclone's "didn't find section in config file", then waited out the 60 s and 300 s backoff of two
more attempts, about 6 min, before the audio cache gave up. A missing section is a configuration
error no retry can fix; a transient failure keeps its backoff.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import List, Sequence

import pytest

from podcast_scraper.utils import storage_backend
from podcast_scraper.utils.storage_backend import RcloneStorageBackend

pytestmark = pytest.mark.unit

KEY = "sha256/ab/cd/abcd1234.mp3"
# What rclone v1.75.2 prints with RCLONE_CONFIG pointing at an empty file (both exit 1).
NO_SECTION_COPY = (
    "2026/12/29 22:11:59 CRITICAL: Failed to create file system for destination "
    '"audioarchive:sha256/ab/": didn\'t find section in config file ("audioarchive")'
)
NO_SECTION_LIST = (
    "2026/12/29 22:11:59 CRITICAL: Failed to create file system for "
    '"audioarchive:sha256/ab": didn\'t find section in config file ("audioarchive")'
)


class _Rclone:
    def __init__(self, copy_stderr: str) -> None:
        self.copy_stderr = copy_stderr
        self.calls: List[List[str]] = []

    def __call__(self, args: Sequence[str], timeout: int) -> "subprocess.CompletedProcess":
        args = list(args)
        self.calls.append(args)
        stderr = self.copy_stderr if args[1] == "copyto" else NO_SECTION_LIST
        return subprocess.CompletedProcess(args, 1, "", stderr)


def _upload(tmp_path: Path, runner: _Rclone, slept: List[float]) -> bool:
    src = tmp_path / "a.mp3"
    src.write_bytes(b"a" * 100)
    be = RcloneStorageBackend("audioarchive", "", runner=runner, sleep=slept.append)
    return be.upload(str(src), KEY)


def test_a_missing_config_section_fails_the_upload_once_with_no_backoff(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runner = _Rclone(NO_SECTION_COPY)
    slept: List[float] = []
    with caplog.at_level(logging.ERROR, logger=storage_backend.logger.name):
        assert _upload(tmp_path, runner, slept) is False
    assert slept == []
    assert sum(1 for c in runner.calls if c[1] == "copyto") == 1
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("not configured" in m and "audioarchive" in m for m in errors), errors
    assert not any("failed after" in m for m in errors), errors


def test_a_transient_failure_keeps_its_retries_and_backoff(tmp_path: Path) -> None:
    runner = _Rclone("connection reset by peer")
    slept: List[float] = []
    assert _upload(tmp_path, runner, slept) is False
    assert slept == list(storage_backend.UPLOAD_BACKOFF_S)
    copies = sum(1 for c in runner.calls if c[1] == "copyto")
    assert copies == storage_backend.UPLOAD_ATTEMPTS
