"""The test suite must exercise the code of the checkout it lives in, not whatever the venv's
editable install points at (a git worktree shares the main checkout's venv)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import podcast_scraper

pytestmark = pytest.mark.unit


def test_podcast_scraper_is_imported_from_this_checkout() -> None:
    src = (Path(__file__).resolve().parents[2] / "src").resolve()
    assert Path(podcast_scraper.__file__).resolve().is_relative_to(src)


def test_a_subprocess_imports_podcast_scraper_from_this_checkout() -> None:
    """A CLI test runs ``python -m podcast_scraper.cli`` in a child process, which reads no
    ``pytest.pythonpath``: without this checkout's ``src`` on ``PYTHONPATH`` it ran the code of
    the worktree the editable install points at (a gates-changed run, 2026-12-01)."""
    src = (Path(__file__).resolve().parents[2] / "src").resolve()
    out = subprocess.run(
        [sys.executable, "-c", "import podcast_scraper; print(podcast_scraper.__file__)"],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ.copy(),
        cwd="/",
    ).stdout.strip()
    assert Path(out).resolve().is_relative_to(src), out
