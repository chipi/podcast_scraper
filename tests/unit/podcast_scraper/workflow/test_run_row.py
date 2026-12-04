"""The run's ``ingestion_runs`` row from the pipeline: opened at its start, closed with its
``run.json``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from podcast_scraper import config
from podcast_scraper.db import ingestion_runs
from podcast_scraper.workflow import orchestration

pytestmark = pytest.mark.unit

FEED = "https://example.com/feed.xml"


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def record(run_key: str, rss_url: Any, *, status: str, summary: Any = None) -> str:
        calls.append((run_key, rss_url, status, summary))
        return "written"

    monkeypatch.setattr(ingestion_runs, "record_run", record)
    return calls


def _cfg(tmp_path: Path, **kw: Any) -> config.Config:
    return config.Config(rss=FEED, output_dir=str(tmp_path), **kw)


def test_the_run_key_is_the_run_id_else_the_run_directory(tmp_path: Path) -> None:
    run_dir = str(tmp_path / "feeds" / "show" / "run_20261129-120000") + "/"
    assert orchestration._run_key(_cfg(tmp_path, run_id="job-1"), run_dir) == "job-1"
    assert orchestration._run_key(_cfg(tmp_path), run_dir) == "run_20261129-120000"


def test_the_run_is_opened_running_and_a_dry_run_has_no_row(
    tmp_path: Path, recorded: list[tuple[Any, ...]]
) -> None:
    orchestration._open_run_row(_cfg(tmp_path, run_id="job-1"), str(tmp_path))
    orchestration._open_run_row(_cfg(tmp_path, run_id="job-2", dry_run=True), str(tmp_path))
    assert recorded == [("job-1", FEED, "running", None)]


def test_the_run_is_closed_with_the_run_json_body(
    tmp_path: Path, recorded: list[tuple[Any, ...]]
) -> None:
    metrics = MagicMock(spec=["finish"])
    metrics.finish.return_value = {"errors_total": 1, "run_duration_seconds": 3.0}
    path = orchestration._finalize_run_summary(
        _cfg(tmp_path, run_id="job-1"), None, metrics, str(tmp_path)
    )
    assert path is not None
    [(run_key, rss_url, status, summary)] = recorded
    assert (run_key, rss_url, status) == ("job-1", FEED, "failed")
    assert summary == json.loads(Path(path).read_text(encoding="utf-8"))


def test_a_dry_run_closes_no_row(tmp_path: Path, recorded: list[tuple[Any, ...]]) -> None:
    cfg = _cfg(tmp_path, run_id="job-1", dry_run=True)
    assert orchestration._finalize_run_summary(cfg, None, MagicMock(), str(tmp_path)) is None
    assert recorded == []
