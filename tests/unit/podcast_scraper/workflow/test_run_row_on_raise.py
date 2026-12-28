"""A pipeline run that raises after its row was opened closes it ``failed`` (batch 5: a nightly
job cancelled with exit 130 unwound through ``run_pipeline`` and left its row ``running``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import config, stage_hooks
from podcast_scraper.db import ingestion_runs
from podcast_scraper.workflow import orchestration

pytestmark = pytest.mark.unit

FEED = "https://example.com/feed.xml"


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    seen: list[tuple[str, ...]] = []

    def record(run_key: str, rss_url: Any, *, status: str, summary: Any = None) -> str:
        seen.append(("record", run_key, status))
        return "written"

    def fail(run_key: str, rss_url: Any) -> str:
        seen.append(("fail", run_key))
        return "written"

    monkeypatch.setattr(ingestion_runs, "record_run", record)
    monkeypatch.setattr(ingestion_runs, "fail_running_run", fail, raising=False)
    monkeypatch.setattr(orchestration, "_corpus_deferred", lambda *a, **k: None)
    return seen


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, **kw: Any) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise error

    monkeypatch.setattr(orchestration, "_fetch_and_prepare_episodes", boom)
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path), run_id="job-1", **kw)
    with pytest.raises(type(error)):
        orchestration.run_pipeline(cfg)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(130), RuntimeError("feed")])
def test_a_run_that_raises_closes_its_row_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, ...]],
    error: BaseException,
) -> None:
    _run(tmp_path, monkeypatch, error)
    assert calls == [("record", "job-1", "running"), ("fail", "job-1")]


def test_a_dry_run_that_raises_has_no_row_to_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, ...]]
) -> None:
    _run(tmp_path, monkeypatch, RuntimeError("feed"), dry_run=True)
    assert calls == []


def test_the_run_still_raises_when_closing_its_row_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, ...]]
) -> None:
    def broken(run_key: str, rss_url: Any) -> str:
        raise RuntimeError("close failed")

    monkeypatch.setattr(ingestion_runs, "fail_running_run", broken, raising=False)
    _run(tmp_path, monkeypatch, KeyboardInterrupt())


def test_a_hook_raising_at_the_start_closes_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, ...]]
) -> None:
    def started(_cfg: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(stage_hooks, "run_started", started)
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path), run_id="job-1")
    with pytest.raises(KeyboardInterrupt):
        orchestration.run_pipeline(cfg)
    assert calls[-1] == ("fail", "job-1")
