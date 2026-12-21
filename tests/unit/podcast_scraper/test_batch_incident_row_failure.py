"""A batch recording one feed's failure goes on to the next feed when the incident's row cannot be
written, even under the strict setting (batch 3 item 46; database, 2026-12-12).

Item 46 makes the operations rows strict, since their readers moved to them. The per-feed handlers
of the multi-feed loops in ``cli.py`` and ``service.py`` write an incident while handling one feed's
failure; a raise there would end every remaining feed. They log the failed row and write the file
line instead."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List

import pytest

from podcast_scraper import cli, config, service
from podcast_scraper.db import engines, operations_rows
from podcast_scraper.db.corpus_writer import ENV_STRICT
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL
from podcast_scraper.rss.feeds_spec import RssFeedEntry

pytestmark = [pytest.mark.unit]

FEEDS = ["https://a.example/feed.xml", "https://b.example/feed.xml"]


@pytest.fixture
def database_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> Any:
        raise RuntimeError("the database is gone")

    monkeypatch.setenv(ENV_PIPELINE_RW_URL, "postgresql://nobody@127.0.0.1:1/none")
    monkeypatch.setenv(ENV_STRICT, "1")
    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    # The batch's start mark is a read, not the write under test.
    monkeypatch.setattr(operations_rows, "incident_high_water", lambda: None)
    operations_rows.OUTCOMES.clear()


def _first_feed_fails(ran: List[str]) -> Any:
    def run(cfg: config.Config) -> tuple[int, str]:
        ran.append(str(cfg.rss_url))
        if "a.example" in (cfg.rss_url or ""):
            raise RuntimeError("simulated feed failure")
        return (1, "ok")

    return run


def _incident_lines(corpus: Path) -> list[dict[str, Any]]:
    path = corpus / "corpus_incidents.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_cli_batch_goes_on_to_the_next_feed_when_the_incident_row_fails(
    database_down: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cli, "_validate_ffmpeg", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_validate_python_version", lambda *a, **k: None)
    ran: List[str] = []
    with caplog.at_level(logging.ERROR, logger=operations_rows.__name__):
        code = cli.main(
            [FEEDS[0], "--rss", FEEDS[1], "--output-dir", str(tmp_path), "--max-episodes", "1"],
            run_pipeline_fn=_first_feed_fails(ran),
        )
    assert code == 1
    assert ran == FEEDS
    [line] = _incident_lines(tmp_path)
    assert (line["scope"], line["feed_url"]) == ("feed", FEEDS[0])
    assert operations_rows.OUTCOMES["corpus_incidents"]["failed"] == 1
    assert any("corpus_incidents row not written" in r.getMessage() for r in caplog.records)


def test_the_service_batch_goes_on_to_the_next_feed_when_the_incident_row_fails(
    database_down: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: List[str] = []
    monkeypatch.setattr(service.workflow, "run_pipeline", _first_feed_fails(ran))
    monkeypatch.setattr(service.workflow, "apply_log_level", lambda *a, **k: None)
    cfg = config.Config(
        rss_urls=[RssFeedEntry(url=u) for u in FEEDS],
        output_dir=str(tmp_path),
        max_episodes=1,
        user_agent="test",
        timeout=30,
    )
    service.run(cfg)
    assert ran == FEEDS
    [line] = _incident_lines(tmp_path)
    assert (line["scope"], line["feed_url"]) == ("feed", FEEDS[0])
    assert operations_rows.OUTCOMES["corpus_incidents"]["failed"] == 1


def test_a_per_episode_incident_row_still_raises_under_the_strict_setting(
    database_down: None, tmp_path: Path
) -> None:
    from podcast_scraper.utils.corpus_incidents import append_corpus_incident

    with pytest.raises(RuntimeError, match="the database is gone"):
        append_corpus_incident(
            str(tmp_path / "corpus_incidents.jsonl"),
            scope="episode",
            category="hard",
            message="x",
            exception_type="X",
        )
