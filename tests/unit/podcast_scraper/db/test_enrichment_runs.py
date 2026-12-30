"""An enrichment run's ``enrichment_runs`` row (``db/enrichment_runs.py``), its import backfill
and the intents that read it (database, 2026-11-30: one row per run)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine

from podcast_scraper.db import engines, enrichment_runs, intents
from podcast_scraper.db.corpus_writer import ENV_STRICT, SyncFailed
from podcast_scraper.db.schema import enrichment_runs as runs_table
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, normalize_url
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit


@pytest.fixture
def db(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:  # noqa: F811
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    engines.reset_engines()
    enrichment_runs.OUTCOMES.clear()
    engine = create_engine(normalize_url(url))
    yield engine
    engine.dispose()
    engines.reset_engines()
    _empty_corpus(url)


def _summary(run_id: str = "job-1", status: str = "ok", **fields: Any) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "run_id": run_id,
        "parent_run_id": None,
        "profile": "cloud_balanced",
        "started_at": "2026-11-29T03:00:00Z",
        "finished_at": "2026-11-29T04:00:00Z",
        "duration_ms": 3_600_000,
        "status": status,
        "per_enricher": {
            "grounding_rate": {"status": "ok", "duration_ms": 10, "records_written": 3},
            "nli_contradiction": {"status": "failed", "duration_ms": 20, "retries": 2},
        },
        **fields,
    }


def _rows(engine: Engine) -> list[Any]:
    with engine.connect() as conn:
        return list(
            conn.execute(
                select(
                    runs_table.c.natural_id,
                    runs_table.c.status,
                    runs_table.c.finished_at,
                    runs_table.c.summary,
                ).order_by(runs_table.c.natural_id)
            ).all()
        )


def test_a_run_is_one_row_with_its_whole_summary_and_a_rerun_replaces_it(db: Engine) -> None:
    assert enrichment_runs.record_run(_summary()) == "written"
    [(natural_id, status, finished_at, summary)] = _rows(db)
    assert (natural_id, status, summary) == ("enrichment_run:job-1", "ok", _summary())
    assert finished_at == datetime(2026, 11, 29, 4, tzinfo=timezone.utc)
    assert enrichment_runs.record_run(_summary(status="partial")) == "written"
    [(_, status, _, summary)] = _rows(db)
    assert (status, summary["status"]) == ("partial", "partial")
    assert enrichment_runs.OUTCOMES == {"written": 2}


def test_the_newest_run_and_the_runs_since_a_time_read_back(db: Engine) -> None:
    enrichment_runs.record_run(_summary("old", finished_at="2026-11-20T00:00:00Z"))
    enrichment_runs.record_run(_summary("new", finished_at="2026-11-29T04:00:00Z"))
    with db.connect() as conn:
        newest = intents.newest_enrichment_run(conn)
        since = intents.enrichment_runs_since(conn, datetime(2026, 11, 25, tzinfo=timezone.utc))
    assert newest is not None and newest["natural_id"] == "enrichment_run:new"
    assert newest["summary"] == _summary("new", finished_at="2026-11-29T04:00:00Z")
    assert [r["natural_id"] for r in since] == ["enrichment_run:new"]


def test_a_run_with_a_naive_or_unreadable_end_is_timed_as_utc_or_at_its_write(db: Engine) -> None:
    """The rollup's window is ``enrichment_runs_since``'s cutoff on ``finished_at`` (in SQL), so
    a summary's bad timestamp is decided when the row is written: a naive end is UTC, one that does
    not parse (or none) is the write's time. Both runs are in a window that started before."""
    before = datetime.now(timezone.utc)
    enrichment_runs.record_run(_summary("naive", finished_at="2026-11-29T04:00:00"))
    enrichment_runs.record_run(_summary("garbage", finished_at="garbage"))
    enrichment_runs.record_run(_summary("none", finished_at=None))
    ends = {natural_id: finished_at for natural_id, _, finished_at, _ in _rows(db)}
    assert ends["enrichment_run:naive"] == datetime(2026, 11, 29, 4, tzinfo=timezone.utc)
    assert ends["enrichment_run:garbage"] >= before and ends["enrichment_run:none"] >= before
    with db.connect() as conn:
        since = intents.enrichment_runs_since(conn, before)
    assert [r["natural_id"] for r in since] == ["enrichment_run:garbage", "enrichment_run:none"]


def test_no_pipeline_url_writes_nothing_and_a_failure_raises_only_when_strict(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL)
    assert enrichment_runs.record_run(_summary()) == "not_configured"
    assert _rows(db) == []
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, "postgresql://nobody@127.0.0.1:1/none")
    engines.reset_engines()
    assert enrichment_runs.record_run(_summary()) == "failed"
    monkeypatch.setenv(ENV_STRICT, "1")
    with pytest.raises(SyncFailed):
        enrichment_runs.record_run(_summary())


def test_the_import_backfills_the_last_run_once_and_refuses_a_file_naming_none(
    db: Engine, tmp_path: Path
) -> None:
    enrichments = tmp_path / "enrichments"
    enrichments.mkdir()
    (enrichments / "run_summary.json").write_text(json.dumps(_summary("last")), "utf-8")
    with db.begin() as conn:
        assert enrichment_runs.import_run_summary(conn, tmp_path) == (1, [])
        assert enrichment_runs.import_run_summary(conn, tmp_path) == (0, [])
    [(natural_id, status, _, summary)] = _rows(db)
    assert (natural_id, status, summary) == ("enrichment_run:last", "ok", _summary("last"))
    (enrichments / "run_summary.json").write_text("{not json", "utf-8")
    with db.begin() as conn:
        written, refused = enrichment_runs.import_run_summary(conn, tmp_path)
    assert written == 0 and refused[0][0] == "enrichments/run_summary.json"
    (enrichments / "run_summary.json").write_text(json.dumps({"status": "ok"}), "utf-8")
    with db.begin() as conn:
        assert enrichment_runs.import_run_summary(conn, tmp_path) == (
            0,
            [("enrichments/run_summary.json", "names no run_id")],
        )
    with db.begin() as conn:
        assert enrichment_runs.import_run_summary(conn, tmp_path / "absent") == (0, [])
