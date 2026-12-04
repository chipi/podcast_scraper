"""A pipeline run's ``ingestion_runs`` row (``db/ingestion_runs.py``)."""

from __future__ import annotations

from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import engines, ingestion_runs
from podcast_scraper.db.corpus_writer import ENV_STRICT, SyncFailed
from podcast_scraper.db.schema import ingestion_runs as runs_table, jobs, sources
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, normalize_url
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

FEED = "https://example.com/feed.xml"


@pytest.fixture
def db(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:  # noqa: F811
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    engines.reset_engines()
    ingestion_runs.OUTCOMES.clear()
    engine = create_engine(normalize_url(url))
    yield engine
    engine.dispose()
    engines.reset_engines()
    _empty_corpus(url)


def _rows(engine: Engine) -> list[Any]:
    with engine.connect() as conn:
        return list(
            conn.execute(
                select(
                    runs_table.c.natural_id,
                    runs_table.c.status,
                    runs_table.c.source_id,
                    runs_table.c.summary,
                    runs_table.c.finished_at,
                ).order_by(runs_table.c.natural_id)
            ).all()
        )


def _summary(**metrics: Any) -> dict[str, Any]:
    return {"schema_version": "1.0.0", "run_id": "job-1", "metrics": {"errors_total": 0, **metrics}}


def test_a_run_is_running_from_its_start_then_closed_with_its_summary(db: Engine) -> None:
    source = ingestion_runs.run_source_natural_id(FEED)
    assert source and source.startswith("podcast:")
    assert ingestion_runs.record_run("job-1", FEED, status=ingestion_runs.RUNNING) == "written"
    [(natural_id, status, source_id, summary, finished_at)] = _rows(db)
    assert (natural_id, status, source_id, summary, finished_at) == (
        f"job-1:{source}",
        "running",
        None,
        None,
        None,
    )
    body = _summary(run_duration_seconds=12.5)
    status = ingestion_runs.summary_status(body)
    assert ingestion_runs.record_run("job-1", FEED, status=status, summary=body) == "written"
    [(natural_id, status, _source_id, summary, finished_at)] = _rows(db)
    assert (status, summary) == ("succeeded", body)
    assert finished_at is not None
    assert ingestion_runs.OUTCOMES == {"written": 2}


def test_the_run_takes_its_feeds_source_row_when_there_is_one(db: Engine) -> None:
    source = ingestion_runs.run_source_natural_id(FEED)
    with db.begin() as conn:
        source_id = conn.execute(
            insert(sources)
            .values(natural_id=source, content_type="podcast_episode", title="A show")
            .returning(sources.c.source_id)
        ).scalar_one()
    ingestion_runs.record_run("job-1", FEED, status=ingestion_runs.RUNNING)
    assert _rows(db)[0].source_id == source_id


def test_each_feed_of_a_job_is_its_own_row_and_a_run_with_no_feed_is_its_key(db: Engine) -> None:
    ingestion_runs.record_run("job-1", FEED, status=ingestion_runs.RUNNING)
    ingestion_runs.record_run("job-1", "https://example.org/other.xml", status="running")
    ingestion_runs.record_run("run_20261129-120000", None, status="running")
    ids = [r.natural_id for r in _rows(db)]
    assert len(ids) == 3 and "run_20261129-120000" in ids
    assert len({i for i in ids if i.startswith("job-1:podcast:")}) == 2


@pytest.mark.parametrize(
    "body",
    [_summary(errors_total=2), {**_summary(), "failure_summary": {"total_failed": 1}}],
    ids=["errors", "failures"],
)
def test_a_run_with_errors_or_failures_is_failed(body: dict[str, Any]) -> None:
    assert ingestion_runs.summary_status(body) == "failed"
    assert ingestion_runs.summary_status(_summary()) == "succeeded"
    assert ingestion_runs.summary_status({}) == "succeeded"


def test_no_database_is_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    ingestion_runs.OUTCOMES.clear()
    assert ingestion_runs.record_run("job-1", FEED, status="running") == "not_configured"


def test_a_status_outside_the_set_is_refused_by_the_database(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ingestion_runs.record_run("job-1", FEED, status="sucess") == "failed"
    assert _rows(db) == []
    monkeypatch.setenv(ENV_STRICT, "1")
    with pytest.raises(SyncFailed, match="job-1"):
        ingestion_runs.record_run("job-1", FEED, status="sucess")
    with pytest.raises(IntegrityError, match="jobs_status_check"):
        with db.begin() as conn:
            conn.execute(insert(jobs).values(natural_id="j", kind="corpus_reindex", status="done"))


def test_a_summary_value_json_cannot_encode_is_stored_as_run_json_stores_it(db: Engine) -> None:
    from datetime import datetime, timezone
    from pathlib import Path

    when = datetime(2026, 11, 29, 21, 0, tzinfo=timezone.utc)
    body = {**_summary(), "manifest": {"started": when, "output_dir": Path("/corpus/run_1")}}
    status = ingestion_runs.summary_status(body)
    assert ingestion_runs.record_run("job-1", FEED, status=status, summary=body) == "written"
    [row] = _rows(db)
    assert (row.status, row.summary["manifest"]) == (
        "succeeded",
        {"started": str(when), "output_dir": "/corpus/run_1"},
    )
