"""A run that raises closes its own row: ``ingestion_runs.fail_running_run`` (batch 5: a nightly
job cancelled with exit 130 left its last feed's row ``running`` for 18 days on g95, run 9587).
It closes only a row still ``running``, so an end already written is never overwritten."""

from __future__ import annotations

from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.engine import Engine

from podcast_scraper.db import engines, ingestion_runs
from podcast_scraper.db.schema import ingestion_runs as runs_table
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


def _status(engine: Engine) -> dict[str, Any]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(runs_table.c.natural_id, runs_table.c.status, runs_table.c.finished_at)
        ).all()
    return {n: (s, f is not None) for n, s, f in rows}


def test_a_running_row_is_closed_failed_with_its_end(db: Engine) -> None:
    ingestion_runs.record_run("job-1", FEED, status=ingestion_runs.RUNNING)
    [natural_id] = _status(db)
    assert ingestion_runs.fail_running_run("job-1", FEED) == "written"
    assert _status(db) == {natural_id: ("failed", True)}


def test_an_end_already_written_is_kept(db: Engine) -> None:
    ingestion_runs.record_run("job-1", FEED, status=ingestion_runs.SUCCEEDED, summary={"m": 1})
    [natural_id] = _status(db)
    assert ingestion_runs.fail_running_run("job-1", FEED) == "unchanged"
    assert _status(db) == {natural_id: ("succeeded", True)}


def test_only_that_runs_row_is_closed(db: Engine) -> None:
    ingestion_runs.record_run("job-1", FEED, status=ingestion_runs.RUNNING)
    ingestion_runs.record_run("job-2", FEED, status=ingestion_runs.RUNNING)
    ingestion_runs.record_run("job-1", None, status=ingestion_runs.RUNNING)
    ingestion_runs.fail_running_run("job-1", FEED)
    got = _status(db)
    assert sorted(s for s, _f in got.values()) == ["failed", "running", "running"]
    assert got["job-1"] == ("running", False), "the run with no feed is another row"


def test_a_data_jobs_row_is_left_alone(db: Engine) -> None:
    with db.begin() as conn:
        conn.execute(insert(runs_table).values(natural_id="job-1", status="running", job_kind="x"))
    assert ingestion_runs.fail_running_run("job-1", None) == "unchanged"
    assert _status(db) == {"job-1": ("running", False)}


def test_no_database_is_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    engines.reset_engines()
    assert ingestion_runs.fail_running_run("job-1", FEED) == "not_configured"


def test_a_failure_to_write_is_counted_and_not_raised(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> Any:
        raise RuntimeError("database down")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    ingestion_runs.OUTCOMES.clear()
    assert ingestion_runs.fail_running_run("job-1", FEED) == "failed"
    assert ingestion_runs.OUTCOMES["failed"] == 1
