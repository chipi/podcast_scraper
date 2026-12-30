"""0097 on rows: a pipeline run left ``running`` after its job ended is closed as the job registry
closes one (``mark_job_runs_stale``), at the job's stored end; every other run is left as it is,
a dry run writes nothing, and undo restores the rows."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, Iterator, List, Optional

import pytest
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.engine import Engine

from podcast_scraper.db.ingestion_runs import mark_job_runs_stale
from podcast_scraper.db.schema import corpus_metadata, corpus_revision, ingestion_runs, jobs
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0097_job_ended_runs_closed as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    run_migration,
    undo_migration,
    UndoRefused,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

#: g95's run 9587: a nightly cancelled with exit 130 on 2026-12-10, its run left running.
ENDED = dt.datetime(2026, 12, 10, 6, 53, 18, tzinfo=dt.timezone.utc)
AFTER_CUT_OFF = m.CUT_OFF + dt.timedelta(hours=1)


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
    eng = create_engine(normalize_url(url))
    yield eng
    with eng.begin() as c:
        for table in reversed(corpus_metadata.sorted_tables):
            if table is corpus_revision:
                c.execute(corpus_revision.update().values(revision=0))
            else:
                c.execute(table.delete())
    eng.dispose()


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


def _job(c: Any, job_id: str, status: str, ended: Optional[dt.datetime]) -> None:
    c.execute(
        insert(jobs).values(natural_id=job_id, kind="pipeline", status=status, finished_at=ended)
    )


def _run(c: Any, natural_id: str, status: str = "running", job_kind: Optional[str] = None) -> int:
    statement = (
        insert(ingestion_runs)
        .values(natural_id=natural_id, status=status, job_kind=job_kind)
        .returning(ingestion_runs.c.run_id)
    )
    return int(c.execute(statement).scalar_one())


def _state(engine: Engine, run_id: int) -> Dict[str, Any]:
    with engine.connect() as c:
        row = c.execute(
            select(
                ingestion_runs.c.status, ingestion_runs.c.finished_at, ingestion_runs.c.summary
            ).where(ingestion_runs.c.run_id == run_id)
        ).one()
    return dict(row._mapping)


def _all(engine: Engine) -> List[str]:
    with engine.connect() as c:
        rows = c.execute(text("select to_jsonb(t) from corpus.ingestion_runs t")).scalars().all()
    return sorted(json.dumps(r, sort_keys=True, default=str) for r in rows)


def _apply(migrator: Engine, **kw: Any) -> Any:
    return run_migration(migrator, m.JobEndedRunsClosedMigration(), options={}, **kw)


@pytest.fixture
def runs(engine: Engine) -> Dict[str, int]:
    """One run of each shape: the 9587 case, and every run 0097 must leave alone."""
    with engine.begin() as c:
        _job(c, "job-cancelled", "cancelled", ENDED)
        _job(c, "job-live", "running", None)
        _job(c, "job-queued", "queued", None)
        _job(c, "job-recent", "failed", AFTER_CUT_OFF)
        _job(c, "job-noend", "stale", None)
        _job(c, "job-closed", "succeeded", ENDED)
        _job(c, "job-data", "succeeded", ENDED)
        # Not terminal, whatever its end says: the registry has not ended it.
        _job(c, "job-endedlive", "running", ENDED)
        return {
            "cancelled": _run(c, "job-cancelled:pod"),
            "live": _run(c, "job-live:pod"),
            "queued": _run(c, "job-queued"),
            "recent": _run(c, "job-recent:pod"),
            "noend": _run(c, "job-noend:pod"),
            "closed": _run(c, "job-closed:pod", status="succeeded"),
            "data": _run(c, "job-data:enrich:1", job_kind="enrich"),
            "orphan": _run(c, "no-such-job:pod"),
            "endedlive": _run(c, "job-endedlive:pod"),
            # A natural id that only starts like a job's id is not that job's run.
            "lookalike": _run(c, "job-cancelledX:pod"),
        }


def test_a_run_of_a_cancelled_job_is_closed_stale_at_the_job_s_end(
    engine: Engine, migrator: Engine, runs: Dict[str, int]
) -> None:
    out = _apply(migrator)
    assert out.result["verify"]["ok"] is True, out.result
    assert out.result["counts"]["runs_closed"] == 1
    after = _state(engine, runs["cancelled"])
    assert after == {"status": "stale", "finished_at": ENDED, "summary": None}


@pytest.mark.parametrize("status", ["succeeded", "failed", "cancelled", "stale"])
def test_each_terminal_job_s_run_is_closed_as_the_registry_closes_it(
    engine: Engine, migrator: Engine, status: str
) -> None:
    """The status is the registry's (``mark_job_runs_stale``, for every terminal job status), so a
    run 0097 closed reads as one the code closed."""
    with engine.begin() as c:
        _job(c, "job-a", status, ENDED)
        _job(c, "job-b", status, ENDED)
        by_migration, by_code = _run(c, "job-a:pod"), _run(c, "job-b:pod")
        mark_job_runs_stale(c, ["job-b"])
    _apply(migrator)
    assert _state(engine, by_migration)["status"] == _state(engine, by_code)["status"]
    assert _state(engine, by_migration)["finished_at"] == ENDED


@pytest.mark.parametrize(
    "shape",
    ["live", "queued", "recent", "noend", "closed", "data", "orphan", "lookalike", "endedlive"],
)
def test_every_other_run_is_left_as_it_is(
    engine: Engine, migrator: Engine, runs: Dict[str, int], shape: str
) -> None:
    before = _state(engine, runs[shape])
    _apply(migrator)
    assert _state(engine, runs[shape]) == before


def test_a_run_two_jobs_claim_is_counted_and_left(engine: Engine, migrator: Engine) -> None:
    """Which job's end is the run's own is not stored, so 0097 does not choose one."""
    with engine.begin() as c:
        _job(c, "job-x", "cancelled", ENDED)
        _job(c, "job-x:pod", "failed", ENDED)
        claimed = _run(c, "job-x:pod:1")
    before = _state(engine, claimed)
    out = _apply(migrator)
    assert out.result["counts"]["runs_of_several_jobs"] == 1
    assert out.result["counts"]["runs_closed"] == 0
    assert _state(engine, claimed) == before


@pytest.mark.parametrize(
    "live", [("running", None), ("queued", None), ("failed", AFTER_CUT_OFF), ("stale", None)]
)
def test_a_run_an_old_job_and_a_live_job_both_claim_is_left(
    engine: Engine, migrator: Engine, live: Any
) -> None:
    """A second job that claims the run and is not an old terminal one (running, queued, ended
    after the cut-off, or with no end) may still close it: 0097 leaves it, counted."""
    status, ended = live
    with engine.begin() as c:
        _job(c, "job-y", "cancelled", ENDED)
        _job(c, "job-y:pod", status, ended)
        claimed = _run(c, "job-y:pod:1")
    before = _state(engine, claimed)
    out = _apply(migrator)
    assert out.result["counts"]["runs_of_several_jobs"] == 1
    assert out.result["counts"]["runs_closed"] == 0
    assert _state(engine, claimed) == before
    with engine.connect() as c:
        assert m.closable_runs(c) == []


def test_a_dry_run_counts_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, runs: Dict[str, int]
) -> None:
    before = _all(engine)
    out = _apply(migrator, dry_run=True)
    assert out.result["counts"]["runs_closed"] == 1
    assert _all(engine) == before


def test_a_second_apply_finds_nothing_to_close(
    engine: Engine, migrator: Engine, runs: Dict[str, int]
) -> None:
    _apply(migrator)
    with engine.connect() as c:
        assert m.closable_runs(c) == []


def test_undo_restores_the_rows_exactly(
    engine: Engine, migrator: Engine, runs: Dict[str, int]
) -> None:
    before = _all(engine)
    _apply(migrator)
    assert _all(engine) != before
    undo_migration(migrator, m.MIGRATION_ID)
    assert _all(engine) == before


def test_verify_fails_while_a_closable_run_is_left(engine: Engine, runs: Dict[str, int]) -> None:
    with engine.connect() as c:
        ok, message = m.JobEndedRunsClosedMigration().verify_rows(c)
    assert ok is False and "1 run(s)" in message


def test_the_cut_off_is_a_fixed_time() -> None:
    """The dry run, the clone and prod judge the same rows: the cut-off is not the clock's."""
    assert m.CUT_OFF == dt.datetime(2026, 12, 28, tzinfo=dt.timezone.utc)


def test_undo_is_refused_and_restores_nothing_when_a_closed_run_changed(
    engine: Engine, migrator: Engine, runs: Dict[str, int]
) -> None:
    """All or nothing: a run changed after the apply (here, given a summary) refuses the undo, and
    every row stays as it is."""
    _apply(migrator)
    with engine.begin() as c:
        c.execute(
            ingestion_runs.update()
            .where(ingestion_runs.c.run_id == runs["cancelled"])
            .values(summary={"note": "written after 0097"})
        )
    after = _all(engine)
    with pytest.raises(UndoRefused):
        undo_migration(migrator, m.MIGRATION_ID)
    assert _all(engine) == after
