"""A data job can end ``skipped`` with a reason: it ran its check and had nothing to do, or a
precondition was not met (batch 5 row 17, the extension owner's A5).

A skip is neither a success nor a failure: no retry follows, no ``data_job.failed`` event fires,
and the row says why.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pytest
from sqlalchemy import update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from podcast_scraper import jobs_worker
from podcast_scraper.db import job_runs
from podcast_scraper.db.schema import ingestion_runs as runs_table
from podcast_scraper.extensions import DataJob, JobRun, JobSkipped
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _schedule,
    _started,
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit


def _nothing_new(run: JobRun) -> None:
    run.record({"checked": 1})
    raise JobSkipped("upstream has no new filings since 2026-12-24")


def test_a_skipped_attempt_writes_skipped_and_its_reason(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=_nothing_new)}, clock=lambda: SLOT)
    assert worker.run_once("daily-fetch") == "skipped"
    [row] = _rows(db)
    assert row.status == "skipped"
    assert row.finished_at is not None
    assert row.summary["end_reason"] == "upstream has no new filings since 2026-12-24"
    assert row.summary["counts"] == {"checked": 1}
    [listed] = job_runs.list_attempts(db, status="skipped")
    assert listed["end_reason"] == "upstream has no new filings since 2026-12-24"


def test_a_skip_is_not_retried_and_fires_no_failure_event(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    jobs = {"fetch": DataJob(run=_nothing_new, max_attempts=3, backoff_s=0.01)}
    worker = _started(tmp_path, db, jobs)
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "skipped"
        time.sleep(0.2)
    finally:
        worker.stop()
    assert [r.status for r in _rows(db)] == ["skipped"]
    events = [
        json.loads(r.getMessage())["event_type"]
        for r in caplog.records
        if r.name == "podcast_scraper.events"
    ]
    assert "data_job.failed" not in events


def test_a_long_reason_is_cut(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    def _long(run: JobRun) -> None:
        raise JobSkipped("x" * 2000)

    worker = _worker(tmp_path, db, {"fetch": DataJob(run=_long)}, clock=lambda: SLOT)
    assert worker.run_once("daily-fetch") == "skipped"
    [row] = _rows(db)
    assert len(row.summary["end_reason"]) <= 500


def test_a_skip_needs_a_reason() -> None:
    with pytest.raises(ValueError):
        JobSkipped("  ")


def test_a_hand_run_that_skips_exits_0(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    args = jobs_worker.parse_jobs_argv(
        ["once", "--schedule", str(_schedule(tmp_path)), "--corpus-root", str(tmp_path)]
        + ["--entry", "daily-fetch", "--slot", "2026-12-25T04:00:00Z"]
    )
    with pytest.MonkeyPatch.context() as mp:
        from podcast_scraper import extensions

        mp.setattr(extensions, "data_jobs", lambda: {"fetch": DataJob(run=_nothing_new)})
        code = jobs_worker.run_jobs_cli(
            args, logging.getLogger("t"), engine=lambda: db, install_signals=False
        )
    assert code == 0


def test_the_table_shows_a_skips_reason(
    tmp_path: Path, db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=_nothing_new)}, clock=lambda: SLOT)
    worker.run_once("daily-fetch")
    args = jobs_worker.parse_jobs_argv(["list", "--status", "skipped"])
    assert jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db) == 0
    [_header, line] = capsys.readouterr().out.splitlines()
    assert "skipped" in line.split()
    assert line.endswith("upstream has no new filings since 2026-12-24")


def test_only_a_job_row_with_a_reason_can_be_skipped(db: Engine) -> None:  # noqa: F811
    nid = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    job_runs.claim_attempt(db, nid, "fetch", {})
    with pytest.raises(IntegrityError):
        with db.begin() as conn:
            conn.execute(
                update(runs_table).where(runs_table.c.natural_id == nid).values(status="skipped")
            )
