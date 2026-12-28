"""Missed slots run when the schedule entry asks (RFC-141 §7, phase 1a+): ``catch_up: N`` runs
the newest N slots that have no row, oldest first, each as attempt 1 of its own slot, after the
worker starts. Slots beyond N are reported, not run. The default, 0, runs none."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import job_runs
from podcast_scraper.extensions import DataJob, JobRun
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _schedule,
    _started,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

#: An hour after the 12-25 04:00 slot: five daily slots since the 12-20 row (12-21 to 12-25).
NOW = SLOT + timedelta(hours=1)
LAST_ROW = SLOT - timedelta(days=5)


def _schedule_text(catch_up: Any, *, enabled: bool = True) -> str:
    return (
        "data_jobs:\n"
        "  - name: daily-fetch\n"
        '    cron: "0 4 * * *"\n'
        "    kind: fetch\n"
        f"    catch_up: {catch_up}\n"
        f"    enabled: {str(enabled).lower()}\n"
    )


def _ran() -> tuple[list[str], Any]:
    seen: list[str] = []

    def run(job: JobRun) -> None:
        seen.append(job_runs.slot_iso(job.slot))

    return seen, run


def _start(
    tmp_path: Path, db: Engine, catch_up: Any, **kw: Any  # noqa: F811
) -> tuple[Any, list[str]]:
    seen, run = _ran()
    worker = _started(
        tmp_path,
        db,
        {"fetch": DataJob(run=run)},
        text=_schedule_text(catch_up, enabled=kw.pop("enabled", True)),
        clock=lambda: NOW,
    )
    assert worker.wait_catch_up(10.0)
    worker.stop()
    return worker, seen


def _done_row(db: Engine, slot: Any) -> None:  # noqa: F811
    nid = job_runs.attempt_natural_id("daily-fetch", slot, 1)
    job_runs.claim_attempt(
        db, nid, "fetch", {"entry": "daily-fetch", "slot": job_runs.slot_iso(slot)}
    )
    job_runs.end_attempt(db, nid, job_runs.SUCCEEDED)


def test_the_newest_n_missed_slots_run_oldest_first(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    _done_row(db, LAST_ROW)
    _worker, seen = _start(tmp_path, db, 3)
    assert seen == ["2026-12-23T04:00:00Z", "2026-12-24T04:00:00Z", "2026-12-25T04:00:00Z"]
    caught = [r for r in _rows(db) if r.summary.get("trigger") == "catch_up"]
    assert [r.summary["attempt"] for r in caught] == [1, 1, 1]
    reported = [
        json.loads(r.getMessage())
        for r in caplog.records
        if r.name == "podcast_scraper.events" and "beyond_catch_up" in r.getMessage()
    ]
    assert sorted(e["slot_at"] for e in reported) == [
        "2026-12-21T04:00:00Z",
        "2026-12-22T04:00:00Z",
    ]


def test_a_slot_with_a_row_is_not_run_again(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    _done_row(db, LAST_ROW)
    _done_row(db, SLOT - timedelta(days=1))
    _worker, seen = _start(tmp_path, db, 31)
    assert seen == ["2026-12-25T04:00:00Z"]


def test_catch_up_0_runs_nothing(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    _done_row(db, LAST_ROW)
    _worker, seen = _start(tmp_path, db, 0)
    assert seen == []


def test_a_disabled_entry_catches_up_nothing(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    _done_row(db, LAST_ROW)
    seen, run = _ran()
    text = (
        _schedule_text(3, enabled=False)
        + '  - name: other\n    cron: "0 5 * * *"\n    kind: fetch\n'
    )
    worker = _started(tmp_path, db, {"fetch": DataJob(run=run)}, text=text, clock=lambda: NOW)
    assert worker.wait_catch_up(10.0)
    worker.stop()
    assert seen == []


def test_an_entry_with_no_row_and_no_recorded_start_catches_up_nothing(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _worker, seen = _start(tmp_path, db, 5)
    assert seen == []


@pytest.mark.parametrize("bad", [-1, 32, "lots"])
def test_catch_up_is_0_to_31(tmp_path: Path, db: Engine, bad: Any) -> None:  # noqa: F811
    seen, run = _ran()
    worker = jobs_worker.JobsWorker(
        _schedule(tmp_path, _schedule_text(bad)),
        tmp_path,
        engine=lambda: db,
        jobs={"fetch": DataJob(run=run)},
        clock=lambda: NOW,
    )
    with pytest.raises(jobs_worker.WorkerRefused, match="catch_up"):
        worker.start()


def test_the_servers_schedule_refuses_catch_up() -> None:
    from podcast_scraper.server.scheduler import parse_scheduled_jobs, ScheduledJobsParseError

    text = 'scheduled_jobs:\n  - name: nightly\n    cron: "0 2 * * *"\n    catch_up: 3\n'
    with pytest.raises(ScheduledJobsParseError, match="catch_up is a data_jobs: setting"):
        parse_scheduled_jobs(text)
    assert parse_scheduled_jobs(text.replace("catch_up: 3", "catch_up: 0"))[0].catch_up == 0
