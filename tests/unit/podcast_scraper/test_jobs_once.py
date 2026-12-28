"""``jobs once``: one attempt of a schedule entry now, by hand, in the same run record.

A hand run (a provider down at the slot and back an hour later, an operator testing a job) is the
slot's next attempt: its row sits beside the scheduled attempts, numbered after them, and says
``trigger: hand``. It runs in the foreground and sets no retry timer, so the command's exit says
how the attempt ended.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from datetime import datetime, timedelta, timezone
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
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

#: Between the 04:00 slot and the next one.
NOW = SLOT + timedelta(hours=3)


def _ok(run: JobRun) -> None:
    run.record({"fetched": 1})


def _boom(run: JobRun) -> None:
    raise RuntimeError("upstream 503")


def _jobs(run: Any = _ok) -> dict[str, DataJob]:
    return {"fetch": DataJob(run=run, max_attempts=3, backoff_s=0.01)}


def _once(tmp_path: Path, db: Engine, entry: str, **kw: Any) -> str:  # noqa: F811
    worker = _worker(tmp_path, db, _jobs(kw.pop("run", _ok)), clock=lambda: NOW)
    return str(worker.run_once(entry, **kw))


def test_a_hand_run_is_the_latest_slots_first_attempt_when_it_has_none(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    assert _once(tmp_path, db, "daily-fetch") == "succeeded"
    [row] = _rows(db)
    assert row.natural_id == job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    assert row.status == "succeeded"
    assert row.summary["trigger"] == "hand"
    assert row.summary["counts"] == {"fetched": 1}


def test_a_hand_run_after_a_failed_attempt_is_the_slots_next_attempt(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    first = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    job_runs.claim_attempt(db, first, "fetch", {"attempt": 1})
    job_runs.end_attempt(db, first, job_runs.FAILED)

    assert _once(tmp_path, db, "daily-fetch") == "succeeded"
    rows = {r.natural_id: r for r in _rows(db)}
    second = job_runs.attempt_natural_id("daily-fetch", SLOT, 2)
    assert list(rows) == [first, second]
    assert rows[second].summary["attempt"] == 2
    assert rows[second].summary["first_attempt"] == first


def test_a_failed_hand_run_sets_no_retry(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    assert _once(tmp_path, db, "daily-fetch", run=_boom) == "failed"
    [row] = _rows(db)
    assert row.status == "failed"
    assert row.summary["error"]["type"] == "RuntimeError"


def test_a_hand_run_of_a_named_slot(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    earlier = SLOT - timedelta(days=2)
    assert _once(tmp_path, db, "daily-fetch", slot=earlier) == "succeeded"
    [row] = _rows(db)
    assert row.natural_id == job_runs.attempt_natural_id("daily-fetch", earlier, 1)


def test_a_disabled_entry_can_be_run_by_hand(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    assert _once(tmp_path, db, "paused") == "succeeded"


def test_an_entry_the_schedule_does_not_name_is_refused(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    with pytest.raises(jobs_worker.WorkerRefused, match="no-such-entry"):
        _once(tmp_path, db, "no-such-entry")
    assert _rows(db) == []


def _cli(tmp_path: Path, db: Engine, run: Any, *extra: str) -> int:  # noqa: F811
    args = jobs_worker.parse_jobs_argv(
        [
            "once",
            "--schedule",
            str(_schedule(tmp_path)),
            "--corpus-root",
            str(tmp_path),
            *extra,
        ]
    )
    assert isinstance(args, argparse.Namespace)
    with pytest.MonkeyPatch.context() as mp:
        from podcast_scraper import extensions

        mp.setattr(extensions, "data_jobs", lambda: _jobs(run))
        return jobs_worker.run_jobs_cli(
            args, logging.getLogger("t"), engine=lambda: db, install_signals=False
        )


def test_the_command_exits_by_how_the_attempt_ended(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    slot = "2026-12-20T04:00:00Z"
    assert _cli(tmp_path, db, _ok, "--entry", "daily-fetch", "--slot", slot) == 0
    assert _cli(tmp_path, db, _boom, "--entry", "daily-fetch", "--slot", slot) == 1
    assert _cli(tmp_path, db, _ok, "--entry", "no-such-entry") == 2
    ids = [r.natural_id for r in _rows(db)]
    assert ids == [
        job_runs.attempt_natural_id(
            "daily-fetch", datetime(2026, 12, 20, 4, tzinfo=timezone.utc), n
        )
        for n in (1, 2)
    ]


def test_a_slot_that_is_not_an_iso_time_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        jobs_worker.parse_jobs_argv(
            ["once", "--schedule", "s", "--corpus-root", "c", "--entry", "e", "--slot", "yesterday"]
        )


def test_a_slot_the_cron_never_fires_is_refused(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    with pytest.raises(jobs_worker.WorkerRefused, match="not a slot of daily-fetch"):
        _once(tmp_path, db, "daily-fetch", slot=SLOT + timedelta(minutes=30))
    assert _rows(db) == []


def test_the_next_attempt_counts_only_that_entrys_slot(db: Engine) -> None:  # noqa: F811
    assert job_runs.next_attempt(db, "daily-fetch", SLOT) == 1
    for entry, slot, n in (
        ("daily-fetch", SLOT, 1),
        ("daily-fetch", SLOT, 3),
        ("daily-fetch", SLOT + timedelta(days=1), 7),
        ("daily-fetch-2", SLOT, 9),
    ):
        job_runs.claim_attempt(db, job_runs.attempt_natural_id(entry, slot, n), "fetch", {})
    assert job_runs.next_attempt(db, "daily-fetch", SLOT) == 4


def test_sigterm_stops_a_hand_run_and_closes_its_row_stale(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    after: list[str] = []

    def _signalled(run: JobRun) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(1000):
            time.sleep(0.01)
        after.append("ran on")

    args = jobs_worker.parse_jobs_argv(
        ["once", "--schedule", str(_schedule(tmp_path)), "--corpus-root", str(tmp_path)]
        + ["--entry", "daily-fetch"]
    )
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with pytest.MonkeyPatch.context() as mp:
            from podcast_scraper import extensions

            mp.setattr(extensions, "data_jobs", lambda: _jobs(_signalled))
            with pytest.raises(SystemExit) as exited:
                jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db)
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    assert exited.value.code == jobs_worker.EXIT_SIGNAL
    assert after == []
    [row] = _rows(db)
    assert row.status == "stale"
    assert row.summary["ended_by"] == "signal"
