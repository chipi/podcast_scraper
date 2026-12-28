"""One data job after another (RFC-141 §7, phase 1a+): an entry with ``after: <entry>`` runs for
the same slot when its upstream's slot ends ``succeeded`` or ``skipped``, and gets a ``skipped``
row, not a run, when the upstream's slot ends ``failed`` with no attempt left or ``stale``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import job_runs
from podcast_scraper.extensions import DataJob, JobRun, JobSkipped
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _schedule,
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

CHAIN = """
data_jobs:
  - name: days
    cron: "0 4 * * *"
    kind: days
  - name: series
    after: days
    kind: series
  - name: heatwaves
    after: series
    kind: heatwaves
"""


def _recorder(order: list[str], kind: str, then: Any = None) -> DataJob:
    def run(job: JobRun) -> None:
        order.append(f"{job.name}@{job_runs.slot_iso(job.slot)}#{job.attempt}")
        if then is not None:
            then(job)

    return DataJob(run=run)


def _jobs(order: list[str], **override: DataJob) -> dict[str, DataJob]:
    jobs = {k: _recorder(order, k) for k in ("days", "series", "heatwaves")}
    jobs.update(override)
    return jobs


def _by_entry(db: Engine) -> dict[str, Any]:  # noqa: F811
    return {r.summary["entry"]: r for r in _rows(db)}


def test_a_chain_runs_in_order_for_the_same_slot(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    order: list[str] = []
    worker = _worker(tmp_path, db, _jobs(order), text=CHAIN, clock=lambda: SLOT)
    assert worker.run_once("days") == "succeeded"
    assert order == [
        "days@2026-12-25T04:00:00Z#1",
        "series@2026-12-25T04:00:00Z#1",
        "heatwaves@2026-12-25T04:00:00Z#1",
    ]
    rows = _by_entry(db)
    assert rows["series"].status == "succeeded"
    assert rows["series"].summary["trigger"] == "after"
    assert rows["series"].summary["after"] == job_runs.attempt_natural_id("days", SLOT, 1)


def test_a_skipped_upstream_still_runs_its_dependent(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    order: list[str] = []

    def nothing(_job: JobRun) -> None:
        raise JobSkipped("no new days")

    jobs = _jobs(order, days=_recorder(order, "days", nothing))
    worker = _worker(tmp_path, db, jobs, text=CHAIN, clock=lambda: SLOT)
    assert worker.run_once("days") == "skipped"
    assert [o.split("@")[0] for o in order] == ["days", "series", "heatwaves"]


def test_a_failed_upstream_records_its_dependents_as_skipped(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    order: list[str] = []

    def boom(_job: JobRun) -> None:
        raise RuntimeError("upstream 503")

    jobs = _jobs(order, days=_recorder(order, "days", boom))
    worker = _worker(tmp_path, db, jobs, text=CHAIN, clock=lambda: SLOT)
    assert worker.run_once("days") == "failed"
    assert [o.split("@")[0] for o in order] == ["days"]
    rows = _by_entry(db)
    assert (rows["series"].status, rows["series"].summary["end_reason"]) == (
        "skipped",
        "after days ended failed",
    )
    # A record, not a job's own skip: it passes down the chain unchanged, and nothing runs.
    assert (rows["heatwaves"].status, rows["heatwaves"].summary["end_reason"]) == (
        "skipped",
        "after days ended failed",
    )
    failed = [
        json.loads(r.getMessage())
        for r in caplog.records
        if r.name == "podcast_scraper.events" and "data_job.failed" in r.getMessage()
    ]
    assert [e["entry"] for e in failed] == ["days"]


def test_a_dependent_waits_for_the_upstreams_last_retry(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    order: list[str] = []
    tries: list[int] = []

    def flaky(job: JobRun) -> None:
        tries.append(job.attempt)
        if job.attempt == 1:
            raise RuntimeError("flaky")

    days = DataJob(run=_recorder(order, "days", flaky).run, max_attempts=2, backoff_s=0.0)
    worker = _worker(tmp_path, db, _jobs(order, days=days), text=CHAIN, clock=lambda: SLOT)
    worker._prepare()
    worker._open_engine()
    assert worker.run_attempt("days", "days", SLOT, 1) == "failed"
    assert jobs_worker_wait(worker)
    assert [o.split("#")[0] for o in order] == [
        "days@2026-12-25T04:00:00Z",
        "days@2026-12-25T04:00:00Z",
        "series@2026-12-25T04:00:00Z",
        "heatwaves@2026-12-25T04:00:00Z",
    ]
    assert _by_entry(db)["series"].summary["after"] == job_runs.attempt_natural_id("days", SLOT, 2)


def jobs_worker_wait(worker: Any, timeout: float = 10.0) -> bool:
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if len(_rows(worker._engine)) >= 4 and not worker.in_flight:
            return True
        time.sleep(0.05)
    return False


def test_once_on_a_dependent_uses_its_upstreams_cron(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    order: list[str] = []
    worker = _worker(tmp_path, db, _jobs(order), text=CHAIN, clock=lambda: SLOT)
    assert worker.run_once("series") == "succeeded"
    assert order == ["series@2026-12-25T04:00:00Z#1", "heatwaves@2026-12-25T04:00:00Z#1"]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (CHAIN.replace("after: series", "after: nowhere"), "after: nowhere"),
        (CHAIN.replace('cron: "0 4 * * *"', "after: heatwaves"), "cycle"),
        (
            CHAIN.replace("    after: days\n", '    after: days\n    cron: "0 5 * * *"\n'),
            "cron or after",
        ),
        (CHAIN.replace("    after: days\n", ""), "cron or after"),
        (CHAIN.replace("    after: days\n", "    after: days\n    catch_up: 2\n"), "catch_up"),
    ],
)
def test_a_bad_chain_refuses_the_schedule(
    tmp_path: Path, db: Engine, text: str, match: str  # noqa: F811
) -> None:
    worker = jobs_worker.JobsWorker(
        _schedule(tmp_path, text), tmp_path, engine=lambda: db, jobs=_jobs([]), clock=lambda: SLOT
    )
    with pytest.raises(jobs_worker.WorkerRefused, match=match):
        worker.start()


def test_the_servers_schedule_refuses_after() -> None:
    from podcast_scraper.server.scheduler import parse_scheduled_jobs, ScheduledJobsParseError

    text = "scheduled_jobs:\n  - name: nightly\n    after: other\n"
    with pytest.raises(ScheduledJobsParseError, match="after is a data_jobs: setting"):
        parse_scheduled_jobs(text)
