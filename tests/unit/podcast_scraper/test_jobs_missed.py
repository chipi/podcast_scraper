"""Every slot a schedule should have run ends with a row (batch 5): for every entry in a chain, the
slot ran, was skipped, or is recorded ``missed`` with its reason, and each missed row emits one
``pipeline_run.skipped`` event that names it. Nothing a worker could not run is lost silently.

The four ways a slot was lost: a retry lost with its process, an interrupted slot behind a newer
one, a fire the scheduler refused or coalesced while the previous run ran, and slots that came
while the worker was down."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from podcast_scraper.db import job_runs
from podcast_scraper.extensions import DataJob, JobRun
from tests.unit.podcast_scraper.test_jobs_after import CHAIN
from tests.unit.podcast_scraper.test_jobs_interrupted import _row
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _started,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

DAY = timedelta(days=1)
NOW = SLOT + timedelta(hours=1)


def _missed(db: Engine) -> dict[str, tuple[str, str]]:  # noqa: F811
    """Each missed row's ``natural_id``: its reason and its summary's trigger."""
    with db.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT natural_id, end_reason, summary->>'trigger' FROM corpus.ingestion_runs"
                " WHERE status = 'missed' ORDER BY natural_id"
            )
        ).all()
    return {nid: (reason, trigger) for nid, reason, trigger in rows}


def _events(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    """The ``pipeline_run.skipped`` events for slots up to the tests' clock. The scheduler's own
    start report reads the real clock, days after ``NOW``, and reports its latest slot; in a
    running worker both clocks are the same and the worker has marked every slot up to now."""
    out = []
    for r in caplog.records:
        if r.name == "podcast_scraper.events" and "pipeline_run.skipped" in r.getMessage():
            event = json.loads(r.getMessage())
            if event["slot_at"] <= job_runs.slot_iso(NOW):
                out.append(event)
    return out


def _order_jobs(order: list[str], **kw: Any) -> dict[str, DataJob]:
    def run(job: JobRun) -> None:
        order.append(f"{job.name}@{job_runs.slot_iso(job.slot)}#{job.attempt}")

    return {k: DataJob(run=run, **kw) for k in ("days", "series", "heatwaves")}


def _start(
    tmp_path: Path, db: Engine, schedule: str, *, clock: Any = None, **kw: Any  # noqa: F811
) -> list[str]:
    order: list[str] = []
    worker = _started(
        tmp_path, db, _order_jobs(order, **kw), text=schedule, clock=clock or (lambda: NOW)
    )
    assert worker.wait_catch_up(10.0)
    worker.stop()
    return order


def _nid(entry: str, slot: datetime, attempt: int = 1) -> str:
    return job_runs.attempt_natural_id(entry, slot, attempt)


def _ended_ago(db: Engine, natural_id: str, seconds: float) -> None:  # noqa: F811
    with db.begin() as conn:
        conn.execute(
            text(
                "UPDATE corpus.ingestion_runs SET finished_at = now() - make_interval(secs => :s)"
                " WHERE natural_id = :nid"
            ),
            {"s": seconds, "nid": natural_id},
        )


# --- 4. slots that came while the worker was down -------------------------


def test_each_slot_missed_while_down_gets_a_row_and_an_event(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    _row(db, "days", SLOT - 4 * DAY, 1, job_runs.SUCCEEDED)
    for entry in ("series", "heatwaves"):
        _row(db, entry, SLOT - 4 * DAY, 1, job_runs.SUCCEEDED)
    assert _start(tmp_path, db, CHAIN) == []
    slots = [SLOT - n * DAY for n in (3, 2, 1, 0)]
    missed = _missed(db)
    assert {_nid("days", s): ("missed while down", "missed") for s in slots}.items() <= (
        missed.items()
    )
    assert {_nid("series", s): ("after days missed", "missed") for s in slots}.items() <= (
        missed.items()
    )
    assert {_nid("heatwaves", s): ("after series missed", "missed") for s in slots}.items() <= (
        missed.items()
    )
    assert len(missed) == 12
    events = _events(caplog)
    assert sorted(e["run_id"] for e in events) == sorted(missed)
    assert {e["reason"] for e in events if e["job"] == "days"} == {"missed while down"}


def test_slots_beyond_catch_up_get_rows_and_the_newest_run(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    schedule = CHAIN.replace("    kind: days\n", "    kind: days\n    catch_up: 2\n", 1)
    _row(db, "days", SLOT - 4 * DAY, 1, job_runs.SUCCEEDED)
    order = _start(tmp_path, db, schedule)
    assert [o for o in order if o.startswith("days")] == [
        "days@2026-12-24T04:00:00Z#1",
        "days@2026-12-25T04:00:00Z#1",
    ]
    missed = _missed(db)
    assert missed[_nid("days", SLOT - 3 * DAY)] == ("beyond_catch_up", "missed")
    assert missed[_nid("days", SLOT - 2 * DAY)] == ("beyond_catch_up", "missed")
    assert _nid("days", SLOT - DAY) not in missed
    assert missed[_nid("series", SLOT - 2 * DAY)] == ("after days missed", "missed")


def test_a_second_start_writes_no_row_again_and_runs_nothing(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    _row(db, "days", SLOT - 2 * DAY, 1, job_runs.SUCCEEDED)
    _start(tmp_path, db, CHAIN)
    first = _missed(db)
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    # Only the second start's events: the first start's are captured too when INFO already is
    # (an earlier test in the same process, or --log-level=INFO).
    caplog.clear()
    assert _start(tmp_path, db, CHAIN) == []
    assert _missed(db) == first
    assert _events(caplog) == []


def test_ten_thousand_missed_slots_are_written_at_start(
    tmp_path: Path, db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    """A minutely entry down for 10,000 minutes, with a dependent: a row per slot for both, one
    statement per entry. The time is printed for the record."""
    schedule = (
        "data_jobs:\n"
        "  - name: days\n"
        '    cron: "* * * * *"\n'
        "    kind: days\n"
        "  - name: series\n"
        "    after: days\n"
        "    kind: series\n"
    )
    now = SLOT + timedelta(minutes=3)  # the newest 10,000th slot is older than the stale-after
    for entry in ("days", "series"):
        _row(db, entry, SLOT - timedelta(minutes=10_000), 1, job_runs.SUCCEEDED)
    started = time.monotonic()
    assert _start(tmp_path, db, schedule, clock=lambda: now) == []
    took = time.monotonic() - started
    with db.connect() as conn:
        counts: dict[str, int] = dict(
            conn.execute(
                text(
                    "SELECT summary->>'entry', count(*) FROM corpus.ingestion_runs"
                    " WHERE status = 'missed' GROUP BY 1"
                )
            ).all()
        )
    assert counts == {"days": 10_000, "series": 10_000}
    with capsys.disabled():
        print(f"\n10,000 missed slots of 2 entries: start took {took:.2f} s")


# --- 2. an interrupted slot behind a newer one ----------------------------


def test_an_interrupted_older_slot_is_recorded_missed_with_its_chain(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT - DAY, 1, job_runs.STALE)
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT, 1, job_runs.SUCCEEDED)
    assert _start(tmp_path, db, CHAIN) == []
    missed = _missed(db)
    assert missed == {
        _nid("days", SLOT - DAY, 2): ("interrupted, and a newer slot followed", "missed"),
        _nid("series", SLOT - DAY): ("after days missed", "missed"),
        _nid("heatwaves", SLOT - DAY): ("after series missed", "missed"),
    }


def test_the_newest_interrupted_slot_still_runs_again(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, "running")
    order = _start(tmp_path, db, CHAIN)
    assert order[0] == "days@2026-12-25T04:00:00Z#2"
    assert _missed(db) == {}


# --- 1. a retry lost with its process -------------------------------------


def test_a_retry_lost_with_its_process_records_the_dependents(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.FAILED)
    _ended_ago(db, _nid("days", SLOT), 3600)
    assert _start(tmp_path, db, CHAIN, max_attempts=3) == []
    assert _missed(db) == {
        _nid("series", SLOT): ("after days's retry was lost: the process ended", "missed"),
        _nid("heatwaves", SLOT): ("after series missed", "missed"),
    }


def test_a_retry_still_due_is_left(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    """A failure younger than its back-off and five beats may still be retried by a live worker."""
    _row(db, "days", SLOT, 1, job_runs.FAILED)
    assert _start(tmp_path, db, CHAIN, max_attempts=3, backoff_s=600.0) == []
    assert _missed(db) == {}


def test_a_final_failure_whose_hand_on_was_lost_records_the_dependents_skipped(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """The worker died between the last attempt's end and the dependents' skipped records."""
    _row(db, "days", SLOT, 1, job_runs.FAILED)
    _ended_ago(db, _nid("days", SLOT), 3600)
    assert _start(tmp_path, db, CHAIN) == []
    with db.connect() as conn:
        rows: dict[str, str] = dict(
            conn.execute(
                text(
                    "SELECT natural_id, status || ' ' || end_reason FROM corpus.ingestion_runs"
                    " WHERE summary->>'entry' IN ('series', 'heatwaves')"
                )
            ).all()
        )
    assert rows == {
        _nid("series", SLOT): "skipped after days ended failed",
        _nid("heatwaves", SLOT): "skipped after days ended failed",
    }


def test_a_missed_dependent_runs_when_its_upstream_later_succeeds(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    order: list[str] = []
    worker = _started(tmp_path, db, _order_jobs(order), text=CHAIN, clock=lambda: NOW)
    job_runs.record_missed(db, "series", "series", [(SLOT, 1)], "after days missed")
    assert worker.run_attempt("days", "days", SLOT, 2, trigger="hand", retry=False) == "succeeded"
    worker.stop()
    assert order == [
        "days@2026-12-25T04:00:00Z#2",
        "series@2026-12-25T04:00:00Z#2",
        "heatwaves@2026-12-25T04:00:00Z#1",
    ]


# --- 3. a fire refused or coalesced while the previous run ran -------------


def test_what_each_scheduler_listener_reports() -> None:
    """APScheduler 3 itself, with the worker's job options (coalesce, max_instances 1, an hour's
    grace): a fire due while the previous run still runs is refused, and
    ``EVENT_JOB_MAX_INSTANCES`` names its run time. Several run times due at once (the scheduler
    woke late) are coalesced into the newest, and the older ones are reported to no listener: the
    worker finds those as gaps between rows."""
    from apscheduler.events import EVENT_JOB_MAX_INSTANCES, EVENT_JOB_MISSED
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.interval import IntervalTrigger

    seen: dict[str, list[datetime]] = {"refused": [], "missed": [], "ran": []}
    hold = threading.Event()

    def job(slot_list: list[datetime]) -> None:
        seen["ran"].append(datetime.now(timezone.utc))
        hold.wait(10)

    sch = BackgroundScheduler(timezone="UTC")
    sch.add_listener(
        lambda e: seen["refused"].extend(e.scheduled_run_times), EVENT_JOB_MAX_INSTANCES
    )
    sch.add_listener(lambda e: seen["missed"].append(e.scheduled_run_time), EVENT_JOB_MISSED)
    start = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=1)
    sch.add_job(
        job,
        IntervalTrigger(seconds=1, start_date=start - timedelta(seconds=5)),
        args=[[]],
        id="refused",
        coalesce=True,
        max_instances=1,
        misfire_grace_time=3600,
        next_run_time=start - timedelta(seconds=5),
    )
    sch.start()
    try:
        time.sleep(3.2)
    finally:
        hold.set()
        sch.shutdown(wait=True)
    # The first fire covered the five run times already due: one run, no event for the four
    # coalesced into it. Each later second's fire was refused while it ran, and named.
    assert len(seen["ran"]) == 1
    assert seen["missed"] == []
    assert len(seen["refused"]) >= 2
    assert all(t >= start for t in seen["refused"])


def test_a_refused_fire_gets_a_missed_row_with_its_chain(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    from apscheduler.events import EVENT_JOB_MAX_INSTANCES, JobSubmissionEvent

    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    order: list[str] = []
    worker = _started(tmp_path, db, _order_jobs(order), text=CHAIN, clock=lambda: NOW)
    try:
        worker._service._on_job_refused(
            JobSubmissionEvent(EVENT_JOB_MAX_INSTANCES, "days", "default", [SLOT])
        )
    finally:
        worker.stop()
    assert _missed(db) == {
        _nid("days", SLOT): ("previous run still running", "missed"),
        _nid("series", SLOT): ("after days missed", "missed"),
        _nid("heatwaves", SLOT): ("after series missed", "missed"),
    }
    assert len(_events(caplog)) == 3


def test_a_misfire_gets_a_missed_row(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    from apscheduler.events import EVENT_JOB_MISSED, JobExecutionEvent

    worker = _started(tmp_path, db, _order_jobs([]), text=CHAIN, clock=lambda: NOW)
    try:
        worker._service._on_job_missed(JobExecutionEvent(EVENT_JOB_MISSED, "days", "default", SLOT))
    finally:
        worker.stop()
    assert _missed(db)[_nid("days", SLOT)] == (
        "misfire: past the scheduler's grace",
        "missed",
    )


def test_slots_coalesced_into_a_fire_get_missed_rows(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """The scheduler woke late and fired once for the newest slot: the older ones are the gap
    between the entry's newest row and the fired slot."""
    clock = {"now": SLOT - 3 * DAY + timedelta(hours=1)}
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - 3 * DAY, 1, job_runs.SUCCEEDED)
    order: list[str] = []
    worker = _started(tmp_path, db, _order_jobs(order), text=CHAIN, clock=lambda: clock["now"])
    try:
        assert worker.wait_catch_up(10.0)
        clock["now"] = NOW
        worker._fire("days", tmp_path, tmp_path, "days")
    finally:
        worker.stop()
    assert order[0] == "days@2026-12-25T04:00:00Z#1"
    missed = _missed(db)
    reason = "coalesced: the scheduler named only a later slot"
    assert missed[_nid("days", SLOT - 2 * DAY)] == (reason, "missed")
    assert missed[_nid("days", SLOT - DAY)] == (reason, "missed")
    assert missed[_nid("series", SLOT - DAY)] == ("after days missed", "missed")
    assert _nid("days", SLOT) not in missed


def test_a_fire_does_not_mark_slots_planned_for_catch_up(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """A scheduled fire while the start's catch-up runs: the slots the catch-up still has to run
    are not a gap."""
    schedule = CHAIN.replace("    kind: days\n", "    kind: days\n    catch_up: 3\n", 1)
    _row(db, "days", SLOT - 3 * DAY, 1, job_runs.SUCCEEDED)
    release = threading.Event()
    order: list[str] = []

    def slow(job: JobRun) -> None:
        order.append(f"{job.name}@{job_runs.slot_iso(job.slot)}#{job.attempt}")
        if job.name == "days" and job.slot == SLOT - 2 * DAY:
            release.wait(10)

    jobs = {k: DataJob(run=slow) for k in ("days", "series", "heatwaves")}
    clock = {"now": NOW}
    worker = _started(tmp_path, db, jobs, text=schedule, clock=lambda: clock["now"])
    try:
        clock["now"] = NOW + DAY
        fire = threading.Thread(target=worker._fire, args=("days", tmp_path, tmp_path, "days"))
        fire.start()
        fire.join(10)
        release.set()
        assert worker.wait_catch_up(10.0)
    finally:
        worker.stop()
    assert _missed(db) == {}
    assert {o for o in order if o.startswith("days")} == {
        "days@2026-12-23T04:00:00Z#1",
        "days@2026-12-24T04:00:00Z#1",
        "days@2026-12-25T04:00:00Z#1",
        "days@2026-12-26T04:00:00Z#1",
    }


def test_a_slot_s_newest_attempt_is_the_highest_number_not_the_last_by_text(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Attempt 10 is newer than attempt 9, though "10" sorts before "9" as text."""
    for attempt in range(1, 10):
        _row(db, "days", SLOT - DAY, attempt, job_runs.FAILED)
    _row(db, "days", SLOT - DAY, 10, job_runs.STALE)
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT, 1, job_runs.SUCCEEDED)
    _start(tmp_path, db, CHAIN)
    assert _missed(db)[_nid("days", SLOT - DAY, 11)] == (
        "interrupted, and a newer slot followed",
        "missed",
    )


# --- the independent review of d86bb190f ------------------------------------


def _worker_at(
    tmp_path: Path, db: Engine, clock: dict, schedule: str = CHAIN, **kw: Any  # noqa: F811
) -> Any:
    order: list[str] = []
    worker = _started(
        tmp_path, db, _order_jobs(order, **kw), text=schedule, clock=lambda: clock["now"]
    )
    worker.order = order
    return worker


def test_a_scheduler_miss_never_writes_into_a_slot_that_has_a_row(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Another worker ran the slot (its first attempt failed, a retry is due): a refusal heard
    here writes nothing, and the retry still runs as attempt 2."""
    from apscheduler.events import EVENT_JOB_MAX_INSTANCES, JobSubmissionEvent

    _row(db, "days", SLOT, 1, job_runs.FAILED)
    worker = _worker_at(tmp_path, db, {"now": NOW}, max_attempts=3)
    try:
        worker._service._on_job_refused(
            JobSubmissionEvent(EVENT_JOB_MAX_INSTANCES, "days", "default", [SLOT])
        )
        assert _missed(db) == {}
        assert worker.run_attempt("days", "days", SLOT, 2) == "succeeded"
    finally:
        worker.stop()


def test_a_slot_due_after_the_clock_is_not_missed_at_start(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - DAY, 1, job_runs.SUCCEEDED)
    worker = _worker_at(tmp_path, db, {"now": SLOT - timedelta(milliseconds=500)})
    worker.stop()
    assert _missed(db) == {}


def test_a_slot_younger_than_the_stale_after_is_left_at_start_and_recorded_later(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Another worker may be claiming a slot fired a minute ago: it is not missed yet. The next
    fire's gap check records it once it is old enough and still has no row."""
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - DAY, 1, job_runs.SUCCEEDED)
    clock = {"now": SLOT + timedelta(seconds=60)}
    worker = _worker_at(tmp_path, db, clock)
    try:
        assert _missed(db) == {}
        clock["now"] = SLOT + DAY + timedelta(minutes=1)
        worker._fire("days", tmp_path, tmp_path, "days")
    finally:
        worker.stop()
    assert _missed(db)[_nid("days", SLOT)] == (
        "coalesced: the scheduler named only a later slot",
        "missed",
    )
    assert worker.order[0] == "days@2026-12-26T04:00:00Z#1"


@pytest.mark.parametrize("claimed", [True, False], ids=["another-worker-ran-it", "nobody-did"])
def test_a_refused_fire_is_recorded_only_once_old_enough_and_still_without_a_row(
    tmp_path: Path, db: Engine, claimed: bool  # noqa: F811
) -> None:
    from apscheduler.events import EVENT_JOB_MAX_INSTANCES, JobSubmissionEvent

    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - DAY, 1, job_runs.SUCCEEDED)
    clock = {"now": SLOT + timedelta(seconds=5)}
    worker = _worker_at(tmp_path, db, clock)
    try:
        worker._service._on_job_refused(
            JobSubmissionEvent(EVENT_JOB_MAX_INSTANCES, "days", "default", [SLOT])
        )
        assert _missed(db) == {}
        if claimed:
            _row(db, "days", SLOT, 1, job_runs.SUCCEEDED)
        clock["now"] = SLOT + timedelta(seconds=200)
        worker._tick()
    finally:
        worker.stop()
    expected = (
        {}
        if claimed
        else {
            _nid("days", SLOT): ("previous run still running", "missed"),
            _nid("series", SLOT): ("after days missed", "missed"),
            _nid("heatwaves", SLOT): ("after series missed", "missed"),
        }
    )
    assert _missed(db) == expected


def test_a_misfire_after_a_stall_records_the_slots_coalesced_before_it(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Past the grace, the scheduler names only the newest coalesced slot to the listener."""
    from apscheduler.events import EVENT_JOB_MISSED, JobExecutionEvent

    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - 3 * DAY, 1, job_runs.SUCCEEDED)
    clock = {"now": SLOT - 3 * DAY + timedelta(hours=1)}
    worker = _worker_at(tmp_path, db, clock)
    try:
        clock["now"] = SLOT + timedelta(hours=2)
        worker._service._on_job_missed(JobExecutionEvent(EVENT_JOB_MISSED, "days", "default", SLOT))
    finally:
        worker.stop()
    missed = _missed(db)
    coalesced = "coalesced: the scheduler named only a later slot"
    assert missed[_nid("days", SLOT - 2 * DAY)] == (coalesced, "missed")
    assert missed[_nid("days", SLOT - DAY)] == (coalesced, "missed")
    assert missed[_nid("days", SLOT)] == ("misfire: past the scheduler's grace", "missed")


def test_a_disabled_period_is_not_missed_when_the_entry_is_enabled_again(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    other = '  - name: other\n    cron: "0 6 * * *"\n    kind: days\n'
    disabled = CHAIN.replace("    kind: days\n", "    kind: days\n    enabled: false\n", 1) + other
    for entry in ("days", "series", "heatwaves", "other"):
        _row(db, entry, SLOT - 5 * DAY, 1, job_runs.SUCCEEDED)
    _start(tmp_path, db, disabled, clock=lambda: SLOT - 5 * DAY + timedelta(hours=3))
    _start(tmp_path, db, CHAIN + other, clock=lambda: NOW)
    assert [nid for nid in _missed(db) if not nid.startswith("job:other:")] == []


def test_a_changed_cron_starts_counting_at_the_change(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    weekly = CHAIN.replace('cron: "0 4 * * *"', 'cron: "0 4 * * 5"', 1)
    every_five = CHAIN.replace('cron: "0 4 * * *"', 'cron: "*/5 * * * *"', 1)
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - 7 * DAY, 1, job_runs.SUCCEEDED)
    _start(tmp_path, db, weekly, clock=lambda: SLOT - 7 * DAY + timedelta(hours=1))
    _start(tmp_path, db, every_five, clock=lambda: NOW)
    assert _missed(db) == {}


def test_a_failure_younger_than_its_back_off_and_the_stale_after_is_left(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """With no back-off, a failure 100 s old is still inside the 150 s a slow retry claim may
    take."""
    _row(db, "days", SLOT, 1, job_runs.FAILED)
    _ended_ago(db, _nid("days", SLOT), 100)
    assert _start(tmp_path, db, CHAIN, max_attempts=3) == []
    assert _missed(db) == {}


def test_a_missed_row_never_writes_into_a_taken_id(db: Engine) -> None:  # noqa: F811
    nid = _nid("days", SLOT)
    job_runs.claim_attempt(db, nid, "days", {"entry": "days"})
    assert job_runs.record_missed(db, "days", "days", [(SLOT, 1)], "missed while down") == []
    with db.connect() as conn:
        assert (
            conn.execute(
                text("SELECT status FROM corpus.ingestion_runs WHERE natural_id = :n"), {"n": nid}
            ).scalar_one()
            == "running"
        )


def test_a_slot_due_after_the_clock_is_not_caught_up_at_start(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """The scheduler fires it; a catch-up run of it would take the slot from that fire."""
    schedule = CHAIN.replace("    kind: days\n", "    kind: days\n    catch_up: 1\n", 1)
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT - DAY, 1, job_runs.SUCCEEDED)
    assert _start(tmp_path, db, schedule, clock=lambda: SLOT - timedelta(milliseconds=500)) == []
    assert _missed(db) == {}


def test_a_gap_slot_younger_than_the_stale_after_is_left_to_its_claimer(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Every minute: the fire at +2 min finds +1 min without a row, but a slow worker may still
    be claiming it, so the gap check leaves it."""
    minutely = CHAIN.replace('cron: "0 4 * * *"', 'cron: "* * * * *"', 1)
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT, 1, job_runs.SUCCEEDED)
    clock = {"now": SLOT + timedelta(seconds=30)}
    worker = _worker_at(tmp_path, db, clock, schedule=minutely)
    try:
        clock["now"] = SLOT + timedelta(minutes=2, seconds=1)
        worker._fire("days", tmp_path, tmp_path, "days")
    finally:
        worker.stop()
    assert _nid("days", SLOT + timedelta(minutes=1)) not in _missed(db)
    assert worker.order[0] == "days@2026-12-25T04:02:00Z#1"
