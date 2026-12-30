"""The jobs worker, end to end against the real job-run rows (RFC-141 §7 phase 1a).

The worker claims each attempt as an ``ingestion_runs`` row in the test database, runs a data
job, closes the row, retries a failure on a timer of its own, and marks its in-flight rows stale
on a signal. These tests drive ``JobsWorker`` and ``run_jobs_cli`` (and the ``jobs run`` command as
a subprocess) with real rows, a real scheduler and real signals; only the data jobs are test code.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import engines, job_runs
from podcast_scraper.db.schema import ingestion_runs as runs_table
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, ENV_URL, normalize_url
from podcast_scraper.extensions import DataJob, Extension, JobRun, use_extensions
from tests._database import worker_database_url
from tests.unit.podcast_scraper.test_jobs_worker import age_claim

pytestmark = [pytest.mark.e2e]

SLOT = datetime(2026, 12, 25, 4, 0, tzinfo=timezone.utc)
SCHEDULE = """
data_jobs:
  - name: daily-fetch
    cron: "0 4 * * *"
    kind: fetch
  - name: paused
    cron: "0 5 * * *"
    kind: fetch
    enabled: false
"""


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    url = worker_database_url()
    if url is None:
        pytest.fail("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    # The worker opens the plane engines at start (RFC-141 §7, #2845): the plane's URL too.
    monkeypatch.setenv(ENV_URL, url)
    engines.reset_engines()
    engine = create_engine(normalize_url(url))
    _clear(engine)
    yield engine
    _clear(engine)
    engine.dispose()
    engines.reset_engines()


def _clear(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(delete(runs_table))


def _rows(engine: Engine) -> dict[str, Any]:
    with engine.connect() as conn:
        found = conn.execute(
            select(
                runs_table.c.natural_id,
                runs_table.c.status,
                runs_table.c.job_kind,
                runs_table.c.summary,
                runs_table.c.finished_at,
            ).order_by(runs_table.c.natural_id)
        ).all()
    return {r.natural_id: r for r in found}


def _status(engine: Engine) -> dict[str, str]:
    return {nid: r.status for nid, r in _rows(engine).items()}


def _schedule(tmp_path: Path, text: str = SCHEDULE) -> Path:
    path = tmp_path / "jobs.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _worker(tmp_path: Path, db: Engine, jobs: dict[str, DataJob], **kw: Any) -> Any:
    return jobs_worker.JobsWorker(
        _schedule(tmp_path, kw.pop("text", SCHEDULE)),
        tmp_path,
        engine=lambda: db,
        jobs=jobs,
        heartbeat_every_s=kw.pop("heartbeat_every_s", 3600.0),
        **kw,
    )


def _started(tmp_path: Path, db: Engine, jobs: dict[str, DataJob], **kw: Any) -> Any:
    worker = _worker(tmp_path, db, jobs, **kw)
    worker.start()
    return worker


def _until(predicate: Callable[[], bool], timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _nid(attempt: int, slot: datetime = SLOT) -> str:
    return job_runs.attempt_natural_id("daily-fetch", slot, attempt)


# --- one attempt ----------------------------------------------------------


def test_a_succeeding_job_leaves_one_succeeded_row_with_its_counts(
    tmp_path: Path, db: Engine
) -> None:
    def fetch(run: JobRun) -> None:
        run.record({"fetched": 2})
        run.record({"skipped": 1})

    worker = _started(tmp_path, db, {"fetch": DataJob(fetch)})
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "succeeded"
        assert worker.in_flight == []
    finally:
        worker.stop()
    [row] = _rows(db).values()
    assert (row.natural_id, row.status, row.job_kind) == (_nid(1), "succeeded", "fetch")
    assert row.finished_at is not None
    assert row.summary["counts"] == {"fetched": 2, "skipped": 1}
    assert row.summary["slot"] == "2026-12-25T04:00:00Z"


def test_a_claimed_attempt_is_taken_and_never_run_twice(tmp_path: Path, db: Engine) -> None:
    ran: list[int] = []
    worker = _started(tmp_path, db, {"fetch": DataJob(lambda run: ran.append(run.attempt))})
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "succeeded"
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "taken"
    finally:
        worker.stop()
    assert ran == [1]
    assert _status(db) == {_nid(1): "succeeded"}


def test_a_stopped_worker_runs_nothing(tmp_path: Path, db: Engine) -> None:
    ran: list[int] = []
    worker = _started(tmp_path, db, {"fetch": DataJob(lambda run: ran.append(run.attempt))})
    assert worker.stop() == 0
    assert worker.wait(0.1) is True
    assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "stopped"
    assert ran == [] and _rows(db) == {}


def test_a_failure_is_retried_on_a_timer_with_a_row_per_attempt(tmp_path: Path, db: Engine) -> None:
    seen: list[JobRun] = []

    def fetch(run: JobRun) -> None:
        seen.append(run)
        run.record({"fetched": run.attempt})
        if run.attempt == 1:
            raise RuntimeError("upstream 503")

    worker = _started(tmp_path, db, {"fetch": DataJob(fetch, max_attempts=3, backoff_s=0.0)})
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "failed"
        assert _until(lambda: len(seen) == 2 and not worker.in_flight)
        assert _until(lambda: _status(db).get(_nid(2)) == "succeeded")
    finally:
        worker.stop()
    rows = _rows(db)
    assert list(rows) == [_nid(1), _nid(2)]
    assert rows[_nid(1)].status == "failed"
    assert rows[_nid(1)].summary["error"] == {"type": "RuntimeError", "message": "upstream 503"}
    assert rows[_nid(1)].summary["counts"] == {"fetched": 1}
    assert rows[_nid(2)].summary["counts"] == {"fetched": 2}
    assert [(r.attempt, r.run_id, r.first_run_id) for r in seen] == [
        (1, _nid(1), _nid(1)),
        (2, _nid(2), _nid(1)),
    ]


def test_attempts_stop_at_max_attempts(tmp_path: Path, db: Engine) -> None:
    calls: list[int] = []

    def always_fails(run: JobRun) -> None:
        calls.append(run.attempt)
        raise ValueError("x" * 900)

    worker = _started(tmp_path, db, {"fetch": DataJob(always_fails, max_attempts=2)})
    try:
        worker.run_attempt("daily-fetch", "fetch", SLOT, 1)
        assert _until(lambda: calls == [1, 2] and not worker.in_flight)
        assert _until(lambda: list(_status(db).values()) == ["failed", "failed"])
        time.sleep(0.2)
    finally:
        worker.stop()
    assert calls == [1, 2]
    assert _status(db) == {_nid(1): "failed", _nid(2): "failed"}
    message = _rows(db)[_nid(1)].summary["error"]["message"]
    assert 0 < len(message) <= 500


def test_stopping_cancels_a_pending_retry(tmp_path: Path, db: Engine) -> None:
    calls: list[int] = []

    def fails(run: JobRun) -> None:
        calls.append(run.attempt)
        raise RuntimeError("down")

    worker = _started(tmp_path, db, {"fetch": DataJob(fails, max_attempts=2, backoff_s=30.0)})
    assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "failed"
    started = time.monotonic()
    worker.stop()
    assert time.monotonic() - started < 10
    time.sleep(0.2)
    assert calls == [1]
    assert _status(db) == {_nid(1): "failed"}


def test_a_back_off_does_not_hold_the_next_slot(tmp_path: Path, db: Engine) -> None:
    def fails_on_the_first_slot(run: JobRun) -> None:
        if run.slot == SLOT:
            raise RuntimeError("down")

    job = DataJob(fails_on_the_first_slot, max_attempts=2, backoff_s=30.0)
    worker = _started(tmp_path, db, {"fetch": job})
    nxt = SLOT + timedelta(days=1)
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "failed"
        assert worker.run_attempt("daily-fetch", "fetch", nxt, 1) == "succeeded"
    finally:
        worker.stop()
    assert _status(db) == {_nid(1): "failed", _nid(1, nxt): "succeeded"}


def test_a_signal_marks_the_in_flight_row_stale_and_the_late_end_does_not_reopen_it(
    tmp_path: Path, db: Engine
) -> None:
    entered, release = threading.Event(), threading.Event()

    def slow(run: JobRun) -> None:
        run.record({"started": 1})
        entered.set()
        release.wait(15)
        raise RuntimeError("late failure")

    worker = _started(tmp_path, db, {"fetch": DataJob(slow, max_attempts=2, backoff_s=0.0)})
    outcome: list[str] = []
    thread = threading.Thread(
        target=lambda: outcome.append(worker.run_attempt("daily-fetch", "fetch", SLOT, 1))
    )
    thread.start()
    try:
        assert entered.wait(15)
        assert worker.in_flight == [_nid(1)]
        assert worker.stop(signalled=True) == 1
        [row] = _rows(db).values()
        assert (row.status, row.summary["ended_by"]) == ("stale", "signal")
    finally:
        release.set()
        thread.join(15)
    assert outcome == ["stale"]
    assert _status(db) == {_nid(1): "stale"}


# --- start, schedule, heartbeat --------------------------------------------


def test_a_restart_marks_its_own_rows_left_running_stale(tmp_path: Path, db: Engine) -> None:
    left = _nid(1)
    assert job_runs.claim_attempt(db, left, "fetch", {})  # a worker that died mid-attempt
    other = job_runs.attempt_natural_id("someone-else", SLOT, 1)
    assert job_runs.claim_attempt(db, other, "fetch", {})
    for nid in (left, other):  # both claimed an hour ago, with no beat since (#2843)
        age_claim(db, nid)
    worker = _worker(tmp_path, db, {"fetch": DataJob(lambda run: None)})
    try:
        assert worker.start() == 1
        assert worker.wait_catch_up(10.0)
    finally:
        worker.stop()
    # The interrupted slot runs once more as its next attempt (#2844); another schedule's is left.
    # The slots from it to the real clock came while no worker ran: each has its missed row.
    status = _status(db)
    ran = {nid: s for nid, s in status.items() if s != job_runs.MISSED}
    assert ran == {left: "stale", _nid(2): "succeeded", other: "running"}
    assert all(nid > _nid(2) for nid, s in status.items() if s == job_runs.MISSED)


def test_the_scheduler_fires_the_entry_with_the_slot_it_stands_for(
    tmp_path: Path, db: Engine
) -> None:
    runs: list[JobRun] = []
    ran = threading.Event()

    def fetch(run: JobRun) -> None:
        runs.append(run)
        ran.set()

    # A cron fire is a little after its slot: the slot the attempt stands for is 04:00.
    worker = _started(
        tmp_path, db, {"fetch": DataJob(fetch)}, clock=lambda: SLOT + timedelta(seconds=2)
    )
    try:
        scheduler = worker._service._scheduler
        assert [j.id for j in scheduler.get_jobs()] == ["daily-fetch"]
        scheduler.get_job("daily-fetch").modify(next_run_time=datetime.now(timezone.utc))
        assert ran.wait(20)
        assert _until(lambda: _status(db).get(_nid(1)) == "succeeded")
    finally:
        worker.stop()
    [run] = runs
    assert (run.name, run.kind, run.attempt, run.slot) == ("daily-fetch", "fetch", 1, SLOT)
    assert (tmp_path / jobs_worker.HEARTBEAT_RELPATH).is_file()


def test_the_heartbeat_is_rewritten_and_names_the_enabled_entries(
    tmp_path: Path, db: Engine
) -> None:
    beat = tmp_path / "beat" / "heartbeat.json"
    worker = _started(
        tmp_path,
        db,
        {"fetch": DataJob(lambda run: None)},
        heartbeat=beat,
        heartbeat_every_s=0.05,
    )
    try:
        assert beat.is_file()
        first = beat.stat().st_mtime_ns
        assert _until(lambda: beat.stat().st_mtime_ns != first)
    finally:
        worker.stop()
    body = json.loads(beat.read_text(encoding="utf-8"))
    assert body["entries"] == ["daily-fetch"]
    assert body["pid"] == os.getpid()
    assert body["in_flight"] == []
    assert body["at"].endswith("Z")


def test_an_unwritable_heartbeat_is_logged_not_fatal(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory", encoding="utf-8")
    worker = _worker(
        tmp_path, db, {"fetch": DataJob(lambda run: None)}, heartbeat=blocker / "beat.json"
    )
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.jobs_worker"):
        try:
            worker.start()
        finally:
            worker.stop()
    assert "not written" in caplog.text


# --- refusals -------------------------------------------------------------


@pytest.mark.parametrize(
    ("jobs", "text", "why"),
    [
        ({}, SCHEDULE, "no installed extension declares a data job"),
        ({"fetch": DataJob(lambda r: None)}, "data_jobs: []\n", "no enabled entry"),
        (
            {"fetch": DataJob(lambda r: None)},
            'data_jobs:\n  - {name: x, cron: "0 4 * * *", kind: pipeline}\n',
            "kind must be one of ['fetch']",
        ),
        (
            {"fetch": DataJob(lambda r: None)},
            'scheduled_jobs:\n  - {name: x, cron: "0 4 * * *", kind: fetch}\n',
            "no enabled entry",
        ),
    ],
)
def test_the_worker_refuses_rather_than_run_nothing(
    tmp_path: Path, db: Engine, jobs: dict[str, DataJob], text: str, why: str
) -> None:
    with pytest.raises(jobs_worker.WorkerRefused) as caught:
        _worker(tmp_path, db, jobs, text=text).start()
    assert why in str(caught.value)
    assert _rows(db) == {}


def test_a_missing_schedule_file_is_a_refusal(tmp_path: Path, db: Engine) -> None:
    worker = jobs_worker.JobsWorker(
        tmp_path / "absent.yaml",
        tmp_path,
        engine=lambda: db,
        jobs={"fetch": DataJob(lambda r: None)},
    )
    with pytest.raises(jobs_worker.WorkerRefused, match="cannot read the schedule"):
        worker.start()


def test_an_unreachable_pipeline_engine_is_a_refusal(tmp_path: Path) -> None:
    def no_engine() -> Any:
        raise engines.DatabaseNotConfigured("no pipeline URL")

    worker = jobs_worker.JobsWorker(
        _schedule(tmp_path), tmp_path, engine=no_engine, jobs={"fetch": DataJob(lambda r: None)}
    )
    with pytest.raises(jobs_worker.WorkerRefused, match="no pipeline engine"):
        worker.start()


# --- the ``jobs run`` command --------------------------------------------


def _cli_args(tmp_path: Path, text: str = SCHEDULE, heartbeat: Path | None = None) -> Any:
    argv = ["run", "--schedule", str(_schedule(tmp_path, text)), "--corpus-root", str(tmp_path)]
    if heartbeat is not None:
        argv += ["--heartbeat", str(heartbeat)]
    return jobs_worker.parse_jobs_argv(argv)


def test_the_argv_parses_into_the_jobs_command(tmp_path: Path) -> None:
    beat = tmp_path / "hb.json"
    args = _cli_args(tmp_path, heartbeat=beat)
    assert (args.command, args.jobs_command) == ("jobs", "run")
    assert (args.corpus_root, args.heartbeat) == (tmp_path, beat)
    assert _cli_args(tmp_path).heartbeat is None
    with pytest.raises(SystemExit):
        jobs_worker.parse_jobs_argv(["run", "--config", "s.yaml", "--corpus-root", "."])


def test_the_command_exits_2_when_the_installed_extensions_do_not_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    args = _cli_args(tmp_path)
    # A kind declared twice makes ``data_jobs()`` raise, as a broken installed pair does.
    twice = [
        Extension(name="a", data_jobs={"fetch": DataJob(lambda r: None)}),
        Extension(name="b", data_jobs={"fetch": DataJob(lambda r: None)}),
    ]
    with use_extensions(twice):
        with caplog.at_level(logging.ERROR):
            code = jobs_worker.run_jobs_cli(
                args, logging.getLogger("t"), engine=lambda: None, install_signals=False
            )
    assert code == jobs_worker.EXIT_REFUSED
    assert "did not load" in caplog.text


def test_the_command_exits_2_without_an_enabled_job(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    args = _cli_args(tmp_path, "data_jobs: []\n")
    with use_extensions([Extension(name="x", data_jobs={"fetch": DataJob(lambda r: None)})]):
        with caplog.at_level(logging.ERROR):
            code = jobs_worker.run_jobs_cli(
                args, logging.getLogger("t"), engine=lambda: None, install_signals=False
            )
    assert code == jobs_worker.EXIT_REFUSED
    assert "no enabled entry" in caplog.text


def _signal_when_up(heartbeat: Path, signum: int) -> threading.Thread:
    def send() -> None:
        _until(heartbeat.is_file, 30)
        os.kill(os.getpid(), signum)

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize(
    ("signum", "expected"),
    [(signal.SIGTERM, jobs_worker.EXIT_SIGNAL), (signal.SIGINT, jobs_worker.EXIT_OK)],
)
def test_the_command_runs_until_a_signal_and_exits_by_it(
    tmp_path: Path, db: Engine, signum: int, expected: int
) -> None:
    beat = tmp_path / "heartbeat.json"
    args = _cli_args(tmp_path, heartbeat=beat)
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with use_extensions([Extension(name="x", data_jobs={"fetch": DataJob(lambda r: None)})]):
            sender = _signal_when_up(beat, signum)
            code = jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db)
            sender.join(15)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
    assert code == expected
    assert beat.is_file()


def test_a_sigterm_during_start_ends_the_worker_by_the_signal(
    tmp_path: Path, db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The heartbeat is written inside start(); a signal sent on seeing it used to arrive before
    # the handlers were installed and killed the process by the default action.
    started = jobs_worker.JobsWorker.start
    seen: list[bool] = []

    def start_then_signalled(self: Any) -> int:
        swept = started(self)
        os.kill(os.getpid(), signal.SIGTERM)
        seen.append(self._service.running)
        return swept

    monkeypatch.setattr(jobs_worker.JobsWorker, "start", start_then_signalled)
    args = _cli_args(tmp_path, heartbeat=tmp_path / "heartbeat.json")
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with use_extensions([Extension(name="x", data_jobs={"fetch": DataJob(lambda r: None)})]):
            code = jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
    assert code == jobs_worker.EXIT_SIGNAL
    assert seen == [False]


def test_the_command_as_a_subprocess_refuses_without_a_data_job(tmp_path: Path) -> None:
    schedule = _schedule(tmp_path)
    env = dict(os.environ)
    env.pop(ENV_PIPELINE_RW_URL, None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "podcast_scraper.cli",
            "jobs",
            "run",
            "--schedule",
            str(schedule),
            "--corpus-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        cwd=str(tmp_path),
    )
    assert proc.returncode == jobs_worker.EXIT_REFUSED, proc.stderr


def _held_job(order: list[str], running: threading.Event, *, fail_first: bool = False) -> DataJob:
    """A job that, on the attempt it holds, says it runs and then keeps running for a second:
    long enough for a SIGTERM to arrive and the command to have returned if it does not wait."""

    def run(job: JobRun) -> None:
        if fail_first and job.attempt == 2:
            order.append(f"failed#{job.attempt}")
            raise RuntimeError("first try fails")
        order.append(f"started#{job.attempt}")
        running.set()
        time.sleep(1.0)
        order.append(f"ended#{job.attempt}")

    return DataJob(run=run, max_attempts=3 if fail_first else 1, backoff_s=0.05)


def _sigterm_while(running: threading.Event) -> threading.Thread:
    def send() -> None:
        if running.wait(30):
            os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize("fail_first", [False, True], ids=["rerun", "retry-of-a-rerun"])
def test_a_sigterm_waits_for_a_rerun_or_its_retry_as_for_a_scheduled_job(
    tmp_path: Path, db: Engine, fail_first: bool
) -> None:
    """The stop rule is one for every trigger: the command returns after the attempt in flight
    ended, whether the scheduler, the start's rerun or a retry's timer ran it."""
    job_runs.claim_attempt(db, _nid(1), "fetch", {"entry": "daily-fetch"})
    age_claim(db, _nid(1))  # a dead worker's, so the start reruns the slot
    order: list[str] = []
    running = threading.Event()
    args = _cli_args(tmp_path, heartbeat=tmp_path / "heartbeat.json")
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        job = _held_job(order, running, fail_first=fail_first)
        with use_extensions([Extension(name="x", data_jobs={"fetch": job})]):
            sender = _sigterm_while(running)
            code = jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db)
            sender.join(15)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
    held = 3 if fail_first else 2
    assert code == jobs_worker.EXIT_SIGNAL
    assert order[-2:] == [f"started#{held}", f"ended#{held}"]
    row = _rows(db)[_nid(held)]
    assert (row.status, row.summary.get("ended_by")) == ("stale", "signal")


def test_after_a_stop_the_wait_holds_for_a_scheduled_attempt_in_flight(
    tmp_path: Path, db: Engine
) -> None:
    """A scheduled attempt runs on the scheduler's thread, which the worker does not join: the
    wait at stop holds for its row to leave the in-flight set."""
    release, running = threading.Event(), threading.Event()

    def run(_job: JobRun) -> None:
        running.set()
        release.wait(15)

    worker = _worker(tmp_path, db, {"fetch": DataJob(run=run)})
    worker.start()
    fire = threading.Thread(target=worker.run_attempt, args=("daily-fetch", "fetch", SLOT, 1))
    fire.start()
    assert running.wait(15)
    worker.stop(signalled=True)
    assert worker.wait_ended(0.3) is False
    release.set()
    assert worker.wait_ended(15) is True
    fire.join(15)
    assert _status(db) == {_nid(1): "stale"}
