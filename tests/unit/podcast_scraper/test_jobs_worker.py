"""The jobs worker and a data job's ``ingestion_runs`` rows (RFC-141 §7 phase 1a, #2836)."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.engine import Engine

from podcast_scraper import cli, extensions, jobs_worker
from podcast_scraper.db import engines, ingestion_runs, intents, job_runs, operations_rows
from podcast_scraper.db.schema import ingestion_runs as runs_table, sources
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, ENV_URL, normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.extensions import CliCommand, DataJob, Extension, JobRun, use_extensions
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = pytest.mark.unit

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
def db(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:  # noqa: F811
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    # The worker opens the plane engines at start (RFC-141 §7, #2845): the plane's URL too.
    monkeypatch.setenv(ENV_URL, url)
    engines.reset_engines()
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
                    runs_table.c.job_kind,
                    runs_table.c.summary,
                    runs_table.c.finished_at,
                ).order_by(runs_table.c.natural_id)
            ).all()
        )


def _status(engine: Engine) -> dict[str, str]:
    return {r.natural_id: r.status for r in _rows(engine)}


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


def age_claim(db: Engine, natural_id: str, seconds: float = 3600.0) -> None:
    """A row claimed ``seconds`` ago whose worker never beat since: one a dead worker left."""
    from sqlalchemy import text

    with db.begin() as conn:
        conn.execute(
            text(
                "update corpus.ingestion_runs set created_at = now() - make_interval(secs => :s)"
                " where natural_id = :nid"
            ),
            {"s": seconds, "nid": natural_id},
        )


def _pipeline_run(db: Engine, natural_id: str, **values: Any) -> None:
    with db.begin() as conn:
        conn.execute(insert(runs_table).values(natural_id=natural_id, status="running", **values))


# --- the rows -----------------------------------------------------------


def test_the_claim_is_insert_or_nothing_and_never_overwrites(db: Engine) -> None:
    nid = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    assert nid == "job:daily-fetch:2026-12-25T04:00:00Z:1"
    assert job_runs.claim_attempt(db, nid, "fetch", {"attempt": 1}) is True
    assert job_runs.end_attempt(db, nid, job_runs.SUCCEEDED, {"counts": {"n": 3}}) is True
    assert job_runs.claim_attempt(db, nid, "fetch", {"attempt": 99}) is False
    [row] = _rows(db)
    assert (row.status, row.job_kind, row.summary) == (
        "succeeded",
        "fetch",
        {"attempt": 1, "counts": {"n": 3}},
    )


def test_the_slot_in_the_id_is_utc_whatever_zone_it_came_in(db: Engine) -> None:
    local = SLOT.astimezone(timezone(timedelta(hours=2)))
    assert job_runs.attempt_natural_id("e", local, 2) == "job:e:2026-12-25T04:00:00Z:2"


def test_an_ended_attempt_is_not_reopened_or_rewritten(db: Engine) -> None:
    nid = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    job_runs.claim_attempt(db, nid, "fetch", {})
    assert job_runs.end_attempt(db, nid, job_runs.STALE, {"ended_by": "signal"})
    assert job_runs.end_attempt(db, nid, job_runs.SUCCEEDED) is False
    assert job_runs.merge_summary(db, nid, {"counts": {"n": 1}}) is False
    assert _status(db) == {nid: "stale"}
    with pytest.raises(ValueError):
        job_runs.end_attempt(db, nid, "running")


def test_the_sweep_marks_only_this_schedules_running_job_rows(db: Engine) -> None:
    mine = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    mine_done = job_runs.attempt_natural_id("daily-fetch", SLOT, 2)
    other_schedule = job_runs.attempt_natural_id("daily-fetch-2", SLOT, 1)
    for nid in (mine, mine_done, other_schedule):
        job_runs.claim_attempt(db, nid, "fetch", {})
    job_runs.end_attempt(db, mine_done, job_runs.FAILED)
    # A pipeline run is a running row too, and one whose key even starts like a job id.
    _pipeline_run(db, "job-7:podcast:abc")
    _pipeline_run(db, "job:daily-fetch:not-a-job-row")
    assert job_runs.mark_entries_stale(db, ["daily-fetch", "paused"]) == 1
    assert _status(db) == {
        mine: "stale",
        mine_done: "failed",
        other_schedule: "running",
        "job-7:podcast:abc": "running",
        "job:daily-fetch:not-a-job-row": "running",
    }


def test_the_pipeline_readers_and_writers_leave_job_rows_alone(db: Engine) -> None:
    nid = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    job_runs.claim_attempt(db, nid, "fetch", {"job_kind": "fetch"})
    job_runs.end_attempt(db, nid, job_runs.SUCCEEDED, {"counts": {"n": 1}})
    stale_too = job_runs.attempt_natural_id("daily-fetch", SLOT, 2)
    job_runs.claim_attempt(db, stale_too, "fetch", {})
    _pipeline_run(db, "run-1", summary={"metrics": {}})
    # One job row under a key: the prefix lookup would find exactly it without the filter.
    solo = job_runs.attempt_natural_id("solo", SLOT, 1)
    job_runs.claim_attempt(db, solo, "fetch", {})
    # A source whose newest row is a job row that names it: its newest run is still the
    # pipeline's.
    with db.begin() as conn:
        source_id = conn.execute(
            insert(sources)
            .values(natural_id="podcast:s", content_type="podcast_episode", title="S")
            .returning(sources.c.source_id)
        ).scalar_one()
        conn.execute(
            insert(runs_table).values(
                natural_id="run-2:podcast:s",
                status="succeeded",
                source_id=source_id,
                created_at=SLOT,
            )
        )
        conn.execute(
            insert(runs_table).values(
                natural_id="job:sourced:2026-12-26T04:00:00Z:1",
                status="running",
                job_kind="fetch",
                source_id=source_id,
                created_at=SLOT.replace(day=26),
            )
        )
    with db.connect() as conn:
        assert [
            r["natural_id"] for r in intents.ingestion_run_summaries(conn, 10, viewer=Viewer.ADMIN)
        ] == ["run-1"]
        assert operations_rows.resolve_run_id(conn, "job:solo") is None
        [shown] = operations_rows.source_run_status(conn=conn)
        assert (shown["run"], shown["run_status"]) == ("run-2", "succeeded")
    # The job reconcile's marking goes by job id prefix; a job row is never its run.
    assert ingestion_runs.mark_job_runs_stale(db, ["job"]) == 0
    assert _status(db)[stale_too] == "running"
    # A pipeline upsert on a job row's id does nothing to it.
    assert ingestion_runs.record_run(stale_too, None, status="failed") == "written"
    assert _status(db)[stale_too] == "running"


# --- the worker -----------------------------------------------------------


def test_one_row_per_attempt_and_a_retry_after_a_failure(tmp_path: Path, db: Engine) -> None:
    seen: list[JobRun] = []

    def fetch(run: JobRun) -> None:
        seen.append(run)
        run.record({"fetched": run.attempt})
        if run.attempt == 1:
            raise RuntimeError("upstream 503")

    worker = _started(tmp_path, db, {"fetch": DataJob(fetch, max_attempts=3, backoff_s=0.0)})
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "failed"
        deadline = time.monotonic() + 10
        while len(seen) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        while worker.in_flight and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        worker.stop()
    first, second = (job_runs.attempt_natural_id("daily-fetch", SLOT, n) for n in (1, 2))
    rows = {r.natural_id: r for r in _rows(db)}
    assert list(rows) == [first, second]
    assert rows[first].status == "failed"
    assert rows[first].summary["error"] == {"type": "RuntimeError", "message": "upstream 503"}
    assert rows[second].status == "succeeded"
    assert rows[second].summary == {
        "job_kind": "fetch",
        "entry": "daily-fetch",
        "slot": "2026-12-25T04:00:00Z",
        "attempt": 2,
        "max_attempts": 3,
        "first_attempt": first,
        "counts": {"fetched": 2},
        # The worker that claimed it (#2843).
        "worker": worker.worker_id,
    }
    assert all(r.job_kind == "fetch" and r.finished_at is not None for r in rows.values())
    assert [(r.slot, r.run_id, r.first_run_id) for r in seen] == [
        (SLOT, first, first),
        (SLOT, second, first),
    ]


def test_attempts_stop_at_max_attempts(tmp_path: Path, db: Engine) -> None:
    calls: list[int] = []

    def always_fails(run: JobRun) -> None:
        calls.append(run.attempt)
        raise ValueError("no")

    worker = _started(tmp_path, db, {"fetch": DataJob(always_fails, max_attempts=2)})
    try:
        worker.run_attempt("daily-fetch", "fetch", SLOT, 1)
        deadline = time.monotonic() + 10
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.2)
    finally:
        worker.stop()
    assert calls == [1, 2]
    assert sorted(_status(db).values()) == ["failed", "failed"]


def test_the_back_off_does_not_hold_the_next_slot(tmp_path: Path, db: Engine) -> None:
    def fails_on_the_first_slot(run: JobRun) -> None:
        if run.slot == SLOT:
            raise RuntimeError("down")

    job = DataJob(fails_on_the_first_slot, max_attempts=2, backoff_s=30.0)
    worker = _started(tmp_path, db, {"fetch": job})
    try:
        started = time.monotonic()
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "failed"
        nxt = SLOT.replace(day=26)
        assert worker.run_attempt("daily-fetch", "fetch", nxt, 1) == "succeeded"
        assert time.monotonic() - started < 10
    finally:
        worker.stop()
    # Stopped before its back-off ended: the retry never ran.
    assert sorted(_status(db).items()) == [
        ("job:daily-fetch:2026-12-25T04:00:00Z:1", "failed"),
        ("job:daily-fetch:2026-12-26T04:00:00Z:1", "succeeded"),
    ]


def test_a_signal_marks_the_in_flight_row_before_exit(tmp_path: Path, db: Engine) -> None:
    entered, release = threading.Event(), threading.Event()

    def slow(run: JobRun) -> None:
        entered.set()
        release.wait(10)

    worker = _started(tmp_path, db, {"fetch": DataJob(slow)})
    outcome: list[str] = []
    thread = threading.Thread(
        target=lambda: outcome.append(worker.run_attempt("daily-fetch", "fetch", SLOT, 1))
    )
    thread.start()
    assert entered.wait(10)
    assert worker.stop(signalled=True) == 1
    [row] = _rows(db)
    assert (row.status, row.summary["ended_by"]) == ("stale", "signal")
    release.set()
    thread.join(10)
    # The job ending after the signal does not reopen or rewrite the row.
    assert outcome == ["stale"] and _status(db) == {row.natural_id: "stale"}


def test_a_restart_marks_the_row_left_running_and_not_a_pipeline_run(
    tmp_path: Path, db: Engine
) -> None:
    left = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    job_runs.claim_attempt(db, left, "fetch", {})  # a worker that died mid-attempt
    age_claim(db, left)  # an hour ago, with no beat since (#2843)
    _pipeline_run(db, "job-7:podcast:abc")
    worker = _worker(tmp_path, db, {"fetch": DataJob(lambda run: None)})
    try:
        assert worker.start() == 1
        assert worker.wait_catch_up(10.0)
    finally:
        worker.stop()
    # The interrupted slot runs once more as its next attempt (#2844). The slots from it to the
    # real clock came while no worker ran: each has its missed row.
    rerun = job_runs.attempt_natural_id("daily-fetch", SLOT, 2)
    status = _status(db)
    ran = {nid: s for nid, s in status.items() if s != job_runs.MISSED}
    assert ran == {left: "stale", rerun: "succeeded", "job-7:podcast:abc": "running"}
    assert all(nid > rerun for nid, s in status.items() if s == job_runs.MISSED)


def test_the_worker_runs_its_entry_on_schedule(tmp_path: Path, db: Engine) -> None:
    ran = threading.Event()
    runs: list[JobRun] = []

    def fetch(run: JobRun) -> None:
        runs.append(run)
        ran.set()

    # The fire comes two seconds after the 04:00 slot, as a cron fire does: the slot is 04:00.
    worker = _started(
        tmp_path, db, {"fetch": DataJob(fetch)}, clock=lambda: SLOT + timedelta(seconds=2)
    )
    try:
        sch = worker._service._scheduler
        assert sorted(j.id for j in sch.get_jobs()) == ["daily-fetch"]
        # Bring the cron's next fire to now: the scheduler fires it through the worker's spawn.
        sch.get_job("daily-fetch").modify(next_run_time=datetime.now(timezone.utc))
        assert ran.wait(15)
        deadline = time.monotonic() + 10
        while worker.in_flight and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        worker.stop()
    [run] = runs
    assert (run.name, run.kind, run.attempt, run.corpus_root) == (
        "daily-fetch",
        "fetch",
        1,
        tmp_path,
    )
    assert (run.slot.hour, run.slot.minute, run.slot.tzinfo) == (4, 0, timezone.utc)
    assert _status(db) == {run.run_id: "succeeded"}
    assert (tmp_path / jobs_worker.HEARTBEAT_RELPATH).is_file()
    assert not (tmp_path / ".viewer/scheduler_state.json").exists()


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
    with pytest.raises(jobs_worker.WorkerRefused, match=None) as caught:
        _worker(tmp_path, db, jobs, text=text).start()
    assert why in str(caught.value)


def test_no_pipeline_engine_is_a_refusal(tmp_path: Path) -> None:
    def no_engine() -> Any:
        raise engines.DatabaseNotConfigured("no pipeline URL")

    worker = jobs_worker.JobsWorker(
        _schedule(tmp_path), tmp_path, engine=no_engine, jobs={"fetch": DataJob(lambda r: None)}
    )
    with pytest.raises(jobs_worker.WorkerRefused, match="no pipeline engine"):
        worker.start()


def test_no_scheduling_library_is_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__

    def without_apscheduler(name: str, *args: Any, **kw: Any) -> Any:
        if name == "apscheduler":
            raise ImportError("No module named 'apscheduler'")
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", without_apscheduler)
    worker = jobs_worker.JobsWorker(
        _schedule(tmp_path), tmp_path, engine=lambda: None, jobs={"fetch": DataJob(lambda r: None)}
    )
    with pytest.raises(jobs_worker.WorkerRefused, match="scheduling library"):
        worker.start()


def test_a_kind_declared_twice_or_also_a_job_kind_is_refused() -> None:
    job = DataJob(lambda r: None)
    with use_extensions(
        [
            Extension(name="a", data_jobs={"fetch": job}),
            Extension(name="b", data_jobs={"fetch": job}),
        ]
    ):
        with pytest.raises(ValueError, match="declared twice"):
            extensions.data_jobs()
    with use_extensions(
        [Extension(name="a", data_jobs={"fetch": job}, job_kinds={"fetch": lambda *a: None})]
    ):
        with pytest.raises(ValueError, match="also a scheduled job kind"):
            extensions.data_jobs()
    with pytest.raises(ValueError):
        DataJob(lambda r: None, max_attempts=0)


def test_the_command_exits_non_zero_on_a_broken_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> Any:
        raise TypeError("entry point fetch (pkg:EXT) is not an Extension")

    monkeypatch.setattr(extensions, "data_jobs", broken)
    args = jobs_worker.parse_jobs_argv(
        ["run", "--schedule", str(_schedule(tmp_path)), "--corpus-root", str(tmp_path)]
    )
    with caplog.at_level(logging.ERROR):
        assert jobs_worker.run_jobs_cli(args, logging.getLogger("t"), install_signals=False) == 2
    assert "did not load" in caplog.text


def test_the_command_exits_non_zero_without_an_enabled_job(tmp_path: Path) -> None:
    args = jobs_worker.parse_jobs_argv(
        [
            "run",
            "--schedule",
            str(_schedule(tmp_path, "data_jobs: []\n")),
            "--corpus-root",
            str(tmp_path),
        ]
    )
    with use_extensions([Extension(name="x", data_jobs={"fetch": DataJob(lambda r: None)})]):
        code = jobs_worker.run_jobs_cli(
            args, logging.getLogger("t"), engine=lambda: None, install_signals=False
        )
    assert code == 2


def test_jobs_is_the_platforms_command_before_any_extensions(tmp_path: Path) -> None:
    def never(argv: Any) -> Any:
        raise AssertionError("an extension's jobs command was dispatched")

    squatter = Extension(
        name="x", cli_commands={"jobs": CliCommand(parse=never, run=lambda args, log: 9)}
    )
    with use_extensions([squatter]):
        args = cli.parse_args(
            ["jobs", "run", "--schedule", "s.yaml", "--corpus-root", str(tmp_path)]
        )
    assert (args.command, args.jobs_command, args.schedule) == ("jobs", "run", Path("s.yaml"))
    with pytest.raises(SystemExit):
        jobs_worker.parse_jobs_argv(["run", "--config", "s.yaml", "--corpus-root", "."])


def test_the_servers_schedule_still_refuses_a_data_kind(tmp_path: Path) -> None:
    from podcast_scraper.server.scheduler import parse_scheduled_jobs, ScheduledJobsParseError

    with use_extensions([Extension(name="x", data_jobs={"fetch": DataJob(lambda r: None)})]):
        with pytest.raises(ScheduledJobsParseError, match="kind must be one of"):
            parse_scheduled_jobs('scheduled_jobs:\n  - {name: x, cron: "0 4 * * *", kind: fetch}\n')
