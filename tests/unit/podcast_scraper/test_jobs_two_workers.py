"""Two workers on one schedule database (#2843): each attempt records the worker that claimed it,
and that worker's heartbeat stamps the row while it runs. A start's sweep marks stale only the
attempts this worker claimed, or those whose worker's beat has stopped, never a live worker's
running attempt. The sweep runs again on every beat, so a worker restarted at once still closes
the attempts its predecessor left, once their beat has stopped, and runs the slot once more."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import job_runs
from podcast_scraper.extensions import DataJob, JobRun
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _status,
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

NID = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)


def _age(
    db: Engine, natural_id: str, *, beat_s: float | None, created_s: float  # noqa: F811
) -> None:
    """Set the row's claim ``created_s`` and its last beat ``beat_s`` seconds in the past."""
    with db.begin() as conn:
        conn.execute(
            text(
                "update corpus.ingestion_runs set created_at = now() - make_interval(secs => :c),"
                " summary = case when cast(:b as double precision) is null"
                " then summary - 'beat_at'"
                " else summary || jsonb_build_object('beat_at', now() - make_interval(secs => :b))"
                " end where natural_id = :nid"
            ),
            {"c": created_s, "b": beat_s, "nid": natural_id},
        )


def _left_running(db: Engine, worker: str = "dead-host:1:aaaaaaaa") -> None:  # noqa: F811
    job_runs.claim_attempt(db, NID, "fetch", {"entry": "daily-fetch", "worker": worker})


def test_a_second_worker_leaves_the_first_workers_running_attempt(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    entered, release = threading.Event(), threading.Event()

    def slow(_run: JobRun) -> None:
        entered.set()
        release.wait(10)

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _worker(tmp_path / "a", db, {"fetch": DataJob(run=slow)}, clock=lambda: SLOT)
    first.start()
    outcome: list[str] = []
    thread = threading.Thread(
        target=lambda: outcome.append(first.run_attempt("daily-fetch", "fetch", SLOT, 1))
    )
    thread.start()
    assert entered.wait(10)
    second = _worker(tmp_path / "b", db, {"fetch": DataJob(run=slow)}, clock=lambda: SLOT)
    try:
        assert second.start() == 0
        assert second.wait_catch_up(10.0)
        assert _status(db) == {NID: "running"}
        [row] = _rows(db)
        assert row.summary["worker"] == first.worker_id != second.worker_id
    finally:
        release.set()
        thread.join(10)
        second.stop()
        first.stop()
    assert outcome == ["succeeded"] and _status(db) == {NID: "succeeded"}


def test_an_attempt_whose_worker_stopped_beating_is_swept_and_run_again(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _left_running(db)
    _age(db, NID, beat_s=3600.0, created_s=7200.0)
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    try:
        assert worker.start() == 1
        assert worker.wait_catch_up(10.0)
    finally:
        worker.stop()
    assert _status(db) == {
        NID: "stale",
        job_runs.attempt_natural_id("daily-fetch", SLOT, 2): "succeeded",
    }


def test_a_long_attempt_that_still_beats_is_left(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    _left_running(db, "live-host:2:bbbbbbbb")
    _age(db, NID, beat_s=1.0, created_s=7200.0)
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    try:
        assert worker.start() == 0
    finally:
        worker.stop()
    assert _status(db) == {NID: "running"}


def test_an_attempt_with_no_beat_is_judged_by_its_claim(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """A row an older worker claimed carries no beat: its claim time stands in for one."""
    _left_running(db)
    _age(db, NID, beat_s=None, created_s=7200.0)
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    try:
        assert worker.start() == 1
    finally:
        worker.stop()


def test_the_beat_stamps_each_in_flight_attempt(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    entered, release = threading.Event(), threading.Event()

    def slow(_run: JobRun) -> None:
        entered.set()
        release.wait(10)

    worker = _worker(tmp_path, db, {"fetch": DataJob(run=slow)}, clock=lambda: SLOT)
    worker.start()
    thread = threading.Thread(target=lambda: worker.run_attempt("daily-fetch", "fetch", SLOT, 1))
    thread.start()
    try:
        assert entered.wait(10)
        _age(db, NID, beat_s=3600.0, created_s=7200.0)
        worker._tick()
        with db.connect() as conn:
            age = conn.execute(
                text(
                    "select extract(epoch from now() - (summary->>'beat_at')::timestamptz)"
                    " from corpus.ingestion_runs where natural_id = :nid"
                ),
                {"nid": NID},
            ).scalar_one()
        assert age < 60
        assert _status(db) == {NID: "running"}
    finally:
        release.set()
        thread.join(10)
        worker.stop()


def test_a_beat_sweeps_what_a_predecessor_left_once_its_beat_stopped(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Restarted at once, the worker leaves its predecessor's fresh attempt; a later beat, after
    that attempt's beat has stopped, closes it and runs the slot once more."""
    _left_running(db)
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    try:
        assert worker.start() == 0
        assert _status(db) == {NID: "running"}
        _age(db, NID, beat_s=3600.0, created_s=7200.0)
        worker._tick()
        assert worker.wait_catch_up(10.0)
    finally:
        worker.stop()
    assert _status(db) == {
        NID: "stale",
        job_runs.attempt_natural_id("daily-fetch", SLOT, 2): "succeeded",
    }


def test_the_heartbeat_file_names_the_worker(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    import json

    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    worker.start()
    worker.stop()
    body = json.loads((tmp_path / jobs_worker.HEARTBEAT_RELPATH).read_text(encoding="utf-8"))
    assert body["worker"] == worker.worker_id


def test_two_workers_have_different_ids(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    jobs: dict[str, Any] = {"fetch": DataJob(run=lambda _r: None)}
    assert _worker(tmp_path, db, jobs).worker_id != _worker(tmp_path, db, jobs).worker_id


def test_a_fresh_claim_of_this_worker_outside_in_flight_is_left(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """The window between a claim and its entry in the in-flight set (or between the sweep's
    snapshot of that set and its update): this worker's own fresh row is not closed, since only a
    stopped beat closes a row."""
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    try:
        assert worker.start() == 0
        _left_running(db, worker.worker_id)
        worker._tick()
        assert worker.wait_catch_up(10.0)
    finally:
        worker.stop()
    assert _status(db) == {NID: "running"}


def test_the_default_stale_after_is_five_beats(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    """No override: 140 s since the last beat is a live attempt, 160 s a dead one."""
    assert jobs_worker.STALE_AFTER_S == 5 * jobs_worker.HEARTBEAT_EVERY_S == 150.0
    live = job_runs.attempt_natural_id("daily-fetch", SLOT, 1)
    dead = job_runs.attempt_natural_id("weekly-fetch", SLOT, 1)
    text_ = (
        "data_jobs:\n"
        '  - name: daily-fetch\n    cron: "0 4 * * *"\n    kind: fetch\n'
        '  - name: weekly-fetch\n    cron: "0 4 * * 5"\n    kind: fetch\n'
    )
    job_runs.claim_attempt(db, live, "fetch", {"entry": "daily-fetch", "worker": "h:1:a"})
    job_runs.claim_attempt(db, dead, "fetch", {"entry": "weekly-fetch", "worker": "h:1:a"})
    _age(db, live, beat_s=140.0, created_s=7200.0)
    _age(db, dead, beat_s=160.0, created_s=7200.0)
    worker = jobs_worker.JobsWorker(
        tmp_path / "jobs.yaml",
        tmp_path,
        engine=lambda: db,
        jobs={"fetch": DataJob(run=lambda _r: None)},
        heartbeat_every_s=3600.0,
        clock=lambda: SLOT,
    )
    (tmp_path / "jobs.yaml").write_text(text_, encoding="utf-8")
    try:
        assert worker.start() == 1
    finally:
        worker.stop()
    status = _status(db)
    assert (status[live], status[dead]) == ("running", "stale")


def test_a_tick_whose_rerun_planning_fails_keeps_beating(
    tmp_path: Path, db: Engine, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A database error after the sweep (planning the reruns) is logged, and the beat thread goes
    on: a dead beat would have every other worker close this one's attempts."""
    ticks: list[int] = []
    worker = _worker(
        tmp_path,
        db,
        {"fetch": DataJob(run=lambda _r: None)},
        clock=lambda: SLOT,
        heartbeat_every_s=0.05,
    )

    def broken(_entries: Any) -> Any:
        ticks.append(1)
        raise RuntimeError("connection lost")

    monkeypatch.setattr(worker, "_sweep", lambda: 1)
    monkeypatch.setattr(worker, "_plan_reruns", broken)
    worker._prepare()
    worker._open_engine()
    beat = threading.Thread(target=worker._beat_loop, daemon=True)
    beat.start()
    deadline = time.monotonic() + 10
    while len(ticks) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stop()
    beat.join(10)
    assert len(ticks) >= 3


def test_a_hand_run_beats_its_attempt_so_a_live_worker_leaves_it(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """``jobs once`` beside a running worker: its attempt is stamped while it runs, so the other
    worker's sweep, past the stale-after, does not close it and run the slot again."""
    entered, release = threading.Event(), threading.Event()

    def slow(_run: JobRun) -> None:
        entered.set()
        release.wait(10)

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    hand = _worker(
        tmp_path / "a",
        db,
        {"fetch": DataJob(run=slow)},
        clock=lambda: SLOT,
        heartbeat_every_s=0.05,
        stale_after_s=0.5,
    )
    outcome: list[str] = []
    thread = threading.Thread(target=lambda: outcome.append(hand.run_once("daily-fetch")))
    thread.start()
    other = _worker(
        tmp_path / "b", db, {"fetch": DataJob(run=slow)}, clock=lambda: SLOT, stale_after_s=0.5
    )
    try:
        assert entered.wait(10)
        time.sleep(1.0)  # past the other worker's stale-after, with the hand run's beat going
        assert other.start() == 0
        assert _status(db) == {NID: "running"}
    finally:
        release.set()
        thread.join(10)
        other.stop()
    assert outcome == ["succeeded"]


def test_wait_catch_up_waits_for_every_rerun_thread(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=lambda _r: None)}, clock=lambda: SLOT)
    done = threading.Event()
    slow = threading.Thread(target=lambda: done.wait(0.5), daemon=True)
    fast = threading.Thread(target=lambda: None, daemon=True)
    slow.start()
    fast.start()
    worker._catching_up = [slow, fast]
    assert worker.wait_catch_up(5.0)
    assert not slow.is_alive()


def test_the_sweep_never_closes_this_workers_in_flight_attempt(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """When this worker's own stamp failed to write (the database was briefly away), its sweep still
    leaves the attempt it is running."""
    entered, release = threading.Event(), threading.Event()

    def slow(_run: JobRun) -> None:
        entered.set()
        release.wait(10)

    worker = _worker(tmp_path, db, {"fetch": DataJob(run=slow)}, clock=lambda: SLOT)
    worker.start()
    thread = threading.Thread(target=lambda: worker.run_attempt("daily-fetch", "fetch", SLOT, 1))
    thread.start()
    try:
        assert entered.wait(10)
        _age(db, NID, beat_s=3600.0, created_s=7200.0)
        assert worker._sweep() == 0
        assert _status(db) == {NID: "running"}
    finally:
        release.set()
        thread.join(10)
        worker.stop()
