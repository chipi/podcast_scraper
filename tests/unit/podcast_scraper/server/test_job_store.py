"""The job registry is the ``corpus.jobs`` table (``server.pipeline_job_registry``).

A record keeps its shape through the row: ``natural_id`` = ``job_id``, ``kind`` = ``command_type``,
``finished_at`` = ``ended_at``, everything else in ``detail``. The store refuses without a
``pipeline_rw`` URL (the autouse ``job_store_db`` of this directory supplies the worker database).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from podcast_scraper.db import engines
from podcast_scraper.db.ingestion_runs import mark_job_runs_stale, record_run
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, NoCorpusDatabase, normalize_url
from podcast_scraper.server import jobs as jobs_mod
from podcast_scraper.server.pipeline_job_registry import (
    JobStoreNotConfigured,
    read_jobs,
    with_jobs_locked_mutate,
    with_jobs_locked_read,
    write_jobs_atomic,
)
from tests._database import worker_database_url

pytestmark = [pytest.mark.unit]


def _record(job_id: str, **over: Any) -> dict[str, Any]:
    rec = jobs_mod._new_job_record(
        job_id=job_id,
        argv=["podcast_scraper", "--run-id", job_id],
        log_relpath=f".viewer/jobs/{job_id}.log",
        status=jobs_mod.STATUS_QUEUED,
    )
    rec.update(over)
    return rec


def _sql(statement: str, **params: Any) -> list[Any]:
    url = worker_database_url()
    assert url is not None
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as conn:
            result = conn.execute(text(statement), params)
            return list(result.all()) if result.returns_rows else []
    finally:
        engine.dispose()


def _run_status(natural_id: str) -> str:
    rows = _sql("SELECT status FROM corpus.ingestion_runs WHERE natural_id = :n", n=natural_id)
    return str(rows[0][0])


def test_a_record_round_trips_through_its_row(tmp_path: Path) -> None:
    rec = _record(
        "job-1",
        status="failed",
        started_at="2026-11-29T10:00:00Z",
        ended_at="2026-11-29T10:05:00Z",
        pid=4242,
        boot_id="boot-a",
        exit_code=3,
        error_reason="exit_code_3",
        trigger={"kind": "schedule", "name": "nightly"},
        extra_field=["kept", {"nested": 1}],
    )
    write_jobs_atomic(tmp_path, [rec])
    assert read_jobs(tmp_path) == [rec]


def test_a_fresh_record_with_a_null_end_round_trips(tmp_path: Path) -> None:
    rec = _record("job-2")
    assert rec["ended_at"] is None
    write_jobs_atomic(tmp_path, [rec])
    assert read_jobs(tmp_path) == [rec]


def test_the_row_columns_follow_the_record(tmp_path: Path) -> None:
    rec = _record("job-3", status="succeeded", ended_at="2026-11-29T10:05:00Z", pid=7)
    write_jobs_atomic(tmp_path, [rec])
    row = _sql("SELECT natural_id, kind, status, finished_at, cursor, detail FROM corpus.jobs")[0]
    assert (row[0], row[1], row[2]) == ("job-3", rec["command_type"], "succeeded")
    assert row[3].isoformat() == "2026-11-29T10:05:00+00:00"
    assert row[4] is None
    assert row[5]["pid"] == 7 and row[5]["created_at"] == rec["created_at"]
    assert "job_id" not in row[5] and "status" not in row[5] and "command_type" not in row[5]


def test_an_end_that_is_not_a_time_is_kept_and_leaves_finished_at_null(tmp_path: Path) -> None:
    rec = _record("job-4", ended_at="not-a-time")
    write_jobs_atomic(tmp_path, [rec])
    assert _sql("SELECT finished_at FROM corpus.jobs")[0][0] is None
    assert read_jobs(tmp_path) == [rec]


def test_a_record_with_no_end_field_reads_back_without_one(tmp_path: Path) -> None:
    rec = {"job_id": "bare", "status": "queued"}
    write_jobs_atomic(tmp_path, [rec])
    assert read_jobs(tmp_path) == [rec]


def test_mutate_adds_updates_and_removes(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("a"), _record("b"), _record("c")])

    def fn(jobs: list[dict[str, Any]]) -> str:
        jobs[0]["status"] = "running"
        jobs[0]["pid"] = 99
        del jobs[1]
        jobs.append(_record("d"))
        return "done"

    assert with_jobs_locked_mutate(tmp_path, fn) == "done"
    back = read_jobs(tmp_path)
    assert [j["job_id"] for j in back] == ["a", "c", "d"]
    assert back[0]["status"] == "running" and back[0]["pid"] == 99


def test_mutate_stamps_updated_at_only_on_the_rows_it_changed(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("a"), _record("b")])
    before = dict(_sql("SELECT natural_id, updated_at FROM corpus.jobs"))

    def fn(jobs: list[dict[str, Any]]) -> None:
        jobs[0]["status"] = "running"

    with_jobs_locked_mutate(tmp_path, fn)
    after = dict(_sql("SELECT natural_id, updated_at FROM corpus.jobs"))
    assert after["a"] > before["a"]
    assert after["b"] == before["b"]


def test_a_mutate_that_raises_writes_nothing(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("a")])

    def fn(jobs: list[dict[str, Any]]) -> None:
        jobs[0]["status"] = "running"
        jobs.append(_record("b"))
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        with_jobs_locked_mutate(tmp_path, fn)
    assert [(j["job_id"], j["status"]) for j in read_jobs(tmp_path)] == [("a", "queued")]


def test_read_under_the_lock_does_not_persist(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("x")])

    def peek(jobs: list[dict[str, Any]]) -> int:
        jobs.clear()
        return 7

    assert with_jobs_locked_read(tmp_path, peek) == 7
    assert [j["job_id"] for j in read_jobs(tmp_path)] == ["x"]


def test_write_jobs_atomic_replaces_the_whole_set(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("a"), _record("b")])
    write_jobs_atomic(tmp_path, [_record("b", status="running"), _record("c")])
    back = read_jobs(tmp_path)
    assert [(j["job_id"], j["status"]) for j in back] == [("b", "running"), ("c", "queued")]
    write_jobs_atomic(tmp_path, [])
    assert read_jobs(tmp_path) == []


def test_rows_read_in_the_order_they_were_first_inserted(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("z"), _record("m"), _record("a")])
    assert [j["job_id"] for j in read_jobs(tmp_path)] == ["z", "m", "a"]
    with_jobs_locked_mutate(tmp_path, lambda jobs: jobs.append(_record("b")))
    # An update keeps the row's place.
    with_jobs_locked_mutate(tmp_path, lambda jobs: jobs[0].update(status="running"))
    assert [j["job_id"] for j in read_jobs(tmp_path)] == ["z", "m", "a", "b"]


def test_a_duplicate_job_id_in_the_list_keeps_the_last(tmp_path: Path) -> None:
    write_jobs_atomic(
        tmp_path, [{"job_id": "same", "status": "running"}, {"job_id": "same", "status": "failed"}]
    )
    assert read_jobs(tmp_path) == [{"job_id": "same", "status": "failed"}]


def test_a_record_without_a_job_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="job_id"):
        write_jobs_atomic(tmp_path, [{"status": "queued"}])


def test_a_status_outside_the_set_is_refused_by_the_database(tmp_path: Path) -> None:
    with pytest.raises(DBAPIError, match="jobs_status_check"):
        write_jobs_atomic(tmp_path, [_record("a", status="paused")])
    assert read_jobs(tmp_path) == []


def test_every_status_the_registry_uses_is_accepted(tmp_path: Path) -> None:
    statuses = ["queued", "running", "succeeded", "failed", "cancelled", "stale"]
    write_jobs_atomic(tmp_path, [_record(f"j-{s}", status=s) for s in statuses])
    assert [j["status"] for j in read_jobs(tmp_path)] == statuses


@pytest.mark.parametrize(
    "call",
    [
        lambda root: read_jobs(root),
        lambda root: write_jobs_atomic(root, []),
        lambda root: with_jobs_locked_mutate(root, lambda jobs: None),
        lambda root: with_jobs_locked_read(root, lambda jobs: None),
    ],
)
def test_the_store_refuses_without_a_pipeline_url(
    call: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL)
    with pytest.raises(JobStoreNotConfigured, match=ENV_PIPELINE_RW_URL):
        call(tmp_path)
    assert issubclass(JobStoreNotConfigured, NoCorpusDatabase)
    assert not (tmp_path / ".viewer").exists()


def test_two_concurrent_mutates_serialize_with_no_lost_update(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("counter", n=0)])
    workers, rounds = 2, 15
    errors: list[BaseException] = []
    start = threading.Barrier(workers)

    def bump(jobs: list[dict[str, Any]]) -> None:
        jobs[0]["n"] += 1

    def work() -> None:
        try:
            start.wait()
            for _ in range(rounds):
                with_jobs_locked_mutate(tmp_path, bump)
        except BaseException as exc:  # noqa: BLE001 — re-raised below, on the test's thread
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert read_jobs(tmp_path)[0]["n"] == workers * rounds


def test_callers_behind_a_holder_slower_than_the_pool_timeout_all_get_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pipeline_rw is 1+1. Callers waiting on the advisory lock each held a connection, so a third
    one failed on the pool timeout behind a slow holder (3 of 4 raised TimeoutError at 1+1, 2 of
    4 at 2+1). They wait in the process lock instead, holding none."""
    monkeypatch.setenv("PODCAST_DB_POOL_TIMEOUT_S", "1")
    engines.reset_engines()
    write_jobs_atomic(tmp_path, [_record("a")])
    holding = threading.Event()
    errors: list[BaseException] = []

    def slow(jobs: list[dict[str, Any]]) -> None:
        holding.set()
        time.sleep(2.5)

    def caller() -> None:
        try:
            assert with_jobs_locked_read(tmp_path, len) == 1
        except BaseException as exc:  # noqa: BLE001 — re-raised below, on the test's thread
            errors.append(exc)

    holder = threading.Thread(target=with_jobs_locked_mutate, args=(tmp_path, slow))
    holder.start()
    assert holding.wait(10)
    callers = [threading.Thread(target=caller) for _ in range(4)]
    for t in callers:
        t.start()
    for t in [holder, *callers]:
        t.join()
    engines.reset_engines()
    assert not errors


def test_a_registry_another_process_holds_past_the_timeout_is_busy_not_a_database_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process's hold ends in lock_timeout (55P03) on the advisory lock: a retryable
    state the API answers 503, not an OperationalError that reaches the client as a 500."""
    from podcast_scraper.server import pipeline_job_registry as registry

    monkeypatch.setattr(registry, "LOCK_TIMEOUT_S", 0.2)
    url = worker_database_url()
    assert url is not None
    other = create_engine(normalize_url(url))
    try:
        with other.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": registry.JOBS_LOCK_KEY})
            with pytest.raises(registry.JobRegistryBusy, match="another process"):
                with_jobs_locked_read(tmp_path, len)
    finally:
        other.dispose()
    assert with_jobs_locked_read(tmp_path, len) == 0


def _seed_runs(*natural_ids: str) -> None:
    for natural_id in natural_ids:
        assert record_run(natural_id, None, status="running") == "written"


def test_a_job_reconciled_stale_marks_its_running_runs_stale(tmp_path: Path) -> None:
    running = _record(
        "job-old", status="running", started_at="2000-01-01T00:00:00Z", boot_id="b", pid=None
    )
    other = _record("job-other", status="running", boot_id="b")
    write_jobs_atomic(tmp_path, [running, other])
    _seed_runs("job-old:feed-1", "job-old:feed-2", "job-other:feed-1")
    record_run("job-old:done", None, status="succeeded")

    def fn(jobs: list[dict[str, Any]]) -> list[str]:
        return jobs_mod.reconcile_jobs_inplace(
            jobs, stale_seconds=60, prior_boot_alive=lambda _row: True
        )

    assert with_jobs_locked_mutate(tmp_path, fn) == ["job-old: marked stale (wall-clock timeout)"]
    assert _run_status("job-old:feed-1") == "stale"
    assert _run_status("job-old:feed-2") == "stale"
    assert _run_status("job-old:done") == "succeeded"
    assert _run_status("job-other:feed-1") == "running"
    finished = _sql(
        "SELECT finished_at FROM corpus.ingestion_runs WHERE natural_id = 'job-old:feed-1'"
    )
    assert finished[0][0] is not None


def test_a_job_reconciled_dead_marks_its_running_runs_stale(tmp_path: Path) -> None:
    dead = _record("job-dead", status="running", boot_id="prior-boot", pid=1)
    write_jobs_atomic(tmp_path, [dead])
    _seed_runs("job-dead:feed-1")

    def fn(jobs: list[dict[str, Any]]) -> list[str]:
        return jobs_mod.reconcile_jobs_inplace(
            jobs, stale_seconds=0, prior_boot_alive=lambda _row: False
        )

    with_jobs_locked_mutate(tmp_path, fn)
    assert read_jobs(tmp_path)[0]["exit_code"] == -1
    assert _run_status("job-dead:feed-1") == "stale"


@pytest.mark.parametrize("exit_code", [2, -9])
def test_a_failed_job_closes_the_runs_it_left_running(tmp_path: Path, exit_code: int) -> None:
    # A job is marked failed once its process has exited; one killed with no unwind (-9, the OOM
    # killer) never closed its own rows, which then stayed ``running`` for good.
    write_jobs_atomic(tmp_path, [_record("job-x", status="running")])
    _seed_runs("job-x:feed-1")

    def fn(jobs: list[dict[str, Any]]) -> None:
        jobs[0].update(status="failed", exit_code=exit_code)

    with_jobs_locked_mutate(tmp_path, fn)
    assert _run_status("job-x:feed-1") == "stale"


def test_a_failed_job_keeps_the_end_its_process_wrote(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("job-x", status="running")])
    assert record_run("job-x:feed-1", None, status="failed") == "written"

    def fn(jobs: list[dict[str, Any]]) -> None:
        jobs[0].update(status="failed", exit_code=2)

    with_jobs_locked_mutate(tmp_path, fn)
    assert _run_status("job-x:feed-1") == "failed"


def test_mark_job_runs_stale_matches_the_job_id_prefix_only(tmp_path: Path) -> None:
    _seed_runs("j1:feed", "j1", "j10:feed", "j_2:feed", "jx2:feed")
    engine = engines.pipeline_rw_engine()
    assert mark_job_runs_stale(engine, ["j1"]) == 2
    assert _run_status("j1:feed") == "stale" and _run_status("j1") == "stale"
    assert _run_status("j10:feed") == "running"
    # ``_`` is a LIKE wildcard: ``j_2`` must not reach ``jx2``.
    assert mark_job_runs_stale(engine, ["j_2"]) == 1
    assert _run_status("jx2:feed") == "running"
    assert mark_job_runs_stale(engine, []) == 0
