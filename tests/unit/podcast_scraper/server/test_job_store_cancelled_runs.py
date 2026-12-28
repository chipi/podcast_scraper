"""A cancelled job's per-feed runs still ``running`` are closed when the job is (batch 5: g95's
run 9587, the last feed of a nightly cancelled with exit 130, stayed ``running`` 18 days). A
cancel can end in a stopped container with no unwind, so the job's process may never close them.
A run its process already closed keeps its own end."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.ingestion_runs import record_run
from podcast_scraper.server.pipeline_job_registry import with_jobs_locked_mutate, write_jobs_atomic
from tests.unit.podcast_scraper.server.test_job_store import _record, _run_status, _seed_runs

pytestmark = [pytest.mark.unit]


def _cancel(tmp_path: Path, job_id: str, exit_code: Any) -> None:
    def fn(jobs: list[dict[str, Any]]) -> None:
        for j in jobs:
            if j["job_id"] == job_id:
                j.update(status="cancelled", exit_code=exit_code)

    with_jobs_locked_mutate(tmp_path, fn)


@pytest.mark.parametrize("exit_code", [130, None, -1])
def test_a_cancelled_jobs_running_runs_are_closed(tmp_path: Path, exit_code: Any) -> None:
    write_jobs_atomic(tmp_path, [_record("job-c", status="running"), _record("job-o")])
    _seed_runs("job-c:feed-1", "job-c:feed-2", "job-o:feed-1")
    record_run("job-c:feed-0", None, status="failed")
    _cancel(tmp_path, "job-c", exit_code)
    assert _run_status("job-c:feed-1") == "stale"
    assert _run_status("job-c:feed-2") == "stale"
    assert _run_status("job-c:feed-0") == "failed", "an end its process wrote is kept"
    assert _run_status("job-o:feed-1") == "running", "another job's run is not touched"


def test_a_job_already_cancelled_closes_nothing_again(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_record("job-c", status="cancelled", exit_code=130)])
    _seed_runs("job-c:feed-1")

    def fn(jobs: list[dict[str, Any]]) -> None:
        jobs[0].update(error_reason="cancelled again")

    with_jobs_locked_mutate(tmp_path, fn)
    assert _run_status("job-c:feed-1") == "running", "only the move to cancelled closes runs"
