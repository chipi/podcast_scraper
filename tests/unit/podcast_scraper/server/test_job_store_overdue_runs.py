"""A terminal job's runs still ``running`` one job wall clock after it ended are closed (Eval's row
27 review, G1). In Docker exec mode a cancel or a failed client can leave the job's container alive,
and the rows it opens after the job's end are seen by no status change. The sweep is bounded: a
job that ended more than two wall clocks ago (g95's run 9587, 12-10) is left to a data migration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.server.pipeline_job_registry import with_jobs_locked_mutate, write_jobs_atomic
from tests.unit.podcast_scraper.server.test_job_store import _record, _run_status, _seed_runs

pytestmark = [pytest.mark.unit]

WALL = 100


def _ended(seconds_ago: float) -> str:
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return moment.isoformat().replace("+00:00", "Z")


def _sweep(tmp_path: Path) -> None:
    """A registry write that changes no job: only the sweep can close a run."""
    with_jobs_locked_mutate(tmp_path, lambda jobs: None)


@pytest.fixture(autouse=True)
def _wall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PODCAST_JOB_STALE_SECONDS", str(WALL))


def _job(job_id: str, status: str, seconds_ago: Any) -> dict[str, Any]:
    ended = _ended(seconds_ago) if seconds_ago is not None else None
    return _record(job_id, status=status, ended_at=ended, exit_code=1)


@pytest.mark.parametrize("status", ["cancelled", "failed", "stale", "succeeded"])
def test_a_terminal_jobs_runs_left_running_past_one_wall_clock_are_closed(
    tmp_path: Path, status: str
) -> None:
    write_jobs_atomic(tmp_path, [_job("job-a", status, 1.5 * WALL)])
    _seed_runs("job-a:feed-1", "job-a:feed-2")
    _sweep(tmp_path)
    assert _run_status("job-a:feed-1") == "stale"
    assert _run_status("job-a:feed-2") == "stale"


def test_the_runs_of_a_job_inside_its_grace_are_left_running(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_job("job-a", "cancelled", 0.5 * WALL)])
    _seed_runs("job-a:feed-1")
    _sweep(tmp_path)
    assert _run_status("job-a:feed-1") == "running"


def test_a_job_that_ended_before_the_window_is_left_alone(tmp_path: Path) -> None:
    write_jobs_atomic(tmp_path, [_job("job-old", "cancelled", 2.5 * WALL)])
    _seed_runs("job-old:feed-1")
    _sweep(tmp_path)
    assert _run_status("job-old:feed-1") == "running"


def test_a_job_like_g95s_run_9587_is_left_to_its_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default wall clock (24 h), and a nightly cancelled 18 days ago."""
    monkeypatch.delenv("PODCAST_JOB_STALE_SECONDS")
    write_jobs_atomic(tmp_path, [_job("job-9587", "cancelled", 18 * 86400)])
    _seed_runs("job-9587:feed-1")
    _sweep(tmp_path)
    assert _run_status("job-9587:feed-1") == "running"


def test_a_running_job_or_one_with_no_end_is_not_swept(tmp_path: Path) -> None:
    write_jobs_atomic(
        tmp_path,
        [_job("job-live", "running", 1.5 * WALL), _job("job-noend", "cancelled", None)],
    )
    _seed_runs("job-live:feed-1", "job-noend:feed-1")
    _sweep(tmp_path)
    assert _run_status("job-live:feed-1") == "running"
    assert _run_status("job-noend:feed-1") == "running"


def test_a_wall_clock_of_zero_sweeps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PODCAST_JOB_STALE_SECONDS", "0")
    write_jobs_atomic(tmp_path, [_job("job-a", "cancelled", 1.5 * WALL)])
    _seed_runs("job-a:feed-1")
    _sweep(tmp_path)
    assert _run_status("job-a:feed-1") == "running"
