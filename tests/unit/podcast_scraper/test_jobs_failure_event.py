"""A failed data job attempt emits ``data_job.failed``, so an alert needs no poll of the rows.

``final`` says no retry follows: the alert to page on. The error's message stays in the row only
(``jobs list``); the event carries its type and the row's id.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from podcast_scraper.db import job_runs
from podcast_scraper.extensions import DataJob, JobRun
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _started,
    _worker,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit


def _boom(run: JobRun) -> None:
    raise RuntimeError("upstream 503 for secret-path")


def _ok(run: JobRun) -> None:
    pass


def _events(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    out = []
    for rec in caplog.records:
        if rec.name == "podcast_scraper.events":
            body = json.loads(rec.getMessage())
            if body["event_type"] == "data_job.failed":
                out.append(body)
    return out


def _wait_ended(db: Engine, n: int) -> None:  # noqa: F811
    for _ in range(500):
        if sum(1 for r in _rows(db) if r.status != "running") >= n:
            return
        time.sleep(0.01)
    raise AssertionError(f"{n} attempt(s) did not end")


def test_each_failed_attempt_emits_and_the_last_is_final(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    jobs = {"fetch": DataJob(run=_boom, max_attempts=2, backoff_s=0.01)}
    worker = _started(tmp_path, db, jobs)
    try:
        assert worker.run_attempt("daily-fetch", "fetch", SLOT, 1) == "failed"
        _wait_ended(db, 2)
    finally:
        worker.stop()
    first, second = _events(caplog)
    assert first == {
        **first,
        "entry": "daily-fetch",
        "kind": "fetch",
        "slot_at": "2026-12-25T04:00:00Z",
        "attempt": 1,
        "max_attempts": 2,
        "final": False,
        "trigger": "schedule",
        "run_id": job_runs.attempt_natural_id("daily-fetch", SLOT, 1),
        "error_type": "RuntimeError",
    }
    assert (second["attempt"], second["final"]) == (2, True)
    assert "secret-path" not in json.dumps([first, second])


def test_a_failed_hand_run_is_final(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    jobs = {"fetch": DataJob(run=_boom, max_attempts=3, backoff_s=0.01)}
    worker = _worker(tmp_path, db, jobs, clock=lambda: SLOT)
    assert worker.run_once("daily-fetch") == "failed"
    [event] = _events(caplog)
    assert (event["trigger"], event["final"]) == ("hand", True)


def test_a_succeeded_attempt_emits_nothing(
    tmp_path: Path, db: Engine, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    caplog.set_level(logging.INFO, logger="podcast_scraper.events")
    worker = _worker(tmp_path, db, {"fetch": DataJob(run=_ok)}, clock=lambda: SLOT)
    assert worker.run_once("daily-fetch") == "succeeded"
    assert _events(caplog) == []


def test_the_stored_error_is_redacted(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    """A job's error text is the job's, and an HTTP client puts the request URL in it: the row
    keeps the message with every query value, a URL's credentials and a known token pattern
    replaced (#2842)."""

    def leaky(run: JobRun) -> None:
        raise RuntimeError(
            "GET https://reader:pppppppp@api.example.com/v1/days?api_key=kkkkkkkkkkkkkkkk&page=2"
            " failed: 401, Authorization: Bearer tttttttttttttttt"
        )

    worker = _worker(tmp_path, db, {"fetch": DataJob(run=leaky)}, clock=lambda: SLOT)
    assert worker.run_once("daily-fetch") == "failed"
    [row] = _rows(db)
    message = row.summary["error"]["message"]
    for secret in ("pppppppp", "reader:", "kkkkkkkkkkkkkkkk", "tttttttttttttttt"):
        assert secret not in message, message
    assert "https://[REDACTED]@api.example.com/v1/days?api_key=[REDACTED]&page=[REDACTED]" in (
        message
    )
    assert message.endswith("failed: 401, Authorization: Bearer [REDACTED]")
    assert row.summary["error"]["type"] == "RuntimeError"
