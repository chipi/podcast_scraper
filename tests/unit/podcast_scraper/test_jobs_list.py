"""``jobs list``: the data job attempts' rows, newest first, read in a read-only transaction.

An operator asking "did last night's fetch run, and why did it fail" reads the rows here instead
of writing SQL against ``ingestion_runs``. Pipeline runs (``job_kind`` NULL) never show.
"""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event, insert, update
from sqlalchemy.engine import Engine

from podcast_scraper import jobs_worker
from podcast_scraper.db import job_runs
from podcast_scraper.db.schema import ingestion_runs as runs_table
from tests.unit.podcast_scraper.test_jobs_worker import db, SLOT, url  # noqa: F401

pytestmark = pytest.mark.unit


def _attempt(
    db: Engine, entry: str, days: int, n: int, status: str, **summary: Any  # noqa: F811
) -> str:  # noqa: F811
    slot = SLOT + timedelta(days=days)
    nid = job_runs.attempt_natural_id(entry, slot, n)
    body = {"entry": entry, "slot": job_runs.slot_iso(slot), "attempt": n, **summary}
    job_runs.claim_attempt(db, nid, "fetch", body)
    with db.begin() as conn:
        conn.execute(
            update(runs_table)
            .where(runs_table.c.natural_id == nid)
            .values(created_at=slot + timedelta(minutes=n))
        )
    if status != "running":
        job_runs.end_attempt(db, nid, status)
    return nid


@pytest.fixture
def rows(db: Engine) -> dict[str, str]:  # noqa: F811
    with db.begin() as conn:
        conn.execute(insert(runs_table).values(natural_id="pipeline-run-1", status="succeeded"))
    return {
        "old_ok": _attempt(db, "daily-fetch", 0, 1, "succeeded"),
        "failed": _attempt(
            db, "daily-fetch", 1, 1, "failed", error={"type": "HTTPError", "message": "503"}
        ),
        "hand": _attempt(db, "daily-fetch", 1, 2, "succeeded", trigger="hand"),
        "other": _attempt(db, "weekly-sync", 1, 1, "running"),
    }


def test_the_rows_are_job_attempts_only_newest_first(
    db: Engine, rows: dict[str, str]  # noqa: F811
) -> None:  # noqa: F811
    listed = job_runs.list_attempts(db)
    assert [r["natural_id"] for r in listed] == [
        rows["hand"],
        rows["other"],  # same created_at as failed: the later natural_id first
        rows["failed"],
        rows["old_ok"],
    ]
    hand = listed[0]
    assert hand["status"] == "succeeded"
    assert hand["job_kind"] == "fetch"
    assert hand["summary"]["trigger"] == "hand"
    assert hand["created_at"] is not None and hand["finished_at"] is not None


def test_the_rows_filter_by_entry_status_and_limit(
    db: Engine, rows: dict[str, str]  # noqa: F811
) -> None:  # noqa: F811
    assert [r["natural_id"] for r in job_runs.list_attempts(db, entry="weekly-sync")] == [
        rows["other"]
    ]
    assert [r["natural_id"] for r in job_runs.list_attempts(db, status="failed")] == [
        rows["failed"]
    ]
    assert len(job_runs.list_attempts(db, limit=2)) == 2


def test_an_entry_filter_matches_the_whole_name_not_a_prefix(
    db: Engine, rows: dict[str, str]  # noqa: F811
) -> None:
    assert job_runs.list_attempts(db, entry="daily") == []


def test_the_read_runs_in_a_read_only_transaction(
    db: Engine, rows: dict[str, str]  # noqa: F811
) -> None:
    sent: list[str] = []

    def _record(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        sent.append(statement.strip().split()[0].upper() + " " + statement.strip()[:40])

    event.listen(db, "before_cursor_execute", _record)
    try:
        job_runs.list_attempts(db)
    finally:
        event.remove(db, "before_cursor_execute", _record)
    assert sent[0].startswith("SET SET TRANSACTION READ ONLY")
    assert all(s.split()[0] in {"SET", "SELECT"} for s in sent)


def _cli(
    db: Engine, capsys: pytest.CaptureFixture[str], *extra: str  # noqa: F811
) -> tuple[int, str]:  # noqa: F811
    args = jobs_worker.parse_jobs_argv(["list", *extra])
    code = jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=lambda: db)
    return code, capsys.readouterr().out


def test_the_command_prints_a_table(
    db: Engine, rows: dict[str, str], capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    code, out = _cli(db, capsys, "--entry", "daily-fetch")
    lines = out.splitlines()
    assert code == 0
    assert lines[0].split() == ["ENTRY", "SLOT", "ATTEMPT", "TRIGGER", "STATUS", "STARTED", "ERROR"]
    assert lines[1].split()[:5] == [
        "daily-fetch",
        "2026-12-26T04:00:00Z",
        "2",
        "hand",
        "succeeded",
    ]
    assert lines[2].split()[3:5] == ["schedule", "failed"]
    assert lines[2].split()[-1] == "HTTPError"
    assert len(lines) == 4


def test_the_command_prints_json_lines(
    db: Engine, rows: dict[str, str], capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    code, out = _cli(db, capsys, "--status", "failed", "--json")
    [row] = [json.loads(line) for line in out.splitlines()]
    assert code == 0
    assert row["natural_id"] == rows["failed"]
    assert row["summary"]["error"]["type"] == "HTTPError"
    assert row["created_at"].endswith("Z")


def test_no_rows_is_not_an_error(
    db: Engine, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:  # noqa: F811
    code, out = _cli(db, capsys)
    assert code == 0
    assert out.splitlines()[1:] == []


def test_no_database_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def _none() -> Any:
        raise RuntimeError("not configured")

    args = jobs_worker.parse_jobs_argv(["list"])
    assert jobs_worker.run_jobs_cli(args, logging.getLogger("t"), engine=_none) == 2


def test_an_unknown_status_is_a_usage_error() -> None:
    with pytest.raises(SystemExit):
        jobs_worker.parse_jobs_argv(["list", "--status", "done"])
