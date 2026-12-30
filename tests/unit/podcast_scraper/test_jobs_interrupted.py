"""An interrupted slot runs once more at start (#2844): an entry whose newest slot's newest attempt
ended ``stale`` (a signal, or the start's sweep of a worker that died) runs that slot again as its
next attempt. Its dependents follow it: one recorded ``skipped`` after the upstream ended is run as
its next attempt, and one that already succeeded for the slot is not run again."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from podcast_scraper.db import job_runs
from podcast_scraper.extensions import DataJob, JobRun
from tests.unit.podcast_scraper.test_jobs_after import CHAIN
from tests.unit.podcast_scraper.test_jobs_worker import (  # noqa: F401
    _rows,
    _started,
    age_claim,
    db,
    SLOT,
    url,
)

pytestmark = pytest.mark.unit

NOW = SLOT + timedelta(hours=1)
DAY = timedelta(days=1)


def _recorder(order: list[str]) -> DataJob:
    def run(job: JobRun) -> None:
        order.append(f"{job.name}@{job_runs.slot_iso(job.slot)}#{job.attempt}")

    return DataJob(run=run)


def _jobs(order: list[str]) -> dict[str, DataJob]:
    return {k: _recorder(order) for k in ("days", "series", "heatwaves")}


def _row(
    db: Engine, entry: str, slot: Any, attempt: int, status: str, **kw: Any  # noqa: F811
) -> None:
    nid = job_runs.attempt_natural_id(entry, slot, attempt)
    summary = {"entry": entry, "slot": job_runs.slot_iso(slot), "attempt": attempt}
    summary.update(kw.pop("summary", {}))
    job_runs.claim_attempt(db, nid, entry, summary)
    if status == job_runs.SKIPPED:
        reason = kw["reason"]
        job_runs.end_attempt(db, nid, status, {"end_reason": reason}, end_reason=reason)
    elif status != "running":
        job_runs.end_attempt(db, nid, status)
    else:
        age_claim(db, nid)  # left by a worker that died an hour ago (#2843)


def _start(tmp_path: Path, db: Engine, text: str = CHAIN) -> list[str]:  # noqa: F811
    order: list[str] = []
    worker = _started(tmp_path, db, _jobs(order), text=text, clock=lambda: NOW)
    assert worker.wait_catch_up(10.0)
    worker.stop()
    return order


def _statuses(db: Engine) -> dict[str, str]:  # noqa: F811
    return {r.natural_id: r.status for r in _rows(db)}


def test_a_killed_upstream_then_a_start_runs_the_slot_and_its_chain(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    # The worker died mid-attempt: its row is left running, and the start's sweep marks it stale.
    _row(db, "days", SLOT, 1, "running")
    order = _start(tmp_path, db)
    assert order == [
        "days@2026-12-25T04:00:00Z#2",
        "series@2026-12-25T04:00:00Z#1",
        "heatwaves@2026-12-25T04:00:00Z#1",
    ]
    rows = {r.natural_id: r for r in _rows(db)}
    rerun = rows[job_runs.attempt_natural_id("days", SLOT, 2)]
    assert (rerun.status, rerun.summary["trigger"]) == ("succeeded", "rerun")
    assert rows[job_runs.attempt_natural_id("days", SLOT, 1)].status == "stale"


def test_dependents_skipped_after_the_stale_upstream_run_as_their_next_attempt(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.STALE)
    for entry in ("series", "heatwaves"):
        _row(db, entry, SLOT, 1, job_runs.SKIPPED, reason="after days ended stale")
    order = _start(tmp_path, db)
    assert order == [
        "days@2026-12-25T04:00:00Z#2",
        "series@2026-12-25T04:00:00Z#2",
        "heatwaves@2026-12-25T04:00:00Z#2",
    ]
    status = _statuses(db)
    assert status[job_runs.attempt_natural_id("series", SLOT, 1)] == "skipped"
    assert status[job_runs.attempt_natural_id("heatwaves", SLOT, 2)] == "succeeded"


def test_a_dependent_that_succeeded_for_the_slot_is_left(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.STALE)
    _row(db, "series", SLOT, 1, job_runs.SUCCEEDED)
    order = _start(tmp_path, db)
    assert order == ["days@2026-12-25T04:00:00Z#2"]
    assert [r.natural_id for r in _rows(db) if r.summary["entry"] == "series"] == [
        job_runs.attempt_natural_id("series", SLOT, 1)
    ]


def test_a_dependent_the_job_itself_skipped_is_left(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Only a skip recorded after the upstream ended is run again; the job's own skip stands."""
    _row(db, "days", SLOT, 1, job_runs.STALE)
    _row(db, "series", SLOT, 1, job_runs.SKIPPED, reason="no new days")
    order = _start(tmp_path, db)
    assert order == ["days@2026-12-25T04:00:00Z#2"]


def test_a_killed_dependent_alone_runs_once_more(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    _row(db, "days", SLOT, 1, job_runs.SUCCEEDED)
    _row(db, "series", SLOT, 1, "running")
    order = _start(tmp_path, db)
    assert order == ["series@2026-12-25T04:00:00Z#2", "heatwaves@2026-12-25T04:00:00Z#1"]


def test_only_the_newest_slot_is_run_again(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    _row(db, "days", SLOT - 2 * DAY, 1, job_runs.STALE)
    _row(db, "days", SLOT - DAY, 1, job_runs.STALE)
    order = _start(tmp_path, db)
    assert [
        o.split("@")[0] + "@" + o.split("@")[1][:10] for o in order if o.startswith("days")
    ] == ["days@2026-12-24"]


def test_an_older_stale_slot_behind_a_newer_slot_is_not_run_again(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT - DAY, 1, job_runs.STALE)
    _row(db, "days", SLOT, 1, job_runs.SUCCEEDED)
    _row(db, "series", SLOT, 1, job_runs.SUCCEEDED)
    _row(db, "heatwaves", SLOT, 1, job_runs.SUCCEEDED)
    assert _start(tmp_path, db) == []


def test_a_slot_whose_newest_attempt_did_not_end_stale_is_not_run_again(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.STALE)
    _row(db, "days", SLOT, 2, job_runs.FAILED)
    assert _start(tmp_path, db) == []


def test_a_disabled_entry_is_not_run_again(tmp_path: Path, db: Engine) -> None:  # noqa: F811
    # Another entry stays enabled, so the worker has a schedule to start.
    text = CHAIN.replace("    kind: days\n", "    kind: days\n    enabled: false\n", 1) + (
        '  - name: other\n    cron: "0 6 * * *"\n    kind: days\n'
    )
    _row(db, "days", SLOT, 1, job_runs.STALE)
    assert _start(tmp_path, db, text) == []


def test_a_killed_upstream_and_dependent_run_once_each_in_chain_order(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """Both were left running on one slot: the upstream runs again and hands on to the dependent,
    which runs after it as its own next attempt, once."""
    _row(db, "days", SLOT, 1, "running")
    _row(db, "series", SLOT, 1, "running")
    order = _start(tmp_path, db)
    assert order == [
        "days@2026-12-25T04:00:00Z#2",
        "series@2026-12-25T04:00:00Z#2",
        "heatwaves@2026-12-25T04:00:00Z#1",
    ]
    series = {r.natural_id: r for r in _rows(db)}[job_runs.attempt_natural_id("series", SLOT, 2)]
    assert (series.status, series.summary["trigger"]) == ("succeeded", "after")


DEPENDENT_FIRST = """
data_jobs:
  - name: series
    after: days
    kind: series
  - name: days
    cron: "0 4 * * *"
    kind: days
  - name: heatwaves
    after: series
    kind: heatwaves
"""


def test_a_dependent_listed_first_still_runs_after_its_upstream(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.STALE)
    _row(db, "series", SLOT, 1, job_runs.STALE)
    order = _start(tmp_path, db, DEPENDENT_FIRST)
    assert order == [
        "days@2026-12-25T04:00:00Z#2",
        "series@2026-12-25T04:00:00Z#2",
        "heatwaves@2026-12-25T04:00:00Z#1",
    ]


SIBLINGS = """
data_jobs:
  - name: days
    cron: "0 4 * * *"
    kind: days
  - name: series
    after: days
    kind: series
  - name: heatwaves
    after: days
    kind: heatwaves
"""

# days hands on to series, whose own dependent is heatwaves, and then to other.
BRANCHED = CHAIN + "  - name: other\n    after: days\n    kind: days\n"


def test_a_killed_first_sibling_runs_again_and_the_second_sibling_runs(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """The upstream succeeded and was handing on to its first dependent when the worker died: the
    second dependent has no row, and runs after the start as well as the interrupted one."""
    _row(db, "days", SLOT, 1, job_runs.SUCCEEDED)
    _row(db, "series", SLOT, 1, "running")
    order = _start(tmp_path, db, SIBLINGS)
    assert order == ["series@2026-12-25T04:00:00Z#2", "heatwaves@2026-12-25T04:00:00Z#1"]
    rows = {r.natural_id: r for r in _rows(db)}
    sibling = rows[job_runs.attempt_natural_id("heatwaves", SLOT, 1)]
    assert (sibling.status, sibling.summary["trigger"]) == ("succeeded", "rerun")


def test_dependents_of_an_upstream_that_ended_before_any_claim_run(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """The worker died after the upstream's end and before its first dependent's claim."""
    _row(db, "days", SLOT, 1, job_runs.SUCCEEDED)
    order = _start(tmp_path, db, SIBLINGS)
    assert order == ["series@2026-12-25T04:00:00Z#1", "heatwaves@2026-12-25T04:00:00Z#1"]


def test_a_killed_grandchild_runs_again_and_the_root_s_other_dependent_runs(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.SUCCEEDED)
    _row(db, "series", SLOT, 1, job_runs.SUCCEEDED)
    _row(db, "heatwaves", SLOT, 1, "running")
    order = _start(tmp_path, db, BRANCHED)
    assert order == ["heatwaves@2026-12-25T04:00:00Z#2", "other@2026-12-25T04:00:00Z#1"]


def test_a_dependent_with_no_row_after_a_job_skipped_upstream_runs(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """A job's own skip hands on (``_hand_on``), so it counts as the upstream having ended."""
    _row(db, "days", SLOT, 1, job_runs.SKIPPED, reason="no new days")
    order = _start(tmp_path, db, SIBLINGS)
    assert order == ["series@2026-12-25T04:00:00Z#1", "heatwaves@2026-12-25T04:00:00Z#1"]


def test_a_dependent_with_no_row_after_a_failed_upstream_is_not_run(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT, 1, job_runs.FAILED)
    assert _start(tmp_path, db, SIBLINGS) == []


def test_a_dependent_whose_upstream_another_worker_is_running_is_left(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """A fresh running row is a live worker's: its end hands on to the dependents."""
    nid = job_runs.attempt_natural_id("days", SLOT, 1)
    job_runs.claim_attempt(db, nid, "days", {"entry": "days", "slot": job_runs.slot_iso(SLOT)})
    assert _start(tmp_path, db, SIBLINGS) == []
    assert _statuses(db) == {nid: "running"}


def test_a_dependent_missing_only_at_an_older_slot_is_not_run(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    _row(db, "days", SLOT - DAY, 1, job_runs.SUCCEEDED)
    for entry in ("days", "series", "heatwaves"):
        _row(db, entry, SLOT, 1, job_runs.SUCCEEDED)
    assert _start(tmp_path, db, SIBLINGS) == []


def test_a_chain_recorded_skipped_after_a_failed_head_is_not_run(
    tmp_path: Path, db: Engine  # noqa: F811
) -> None:
    """A ``skipped`` record of an upstream's end is not a hand-on: the dependent after it stays."""
    _row(db, "days", SLOT, 1, job_runs.FAILED)
    for entry in ("series", "heatwaves"):
        _row(db, entry, SLOT, 1, job_runs.SKIPPED, reason="after days ended failed")
    assert _start(tmp_path, db) == []
