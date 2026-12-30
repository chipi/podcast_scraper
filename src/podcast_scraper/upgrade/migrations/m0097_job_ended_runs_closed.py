"""0097 — a pipeline run left ``running`` after its job ended is closed, as the job registry now
closes one (batch 5 row 27).

Record: ``docs/changes/0097_job_ended_runs_closed.md``. g95's run 9587 (a nightly cancelled with
exit 130 on 2026-12-10) kept its ``ingestion_runs`` row at ``running``, with no end and no summary.
The registry now closes a terminal job's running runs when the job ends (05adb018e, 9abf028cc)
and again between one and two wall clocks after it (4b882c3c7); a run older than that predates
them. This closes those, from what the rows store: the job's own status and end.

The status is the one the registry writes for every terminal job status
(``pipeline_job_registry._apply`` through ``mark_job_runs_stale``): ``stale``. ``finished_at`` is
the job's stored ``finished_at``, the one time the evidence holds; the summary stays NULL, as no
stored evidence gives one. A run counts when it is a pipeline run (``job_kind`` NULL) at
``running``, exactly one job of any status matches it as ``mark_job_runs_stale`` matches (the
run's natural id is the job's id, or begins ``<job id>:``), that job is terminal and it ended
before :data:`CUT_OFF`. Writes ``ingestion_runs`` only.

Verify, in the apply's transaction: no run still counts. Undo restores the receipts.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Tuple

from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db.ingestion_runs import RUNNING, STALE
from podcast_scraper.server.jobs import TERMINAL

from ..rows import RowContext, RowMigration, RowResult

MIGRATION_ID = "0097_job_ended_runs_closed"

#: Two default wall clocks (``PODCAST_JOB_STALE_SECONDS``, 24 h) before this was written: a job that
#: ended later is inside the registry's own sweep (4b882c3c7). A literal, so a dry run, a clone and
#: prod judge the same rows.
CUT_OFF = dt.datetime(2026, 12, 28, tzinfo=dt.timezone.utc)

_COUNTS = ("runs_closable", "runs_closed", "runs_of_several_jobs")

#: A job that ended, terminal, before the cut-off.
_OLD_TERMINAL = (
    "(j.status = any(:terminal) and j.finished_at is not null and j.finished_at < :cut_off)"
)

#: Each running pipeline run that an old terminal job claims, with the number of jobs of any status
#: that claim it: a second claimant that is live, or ended after the cut-off, may still close it.
_CANDIDATES = (
    "select r.run_id, count(*) as jobs, min(j.finished_at) as ended"
    " from corpus.ingestion_runs r join corpus.jobs j"
    " on r.natural_id = j.natural_id"
    " or left(r.natural_id, length(j.natural_id) + 1) = j.natural_id || ':'"
    " where r.status = :running and r.job_kind is null"
    f" group by r.run_id having bool_or{_OLD_TERMINAL} order by r.run_id"
)


def _candidates(conn: Connection) -> List[Any]:
    return list(
        conn.execute(
            text(_CANDIDATES),
            {"running": RUNNING, "terminal": sorted(TERMINAL), "cut_off": CUT_OFF},
        ).all()
    )


def closable_runs(conn: Connection) -> List[Tuple[int, dt.datetime]]:
    """``(run_id, the job's end)`` of each run 0097 closes: its one claimant is an old terminal job.
    A run more than one job claims is not one: which end is its own is not stored, and a live
    claimant may still close it."""
    return [(int(r.run_id), r.ended) for r in _candidates(conn) if r.jobs == 1]


class JobEndedRunsClosedMigration(RowMigration):
    """0097: a run left running after its job ended is closed stale, at the job's end."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 onwards.
    to_version = "2.8.47"
    description = "Close each pipeline run left running after its job ended, at the job's end"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Close each closable run, one receipt per row."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        rows = _candidates(ctx.conn)
        counts["runs_of_several_jobs"] = sum(1 for r in rows if r.jobs != 1)
        for run_id, ended in closable_runs(ctx.conn):
            counts["runs_closable"] += 1
            if ctx.rows.update(
                "ingestion_runs", {"run_id": run_id}, {"status": STALE, "finished_at": ended}
            ):
                counts["runs_closed"] += 1
        return RowResult(
            item_ids=set(),
            message=f"{counts['runs_closed']} run(s) left running after their job ended, closed",
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """No run is left running after its job ended, re-read in the apply's transaction."""
        left = [run_id for run_id, _ in closable_runs(conn)]
        if left:
            return False, f"{len(left)} run(s) still running after their job ended, e.g. {left[:5]}"
        return True, "no run is left running after its job ended"
