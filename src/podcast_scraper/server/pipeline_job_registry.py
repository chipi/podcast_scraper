"""The job registry: the ``corpus.jobs`` table (database's verdict, 2026-11-29).

It was ``<corpus>/.viewer/jobs.jsonl`` under a file lock. A record keeps its shape; the table
holds it as ``natural_id`` = ``job_id``, ``kind`` = ``command_type``, ``status``, ``finished_at`` =
``ended_at`` and, in ``detail``, every other field, so ``read_jobs`` returns the dicts it always
did. ``cursor`` stays NULL: a record has no work-list field (the work list is a file named in the
job's argv). One database serves one corpus, so ``corpus_root`` is kept only for the signatures.

The lock is a transaction-scoped advisory lock on the ``pipeline_rw`` engine. With no
``PODCAST_DATABASE_PIPELINE_RW_URL`` the store refuses: a job the API cannot record is worse than
a refused request, so there is no file fallback.
"""

from __future__ import annotations

import copy
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TypeVar

from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from podcast_scraper.db.engines import DatabaseNotReady
from podcast_scraper.db.ingestion_runs import mark_job_runs_stale
from podcast_scraper.db.schema import jobs as jobs_table
from podcast_scraper.db.settings import (
    ENV_PIPELINE_RW_URL,
    NoCorpusDatabase,
    pipeline_is_configured,
)

#: Fixed key of the advisory lock every read-modify-write of the registry takes.
JOBS_LOCK_KEY = 0x6A6F6273  # "jobs"
LOCK_TIMEOUT_S = 30.0

_STATUS_STALE = "stale"
_STATUS_FAILED = "failed"
_STATUS_CANCELLED = "cancelled"

_T = TypeVar("_T")

_PROCESS_LOCK = threading.Lock()


class JobStoreNotConfigured(NoCorpusDatabase):
    """The job registry is a table, and this process was given no ``pipeline_rw`` database."""


class JobRegistryBusy(TimeoutError):
    """Another caller, in this process or another, held the registry for ``LOCK_TIMEOUT_S``."""


#: What a registry call raises when the store cannot take the write: no ``pipeline_rw`` URL, a
#: schema behind the code, or the database itself (``SQLAlchemyError`` covers a lost connection
#: and the pool's timeout). A caller that must not fail over a job write catches these.
STORE_ERRORS: tuple[type[Exception], ...] = (NoCorpusDatabase, DatabaseNotReady, SQLAlchemyError)

#: Postgres ``lock_not_available``: ``lock_timeout`` ran out waiting on the advisory lock.
_LOCK_NOT_AVAILABLE = "55P03"


def _engine() -> Engine:
    if not pipeline_is_configured():
        raise JobStoreNotConfigured(
            f"the job registry is the corpus.jobs table: set {ENV_PIPELINE_RW_URL}"
        )
    from podcast_scraper.db.engines import pipeline_rw_engine

    return pipeline_rw_engine()


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _row_values(rec: dict[str, Any]) -> dict[str, Any]:
    job_id = str(rec.get("job_id", "")).strip()
    status = rec.get("status")
    if not job_id or not isinstance(status, str):
        raise ValueError(f"a job record needs a job_id and a status: {rec!r}")
    finished = _parse_iso(rec.get("ended_at"))
    detail = {k: v for k, v in rec.items() if k not in ("job_id", "command_type", "status")}
    # ``finished_at`` rebuilds ``ended_at`` on read; keep the original when that would differ
    # (an explicit null, a spelling other than ``...Z``, a value that is not a time).
    if finished is not None and detail.get("ended_at") == _iso(finished):
        del detail["ended_at"]
    return {
        "natural_id": job_id,
        "kind": str(rec.get("command_type") or ""),
        "status": status,
        "finished_at": finished,
        "detail": detail,
    }


def _record(row: Any) -> dict[str, Any]:
    rec: dict[str, Any] = dict(row.detail or {})
    rec["job_id"] = row.natural_id
    if row.kind:
        rec["command_type"] = row.kind
    rec["status"] = row.status
    if "ended_at" not in rec and row.finished_at is not None:
        rec["ended_at"] = _iso(row.finished_at)
    return rec


def _select_all(conn: Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        select(
            jobs_table.c.natural_id,
            jobs_table.c.kind,
            jobs_table.c.status,
            jobs_table.c.finished_at,
            jobs_table.c.detail,
        ).order_by(jobs_table.c.created_at, jobs_table.c.natural_id)
    )
    return [_record(r) for r in rows]


def _lock(conn: Connection) -> None:
    conn.execute(text(f"SET LOCAL lock_timeout = '{int(LOCK_TIMEOUT_S * 1000)}ms'"))
    try:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": JOBS_LOCK_KEY})
    except OperationalError as exc:
        if getattr(exc.orig, "sqlstate", None) != _LOCK_NOT_AVAILABLE:
            raise
        raise JobRegistryBusy(f"another process held the job registry {LOCK_TIMEOUT_S}s") from exc


@contextmanager
def _locked() -> Iterator[Connection]:
    """The registry lock: this process's first, then the database's.

    The process lock is taken before a connection, so callers in one process queue here for up
    to ``LOCK_TIMEOUT_S`` instead of each holding one of pipeline_rw's 1+1 connections while they
    wait on the advisory lock; a slow holder would otherwise make the third caller fail on the
    pool's 10 s timeout. The advisory lock serialises processes.
    """
    engine = _engine()
    if not _PROCESS_LOCK.acquire(timeout=LOCK_TIMEOUT_S):
        raise JobRegistryBusy(f"the job registry stayed locked in this process {LOCK_TIMEOUT_S}s")
    try:
        with engine.begin() as conn:
            _lock(conn)
            yield conn
    finally:
        _PROCESS_LOCK.release()


def _ends_runs(before: Optional[dict[str, Any]], after: dict[str, Any]) -> bool:
    """A job just marked stale, cancelled or failed has no process left to close its runs. A cancel
    can stop the job's container with no unwind (batch 5: g95's run 9587 stayed ``running`` after
    a nightly's exit-130 cancel), and a failed process killed with no unwind (-9, the OOM killer)
    closed none of its own. Only runs still ``running`` are closed, so an end the process wrote is
    kept."""
    if before is not None and before.get("status") == after.get("status"):
        return False
    return after.get("status") in (_STATUS_STALE, _STATUS_CANCELLED, _STATUS_FAILED)


# The cost: whenever a job is in the window, every write (the sweeper's every 30 s) runs one UPDATE
# whose match is a seq scan of ingestion_runs. Measured on g95 (Database, 12-28, EXPLAIN ANALYZE of
# the match as a SELECT): 10,415 rows, 276 buffers, 4.3 ms, about 0.01% of one core. It grows with
# the table; at 10x (about 40 ms a write) add a partial index on (natural_id) WHERE
# status = 'running' AND job_kind IS NULL.
def _overdue(after: dict[str, dict[str, Any]], now: datetime) -> list[str]:
    """Terminal jobs whose runs are still closed on every write, with no status change: a cancel
    or a failed client in Docker exec mode can leave the job's container writing after the job
    ended, and the runs it opens then are seen by no transition (Eval's row 27 review, G1)."""
    from podcast_scraper.server.jobs import stale_after_seconds, TERMINAL

    wall = stale_after_seconds()  # 0 (the wall clock off) leaves the window empty
    overdue = []
    for job_id, rec in after.items():
        ended = _parse_iso(rec.get("ended_at"))
        if rec.get("status") not in TERMINAL or ended is None:
            continue
        age = (now - ended).total_seconds()
        # Lower bound, one wall clock: the reconcile lets a running job live that long, so a
        # process the end left behind may still be writing until then; past it, none can be.
        # Upper bound, two: a sweep every 30 s has had a whole wall clock to close the runs,
        # so a run still open after that predates the sweep (g95's 9587, ended 12-10) and is a
        # data migration's, with receipts; and each write's sweep stays to recent jobs.
        if wall < age < 2 * wall:
            overdue.append(job_id)
    return overdue


def _apply(conn: Connection, before: list[dict[str, Any]], jobs: list[dict[str, Any]]) -> None:
    """Make the table hold *jobs*: upsert what changed or is new, delete what is gone."""
    after: dict[str, dict[str, Any]] = {}
    for rec in jobs:
        after[_row_values(rec)["natural_id"]] = rec
    prior = {r["job_id"]: r for r in before}
    for job_id, rec in after.items():
        if prior.get(job_id) == rec:
            continue
        # ``clock_timestamp`` (not the transaction's ``now``) so rows first inserted together
        # still read back in the order they were appended.
        stmt = insert(jobs_table).values(
            **_row_values(rec), created_at=func.clock_timestamp(), updated_at=func.now()
        )
        conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[jobs_table.c.natural_id],
                set_={
                    "kind": stmt.excluded.kind,
                    "status": stmt.excluded.status,
                    "finished_at": stmt.excluded.finished_at,
                    "detail": stmt.excluded.detail,
                    "updated_at": func.now(),
                },
            )
        )
    gone = [j for j in prior if j not in after]
    if gone:
        conn.execute(delete(jobs_table).where(jobs_table.c.natural_id.in_(gone)))
    ended = [j for j, rec in after.items() if _ends_runs(prior.get(j), rec)]
    ended += _overdue(after, datetime.now(timezone.utc))
    if ended:
        mark_job_runs_stale(conn, ended)


def read_jobs(corpus_root: Path) -> list[dict[str, Any]]:
    """Load the job records, oldest first (the order their rows were first inserted)."""
    with _engine().connect() as conn:
        return _select_all(conn)


def write_jobs_atomic(corpus_root: Path, jobs: list[dict[str, Any]]) -> None:
    """Make the registry hold exactly the records in *jobs*, in one transaction.

    The set is replaced, not the order: ``read_jobs`` returns rows by first insert, so a caller
    that reorders the list reads back the old order. A record removed by one call and added by a
    later one goes last.
    """
    with _locked() as conn:
        _apply(conn, _select_all(conn), jobs)


def with_jobs_locked_mutate(corpus_root: Path, fn: Callable[[list[dict[str, Any]]], _T]) -> _T:
    """Run ``fn(jobs: list[dict]) -> result`` under the registry lock; persist ``jobs`` after
    ``fn`` in the same transaction (nothing is written when ``fn`` raises)."""
    with _locked() as conn:
        before = _select_all(conn)
        jobs = copy.deepcopy(before)
        result = fn(jobs)
        _apply(conn, before, jobs)
        return result


def with_jobs_locked_read(corpus_root: Path, fn: Callable[[list[dict[str, Any]]], _T]) -> _T:
    """Run ``fn(jobs)`` under the registry lock without persisting mutations to ``jobs``."""
    with _locked() as conn:
        return fn(_select_all(conn))
