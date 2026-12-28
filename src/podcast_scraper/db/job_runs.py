"""A data job attempt's ``ingestion_runs`` row (RFC-141 §7 phase 1a, #2836).

One row per attempt, marked by ``job_kind`` (NULL is a pipeline run, corpus_0040). Its
``natural_id`` is ``job:{schedule entry}:{slot, UTC ISO-8601}:{attempt}``. The claim is an insert
that does nothing on a taken id: a worker that gets no row does not run the attempt, so two
workers on one schedule never both run it, and a row is never overwritten. Every write here
touches job rows only (``job_kind IS NOT NULL``), and the pipeline's readers and writers leave
them alone (``job_kind IS NULL``).

Unlike ``ingestion_runs.record_run`` a failure raises: the worker opened the pipeline engine at
start, and a lost record is a reason to stop, not to log.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from sqlalchemy import and_, bindparam, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert, JSONB
from sqlalchemy.engine import Engine

from podcast_scraper.db.ingestion_runs import FAILED, RUNNING, STALE, SUCCEEDED
from podcast_scraper.db.schema import ingestion_runs

PREFIX = "job:"
ENDED = frozenset({SUCCEEDED, FAILED, STALE})


def slot_iso(slot: datetime) -> str:
    """The slot in UTC, to the second: ``2026-12-25T04:00:00Z``."""
    return slot.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def attempt_natural_id(entry: str, slot: datetime, attempt: int) -> str:
    """The attempt's ``natural_id``: ``job:{entry}:{slot}:{attempt}``, so a retry is its own row."""
    return f"{PREFIX}{entry}:{slot_iso(slot)}:{attempt}"


def next_attempt(engine: Engine, entry: str, slot: datetime) -> int:
    """One more than the highest attempt any row holds for ``entry``'s ``slot``; 1 when none."""
    prefix = f"{PREFIX}{entry}:{slot_iso(slot)}:"
    stmt = select(ingestion_runs.c.natural_id).where(
        ingestion_runs.c.job_kind.is_not(None),
        ingestion_runs.c.natural_id.startswith(prefix, autoescape=True),
    )
    with engine.connect() as conn:
        tails = [nid[len(prefix) :] for nid in conn.execute(stmt).scalars()]
    return max((int(t) for t in tails if t.isdigit()), default=0) + 1


def _jsonb(value: Mapping[str, Any]) -> Any:
    return bindparam(None, value=dict(value), type_=JSONB)


def claim_attempt(engine: Engine, natural_id: str, kind: str, summary: Mapping[str, Any]) -> bool:
    """Insert the attempt's ``running`` row; ``False`` when the id is already taken."""
    stmt = (
        insert(ingestion_runs)
        .values(natural_id=natural_id, status=RUNNING, job_kind=kind, summary=dict(summary))
        .on_conflict_do_nothing(index_elements=[ingestion_runs.c.natural_id])
        .returning(ingestion_runs.c.run_id)
    )
    with engine.begin() as conn:
        return conn.execute(stmt).scalar_one_or_none() is not None


def _running_job_row(natural_id: str) -> Any:
    return and_(
        ingestion_runs.c.natural_id == natural_id,
        ingestion_runs.c.job_kind.is_not(None),
        ingestion_runs.c.status == RUNNING,
    )


def merge_summary(engine: Engine, natural_id: str, patch: Mapping[str, Any]) -> bool:
    """Merge ``patch``'s keys into a running attempt's ``summary``; ``False`` when the row is not
    running (ended, or marked stale by a sweep)."""
    stmt = (
        update(ingestion_runs)
        .where(_running_job_row(natural_id))
        .values(summary=func.coalesce(ingestion_runs.c.summary, _jsonb({})).op("||")(_jsonb(patch)))
    )
    with engine.begin() as conn:
        return bool(conn.execute(stmt).rowcount)


def end_attempt(
    engine: Engine, natural_id: str, status: str, patch: Mapping[str, Any] | None = None
) -> bool:
    """Close a running attempt as ``status``, merging ``patch`` into its summary. ``False`` when
    the row is no longer running: a sweep or a signal closed it first, and that stands."""
    if status not in ENDED:
        raise ValueError(f"an attempt ends succeeded, failed or stale, not {status!r}")
    values: dict[str, Any] = {"status": status, "finished_at": func.now()}
    if patch:
        values["summary"] = func.coalesce(ingestion_runs.c.summary, _jsonb({})).op("||")(
            _jsonb(patch)
        )
    stmt = update(ingestion_runs).where(_running_job_row(natural_id)).values(**values)
    with engine.begin() as conn:
        return bool(conn.execute(stmt).rowcount)


def mark_entries_stale(engine: Engine, entries: Sequence[str]) -> int:
    """At a worker's start: close as ``stale`` the running job rows of the given schedule
    entries, which a worker that died left open. Pipeline runs and other schedules' rows are
    left alone. Returns the number closed."""
    names = [e for e in entries if e]
    if not names:
        return 0
    stmt = (
        update(ingestion_runs)
        .where(
            ingestion_runs.c.job_kind.is_not(None),
            ingestion_runs.c.status == RUNNING,
            or_(
                *[
                    ingestion_runs.c.natural_id.startswith(f"{PREFIX}{name}:", autoescape=True)
                    for name in names
                ]
            ),
        )
        .values(status=STALE, finished_at=func.now())
    )
    with engine.begin() as conn:
        return int(conn.execute(stmt).rowcount)
