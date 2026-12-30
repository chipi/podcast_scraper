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

from sqlalchemy import (
    and_,
    ARRAY,
    bindparam,
    cast,
    func,
    Integer,
    literal,
    or_,
    select,
    Text,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert, JSONB
from sqlalchemy.engine import Engine

from podcast_scraper.db.ingestion_runs import FAILED, RUNNING, STALE, SUCCEEDED
from podcast_scraper.db.schema import ingestion_runs, run_item_outcomes

PREFIX = "job:"
#: A data job attempt that had nothing to do (corpus_0044); only a job row with a reason.
SKIPPED = "skipped"
ENDED = frozenset({SUCCEEDED, FAILED, STALE, SKIPPED})
#: A slot the schedule should have run and no worker did (corpus_0049); only a job row with a
#: reason, written closed, never claimed.
MISSED = "missed"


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


def newest_slot(engine: Engine, entry: str) -> datetime | None:
    """The latest slot any row of ``entry`` stands for, any attempt or status; ``None``
    when it has none. The slot part of a natural id is fixed-width ISO, so the highest id
    is the latest slot."""
    prefix = f"{PREFIX}{entry}:"
    stmt = select(func.max(ingestion_runs.c.natural_id)).where(
        ingestion_runs.c.job_kind.is_not(None),
        ingestion_runs.c.natural_id.startswith(prefix, autoescape=True),
    )
    with engine.connect() as conn:
        top = conn.execute(stmt).scalar_one_or_none()
    if top is None:
        return None
    stamp = top[len(prefix) :].rsplit(":", 1)[0]
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def slot_attempts(engine: Engine, entry: str, slot: datetime) -> list[tuple[int, str, str | None]]:
    """``(attempt, status, end_reason)`` of every row of ``entry``'s ``slot``, by attempt."""
    prefix = f"{PREFIX}{entry}:{slot_iso(slot)}:"
    cols = ingestion_runs.c
    stmt = select(cols.natural_id, cols.status, cols.end_reason).where(
        cols.job_kind.is_not(None), cols.natural_id.startswith(prefix, autoescape=True)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()
    out = [
        (int(nid[len(prefix) :]), status, reason)
        for nid, status, reason in rows
        if nid[len(prefix) :].isdigit()
    ]
    return sorted(out)


def list_attempts(
    engine: Engine,
    *,
    entry: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Job attempt rows, newest first by ``created_at``, in a read-only transaction: each a dict
    of ``natural_id``, ``status``, ``job_kind``, ``created_at``, ``finished_at``, ``end_reason``
    and ``summary``.
    ``entry`` matches the whole entry name; pipeline runs never show."""
    cols = ingestion_runs.c
    stmt = select(
        cols.natural_id,
        cols.status,
        cols.job_kind,
        cols.created_at,
        cols.finished_at,
        cols.end_reason,
        cols.summary,
    ).where(cols.job_kind.is_not(None))
    if entry is not None:
        stmt = stmt.where(cols.natural_id.startswith(f"{PREFIX}{entry}:", autoescape=True))
    if status is not None:
        stmt = stmt.where(cols.status == status)
    stmt = stmt.order_by(cols.created_at.desc(), cols.natural_id.desc()).limit(limit)
    with engine.begin() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        return [dict(row._mapping) for row in conn.execute(stmt)]


#: The longest outcome word a data job may record (``JobRun.outcome``).
OUTCOME_MAX = 64


def add_outcome(
    engine: Engine,
    natural_id: str,
    key: str,
    outcome: str,
    detail: Mapping[str, Any] | None = None,
    *,
    item_id: int | None = None,
) -> None:
    """One ``run_item_outcomes`` row on the attempt ``natural_id``: ``detail`` with ``key`` set.
    Raises ``ValueError`` for an empty key or an outcome word outside 1 to 64 characters, and
    ``LookupError`` when no job row has that id."""
    word = (outcome or "").strip()
    if not 1 <= len(word) <= OUTCOME_MAX:
        raise ValueError(f"an outcome is 1 to {OUTCOME_MAX} characters, not {outcome!r}")
    name = (key or "").strip()
    if not name:
        raise ValueError("an outcome needs the key of the unit it is about")
    body = {**dict(detail or {}), "key": name}
    with engine.begin() as conn:
        run = conn.execute(
            select(ingestion_runs.c.run_id).where(
                ingestion_runs.c.natural_id == natural_id, ingestion_runs.c.job_kind.is_not(None)
            )
        ).scalar_one_or_none()
        if run is None:
            raise LookupError(f"no job attempt {natural_id!r}")
        conn.execute(
            run_item_outcomes.insert().values(
                run_id=run, item_id=item_id, outcome=word, detail=body
            )
        )


def outcomes_of(engine: Engine, natural_id: str) -> list[dict[str, Any]] | None:
    """The attempt's outcome rows in the order written, each ``key``, ``outcome``, ``item_id``
    and the rest of ``detail``; ``None`` when no job row has that id. Read-only."""
    cols = run_item_outcomes.c
    with engine.begin() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        run = conn.execute(
            select(ingestion_runs.c.run_id).where(
                ingestion_runs.c.natural_id == natural_id, ingestion_runs.c.job_kind.is_not(None)
            )
        ).scalar_one_or_none()
        if run is None:
            return None
        rows = conn.execute(
            select(cols.outcome, cols.item_id, cols.detail)
            .where(cols.run_id == run)
            .order_by(cols.outcome_id)
        ).all()
    out = []
    for row in rows:
        detail = dict(row.detail or {})
        out.append(
            {"key": detail.pop("key", None), "outcome": row.outcome, "item_id": row.item_id}
            | {"detail": detail}
        )
    return out


def outcome_counts(engine: Engine, natural_ids: Sequence[str]) -> dict[str, dict[str, int]]:
    """Each attempt's outcome counts, ``{natural_id: {outcome: n}}``; attempts with none are
    absent. Read-only."""
    if not natural_ids:
        return {}
    runs = ingestion_runs.c
    stmt = (
        select(runs.natural_id, run_item_outcomes.c.outcome, func.count())
        .join(run_item_outcomes, run_item_outcomes.c.run_id == runs.run_id)
        .where(runs.natural_id.in_(list(natural_ids)), runs.job_kind.is_not(None))
        .group_by(runs.natural_id, run_item_outcomes.c.outcome)
    )
    out: dict[str, dict[str, int]] = {}
    with engine.begin() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        for nid, word, n in conn.execute(stmt):
            out.setdefault(nid, {})[word] = int(n)
    return out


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
    engine: Engine,
    natural_id: str,
    status: str,
    patch: Mapping[str, Any] | None = None,
    *,
    end_reason: str | None = None,
) -> bool:
    """Close a running attempt as ``status``, merging ``patch`` into its summary. ``False`` when
    the row is no longer running: a sweep or a signal closed it first, and that stands.
    ``end_reason`` is written to its column; a ``skipped`` end needs one."""
    if status not in ENDED:
        raise ValueError(f"an attempt ends succeeded, failed, stale or skipped, not {status!r}")
    if status == SKIPPED and not end_reason:
        raise ValueError("a skipped attempt needs its end_reason")
    values: dict[str, Any] = {"status": status, "finished_at": func.now()}
    if end_reason is not None:
        values["end_reason"] = end_reason
    if patch:
        values["summary"] = func.coalesce(ingestion_runs.c.summary, _jsonb({})).op("||")(
            _jsonb(patch)
        )
    stmt = update(ingestion_runs).where(_running_job_row(natural_id)).values(**values)
    with engine.begin() as conn:
        return bool(conn.execute(stmt).rowcount)


#: The summary key of the worker that claimed an attempt, and of its last beat (#2843).
WORKER_KEY = "worker"
BEAT_KEY = "beat_at"

#: An attempt's last sign of life: its worker's last beat, else its claim.
_LAST_BEAT = text(
    "coalesce((ingestion_runs.summary->>'beat_at')::timestamptz, ingestion_runs.created_at)"
    " < now() - make_interval(secs => :stale_after_s)"
)


def beat_attempts(engine: Engine, natural_ids: Sequence[str]) -> int:
    """Stamp the database's time on each running attempt in ``natural_ids`` as its worker's last
    beat. Returns the number stamped."""
    ids = [n for n in natural_ids if n]
    if not ids:
        return 0
    stmt = (
        update(ingestion_runs)
        .where(
            ingestion_runs.c.natural_id.in_(ids),
            ingestion_runs.c.job_kind.is_not(None),
            ingestion_runs.c.status == RUNNING,
        )
        .values(
            summary=func.coalesce(ingestion_runs.c.summary, _jsonb({})).op("||")(
                func.jsonb_build_object(BEAT_KEY, func.now())
            )
        )
    )
    with engine.begin() as conn:
        return int(conn.execute(stmt).rowcount)


def mark_entries_stale(
    engine: Engine,
    entries: Sequence[str],
    *,
    stale_after_s: float | None = None,
    keep: Sequence[str] = (),
) -> int:
    """Close as ``stale`` the running job rows of the given schedule entries that a worker which
    died left open. With ``stale_after_s``, only rows whose last beat (else claim) is older than
    that, so another live worker's attempt is left (#2843); rows in
    ``keep`` (this worker's own in-flight attempts) never. Pipeline runs and other schedules'
    rows are left alone. Returns the number closed."""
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
    if stale_after_s is not None:
        stmt = stmt.where(_LAST_BEAT.bindparams(stale_after_s=float(stale_after_s)))
    if keep:
        stmt = stmt.where(ingestion_runs.c.natural_id.not_in(list(keep)))
    with engine.begin() as conn:
        return int(conn.execute(stmt).rowcount)


def record_missed(
    engine: Engine,
    entry: str,
    kind: str,
    attempts: Sequence[tuple[datetime, int]],
    reason: str,
    *,
    trigger: str = "missed",
    worker: str | None = None,
) -> list[tuple[str, datetime]]:
    """Write a closed ``missed`` row with ``reason`` for each ``(slot, attempt)`` of ``entry``, in
    one statement however many there are; an id already taken is left as it is. Returns the
    ``(natural_id, slot)`` of each row written."""
    if not attempts:
        return []
    by_id = {attempt_natural_id(entry, slot, n): (slot, n) for slot, n in attempts}
    ids = list(by_id)
    values = select(
        func.unnest(cast(bindparam("ids", ids), ARRAY(Text))).label("nid"),
        func.unnest(
            cast(bindparam("slots", [slot_iso(by_id[i][0]) for i in ids]), ARRAY(Text))
        ).label("slot"),
        func.unnest(cast(bindparam("attempts", [by_id[i][1] for i in ids]), ARRAY(Integer))).label(
            "attempt"
        ),
        func.unnest(
            cast(
                bindparam("firsts", [attempt_natural_id(entry, by_id[i][0], 1) for i in ids]),
                ARRAY(Text),
            )
        ).label("first"),
    ).subquery()
    summary = func.jsonb_build_object(
        "job_kind", literal(kind, Text),
        "entry", literal(entry, Text),
        "slot", values.c.slot,
        "attempt", values.c.attempt,
        "first_attempt", values.c.first,
        "trigger", literal(trigger, Text),
        "end_reason", literal(reason, Text),
        WORKER_KEY, literal(worker, Text),
    )  # fmt: skip
    stmt = (
        insert(ingestion_runs)
        .from_select(
            ["natural_id", "status", "job_kind", "end_reason", "finished_at", "summary"],
            select(
                values.c.nid,
                literal(MISSED, Text),
                literal(kind, Text),
                literal(reason, Text),
                func.now(),
                summary,
            ),
        )
        .on_conflict_do_nothing(index_elements=[ingestion_runs.c.natural_id])
        .returning(ingestion_runs.c.natural_id)
    )
    with engine.begin() as conn:
        written = list(conn.execute(stmt).scalars())
    return sorted((nid, by_id[nid][0]) for nid in written)


def slots_ending(
    engine: Engine, entry: str, status: str
) -> dict[datetime, tuple[int, str, float | None]]:
    """For each slot of ``entry`` that has a row of ``status``: the slot's newest attempt, its
    status and the seconds since it ended by the database's clock (``None`` while running). Two
    statements; a slot's attempts are compared as numbers, not as text."""
    prefix = f"{PREFIX}{entry}:"
    cols = ingestion_runs.c
    of_entry = and_(cols.job_kind.is_not(None), cols.natural_id.startswith(prefix, autoescape=True))
    with engine.connect() as conn:
        ids = list(conn.execute(select(cols.natural_id).where(of_entry, cols.status == status)))
        stems = sorted({nid.rsplit(":", 1)[0] + ":" for (nid,) in ids})
        if not stems:
            return {}
        age = func.extract("epoch", func.now() - cols.finished_at)
        rows = conn.execute(
            select(cols.natural_id, cols.status, age).where(
                of_entry, or_(*[cols.natural_id.startswith(st, autoescape=True) for st in stems])
            )
        ).all()
    newest: dict[datetime, tuple[int, str, float | None]] = {}
    for nid, row_status, seconds in rows:
        stem, _, tail = nid.rpartition(":")
        if not tail.isdigit():
            continue
        slot = datetime.strptime(stem[len(prefix) :], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        attempt = int(tail)
        if slot not in newest or attempt > newest[slot][0]:
            newest[slot] = (attempt, row_status, None if seconds is None else float(seconds))
    return newest


def slots_with_rows(engine: Engine, entry: str, slots: Sequence[datetime]) -> set[datetime]:
    """Which of ``slots`` have any row of ``entry``, any attempt or status. One statement."""
    if not slots:
        return set()
    stems = {f"{PREFIX}{entry}:{slot_iso(slot)}:": slot for slot in slots}
    cols = ingestion_runs.c
    pattern = func.substr(
        cols.natural_id,
        1,
        func.length(cols.natural_id) - func.strpos(func.reverse(cols.natural_id), ":") + 1,
    )
    stmt = select(pattern).where(cols.job_kind.is_not(None), pattern.in_(list(stems))).distinct()
    with engine.connect() as conn:
        return {stems[stem] for stem in conn.execute(stmt).scalars()}
