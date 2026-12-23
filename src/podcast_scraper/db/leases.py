"""Corpus job leases (DECISIONS section 4): ``job_leases`` rows replace the file lock.

A lease is on a *resource*: ``corpus`` (the whole corpus), ``source:`` plus a source's natural id,
or ``build:`` plus a corpus-wide build's kind. Its *mode* is ``shared`` or ``exclusive``: an
exclusive lease is granted only when the resource has no unexpired holder, a shared one only when
it has no unexpired exclusive holder. An expired lease counts as free and is removed when the
resource is next taken. A request that cannot be granted is refused at once, never queued: the
only wait is for a chunk transaction that is extending the lease to commit (its heartbeat holds
the row), after which the lease is no longer expired and the request is refused.

:func:`acquire` takes several leases all or nothing, in the order given (``corpus`` first, then a
source or build lease), each under a transaction-scoped advisory lock on its resource so two
takers cannot both see it free, and returns how many leases the holder then holds. Leases are
taken outside the job's own transactions. A job's chunk transaction starts with :func:`heartbeat`
given that number: it raises :class:`LeaseLost` unless every one of them is still unexpired, so a
job that lost any lease (one expired while another was refreshed) stops without committing. A
job whose one transaction can outlast the TTL (an import, a row migration, a source's re-check)
runs it inside :func:`kept_alive`, which commits the extensions on a connection of its own.

Who takes what after the cut-over: an ingest of a source, ``corpus`` shared then its
``source:`` exclusive; an enricher, ``corpus`` shared; a corpus-wide build, ``corpus`` shared then
its ``build:`` exclusive; the news re-check, ``corpus`` shared and ``build:news_recheck``
exclusive, and for a withdrawal its source's ``source:`` exclusive under a holder of its own; a
row migration and the schema migrate step, ``corpus`` exclusive; the identity import (Common's
``run_identity_import``), ``corpus`` exclusive and ``build:identity`` exclusive, because it
derives across every item (a one-shot at the cut-over with ingest stopped; revisit if it becomes
a recurring build).

A groupings publish (``build:groupings``) holds ``corpus`` shared, so per-item GI writes run beside
it. That is safe because the publish writes its whole build in one transaction and its members
reference insights by foreign key (``ON DELETE CASCADE``). If a GI write's delete of an insight
commits first, the publish's member insert fails, it rolls back and the next run publishes. If the
publish inserted first, the delete waits on the key-share lock and then cascades the new member away
(Common's ``test_a_rewrite_during_a_groupings_publish_waits_and_cascades_its_new_membership``).
What it does not give: at read committed each statement of a long publish sees the latest commits,
so counts or members read early can be one GI write behind those read late; the next publish
corrects them.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterator, List, Optional, Sequence

from sqlalchemy import and_, create_engine, delete, func, insert, select, text, update
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import NullPool

from podcast_scraper.db.schema import job_leases

logger = logging.getLogger(__name__)

CORPUS = "corpus"
SHARED = "shared"
EXCLUSIVE = "exclusive"

_MODES = (SHARED, EXCLUSIVE)


class LeaseRefused(RuntimeError):
    """A lease is held in a conflicting mode; nothing was taken."""


class LeaseLost(RuntimeError):
    """A job's lease expired; its transaction must roll back and the job stop."""


@dataclass(frozen=True)
class LeaseRequest:
    """One lease to take: its resource and mode."""

    resource: str
    mode: str


def source_resource(source_natural_id: str) -> str:
    """The lease resource of one source."""
    return f"source:{source_natural_id}"


def build_resource(kind: str) -> str:
    """The lease resource of a corpus-wide build: ``identity``, ``groupings`` (both groupings
    writers) or ``projections``."""
    return f"build:{kind}"


def _take(
    conn: Connection, request: LeaseRequest, holder: str, ttl: timedelta, job_id: Optional[int]
) -> None:
    if request.mode not in _MODES:
        raise ValueError(f"lease mode {request.mode!r} is not shared or exclusive")
    conn.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:r, 0))"), {"r": request.resource}
    )
    conn.execute(
        delete(job_leases).where(
            and_(
                job_leases.c.resource == request.resource,
                job_leases.c.expires_at <= func.clock_timestamp(),
            )
        )
    )
    held = conn.execute(
        select(job_leases.c.holder, job_leases.c.mode).where(
            and_(job_leases.c.resource == request.resource, job_leases.c.holder != holder)
        )
    ).all()
    conflicts = [
        f"{row.holder} ({row.mode})"
        for row in held
        if request.mode == EXCLUSIVE or row.mode == EXCLUSIVE
    ]
    if conflicts:
        raise LeaseRefused(
            f"{request.resource} {request.mode} refused: held by {', '.join(conflicts)}"
        )
    expires = func.clock_timestamp() + ttl
    existing = conn.execute(
        update(job_leases)
        .where(and_(job_leases.c.resource == request.resource, job_leases.c.holder == holder))
        .values(
            mode=request.mode,
            expires_at=expires,
            heartbeat_at=func.clock_timestamp(),
            job_id=job_id,
        )
    ).rowcount
    if not existing:
        conn.execute(
            insert(job_leases).values(
                resource=request.resource,
                mode=request.mode,
                holder=holder,
                job_id=job_id,
                expires_at=expires,
            )
        )


def acquire(
    engine: Engine,
    requests: Sequence[LeaseRequest],
    holder: str,
    *,
    ttl: timedelta = timedelta(minutes=10),
    job_id: Optional[int] = None,
) -> int:
    """Take every lease in ``requests`` for ``holder``, all or nothing, in one short transaction,
    and return how many leases ``holder`` holds afterwards (what :func:`heartbeat` checks).

    Raises :class:`LeaseRefused` (and takes none) when any is held in a conflicting mode.
    """
    with engine.begin() as conn:
        return acquire_on(conn, requests, holder, ttl=ttl, job_id=job_id)


def acquire_on(
    conn: Connection,
    requests: Sequence[LeaseRequest],
    holder: str,
    *,
    ttl: timedelta = timedelta(minutes=10),
    job_id: Optional[int] = None,
) -> int:
    """:func:`acquire` in the caller's transaction on ``conn``, which commits it: for a caller
    that must not check out a second connection to take its leases."""
    for request in requests:
        _take(conn, request, holder, ttl, job_id)
    return int(conn.execute(select(func.count()).where(job_leases.c.holder == holder)).scalar_one())


def heartbeat(
    conn: Connection, holder: str, held: int, *, ttl: timedelta = timedelta(minutes=10)
) -> None:
    """Extend ``holder``'s ``held`` leases (``acquire``'s count); the first statement of each
    chunk transaction.

    Raises :class:`LeaseLost` when fewer than ``held`` are unexpired: the caller's transaction
    then rolls back, the partial extension with it.

    Times are ``clock_timestamp()``: ``now()`` is the transaction's start, so a chunk transaction
    longer than ``ttl`` would commit an expiry already past.
    """
    extended = conn.execute(
        update(job_leases)
        .where(
            and_(job_leases.c.holder == holder, job_leases.c.expires_at > func.clock_timestamp())
        )
        .values(expires_at=func.clock_timestamp() + ttl, heartbeat_at=func.clock_timestamp())
    ).rowcount
    if extended != held:
        raise LeaseLost(f"{holder}: {extended} of its {held} leases are unexpired")


#: A beat's connection and statement give up after these, so a blackholed network cannot hold the
#: beat thread, and the caller's release after :func:`kept_alive`, until the TTL (#189's review).
BEAT_CONNECT_TIMEOUT_S = 5
BEAT_STATEMENT_TIMEOUT_MS = 10_000
#: How long :func:`kept_alive`'s exit waits for its thread: past one beat's worst case above.
BEAT_JOIN_S = 30.0


@contextmanager
def kept_alive(
    engine: Engine,
    holder: str,
    held: int,
    *,
    every_s: float = 60.0,
    ttl: timedelta = timedelta(minutes=10),
    join_s: Optional[float] = None,
) -> Iterator[None]:
    """Extend ``holder``'s ``held`` leases every ``every_s`` while the block runs, each beat
    committed on a connection of the beats' own, so other sessions see the lease alive however
    long one transaction of the block takes. A heartbeat inside that transaction is not seen until
    it commits, and its row lock would hold these beats back: inside, call :func:`heartbeat` only
    just before the commit. A lease found lost is raised when the block exits.

    The beats use their own engine on ``engine``'s URL: a one-connection engine (``migrator``)
    has no second connection to give them. They keep one connection, as a connect per beat is the
    step that stalled under load (batch 4 item 51(b)); a beat that fails on it drops it and tries
    once more on a new one, so a connection the server closed costs no beat.

    The exit waits ``join_s`` (default :data:`BEAT_JOIN_S`, read when called) for the thread. One
    still alive then (a beat stuck past its timeouts) is logged as an ERROR and left behind, a
    daemon, so the caller's release runs."""
    from podcast_scraper.db.engines import application_name_args

    beats = create_engine(
        engine.url,
        poolclass=NullPool,
        hide_parameters=True,
        connect_args={
            "options": f"-c lock_timeout=5000 -c statement_timeout={BEAT_STATEMENT_TIMEOUT_MS}",
            "connect_timeout": BEAT_CONNECT_TIMEOUT_S,
            **application_name_args(),
        },
    )
    stop = threading.Event()
    lost: List[LeaseLost] = []

    # Logged as they happen, not only at the block's exit: a stalled beat or a lost lease on prod
    # otherwise left no trace (Common's CI on 23d36365; batch 4 item 51).
    half_ttl_s = ttl.total_seconds() / 2

    kept: List[Connection] = []

    def once() -> None:
        while True:
            fresh = not kept
            if fresh:
                kept.append(beats.connect())
            try:
                with kept[0].begin():
                    heartbeat(kept[0], holder, held, ttl=ttl)
                return
            except LeaseLost:
                raise
            except Exception:
                kept.pop().invalidate()
                if fresh:
                    raise

    def beat() -> None:
        try:
            beat_until_stopped()
        finally:
            if kept:
                kept.pop().close()

    def beat_until_stopped() -> None:
        while not stop.wait(every_s):
            started = time.monotonic()
            try:
                once()
            except LeaseLost as exc:
                logger.error("lease heartbeat of %s found a lease lost: %s", holder, exc)
                lost.append(exc)
                return
            except Exception:  # noqa: BLE001 - a missed beat is retried on the next one
                logger.warning("lease heartbeat of %s failed", holder, exc_info=True)
            finally:
                took_s = time.monotonic() - started
                if took_s > half_ttl_s:
                    logger.warning(
                        "lease heartbeat of %s took %.1f s, over half its %.0f s TTL",
                        holder,
                        took_s,
                        ttl.total_seconds(),
                    )

    thread = threading.Thread(target=beat, name=f"lease-heartbeat-{holder}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        wait_s = BEAT_JOIN_S if join_s is None else join_s
        thread.join(timeout=wait_s)
        if thread.is_alive():
            logger.error(
                "lease heartbeat of %s is still alive %.0f s after the block ended; leaving it",
                holder,
                wait_s,
            )
        else:
            beats.dispose()
    if lost:
        raise lost[0]


def release(engine: Engine, holder: str) -> int:
    """Drop every lease ``holder`` holds; returns how many."""
    with engine.begin() as conn:
        return release_on(conn, holder)


def release_on(conn: Connection, holder: str) -> int:
    """:func:`release` in the caller's transaction on ``conn``."""
    return int(conn.execute(delete(job_leases).where(job_leases.c.holder == holder)).rowcount)
