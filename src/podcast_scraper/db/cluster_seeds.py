"""The storyline registry's history seeds as rows (plan row 24, item 10; corpus_0031).

Today a seed is ``enrichments/storyline_registry.seed.json`` (Common's ``storyline_history.seed``):
the seed command writes it, the next storyline run takes it into its registry (recording the seed
id as ``seeded_from``), and ``undo`` withdraws one not yet taken. Over rows the seed is a
``cluster_registry_seeds`` row: :func:`write_seed`, :func:`pending_seed`, :func:`take_seed` and
:func:`withdraw_seed`, each in the caller's transaction. The storyline run reads the pending seed
before it runs and names it in the groupings it publishes (``Groupings.seed_id``); the publish
takes it in its own transaction, so a run that fails never consumes a seed. A taken seed stays
taken: cluster builds are immutable, so the run puts the seed's registry into the build it
publishes and records which build that was.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import cluster_registry_seeds

_seeds = cluster_registry_seeds.c
_PENDING = (_seeds.taken_at.is_(None), _seeds.withdrawn_at.is_(None))


class SeedNotPending(ValueError):
    """A take of a seed that is unknown, taken or withdrawn."""


def write_seed(conn: Connection, seed_id: str, registry: Mapping[str, Any]) -> bool:
    """Write a pending seed; False when ``seed_id`` is already written (pending, taken or
    withdrawn), which is left as it is: a seed's id is the hash of its registry."""
    written = conn.execute(
        pg_insert(cluster_registry_seeds)
        .values(seed_id=seed_id, registry=dict(registry))
        .on_conflict_do_nothing(index_elements=["seed_id"])
        .returning(_seeds.seed_id)
    ).first()
    return written is not None


def pending_seed(conn: Connection) -> Optional[dict[str, Any]]:
    """The oldest pending seed as ``{"seed_id", "registry"}``, or None with none pending. It takes
    no lock: the run that reads it takes it only when it publishes (:func:`take_seed`)."""
    row = conn.execute(
        select(_seeds.seed_id, _seeds.registry)
        .where(*_PENDING)
        .order_by(_seeds.written_at, _seeds.seed_id)
        .limit(1)
    ).first()
    return None if row is None else {"seed_id": row.seed_id, "registry": dict(row.registry)}


def take_seed(conn: Connection, seed_id: str, build_id: Optional[int]) -> None:
    """Mark ``seed_id`` taken for the build ``build_id``; :class:`SeedNotPending` when it is
    unknown, taken or withdrawn. The row is locked first, so two publishes never take one seed."""
    row = conn.execute(
        select(_seeds.taken_at, _seeds.withdrawn_at)
        .where(_seeds.seed_id == seed_id)
        .with_for_update()
    ).first()
    if row is None or row.taken_at is not None or row.withdrawn_at is not None:
        state = "unknown" if row is None else "taken" if row.taken_at else "withdrawn"
        raise SeedNotPending(f"seed {seed_id} is {state}, not pending")
    conn.execute(
        update(cluster_registry_seeds)
        .where(_seeds.seed_id == seed_id)
        .values(taken_build_id=build_id, taken_at=func.now())
    )


def withdraw_seed(conn: Connection, seed_id: str) -> bool:
    """Withdraw ``seed_id`` while it is pending; False when it is not (unknown, taken or already
    withdrawn)."""
    return bool(
        conn.execute(
            update(cluster_registry_seeds)
            .where(_seeds.seed_id == seed_id, *_PENDING)
            .values(withdrawn_at=func.now())
        ).rowcount
    )


__all__ = ["pending_seed", "SeedNotPending", "take_seed", "withdraw_seed", "write_seed"]
