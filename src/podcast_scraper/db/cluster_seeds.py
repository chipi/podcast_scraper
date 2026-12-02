"""The storyline registry's history seeds as rows (plan row 24, item 10; corpus_0031).

Today a seed is ``enrichments/storyline_registry.seed.json`` (Common's ``storyline_history.seed``):
the seed command writes it, the next storyline run takes it into its registry (recording the seed
id as ``seeded_from``), and ``undo`` withdraws one not yet taken. Over rows the seed is a
``cluster_registry_seeds`` row: :func:`write_seed`, :func:`take_pending_seed` and
:func:`withdraw_seed`, each in the caller's transaction. A taken seed stays taken: cluster builds
are immutable, so the run puts the seed's registry into the build it publishes and records which
build that was.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import cluster_registry_seeds

_seeds = cluster_registry_seeds.c
_PENDING = (_seeds.taken_at.is_(None), _seeds.withdrawn_at.is_(None))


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


def take_pending_seed(conn: Connection, build_id: Optional[int]) -> Optional[dict[str, Any]]:
    """Take the oldest pending seed for the build ``build_id`` (the storyline run's): mark it
    taken and return ``{"seed_id", "registry"}``, or None with none pending. The row is locked,
    so two runs never take one seed."""
    row = conn.execute(
        select(_seeds.seed_id, _seeds.registry)
        .where(*_PENDING)
        .order_by(_seeds.written_at, _seeds.seed_id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if row is None:
        return None
    conn.execute(
        update(cluster_registry_seeds)
        .where(_seeds.seed_id == row.seed_id)
        .values(taken_build_id=build_id, taken_at=func.now())
    )
    return {"seed_id": row.seed_id, "registry": dict(row.registry)}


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


__all__ = ["take_pending_seed", "withdraw_seed", "write_seed"]
