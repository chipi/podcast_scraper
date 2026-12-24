"""The free plan's policy (RFC-142 §4): the one ``plan_policy`` row in the plane schema (ADR-169).

``free_features`` are the feature ids a free account has; ``default_plan`` is the plan a new account
takes. No row means the defaults: the free plan has nothing and new accounts are premium. Each
plane has its own row.

Read per request and never cached, like the access policy: a flip made by another process (the CLI,
another API worker) must reach the next request. Feature ids are opaque here, checked for shape
only, and unknown ones are kept: this package does not know the features an extension declares.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, RowMapping, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection

from podcast_scraper.db import database_available, read_connection, read_with_retry, rw_engine
from podcast_scraper.db.schema import plan_policy
from podcast_scraper.server import app_plans

logger = logging.getLogger(__name__)

MAX_FEATURES = 100
_FEATURE_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,63}")


@dataclass(frozen=True)
class PlanPolicy:
    """What the free plan has, the plan of a new account, and whether a row holds it."""

    free_features: tuple[str, ...] = ()
    default_plan: str = app_plans.PREMIUM
    persisted: bool = False


def normalize_feature_ids(ids: Iterable[str]) -> tuple[str, ...]:
    """The ids as stored: de-duplicated and sorted; ``ValueError`` for a bad or a surplus one."""
    unique: set[str] = set()
    for feature_id in ids:
        if not isinstance(feature_id, str) or not _FEATURE_ID_RE.fullmatch(feature_id):
            raise ValueError(f"not a feature id: {feature_id!r}")
        unique.add(feature_id)
    if len(unique) > MAX_FEATURES:
        raise ValueError(f"at most {MAX_FEATURES} feature ids, got {len(unique)}")
    return tuple(sorted(unique))


def _from_row(row: RowMapping | None) -> PlanPolicy:
    if row is None:
        return PlanPolicy()
    return PlanPolicy(tuple(row["free_features"]), row["default_plan"], persisted=True)


def _read(conn: Connection) -> PlanPolicy:
    return _from_row(conn.execute(select(plan_policy)).mappings().first())


def load_policy() -> PlanPolicy:
    """The stored policy, or the defaults when there is no row or no database. A database error
    is raised: each caller decides what a failed read means."""
    if not database_available():
        return PlanPolicy()

    def read(engine: Any) -> PlanPolicy:
        with read_connection(engine) as conn:
            return _read(conn)

    return read_with_retry(read)


def plan_for_new_account(conn: Connection) -> str:
    """The plan a new account takes, read in the insert's transaction: the policy's
    ``default_plan``; premium with no row, or when the read fails."""
    try:
        # A savepoint: a failed statement would otherwise abort the insert that follows.
        with conn.begin_nested():
            return _read(conn).default_plan
    except Exception:  # noqa: BLE001 — a policy read never stops a sign-up
        logger.error(
            "the plan policy could not be read; new accounts are getting the premium plan",
            exc_info=True,
        )
        return app_plans.PREMIUM


def _update(
    merge: Callable[[PlanPolicy], tuple[tuple[str, ...], str]], *, keep_unchanged: bool
) -> tuple[PlanPolicy, PlanPolicy]:
    """Write what ``merge`` makes of the stored policy, in one transaction that holds the row, so
    two writers cannot both start from the same one. Returns (previous, current)."""
    with rw_engine().connect() as conn, conn.begin() as tx:
        # The row must exist to be locked. A second writer waits on this insert or on the lock.
        created = (
            conn.execute(
                pg_insert(plan_policy)
                .values(id=1)
                .on_conflict_do_nothing()
                .returning(plan_policy.c.id)
            ).first()
            is not None
        )
        row = conn.execute(select(plan_policy).with_for_update()).mappings().one()
        previous = PlanPolicy() if created else _from_row(row)
        ids, default_plan = merge(previous)
        unchanged = (set(ids), default_plan) == (
            set(previous.free_features),
            previous.default_plan,
        )
        if unchanged and not keep_unchanged:
            tx.rollback()
            return previous, previous
        conn.execute(
            plan_policy.update().values(
                free_features=list(ids), default_plan=default_plan, updated_at=func.now()
            )
        )
    return previous, PlanPolicy(ids, default_plan, persisted=True)


def _check_plan(plan: str) -> None:
    if plan not in app_plans.PLANS:
        raise ValueError(f"unknown plan {plan!r}")


def replace_policy(
    free_features: Iterable[str], default_plan: str
) -> tuple[PlanPolicy, PlanPolicy]:
    """Replace the policy (the one row) and return (previous, saved); ``ValueError`` for a bad id
    or plan."""
    ids = normalize_feature_ids(free_features)
    _check_plan(default_plan)
    return _update(lambda _previous: (ids, default_plan), keep_unchanged=True)


def save_policy(free_features: Iterable[str], default_plan: str) -> PlanPolicy:
    """:func:`replace_policy`, returning the saved policy."""
    return replace_policy(free_features, default_plan)[1]


def change_policy(
    *, add: Iterable[str] = (), remove: Iterable[str] = (), default_plan: str | None = None
) -> tuple[PlanPolicy, PlanPolicy]:
    """Add and remove feature ids, or set the default plan, against the stored policy and return
    (previous, current). A change that changes nothing writes nothing. ``ValueError`` for a bad
    added id or plan."""
    added, removed = set(add), set(remove)
    if default_plan is not None:
        _check_plan(default_plan)

    def merge(previous: PlanPolicy) -> tuple[tuple[str, ...], str]:
        features = (set(previous.free_features) | added) - removed
        return normalize_feature_ids(features), default_plan or previous.default_plan

    return _update(merge, keep_unchanged=False)


__all__ = [
    "MAX_FEATURES",
    "PlanPolicy",
    "change_policy",
    "load_policy",
    "normalize_feature_ids",
    "plan_for_new_account",
    "replace_policy",
    "save_policy",
]
