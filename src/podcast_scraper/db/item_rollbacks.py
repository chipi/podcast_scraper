"""An operator's rollback of a run or an episode, as rows (corpus_0050, batch 5 row 53).

A rollback sets ``content_items.rolled_back``; ``served`` follows the CHECK (0), so every reader
that applies ``graph._served`` stops showing the item and no file is read or moved. Each rollback
keeps a receipt (``item_rollbacks``, ``item_rollback_items``) with every item's row before and
after, which is what :func:`undo` restores and what it checks the row still is before it does: an
item a later write changed (a re-sync, another rollback's undo) refuses the undo, naming it.

The run scope finds its items by two sources and takes the union: the run's outcomes
(``run_item_outcomes`` of the run whose ``ingestion_runs.natural_id`` is ``<run id>:<source>``) and
the item's own ``metadata_relative_path`` (``feeds/<feed>/run_<run id>/...``). Two feeds of one API
job share a run id, so the feed names the dir and its sources. An item both sources know and
disagree about is refused (:class:`Disagreement`), with nothing written.

The functions take the caller's connection; :func:`roll_back_under_leases` and
:func:`undo_under_leases` take the leases the pipeline's sync takes (``corpus`` shared, each
affected source exclusive) in the same transaction, so a refused lease writes nothing.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import and_, any_, BigInteger, func, literal, or_, select, update
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.content_types import PODCAST_ONLY
from podcast_scraper.db import leases
from podcast_scraper.db.corpus_rows import served_from
from podcast_scraper.db.graph import _served
from podcast_scraper.db.schema import (
    content_items,
    ingestion_runs,
    item_rollback_items,
    item_rollbacks,
    run_item_outcomes,
    sources,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.upgrade.rows import bump_corpus_revision

logger = logging.getLogger(__name__)

_PATH = "metadata_relative_path"
_RUN_DIR = re.compile(r"^feeds/(?P<feed>[^/]+)/(?P<run>run_[^/]+)/")


class NotFound(LookupError):
    """No item is named by the episode, or the run and feed."""


class Disagreement(ValueError):
    """The two sources disagree about an item's run or feed; nothing was written."""


class Conflict(ValueError):
    """The rollback cannot be undone as it was: ``items`` are the natural ids that block it."""

    def __init__(self, message: str, items: list[str]) -> None:
        super().__init__(message)
        self.items = items


@dataclass(frozen=True)
class Candidate:
    """One item a rollback would take, as its row is now."""

    item_id: int
    natural_id: str
    source: str
    content_type: str
    served: int
    rolled_back: bool
    unusable: bool
    withheld: bool
    text_kept: bool
    updated_at: datetime
    path: Optional[str]

    def state(self, *, rolled_back: bool, served: int, updated_at: datetime) -> dict[str, Any]:
        """The receipt's record of the row: the five fields an undo restores or compares."""
        return {
            "rolled_back": rolled_back,
            "served": served,
            "unusable": self.unusable,
            "withheld": self.withheld,
            "text_kept": self.text_kept,
            "updated_at": updated_at.isoformat(),
        }


@dataclass
class Plan:
    """The items a rollback would take, and which source named each."""

    items: list[Candidate]
    found_by: dict[str, int] = field(default_factory=dict)

    @property
    def fresh(self) -> list[Candidate]:
        return [c for c in self.items if not c.rolled_back]

    @property
    def already(self) -> list[Candidate]:
        return [c for c in self.items if c.rolled_back]

    def by_source(self) -> dict[str, int]:
        """How many fresh items each source (its natural id) would lose."""
        counts: dict[str, int] = {}
        for c in self.fresh:
            counts[c.source] = counts.get(c.source, 0) + 1
        return counts


@dataclass(frozen=True)
class Result:
    """What a rollback or an undo did; ``rollback_id`` is None when it took no item."""

    rollback_id: Optional[int]
    natural_id: Optional[str]
    items: list[str]
    already: list[str]


def _select_items() -> Any:
    return select(
        content_items.c.item_id,
        content_items.c.natural_id,
        sources.c.natural_id.label("source"),
        content_items.c.content_type,
        content_items.c.served,
        content_items.c.rolled_back,
        content_items.c.unusable,
        content_items.c.withheld,
        content_items.c.text_kept,
        content_items.c.updated_at,
        content_items.c.type_attrs[_PATH].astext.label("path"),
    ).select_from(content_items.join(sources, sources.c.source_id == content_items.c.source_id))


def _candidates(conn: Connection, where: Any, *, lock: bool) -> list[Candidate]:
    statement = _select_items().where(where).order_by(content_items.c.natural_id.collate("C"))
    if lock:
        statement = statement.with_for_update(of=content_items)
    return [Candidate(**row) for row in conn.execute(statement).mappings()]


def episode_plan(conn: Connection, natural_id: str, *, lock: bool = False) -> Plan:
    """The podcast episode whose ``natural_id`` this is, as the file rollback found only episodes
    (a news item is no rollback's target); :class:`NotFound` when there is none."""
    items = _candidates(
        conn,
        and_(
            content_items.c.natural_id == natural_id,
            content_items.c.content_type.in_(sorted(PODCAST_ONLY)),
        ),
        lock=lock,
    )
    if not items:
        raise NotFound(f"No episode found for episode_id {natural_id!r}.")
    return Plan(items, {"episode": len(items)})


def _outcome_keys(conn: Connection, items: list[Candidate]) -> dict[int, set[str]]:
    """The run keys of every pipeline run that recorded an outcome for each item: the run's
    ``natural_id`` without its ``:<source>`` suffix."""
    keys: dict[int, set[str]] = {}
    if not items:
        return keys
    by_id = {c.item_id: c for c in items}
    rows = conn.execute(
        select(run_item_outcomes.c.item_id, ingestion_runs.c.natural_id)
        .select_from(
            run_item_outcomes.join(
                ingestion_runs, ingestion_runs.c.run_id == run_item_outcomes.c.run_id
            )
        )
        .where(
            run_item_outcomes.c.item_id == any_(literal(sorted(by_id), ARRAY(BigInteger))),
            ingestion_runs.c.job_kind.is_(None),
        )
    ).all()
    for item_id, run in rows:
        suffix = f":{by_id[item_id].source}"
        keys.setdefault(item_id, set()).add(run[: -len(suffix)] if run.endswith(suffix) else run)
    return keys


def run_plan(conn: Connection, run_id: str, feed: str, *, lock: bool = False) -> Plan:
    """The items of run ``run_id`` of feed ``feed`` (its dir under ``feeds/``): the union of the
    items the run's outcomes name and those whose own ``metadata_relative_path`` is in the run's
    dir, in the feed's sources. :class:`NotFound` when the feed has no item or the run none;
    :class:`Disagreement` for an item the two sources place in different runs or feeds."""
    # An alias: the sources are read inside statements over ``content_items`` itself.
    of_feed = content_items.alias("of_feed")
    feed_sources = select(of_feed.c.source_id).where(
        of_feed.c.type_attrs[_PATH].astext.startswith(f"feeds/{feed}/", autoescape=True)
    )
    if conn.execute(feed_sources.limit(1)).first() is None:
        raise NotFound(f"No item of feed {feed!r}.")
    in_dir = content_items.c.type_attrs[_PATH].astext.startswith(
        f"feeds/{feed}/run_{run_id}/", autoescape=True
    )
    by_path = {
        c.item_id
        for c in _candidates(
            conn, and_(in_dir, content_items.c.source_id.in_(feed_sources)), lock=False
        )
    }
    by_outcome = {
        int(i)
        for i in conn.execute(
            select(run_item_outcomes.c.item_id)
            .select_from(
                run_item_outcomes.join(
                    ingestion_runs, ingestion_runs.c.run_id == run_item_outcomes.c.run_id
                )
                .join(content_items, content_items.c.item_id == run_item_outcomes.c.item_id)
                .join(sources, sources.c.source_id == content_items.c.source_id)
            )
            .where(
                ingestion_runs.c.job_kind.is_(None),
                content_items.c.source_id.in_(feed_sources),
                or_(
                    ingestion_runs.c.natural_id == func.concat(run_id, ":", sources.c.natural_id),
                    ingestion_runs.c.natural_id
                    == func.concat(f"run_{run_id}", ":", sources.c.natural_id),
                ),
            )
        ).scalars()
    }
    wanted = by_path | by_outcome
    if not wanted:
        raise NotFound(f"No item found for run {run_id!r} of feed {feed!r}.")
    items = _candidates(conn, content_items.c.item_id.in_(sorted(wanted)), lock=lock)
    keys = _outcome_keys(conn, items)
    disagreements = []
    for c in items:
        match = _RUN_DIR.match(c.path or "")
        run_dir = match["run"] if match else None
        if match and match["feed"] != feed:
            disagreements.append(f"{c.natural_id}: its file is in feed {match['feed']!r}")
            continue
        if run_dir is None or not keys.get(c.item_id):
            continue
        by_dir = run_dir == f"run_{run_id}" or run_dir.startswith(f"run_{run_id}_")
        by_run = bool(keys[c.item_id] & {run_id, f"run_{run_id}"})
        if by_dir != by_run:
            disagreements.append(
                f"{c.natural_id}: its file is in {run_dir!r} and its outcomes are of "
                f"{sorted(keys[c.item_id])}"
            )
    if disagreements:
        raise Disagreement("; ".join(disagreements))
    found = {
        "path": len(by_path - by_outcome),
        "outcomes": len(by_outcome - by_path),
        "both": len(by_path & by_outcome),
    }
    return Plan(items, found)


def served_podcast_items(conn: Connection) -> int:
    """How many served podcast items the rows hold, every audience."""
    return int(
        conn.execute(
            select(func.count()).where(
                content_items.c.content_type.in_(sorted(PODCAST_ONLY)),
                _served(content_items, Viewer.ADMIN),
            )
        ).scalar_one()
    )


def served_after(conn: Connection, plan: Plan) -> int:
    """:func:`served_podcast_items` once ``plan``'s fresh items are rolled back."""
    leaving = sum(1 for c in plan.fresh if c.served and c.content_type in PODCAST_ONLY)
    return served_podcast_items(conn) - leaving


def roll_back(
    conn: Connection,
    plan: Plan,
    *,
    scope: str,
    target: str,
    feed: Optional[str],
    actor_kind: str,
    audit_id: Optional[str] = None,
) -> Result:
    """Set ``rolled_back`` on the plan's items that are not, and write the receipt; the revision
    is the caller's (:func:`roll_back_under_leases`). An item already rolled back keeps its first
    receipt and is only named. A plan with no fresh item writes nothing."""
    already = [c.natural_id for c in plan.already]
    fresh = plan.fresh
    if not fresh:
        return Result(None, None, [], already)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    natural_id = ":".join(p for p in (scope, target, feed, stamp) if p)
    rollback_id = conn.execute(
        insert(item_rollbacks)
        .values(
            natural_id=natural_id,
            scope=scope,
            target=target,
            feed=feed,
            actor_kind=actor_kind,
            audit_id=audit_id,
        )
        .returning(item_rollbacks.c.rollback_id)
    ).scalar_one()
    stamped: dict[int, datetime] = dict(
        conn.execute(
            update(content_items)
            .where(content_items.c.item_id.in_([c.item_id for c in fresh]))
            .values(rolled_back=True, served=0, updated_at=func.now())
            .returning(content_items.c.item_id, content_items.c.updated_at)
        ).all()
    )
    conn.execute(
        insert(item_rollback_items),
        [
            {
                "rollback_id": rollback_id,
                "item_id": c.item_id,
                "before": c.state(rolled_back=False, served=c.served, updated_at=c.updated_at),
                "after": c.state(rolled_back=True, served=0, updated_at=stamped[c.item_id]),
            }
            for c in fresh
        ],
    )
    return Result(int(rollback_id), natural_id, [c.natural_id for c in fresh], already)


def _under_leases(
    engine: Engine,
    holder: str,
    sources_of: Callable[[Connection], set[str]],
    work: Callable[[Connection], Result],
) -> Result:
    """``work`` in one transaction under ``corpus`` shared and each of ``sources_of``'s sources
    exclusive, as the pipeline's sync holds them: :class:`leases.LeaseRefused` rolls the
    transaction back with nothing written. The leases are released before the commit, so no row of
    theirs outlasts it; the advisory locks taken with them hold until it. The revision moves last
    when ``work`` wrote."""
    with engine.begin() as conn:
        wanted = [leases.LeaseRequest(leases.CORPUS, leases.SHARED)] + [
            leases.LeaseRequest(leases.source_resource(s), leases.EXCLUSIVE)
            for s in sorted(sources_of(conn))
        ]
        leases.acquire_on(conn, wanted, holder)
        result = work(conn)
        leases.release_on(conn, holder)
        if result.items:
            bump_corpus_revision(conn)
    return result


def roll_back_under_leases(
    engine: Engine,
    find: Callable[[Connection, bool], Plan],
    *,
    scope: str,
    target: str,
    feed: Optional[str],
    actor_kind: str,
    audit_id: Optional[str] = None,
) -> Result:
    """:func:`roll_back` over ``find(conn, lock)``'s plan, in one transaction under the leases. The
    plan is read once to name the sources and again, its rows locked, once they are leased; items
    in a source that was not leased (a new one appeared between) refuse with :class:`Conflict`."""
    leased: set[str] = set()

    def sources_of(conn: Connection) -> set[str]:
        leased.update(c.source for c in find(conn, False).items)
        return leased

    def work(conn: Connection) -> Result:
        plan = find(conn, True)
        if {c.source for c in plan.items} - leased:
            raise Conflict("the rollback's items changed while it was leased; try again", [])
        return roll_back(
            conn,
            plan,
            scope=scope,
            target=target,
            feed=feed,
            actor_kind=actor_kind,
            audit_id=audit_id,
        )

    holder = f"rollback:{uuid.uuid4().hex[:12]}:{scope}:{target}"
    return _under_leases(engine, holder, sources_of, work)


def _receipt(conn: Connection, rollback_id: int, *, lock: bool) -> Any:
    statement = select(item_rollbacks).where(item_rollbacks.c.rollback_id == rollback_id)
    if lock:
        statement = statement.with_for_update()
    found = conn.execute(statement).mappings().first()
    if found is None:
        raise NotFound(f"No rollback {rollback_id}.")
    return found


def _open_items(conn: Connection, rollback_id: int, *, lock: bool) -> list[tuple[Candidate, Any]]:
    """The rollback's open items, as their rows are now, with their receipts."""
    statement = (
        _select_items()
        .add_columns(item_rollback_items.c.before, item_rollback_items.c.after)
        .join(item_rollback_items, item_rollback_items.c.item_id == content_items.c.item_id)
        .where(item_rollback_items.c.rollback_id == rollback_id, item_rollback_items.c.open)
        .order_by(content_items.c.natural_id.collate("C"))
    )
    if lock:
        statement = statement.with_for_update(of=content_items)
    found = []
    for row in conn.execute(statement).mappings():
        fields = {k: v for k, v in row.items() if k not in ("before", "after")}
        found.append((Candidate(**fields), row))
    return found


def undo(
    conn: Connection, rollback_id: int, *, actor_kind: str, audit_id: Optional[str] = None
) -> Result:
    """Restore each open item's ``before``, mark the rollback undone, and name the items.

    :class:`Conflict` (nothing written) when the rollback is already undone, or an item's row is
    not what the receipt's ``after`` says (its ``updated_at`` or ``rolled_back`` differs: a later
    write changed it), or restoring would not give the ``served`` it had. :class:`NotFound` for an
    unknown rollback."""
    receipt = _receipt(conn, rollback_id, lock=True)
    if receipt["undone_at"] is not None:
        raise Conflict(f"Rollback {rollback_id} is already undone.", [])
    held = _open_items(conn, rollback_id, lock=True)
    changed = []
    restore = []
    for item, row in held:
        after, before = row["after"], row["before"]
        if (
            item.updated_at != datetime.fromisoformat(after["updated_at"])
            or item.rolled_back != after["rolled_back"]
        ):
            changed.append(item.natural_id)
            continue
        served = served_from(
            unusable=item.unusable,
            withheld=item.withheld,
            text_kept=item.text_kept,
            rolled_back=before["rolled_back"],
        )
        if served != before["served"]:
            changed.append(item.natural_id)
            continue
        restore.append((item, before))
    if changed:
        raise Conflict(
            f"Rollback {rollback_id} cannot be undone: {len(changed)} item(s) changed since it "
            "was made or would not be served as they were.",
            changed,
        )
    for item, before in restore:
        conn.execute(
            update(content_items)
            .where(content_items.c.item_id == item.item_id)
            .values(
                rolled_back=before["rolled_back"], served=before["served"], updated_at=func.now()
            )
        )
    conn.execute(
        update(item_rollback_items)
        .where(item_rollback_items.c.rollback_id == rollback_id)
        .values(open=False)
    )
    conn.execute(
        update(item_rollbacks)
        .where(item_rollbacks.c.rollback_id == rollback_id)
        .values(undone_at=func.now(), undone_by_kind=actor_kind, undone_audit_id=audit_id)
    )
    return Result(
        rollback_id,
        receipt["natural_id"],
        [item.natural_id for item, _ in restore],
        [],
    )


def undo_under_leases(
    engine: Engine, rollback_id: int, *, actor_kind: str, audit_id: Optional[str] = None
) -> Result:
    """:func:`undo` in one transaction under the leases of the rollback's sources."""
    leased: set[str] = set()

    def sources_of(conn: Connection) -> set[str]:
        _receipt(conn, rollback_id, lock=False)
        leased.update(item.source for item, _ in _open_items(conn, rollback_id, lock=False))
        return leased

    def work(conn: Connection) -> Result:
        if {item.source for item, _ in _open_items(conn, rollback_id, lock=False)} - leased:
            raise Conflict("the rollback's items changed while it was leased; try again", [])
        return undo(conn, rollback_id, actor_kind=actor_kind, audit_id=audit_id)

    holder = f"rollback-undo:{uuid.uuid4().hex[:12]}:{rollback_id}"
    return _under_leases(engine, holder, sources_of, work)


def list_rollbacks(conn: Connection) -> list[dict[str, Any]]:
    """Every rollback, newest first: its fields, ``open`` (not undone), the natural ids of its
    items and how many are still held."""
    rows = (
        conn.execute(select(item_rollbacks).order_by(item_rollbacks.c.rollback_id.desc()))
        .mappings()
        .all()
    )
    named: dict[int, list[str]] = {}
    for rollback_id, natural_id in conn.execute(
        select(item_rollback_items.c.rollback_id, content_items.c.natural_id)
        .select_from(
            item_rollback_items.join(
                content_items, content_items.c.item_id == item_rollback_items.c.item_id
            )
        )
        .order_by(item_rollback_items.c.rollback_id, content_items.c.natural_id.collate("C"))
    ):
        named.setdefault(int(rollback_id), []).append(str(natural_id))
    return [
        {
            "rollback_id": int(r["rollback_id"]),
            "natural_id": r["natural_id"],
            "scope": r["scope"],
            "target": r["target"],
            "feed": r["feed"],
            "actor_kind": r["actor_kind"],
            "audit_id": r["audit_id"],
            "created_at": r["created_at"].isoformat(),
            "open": r["undone_at"] is None,
            "undone_at": r["undone_at"].isoformat() if r["undone_at"] else None,
            "undone_by_kind": r["undone_by_kind"],
            "undone_audit_id": r["undone_audit_id"],
            "items": named.get(int(r["rollback_id"]), []),
        }
        for r in rows
    ]


__all__ = [
    "Candidate",
    "Conflict",
    "Disagreement",
    "episode_plan",
    "list_rollbacks",
    "NotFound",
    "Plan",
    "Result",
    "roll_back",
    "roll_back_under_leases",
    "run_plan",
    "served_after",
    "served_podcast_items",
    "undo",
    "undo_under_leases",
]
