"""Which entities of different datasets are one, stored (RFC-152; the ontology design, "identity
as a step").

The joining rules (``knowledge_joins``) are computed over the shown datasets and their outcome is
kept in ``entity_same``, replaced as a whole each time. A person's word that two entities are the
same, or are to be kept apart, is kept in ``entity_same_decisions`` and the rules read it: nothing
is joined that cannot be traced to a number, a name or a person, and each can be taken back.
The readers of ``db.knowledge`` apply what is stored here.
"""

from __future__ import annotations

from typing import Any, Sequence

from sqlalchemy import delete, func, insert, select, text, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper import knowledge_joins as kj
from podcast_scraper.db import knowledge_members, knowledge_store
from podcast_scraper.db.schema import entities, entity_same, entity_same_decisions

SAME, APART = "same", "apart"


class DecisionRefused(ValueError):
    """A decision that cannot be recorded as given."""


def _pair(a: str, b: str) -> tuple[str, str]:
    if a == b:
        raise DecisionRefused("a decision is on two different entities")
    return (a, b) if a < b else (b, a)


def decide(
    conn: Connection, a: str, b: str, *, kind: str, reviewer: str, reason: str = ""
) -> dict[str, Any]:
    """Record that ``a`` and ``b`` are the same entity, or are to be kept apart, on ``reviewer``'s
    word. A standing decision on the pair is withdrawn by this one. It takes effect at the next
    :func:`rebuild`."""
    if kind not in (SAME, APART):
        raise DecisionRefused(f"a decision is {SAME!r} or {APART!r}, not {kind!r}")
    if not reviewer.strip():
        raise DecisionRefused("a decision names who made it")
    first, second = _pair(a, b)
    known = set(
        conn.execute(
            select(entities.c.natural_id).where(entities.c.natural_id.in_([first, second]))
        ).scalars()
    )
    missing = sorted({first, second} - known)
    if missing:
        raise DecisionRefused(f"no such entity: {', '.join(missing)}")
    withdraw(conn, first, second, by=reviewer)
    try:
        with conn.begin_nested():
            conn.execute(
                insert(entity_same_decisions).values(
                    a=first,
                    b=second,
                    kind=kind,
                    reviewer=reviewer.strip(),
                    reason=reason.strip() or None,
                )
            )
    except IntegrityError as exc:
        # Somebody decided on the same pair in this moment: theirs stands, this one is not kept.
        raise DecisionRefused("another decision on this pair was recorded just now") from exc
    return {"a": first, "b": second, "kind": kind, "reviewer": reviewer.strip()}


def withdraw(conn: Connection, a: str, b: str, *, by: str) -> bool:
    """Take back the standing decision on the pair; whether there was one. The row stays, as the
    record of what was decided and when it stopped holding."""
    first, second = _pair(a, b)
    d = entity_same_decisions
    done = conn.execute(
        update(d)
        .where(d.c.a == first, d.c.b == second, d.c.withdrawn_at.is_(None))
        .values(withdrawn_at=func.now(), withdrawn_by=by.strip() or None)
    )
    return bool(done.rowcount)


def decisions(conn: Connection) -> list[dict[str, Any]]:
    """The standing decisions, the newest first."""
    d = entity_same_decisions
    rows = conn.execute(
        select(d.c.a, d.c.b, d.c.kind, d.c.reviewer, d.c.reason, d.c.decided_at)
        .where(d.c.withdrawn_at.is_(None))
        .order_by(d.c.decided_at.desc(), d.c.decision_id.desc())
    )
    return [
        {
            "a": r.a,
            "b": r.b,
            "kind": r.kind,
            "reviewer": r.reviewer,
            "reason": r.reason,
            "decided_at": r.decided_at.isoformat(),
        }
        for r in rows
    ]


def rebuild(conn: Connection, order: Sequence[str] = ()) -> dict[str, Any]:
    """Compute the joins over the shown datasets and the standing decisions, and store them in
    place of what was stored. ``order`` names the datasets, the one whose entity is shown first.
    Returns what is stored now and what changed."""
    # Not beside a load, whose entities it would read half-way; and one rebuild at a time: the
    # second waits and replaces the first's outcome with its own.
    knowledge_store.lock_writes(conn)
    conn.execute(text("LOCK TABLE corpus.entity_same IN SHARE ROW EXCLUSIVE MODE"))
    _things, made = knowledge_members.found(conn, order)
    before = {
        i: shown for i, shown in conn.execute(select(entity_same.c.natural_id, entity_same.c.shown))
    }
    rows = []
    for one in made.joined:
        if len(one.ids) < 2:
            continue
        for member in one.ids:
            reasons = [
                {"with": r.b if r.a == member else r.a, "rule": r.rule, "basis": r.basis}
                for r in one.reasons
                if member in (r.a, r.b)
            ]
            rows.append(
                {"natural_id": member, "shown": one.shown, "reasons": reasons, "rules": kj.RULES}
            )
    conn.execute(delete(entity_same))
    for start in range(0, len(rows), 1000):
        conn.execute(insert(entity_same), rows[start : start + 1000])
    after = {r["natural_id"]: r["shown"] for r in rows}
    return {
        "rules": kj.RULES,
        "sets": len(set(after.values())),
        "entities_in_them": len(after),
        "newly_joined": len(after.keys() - before.keys()),
        "no_longer_joined": len(before.keys() - after.keys()),
        "held": len(made.held),
        "proposed": len(made.proposed),
    }
