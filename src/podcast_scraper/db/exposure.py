"""Who may be affected by an event: from what it bears on to those that a source says depend on it.

An event (every entity type that a module declares with ``event``) bears on something through a
relationship that its type declares as ``strikes``. Those potentially affected are the ones of whom
a shown dataset states, with evidence, that they depend on that entity. How close that is, each
answer says:

- ``product``: they depend on the entity itself;
- ``maker``: on who provides it, so it may be another of the provider's offerings;
- ``kind``: on the kind of thing it is, so it may be another provider's.

Only stored relationships are read: no name in a text is matched, and nothing is guessed. Nothing
here says that anybody was attacked.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import func, select
from sqlalchemy.engine import Connection

from podcast_scraper.db.knowledge import _shown, _statements
from podcast_scraper.db.schema import (
    datasets,
    entities,
    assertions,
    claims,
    dataset_entities,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_types import registry

LEVELS = ("product", "maker", "kind")
MAX_LISTED = 200


def _events() -> frozenset[str]:
    """The entity types that happen and can hurt, by what the modules declare."""
    return frozenset(n for n, t in registry().entity_types.items() if t.harmful)


def _strikes() -> tuple[str, ...]:
    """The relationships from an event to what it bears on."""
    return tuple(sorted(n for n, t in registry().relationship_types.items() if t.bears_on))


class NoSuchAttack(Exception):
    """No shown dataset states the entity, or it is not an event."""


@dataclass(frozen=True)
class Struck:
    """An entity that an event bears on, with who provides it and what kinds it is of."""

    id: int
    label: str
    makers: frozenset[int] = frozenset()
    kinds: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Need:
    """A source's statement that somebody depends on an entity, with its evidence."""

    who: str
    who_id: str
    name: str
    thing: int
    words: tuple[dict[str, Any], ...]
    impact: str = ""


@dataclass
class Index:
    """Every stated dependence, by what is depended on: read once, asked for many events."""

    by_thing: dict[int, list[Need]] = field(default_factory=lambda: defaultdict(list))

    def add(self, need: Need) -> None:
        """Take one more in."""
        self.by_thing[need.thing].append(need)

    def at_risk(self, struck: Struck) -> list[tuple[Need, str]]:
        """``(need, level)`` of everyone a source says depends on ``struck``, on who provides it,
        or on a kind it is of; each need once, at its closest level."""
        found: dict[int, tuple[Need, str]] = {}
        steps = (("product", (struck.id,)), ("maker", struck.makers), ("kind", struck.kinds))
        for level, ids in steps:
            for one in sorted(ids):
                for need in self.by_thing.get(one, ()):
                    found.setdefault(id(need), (need, level))
        return list(found.values())


def _current(
    conn: Connection,
    types: Iterable[str],
    *,
    from_ids: Optional[Iterable[int]] = None,
    to_ids: Optional[Iterable[int]] = None,
) -> list[Any]:
    """The relationships of these types that shown datasets state now; with ``from_ids`` or
    ``to_ids``, only those that leave or reach one of them."""
    k, s, d = claims, assertions, datasets
    where = [k.c.type.in_(list(types)), s.c.until_ordinal.is_(None), _shown(d)]
    for column, ids in ((k.c.from_id, from_ids), (k.c.to_id, to_ids)):
        if ids is not None:
            wanted = sorted(set(ids))
            if not wanted:
                return []
            where.append(column == func.any(wanted))
    return list(
        conn.execute(
            select(k.c.from_id, k.c.type, k.c.to_id, s.c.props)
            .select_from(
                s.join(k, k.c.claim_id == s.c.claim_id).join(d, d.c.dataset_pk == s.c.dataset_pk)
            )
            .where(*where)
            .order_by(k.c.claim_id, s.c.dataset_pk)
        )
    )


def _labels(conn: Connection, ids: Iterable[int]) -> dict[int, Any]:
    """Each entity as the first shown dataset states it now."""
    t, d, e = dataset_entities, datasets, entities
    rows = conn.execute(
        select(t.c.entity_id, e.c.natural_id, t.c.label, t.c.entity_type, t.c.props)
        .select_from(
            t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
        )
        .where(t.c.until_ordinal.is_(None), _shown(d), t.c.entity_id == func.any(sorted(set(ids))))
        .order_by(t.c.entity_id, t.c.dataset_pk)
    )
    out: dict[int, Any] = {}
    for row in rows:
        out.setdefault(int(row.entity_id), row)
    return out


def _index(conn: Connection) -> Index:
    out = Index()
    stated = [r for r in _current(conn, registry().of_core("depends_on")) if r.props.get("proof")]
    known = _labels(conn, (i for r in stated for i in (r.from_id, r.to_id)))
    for r in stated:
        who, thing = known.get(int(r.from_id)), known.get(int(r.to_id))
        if who is None or thing is None:
            continue
        words = tuple(p for p in r.props["proof"] if isinstance(p, dict) and p.get("quote"))
        impact = str(r.props.get("impact") or "")
        out.add(Need(who.label, who.natural_id, thing.label, int(r.to_id), words, impact))
    return out


def _struck(conn: Connection, ids: Iterable[int]) -> dict[int, Struck]:
    known, types = _labels(conn, ids), registry()
    makers: dict[int, set[int]] = defaultdict(set)
    kinds: dict[int, set[int]] = defaultdict(set)
    for r in _current(conn, types.of_core("provides"), to_ids=known):
        makers[int(r.to_id)].add(int(r.from_id))
    for r in _current(conn, types.of_core("kind_of"), from_ids=known):
        kinds[int(r.from_id)].add(int(r.to_id))
    return {
        pk: Struck(pk, row.label, frozenset(makers[pk]), frozenset(kinds[pk]))
        for pk, row in known.items()
    }


def _day(props: dict[str, Any], link: dict[str, Any]) -> str:
    """When the event became known, as its source gives it: a day, or only a month."""
    return str(
        link.get("known_on")
        or props.get("known_on")
        or props.get("listed_on")
        or props.get("last_seen")
        or ""
    )[:10]


def attacks(
    conn: Connection,
    *,
    viewer: Viewer,
    q: str = "",
    touching: bool = True,
    over: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Events, the latest first, with how many depend on what each bears on (``at_risk``) or only
    on its provider or its kind (``maybe``). With ``touching``, only those that somebody is stated
    to depend on; those that no longer matter, by what their source says, only with ``over``."""
    hits: dict[int, list[Any]] = defaultdict(list)
    events = _events()
    for r in _current(conn, _strikes()):
        hits[int(r.from_id)].append(r)
    known = _labels(conn, hits)
    struck = _struck(conn, {int(r.to_id) for rs in hits.values() for r in rs})
    index = _index(conn)
    risk = {pk: index.at_risk(s) for pk, s in struck.items()}
    wanted = " ".join(q.lower().split())
    today = datetime.now(timezone.utc).date().isoformat()
    out = []
    for pk, rows in hits.items():
        attack = known.get(pk)
        if attack is None or attack.entity_type not in events:
            continue
        until = str(attack.props.get("matters_until") or "")
        if until and until < today and not over:
            continue
        on = [struck[int(r.to_id)] for r in rows if int(r.to_id) in struck]
        # Each once, at the closest level: 0 the entity itself, 1 its provider or kind.
        best: dict[str, int] = {}
        for s in on:
            for need, level in risk[s.id]:
                rank = int(level != "product")
                best[need.who_id] = min(rank, best.get(need.who_id, rank))
        text = " ".join(
            [attack.label, str(attack.props.get("number") or ""), *(s.label for s in on)]
        )
        if (touching and not best) or wanted not in text.lower():
            continue
        out.append(
            {
                "id": attack.natural_id,
                "label": attack.label,
                "entity_type": attack.entity_type,
                "number": attack.props.get("number"),
                "known_on": max(_day(attack.props, r.props) for r in rows),
                "struck": sorted({s.label for s in on}),
                "at_risk": sum(rank == 0 for rank in best.values()),
                "maybe": sum(rank == 1 for rank in best.values()),
            }
        )
    out.sort(key=lambda a: a["label"])
    out.sort(key=lambda a: a["known_on"], reverse=True)
    start, size = max(offset, 0), min(max(limit, 1), MAX_LISTED)
    return {"total": len(out), "attacks": out[start : start + size]}


def attack(conn: Connection, natural_id: str, *, viewer: Viewer) -> dict[str, Any]:
    """One event: what it bears on, who is stated to depend on that and by which words, who is
    said to be behind it and what with, and what its sources say works against that."""
    pk = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    known = _statements(conn, [int(pk)]) if pk is not None else {}
    if pk is None or pk not in known or known[pk]["entity_type"] not in _events():
        raise NoSuchAttack(natural_id)
    me = known[pk]
    rows = _current(conn, _strikes(), from_ids=[int(pk)])
    struck = _struck(conn, {int(r.to_id) for r in rows})
    index = _index(conn)
    best: dict[tuple[str, int], dict[str, Any]] = {}
    for s in struck.values():
        for need, level in index.at_risk(s):
            row = {
                "who": need.who,
                "who_id": need.who_id,
                "named": need.name,
                "level": level,
                "struck": s.label,
                "words": list(need.words),
                "impact": need.impact,
            }
            held = best.get((need.who_id, need.thing))
            if held is None or LEVELS.index(level) < LEVELS.index(held["level"]):
                best[(need.who_id, need.thing)] = row
    return {
        "id": natural_id,
        "label": me["label"],
        "entity_type": me["entity_type"],
        "props": me["props"],
        "sources": me["sources"],
        "known_on": max((_day(me["props"], r.props) for r in rows), default=""),
        "struck": [
            {"label": struck[int(r.to_id)].label, "proof": r.props.get("proof") or []}
            for r in rows
            if int(r.to_id) in struck
        ],
        "at_risk": sorted(
            best.values(), key=lambda x: (LEVELS.index(x["level"]), x["who"].lower(), x["named"])
        ),
        **_how(conn, int(pk)),
    }


def _how(conn: Connection, pk: int) -> dict[str, Any]:
    """Who is said to be behind it, what with, and what works against most of that, by the
    relationships its sources state and whose types say so (``RelationshipType.core``). What it was
    done with comes by entity type, as the types are declared."""
    types = registry()
    by = {int(r.to_id) for r in _current(conn, types.of_core("attributed_to"), from_ids=[pk])}
    ways = {int(r.to_id) for r in _current(conn, types.of_core("uses"), from_ids=[pk])}
    against: dict[int, int] = defaultdict(int)
    for r in _current(conn, types.of_core("counters"), to_ids=ways):
        against[int(r.from_id)] += 1
    known = _labels(conn, [*by, *ways, *against])
    used: dict[str, set[str]] = defaultdict(set)
    for i in ways:
        if i in known and known[i].entity_type in types.entity_types:
            used[types.entity_types[known[i].entity_type].plural].add(known[i].label)
    measures = sorted(
        ((n, known[i].label) for i, n in against.items() if i in known), key=lambda m: (-m[0], m[1])
    )
    return {
        "by": sorted({known[i].label for i in by if i in known}),
        "used": [{"label": label, "names": sorted(names)} for label, names in sorted(used.items())],
        "measures": [{"label": label, "against": n} for n, label in measures[:6]],
    }
