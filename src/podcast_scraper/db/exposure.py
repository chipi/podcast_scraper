"""Who may be affected by an event: the core rule "exposure" of the ontology design, over what
shown datasets state now.

An event affects an entity, or a condition is one that an entity has (a relationship whose type
``bears_on``). Whoever a shown dataset says depends on that entity, with evidence, is potentially
affected. Each answer says how close that is, and carries the path it rests on, every step with
the datasets and releases that state it:

- ``dependent``: they depend on the entity itself;
- ``provider``: on who provides it, so it may be another of the provider's offerings;
- ``kind``: on the kind of thing it is, so it may be another provider's.

Three more answers are plain queries, not inferences: who a source says is behind it, what its
sources say counters the ways it was done, and where it is documented.

Only stored relationships are read: no name in a text is matched, and nothing is guessed. Entities
that are one (``entity_same``) are read as one. Nothing here says that anybody was attacked.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional

from sqlalchemy import and_, func, select
from sqlalchemy.engine import Connection

from podcast_scraper.db import knowledge
from podcast_scraper.db.knowledge import _shown
from podcast_scraper.db.schema import (
    assertions,
    claims,
    dataset_entities,
    dataset_releases,
    datasets,
    entities,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_types import registry

LEVELS = ("dependent", "provider", "kind")
MAX_LISTED = 200
#: The most documents an event's page names; the count says how many there are.
MAX_DOCUMENTED = 10
#: The most items that name an entity of the page which the page lists.
MAX_MENTIONS = 10


def _events() -> frozenset[str]:
    """The entity types that happen and can hurt, by what the modules declare."""
    return frozenset(n for n, t in registry().entity_types.items() if t.harmful)


def _strikes() -> tuple[str, ...]:
    """The relationships from an event to what it bears on."""
    return tuple(sorted(n for n, t in registry().relationship_types.items() if t.bears_on))


class NoSuchAttack(Exception):
    """No shown dataset states the entity, or it is not an event."""


@dataclass(frozen=True)
class Stated:
    """One relationship as shown datasets state it now. Its ends are the entities they are read
    as, so what two catalogues state of one entity is one relationship with both as sources."""

    from_id: int
    type: str
    to_id: int
    props: Mapping[str, Any]
    sources: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Struck:
    """An entity that an event bears on, with who provides it and what kinds it is of, each by
    the relationship that says so."""

    id: int
    label: str
    makers: Mapping[int, Stated] = field(default_factory=dict)
    kinds: Mapping[int, Stated] = field(default_factory=dict)


@dataclass(frozen=True)
class Need:
    """A source's statement that somebody depends on an entity, with its evidence."""

    who: str
    who_id: str
    name: str
    thing: int
    words: tuple[dict[str, Any], ...]
    said: Stated
    impact: str = ""


@dataclass
class Index:
    """Every stated dependence, by what is depended on: read once, asked for many events."""

    by_thing: dict[int, list[Need]] = field(default_factory=lambda: defaultdict(list))

    def add(self, need: Need) -> None:
        """Take one more in."""
        self.by_thing[need.thing].append(need)

    def at_risk(self, struck: Struck) -> list[tuple[Need, str, Optional[Stated]]]:
        """``(need, level, through)`` of everyone a source says depends on ``struck``, on who
        provides it, or on a kind it is of; each need once, at its closest level. ``through`` is
        the relationship that leads from what they named to ``struck``; None when they named it."""
        found: dict[int, tuple[Need, str, Optional[Stated]]] = {}
        steps: tuple[tuple[str, Mapping[int, Optional[Stated]]], ...] = (
            ("dependent", {struck.id: None}),
            ("provider", struck.makers),
            ("kind", struck.kinds),
        )
        for level, ids in steps:
            for one in sorted(ids):
                for need in self.by_thing.get(one, ()):
                    found.setdefault(id(need), (need, level, ids[one]))
        return list(found.values())


def _add(props: dict[str, Any], more: Mapping[str, Any]) -> None:
    """Take what another dataset says of the same relationship into ``props``: a list, such as
    the words it rests on, grows by what is new; of anything else the first that says it stands."""
    for key, value in more.items():
        held = props.get(key)
        if isinstance(value, list) and isinstance(held, list):
            held += [v for v in value if v not in held]
        elif held in (None, "", []):
            props[key] = list(value) if isinstance(value, list) else value


def _both(held: Optional[Stated], said: Stated) -> Stated:
    """``said`` with the sources of ``held``, which is another relationship between the same two
    entities that is read to the same end, such as two ways of saying who provides it."""
    if held is None:
        return said
    sources = [*held.sources, *(s for s in said.sources if s not in held.sources)]
    return replace(held, sources=tuple(sources))


class _Read:
    """What shown datasets state now, with joined entities read as one."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self.wholes = knowledge.joined(conn)

    def head(self, entity_id: int) -> int:
        """The entity that ``entity_id`` is read as."""
        return self.wholes.get(entity_id, (entity_id,))[0]

    def members(self, ids: Iterable[int]) -> list[int]:
        """``ids`` with every entity that is one with any of them."""
        return sorted({m for i in ids for m in self.wholes.get(i, (i,))})

    def current(
        self,
        types: Iterable[str],
        *,
        from_ids: Optional[Iterable[int]] = None,
        to_ids: Optional[Iterable[int]] = None,
    ) -> list[Stated]:
        """The relationships of these types that shown datasets state now; with ``from_ids`` or
        ``to_ids``, only those that leave or reach one of them or what it is one with."""
        k, s, d, r = claims, assertions, datasets, dataset_releases
        where = [k.c.type.in_(list(types)), s.c.until_ordinal.is_(None), _shown(d)]
        for column, ids in ((k.c.from_id, from_ids), (k.c.to_id, to_ids)):
            if ids is not None:
                wanted = self.members(ids)
                if not wanted:
                    return []
                where.append(column == func.any(wanted))
        rows = self.conn.execute(
            select(
                k.c.from_id, k.c.type, k.c.to_id, s.c.props, d.c.title, r.c.version, r.c.released_at
            )
            .select_from(
                s.join(k, k.c.claim_id == s.c.claim_id)
                .join(d, d.c.dataset_pk == s.c.dataset_pk)
                .join(r, and_(r.c.dataset_pk == d.c.dataset_pk, r.c.state == "current"))
            )
            .where(*where)
            .order_by(k.c.claim_id, s.c.dataset_pk)
        )
        found: dict[tuple[int, str, int], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
        for row in rows:
            key = (self.head(int(row.from_id)), str(row.type), self.head(int(row.to_id)))
            if key[0] == key[2]:
                continue
            source = {
                "dataset": row.title,
                "version": row.version,
                "released_at": row.released_at.date().isoformat() if row.released_at else None,
            }
            props, sources = found.setdefault(key, ({}, []))
            _add(props, row.props or {})
            if source not in sources:
                sources.append(source)
        return [Stated(a, t, b, props, tuple(src)) for (a, t, b), (props, src) in found.items()]

    def of_types(self, types: Iterable[str]) -> set[int]:
        """The entities of these types that shown datasets state now, each as the one it is
        read as."""
        t, d = dataset_entities, datasets
        rows = self.conn.execute(
            select(t.c.entity_id)
            .distinct()
            .join(d, d.c.dataset_pk == t.c.dataset_pk)
            .where(t.c.until_ordinal.is_(None), _shown(d), t.c.entity_type.in_(sorted(types)))
        ).scalars()
        return {self.head(int(i)) for i in rows}

    def labels(self, ids: Iterable[int]) -> dict[int, Any]:
        """Each entity as the first shown dataset states it now."""
        t, d, e = dataset_entities, datasets, entities
        rows = self.conn.execute(
            select(t.c.entity_id, e.c.natural_id, t.c.label, t.c.entity_type, t.c.props)
            .select_from(
                t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
            )
            .where(
                t.c.until_ordinal.is_(None), _shown(d), t.c.entity_id == func.any(sorted(set(ids)))
            )
            .order_by(t.c.entity_id, t.c.dataset_pk)
        )
        out: dict[int, Any] = {}
        for row in rows:
            out.setdefault(int(row.entity_id), row)
        return out


def _index(read: _Read) -> Index:
    out = Index()
    stated = [r for r in read.current(registry().of_core("depends_on")) if r.props.get("proof")]
    known = read.labels(i for r in stated for i in (r.from_id, r.to_id))
    for r in stated:
        who, thing = known.get(r.from_id), known.get(r.to_id)
        if who is None or thing is None:
            continue
        words = tuple(p for p in r.props["proof"] if isinstance(p, dict) and p.get("quote"))
        impact = str(r.props.get("impact") or "")
        out.add(Need(who.label, who.natural_id, thing.label, r.to_id, words, r, impact))
    return out


def _struck(read: _Read, ids: Iterable[int]) -> dict[int, Struck]:
    known, types = read.labels(ids), registry()
    makers: dict[int, dict[int, Stated]] = defaultdict(dict)
    kinds: dict[int, dict[int, Stated]] = defaultdict(dict)
    for r in read.current(types.of_core("provides"), to_ids=known):
        makers[r.to_id][r.from_id] = _both(makers[r.to_id].get(r.from_id), r)
    for r in read.current(types.of_core("kind_of"), from_ids=known):
        kinds[r.from_id][r.to_id] = _both(kinds[r.from_id].get(r.to_id), r)
    return {pk: Struck(pk, row.label, makers[pk], kinds[pk]) for pk, row in known.items()}


#: The days a source gives of an event, the one to go by first, each with what it is a day of.
_DAYS = (
    ("known_on", "known since"),
    ("listed_on", "listed on"),
    ("last_seen", "last seen"),
)


def _when(props: Mapping[str, Any], links: Iterable[Mapping[str, Any]] = ()) -> tuple[str, str]:
    """The event's day as its source gives it, a day or only a month, and what it is the day of:
    when it became known, when it was listed, or when it was last seen. The latest, when the
    relationships to what it bears on give several."""
    found = [str(link.get("known_on"))[:10] for link in links if link.get("known_on")]
    if found:
        return max(found), "known since"
    for key, words in _DAYS:
        if props.get(key):
            return str(props[key])[:10], words
    return "", ""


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
    read = _Read(conn)
    hits: dict[int, list[Stated]] = defaultdict(list)
    events = _events()
    for r in read.current(_strikes()):
        hits[r.from_id].append(r)
    if not touching:
        # An event of which no source says what it bears on is still an event: a campaign has
        # who is behind it and how it was done.
        for pk in read.of_types(events):
            hits.setdefault(pk, [])
    known = read.labels(hits)
    struck = _struck(read, {r.to_id for rs in hits.values() for r in rs})
    index = _index(read)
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
        on = [struck[r.to_id] for r in rows if r.to_id in struck]
        # Each once, at the closest level: 0 the entity itself, 1 its provider or kind.
        best: dict[str, int] = {}
        for s in on:
            for need, level, _through in risk[s.id]:
                rank = int(level != "dependent")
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
                "known_on": _when(attack.props, (r.props for r in rows))[0],
                "struck": sorted({s.label for s in on}),
                "at_risk": sum(rank == 0 for rank in best.values()),
                "maybe": sum(rank == 1 for rank in best.values()),
            }
        )
    out.sort(key=lambda a: a["label"])
    out.sort(key=lambda a: a["known_on"], reverse=True)
    start, size = max(offset, 0), min(max(limit, 1), MAX_LISTED)
    return {"total": len(out), "attacks": out[start : start + size]}


def _step(said: Stated, names: Mapping[int, str]) -> dict[str, Any]:
    """One step of a path: a relationship in its type's words, with who states it."""
    kind = registry().relationship_types.get(said.type)
    return {
        "from": names.get(said.from_id, ""),
        "type": said.type,
        "relationship": kind.label if kind else said.type,
        "to": names.get(said.to_id, ""),
        "sources": list(said.sources),
    }


def attack(conn: Connection, natural_id: str, *, viewer: Viewer) -> dict[str, Any]:
    """One event: what it bears on, who is stated to depend on that and by which path, who is
    said to be behind it and what with, what its sources say works against that, and where it is
    documented. Asked by the id of an entity that is one with another, it answers as that one."""
    read = _Read(conn)
    pk = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    head = read.head(int(pk)) if pk is not None else None
    known = knowledge.nodes(conn, [head]) if head is not None else {}
    if head is None or head not in known or known[head]["entity_type"] not in _events():
        raise NoSuchAttack(natural_id)
    me, types = known[head], registry()
    rows = read.current(_strikes(), from_ids=[head])
    struck = _struck(read, {r.to_id for r in rows})
    index = _index(read)
    on = read.labels(struck)
    through = read.labels(i for s in struck.values() for i in (*s.makers, *s.kinds))
    names = {head: me["label"], **{i: row.label for i, row in {**on, **through}.items()}}
    hit: dict[int, Stated] = {}
    for r in rows:
        hit[r.to_id] = _both(hit.get(r.to_id), r)
    best: dict[tuple[str, int], dict[str, Any]] = {}
    for s in struck.values():
        for need, level, via in index.at_risk(s):
            mine = {**names, need.said.from_id: need.who, need.said.to_id: need.name}
            path = [_step(step, mine) for step in (need.said, via, hit[s.id]) if step is not None]
            row = {
                "who": need.who,
                "who_id": need.who_id,
                "named": need.name,
                "level": level,
                "struck": s.label,
                "words": list(need.words),
                "impact": need.impact,
                "path": path,
            }
            held = best.get((need.who_id, need.thing))
            if held is None or LEVELS.index(level) < LEVELS.index(held["level"]):
                best[(need.who_id, need.thing)] = row
    core = types.entity_types[me["entity_type"]].core
    day, day_of = _when(me["props"], (r.props for r in rows))
    how, behind = _how(read, head)
    return {
        "id": me["id"],
        "label": me["label"],
        "entity_type": me["entity_type"],
        "core": core,
        "props": me["props"],
        "sources": me["sources"],
        "same": me.get("same", []),
        "known_on": day,
        "known_as": day_of,
        "struck": [
            {
                "id": on[r.to_id].natural_id,
                "label": struck[r.to_id].label,
                "entity_type": on[r.to_id].entity_type,
                "relationship": _step(r, names)["relationship"],
                "sources": list(r.sources),
                "proof": r.props.get("proof") or [],
            }
            for r in rows
            if r.to_id in struck
        ],
        "at_risk": sorted(
            best.values(), key=lambda x: (LEVELS.index(x["level"]), x["who"].lower(), x["named"])
        ),
        **how,
        "mentioned": _mentioned(
            conn, {head: me["label"], **{i: on[i].label for i in on}, **behind}, viewer
        ),
    }


def _mentioned(conn: Connection, on_page: Mapping[int, str], viewer: Viewer) -> dict[str, Any]:
    """The served items whose text names an entity of the page, the newest first. By the name
    alone: a text's entity and a catalogue's are not joined, so each row says whose name it is.
    What the viewer may not be served is not there."""
    from podcast_scraper.db import intents

    found: dict[int, dict[str, Any]] = {}
    for head, written in knowledge.named_in_texts(conn, sorted(on_page)).items():
        for natural_id in written:
            items = intents.entity_items(conn, natural_id, limit=MAX_MENTIONS + 1, viewer=viewer)
            for item in items:
                row = found.setdefault(
                    int(item["item_id"]),
                    {
                        "slug": item["slug"],
                        "title": item["title"],
                        "content_type": item["content_type"],
                        "published": (
                            item["published_at"].date().isoformat() if item["published_at"] else ""
                        ),
                        "names": [],
                    },
                )
                if on_page[head] not in row["names"]:
                    row["names"].append(on_page[head])
    rows = sorted(found.values(), key=lambda r: (r["published"], r["title"] or ""), reverse=True)
    for row in rows:
        row["names"].sort()
    return {"count": len(rows), "items": rows[:MAX_MENTIONS], "more": len(rows) > MAX_MENTIONS}


def _how(read: _Read, pk: int) -> tuple[dict[str, Any], dict[int, str]]:
    """Three plain queries over what its sources state, by the core parent of each relationship
    type: who is said to be behind it; what it was done with, by entity type, and what works
    against most of that; and the documents that are about it, the newest first. With them,
    those said to be behind it by id, for what else the page reads of them."""
    types = registry()
    by: dict[int, Stated] = {}
    for r in read.current(types.of_core("attributed_to"), from_ids=[pk]):
        by[r.to_id] = _both(by.get(r.to_id), r)
    ways = {r.to_id for r in read.current(types.of_core("uses"), from_ids=[pk])}
    against: dict[int, list[Stated]] = defaultdict(list)
    for r in read.current(types.of_core("counters"), to_ids=ways):
        against[r.from_id].append(r)
    about: dict[int, Stated] = {}
    for r in read.current(types.of_core("about"), to_ids=[pk]):
        about[r.from_id] = _both(about.get(r.from_id), r)
    known = read.labels([*by, *ways, *against, *about])
    used: dict[str, set[str]] = defaultdict(set)
    for i in ways:
        if i in known and known[i].entity_type in types.entity_types:
            used[types.entity_types[known[i].entity_type].plural].add(known[i].label)
    measures = sorted(
        ((len(rs), known[i], rs) for i, rs in against.items() if i in known),
        key=lambda m: (-m[0], m[1].label),
    )
    documents = sorted(
        ((known[i], r) for i, r in about.items() if i in known),
        key=lambda d: (str(d[0].props.get("published") or ""), d[0].label),
        reverse=True,
    )

    def sources(stated: Iterable[Stated]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for one in stated:
            out += [source for source in one.sources if source not in out]
        return out

    answers = {
        "by": sorted({known[i].label for i in by if i in known}),
        "behind": sorted(
            (
                {
                    "id": known[i].natural_id,
                    "label": known[i].label,
                    "entity_type": known[i].entity_type,
                    "sources": list(r.sources),
                }
                for i, r in by.items()
                if i in known
            ),
            key=lambda b: b["label"],
        ),
        "used": [{"label": label, "names": sorted(names)} for label, names in sorted(used.items())],
        "ways": len(ways),
        "measures": [
            {
                "id": row.natural_id,
                "label": row.label,
                "against": n,
                "sources": sources(rs),
            }
            for n, row, rs in measures[:6]
        ],
        "documented": {
            "count": len(documents),
            "documents": [
                {
                    "id": row.natural_id,
                    "label": row.label,
                    "entity_type": row.entity_type,
                    "published": str(row.props.get("published") or "")[:10],
                    "url": row.props.get("url"),
                    "sources": list(r.sources),
                }
                for row, r in documents[:MAX_DOCUMENTED]
            ],
        },
    }
    return answers, {i: known[i].label for i in by if i in known}
