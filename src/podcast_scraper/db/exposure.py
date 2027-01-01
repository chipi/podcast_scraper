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
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional

from sqlalchemy import and_, func, select
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_settings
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

#: The rule this module works out, by its name in the ontology.
RULE = "exposure"


def _rule() -> Any:
    """The rule as the ontology declares it: its levels, the most direct first, and the core
    relationship each follows."""
    found = registry().rules.get(RULE)
    if found is None:
        raise RuntimeError(f"the ontology declares no rule {RULE!r}: its core module is not whole")
    return found


def levels() -> tuple[str, ...]:
    """The levels of the rule, the most direct first."""
    return tuple(level.name for level in _rule().levels)


def max_listed() -> int:
    """The most events one page of the list holds (the setting ``exposure.max_listed``)."""
    return int(knowledge_settings.value("exposure.max_listed"))


def max_documented() -> int:
    """The most documents an event's page names; the count says how many there are."""
    return int(knowledge_settings.value("exposure.max_documented"))


def max_mentions() -> int:
    """The most items that name an entity of the page which the page lists."""
    return int(knowledge_settings.value("exposure.max_mentions"))


def _events() -> frozenset[str]:
    """The entity types that happen and can hurt, by what the modules declare."""
    return frozenset(n for n, t in registry().entity_types.items() if t.harmful)


def _strikes() -> tuple[str, ...]:
    """The relationships from an event to what it bears on."""
    return tuple(sorted(n for n, t in registry().relationship_types.items() if t.bears_on))


class NoSuchAttack(Exception):
    """No shown dataset states the entity, or it is not an event."""


class BadDay(ValueError):
    """A day to read the catalogues as of that cannot be one."""


def _checked(as_of: Optional[date]) -> Optional[date]:
    """``as_of``, refused when it has not come: nothing stood on it yet, and what is current is
    asked for with no day at all."""
    if as_of is not None and as_of > datetime.now(timezone.utc).date():
        raise BadDay(f"{as_of.isoformat()} is a day that has not come")
    return as_of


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
        reached: Mapping[str, Mapping[int, Optional[Stated]]] = {
            "dependent": {struck.id: None},
            "provider": struck.makers,
            "kind": struck.kinds,
        }
        # The closest level is the one the rule lists first.
        for level in levels():
            ids = reached[level]
            for one in sorted(ids):
                for need in self.by_thing.get(one, ()):
                    found.setdefault(id(need), (need, level, ids[one]))
        return list(found.values())


def _add(props: dict[str, Any], more: Mapping[str, Any]) -> None:
    """Take what another dataset says of the same relationship into ``props``: a list, such as
    the words it rests on, grows by what is new; of the day it became known the later stands; of
    anything else the first that says it."""
    for key, value in more.items():
        held = props.get(key)
        if isinstance(value, list) and isinstance(held, list):
            held += [v for v in value if v not in held]
        elif key == "known_on" and held and value:
            # Of two days on which it became known, the later is when the last source knew it.
            props[key] = max(str(held), str(value))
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

    def __init__(self, conn: Connection, as_of: Optional[date] = None) -> None:
        self.conn = conn
        #: The day whose releases are read; None for the current ones. Which entities are one is
        #: stored only as it is now, and is read so for any day.
        self.as_of = as_of
        self.wholes = knowledge.joined(conn)
        if as_of is not None:
            self.wholes = self._as_they_stood(self.wholes)

    def _as_they_stood(self, wholes: Mapping[int, tuple[int, ...]]) -> dict[int, tuple[int, ...]]:
        """The sets of entities that are one, each read as its first member that a shown dataset
        stated on the day: the one it is read as today may be of a later release, and what the
        others stated then is not lost for that."""
        t, d = dataset_entities, datasets
        rows = self.conn.execute(
            select(t.c.entity_id)
            .distinct()
            .join(d, d.c.dataset_pk == t.c.dataset_pk)
            .where(
                knowledge.held_on(t, self.as_of),
                _shown(d),
                t.c.entity_id == func.any(sorted(wholes)),
            )
        ).scalars()
        then = {int(i) for i in rows}
        out: dict[int, tuple[int, ...]] = {}
        for whole in set(wholes.values()):
            ordered = (*(m for m in whole if m in then), *(m for m in whole if m not in then))
            out.update({m: ordered for m in whole})
        return out

    def _release(self, d: Any, r: Any) -> Any:
        """The join of a dataset to the release that is read."""
        if self.as_of is None:
            return and_(r.c.dataset_pk == d.c.dataset_pk, r.c.state == "current")
        at = knowledge.release_on(d.c.dataset_pk, self.as_of)
        return and_(r.c.dataset_pk == d.c.dataset_pk, r.c.ordinal == at)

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
        where = [k.c.type.in_(list(types)), knowledge.held_on(s, self.as_of), _shown(d)]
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
                .join(r, self._release(d, r))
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
            _add(props, _spoken(row.props or {}))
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
            .where(knowledge.held_on(t, self.as_of), _shown(d), t.c.entity_type.in_(sorted(types)))
        ).scalars()
        return {self.head(int(i)) for i in rows}

    def node(self, head: int) -> Optional[dict[str, Any]]:
        """The entity with what every shown dataset says of it and of those it is one with: now,
        or as its datasets stated it in the releases of the day that is read."""
        if self.as_of is None:
            return knowledge.nodes(self.conn, [head]).get(head)
        t, d, r, e = dataset_entities, datasets, dataset_releases, entities
        rows = self.conn.execute(
            select(
                e.c.natural_id,
                t.c.entity_id,
                t.c.entity_type,
                t.c.label,
                t.c.props,
                d.c.title,
                d.c.landing_url,
                d.c.licence,
                d.c.licence_url,
                d.c.credit_text,
                r.c.version,
                r.c.released_at,
            )
            .select_from(
                t.join(d, d.c.dataset_pk == t.c.dataset_pk)
                .join(r, self._release(d, r))
                .join(e, e.c.entity_id == t.c.entity_id)
            )
            .where(
                knowledge.held_on(t, self.as_of),
                _shown(d),
                t.c.entity_id == func.any(self.members([head])),
            )
            # The one it is read as first, then the others, each dataset in the order loaded.
            .order_by(t.c.entity_id != head, t.c.entity_id, d.c.dataset_pk)
        ).all()
        if not rows or int(rows[0].entity_id) != head:
            return None
        others: dict[str, dict[str, Any]] = {}
        for row in rows:
            if int(row.entity_id) != head:
                one = others.setdefault(
                    row.natural_id,
                    {
                        "id": row.natural_id,
                        "label": row.label,
                        "entity_type": row.entity_type,
                        "props": dict(row.props or {}),
                        "datasets": [],
                        # Why they are one is stored as it is now, and is not told for a past day.
                        "why": [],
                    },
                )
                one["datasets"].append(row.title)
        return {
            "id": rows[0].natural_id,
            "entity_type": rows[0].entity_type,
            "label": rows[0].label,
            "props": dict(rows[0].props or {}),
            "same": list(others.values()),
            "sources": [
                {
                    "origin": "reference",
                    "dataset": row.title,
                    "url": row.landing_url,
                    "version": row.version,
                    "released_at": row.released_at.date().isoformat() if row.released_at else None,
                    "licence": row.licence,
                    "licence_url": row.licence_url,
                    "credit": row.credit_text,
                }
                for row in rows
            ],
        }

    def labels(self, ids: Iterable[int]) -> dict[int, Any]:
        """Each entity as the first shown dataset states it now."""
        t, d, e = dataset_entities, datasets, entities
        rows = self.conn.execute(
            select(t.c.entity_id, e.c.natural_id, t.c.label, t.c.entity_type, t.c.props)
            .select_from(
                t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
            )
            .where(
                knowledge.held_on(t, self.as_of),
                _shown(d),
                t.c.entity_id == func.any(sorted(set(ids))),
            )
            .order_by(t.c.entity_id, t.c.dataset_pk)
        )
        out: dict[int, Any] = {}
        for row in rows:
            out.setdefault(int(row.entity_id), row)
        return out


def _index(read: _Read) -> Index:
    out = Index()
    followed = registry().of_core(_rule().core_of("dependent"))
    stated = [r for r in read.current(followed) if r.props.get("proof")]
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
    for r in read.current(types.of_core(_rule().core_of("provider")), to_ids=known):
        makers[r.to_id][r.from_id] = _both(makers[r.to_id].get(r.from_id), r)
    for r in read.current(types.of_core(_rule().core_of("kind")), from_ids=known):
        kinds[r.from_id][r.to_id] = _both(kinds[r.from_id].get(r.to_id), r)
    return {pk: Struck(pk, row.label, makers[pk], kinds[pk]) for pk, row in known.items()}


#: The days a source gives of an event, the one to go by first, each with what it is a day of.
def _when(
    entity_type: str, props: Mapping[str, Any], links: Iterable[Mapping[str, Any]] = ()
) -> tuple[str, str]:
    """The event's day as its source gives it, a day or only a month, and what it is the day of,
    in the words of the property that gives it: when it became known, when it was listed, or
    when it was last seen. Which properties date an event of a type is declared with the type
    (``role: event_day``): the core's first, then the type's own. The latest, when the
    relationships to what it bears on give several."""
    found = [str(link.get("known_on"))[:10] for link in links if link.get("known_on")]
    if found:
        return max(found), "known since"
    for dated in registry().event_days(entity_type):
        if props.get(dated.name):
            return str(props[dated.name])[:10], dated.label.lower()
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
    as_of: Optional[date] = None,
) -> dict[str, Any]:
    """Events, the latest first, with how many depend on what each bears on (``at_risk``) or only
    on its provider or its kind (``maybe``). With ``touching``, only those that somebody is stated
    to depend on; those that no longer matter, by what their source says, only with ``over``.
    With ``as_of``, as the datasets stated it in their releases of that day."""
    read = _Read(conn, _checked(as_of))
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
    today = (as_of or datetime.now(timezone.utc).date()).isoformat()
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
            for need, _level, _through in risk[s.id]:
                rank = int(_through is not None)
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
                "known_on": _when(attack.entity_type, attack.props, (r.props for r in rows))[0],
                "struck": sorted({s.label for s in on}),
                "at_risk": sum(rank == 0 for rank in best.values()),
                "maybe": sum(rank == 1 for rank in best.values()),
            }
        )
    out.sort(key=lambda a: a["label"])
    out.sort(key=lambda a: a["known_on"], reverse=True)
    start, size = max(offset, 0), min(max(limit, 1), max_listed())
    return {"total": len(out), "attacks": out[start : start + size]}


def events_stated_of(
    conn: Connection, natural_ids: Iterable[str]
) -> dict[str, list[dict[str, Any]]]:
    """For each of the entities ``natural_ids``: every event that a shown dataset states now in
    a relationship to it, whatever the relationship, in the relationship's own words and with who
    states it. A campaign that "targets" a vulnerability is one. Nothing is concluded from it:
    that the campaign affects whoever has the vulnerability is not stated, and is not said."""
    read = _Read(conn)
    asked = sorted(set(natural_ids))
    if not asked:
        return {}
    rows = conn.execute(
        select(entities.c.natural_id, entities.c.entity_id).where(entities.c.natural_id.in_(asked))
    ).all()
    head_of = {str(r.natural_id): read.head(int(r.entity_id)) for r in rows}
    types = registry()
    stated = read.current(types.relationship_types, to_ids=sorted(set(head_of.values())))
    known = read.labels({s.from_id for s in stated})
    happening = {name for name, kind in types.entity_types.items() if kind.core == "event"}
    found: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for said in stated:
        what = known.get(said.from_id)
        if what is None or what.entity_type not in happening:
            continue
        day, _ = _when(what.entity_type, what.props, [said.props])
        kind = types.relationship_types.get(said.type)
        found[said.to_id].append(
            {
                "id": what.natural_id,
                "label": what.label,
                "entity_type": what.entity_type,
                "number": what.props.get("number"),
                "known_on": day,
                "relationship": kind.label if kind else said.type,
                "sources": list(said.sources),
            }
        )
    return {natural_id: found.get(head, []) for natural_id, head in head_of.items()}


def _point(props: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    """The point an event's source gives for it, as latitude and longitude. Sources keep it the
    way maps do, longitude first."""
    where = props.get("where")
    if not isinstance(where, (list, tuple)) or len(where) != 2:
        return None
    try:
        lon, lat = float(where[0]), float(where[1])
    except (TypeError, ValueError):
        return None
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


def states_countries(conn: Connection) -> bool:
    """Whether a shown dataset states anything of a country."""
    return bool(_Read(conn).of_types({"country"}))


def events_at_a_point(conn: Connection) -> list[dict[str, Any]]:
    """Every event of a shown dataset whose source gives the point where it happened, with that
    point and who states the event. For whoever holds places of its own: the source says where
    the event was, and not how far it reached."""
    read = _Read(conn)
    heads = read.of_types(_events())
    known = read.labels(heads)
    at = {pk: _point(what.props) for pk, what in known.items()}
    stated = knowledge.nodes(conn, [pk for pk, where in at.items() if where is not None])
    out = []
    for pk, node in stated.items():
        what = known[pk]
        day, day_of = _when(what.entity_type, what.props, [])
        out.append(
            {
                "id": what.natural_id,
                "label": what.label,
                "entity_type": what.entity_type,
                "number": what.props.get("number"),
                "known_on": day,
                "known_as": day_of,
                "action": what.props.get("action") or "",
                "url": what.props.get("url"),
                "where": at[pk],
                "matters_until": str(what.props.get("matters_until") or ""),
                "sources": [
                    {k: s.get(k) for k in ("dataset", "version", "released_at")}
                    for s in node["sources"]
                ],
            }
        )
    return sorted(out, key=lambda e: (e["known_on"], e["label"]), reverse=True)


def _spoken(props: Mapping[str, Any]) -> Mapping[str, Any]:
    """What one dataset says of a relationship, with nothing that only has a meaning beside the
    rest of it: the ranges of a statement point at names by their place in the statement's own
    list, so the names are put on the ranges before two datasets' words are read as one."""
    if "versions" not in props:
        return props
    return {**{k: v for k, v in props.items() if k != "only_with"}, "versions": _ranges(props)}


def _ranges(props: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The ranges a statement gives, each with the names it is stated only together with: a
    statement keeps those names once, and a range points at them."""
    together = props.get("only_with") or []
    out = []
    for stated in props.get("versions") or []:
        one = {k: v for k, v in stated.items() if k != "with"}
        at = stated.get("with")
        if isinstance(at, int) and 0 <= at < len(together):
            one["only_with"] = list(together[at])
        out.append(one)
    return out


def bearing_on(conn: Connection, natural_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """For each of the entities ``natural_ids``: every event and condition that a shown dataset
    states now as bearing on it, with what the relationship says (affected versions among it), the
    event's own day and what its sources say to do, and the datasets and releases that state it.
    Entities that are one are read as one. For whoever holds entities of its own interest and asks
    what concerns them: nothing here says that anybody was affected."""
    read = _Read(conn)
    asked = sorted(set(natural_ids))
    if not asked:
        return {}
    rows = conn.execute(
        select(entities.c.natural_id, entities.c.entity_id).where(entities.c.natural_id.in_(asked))
    ).all()
    head_of = {str(r.natural_id): read.head(int(r.entity_id)) for r in rows}
    stated = read.current(_strikes(), to_ids=sorted(set(head_of.values())))
    known = read.labels({*(s.from_id for s in stated), *head_of.values()})
    events, types = _events(), registry()
    found: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for said in stated:
        what, on = known.get(said.from_id), known.get(said.to_id)
        if what is None or on is None or what.entity_type not in events:
            continue
        day, day_of = _when(what.entity_type, what.props, [said.props])
        kind = types.relationship_types.get(said.type)
        found[said.to_id].append(
            {
                "id": what.natural_id,
                "label": what.label,
                "entity_type": what.entity_type,
                "number": what.props.get("number"),
                "known_on": day,
                "known_as": day_of,
                "action": what.props.get("action") or "",
                "url": what.props.get("url"),
                "on": on.label,
                "relationship": kind.label if kind else said.type,
                "versions": list(said.props.get("versions") or []),
                "truncated": bool(said.props.get("truncated")),
                # The versions a source names one by one as affected.
                "listed": [str(v) for v in said.props.get("listed") or ()],
                # Of an event: where its source says it was, and until when it matters.
                "where": _point(what.props),
                "matters_until": str(what.props.get("matters_until") or ""),
                "sources": list(said.sources),
            }
        )
    for hits in found.values():
        hits.sort(key=lambda h: (h["known_on"], h["label"]), reverse=True)
    return {natural_id: found.get(head, []) for natural_id, head in head_of.items()}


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


#: The most entities one group of :func:`_also_stated` lists; the others are counted.
ALSO_STATED = 50


def _also_stated(read: _Read, head: int) -> list[dict[str, Any]]:
    """What else shown datasets state of the event: every relationship that leaves or reaches it
    and that no part of its page reads, by type and direction, in the type's own words.

    The page's other parts read relationships by the core relationship they extend (what the
    event bears on, who is behind it, what it was done with, what is about it). A module may
    declare a type that extends none of them, such as "exploits": it is shown here, with its
    properties and its sources, so that no page needs to know a module's types by name."""
    types = registry()
    read_out = {*_strikes(), *types.of_core("attributed_to"), *types.of_core("uses")}
    read_in = set(types.of_core("about"))
    # Each relationship with its other end. One that reads the same both ways ("is related
    # to") is one part, whichever way its source states it.
    found: dict[tuple[str, str], dict[int, Stated]] = defaultdict(dict)
    for way, ends, left_to_others in (
        ("out", {"from_ids": [head]}, read_out),
        ("in", {"to_ids": [head]}, read_in),
    ):
        wanted = sorted(set(types.relationship_types) - left_to_others)
        for said in read.current(wanted, **ends) if wanted else ():
            kind = types.relationship_types[said.type]
            other = said.to_id if way == "out" else said.from_id
            told = "both" if kind.label == kind.inverse_label else way
            held = found[(said.type, told)].get(other)
            if held is not None:
                # Stated both ways: one relationship, with what either says of it.
                props = dict(held.props)
                _add(props, said.props)
                said = replace(_both(held, said), props=props)
            found[(said.type, told)][other] = said
    known = read.labels(i for rows in found.values() for i in rows)
    out = []
    for (name, way), rows in sorted(found.items()):
        kind = types.relationship_types[name]
        others = sorted(
            ((known[i], s) for i, s in rows.items() if i in known),
            key=lambda pair: (pair[0].label.lower(), pair[0].natural_id),
        )
        if not others:
            continue
        out.append(
            {
                "type": name,
                "way": way,
                "label": kind.inverse_label if way == "in" else kind.label,
                "count": len(others),
                "entities": [
                    {
                        "id": other.natural_id,
                        "label": other.label,
                        "entity_type": other.entity_type,
                        "props": dict(said.props),
                        "sources": list(said.sources),
                    }
                    for other, said in others[:ALSO_STATED]
                ],
            }
        )
    return out


def _derived(read: _Read, head: int, label: str) -> tuple[Any, Any, Any, Any, dict[int, str], Any]:
    """What the rule derives for the event ``head``: what it bears on, and who is stated to
    depend on that, on who provides it or on a kind it is of, each at the closest level and with
    its path, the closest first. With them what the page of an event reads beside: the
    relationships to what is struck, those struck, their labels and those of what stands
    between, and the names the paths are told with."""
    rows = read.current(_strikes(), from_ids=[head])
    struck = _struck(read, {r.to_id for r in rows})
    index = _index(read)
    on = read.labels(struck)
    through = read.labels(i for s in struck.values() for i in (*s.makers, *s.kinds))
    names = {head: label, **{i: row.label for i, row in {**on, **through}.items()}}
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
            if held is None or levels().index(level) < levels().index(held["level"]):
                best[(need.who_id, need.thing)] = row
    at_risk = sorted(
        best.values(), key=lambda x: (levels().index(x["level"]), x["who"].lower(), x["named"])
    )
    return rows, struck, on, through, names, at_risk


def potentially_affected(conn: Connection, natural_id: str) -> Optional[list[dict[str, Any]]]:
    """What the rule "exposure" derives for one entity, as the datasets stand today: who is
    potentially affected, each with the level and the path, the closest first. Nothing (None)
    for an entity that is no event, or that no shown dataset states: the rule says nothing of
    it. An empty list for an event of which nobody is stated to depend on what it bears on."""
    read = _Read(conn)
    pk = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    head = read.head(int(pk)) if pk is not None else None
    found = read.node(head) if head is not None else None
    if head is None or found is None or found["entity_type"] not in _events():
        return None
    return list(_derived(read, head, found["label"])[5])


def attack(
    conn: Connection, natural_id: str, *, viewer: Viewer, as_of: Optional[date] = None
) -> dict[str, Any]:
    """One event: what it bears on, who is stated to depend on that and by which path, who is
    said to be behind it and what with, what its sources say works against that, and where it is
    documented. Asked by the id of an entity that is one with another, it answers as that one.
    With ``as_of``, as the datasets stated it in their releases of that day, and with the items
    published by then."""
    read = _Read(conn, _checked(as_of))
    pk = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    head = read.head(int(pk)) if pk is not None else None
    found = read.node(head) if head is not None else None
    if head is None or found is None or found["entity_type"] not in _events():
        raise NoSuchAttack(natural_id)
    me, types = found, registry()
    rows, struck, on, through, names, at_risk = _derived(read, head, me["label"])
    # A type loaded a moment ago may not be in the ontology this process last read.
    of_type = types.entity_types.get(me["entity_type"])
    core = of_type.core if of_type is not None else ""
    day, day_of = _when(me["entity_type"], me["props"], (r.props for r in rows))
    how, behind = _how(read, head)
    return {
        "id": me["id"],
        "label": me["label"],
        "entity_type": me["entity_type"],
        "core": core,
        "as_of": as_of.isoformat() if as_of else None,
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
                # Who a source says provides it: stated, and no part of the rule's answer.
                "provided_by": sorted(
                    (
                        {
                            "id": through[i].natural_id,
                            "label": through[i].label,
                            "sources": list(said.sources),
                        }
                        for i, said in struck[r.to_id].makers.items()
                        if i in through
                    ),
                    key=lambda p: p["label"],
                ),
            }
            for r in rows
            if r.to_id in struck
        ],
        "at_risk": at_risk,
        **how,
        "stated": _also_stated(read, head),
        "mentioned": _mentioned(
            conn, {head: me["label"], **{i: on[i].label for i in on}, **behind}, viewer, as_of
        ),
    }


def _mentioned(
    conn: Connection, on_page: Mapping[int, str], viewer: Viewer, until: Optional[date] = None
) -> dict[str, Any]:
    """The served items whose text names an entity of the page, the newest first; with ``until``,
    those published on that day or before. By the name alone: a text's entity and a catalogue's
    are not joined, so each row says whose name it is. What the viewer may not be served is not
    there."""
    from podcast_scraper.db import intents

    found: dict[int, dict[str, Any]] = {}
    # The newest that were published by the end of the day, asked of the item reader itself: the
    # newest of all would be cut off before one of that day is reached.
    by_then = (
        (datetime.combine(until + timedelta(days=1), time.min, tzinfo=timezone.utc), 0)
        if until is not None
        else None
    )
    for head, written in knowledge.named_in_texts(conn, sorted(on_page), until).items():
        for natural_id in written:
            items = intents.entity_items(
                conn, natural_id, after=by_then, limit=max_mentions() + 1, viewer=viewer
            )
            for item in items:
                if until is not None and item["published_at"] is None:
                    continue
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
    most = max_mentions()
    return {"count": len(rows), "items": rows[:most], "more": len(rows) > most}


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
                for row, r in documents[: max_documented()]
            ],
        },
    }
    return answers, {i: known[i].label for i in by if i in known}
