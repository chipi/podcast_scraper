"""Who may be hurt by an event: from what was struck to those who say they need it.

An event (an attack, an exploited weakness, a shortage: every kind that a module declares with
``event``) names what it struck. Those at risk are the ones whose own words say that they use or
need that thing. How sure that is depends on what they named, and every answer says it:

- ``product``: the struck thing itself;
- ``maker``: only who makes it, so it may be another product of theirs;
- ``kind``: only the kind of thing, so it may be another maker's.

A name that holds a maker's name and says little more ("Cisco security devices"), or shares a word
with the struck thing ("Microsoft Azure cloud", for Azure API Management), is not ``sure`` until a
person says so. One that names another product of the maker (Azure, for a fault in Windows) does not
count. Nothing here says that anybody was attacked.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import and_, func, insert, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import facts as item_facts_store
from podcast_scraper.db.facts import name_key
from podcast_scraper.db.knowledge import _shown, _statements
from podcast_scraper.db.schema import (
    datasets,
    entities,
    link_releases,
    links,
    name_decisions,
    reference_things,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_types import registry

LEVELS = ("product", "maker", "kind")
#: Words that make a company's name formal and say nothing of what it makes.
_FORMAL = frozenset("inc corp corporation co company ltd limited llc plc gmbh ag sa group".split())
#: Words that name no product by themselves.
_GENERAL = _FORMAL | frozenset(
    "the and of for security secure device devices system systems product products software "
    "service services solution solutions technology technologies network networks application "
    "applications platform platforms tool tools management cloud server servers other multiple "
    "various hardware equipment".split()
)
MAX_LISTED = 200


#: Last words that a maker's name is often written without ("Palo Alto", for Palo Alto Networks).
_LEFT_OFF = _FORMAL | frozenset("networks systems software technologies technology labs".split())


def _short(maker: str) -> str:
    """The maker's name as people shorten it, when two words or more are left: one word ("Rocket",
    of Rocket Software) would be found in names that have nothing to do with it."""
    words = maker.split()
    while len(words) > 2 and words[-1].strip(".,") in _LEFT_OFF:
        words.pop()
    return " ".join(words)


def _bare(name: str) -> list[str]:
    """The words of a name without the marks around them: "Rocket Software, Inc." is three."""
    return [w for w in (word.strip(".,;:()'\"") for word in name.split()) if w]


def _besides(name: str, maker: str) -> set[str]:
    """The words of a name that holds the maker's, without the maker's."""
    return set(f" {' '.join(_bare(name))} ".replace(f" {maker} ", " ", 1).split())


def _events() -> frozenset[str]:
    """The kinds of things that happen and can hurt, by what the modules declare."""
    return frozenset(n for n, t in registry().things.items() if t.event)


def _strikes() -> tuple[str, ...]:
    """The links from an event to what it strikes."""
    return tuple(sorted(n for n, t in registry().links.items() if t.strikes))


class NoSuchAttack(Exception):
    """No shown dataset states the thing, or it is not an attack."""


@dataclass(frozen=True)
class Struck:
    """A thing an attack can strike, with what it goes by."""

    id: int
    #: Its written id: what a person's decision on a name is tied to, since a row's number changes
    #: when a release is undone and loaded again.
    key: str
    label: str
    maker: str
    #: Its own names, as ``name_key`` gives them.
    names: frozenset[str]
    makers: frozenset[int] = frozenset()
    kinds: frozenset[int] = frozenset()
    #: A name that only holds its name is something else (``ThingType.whole_name``).
    whole: bool = False


@dataclass(frozen=True)
class Need:
    """Somebody's own words that they use or need something."""

    who: str
    who_id: Optional[str]
    name: str
    thing: Optional[int]
    words: tuple[dict[str, Any], ...]
    impact: str = ""

    @property
    def key(self) -> str:
        """The name as decisions compare it."""
        return name_key(self.name)


@dataclass
class Index:
    """All that is needed to say who depends on what: read once, asked for many attacks."""

    needs: list[Need] = field(default_factory=list)
    said: dict[tuple[str, str], str] = field(default_factory=dict)
    by_thing: dict[int, list[Need]] = field(default_factory=lambda: defaultdict(list))
    #: Needs by every run of words in their name, so that a maker's name is found inside one.
    by_words: dict[str, list[Need]] = field(default_factory=lambda: defaultdict(list))

    def add(self, need: Need) -> None:
        """Take one more need in."""
        self.needs.append(need)
        if need.thing is not None:
            self.by_thing[need.thing].append(need)
        parts = _bare(need.key)
        runs = {
            " ".join(parts[i:j])
            for i in range(len(parts))
            for j in range(i + 1, min(i + 8, len(parts)) + 1)
        }
        for run in runs:
            self.by_words[run].append(need)

    def at_risk(self, struck: Struck) -> list[tuple[Need, str, bool, str]]:
        """``(need, level, sure, target)`` of everyone whose words lead to ``struck``, each need
        once, by its surest level. ``target`` is what a decision on the name is about."""
        found: dict[int, tuple[Need, str, bool, str]] = {}

        def take(need: Need, level: str, sure: bool, target: str) -> None:
            word = self.said.get((need.key, target))
            if word == "different":
                return
            row = (need, level, sure or word == "same", target)
            held = found.get(id(need))
            rank = (LEVELS.index(level), not row[2])
            if held is None or rank < (LEVELS.index(held[1]), not held[2]):
                found[id(need)] = row

        thing, maker = f"thing:{struck.key}", f"maker:{struck.maker}"
        for need in self.by_thing.get(struck.id, ()):
            take(need, "product", True, thing)
        for name in struck.names:
            for need in self.by_words.get(name, ()):
                if need.key == name or not struck.whole:
                    take(need, "product", need.key == name, thing)
        for made in struck.makers:
            for need in self.by_thing.get(made, ()):
                take(need, "maker", True, maker)
        if struck.maker:
            own = {w for name in struck.names for w in _besides(name, struck.maker)} - _GENERAL
            for called in {struck.maker, _short(struck.maker)}:
                for need in self.by_words.get(called, ()):
                    more = _besides(need.key, called)
                    product = more - _GENERAL
                    if not product or product & own:
                        take(need, "maker", not more - _LEFT_OFF, maker)
        for kind in struck.kinds:
            for need in self.by_thing.get(kind, ()):
                take(need, "kind", True, thing)
        return list(found.values())


def _current(
    conn: Connection,
    types: Iterable[str],
    *,
    from_ids: Optional[Iterable[int]] = None,
    to_ids: Optional[Iterable[int]] = None,
) -> list[Any]:
    """The links of these types that shown datasets state now; with ``from_ids`` or ``to_ids``,
    only those that leave or reach one of them."""
    k, s, d = links, link_releases, datasets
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
                s.join(k, k.c.link_id == s.c.link_id).join(d, d.c.dataset_pk == s.c.dataset_pk)
            )
            .where(*where)
            .order_by(k.c.link_id, s.c.dataset_pk)
        )
    )


def _labels(conn: Connection, ids: Iterable[int]) -> dict[int, Any]:
    t, d, e = reference_things, datasets, entities
    rows = conn.execute(
        select(t.c.entity_id, e.c.natural_id, t.c.label, t.c.kind, t.c.props)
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


def _index(conn: Connection, viewer: Viewer) -> Index:
    out = Index()
    w = name_decisions
    for row in conn.execute(
        select(w.c.name_key, w.c.target, w.c.kind).where(w.c.withdrawn_at.is_(None))
    ):
        out.said[(row.name_key, row.target)] = row.kind
    stated = [r for r in _current(conn, registry().playing("depends")) if r.props.get("proof")]
    known = _labels(conn, (i for r in stated for i in (r.from_id, r.to_id)))
    for r in stated:
        who, thing = known.get(int(r.from_id)), known.get(int(r.to_id))
        if who is None or thing is None:
            continue
        words = tuple(p for p in r.props["proof"] if isinstance(p, dict) and p.get("quote"))
        impact = str(r.props.get("impact") or "")
        out.add(Need(who.label, who.natural_id, thing.label, int(r.to_id), words, impact))
    for f in item_facts_store.shown_words(conn, viewer):
        when = f.published_at.isoformat()[:10] if f.published_at else ""
        title = f"{f.source_title}: {f.item_title}"
        words = ({"quote": f.quote, "document": title, "date": when, "url": ""},)
        out.add(Need(f.from_text, None, f.to_text, None, words))
    return out


def _struck(conn: Connection, ids: Iterable[int]) -> dict[int, Struck]:
    known, types = _labels(conn, ids), registry()
    makers: dict[int, set[int]] = defaultdict(set)
    kinds: dict[int, set[int]] = defaultdict(set)
    for r in _current(conn, types.playing("makes"), to_ids=known):
        makers[int(r.to_id)].add(int(r.from_id))
    for r in _current(conn, types.playing("kind_of"), from_ids=known):
        kinds[int(r.from_id)].add(int(r.to_id))
    out = {}
    for pk, row in known.items():
        vendor, product = (str(row.props.get(k) or "") for k in ("vendor", "product"))
        names = {name_key(row.label)}
        if vendor and product:
            names.add(name_key(f"{vendor} {product}"))
        names |= {name_key(a) for a in row.props.get("aliases") or () if isinstance(a, str)}
        maker = name_key(vendor) if vendor else ""
        # A one-word name that is the maker's too ("Drupal", by Drupal) says no more than the maker.
        names.discard(maker)
        out[pk] = Struck(
            pk,
            row.natural_id,
            row.label,
            maker,
            frozenset(names),
            frozenset(makers[pk]),
            frozenset(kinds[pk]),
            whole=row.kind in types.things and types.things[row.kind].whole_name,
        )
    return out


def _day(props: dict[str, Any], link: dict[str, Any]) -> str:
    """When the attack became known, as its source gives it: a day, or only a month."""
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
    """Attacks and exploited weaknesses, the latest first, with how many named what it struck
    (``at_risk``), only its maker or kind (``maybe``), or something that may be it (``unclear``).
    With ``touching``, only those that somebody's own words lead to; those that no longer matter, by
    what their source says, only with ``over``."""
    hits: dict[int, list[Any]] = defaultdict(list)
    events = _events()
    for r in _current(conn, _strikes()):
        hits[int(r.from_id)].append(r)
    known = _labels(conn, hits)
    struck = _struck(conn, {int(r.to_id) for rs in hits.values() for r in rs})
    index = _index(conn, viewer)
    risk = {pk: index.at_risk(s) for pk, s in struck.items()}
    wanted = " ".join(q.lower().split())
    today = datetime.now(timezone.utc).date().isoformat()
    out = []
    for pk, rows in hits.items():
        attack = known.get(pk)
        if attack is None or attack.kind not in events:
            continue
        until = str(attack.props.get("matters_until") or "")
        if until and until < today and not over:
            continue
        on = [struck[int(r.to_id)] for r in rows if int(r.to_id) in struck]
        # Each once, by the surest of what they said: 0 the thing, 1 its maker or kind, 2 unclear.
        best: dict[str, int] = {}
        for s in on:
            for need, level, certain, _target in risk[s.id]:
                rank = 2 if not certain else int(level != "product")
                best[need.who] = min(rank, best.get(need.who, rank))
        text = " ".join(
            [attack.label, str(attack.props.get("number") or ""), *(s.label for s in on)]
        )
        if (touching and not best) or wanted not in text.lower():
            continue
        out.append(
            {
                "id": attack.natural_id,
                "label": attack.label,
                "kind": attack.kind,
                "number": attack.props.get("number"),
                "known_on": max(_day(attack.props, r.props) for r in rows),
                "struck": sorted({s.label for s in on}),
                "at_risk": sum(rank == 0 for rank in best.values()),
                "maybe": sum(rank == 1 for rank in best.values()),
                "unclear": sum(rank == 2 for rank in best.values()),
            }
        )
    out.sort(key=lambda a: a["label"])
    out.sort(key=lambda a: a["known_on"], reverse=True)
    start, size = max(offset, 0), min(max(limit, 1), MAX_LISTED)
    return {"total": len(out), "attacks": out[start : start + size]}


def attack(conn: Connection, natural_id: str, *, viewer: Viewer) -> dict[str, Any]:
    """One attack: what it struck, who is at risk and by which words, how it was done, and what its
    sources say to do."""
    pk = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == natural_id)
    ).scalar_one_or_none()
    known = _statements(conn, [int(pk)]) if pk is not None else {}
    if pk is None or pk not in known or known[pk]["kind"] not in _events():
        raise NoSuchAttack(natural_id)
    me = known[pk]
    rows = _current(conn, _strikes(), from_ids=[int(pk)])
    struck = _struck(conn, {int(r.to_id) for r in rows})
    index = _index(conn, viewer)
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for s in struck.values():
        for need, level, sure, target in index.at_risk(s):
            row = {
                "who": need.who,
                "who_id": need.who_id,
                "named": need.name,
                "name_key": need.key,
                "target": target,
                "level": level,
                "sure": sure,
                "decided": index.said.get((need.key, target)),
                "struck": s.label,
                "words": list(need.words),
                "impact": need.impact,
            }
            held = best.get((need.who, need.key))
            rank = (not sure, LEVELS.index(level))
            if held is None or rank < (not held["sure"], LEVELS.index(held["level"])):
                best[(need.who, need.key)] = row
    return {
        "id": natural_id,
        "label": me["label"],
        "kind": me["kind"],
        "props": me["props"],
        "sources": me["sources"],
        "known_on": max((_day(me["props"], r.props) for r in rows), default=""),
        "struck": [
            {"label": struck[int(r.to_id)].label, "proof": r.props.get("proof") or []}
            for r in rows
            if int(r.to_id) in struck
        ],
        "at_risk": sorted(
            best.values(),
            key=lambda x: (not x["sure"], LEVELS.index(x["level"]), x["who"].lower()),
        ),
        **_how(conn, int(pk)),
    }


def _how(conn: Connection, pk: int) -> dict[str, Any]:
    """Who did it, what with, and what works against most of that, by the links that its
    sources state and whose types say so (``LinkType.role``). What it was done with comes by kind
    of thing, as the kinds are declared."""
    types = registry()
    by = {int(r.to_id) for r in _current(conn, types.playing("done_by"), from_ids=[pk])}
    ways = {int(r.to_id) for r in _current(conn, types.playing("done_with"), from_ids=[pk])}
    against: dict[int, int] = defaultdict(int)
    for r in _current(conn, types.playing("counters"), to_ids=ways):
        against[int(r.from_id)] += 1
    known = _labels(conn, [*by, *ways, *against])
    used: dict[str, set[str]] = defaultdict(set)
    for i in ways:
        if i in known and known[i].kind in types.things:
            used[types.things[known[i].kind].plural].add(known[i].label)
    measures = sorted(
        ((n, known[i].label) for i, n in against.items() if i in known), key=lambda m: (-m[0], m[1])
    )
    return {
        "by": sorted({known[i].label for i in by if i in known}),
        "used": [{"kind": kind, "names": sorted(names)} for kind, names in sorted(used.items())],
        "measures": [{"label": label, "against": n} for n, label in measures[:6]],
    }


def decide_name(conn: Connection, key: str, target: str, kind: Optional[str], *, by: str) -> None:
    """A person's word that a name means a thing or a maker (``same``), or does not
    (``different``); ``None`` takes the last word back. It holds wherever the name stands."""
    key = name_key(key)
    if kind not in ("same", "different", None):
        raise ValueError(f"{kind!r} is not same, different or None")
    if not key or not by.strip() or target.partition(":")[0] not in ("thing", "maker"):
        raise ValueError("a decision needs a name, what it means and who says so")
    w = name_decisions
    conn.execute(select(func.pg_advisory_xact_lock(func.hashtext(f"name_decisions:{key}"))))
    conn.execute(
        update(w)
        .where(and_(w.c.name_key == key, w.c.target == target, w.c.withdrawn_at.is_(None)))
        .values(withdrawn_by=by, withdrawn_at=func.now())
    )
    if kind is not None:
        conn.execute(insert(w).values(name_key=key, target=target, kind=kind, reviewer=by))
