"""Which things of different datasets are one thing (RFC-152), worked out and never stored here.

A dataset's thing is known by the dataset's own key, so one group in two catalogues is two things
until something joins them. :func:`plan` says which are one and why, from what the datasets state
now and what people decided. It is deterministic and asks no model. What it finds is evidence for
the identity build, which alone decides and stores.

In this order: kept apart, by a person or as a part and its whole; joined by a person; one public
number; one main name, once in each dataset, for groups and software. Anything else only proposes.
Two limits hold over each joined set as a whole: no two members with numbers of one scheme and none
in common, and one member of a dataset at most.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Iterable, Mapping, Optional, Sequence

#: The version of these rules. A change of what joins is a new version: the evidence names it.
RULES = "reference-joins/1"

PERSON, NUMBER, NAME = "person", "number", "name"


@dataclass(frozen=True)
class Kinds:
    """What the declared kinds say of joining (``knowledge_types.EntityType``); none by default."""

    #: Kinds that count as one when things are compared, by the family's name.
    families: Mapping[str, str] = field(default_factory=dict)
    #: The families whose things may be joined by their main name alone (rule 4).
    named: frozenset[str] = frozenset()
    #: By family, the platforms that set a thing apart from one that runs on none of them.
    apart_where: Mapping[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    def of(cls, things: Iterable[Any]) -> "Kinds":
        """From the declared kinds of things."""
        families, named, apart = {}, set(), {}
        for t in things:
            if t.family:
                families[t.name] = t.family
            if t.joins_by_name:
                named.add(t.compared_as)
            if t.apart_where:
                apart[t.compared_as] = frozenset(w.casefold() for w in t.apart_where)
        return cls(families, frozenset(named), apart)


@dataclass(frozen=True)
class Member:
    """A thing as its datasets state it: one id, in the datasets that state it."""

    id: str
    datasets: tuple[str, ...]
    entity_type: str
    label: str
    names: tuple[str, ...] = ()
    #: The public numbers it goes by, as ``(scheme, value)``.
    numbers: tuple[tuple[str, str], ...] = ()
    platforms: tuple[str, ...] = ()
    #: Its kind as the rules compare it (``Kinds.families``); its own kind when none is given.
    family: str = ""

    def __post_init__(self) -> None:
        if not self.family:
            object.__setattr__(self, "family", self.entity_type)

    def beside(self, other: "Member") -> Optional[str]:
        """A dataset that states both, or None: two things of one dataset are two things."""
        return min(set(self.datasets) & set(other.datasets), default=None)


@dataclass(frozen=True)
class Reason:
    """Why two things are one: the rule, and the number or name it rests on."""

    a: str
    b: str
    rule: str
    basis: str


@dataclass(frozen=True)
class Joined:
    """Things that are one. ``shown`` is the member of the first dataset in the given order."""

    ids: tuple[str, ...]
    shown: str
    reasons: tuple[Reason, ...]


@dataclass(frozen=True)
class Held:
    """Things that rules would join and a limit keeps apart: for a person to look at."""

    ids: tuple[str, ...]
    why: str


@dataclass(frozen=True)
class Proposal:
    """Two things that may be one, which no rule may join by itself."""

    a: str
    b: str
    why: str


@dataclass
class Plan:
    """What :func:`plan` found."""

    joined: list[Joined] = field(default_factory=list)
    held: list[Held] = field(default_factory=list)
    proposed: list[Proposal] = field(default_factory=list)

    def of(self) -> dict[str, tuple[str, ...]]:
        """``id -> the ids it is one with``, itself among them."""
        return {i: j.ids for j in self.joined for i in j.ids}


def squeezed(name: str) -> str:
    """A name without what catalogues write differently: case, spaces and marks."""
    return "".join(c for c in name.casefold() if c.isalnum())


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _set_apart(m: Member, kinds: Kinds) -> Optional[bool]:
    """Whether it runs only where its family is set apart (True), nowhere there (False), or that
    cannot be told."""
    where, apart = {p.casefold() for p in m.platforms}, kinds.apart_where.get(m.family)
    if not where or not apart:
        return None
    if where <= apart:
        return True
    return False if not where & apart else None


def _two_numbers(m: Member) -> set[str]:
    """The schemes of which it claims two live numbers: its dataset put two things into one."""
    count: dict[str, int] = defaultdict(int)
    for scheme, _value in set(m.numbers):
        count[scheme] += 1
    return {scheme for scheme, n in count.items() if n > 1}


def _number_reasons(
    members: Sequence[Member], proposed: dict[tuple[str, str], str]
) -> list[Reason]:
    holders: dict[tuple[str, str], list[Member]] = defaultdict(list)
    for m in members:
        for scheme, value in sorted(set(m.numbers)):
            holders[scheme, value].append(m)
    out = []
    for (scheme, value), who in sorted(holders.items()):
        for a, b in combinations(sorted(who, key=lambda m: m.id), 2):
            if a.beside(b) or a.family != b.family:
                continue
            basis = f"{scheme}:{value}"
            if scheme in _two_numbers(a) or scheme in _two_numbers(b):
                proposed.setdefault(_pair(a.id, b.id), f"one of them has two numbers of {scheme}")
            else:
                out.append(Reason(a.id, b.id, NUMBER, basis))
    return out


def _name_reasons(
    members: Sequence[Member], proposed: dict[tuple[str, str], str], kinds: Kinds
) -> list[Reason]:
    called: dict[tuple[str, str], list[Member]] = defaultdict(list)
    for m in members:
        if m.family in kinds.named and len(squeezed(m.label)) > 2:
            called[m.family, squeezed(m.label)].append(m)
    out = []
    for (_family, name), who in sorted(called.items()):
        per: dict[str, int] = defaultdict(int)
        for m in who:
            for dataset in m.datasets:
                per[dataset] += 1
        for a, b in combinations(sorted(who, key=lambda m: m.id), 2):
            if a.beside(b):
                continue
            if any(per[d] > 1 for d in (*a.datasets, *b.datasets)):
                proposed.setdefault(_pair(a.id, b.id), "a dataset has two things of this name")
            elif {_set_apart(a, kinds), _set_apart(b, kinds)} == {True, False}:
                where = ", ".join(sorted(kinds.apart_where[a.family]))
                proposed.setdefault(_pair(a.id, b.id), f"one runs on {where} only, the other not")
            else:
                out.append(Reason(a.id, b.id, NAME, name))
    return out


def _sets(ids: Iterable[str], reasons: Iterable[Reason]) -> list[frozenset[str]]:
    """The connected sets of ``ids`` under ``reasons``; a set of one is left out."""
    parent = {i: i for i in ids}

    def root(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for r in reasons:
        parent[root(r.a)] = root(r.b)
    found: dict[str, set[str]] = defaultdict(set)
    for i in parent:
        found[root(i)].add(i)
    return sorted((frozenset(s) for s in found.values() if len(s) > 1), key=sorted)


def _breaks(
    ids: frozenset[str],
    by_id: Mapping[str, Member],
    apart: frozenset[tuple[str, str]],
    accepted: frozenset[tuple[str, str]],
) -> Optional[str]:
    """The limit the set breaks, or None. A pair that a person joined is that person's to judge:
    the two limits on numbers and datasets pass over it; a kept-apart pair never passes."""
    for a, b in combinations(sorted(ids), 2):
        if (a, b) in apart:
            return f"{a} and {b} are kept apart"
    for a, b in combinations(sorted(ids), 2):
        if (a, b) in accepted:
            continue
        one, other = by_id[a], by_id[b]
        both = one.beside(other)
        if both:
            return f"two things of the dataset {both}"
        for scheme in sorted({s for s, _ in one.numbers} & {s for s, _ in other.numbers}):
            mine = {v for s, v in one.numbers if s == scheme}
            theirs = {v for s, v in other.numbers if s == scheme}
            if not mine & theirs:
                return f"different numbers of {scheme}"
    return None


def plan(
    members: Sequence[Member],
    *,
    accept: Iterable[tuple[str, str]] = (),
    apart: Iterable[tuple[str, str]] = (),
    parts: Iterable[tuple[str, str]] = (),
    order: Sequence[str] = (),
    kinds: Kinds = Kinds(),
) -> Plan:
    """Which of ``members`` are one thing.

    ``accept`` and ``apart`` are pairs of ids a person decided; ``parts`` are pairs of a part and
    its whole, which are kept apart as a person's pair is. ``order`` names the datasets, the one
    whose member is shown first. A pair naming an id that is not among ``members`` is passed over.
    ``kinds`` says which kinds a name may join: with none given, only numbers and people join.
    """
    by_id = {m.id: m for m in members}

    def known(pairs: Iterable[tuple[str, str]]) -> frozenset[tuple[str, str]]:
        return frozenset(_pair(a, b) for a, b in pairs if a in by_id and b in by_id and a != b)

    kept_apart, accepted = known([*apart, *parts]), known(accept)

    def cut(reasons: Iterable[Reason]) -> list[Reason]:
        return [r for r in reasons if _pair(r.a, r.b) not in kept_apart]

    proposed: dict[tuple[str, str], str] = {}
    by_person = [Reason(a, b, PERSON, "accepted") for a, b in sorted(accepted)]
    by_number = _number_reasons(members, proposed)
    by_name = _name_reasons(members, proposed, kinds)
    out = Plan()
    rank = {name: n for n, name in enumerate(order)}
    wholes = _sets(by_id, cut([*by_person, *by_number, *by_name]))
    at = {i: n for n, whole in enumerate(wholes) for i in whole}
    sure_of: dict[int, list[Reason]] = defaultdict(list)
    named_of: dict[int, list[Reason]] = defaultdict(list)
    for r in cut([*by_person, *by_number]):
        sure_of[at[r.a]].append(r)
    for r in cut(by_name):
        named_of[at[r.a]].append(r)
    for n, whole in enumerate(wholes):
        sure, named = sure_of[n], named_of[n]
        why = _breaks(whole, by_id, kept_apart, accepted)
        if why is None:
            candidates = [(whole, [*sure, *named])]
        else:
            # Without its joins by name; what a name alone held together is proposed.
            candidates = [(s, [r for r in sure if r.a in s]) for s in _sets(whole, sure)]
            for r in named:
                proposed.setdefault(_pair(r.a, r.b), f"the name alone, in a set with {why}")
        for ids, reasons in candidates:
            broken = _breaks(ids, by_id, kept_apart, accepted)
            if broken is not None:
                out.held.append(Held(tuple(sorted(ids)), broken))
                continue
            shown = min(
                ids, key=lambda i: (min(rank.get(d, len(rank)) for d in by_id[i].datasets), i)
            )
            ordered = tuple(sorted(reasons, key=lambda r: (r.a, r.b, r.rule, r.basis)))
            out.joined.append(Joined(tuple(sorted(ids)), shown, ordered))
    one = out.of()
    _other_names(members, proposed, kinds)
    out.proposed = [
        Proposal(a, b, why)
        for (a, b), why in sorted(proposed.items())
        if (a, b) not in kept_apart and b not in one.get(a, ())
    ]
    return out


def _other_names(
    members: Sequence[Member], proposed: dict[tuple[str, str], str], kinds: Kinds
) -> None:
    """Two things of different datasets that share any name are proposed, never joined."""
    called: dict[tuple[str, str], list[Member]] = defaultdict(list)
    for m in members:
        if m.family not in kinds.named:
            continue
        for name in {squeezed(n) for n in (m.label, *m.names)}:
            if len(name) > 3:
                called[m.family, name].append(m)
    for (_family, _name), who in sorted(called.items()):
        for a, b in combinations(sorted(who, key=lambda m: m.id), 2):
            if not a.beside(b):
                proposed.setdefault(_pair(a.id, b.id), "another name they both go by")


#: What the name rule was measured at, on the pairs RFC-152 judged or read (the lower of groups and
#: software each): what an identity build asks of a rule on names before it may join (ADR-187).
NAME_RULE_MEASURED = {
    "sample": "RFC-152, 2026-12-30: 399 pairs judged by others or read",
    "precision": 0.96,
    "recall": 0.30,
}
#: The evidence's word for each rule here (RFC-146, section 2).
_SOURCES = {PERSON: "reviewed", NUMBER: "identifier", NAME: "alias"}


def evidence(
    found: Plan, members: Sequence[Member], releases: Mapping[str, str]
) -> list[dict[str, object]]:
    """The joins as entries of identity evidence, scope ``object``: one for each number, each name
    and each person's pair, since a build takes back what a withdrawn entry alone held together.

    Each names the release of every dataset its things come from (``releases``: dataset to its
    current release), so that a release that is undone takes its evidence with it. An entry of the
    name rule names the rules' version. The shape is proposed in RFC-152 and is not agreed yet.
    """
    by_id = {m.id: m for m in members}
    grouped: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for one in found.joined:
        for r in one.reasons:
            grouped[r.rule, r.basis if r.rule != PERSON else f"{r.a}|{r.b}", one.shown] |= {
                r.a,
                r.b,
            }
    out = []
    for (rule, basis, _shown), ids in sorted(grouped.items(), key=lambda g: (g[0], sorted(g[1]))):
        stated = sorted({d for i in ids for d in by_id[i].datasets})
        entry: dict[str, object] = {
            "scope": "object",
            "entity_type": by_id[min(ids)].family,
            "ids": sorted(ids),
            "source": _SOURCES[rule],
            "releases": {d: releases[d] for d in stated if d in releases},
        }
        if rule == NUMBER:
            scheme, _, value = basis.partition(":")
            entry |= {"identifier": {"scheme": scheme, "value": value}}
            entry["why"] = f"both go by {basis}"
        elif rule == NAME:
            entry |= {"rule": RULES, "why": "one main name, once in each dataset"}
        else:
            entry["why"] = "a person joined them"
        out.append(entry)
    return out


@dataclass(frozen=True)
class Changes:
    """What differs between two plans: a load that renames an entry can break a join silently."""

    new: tuple[tuple[str, ...], ...]
    gone: tuple[tuple[str, ...], ...]
    #: Sets that stayed and now rest on other reasons.
    other_reasons: tuple[tuple[str, ...], ...]

    def __bool__(self) -> bool:
        return bool(self.new or self.gone or self.other_reasons)


def changes(before: Plan, after: Plan) -> Changes:
    """The joins that are new, gone, or rest on other reasons."""
    was = {j.ids: j.reasons for j in before.joined}
    now = {j.ids: j.reasons for j in after.joined}
    return Changes(
        new=tuple(sorted(now.keys() - was.keys())),
        gone=tuple(sorted(was.keys() - now.keys())),
        other_reasons=tuple(sorted(i for i in now.keys() & was.keys() if now[i] != was[i])),
    )
