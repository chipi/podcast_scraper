"""The entities of the loaded datasets as the joining rules read them (``knowledge_joins``), and
what those rules find on them with the standing decisions of people. Read-only:
``db.knowledge_same`` stores the outcome."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_joins as kj
from podcast_scraper.db.knowledge import _shown
from podcast_scraper.db.schema import (
    assertions,
    claims,
    dataset_entities,
    dataset_identifiers,
    dataset_releases,
    datasets,
    entities,
    entity_same_checks,
    entity_same_decisions,
)
from podcast_scraper.knowledge_types import registry

#: How many of each list a report names.
SOME = 12


def members(conn: Connection) -> list[kj.Member]:
    """Each thing that a shown dataset states now, once, with every dataset that states it, its
    names and its public numbers."""
    t, d, e, n = dataset_entities, datasets, entities, dataset_identifiers
    rows = conn.execute(
        select(
            e.c.natural_id,
            t.c.entity_type,
            t.c.label,
            t.c.props,
            d.c.provider,
            d.c.dataset_id,
            t.c.entity_id,
        )
        .select_from(
            t.join(d, d.c.dataset_pk == t.c.dataset_pk).join(e, e.c.entity_id == t.c.entity_id)
        )
        .where(_shown(d), t.c.until_ordinal.is_(None), t.c.retired.is_(False))
        .order_by(d.c.dataset_pk, t.c.entity_id)
    ).all()
    numbers: dict[int, set[tuple[str, str]]] = {}
    held = (
        select(n.c.entity_id, n.c.scheme, n.c.value)
        .join(d, d.c.dataset_pk == n.c.dataset_pk)
        .where(_shown(d), n.c.until_ordinal.is_(None))
    )
    for entity_id, scheme, value in conn.execute(held):
        numbers.setdefault(int(entity_id), set()).add((str(scheme), str(value)))
    families = kj.Kinds.of(registry().entity_types.values()).families
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        props = row.props or {}
        one = found.setdefault(
            row.natural_id,
            {
                "entity_type": row.entity_type,
                "label": row.label,
                "in": [],
                "names": set(),
                "on": set(),
            },
        )
        one["in"].append(f"{row.provider}/{row.dataset_id}")
        one["names"] |= {row.label, *_texts(props.get("aliases"))} - {one["label"]}
        one["on"] |= set(_texts(props.get("platforms")))
        one["numbers"] = numbers.get(int(row.entity_id), set())
    return [
        kj.Member(
            id=key,
            datasets=tuple(dict.fromkeys(one["in"])),
            entity_type=one["entity_type"],
            label=one["label"],
            names=tuple(sorted(one["names"])),
            numbers=tuple(sorted(one["numbers"])),
            platforms=tuple(sorted(one["on"])),
            family=families.get(one["entity_type"], ""),
        )
        for key, one in found.items()
    ]


def parts(conn: Connection) -> list[tuple[str, str]]:
    """Each part and its whole, as ids, by the links that shown datasets state now and whose type
    says so: the rules keep the two apart."""
    types = sorted(n for n, t in registry().relationship_types.items() if t.keeps_apart)
    if not types:
        return []
    k, s, d = claims, assertions, datasets
    a, b = entities.alias("part"), entities.alias("whole")
    rows = conn.execute(
        select(a.c.natural_id, b.c.natural_id)
        .select_from(
            s.join(k, k.c.claim_id == s.c.claim_id)
            .join(d, d.c.dataset_pk == s.c.dataset_pk)
            .join(a, a.c.entity_id == k.c.from_id)
            .join(b, b.c.entity_id == k.c.to_id)
        )
        .where(k.c.type.in_(types), s.c.until_ordinal.is_(None), _shown(d))
        .distinct()
    )
    return sorted((str(x), str(y)) for x, y in rows)


def decided(conn: Connection) -> dict[str, list[tuple[str, str]]]:
    """Every pair that somebody or something has settled, as the rules take them: ``accept`` and
    ``apart`` by a person or a module, ``parts`` of a whole, ``declared`` the same by a module,
    ``checked`` the same by a checker. A person's word on a pair stands above a module's and a
    checker's, so those are left out where a person has spoken. An answer to another version of
    the question than today's is not read."""
    from podcast_scraper.knowledge_check import QUESTION

    d = entity_same_decisions
    said = conn.execute(select(d.c.a, d.c.b, d.c.kind).where(d.c.withdrawn_at.is_(None))).all()
    by_person = {(r.a, r.b) for r in said}
    known = [p for p in registry().known_pairs if (p.a, p.b) not in by_person]
    c = entity_same_checks
    answered = conn.execute(
        select(c.c.a, c.c.b, c.c.answer).where(
            c.c.answer.in_(("same", "apart")), c.c.question == QUESTION
        )
    ).all()
    checked = [r for r in answered if r.answer == "same"]
    two = [r for r in answered if r.answer == "apart"]
    return {
        "accept": [(r.a, r.b) for r in said if r.kind == "same"],
        "apart": [
            *((r.a, r.b) for r in said if r.kind == "apart"),
            *((p.a, p.b) for p in known if p.kind == "apart"),
        ],
        "parts": parts(conn),
        "declared": [(p.a, p.b) for p in known if p.kind == "same"],
        "checked": [(r.a, r.b) for r in checked if (r.a, r.b) not in by_person],
        "checked_apart": [(r.a, r.b) for r in two if (r.a, r.b) not in by_person],
    }


def found(conn: Connection, order: Sequence[str] = ()) -> tuple[list[kj.Member], kj.Plan]:
    """The entities and what the rules make of them, with the standing decisions of people, what
    the modules know and what a checker answered."""
    things = members(conn)
    kinds = kj.Kinds.of(registry().entity_types.values())
    return things, kj.plan(things, order=order, kinds=kinds, **decided(conn))


def evidence(conn: Connection, order: Sequence[str] = ()) -> dict[str, Any]:
    """The joins as an identity evidence document (``knowledge_joins.evidence``), with the current
    release of each dataset. Proposed shape: nothing reads it yet."""
    d, r = datasets, dataset_releases
    current = conn.execute(
        select(d.c.provider, d.c.dataset_id, r.c.version, r.c.ordinal)
        .join(r, r.c.dataset_pk == d.c.dataset_pk)
        .where(_shown(d), r.c.state == "current")
    )
    releases = {f"{p}/{i}": f"{ordinal}:{version}" for p, i, version, ordinal in current}
    things, plan = found(conn, order)
    return {
        "version": 1,
        "groups": kj.evidence(plan, things, releases),
        "alias_rule": {**kj.NAME_RULE_MEASURED, "rule": kj.RULES},
    }


def _texts(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def report(conn: Connection, order: Sequence[str] = ()) -> dict[str, Any]:
    """What the rules join, hold and propose on the loaded datasets, in numbers and examples."""
    things, made = found(conn, order)
    by_id = {m.id: m for m in things}

    def named(ids: Sequence[str]) -> list[str]:
        return [f"{by_id[i].label} ({by_id[i].datasets[0]})" for i in ids]

    rules: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for one in made.joined:
        rules["+".join(sorted({r.rule for r in one.reasons}))] += 1
        kinds[by_id[one.shown].family] += 1
    return {
        "rules": kj.RULES,
        "entities": len(things),
        "joined_sets": len(made.joined),
        "entities_in_them": sum(len(j.ids) for j in made.joined),
        "by_rule": dict(sorted(rules.items())),
        "by_kind": dict(sorted(kinds.items())),
        "largest": [named(j.ids) for j in sorted(made.joined, key=lambda j: -len(j.ids))[:SOME]],
        "held": {
            "count": len(made.held),
            "such_as": [{"entities": named(h.ids), "why": h.why} for h in made.held[:SOME]],
        },
        "proposed": {
            "count": len(made.proposed),
            "by_reason": dict(Counter(p.why.split(",")[0] for p in made.proposed).most_common()),
            "such_as": [
                {"entities": named((p.a, p.b)), "why": p.why} for p in made.proposed[:SOME]
            ],
        },
    }
