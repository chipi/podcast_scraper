"""The things of the loaded datasets as the joining rules read them (``knowledge_joins``), and what
those rules find on them. Read-only: nothing here is stored."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_joins as kj
from podcast_scraper.db.knowledge import _shown
from podcast_scraper.db.schema import (
    dataset_releases,
    datasets,
    entities,
    reference_identifiers,
    reference_things,
)

#: How many of each list a report names.
SOME = 12


def members(conn: Connection) -> list[kj.Member]:
    """Each thing that a shown dataset states now, once, with every dataset that states it, its
    names and its public numbers."""
    t, d, e, n = reference_things, datasets, entities, reference_identifiers
    rows = conn.execute(
        select(
            e.c.natural_id,
            t.c.kind,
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
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        props = row.props or {}
        one = found.setdefault(
            row.natural_id,
            {"kind": row.kind, "label": row.label, "in": [], "names": set(), "on": set()},
        )
        one["in"].append(f"{row.provider}/{row.dataset_id}")
        one["names"] |= {row.label, *_texts(props.get("aliases"))} - {one["label"]}
        one["on"] |= set(_texts(props.get("platforms")))
        one["numbers"] = numbers.get(int(row.entity_id), set())
    return [
        kj.Member(
            id=key,
            datasets=tuple(dict.fromkeys(one["in"])),
            kind=one["kind"],
            label=one["label"],
            names=tuple(sorted(one["names"])),
            numbers=tuple(sorted(one["numbers"])),
            platforms=tuple(sorted(one["on"])),
        )
        for key, one in found.items()
    ]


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
    things = members(conn)
    return {
        "version": 1,
        "groups": kj.evidence(kj.plan(things, order=order), things, releases),
        "alias_rule": {**kj.NAME_RULE_MEASURED, "rule": kj.RULES},
    }


def _texts(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def report(conn: Connection, order: Sequence[str] = ()) -> dict[str, Any]:
    """What the rules join, hold and propose on the loaded datasets, in numbers and examples."""
    things = members(conn)
    found = kj.plan(things, order=order)
    by_id = {m.id: m for m in things}

    def named(ids: Sequence[str]) -> list[str]:
        return [f"{by_id[i].label} ({by_id[i].datasets[0]})" for i in ids]

    rules: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for one in found.joined:
        rules["+".join(sorted({r.rule for r in one.reasons}))] += 1
        kinds[by_id[one.shown].family] += 1
    return {
        "rules": kj.RULES,
        "things": len(things),
        "joined_sets": len(found.joined),
        "things_in_them": sum(len(j.ids) for j in found.joined),
        "by_rule": dict(sorted(rules.items())),
        "by_kind": dict(sorted(kinds.items())),
        "largest": [named(j.ids) for j in sorted(found.joined, key=lambda j: -len(j.ids))[:SOME]],
        "held": {
            "count": len(found.held),
            "such_as": [{"things": named(h.ids), "why": h.why} for h in found.held[:SOME]],
        },
        "proposed": {
            "count": len(found.proposed),
            "by_reason": dict(Counter(p.why.split(",")[0] for p in found.proposed).most_common()),
            "such_as": [{"things": named((p.a, p.b)), "why": p.why} for p in found.proposed[:SOME]],
        },
    }
