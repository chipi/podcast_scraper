"""What a loaded dataset is worth, in numbers: how much it holds, how whole and how fresh it is,
what it shares with the others, and whether anybody's own words lead to it.

It judges nothing. The guide (``docs/guides/PUBLIC_KNOWLEDGE_SOURCES.md``) says what to look for.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, func, select
from sqlalchemy.engine import Connection

from podcast_scraper.db import exposure, knowledge_store
from podcast_scraper.db.knowledge import name_key
from podcast_scraper.db.schema import (
    assertions,
    claims,
    dataset_entities,
    dataset_identifiers,
    dataset_releases,
    datasets,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_types import registry

EXAMPLES = 5


class NotLoaded(ValueError):
    """There is no such dataset."""


def assess(conn: Connection, provider: str, dataset_id: str) -> dict[str, Any]:
    """The numbers of one dataset's current release."""
    d, r, t, s, k = datasets, dataset_releases, dataset_entities, assertions, claims
    row = conn.execute(
        select(d.c.dataset_pk, d.c.title, d.c.show, r)
        .join(r, and_(r.c.dataset_pk == d.c.dataset_pk, r.c.state == "current"))
        .where(d.c.provider == provider, d.c.dataset_id == dataset_id)
    ).one_or_none()
    if row is None:
        raise NotLoaded(f"{provider}/{dataset_id} is not loaded")
    pk = int(row.dataset_pk)
    things = conn.execute(
        select(t.c.entity_id, t.c.entity_type, t.c.label, t.c.props, t.c.retired).where(
            t.c.dataset_pk == pk, t.c.until_ordinal.is_(None)
        )
    ).all()
    stated = conn.execute(
        select(k.c.type, k.c.from_id, k.c.to_id, s.c.props)
        .join(s, s.c.claim_id == k.c.claim_id)
        .where(s.c.dataset_pk == pk, s.c.until_ordinal.is_(None))
    ).all()
    undeclared, unfit = knowledge_store.beside_the_declared(
        [(x.entity_type, x.props or {}) for x in things]
        + [(x.type, x.props or {}) for x in stated],
        registry(),
    )
    linked = {i for x in stated for i in (x.from_id, x.to_id)}
    alone = [x for x in things if x.entity_id not in linked]
    kinds = Counter(x.entity_type for x in things)
    return {
        "dataset": f"{provider}/{dataset_id}",
        "title": row.title,
        "shown": row.show,
        "release": {
            "version": row.version,
            "ordinal": row.ordinal,
            "days_old": _days(row.released_at),
            "bytes": row.size_bytes,
            "left_out": (row.counts or {}).get("skipped", {}),
            # Kept in the database and shown nowhere until a module declares them. Counted
            # against the ontology as it is now, so a property declared since is no longer here.
            "properties_not_declared": undeclared,
            # Kept as the source gives them: a text where the property declares a day, say.
            "values_not_of_their_kind": unfit,
        },
        "entities": dict(kinds.most_common()),
        "relationships": dict(Counter(x.type for x in stated).most_common()),
        "whole": {
            "with_a_description": _share(things, lambda x: bool(x.props.get("description"))),
            "with_an_address": _share(things, lambda x: bool(x.props.get("url"))),
            "without_any_link": _some(alone),
            "retired": sum(x.retired for x in things),
            "same_kind_and_name": _some(_twice(things)),
        },
        "shared": _shared(conn, pk, things),
        "events": _touching(conn, things),
    }


def _days(when: Any) -> Any:
    return (datetime.now(timezone.utc) - when).days if when else None


def _share(things: Any, has: Any) -> str:
    return f"{sum(has(x) for x in things)} of {len(things)}"


def _some(found: Any) -> dict[str, Any]:
    return {"count": len(found), "such_as": [x.label for x in found[:EXAMPLES]]}


def _twice(things: Any) -> list[Any]:
    """The things that share their kind and name with another of the dataset: two things, or one
    that its publisher gave two keys."""
    seen = Counter((x.entity_type, name_key(x.label)) for x in things)
    return [x for x in things if seen[(x.entity_type, name_key(x.label))] > 1]


def _shared(conn: Connection, pk: int, things: Any) -> dict[str, Any]:
    """What other datasets hold too: the same thing, the same public number, the same name. A name
    is a hint and joins nothing."""
    t, a, b = dataset_entities, dataset_identifiers.alias("a"), dataset_identifiers.alias("b")
    mine = {int(x.entity_id) for x in things}
    others = conn.execute(
        select(t.c.entity_id, t.c.entity_type, t.c.label).where(
            t.c.dataset_pk != pk, t.c.until_ordinal.is_(None)
        )
    ).all()
    numbers = conn.execute(
        select(func.count(func.distinct(a.c.entity_id))).where(
            a.c.dataset_pk == pk,
            b.c.dataset_pk != pk,
            a.c.scheme == b.c.scheme,
            a.c.value == b.c.value,
            a.c.until_ordinal.is_(None),
            b.c.until_ordinal.is_(None),
        )
    ).scalar_one()
    names = {(x.entity_type, name_key(x.label)) for x in others if int(x.entity_id) not in mine}
    alike = [x for x in things if (x.entity_type, name_key(x.label)) in names]
    return {
        "same_thing": len(mine & {int(x.entity_id) for x in others}),
        "same_number": int(numbers),
        "same_name_only": _some(alike),
    }


def _touching(conn: Connection, things: Any) -> dict[str, Any]:
    """How many of its events somebody's own words lead to, and how surely."""
    kinds = {n for n, kind in registry().entity_types.items() if kind.harmful}
    mine = {x.label for x in things if x.entity_type in kinds}
    if not mine:
        return {"count": 0}
    found: list[dict[str, Any]] = []
    while True:
        page = exposure.attacks(
            conn, viewer=Viewer.ADMIN, over=True, limit=exposure.max_listed(), offset=len(found)
        )
        found += page["attacks"]
        if not page["attacks"] or len(found) >= page["total"]:
            break
    held = [x for x in found if x["label"] in mine]
    return {
        "count": len(mine),
        "named_by_somebody": sum(x["at_risk"] > 0 for x in held),
        "maker_or_kind_named": sum(x["at_risk"] == 0 and x["maybe"] > 0 for x in held),
        "unclear": sum(x["at_risk"] == 0 and x["maybe"] == 0 for x in held),
        "such_as": [x["label"] for x in held[:EXAMPLES]],
    }
