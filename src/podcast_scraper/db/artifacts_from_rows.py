"""An item's KG (and later GI) artifact rebuilt from the corpus rows, in the shape its file holds.

The viewer graph (``GET /api/artifacts``) serves these artifacts whole, and the corpus graph
(``search.corpus_graph``) ingests them whole; served from rows both read them from here. What the
rows do not keep is listed where it is measured (``tests/integration/db/test_artifacts_from_rows``).

KG 3.0 from rows, in the order ``kg/v3.py`` writes it:

- the item's ``ContentItem`` node and its source's ``Source`` node, from ``content_items`` and
  ``sources``, joined by a ``HAS_ITEM`` edge;
- each entity node from ``item_nodes`` (its place in the file, its type from the entity, its own
  properties in this item);
- a ``MENTIONS`` edge to the item and a ``CONTRIBUTES_TO`` edge to the source from
  ``item_entities``, one per element of its ``edge_props`` with those properties (a host who is
  also a guest has two), and a byline's ``PARTICIPATES_IN`` edge with ``role: author`` from
  ``person_roles``.

Not rebuilt: the ``extraction`` block and the edges' order, which nothing served reads (database,
2026-11-30).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import and_, select
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import (
    content_items,
    entities,
    item_entities,
    item_nodes,
    person_roles,
    sources,
)

#: ``entities.type`` as a KG 3.0 node type.
_NODE_TYPE = {"person": "Person", "org": "Organization", "topic": "Topic", "object": "Object"}
_KG_VERSION = "3.0"
#: ``kg/v3.py`` ITEM_TIMES that ``content_items`` keeps.
_ITEM_TIMES = ("published_at", "filed_at", "period_start", "period_end")


def _item_node_id(content_type: str, natural_id: str) -> str:
    return f"episode:{natural_id}" if content_type == "podcast_episode" else natural_id


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value is not None else None


def _source_kind(content_type: str) -> str:
    """The KG's ``source_kind`` of a source of ``content_type`` (``podcast`` for
    ``podcast_episode``), as ``kg/v3.py`` is given it; the type itself when none is registered."""
    from podcast_scraper import content_types

    try:
        return content_types.content_type(content_type).source_kind or content_type
    except content_types.UnknownContentType:
        return content_type


def kg_from_rows(conn: Connection, item_id: int) -> Optional[Dict[str, Any]]:
    """The item's KG 3.0 artifact from rows, or None when the item has no entity node."""
    return kg_artifacts_from_rows(conn, [item_id]).get(item_id)


def kg_artifacts_from_rows(conn: Connection, item_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Each item's KG 3.0 artifact from rows, by item id; an item with no entity node has none.
    Four statements whatever the number of items."""
    keys = sorted({int(i) for i in item_ids})
    if not keys:
        return {}
    items = {
        row.item_id: row
        for row in conn.execute(
            select(
                content_items.c.item_id,
                content_items.c.natural_id,
                content_items.c.content_type,
                content_items.c.title,
                *(content_items.c[name] for name in _ITEM_TIMES),
                sources.c.natural_id.label("source_natural_id"),
                sources.c.raw_feed_id,
                sources.c.content_type.label("source_kind"),
                sources.c.title.label("source_title"),
            )
            .join(sources, sources.c.source_id == content_items.c.source_id)
            .where(content_items.c.item_id.in_(keys))
        )
    }
    nodes_of: Dict[int, List[Tuple[str, str, Dict[str, Any]]]] = {}
    # Every edge's and byline's entity is one of the item's nodes (corpus_kg refuses an edge from
    # no node and writes a node for each entity), so the edges and bylines are read alone and named
    # from the nodes. Joined in SQL, a planner on stale statistics nested three loops over them:
    # 15.9 s for 754 edges (auto_explain, 2026-11-30).
    node_of: Dict[Tuple[int, int], Tuple[int, str]] = {}
    for item_id, entity_id, position, written_id, kind, props in conn.execute(
        select(
            item_nodes.c.item_id,
            item_nodes.c.entity_id,
            item_nodes.c.position,
            entities.c.natural_id,
            entities.c.type,
            item_nodes.c.props,
        )
        .join(entities, entities.c.entity_id == item_nodes.c.entity_id)
        .where(item_nodes.c.item_id.in_(keys))
        .order_by(item_nodes.c.item_id, item_nodes.c.position)
    ):
        nodes_of.setdefault(item_id, []).append((str(written_id), str(kind), dict(props or {})))
        node_of[(item_id, entity_id)] = (position, str(written_id))
    links: List[Tuple[int, int, str, str, List[Dict[str, Any]]]] = []
    for item_id, entity_id, role, edge_props in conn.execute(
        select(
            item_entities.c.item_id,
            item_entities.c.entity_id,
            item_entities.c.role,
            item_entities.c.edge_props,
        ).where(
            and_(
                item_entities.c.item_id.in_(keys),
                item_entities.c.role.in_(("mentions", "contributes_to")),
            )
        )
    ):
        position, written_id = node_of[(item_id, entity_id)]
        links.append((item_id, position, str(role), written_id, list(edge_props or [])))
    links_of: Dict[int, List[Tuple[str, str, List[Dict[str, Any]]]]] = {}
    for item_id, _position, role, written_id, props_list in sorted(links, key=lambda x: x[:4]):
        links_of.setdefault(item_id, []).append((written_id, role, props_list))
    authors_of: Dict[int, List[str]] = {}
    for item_id, person_id in conn.execute(
        select(person_roles.c.item_id, person_roles.c.person_id).where(
            and_(person_roles.c.item_id.in_(keys), person_roles.c.role == "author")
        )
    ):
        authors_of.setdefault(item_id, []).append(node_of[(item_id, person_id)][1])
    for names in authors_of.values():
        names.sort()
    out: Dict[int, Dict[str, Any]] = {}
    for item_id, item in items.items():
        if item_id in nodes_of:
            out[item_id] = _kg(
                item, nodes_of[item_id], links_of.get(item_id, []), authors_of.get(item_id, [])
            )
    return out


def _kg(
    item: Any,
    node_rows: List[Tuple[str, str, Dict[str, Any]]],
    links: List[Tuple[str, str, List[Dict[str, Any]]]],
    authors: List[str],
) -> Dict[str, Any]:
    item_node = _item_node_id(str(item.content_type), str(item.natural_id))
    source_node = str(item.source_natural_id)
    item_props: Dict[str, Any] = {
        "title": item.title,
        "content_type": item.content_type,
        "source_id": source_node,
    }
    if item.raw_feed_id:
        item_props["feed_id"] = item.raw_feed_id
    for name in _ITEM_TIMES:
        value = _iso(getattr(item, name))
        if value:
            item_props[name] = value
    nodes: List[Dict[str, Any]] = [
        {"id": item_node, "type": "ContentItem", "properties": item_props},
        {
            "id": source_node,
            "type": "Source",
            "properties": {
                "title": item.source_title,
                "source_kind": _source_kind(item.source_kind),
            },
        },
    ]
    role_of: Dict[str, Any] = {}
    for written_id, kind, props in node_rows:
        role_of[written_id] = props.get("role")
        nodes.append({"id": written_id, "type": _NODE_TYPE.get(kind, kind), "properties": props})
    edges: List[Dict[str, Any]] = [
        {"type": "HAS_ITEM", "from": source_node, "to": item_node, "properties": {}}
    ]
    for written_id, role, props_list in links:
        if role == "mentions":
            kind, target = "MENTIONS", item_node
            written = props_list or [{}]
        else:
            # A row written before corpus_0024 holds no edge properties: the node's own role,
            # which is the edge's on 5,962 of 6,113 prod edges.
            node_role = role_of.get(written_id)
            kind, target = "CONTRIBUTES_TO", source_node
            written = props_list or [{"role": node_role} if node_role else {}]
        for props in written:
            edges.append(
                {"from": written_id, "to": target, "type": kind, "properties": dict(props)}
            )
    for written_id in authors:
        edges.append(
            {
                "from": written_id,
                "to": item_node,
                "type": "PARTICIPATES_IN",
                "properties": {"role": "author"},
            }
        )
    return {
        "schema_version": _KG_VERSION,
        "item_id": str(item.natural_id),
        "content_type": item.content_type,
        "nodes": nodes,
        "edges": edges,
    }
