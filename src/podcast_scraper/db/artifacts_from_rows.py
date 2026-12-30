"""An item's KG (and later GI) artifact rebuilt from the corpus rows, in the shape its file holds.

The viewer graph (``GET /api/artifacts``) serves these artifacts whole, and the corpus graph
(``search.corpus_graph``) ingests them whole; served from rows both read them from here. What the
rows do not keep is listed where it is measured (``tests/integration/db/test_artifacts_from_rows``).

KG 3.0 from rows, in the order ``kg/v3.py`` writes it:

- the item's ``ContentItem`` node and its source's ``Source`` node, from ``content_items`` and
  ``sources``, joined by a ``HAS_ITEM`` edge;
- a news item's ``PUBLISHED_BY`` edge from that ``Source`` to its publisher's org node, named by
  the item's ``type_attrs.publisher_id``;
- each entity node from ``item_nodes`` (its place in the file, its type from the entity, its own
  properties in this item through :func:`kg_node_properties`);
- a ``MENTIONS`` edge to the item and a ``CONTRIBUTES_TO`` edge to the source from
  ``item_entities``, one per element of its ``edge_props`` with those properties (a host who is
  also a guest has two), and a byline's ``PARTICIPATES_IN`` edge with ``role: author`` from
  ``person_roles``.

Not rebuilt: the ``extraction`` block and the edges' order, which nothing served reads (database,
2026-11-30).

GI 4.0 from rows (:func:`gi_artifacts_from_rows`, ported from Common's ``stages/gi/rows_artifact``
and ``gi_view.gi_from_insight_rows``, plan row 13: the one GI-from-rows builder, which Common
reuses; database, 2026-11-30), which ``grounded_insights_view.gi_read_view`` maps to 3.1 as it
maps a file:

- the item's ``ContentItem`` node and a ``HAS_INSIGHT`` edge to each insight;
- each insight ``intents.item_insights`` reads (the shown ones for a serving read, every current
  one for the enrichers' input, plan row 31) as an
  ``Insight`` node, its properties the row's, ``position_hint`` the file's number, and
  ``attributed``, the row's (Common's read-time rule, as stored; not a file field);
- its quotes as ``Quote`` nodes in ``ord`` order with ``SUPPORTED_BY`` edges, a named speaker's
  quote with ``speaker_id`` (the canonical's id) and a ``SPOKEN_BY`` edge to a ``Person`` node
  named by :func:`~podcast_scraper.db.intents.shown_label`, and a translated quote's
  ``translation`` with its source language;
- each ``insight_mentions`` row as an edge of its kind (``ABOUT``, ``MENTIONS_PERSON``,
  ``MENTIONS_ORG``, ``MENTIONS_OBJECT``) to a node carrying the written entity's label.

Not rebuilt, as the rows do not hold them: the ``Source`` node and ``HAS_ITEM``, the model and
prompt versions, a quote's ``document_ref`` and its translation block beyond the source language,
and the insights the rows do not serve (not current, not visible, or routed ``drop``).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import and_, any_, BigInteger, bindparam, func, select
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.engine import Connection
from sqlalchemy.sql.expression import FromClause, Join

from podcast_scraper.db.corpus_rows import KG_SOURCE_ATTRS
from podcast_scraper.db.schema import (
    content_items,
    entities,
    item_entities,
    item_nodes,
    person_roles,
    sources,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.news_items import NEWS_ARTICLE

logger = logging.getLogger(__name__)

#: ``entities.type`` as a KG 3.0 node type.
_NODE_TYPE = {"person": "Person", "org": "Organization", "topic": "Topic", "object": "Object"}
_KG_VERSION = "3.0"
#: ``kg/v3.py`` ITEM_TIMES that ``content_items`` keeps.
_ITEM_TIMES = ("published_at", "filed_at", "period_start", "period_end")


def kg_node_properties(
    kind: str, natural_id: str, props: Optional[Dict[str, Any]], role: Optional[str]
) -> Dict[str, Any]:
    """An entity node's ``properties`` in one item as its KG file holds them, from
    ``item_nodes.props`` and the rows that hold the rest (database, 2026-11-30, ahead of
    corpus_0027, which drops what is rebuilt here).

    ``props`` keeps the item's own spelling (``label``; ``name`` only where there is no label or
    it differs) and what no row holds (``description``, ``respelled_from``). The rest is rebuilt,
    the same on props from before corpus_0027 that still hold it (podcast_test_drill0059c, 107,882
    nodes: 0 slugs, 0 person roles differ):

    - a topic's ``slug`` is its natural id's tail, unless the props keep their own (a CADR-003
      word-sorted id, :func:`corpus_entities.stored_node_props`);
    - a person's ``role`` is its one non-author ``person_roles`` role (``role``, from
      :func:`with_node_role`), with a label or without (the app-validation corpus's older shape
      holds 112 hosts and guests with a name and no label); a news byline has none;
    - a node with a label has ``name`` (the label when not kept), and an organization's or
      object's ``role`` is ``mentioned``;
    - an organization with no label (a news publisher) is its props alone.
    """
    out = dict(props or {})
    if kind == "topic":
        out.setdefault("slug", natural_id.partition(":")[2] or natural_id)
        return out
    if kind == "person" and role is not None:
        out["role"] = role
    label = out.get("label")
    if label is None:
        return out
    out.setdefault("name", label)
    if kind != "person":
        out["role"] = "mentioned"
    return out


def with_node_role(nodes: FromClause) -> Join:
    """``nodes`` (a join holding ``item_nodes``) with the node's non-author ``person_roles`` row,
    for :func:`kg_node_properties`' ``role``. A person has at most one such role in an item
    (``kg.speaker_coherence`` gives a node one role; a byline is ``author``), so the join adds no
    row."""
    return nodes.outerjoin(
        person_roles,
        and_(
            person_roles.c.item_id == item_nodes.c.item_id,
            person_roles.c.person_id == item_nodes.c.entity_id,
            person_roles.c.role != "author",
        ),
    )


def _written_title(item: Any) -> Any:
    """The item's title as its KG and GI files write it: the source's, when the row serves an
    English one in its place (``type_attrs.title_original``, #2776). The documents built here
    are the files' (their fingerprints drive the enrichers), so they keep the evidence's text."""
    return (getattr(item, "item_type_attrs", None) or {}).get("title_original") or item.title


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


def topic_spellings_from_rows(conn: Connection) -> Dict[str, Tuple[str, str]]:
    """``{natural id: (label, slug)}`` for each topic one of whose items spells it otherwise than
    its ``entities.label``: CADR-003 mints one id from labels that differ, and a graph over many
    items shows the topic as every row-backed surface does (database, 2026-12-01). The slug is a
    node's that carries that label (``corpus_checks``' match), else the id's tail."""
    item_label = func.coalesce(
        item_nodes.c.props["label"].astext, item_nodes.c.props["name"].astext
    )
    rows = conn.execute(
        select(
            entities.c.natural_id,
            entities.c.label,
            func.min(item_nodes.c.props["slug"].astext).filter(item_label == entities.c.label),
        )
        .join_from(entities, item_nodes, item_nodes.c.entity_id == entities.c.entity_id)
        .where(entities.c.type == "topic")
        .group_by(entities.c.entity_id)
        .having(func.bool_or(item_label.is_distinct_from(entities.c.label)))
    ).all()
    return {nid: (label, slug or nid.partition(":")[2]) for nid, label, slug in rows}


def _keys(keys: Sequence[int]) -> Any:
    """``keys`` as one ``bigint[]`` parameter for ``col = ANY(...)``: an IN list binds one
    parameter per id, a statement may bind at most 65,535, and some callers pass every served
    item (fable review C4)."""
    return any_(bindparam("keys", list(keys), type_=ARRAY(BigInteger)))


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
                content_items.c.type_attrs.label("item_type_attrs"),
                *(content_items.c[name] for name in _ITEM_TIMES),
                sources.c.natural_id.label("source_natural_id"),
                sources.c.raw_feed_id,
                sources.c.content_type.label("source_kind"),
                sources.c.title.label("source_title"),
                sources.c.type_attrs.label("source_type_attrs"),
            )
            .join(sources, sources.c.source_id == content_items.c.source_id)
            .where(content_items.c.item_id == _keys(keys))
        )
    }
    nodes_of: Dict[int, List[Tuple[str, str, Dict[str, Any]]]] = {}
    # An edge's and a byline's entity is meant to be one of the item's nodes (corpus_kg refuses an
    # edge from no node and writes a node for each entity), so the edges and bylines are read alone
    # and named from the nodes. A row written around that writer can break it: such an edge or
    # byline is skipped with a warning, and db check-corpus's kg_edges_have_nodes and
    # kg_bylines_have_nodes report it (row 62).
    # Joined in SQL, a planner on stale statistics nested three loops over them: 15.9 s for 754
    # edges (auto_explain, 2026-11-30).
    node_of: Dict[Tuple[int, int], Tuple[int, str]] = {}
    for item_id, entity_id, position, written_id, kind, props, role in conn.execute(
        _node_rows(keys)
    ):
        nodes_of.setdefault(item_id, []).append(
            (str(written_id), str(kind), kg_node_properties(kind, written_id, props, role))
        )
        node_of[(item_id, entity_id)] = (position, str(written_id))
    links: List[Tuple[int, int, str, str, List[Dict[str, Any]]]] = []
    orphans: Dict[int, List[Tuple[int, int]]] = {}
    for item_id, entity_id, role, edge_props in conn.execute(
        select(
            item_entities.c.item_id,
            item_entities.c.entity_id,
            item_entities.c.role,
            item_entities.c.edge_props,
        ).where(
            and_(
                item_entities.c.item_id == _keys(keys),
                item_entities.c.role.in_(("mentions", "contributes_to")),
            )
        )
    ):
        node = node_of.get((item_id, entity_id))
        if node is None:
            orphans.setdefault(item_id, []).append((item_id, entity_id))
            continue
        position, written_id = node
        links.append((item_id, position, str(role), written_id, list(edge_props or [])))
    for item_id, pairs in sorted(orphans.items()):
        logger.warning(
            "kg from rows: item %d: %d edge(s) whose entity has no node in the item, skipped: %s",
            item_id,
            len(pairs),
            ", ".join(f"({i}, {e})" for i, e in sorted(pairs)),
        )
    links_of: Dict[int, List[Tuple[str, str, List[Dict[str, Any]]]]] = {}
    for item_id, _position, role, written_id, props_list in sorted(links, key=lambda x: x[:4]):
        links_of.setdefault(item_id, []).append((written_id, role, props_list))
    authors_of: Dict[int, List[str]] = {}
    unnamed: Dict[int, List[Tuple[int, int]]] = {}
    for item_id, person_id in conn.execute(_author_rows(keys)):
        node = node_of.get((item_id, person_id))
        if node is not None:
            authors_of.setdefault(item_id, []).append(node[1])
        elif item_id in nodes_of:
            # An item with no node serves no KG, so its byline skips nothing.
            unnamed.setdefault(item_id, []).append((item_id, person_id))
    for item_id, pairs in sorted(unnamed.items()):
        logger.warning(
            "kg from rows: item %d: %d byline(s) whose author has no node in the item, skipped: %s",
            item_id,
            len(pairs),
            ", ".join(f"({i}, {e})" for i, e in sorted(pairs)),
        )
    for names in authors_of.values():
        names.sort()
    out: Dict[int, Dict[str, Any]] = {}
    for item_id, item in items.items():
        if item_id in nodes_of:
            out[item_id] = _kg(
                item, nodes_of[item_id], links_of.get(item_id, []), authors_of.get(item_id, [])
            )
    return out


def _node_rows(keys: Sequence[int], kinds: Optional[Sequence[str]] = None) -> Any:
    """The KG node rows of these items, in each item's file order: item, entity, position,
    written id, kind, own props and person role; only the nodes of ``kinds`` (``entities.type``)
    when given."""
    wanted = () if kinds is None else (entities.c.type.in_(sorted(kinds)),)
    return (
        select(
            item_nodes.c.item_id,
            item_nodes.c.entity_id,
            item_nodes.c.position,
            entities.c.natural_id,
            entities.c.type,
            item_nodes.c.props,
            person_roles.c.role,
        )
        .select_from(
            with_node_role(
                item_nodes.join(entities, entities.c.entity_id == item_nodes.c.entity_id)
            )
        )
        .where(item_nodes.c.item_id == _keys(keys), *wanted)
        .order_by(item_nodes.c.item_id, item_nodes.c.position)
    )


def _author_rows(keys: Sequence[int]) -> Any:
    """The byline rows of these items: item and the author's entity id (``person_roles``
    ``author``)."""
    return select(person_roles.c.item_id, person_roles.c.person_id).where(
        and_(person_roles.c.item_id == _keys(keys), person_roles.c.role == "author")
    )


def kg_authors_from_rows(conn: Connection, item_ids: Sequence[int]) -> Dict[int, List[str]]:
    """Each item's byline authors' written ids, sorted, by item id, as
    :func:`kg_artifacts_from_rows` names their ``PARTICIPATES_IN`` ``author`` edges; an item with
    none has none. One statement; none for no items."""
    keys = sorted({int(i) for i in item_ids})
    if not keys:
        return {}
    byline = _author_rows(keys).subquery()
    out: Dict[int, List[str]] = {}
    for item_id, written_id in conn.execute(
        select(byline.c.item_id, entities.c.natural_id).join(
            entities, entities.c.entity_id == byline.c.person_id
        )
    ):
        out.setdefault(int(item_id), []).append(str(written_id))
    for names in out.values():
        names.sort()
    return out


def kg_nodes_from_rows(
    conn: Connection, item_ids: Sequence[int], kinds: Sequence[str]
) -> Dict[int, List[Dict[str, Any]]]:
    """Each item's KG nodes of ``kinds`` (``entities.type``: ``topic``, ``person``, ``org``,
    ``object``) as :func:`kg_artifacts_from_rows` writes them (id, KG node type, properties), in
    its order, by item id; an item with none of them has none. For a reader of one kind of node,
    which leaves the rest of each artifact unread: the trend's news topics are 42% of the news
    items' nodes (PX-1.1, 2026-12-26). One statement, read in FETCHes (``engines.bulk_rows``): as
    one transfer it outlasted the 5 s statement_timeout in a starved cold start (A23, 2026-12-26);
    none for no items or no kinds."""
    from podcast_scraper.db.engines import bulk_rows

    keys = sorted({int(i) for i in item_ids})
    if not keys or not kinds:
        return {}
    out: Dict[int, List[Dict[str, Any]]] = {}
    for item_id, _entity_id, _position, written_id, kind, props, role in bulk_rows(
        conn, _node_rows(keys, kinds)
    ):
        out.setdefault(item_id, []).append(
            {
                "id": str(written_id),
                "type": _NODE_TYPE.get(str(kind), str(kind)),
                "properties": kg_node_properties(str(kind), str(written_id), props, role),
            }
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
        "title": _written_title(item),
        "content_type": item.content_type,
        "source_id": source_node,
    }
    if item.raw_feed_id:
        item_props["feed_id"] = item.raw_feed_id
    if item.content_type == NEWS_ARTICLE and (item.item_type_attrs or {}).get("url"):
        item_props["url"] = item.item_type_attrs["url"]
    for name in _ITEM_TIMES:
        value = _iso(getattr(item, name))
        if value:
            item_props[name] = value
    # A news feed's own title, transport and URL as its KG wrote them (plan row 24, item 11);
    # the title falls back to sources.title, the publisher's name.
    feed = item.source_type_attrs or {}
    source_props: Dict[str, Any] = {
        "title": feed.get("feed_title", item.source_title),
        "source_kind": _source_kind(item.source_kind),
    }
    for prop, key in KG_SOURCE_ATTRS.items():
        if prop != "title" and key in feed:
            source_props[prop] = feed[key]
    nodes: List[Dict[str, Any]] = [
        {"id": item_node, "type": "ContentItem", "properties": item_props},
        {"id": source_node, "type": "Source", "properties": source_props},
    ]
    for written_id, kind, props in node_rows:
        nodes.append({"id": written_id, "type": _NODE_TYPE.get(kind, kind), "properties": props})
    edges: List[Dict[str, Any]] = [
        {"type": "HAS_ITEM", "from": source_node, "to": item_node, "properties": {}}
    ]
    # ``kg/v3_file`` writes it with no properties, and only with the publisher's node in the file.
    publisher = (item.item_type_attrs or {}).get("publisher_id")
    if publisher and any(written_id == publisher for written_id, _, _ in node_rows):
        edges.append({"type": "PUBLISHED_BY", "from": source_node, "to": publisher})
    for written_id, role, props_list in links:
        kind, target = (
            ("MENTIONS", item_node) if role == "mentions" else ("CONTRIBUTES_TO", source_node)
        )
        # The edge's properties as stored, one edge per element; none stored (a row written
        # before corpus_0024) serves the edge with none: a reader does not infer a role.
        for props in props_list or [{}]:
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


_GI_VERSION = "4.0"
#: ``entities.type`` to the GI node type a mention points at, and the property its label is in.
_GI_MENTIONED = {
    "topic": ("Topic", "label"),
    "person": ("Person", "name"),
    "org": ("Organization", "name"),
    "object": ("Object", "name"),
}
#: The ``item_insights`` columns an Insight node carries as its GI 4.0 properties.
_GI_INSIGHT_PROPS = (
    "text",
    "insight_type",
    "salience",
    "routing_tag",
    "surfaceable",
    "grounded",
    "tier",
    "grounding_confidence",
    "confidence",
    "speaker_voice_type",
    "position_hint",
    "attributed",
    "surfaced",
    # Batch 4 item A6: the read-time flag, false when the year is not in doubt.
    "date_unverified",
)
#: The quote fields a Quote node carries, by their GI 4.0 names.
_GI_QUOTE_PROPS = ("text", "start_ms", "end_ms", "char_start", "char_end", "section", "page")


def _gi_item_node(item: Any) -> Dict[str, Any]:
    from podcast_scraper.graph_id_utils import episode_node_id

    props: Dict[str, Any] = {"title": _written_title(item), "content_type": item.content_type}
    if item.published_at is not None:
        props["published_at"] = item.published_at.isoformat()
    if item.duration_s is not None:
        # The rows hold whole seconds: the file's sub-second part is not served (database,
        # 2026-11-30: no new column).
        props["duration_ms"] = int(item.duration_s) * 1000
    if item.raw_feed_id:
        props["feed_id"] = item.raw_feed_id
    return {"id": episode_node_id(str(item.natural_id)), "type": "ContentItem", "properties": props}


def gi_insight_node(row: Dict[str, Any]) -> Dict[str, Any]:
    """The GI 4.0 Insight node of one ``item_insights`` (or ``insights_by_natural_id``) row."""
    props = {k: row[k] for k in _GI_INSIGHT_PROPS if row.get(k) is not None}
    if isinstance(props.get("position_hint"), str):
        props["position_hint"] = float(props["position_hint"])
    return {"id": row["natural_id"], "type": "Insight", "properties": props}


def _gi_insight_graph(
    rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The Insight and Quote nodes, a Person node per named speaker, and the ``SUPPORTED_BY`` (in
    ``ord`` order) and ``SPOKEN_BY`` edges of one item's ``item_insights`` rows."""
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    people: Dict[str, str] = {}
    for row in rows:
        nodes.append(gi_insight_node(row))
        for quote in row.get("quotes") or []:
            qp: Dict[str, Any] = {k: quote[k] for k in _GI_QUOTE_PROPS if quote.get(k) is not None}
            speaker = quote.get("speaker_natural_id")
            if speaker:
                qp["speaker_id"] = speaker
                people.setdefault(speaker, quote.get("speaker") or "")
            if quote.get("translated_from"):
                qp["translation"] = {
                    "translated": True,
                    "source_language": quote["translated_from"],
                }
            nodes.append({"id": quote["natural_id"], "type": "Quote", "properties": qp})
            edges.append(
                {"type": "SUPPORTED_BY", "from": row["natural_id"], "to": quote["natural_id"]}
            )
            if speaker:
                edges.append({"type": "SPOKEN_BY", "from": quote["natural_id"], "to": speaker})
    nodes.extend(
        {"id": pid, "type": "Person", "properties": {"name": n}} for pid, n in people.items()
    )
    return nodes, edges


def _gi_artifact(item: Any, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    item_node = _gi_item_node(item)
    graph_nodes, graph_edges = _gi_insight_graph(rows)
    nodes: List[Dict[str, Any]] = [item_node, *graph_nodes]
    edges: List[Dict[str, Any]] = list(graph_edges)
    have = {n["id"] for n in nodes}
    for row in rows:
        edges.append({"type": "HAS_INSIGHT", "from": item_node["id"], "to": row["natural_id"]})
        for mention in row.get("mentions") or []:
            target = str(mention["natural_id"])
            if target not in have:
                kind, prop = _GI_MENTIONED[mention["type"]]
                nodes.append({"id": target, "type": kind, "properties": {prop: mention["label"]}})
                have.add(target)
            edges.append({"type": mention["kind"], "from": row["natural_id"], "to": target})
    return {
        "schema_version": _GI_VERSION,
        "item_id": str(item.natural_id),
        "content_type": item.content_type,
        "nodes": nodes,
        "edges": edges,
    }


def gi_from_rows(
    conn: Connection, item_id: int, *, viewer: Viewer, shown_only: bool = True
) -> Optional[Dict[str, Any]]:
    """The item's GI 4.0 artifact from rows, or None when the item has no GI."""
    return gi_artifacts_from_rows(conn, [item_id], viewer=viewer, shown_only=shown_only).get(
        item_id
    )


def gi_artifacts_from_rows(
    conn: Connection, item_ids: Sequence[int], *, viewer: Viewer, shown_only: bool = True
) -> Dict[int, Dict[str, Any]]:
    """Each item's GI 4.0 artifact from rows, by item id, for the items with GI (``has_gi``),
    whatever their ``served``, as a file is read whatever the catalog serves; an item with GI and
    no insight the rows serve has its item node alone. One statement for the items and one per
    :data:`~podcast_scraper.db.intents.MAX_KEYS` items with GI for their insights.
    ``viewer`` is who reads (RFC-138 §3): an item in review reads only for the admin.
    ``shown_only`` is :func:`~podcast_scraper.db.intents.item_insights`' (plan row 31): the
    enrichers' input (``enrichment.rows_inputs.gi_doc``) passes False, every serving read keeps
    the shown insights."""
    from podcast_scraper.db import intents

    return _gi_artifacts(
        conn,
        item_ids,
        lambda chunk: intents.item_insights(conn, chunk, viewer=viewer, shown_only=shown_only),
    )


#: The quote fields the enrichers' GI is built from (batch 3 item 11): every one but the quote's
#: text, segment range and character span, which no enricher reads
#: (``tests/integration/enrichment/test_loaders_over_rows.py``'s ``READS``) and which are most of
#: the document's bytes.
ENRICHER_QUOTE_FIELDS = (
    "natural_id",
    "start_ms",
    "end_ms",
    "translated_from",
    "speaker_natural_id",
    "speaker",
)


def gi_enricher_artifacts_from_rows(
    conn: Connection, item_ids: Sequence[int]
) -> Dict[int, Dict[str, Any]]:
    """The enrichers' GI (``enrichment.rows_inputs``): :func:`gi_artifacts_from_rows` for the
    admin with every current insight, whose Quote nodes carry their times, speaker and
    translation and not their text or character span (:data:`ENRICHER_QUOTE_FIELDS`). The input
    fingerprints hash the whole document (``rows_inputs.gi_doc``), never this one."""
    from podcast_scraper.db import intents

    return _gi_artifacts(
        conn,
        item_ids,
        lambda chunk: intents.item_insights(
            conn,
            chunk,
            viewer=Viewer.ADMIN,
            shown_only=False,
            quote_fields=ENRICHER_QUOTE_FIELDS,
        ),
    )


def gi_clip_artifacts_from_rows(
    conn: Connection, item_ids: Sequence[int], *, viewer: Viewer
) -> Dict[int, Dict[str, Any]]:
    """:func:`gi_artifacts_from_rows` with what clip scoring reads and no more, for a reel's cold
    read of many episodes (Player's ``app_goal_reel._episode_inputs``): the shown insights from
    :func:`~podcast_scraper.db.intents.item_clip_insights`, so each Insight node carries
    ``CLIP_INSIGHT_COLUMNS`` and ``attributed``, each Quote node its text and times and its
    speaker, and the only mention edges are ``ABOUT`` (batch 3 item 40)."""
    from podcast_scraper.db import intents

    return _gi_artifacts(
        conn, item_ids, lambda chunk: intents.item_clip_insights(conn, chunk, viewer=viewer)
    )


def _gi_artifacts(
    conn: Connection,
    item_ids: Sequence[int],
    read: Callable[[List[int]], List[Dict[str, Any]]],
) -> Dict[int, Dict[str, Any]]:
    from podcast_scraper.db import intents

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
                content_items.c.type_attrs.label("item_type_attrs"),
                content_items.c.published_at,
                content_items.c.duration_s,
                sources.c.raw_feed_id,
            )
            .join(sources, sources.c.source_id == content_items.c.source_id)
            .where(content_items.c.item_id == _keys(keys), content_items.c.has_gi.is_(True))
        )
    }
    with_gi = sorted(items)
    by_item: Dict[int, List[Dict[str, Any]]] = {}
    for start in range(0, len(with_gi), intents.MAX_KEYS):
        chunk = with_gi[start : start + intents.MAX_KEYS]
        for row in read(chunk):
            by_item.setdefault(int(row["item_id"]), []).append(row)
    return {item_id: _gi_artifact(items[item_id], by_item.get(item_id, [])) for item_id in with_gi}
