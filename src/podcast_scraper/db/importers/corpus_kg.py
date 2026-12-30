"""An item's KG file as rows: its entities, ``item_entities`` and ``person_roles`` (CRFC-005 §3.4).

:func:`import_kg` reads one ``*.kg.json``, which must be KG 3.0 (every served file is since
migration 0051, and the fixtures since ``scripts/tools/rewrite_fixture_kg_v3.py``), and writes, in
the caller's transaction:

- an ``entities`` row for each Person, Organization, Topic and Object node
  (``corpus_entities.entity_row``), inserted only when its written id has none: the identity
  import, which runs after every entity-writing importer, merges them;
- ``item_entities``: a ``mentions`` row for each ``MENTIONS`` edge from an entity to the item
  (ontology v3's direction, the only one any KG file holds), a
  ``contributes_to`` row for each ``CONTRIBUTES_TO`` edge from an entity (a host or guest of the
  show), with the item's ``published_at`` and ``content_type`` copied on (§3.4, run 2), and in
  ``edge_props`` each such edge's ``properties`` as written, one element per edge in file order
  (corpus_0024: a person can be both host and guest of the show, 7 items of
  snapshot-prod-20261129);
- ``person_roles``: each Person node's ``role`` when it is one ``kg.speaker_coherence`` knows
  (host, guest, mentioned), the value ``app_momentum``'s people list reads today, and ``author``
  for a news byline: a Person whose ``PARTICIPATES_IN`` edge to the item carries
  ``role: author`` (corpus_0021);
- ``item_nodes``: every entity node, with or without an edge, with its index in the file's node
  list (the extraction lists entities strongest first, ``kg/llm_extract.py``) and its own
  properties in this item that no other row holds (``description``, ``respelled_from``: which the
  search index embeds, corpus_0019); its ``label`` or ``name``, ``slug`` and ``role`` are the
  entity's, the written id's and ``person_roles``' (corpus_0027), read back by
  ``artifacts_from_rows.kg_node_properties``;
- ``entity_identifier_claims``: each ``(scheme, value)`` an Organization node's ``identifiers``
  states, for the identity build to join by (RFC-146, I4). The values are stored as written; an
  entry kg.v3.schema.json would not take, or one too long to index, is dropped with a warning and
  the item is imported without it. An entry holding a NUL character, which no column takes, is
  dropped the same way from the node's properties too.

An item imported again is replaced, not added to: its ``item_nodes``, ``person_roles``,
``entity_identifier_claims`` and the ``item_entities`` rows this importer writes go first. The
bridge's ``about`` rows are another writer's (Common's GI sync) and stay.

A node whose id is no entity id, or that has no label, is refused with the whole item: nothing of
it is guessed. An edge naming a node the file does not hold is refused too, and so is a file that
holds one node id twice, which would leave no one position and one set of properties for it. A
file that is not KG 3.0, or a MENTIONS edge that does not run from an entity to the item, is
refused as well: no older shape is adapted (database and ingestion's census, 2026-11-29).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

from sqlalchemy import delete, func, literal, select, update
from sqlalchemy.dialects.postgresql import insert, JSONB
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_entities import entity_row, NotAnEntity, stored_node_props
from podcast_scraper.db.corpus_rows import KG_SOURCE_ATTRS, KG_SOURCE_DERIVED
from podcast_scraper.db.importers.corpus_documents import DocumentRefused
from podcast_scraper.db.schema import (
    content_items,
    entities,
    entity_identifier_claims,
    item_entities,
    item_nodes,
    person_roles,
    SCHEME_BYTES,
    sources,
    VALUE_BYTES,
)
from podcast_scraper.extensions import load_extensions
from podcast_scraper.kg.filters import topic_evidence_slug
from podcast_scraper.news_items import NEWS_ARTICLE

logger = logging.getLogger(__name__)

#: The one KG version imported (kg.v3.schema.json).
KG_VERSION = "3.0"
#: The KG 3.0 node types that are entities.
ENTITY_NODES = frozenset({"Person", "Organization", "Topic", "Object"})
#: ``item_entities.role`` of each KG edge type it keeps.
EDGE_ROLES = {"MENTIONS": "mentions", "CONTRIBUTES_TO": "contributes_to"}
#: ``kg/speaker_coherence.py`` KNOWN_ROLES (corpus_0009's ``person_roles_role_check``).
PERSON_ROLES = frozenset({"host", "guest", "mentioned"})
#: A news byline's role, carried on its ``PARTICIPATES_IN`` edge, not on the node (corpus_0021).
AUTHOR = "author"


@dataclass(frozen=True)
class KgWritten:
    """What one :func:`import_kg` wrote."""

    entities: int
    edges: int
    roles: int
    #: Edges of types no row holds, by type (``HAS_ITEM`` aside: it is rebuilt from the item and
    #: its source). Today an entity-to-entity edge (``RELATED_TO``, ``PUBLISHED_BY``): 0 in
    #: snapshot-prod-20261129, and printed when one appears rather than dropped unseen. A byline
    #: is kept as its author role only, so a byline edge with other properties counts too, as
    #: ``PARTICIPATES_IN properties``.
    unstored: Mapping[str, int] = field(default_factory=dict)


def _props(node: Mapping[str, Any]) -> dict[str, Any]:
    props = node.get("properties")
    return dict(props) if isinstance(props, Mapping) else {}


def _label(node: Mapping[str, Any]) -> str:
    props = _props(node)
    for key in ("label", "name"):
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _stated(written_id: str, node: Mapping[str, Any]) -> set[tuple[str, str]]:
    """The ``(scheme, value)`` pairs of the node's ``identifiers`` as kg.v3.schema.json has them
    (a list of objects holding a non-empty ``scheme`` and ``value`` and nothing else), as written;
    anything else is dropped with a warning."""
    stated = _props(node).get("identifiers")
    if stated is None:
        return set()
    if not isinstance(stated, list):
        logger.warning("identifiers of %s are not a list: none is taken", written_id)
        return set()
    pairs: set[tuple[str, str]] = set()
    for entry in stated:
        scheme = value = None
        if isinstance(entry, Mapping) and set(entry) == {"scheme", "value"}:
            scheme, value = entry["scheme"], entry["value"]
        if not (_claimable(scheme, SCHEME_BYTES) and _claimable(value, VALUE_BYTES)):
            logger.warning("malformed identifier of %s dropped: %.200r", written_id, entry)
            continue
        pairs.add((str(scheme), str(value)))
    return pairs


def _claimable(text: Any, size: int) -> bool:
    return isinstance(text, str) and bool(text) and len(text.encode("utf-8", "replace")) <= size


def _holds_nul(value: Any) -> bool:
    """Whether any string in ``value``, a key included, holds a NUL: neither JSONB nor text
    takes one."""
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, Mapping):
        return any(_holds_nul(k) or _holds_nul(v) for k, v in value.items())
    return isinstance(value, list) and any(_holds_nul(v) for v in value)


def _without_nul_identifiers(written_id: str, node: Mapping[str, Any]) -> Mapping[str, Any]:
    """The Organization ``node`` without the entries of its ``identifiers`` that hold a NUL, each
    dropped with :func:`_stated`'s warning; ``identifiers`` that are no list and hold one go whole.
    A NUL anywhere else in the node stays and refuses the item."""
    props = _props(node)
    stated = props.get("identifiers")
    if node.get("type") != "Organization" or not _holds_nul(stated):
        return node
    entries = stated if isinstance(stated, list) else [stated]
    for entry in entries:
        if _holds_nul(entry):
            logger.warning("malformed identifier of %s dropped: %.200r", written_id, entry)
    if isinstance(stated, list):
        props["identifiers"] = [entry for entry in stated if not _holds_nul(entry)]
    else:
        del props["identifiers"]
    return {**node, "properties": props}


def _extension_of(content_type: str) -> Optional[str]:
    """The installed extension that registers ``content_type``; None for the platform's own."""
    for extension in load_extensions():
        if any(t.name == content_type for t in extension.content_types()):
            return extension.name
    return None


def delete_claims(conn: Connection, item_id: int) -> None:
    """Every identifier claim the item made."""
    conn.execute(
        delete(entity_identifier_claims).where(entity_identifier_claims.c.item_id == item_id)
    )


def _write_claims(
    conn: Connection,
    item_id: int,
    content_type: str,
    ids: Mapping[str, int],
    rows: Mapping[str, Mapping[str, Any]],
    nodes: Mapping[str, Mapping[str, Any]],
) -> None:
    claims = [
        (written_id, scheme, value)
        for written_id in sorted(rows)
        if rows[written_id]["type"] == "org" and nodes[written_id].get("type") == "Organization"
        for scheme, value in sorted(_stated(written_id, nodes[written_id]))
    ]
    if not claims:
        return
    extension = _extension_of(content_type)
    conn.execute(
        insert(entity_identifier_claims).values(
            [
                {
                    "entity_id": ids[written_id],
                    "scheme": scheme,
                    "value": value,
                    "item_id": item_id,
                    "extension": extension,
                }
                for written_id, scheme, value in claims
            ]
        )
    )


def read_kg(path: Path) -> dict[str, Any]:
    """The KG 3.0 file at ``path``; :class:`DocumentRefused` when it cannot be read or is not 3.0
    (no older shape is adapted: nothing that is imported holds one)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DocumentRefused(f"unreadable KG {path.name}: {exc}") from exc
    if not isinstance(doc, dict):
        raise DocumentRefused(f"KG {path.name} is not an object")
    if doc.get("schema_version") != KG_VERSION:
        raise DocumentRefused(
            f"KG {path.name} is schema {doc.get('schema_version')!r}, not {KG_VERSION}"
        )
    for edge in doc.get("edges") or []:
        if isinstance(edge, Mapping) and ("source" in edge or "target" in edge):
            raise DocumentRefused(
                f"KG {path.name} is 3.0 but names an edge's ends source/target, not from/to"
            )
    return doc


def _is_byline(
    edge: Mapping[str, Any], rows: Mapping[str, Mapping[str, Any]], items: set[str]
) -> bool:
    """A news article's byline: ``PARTICIPATES_IN`` with ``role: author`` from a Person to the
    item, as ``news/graph.py`` writes it and ``news_items.item_kg`` reads it."""
    if edge.get("type") != "PARTICIPATES_IN" or edge.get("to") not in items:
        return False
    props = edge.get("properties")
    role = str((props if isinstance(props, Mapping) else {}).get("role") or "").strip().lower()
    row = rows.get(str(edge.get("from")))
    return role == AUTHOR and row is not None and row["type"] == "person"


def _feed_attrs(nodes: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The news feed's own attributes its Source node states, under their ``sources.type_attrs``
    keys (``corpus_rows.KG_SOURCE_ATTRS``), each as written; a property that is neither one of
    them nor derived refuses the file."""
    found = [n for n in nodes.values() if n.get("type") == "Source"]
    if len(found) > 1:
        raise DocumentRefused(f"KG holds {len(found)} Source nodes")
    if not found:
        return {}
    props = found[0].get("properties")
    props = props if isinstance(props, Mapping) else {}
    unknown = sorted(set(props) - set(KG_SOURCE_ATTRS) - KG_SOURCE_DERIVED)
    if unknown:
        raise DocumentRefused(f"KG Source node {found[0]['id']} holds {unknown}: no feed attribute")
    return {KG_SOURCE_ATTRS[k]: v for k, v in props.items() if k in KG_SOURCE_ATTRS}


def _write_feed_attrs(conn: Connection, item_id: int, feed: Mapping[str, Any]) -> None:
    """Merge ``feed`` into the item's source's ``type_attrs``; a source that holds it already is
    left as it is."""
    stated = literal(dict(feed), JSONB)
    conn.execute(
        update(sources)
        .where(
            sources.c.source_id
            == select(content_items.c.source_id)
            .where(content_items.c.item_id == item_id)
            .scalar_subquery(),
            ~sources.c.type_attrs.contains(stated),
        )
        .values(type_attrs=sources.c.type_attrs.op("||")(stated), updated_at=func.now())
    )


def import_kg(
    conn: Connection,
    item_id: int,
    kg: Mapping[str, Any],
    *,
    published_at: Optional[datetime],
    content_type: str,
) -> KgWritten:
    """Write the entities, ``item_entities`` and ``person_roles`` of ``kg`` (KG 3.0) for the item
    ``item_id``, and a news item's feed attributes into its source's ``type_attrs``; returns what
    was written."""
    nodes: dict[str, Mapping[str, Any]] = {}
    position: dict[str, int] = {}
    for index, node in enumerate(kg.get("nodes") or []):
        if not isinstance(node, Mapping) or not node.get("id"):
            continue
        if node["id"] in nodes:
            raise DocumentRefused(f"KG node {node['id']} is in the file twice")
        nodes[node["id"]] = _without_nul_identifiers(str(node["id"]), node)
        position[node["id"]] = index
    rows: dict[str, dict[str, Any]] = {}
    for written_id, node in nodes.items():
        if node.get("type") not in ENTITY_NODES:
            continue
        try:
            rows[written_id] = entity_row(written_id, _label(node), topic_evidence_slug(node))
        except NotAnEntity as exc:
            raise DocumentRefused(f"KG node {exc}") from exc

    edges: dict[tuple[str, str], list[dict[str, Any]]] = {}
    unstored: Counter[str] = Counter()
    # The item is the file's ContentItem node: its id is the root ``item_id`` with the type's
    # prefix (``episode:...``), so the root value is not compared.
    items = {i for i, n in nodes.items() if n.get("type") == "ContentItem"}
    authors: set[tuple[str, str]] = set()
    for edge in kg.get("edges") or []:
        if not isinstance(edge, Mapping):
            continue
        if _is_byline(edge, rows, items):
            authors.add((str(edge["from"]), AUTHOR))
            if set(edge.get("properties") or {}) - {"role"}:
                unstored[f"{edge['type']} properties"] += 1
            continue
        role = EDGE_ROLES.get(str(edge.get("type")))
        if role is None:
            if edge.get("type") != "HAS_ITEM":
                unstored[str(edge.get("type"))] += 1
            continue
        source, target = edge.get("from"), edge.get("to")
        if source not in nodes or target not in nodes:
            raise DocumentRefused(f"KG edge {source} -> {target} names a node the file lacks")
        # Ontology v3: MENTIONS runs from an entity to the item, and no file holds another shape.
        if role == "mentions" and (source not in rows or target not in items):
            raise DocumentRefused(
                f"KG MENTIONS {source} -> {target} is not from an entity to the item"
            )
        if source not in rows:
            unstored[str(edge.get("type"))] += 1
            continue
        props = edge.get("properties")
        edges.setdefault((source, role), []).append(
            dict(props) if isinstance(props, Mapping) else {}
        )

    roles: set[tuple[str, str]] = set(authors)
    for written_id, row in rows.items():
        props = nodes[written_id].get("properties")
        role = str((props or {}).get("role") or "").strip().lower()
        if row["type"] == "person" and role in PERSON_ROLES:
            roles.add((written_id, role))

    feed = _feed_attrs(nodes) if content_type == NEWS_ARTICLE else {}
    if feed:
        _write_feed_attrs(conn, item_id, feed)
    conn.execute(delete(item_nodes).where(item_nodes.c.item_id == item_id))
    conn.execute(delete(person_roles).where(person_roles.c.item_id == item_id))
    delete_claims(conn, item_id)
    conn.execute(
        delete(item_entities).where(
            item_entities.c.item_id == item_id,
            item_entities.c.role.in_(sorted(EDGE_ROLES.values())),
        )
    )
    if not rows:
        return KgWritten(0, 0, 0, dict(unstored))
    inserted = conn.execute(
        insert(entities)
        .values(list(rows.values()))
        .on_conflict_do_nothing(index_elements=["natural_id"])
        .returning(entities.c.entity_id)
    ).all()
    ids = dict(
        conn.execute(
            select(entities.c.natural_id, entities.c.entity_id).where(
                entities.c.natural_id.in_(sorted(rows))
            )
        ).all()
    )
    conn.execute(
        insert(item_nodes).values(
            [
                {
                    "item_id": item_id,
                    "entity_id": ids[written_id],
                    "position": position[written_id],
                    "props": stored_node_props(_props(nodes[written_id]), written_id),
                }
                for written_id in sorted(rows)
            ]
        )
    )
    _write_claims(conn, item_id, content_type, ids, rows, nodes)
    if edges:
        conn.execute(
            insert(item_entities)
            .values(
                [
                    {
                        "item_id": item_id,
                        "entity_id": ids[written_id],
                        "role": role,
                        "published_at": published_at,
                        "content_type": content_type,
                        "edge_props": edges[(written_id, role)],
                    }
                    for written_id, role in sorted(edges)
                ]
            )
            .on_conflict_do_nothing()
        )
    if roles:
        conn.execute(
            insert(person_roles)
            .values(
                [
                    {"item_id": item_id, "person_id": ids[written_id], "role": role}
                    for written_id, role in sorted(roles)
                ]
            )
            .on_conflict_do_nothing()
        )
    return KgWritten(len(inserted), len(edges), len(roles), dict(unstored))
