"""The shown news items of a corpus, for every reader of them (News 1.0, RFC-134 §10; UXS-019).

Every item goes through :func:`podcast_scraper.news_items.served_items`, so an item whose
``serveable`` is ``none`` never appears and nothing here carries the article body (ADR-179).

This module imports no fastapi: the Player's board summarizer runs the cluster cards' news path
(:func:`podcast_scraper.server.relational_view._with_news`) in public's pipeline-llm image, which
has none. The routes in :mod:`podcast_scraper.server.routes.corpus_news` import from here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from podcast_scraper import perf_cache
from podcast_scraper.news_items import item_kg, kg_nodes, served_items, served_items_from_rows
from podcast_scraper.publishers import load_registry, registry_path

_NS = "news_served_items"
_TOKEN_BITS = (1 << 52) - 1


def _news_token(root: Path) -> float:
    """What the news caches are valid for: the corpus token (an ingest moves it), the newest
    ``metadata/`` folder of any news run (the writer replaces a metadata file by renaming a new one
    into place, which moves its folder's time, so one item's rights changing shows here), and the
    publisher registry file. Stats one folder per run, not one file per item.

    The three are combined by hash, not ``max``: served from rows the corpus token is a hash of
    the rows, not a time, and the largest value would hide a newer folder time."""
    stamps: list[float] = []
    for meta in (root / "sources" / "news_article").glob("*/*/metadata"):
        try:
            stamps.append(meta.stat().st_mtime)
        except OSError:
            continue
    try:
        stamps.append(registry_path().stat().st_mtime)
    except OSError:
        pass
    newest = max(stamps) if stamps else -1.0
    return float(hash((perf_cache.corpus_mtime(root), newest)) & _TOKEN_BITS)


def _from_rows() -> bool:
    from podcast_scraper.db.settings import corpus_served_from_rows

    return corpus_served_from_rows()


def _rows_token(root: Path) -> float:
    """Served from rows: the corpus token (a hash of the rows) and the publisher registry file."""
    try:
        registry = registry_path().stat().st_mtime
    except OSError:
        registry = -1.0
    return float(hash((perf_cache.corpus_mtime(root), registry)) & _TOKEN_BITS)


def _token(root: Path) -> float:
    return _rows_token(root) if _from_rows() else _news_token(root)


def _served_rows(root: Path) -> Dict[str, Any]:
    """Served from rows: the served news items (``items``) and their row ids by item id
    (``ids``), cached on :func:`_rows_token`."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import served_news_items

    def _read() -> Dict[str, Any]:
        with read_connection(corpus_ro_engine()) as conn:
            rows = served_news_items(conn)
        return {
            "items": served_items_from_rows(rows, load_registry()),
            "ids": {r["natural_id"]: int(r["item_id"]) for r in rows},
        }

    found: Dict[str, Any] = perf_cache.get_or_compute(
        _NS + "_rows", str(root), _rows_token(root), _read
    )
    return found


def cached_served_items(root: Path) -> List[Dict[str, Any]]:
    """:func:`served_items` for ``root``, cached until a news item or the registry changes
    (:func:`_news_token`); served from rows, the same items built from the rows."""
    if _from_rows():
        rows_items: List[Dict[str, Any]] = _served_rows(root)["items"]
        return rows_items
    items: List[Dict[str, Any]] = perf_cache.get_or_compute(
        _NS,
        str(root),
        _news_token(root),
        lambda: served_items(root, load_registry()),
    )
    return items


def _kg_nodes_from_rows(root: Path, item_ids: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Served from rows: each of these served items' KG nodes, by item id, from its KG rows."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    ids = _served_rows(root)["ids"]
    wanted = {ids[i]: i for i in item_ids if i in ids}
    with read_connection(corpus_ro_engine()) as conn:
        arts = kg_artifacts_from_rows(conn, sorted(wanted))
    return {item_id: kg_nodes(arts.get(row_id) or {}) for row_id, item_id in wanted.items()}


def served_item_kg(root: Path, item: Dict[str, Any]) -> Dict[str, Any]:
    """A served item's KG as :func:`item_kg` gives it; served from rows, its nodes from its KG
    rows and no file path."""
    if _from_rows():
        nodes = _kg_nodes_from_rows(root, [item["item_id"]]).get(item["item_id"], [])
        return {"kg_relative_path": None, "kg_nodes": nodes}
    return item_kg(root, item["metadata_relative_path"])


def _node_index(root: Path) -> Dict[str, Dict[str, Optional[str]]]:
    """KG node id -> {item_id: the node's role in it} for the shown news items naming it (topics,
    people, organisations, objects); the role is ``author`` for a byline author, else ``None``."""
    index: Dict[str, Dict[str, Optional[str]]] = {}
    items = cached_served_items(root)
    from_rows = _kg_nodes_from_rows(root, [i["item_id"] for i in items]) if _from_rows() else None
    for item in items:
        nodes = (
            from_rows.get(item["item_id"], [])
            if from_rows is not None
            else item_kg(root, item["metadata_relative_path"])["kg_nodes"]
        )
        for node in nodes:
            roles = index.setdefault(str(node["id"]), {})
            role = node.get("role")
            roles[item["item_id"]] = roles.get(item["item_id"]) or (role if role else None)
    return index


def news_items_naming(root: Path, node_id: str) -> List[Dict[str, Any]]:
    """The shown news items whose KG names ``node_id``, newest first (cached per corpus), each
    with ``node_role``: the node's role in that item (``author`` when it wrote it, else ``None``).
    """
    index: Dict[str, Dict[str, Optional[str]]] = perf_cache.get_or_compute(
        _NS + "_nodes", str(root), _token(root), lambda: _node_index(root)
    )
    roles = index.get(node_id, {})
    return [
        {**i, "node_role": roles[i["item_id"]]}
        for i in cached_served_items(root)
        if i["item_id"] in roles
    ]


#: Where the themes keep their members' ``news_item_ids`` (Common's piece A), under ``data``: the
#: one per-topic source of news, which storylines read too (``_storyline_item_ids``).
_THEMES_FILE = "search/topic_clusters.json"


def _holder_from_rows(root: Path, kind: str) -> Dict[str, Any]:
    """Served from rows, the groupings of ``kind`` in the file's shape this module walks: each
    cluster's id, its members (``topic_id``, ``news_item_ids``) in their stored order and a
    theme's ``news_members`` (kept in ``detail``), in the file's cluster order."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import clusters_of_kind

    def _read() -> Dict[str, Any]:
        with read_connection(corpus_ro_engine()) as conn:
            found = clusters_of_kind(conn, kind)
        return {
            "clusters": [
                {
                    **(c.get("detail") or {}),
                    "graph_compound_parent_id": c["natural_id"],
                    "members": c["members"],
                }
                for c in found
            ]
        }

    holder: Dict[str, Any] = perf_cache.get_or_compute(
        _NS + "_groupings", f"{root}::{kind}", perf_cache.corpus_mtime(root), _read
    )
    return holder


def _holder(root: Path, relpath: str, kind: str) -> Dict[str, Any]:
    """The groupings file's clusters holder (``data``, or the document itself); served from rows,
    :func:`_holder_from_rows`."""
    if _from_rows():
        return _holder_from_rows(root, kind)
    from podcast_scraper.server.corpus_access import cached_json_artifact

    doc = cached_json_artifact(root, relpath) or {}
    data = doc.get("data")
    return data if isinstance(data, dict) else doc


def _cluster_item_ids(root: Path, cluster_id: str) -> List[str]:
    """A theme's (``tc:``) members' ``news_item_ids``."""
    holder = _holder(root, _THEMES_FILE, "theme")
    ids: Dict[str, None] = {}
    for cluster in holder.get("clusters") or []:
        if not isinstance(cluster, dict) or cluster.get("graph_compound_parent_id") != cluster_id:
            continue
        # Podcast topics (members) and news-only topics that joined by meaning (news_members,
        # themes schema 3) both carry news_item_ids.
        for member in [*(cluster.get("members") or []), *(cluster.get("news_members") or [])]:
            if isinstance(member, dict):
                for item_id in member.get("news_item_ids") or []:
                    if isinstance(item_id, str) and item_id:
                        ids[item_id] = None
    return list(ids)


def _item_ids_by_topic(root: Path) -> Dict[str, List[str]]:
    """``topic_id -> news_item_ids`` from the themes file, the one per-topic source of news."""
    holder = _holder(root, _THEMES_FILE, "theme")
    by_topic: Dict[str, Dict[str, None]] = {}
    for cluster in holder.get("clusters") or []:
        if not isinstance(cluster, dict):
            continue
        for member in [*(cluster.get("members") or []), *(cluster.get("news_members") or [])]:
            if not isinstance(member, dict) or not isinstance(member.get("topic_id"), str):
                continue
            ids = by_topic.setdefault(member["topic_id"], {})
            for item_id in member.get("news_item_ids") or []:
                if isinstance(item_id, str) and item_id:
                    ids[item_id] = None
    return {topic: list(ids) for topic, ids in by_topic.items()}


#: The storylines' membership (Common's theme-clusters enrichment, under ``data``).
_STORYLINES_FILE = "enrichments/topic_theme_clusters.json"


def _storyline_topics(root: Path, storyline_id: str) -> List[str]:
    """The member topics of *storyline_id*, read as Common's ``storyline_map_by_topic`` reads them
    (each member's ``topic_id``; a topic in two storylines belongs to the last), so the set is the
    one ``relational_view._build_cluster_card`` walks for the episodes, without needing Common
    installed."""
    holder = _holder(root, _STORYLINES_FILE, "storyline")
    owner: Dict[str, str] = {}
    for cluster in holder.get("clusters") or []:
        gpid = cluster.get("graph_compound_parent_id") if isinstance(cluster, dict) else None
        if not isinstance(gpid, str) or not gpid.strip():
            continue
        for member in cluster.get("members") or []:
            tid = member.get("topic_id") if isinstance(member, dict) else None
            if isinstance(tid, str) and tid.strip():
                owner[tid.strip()] = gpid.strip()
    return [topic for topic, sid in owner.items() if sid == storyline_id]


def _storyline_item_ids(root: Path, storyline_id: str) -> List[str]:
    """A storyline's articles by the rule its episodes and top voices follow (next-cycle item 25,
    the operator 2026-11-24: one rule for everything a storyline shows): the union over its member
    topics of each topic's articles from the themes file. The storyline file's own
    ``news_item_ids`` covered 45 articles on prod against 253 for the same topics there."""
    by_topic = _item_ids_by_topic(root)
    ids: Dict[str, None] = {}
    for topic_id in _storyline_topics(root, storyline_id):
        for item_id in by_topic.get(topic_id, []):
            ids[item_id] = None
    return list(ids)


def news_items_in_cluster(root: Path, cluster_id: str) -> List[Dict[str, Any]]:
    """The shown news items of a theme (``tc:``) or storyline (``thc:``), newest first: a theme's
    members' ``news_item_ids``; a storyline's member topics' articles (``_storyline_item_ids``). A
    ``serveable: none`` item is never among them."""
    if cluster_id.startswith("thc:"):
        wanted = set(_storyline_item_ids(root, cluster_id))
    else:
        wanted = set(_cluster_item_ids(root, cluster_id))
    return [i for i in cached_served_items(root) if i["item_id"] in wanted]


def corpus_has_news(root: Path) -> bool:
    """Whether the corpus holds a news item some surface may show."""
    return bool(cached_served_items(root))
