"""The shown news items of a corpus, for every reader of them (News 1.0, RFC-134 §10; UXS-019).

Every item goes through :func:`podcast_scraper.news_items.served_items`, so an item whose
``serveable`` is ``none`` never appears and nothing here carries the article body (ADR-179).

This module imports no fastapi: the Player's board summarizer runs the cluster cards' news path
(:func:`podcast_scraper.server.relational_view._with_news`) in public's pipeline-llm image, which
has none. The routes in :mod:`podcast_scraper.server.routes.corpus_news` import from here.

Who sees what (RFC-138 §3): served from rows, the cache holds every served item with its
``audience``, and each reader takes a required ``viewer``; a ``Viewer.PUBLIC`` reader gets the
``public`` items only. Files have no audience: every item read from files is public.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.news_items import item_kg, kg_nodes, served_items, served_items_from_rows
from podcast_scraper.publishers import load_registry, registry_path
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.catalog_cache import _TokenHold

_NS = "news_served_items"
_TOKEN_BITS = (1 << 52) - 1
_HOLDS: Dict[Tuple[str, str, str], Any] = {}
_HOLDS_LOCK = threading.Lock()


def _held(root: Path, read: Callable[[Path], float]) -> float:
    """``read(root)``, reused as the catalog token is (``catalog_cache._TokenHold``: within one
    request or one ``perf_cache.fresh()`` block, never across requests, so a rights change is
    served from the very next request). Read on every call, the news token globbed every news
    run's folder several times a request (6.7% of the api's CPU under 32 clients) and the rows
    token stat'ed the registry file (Player's sampler, 2026-12-18). Keyed by the registry's path
    as well, which the tokens hash."""
    key = (str(root), read.__name__, str(registry_path()))
    with _HOLDS_LOCK:
        hold = _HOLDS.get(key)
        if hold is None:
            hold = _HOLDS[key] = _TokenHold(lambda: read(root), catalog_cache.TOKEN_HOLD_S)
    return float(hold())


def _news_token(root: Path) -> float:
    """What the news caches are valid for: the corpus token (an ingest moves it), the newest
    ``metadata/`` folder of any news run (the writer replaces a metadata file by renaming a new one
    into place, which moves its folder's time, so one item's rights changing shows here), and the
    publisher registry file. Stats one folder per run, not one file per item.

    The three are combined by hash, not ``max``: served from rows the corpus token is a hash of
    the rows, not a time, and the largest value would hide a newer folder time. The registry's path
    is in the hash too: a registry file older than the folders is hidden by ``max``, and the items
    a reader cached under another registry (the KG index reads them for every corpus) would be
    served as these."""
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
    return float(hash((perf_cache.corpus_mtime(root), newest, str(registry_path()))) & _TOKEN_BITS)


def _from_rows() -> bool:
    from podcast_scraper.db.settings import corpus_served_from_rows

    return corpus_served_from_rows()


def _rows_token(root: Path) -> float:
    """Served from rows: the corpus token (a hash of the rows) and the publisher registry file, its
    path and its time."""
    try:
        registry = registry_path().stat().st_mtime
    except OSError:
        registry = -1.0
    return float(
        hash((perf_cache.corpus_mtime(root), registry, str(registry_path()))) & _TOKEN_BITS
    )


def _token(root: Path) -> float:
    return _held(root, _rows_token if _from_rows() else _news_token)


def _logo_route(org_id: str) -> str:
    """The organisation logo route player-api serves (plan row 26, Player 1.2)."""
    return f"/api/app/organizations/{org_id}/logo"


def _served_rows(root: Path) -> Dict[str, Any]:
    """Served from rows: every served news item (``items``, each with its ``audience``) and their
    row ids by item id (``ids``), cached on :func:`_rows_token`. A publisher whose organisation
    has a registered logo carries ``icon_url`` (plan row 26)."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import entity_assets, served_news_items

    def _read() -> Dict[str, Any]:
        with read_connection(corpus_ro_engine()) as conn:
            rows = served_news_items(conn, viewer=Viewer.ADMIN)
            items = served_items_from_rows(rows, load_registry())
            audiences = {r["natural_id"]: r.get("audience") for r in rows}
            publishers = {i["publisher"]["id"] for i in items if i.get("publisher")}
            logos = entity_assets(conn, "logo", publishers)
        for item in items:
            item["audience"] = audiences.get(item["item_id"]) or "review"
            pub = item.get("publisher")
            if pub and pub["id"] in logos:
                item["publisher"] = {**pub, "icon_url": _logo_route(pub["id"])}
        return {"items": items, "ids": {r["natural_id"]: int(r["item_id"]) for r in rows}}

    found: Dict[str, Any] = perf_cache.get_or_compute(
        _NS + "_rows", str(root), _held(root, _rows_token), _read
    )
    return found


def cached_served_items(root: Path, *, viewer: Viewer) -> List[Dict[str, Any]]:
    """:func:`served_items` for ``root`` that ``viewer`` may see, cached until a news item or the
    registry changes (:func:`_news_token`); served from rows, the same items built from the
    rows."""
    if _from_rows():
        if viewer.sees_review:
            rows_items: List[Dict[str, Any]] = _served_rows(root)["items"]
            return rows_items
        # Cached with the rows: filtered on every call, each reader of a listener's list paid a
        # pass over every served item, and a cache keyed on the list never hit (prod 2026-12-22).
        # The rows are read inside the build, after the token: rows read before it could be older
        # than the token they would be stored under.
        public: List[Dict[str, Any]] = perf_cache.get_or_compute(
            _NS + "_public",
            str(root),
            _held(root, _rows_token),
            lambda: [i for i in _served_rows(root)["items"] if i.get("audience") == "public"],
        )
        return public
    items: List[Dict[str, Any]] = perf_cache.get_or_compute(
        _NS,
        str(root),
        _held(root, _news_token),
        lambda: served_items(root, load_registry()),
    )
    return items


def _kg_nodes_from_rows(root: Path, item_ids: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Served from rows: each of these served items' KG nodes, by item id, from its KG rows: its
    entity nodes and bylines alone (``kg_nodes_from_rows``, ``kg_authors_from_rows``), all
    :func:`kg_nodes` reads of the artifact. The whole artifacts were 6.2 of the KG index's 25 s
    on the rehearsal clone (row 1, 2026-12-26)."""
    from podcast_scraper.db.artifacts_from_rows import kg_authors_from_rows, kg_nodes_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    ids = _served_rows(root)["ids"]
    wanted = {ids[i]: i for i in item_ids if i in ids}
    with read_connection(corpus_ro_engine()) as conn:
        nodes = kg_nodes_from_rows(conn, sorted(wanted), _KG_KINDS)
        authors = kg_authors_from_rows(conn, sorted(wanted))
    return {
        item_id: kg_nodes(_listed(nodes.get(row_id, []), authors.get(row_id, [])))
        for row_id, item_id in wanted.items()
    }


#: The entity kinds whose nodes :func:`kg_nodes` lists (``news_items._KG_LISTED``).
_KG_KINDS = ("topic", "person", "org", "object")


def _listed(nodes: List[Dict[str, Any]], authors: List[str]) -> Dict[str, Any]:
    """An artifact holding what :func:`kg_nodes` reads: these nodes and a ``PARTICIPATES_IN``
    ``author`` edge from each byline author."""
    edges = [
        {"type": "PARTICIPATES_IN", "from": a, "properties": {"role": "author"}} for a in authors
    ]
    return {"nodes": nodes, "edges": edges}


def served_kg_row_id(root: Path, relpath: str, *, viewer: Viewer) -> Optional[int]:
    """Served from rows: the row id of the news item ``viewer`` may see whose KG is at
    ``relpath``, its ``metadata_relative_path`` with ``.kg.json``; None for any other path, a
    withheld item's included."""
    served = _served_rows(root)
    for item in cached_served_items(root, viewer=viewer):
        meta = str(item.get("metadata_relative_path") or "")
        if (
            meta.endswith(".metadata.json")
            and meta[: -len(".metadata.json")] + ".kg.json" == relpath
        ):
            row_id: Optional[int] = served["ids"].get(item["item_id"])
            return row_id
    return None


def served_item_kg(root: Path, item: Dict[str, Any]) -> Dict[str, Any]:
    """A served item's KG as :func:`item_kg` gives it; served from rows, its nodes from its KG
    rows and no file path."""
    if _from_rows():
        nodes = _kg_nodes_from_rows(root, [item["item_id"]]).get(item["item_id"], [])
        return {"kg_relative_path": None, "kg_nodes": nodes}
    return item_kg(root, item["metadata_relative_path"])


def items_with_nodes(
    root: Path, *, viewer: Viewer
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Each shown news item ``viewer`` may see with the topics, people, organisations and objects
    its KG names (``id``, ``type``, ``label``, and ``role`` ``author`` for a byline author), in
    :func:`cached_served_items` order."""
    items = cached_served_items(root, viewer=viewer)
    from_rows = _kg_nodes_from_rows(root, [i["item_id"] for i in items]) if _from_rows() else None
    return [
        (
            item,
            (
                from_rows.get(item["item_id"], [])
                if from_rows is not None
                else item_kg(root, item["metadata_relative_path"])["kg_nodes"]
            ),
        )
        for item in items
    ]


def entity_items(root: Path, *, viewer: Viewer) -> List[Tuple[str, Dict[str, Any]]]:
    """``(item id, KG artifact)`` of each shown news item ``viewer`` may see, read as an episode's
    KG is: the nodes it names with their labels, a byline author kept with ``role`` ``author`` (the
    entity readers leave authors out by role, RFC-139 §5) and the article's own publisher left out,
    since every article of a publisher would name it (RFC-139 §5, the operator 2026-12-11)."""
    return [
        (item["item_id"], _entity_artifact(item, nodes))
        for item, nodes in items_with_nodes(root, viewer=viewer)
    ]


def entity_items_naming(
    conn: Any,
    natural_ids: List[str],
    nodes_of: Dict[str, List[Dict[str, Any]]],
    *,
    viewer: Viewer,
) -> List[Tuple[str, Dict[str, Any]]]:
    """:func:`entity_items` of the shown news items ``viewer`` may see that name these written
    ids' canonical groups (``intents.served_news_items_naming``), each with only the nodes
    ``nodes_of`` gives for it (item id to nodes as :func:`kg_nodes` lists them): a job's few
    entities without every served item. Each item is built and shown as :func:`cached_served_items`
    builds and shows it, read for the admin and kept for ``viewer`` by its ``audience``; an item
    ``nodes_of`` has no nodes for is left out. One statement."""
    from podcast_scraper.db.intents import served_news_items_naming

    rows = served_news_items_naming(conn, natural_ids, viewer=Viewer.ADMIN)
    out = []
    for item in _shown_to(rows, viewer):
        nodes = nodes_of.get(item["item_id"])
        if nodes:
            out.append((item["item_id"], _entity_artifact(item, nodes)))
    return out


def served_items_of(conn: Any, item_ids: List[str], *, viewer: Viewer) -> List[Dict[str, Any]]:
    """:func:`cached_served_items`' items of these ids (the file's ``item_id``) that ``viewer``
    may see, newest first: a cluster's few articles without every served item. One statement per
    ``intents.MAX_KEYS`` ids."""
    from podcast_scraper.db.intents import MAX_KEYS, served_news_items_of

    keys = list(dict.fromkeys(item_ids))
    rows: List[Dict[str, Any]] = []
    for start in range(0, len(keys), MAX_KEYS):
        rows += served_news_items_of(conn, keys[start : start + MAX_KEYS], viewer=Viewer.ADMIN)
    return _shown_to(rows, viewer)


def _shown_to(rows: List[Dict[str, Any]], viewer: Viewer) -> List[Dict[str, Any]]:
    """The served news rows as :func:`cached_served_items` builds them (read for the admin) and
    shows them to ``viewer``: an item not public is the admin's alone."""
    audiences = {r["natural_id"]: r.get("audience") for r in rows}
    return [
        item
        for item in served_items_from_rows(rows, load_registry())
        if viewer.sees_review or (audiences.get(item["item_id"]) or "review") == "public"
    ]


def _entity_artifact(item: Dict[str, Any], nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The KG artifact :func:`entity_items` gives a news item: its nodes with their labels, a
    byline author's ``role`` ``author``, and the item's own publisher left out."""
    publisher = publisher_id(item)
    return {
        "nodes": [
            {
                "id": n["id"],
                "type": n["type"],
                "properties": {
                    "label": n["label"],
                    **({"role": "author"} if n.get("role") == "author" else {}),
                },
            }
            for n in nodes
            if n["id"] != publisher
        ]
    }


def _node_index(root: Path) -> Dict[str, Dict[str, Optional[str]]]:
    """KG node id -> {item_id: the node's role in it} for the shown news items naming it (topics,
    people, organisations, objects); the role is ``author`` for a byline author, else ``None``."""
    index: Dict[str, Dict[str, Optional[str]]] = {}
    # Every served item: the index is shared by both classes; each reader keeps what its viewer
    # may see (news_items_naming).
    for item, nodes in items_with_nodes(root, viewer=Viewer.ADMIN):
        for node in nodes:
            roles = index.setdefault(str(node["id"]), {})
            role = node.get("role")
            roles[item["item_id"]] = roles.get(item["item_id"]) or (role if role else None)
    return index


def news_items_naming(root: Path, node_id: str, *, viewer: Viewer) -> List[Dict[str, Any]]:
    """The news items ``viewer`` may see whose KG names ``node_id``, newest first (cached per
    corpus), each with ``node_role``: the node's role in that item (``author`` when it wrote it,
    else ``None``)."""
    index: Dict[str, Dict[str, Optional[str]]] = perf_cache.get_or_compute(
        _NS + "_nodes", str(root), _token(root), lambda: _node_index(root)
    )
    roles = index.get(node_id, {})
    return [
        {**i, "node_role": roles[i["item_id"]]}
        for i in cached_served_items(root, viewer=viewer)
        if i["item_id"] in roles
    ]


def publisher_id(item: Dict[str, Any]) -> Optional[str]:
    """The served item's publisher's registry id (an ``org:`` node of its KG), or None."""
    pub = item.get("publisher") or {}
    return pub.get("id") if isinstance(pub, dict) else None


def articles_naming(root: Path, node_ids: List[str], *, viewer: Viewer) -> List[Dict[str, Any]]:
    """The news items ``viewer`` may see whose KG names any of ``node_ids`` other than as a
    byline author or as the item's own publisher, newest first, each once: what an entity card
    lists as its articles."""
    wanted: Dict[str, Dict[str, Any]] = {}
    for node_id in dict.fromkeys(node_ids):
        for item in news_items_naming(root, node_id, viewer=viewer):
            if item.get("node_role") != "author" and node_id != publisher_id(item):
                wanted.setdefault(item["item_id"], item)
    return [
        wanted[i["item_id"]]
        for i in cached_served_items(root, viewer=viewer)
        if i["item_id"] in wanted
    ]


def node_label(root: Path, node_id: str, item_ids: List[str]) -> Optional[str]:
    """``node_id``'s label as the first of ``item_ids`` naming it writes it; None if none does."""
    if not item_ids:
        return None
    if _from_rows():
        by_item = _kg_nodes_from_rows(root, item_ids)
    else:
        # Files: every item is public; the caller chose ``item_ids`` among what it may see.
        items = {i["item_id"]: i for i in cached_served_items(root, viewer=Viewer.PUBLIC)}
        by_item = {
            i: item_kg(root, items[i]["metadata_relative_path"])["kg_nodes"]
            for i in item_ids
            if i in items
        }
    for item_id in item_ids:
        for node in by_item.get(item_id, []):
            if node.get("id") == node_id and node.get("label"):
                return str(node["label"])
    return None


#: Where the themes keep their members' ``news_item_ids`` (Common's piece A), under ``data``.
_THEMES_FILE = "search/topic_clusters.json"


def _holder(root: Path, relpath: str, kind: str) -> Dict[str, Any]:
    """The groupings file's clusters holder (``data``, or the document itself); served from rows,
    ``corpus_access.groupings_from_rows``."""
    from podcast_scraper.server.corpus_access import cached_json_artifact, groupings_from_rows

    if _from_rows():
        return groupings_from_rows(root, kind)

    doc = cached_json_artifact(root, relpath) or {}
    data = doc.get("data")
    return data if isinstance(data, dict) else doc


def _cluster_item_ids(root: Path, cluster_id: str) -> List[str]:
    """A theme's (``tc:``) members' ``news_item_ids``."""
    return _theme_items(root).get(cluster_id, [])


def _theme_items(root: Path) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = perf_cache.get_or_compute(
        _NS + "_theme_items",
        str(root),
        perf_cache.corpus_mtime(root),
        lambda: _every_cluster_item_ids(root),
    )
    return found


def _every_cluster_item_ids(root: Path) -> Dict[str, List[str]]:
    """Every theme's members' ``news_item_ids``, read in one pass: scanned per theme, a rail asking
    for each of its themes scanned every theme for each (prod 2026-12-22)."""
    holder = _holder(root, _THEMES_FILE, "theme")
    out: Dict[str, List[str]] = {}
    for cluster in holder.get("clusters") or []:
        if not isinstance(cluster, dict) or not cluster.get("graph_compound_parent_id"):
            continue
        ids = dict.fromkeys(out.get(str(cluster["graph_compound_parent_id"]), []))
        # Podcast topics (members) and news-only topics that joined by meaning (news_members,
        # themes schema 3) both carry news_item_ids.
        for member in [*(cluster.get("members") or []), *(cluster.get("news_members") or [])]:
            if isinstance(member, dict):
                for item_id in member.get("news_item_ids") or []:
                    if isinstance(item_id, str) and item_id:
                        ids[item_id] = None
        out[str(cluster["graph_compound_parent_id"])] = list(ids)
    return out


#: The storylines' membership (Common's theme-clusters enrichment, under ``data``).
_STORYLINES_FILE = "enrichments/topic_theme_clusters.json"


def _storyline_item_ids(root: Path, storyline_id: str) -> List[str]:
    """A storyline's articles: its scored set, the keys of its ``news_scores`` (plan row 30 P2,
    operator 2026-12-02). It replaces the 2026-11-24 union over the member topics' articles for
    news only, which brought off-subject news in through one peripheral topic (l3-review W1);
    a storyline's episodes and voices keep that rule."""
    return _storyline_items(root).get(storyline_id, [])


def _storyline_items(root: Path) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = perf_cache.get_or_compute(
        _NS + "_storyline_items",
        str(root),
        perf_cache.corpus_mtime(root),
        lambda: _every_storyline_item_ids(root),
    )
    return found


def _every_storyline_item_ids(root: Path) -> Dict[str, List[str]]:
    """Every storyline's scored articles, read in one pass (the first cluster of an id wins)."""
    holder = _holder(root, _STORYLINES_FILE, "storyline")
    out: Dict[str, List[str]] = {}
    for cluster in holder.get("clusters") or []:
        if not isinstance(cluster, dict) or not cluster.get("graph_compound_parent_id"):
            continue
        scores = cluster.get("news_scores")
        out.setdefault(
            str(cluster["graph_compound_parent_id"]),
            [k for k in scores if isinstance(k, str)] if isinstance(scores, dict) else [],
        )
    return out


def news_items_in_cluster(root: Path, cluster_id: str, *, viewer: Viewer) -> List[Dict[str, Any]]:
    """The news items ``viewer`` may see of a theme (``tc:``) or storyline (``thc:``), newest
    first: a theme's members' ``news_item_ids``; a storyline's scored set
    (``_storyline_item_ids``). A ``serveable: none`` item is never among them."""
    if cluster_id.startswith("thc:"):
        wanted = _storyline_item_ids(root, cluster_id)
    else:
        wanted = _cluster_item_ids(root, cluster_id)
    # The cluster's few ids looked up, not every served item scanned for each cluster.
    position = _served_position(root, viewer)
    return _in_served_order(wanted, position)


def news_items_in_clusters(
    root: Path, cluster_ids: Iterable[str], *, viewer: Viewer
) -> Dict[str, List[Dict[str, Any]]]:
    """``{cluster_id: news_items_in_cluster(root, cluster_id, viewer=viewer)}`` for every id asked,
    an id with no items mapping to ``[]``: the theme and storyline maps and the served positions
    are read once, not once per id (a cold news page asked for about 3,400, rhx 2026-12-28)."""
    ids = list(dict.fromkeys(cluster_ids))
    if not ids:
        return {}
    position = _served_position(root, viewer)
    themes = _theme_items(root) if any(not c.startswith("thc:") for c in ids) else {}
    storylines = _storyline_items(root) if any(c.startswith("thc:") for c in ids) else {}
    return {
        c: _in_served_order((storylines if c.startswith("thc:") else themes).get(c, []), position)
        for c in ids
    }


def _in_served_order(
    wanted: List[str], position: Dict[str, Tuple[int, Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """The ``wanted`` items the served list holds, in its order."""
    return [item for _, item in sorted(position[i] for i in set(wanted) if i in position)]


def _served_position(root: Path, viewer: Viewer) -> Dict[str, Tuple[int, Dict[str, Any]]]:
    """``item_id -> (its place, the item)`` in ``viewer``'s served list, rebuilt with that list."""
    served = cached_served_items(root, viewer=viewer)
    key = (str(root), viewer.value)
    with _POSITION_LOCK:
        hit = _POSITION.get(key)
        if hit is not None and hit[0] is served:
            return hit[1]
    position = {str(i["item_id"]): (n, i) for n, i in enumerate(served)}
    with _POSITION_LOCK:
        _POSITION[key] = (served, position)
    return position


_POSITION: Dict[Tuple[str, str], Tuple[object, Dict[str, Tuple[int, Dict[str, Any]]]]] = {}
_POSITION_LOCK = threading.Lock()


def corpus_has_news(root: Path, *, viewer: Viewer) -> bool:
    """Whether the corpus holds a news item ``viewer`` may see."""
    return bool(cached_served_items(root, viewer=viewer))
