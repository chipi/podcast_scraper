"""The groupings seam's readers as a caller outside search reads them: from the published cluster
build (:mod:`podcast_scraper.search.groupings_rows`), with no corpus file opened. The names and
shapes are the seam's (:mod:`podcast_scraper.search.groupings`), so a caller swaps its import and
nothing else.

The clusters are read once per catalog token (a groupings publish bumps it), for both kinds in one
connection. A member's label is its ``shown_label`` (``groupings_rows``'s rule), and a cluster's
size is its member rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings, groupings_rows

#: The extension's default floor on a storyline offered as a destination (its
#: ``DEFAULT_MIN_STORYLINE_MEMBERS``), for a caller that passes no ``min_members``.
DEFAULT_MIN_STORYLINE_MEMBERS = 4

_Clusters = Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]


def _clusters() -> _Clusters:
    """The published build's themes and storylines (``intents.clusters_of_kind``), cached on the
    catalog token; none while no installed extension provides groupings."""
    if not groupings.available():
        return [], []
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server import catalog_cache

    def _read() -> _Clusters:
        # Themes and storylines are one answer for everyone (RFC-138 §4): the public view.
        with read_connection(corpus_ro_engine()) as conn:
            return intents.clusters_of_kind(
                conn, "theme", viewer=Viewer.PUBLIC
            ), intents.clusters_of_kind(conn, "storyline", viewer=Viewer.PUBLIC)

    found: _Clusters = perf_cache.get_or_compute(
        "groupings_served", "rows", catalog_cache.catalog_token(), _read, stale_ok=True
    )
    return found


def _storyline_mode() -> str:
    """The published build's ``proposals_from`` (``intents.storylines_proposed_from``), cached on
    the catalog token; ``topics`` while no installed extension provides groupings."""
    if not groupings.available():
        return "topics"
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server import catalog_cache

    def _read() -> str:
        with read_connection(corpus_ro_engine()) as conn:
            return intents.storylines_proposed_from(conn)

    mode: str = perf_cache.get_or_compute(
        "groupings_served_mode", "rows", catalog_cache.catalog_token(), _read, stale_ok=True
    )
    return mode


def storyline_mode(corpus_root: Path) -> str:
    """Which mode built the published storylines (CRFC-009): ``topics``, ``themes`` or
    ``episodes``, the storyline document's ``proposals_from`` as the build stored it; ``topics``
    when unset, with no published build, or while no installed extension provides groupings.
    Read once per catalog token."""
    return _storyline_mode()


def episode_storyline(corpus_root: Path, storyline_id: str) -> Dict[str, Any] | None:
    """The storyline's own row (``intents.clusters_of_kind``'s, for the public view) when the
    published build formed it from episodes, so a reader takes its members and episodes from it
    rather than from the topic map; ``None`` for a topics or themes build or an unknown id."""
    if _storyline_mode() != "episodes":
        return None
    return next((c for c in _clusters()[1] if c["natural_id"] == storyline_id), None)


def _id_history() -> Dict[str, str | None]:
    """The published build's id changes, ``old id -> new id`` (``None`` when gone), from
    ``intents.cluster_id_history``, cached on the catalog token; none while no installed extension
    provides groupings."""
    if not groupings.available():
        return {}
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server import catalog_cache

    def _read() -> Dict[str, str | None]:
        with read_connection(corpus_ro_engine()) as conn:
            return {
                r["old_natural_id"]: r["new_natural_id"] for r in intents.cluster_id_history(conn)
            }

    found: Dict[str, str | None] = perf_cache.get_or_compute(
        "groupings_served_history", "rows", catalog_cache.catalog_token(), _read, stale_ok=True
    )
    return found


def cluster_successor(corpus_root: Path, natural_id: str) -> Dict[str, str] | None:
    """Where a theme or storyline id that left the build went: ``{kind, id}`` of the live cluster
    its id history leads to, hop by hop (``kind`` ``theme`` or ``storyline``), so a saved link
    names the id to go to; ``None`` for a live id, an id gone with no successor, a chain that ends
    on an id the build does not serve, or a loop."""
    themes, storylines = _clusters()
    live = {c["natural_id"]: "theme" for c in themes}
    live.update({c["natural_id"]: "storyline" for c in storylines})
    history = _id_history()
    current, seen = natural_id.strip(), set()
    if current in live:
        return None
    while current not in live:
        if current in seen:
            return None
        seen.add(current)
        nxt = history.get(current)
        if nxt is None:
            return None
        current = nxt
    return {"kind": live[current], "id": current}


def _storyline_rank(c: Mapping[str, Any], m: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Which storyline a topic in two maps to (Ingestion's rule, CRFC-009 batch 5, as the
    extension's own map ranks them): the active storyline it anchors, else the active one where
    most of its episodes carry the topic, then the newer ``last_active_at``, then the smaller id;
    quiet storylines after active ones, in the same order."""
    episodes = len(c.get("episode_ids") or [])
    share = len(m.get("episode_ids") or []) / episodes if episodes else 0.0
    last = c.get("last_active_at")
    return (
        c.get("state") != "active",
        not m.get("is_anchor"),
        -share,
        last is None,
        -last.timestamp() if last is not None else 0.0,
        c["natural_id"],
    )


#: How the cluster a topic maps to is chosen, by the map's id key; a key not here keeps the last.
_RANKS: Dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Tuple[Any, ...]]] = {
    "storyline_id": _storyline_rank,
}


def _by_topic(
    clusters: Sequence[Mapping[str, Any]], id_key: str, label_key: str, size_key: str
) -> Dict[str, Dict[str, Any]]:
    """``topic_id -> {id_key, label_key, size_key}`` of a cluster it is a member of: the one
    :data:`_RANKS` ranks first for ``id_key``, else the last."""
    rank = _RANKS.get(id_key)
    chosen: Dict[str, Tuple[Tuple[Any, ...], Mapping[str, Any]]] = {}
    for c in clusters:
        for m in c["members"]:
            key = rank(c, m) if rank is not None else ()
            held = chosen.get(m["topic_id"])
            if held is None or rank is None or key < held[0]:
                chosen[m["topic_id"]] = (key, c)
    return {
        topic: {id_key: c["natural_id"], label_key: c["label"], size_key: len(c["members"])}
        for topic, (_key, c) in chosen.items()
    }


def _storylines_by_topic(clusters: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return _by_topic(clusters, "storyline_id", "storyline_label", "storyline_size")


def _siblings(clusters: Sequence[Mapping[str, Any]], topic_id: str) -> List[Dict[str, str]]:
    tid = topic_id.strip()
    for c in clusters:
        if tid and any(m["topic_id"] == tid for m in c["members"]):
            return [
                {
                    "id": m["topic_id"],
                    "label": str(m.get("label") or "").strip() or m["topic_id"].split(":", 1)[-1],
                }
                for m in c["members"]
                if m["topic_id"] != tid
            ]
    return []


def _cached_by_topic(kind: int, id_key: str, label_key: str, size_key: str) -> Dict[str, Any]:
    """:func:`_by_topic` of the cached clusters, built once per catalog token: rebuilt on every
    call, a rail that asked it per theme or storyline rebuilt it thousands of times a request
    (prod 2026-12-22). Shared: callers read it and never change it."""
    from podcast_scraper.server import catalog_cache

    found: Dict[str, Any] = perf_cache.get_or_compute(
        "groupings_served_by_topic",
        id_key,
        catalog_cache.catalog_token(),
        lambda: _by_topic(_clusters()[kind], id_key, label_key, size_key),
        stale_ok=True,
    )
    return found


def theme_map_by_topic(corpus_root: Path) -> Dict[str, Dict[str, Any]]:
    """``topic_id -> {cluster_id, cluster_label, cluster_size}``."""
    return _cached_by_topic(0, "cluster_id", "cluster_label", "cluster_size")


def theme_siblings_by_topic(corpus_root: Path, topic_id: str) -> List[Dict[str, str]]:
    """The other topics in *topic_id*'s theme, ``{id, label}``."""
    return _siblings(_clusters()[0], topic_id)


def top_themes_by_member_count(corpus_root: Path, top_n: int = 12) -> List[Dict[str, Any]]:
    """The largest themes, ``{id, label, size}``, size descending."""
    out = [
        {"id": c["natural_id"], "label": c["label"], "size": c["member_count"]}
        for c in _clusters()[0]
    ]
    out.sort(key=lambda c: c["size"], reverse=True)
    return out[: max(top_n, 0)]


def storyline_map_by_topic(corpus_root: Path) -> Dict[str, Dict[str, Any]]:
    """``topic_id -> {storyline_id, storyline_label, storyline_size}``."""
    return _cached_by_topic(1, "storyline_id", "storyline_label", "storyline_size")


def storyline_siblings_by_topic(corpus_root: Path, topic_id: str) -> List[Dict[str, str]]:
    """The other topics in *topic_id*'s storyline, ``{id, label}``: the storyline
    :func:`storyline_map_by_topic` picks for it, so every reader names the same one."""
    chosen = storyline_map_by_topic(corpus_root).get(topic_id.strip(), {}).get("storyline_id")
    return _siblings([c for c in _clusters()[1] if c["natural_id"] == chosen], topic_id)


def top_storylines_by_member_count(
    corpus_root: Path, top_n: int = 12, *, min_members: int = DEFAULT_MIN_STORYLINE_MEMBERS
) -> List[Dict[str, Any]]:
    """The largest storylines, ``{id, label, size, anchor_topic_id}``: at least ``min_members``,
    quiet ones after the active ones, size descending."""
    quiet = {c["natural_id"] for c in _clusters()[1] if c.get("state") == "quiet"}
    out = [s for c in _clusters()[1] if (s := groupings_rows.storyline_summary(c))]
    if min_members > 1:
        out = [s for s in out if s["size"] >= min_members]
    out.sort(key=lambda s: (s["id"] in quiet, -s["size"]))
    return out[: max(top_n, 0)]


def storyline_member_lift(corpus_root: Path) -> Dict[str, Dict[str, float]]:
    """``storyline_id -> {topic_id: lift}``, for the members that have a lift."""
    out: Dict[str, Dict[str, float]] = {}
    for c in _clusters()[1]:
        per = {
            m["topic_id"]: float(m["lift_to_cluster"])
            for m in c["members"]
            if m.get("lift_to_cluster") is not None
        }
        if per:
            out[c["natural_id"]] = per
    return out


def storyline_lifecycle(corpus_root: Path) -> Dict[str, Dict[str, Any]]:
    """``storyline_id -> {aliases, state, last_active_at}``, the date as ``YYYY-MM-DD`` (UTC)."""
    from datetime import timezone

    out: Dict[str, Dict[str, Any]] = {}
    for c in _clusters()[1]:
        last = c.get("last_active_at")
        out[c["natural_id"]] = {
            "aliases": [str(a).strip() for a in c.get("aliases") or [] if str(a).strip()],
            "state": c.get("state") if c.get("state") in ("active", "quiet") else None,
            "last_active_at": (
                last.astimezone(timezone.utc).strftime("%Y-%m-%d") if last is not None else None
            ),
        }
    return out


def storyline_anchors(corpus_root: Path) -> Dict[str, str]:
    """``storyline_id -> anchor topic id`` (:func:`groupings_rows.storyline_anchor`)."""
    return {
        c["natural_id"]: anchor
        for c in _clusters()[1]
        if (anchor := groupings_rows.storyline_anchor(c))
    }
