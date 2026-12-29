"""The groupings seam's readers as a caller outside search reads them: served from rows, from the
published cluster build (:mod:`podcast_scraper.search.groupings_rows`), with no corpus file
opened; otherwise the installed extension's (:mod:`podcast_scraper.search.groupings`). The names
and shapes are the seam's, so a caller swaps its import and nothing else.

Served from rows the clusters are read once per catalog token (a groupings publish bumps it), for
both kinds in one connection. The differences from the files are ``groupings_rows``'s: a member's
label is its ``shown_label``, and a cluster's size is its member rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings, groupings_rows

#: The extension's default floor on a storyline offered as a destination (its
#: ``DEFAULT_MIN_STORYLINE_MEMBERS``), for a caller that passes no ``min_members``.
DEFAULT_MIN_STORYLINE_MEMBERS = 4

_Clusters = Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]


def _from_rows() -> bool:
    from podcast_scraper.db.settings import corpus_served_from_rows

    return corpus_served_from_rows()


def _clusters() -> _Clusters:
    """The published build's themes and storylines (``intents.clusters_of_kind``), cached on the
    catalog token; none while no installed extension provides groupings, as from files."""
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


def _by_topic(
    clusters: Sequence[Mapping[str, Any]], id_key: str, label_key: str, size_key: str
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for c in clusters:
        for m in c["members"]:
            out[m["topic_id"]] = {
                id_key: c["natural_id"],
                label_key: c["label"],
                size_key: len(c["members"]),
            }
    return out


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
    if not _from_rows():
        return groupings.theme_map_by_topic(corpus_root)
    return _cached_by_topic(0, "cluster_id", "cluster_label", "cluster_size")


def theme_siblings_by_topic(corpus_root: Path, topic_id: str) -> List[Dict[str, str]]:
    """The other topics in *topic_id*'s theme, ``{id, label}``."""
    if not _from_rows():
        return groupings.theme_siblings_by_topic(corpus_root, topic_id)
    return _siblings(_clusters()[0], topic_id)


def top_themes_by_member_count(corpus_root: Path, top_n: int = 12) -> List[Dict[str, Any]]:
    """The largest themes, ``{id, label, size}``, size descending."""
    if not _from_rows():
        return groupings.top_themes_by_member_count(corpus_root, top_n)
    out = [
        {"id": c["natural_id"], "label": c["label"], "size": c["member_count"]}
        for c in _clusters()[0]
    ]
    out.sort(key=lambda c: c["size"], reverse=True)
    return out[: max(top_n, 0)]


def storyline_map_by_topic(corpus_root: Path) -> Dict[str, Dict[str, Any]]:
    """``topic_id -> {storyline_id, storyline_label, storyline_size}``."""
    if not _from_rows():
        return groupings.storyline_map_by_topic(corpus_root)
    return _cached_by_topic(1, "storyline_id", "storyline_label", "storyline_size")


def storyline_siblings_by_topic(corpus_root: Path, topic_id: str) -> List[Dict[str, str]]:
    """The other topics in *topic_id*'s storyline, ``{id, label}``."""
    if not _from_rows():
        return groupings.storyline_siblings_by_topic(corpus_root, topic_id)
    return _siblings(_clusters()[1], topic_id)


def top_storylines_by_member_count(
    corpus_root: Path, top_n: int = 12, *, min_members: int = DEFAULT_MIN_STORYLINE_MEMBERS
) -> List[Dict[str, Any]]:
    """The largest storylines, ``{id, label, size, anchor_topic_id}``: at least ``min_members``,
    quiet ones after the active ones, size descending."""
    if not _from_rows():
        return groupings.top_storylines_by_member_count(corpus_root, top_n, min_members=min_members)
    quiet = {c["natural_id"] for c in _clusters()[1] if c.get("state") == "quiet"}
    out = [s for c in _clusters()[1] if (s := groupings_rows.storyline_summary(c))]
    if min_members > 1:
        out = [s for s in out if s["size"] >= min_members]
    out.sort(key=lambda s: (s["id"] in quiet, -s["size"]))
    return out[: max(top_n, 0)]


def storyline_member_lift(corpus_root: Path) -> Dict[str, Dict[str, float]]:
    """``storyline_id -> {topic_id: lift}``, for the members that have a lift."""
    if not _from_rows():
        return groupings.storyline_member_lift(corpus_root)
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
    if not _from_rows():
        return groupings.storyline_lifecycle(corpus_root)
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
    if not _from_rows():
        return groupings.storyline_anchors(corpus_root)
    return {
        c["natural_id"]: anchor
        for c in _clusters()[1]
        if (anchor := groupings_rows.storyline_anchor(c))
    }
