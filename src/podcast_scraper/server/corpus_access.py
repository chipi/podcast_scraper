"""Shared corpus-access helpers for the consumer ``/api/app/*`` routes.

The consumer surface serves the single shared corpus at ``app.state.output_dir`` — there
is no ``?path`` override (that is an operator concern). Two helpers: resolve the corpus root, and
load a corpus envelope, which is reassembled from its rows.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from podcast_scraper import perf_cache

# Player's app_capture imports this name from here; it reads no file in this module.
from podcast_scraper.utils.path_validation import (  # noqa: F401
    safe_relpath_under_corpus_root,
)

if TYPE_CHECKING:
    from fastapi import Request

_ARTIFACT_NS = "app_corpus_artifact"


def corpus_root_or_503(request: Request) -> Path:
    """Resolve the single shared corpus root, or 503 if the platform has no corpus.

    FastAPI is imported here and not at the top: the artifact readers below are also used by the
    board-summarizer sidecar, which runs on the pipeline image, where FastAPI is not
    installed. Called directly by the routes, never as a ``Depends``, so the annotation needs no
    runtime name."""
    from fastapi import HTTPException

    anchor = getattr(request.app.state, "output_dir", None)
    if anchor is None:
        raise HTTPException(status_code=503, detail="No corpus configured for the platform API.")
    return Path(anchor)


def rows_envelope_id(relpath: str) -> str | None:
    """The enricher whose corpus envelope ``relpath`` names when the import keeps it as rows
    (``enrichments/<id>.json``), else None: bookkeeping files, the groupings' own file and an
    enricher the import skips stay files (``importers.corpus_enrichments``)."""
    from podcast_scraper.db.importers.corpus_enrichments import NOT_IMPORTED, NOT_OUTPUTS

    head, _, name = relpath.replace(os.sep, "/").partition("/")
    if head != "enrichments" or "/" in name or not name.endswith(".json"):
        return None
    enricher_id = name[: -len(".json")]
    if name in NOT_OUTPUTS or enricher_id in NOT_IMPORTED:
        return None
    return enricher_id


def _envelope_from_rows(root: Path, enricher_id: str) -> dict | None:
    """Served from rows, the corpus envelope reassembled from its published build
    (``db.enrichment_envelopes``), cached on the catalog token; None with no build."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.enrichment_envelopes import corpus_envelope

    def _read() -> dict | None:
        with read_connection(corpus_ro_engine()) as conn:
            return corpus_envelope(conn, enricher_id)

    cached: dict | None = perf_cache.get_or_compute(
        _ARTIFACT_NS, f"rows::{enricher_id}", perf_cache.corpus_mtime(root), _read
    )
    return cached


#: The storyline groupings file, which the import keeps as the cluster build, not as an output.
STORYLINES_RELPATH = "enrichments/topic_theme_clusters.json"


#: The theme groupings file, which the import keeps as the cluster build, as the storyline file.
THEMES_RELPATH = "search/topic_clusters.json"


def serves_envelope(relpath: str) -> bool:
    """Whether ``relpath`` names a corpus envelope the rows hold (what :func:`_served_envelope`
    answers for), without reading it: an output the import keeps, the storyline file or the theme
    file. The bookkeeping files and an output the import skips are not."""
    normal = relpath.replace(os.sep, "/")
    return normal in (STORYLINES_RELPATH, THEMES_RELPATH) or rows_envelope_id(relpath) is not None


def _served_envelope(root: Path, relpath: str) -> tuple[bool, dict | None]:
    """``(True, envelope)`` when ``relpath`` is a corpus envelope served from rows: an enrichment
    output's (:func:`_envelope_from_rows`), the storyline file's (:func:`_storylines_from_rows`)
    or the theme file's (:func:`_themes_from_rows`)."""
    if not relpath:
        return False, None
    if relpath.replace(os.sep, "/") == STORYLINES_RELPATH:
        return True, _storylines_from_rows(root)
    if relpath.replace(os.sep, "/") == THEMES_RELPATH:
        return True, _themes_from_rows(root)
    enricher_id = rows_envelope_id(relpath)
    if enricher_id is None:
        return False, None
    return True, _envelope_from_rows(root, enricher_id)


def _storylines_from_rows(root: Path) -> dict | None:
    """Served from rows, the storyline file: its envelope as the import kept it (the build's
    ``stats[file]["envelope"]``) over ``data``, the file's other scalars and the published build's
    storylines (:func:`groupings_from_rows`); None with no build. A build imported before the
    envelope was kept has none: its status reads as unknown, as a status-less file's does. Cached
    on the corpus mtime.

    Not the registry nor its health: the clusterer's working state over every audience (a show in
    review's storyline names, topics and episodes; RFC-138 §3), which the public MCP and creators
    read here and nothing needs (the enricher reads its own file). The admin has both in
    ``cluster_builds``."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import cluster_build_meta

    def _read() -> dict | None:
        from podcast_scraper.db.enrichment_envelopes import corpus_envelope

        with read_connection(corpus_ro_engine()) as conn:
            meta = cluster_build_meta(conn, "storyline")
            stats = dict((meta or {}).get("stats") or {})
            envelope = stats.pop("envelope", None) or {}
            # A nightly over rows hands the storylines over bare, so its cluster build keeps no
            # envelope; the same run published the enricher's own build, whose envelope it is
            # (batch 4 item 67: prod read never_ran and enricher_version_changed every night).
            if meta is not None and not envelope:
                own = corpus_envelope(conn, STORYLINES_RELPATH[len("enrichments/") : -len(".json")])
                envelope = {k: v for k, v in (own or {}).items() if k != "data"}
        if meta is None:
            return None
        stats.pop("registry_health", None)
        data: dict = {**stats, "clusters": groupings_from_rows(root, "storyline")["clusters"]}
        return {**envelope, "data": data}

    cached: dict | None = perf_cache.get_or_compute(
        _ARTIFACT_NS, "rows::storylines", perf_cache.corpus_mtime(root), _read
    )
    return cached


def _theme_cluster_as_file(c: dict) -> dict:
    """One published theme in the theme file's shape: its other keys (``detail``: ``news_members``
    and the rest), ``graph_compound_parent_id``, ``canonical_label``, ``member_count``,
    ``cil_alias_target_topic_id`` (its anchor) and its members' ``topic_id``, ``label`` (the shown
    one), ``similarity_to_centroid`` (the row's ``strength``), ``episode_ids`` and
    ``news_item_ids``."""
    out = {
        **(c.get("detail") or {}),
        "graph_compound_parent_id": c["natural_id"],
        "canonical_label": c["label"],
        "member_count": len(c["members"]),
        "members": [
            {
                "topic_id": m["topic_id"],
                "label": m["label"],
                **(
                    {"similarity_to_centroid": m["strength"]}
                    if m.get("strength") is not None
                    else {}
                ),
                "episode_ids": m["episode_ids"],
                "news_item_ids": m["news_item_ids"],
            }
            for m in c["members"]
        ],
    }
    if c.get("anchor"):
        out["cil_alias_target_topic_id"] = c["anchor"]
    return out


def _themes_from_rows(root: Path) -> dict | None:
    """Served from rows, ``search/topic_clusters.json``: the file's scalar keys as the import kept
    them (the build's ``stats[file]``) over the published build's themes
    (:func:`_theme_cluster_as_file`, in the file's order); None with no build. Wrapped in the
    file's envelope only when it had one (it has none today). Cached on the corpus mtime."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import cluster_build_meta, clusters_of_kind
    from podcast_scraper.db.viewer import Viewer

    def _read() -> dict | None:
        with read_connection(corpus_ro_engine()) as conn:
            meta = cluster_build_meta(conn, "theme")
            # Themes and storylines are one answer for everyone (RFC-138 §4): the public view.
            found = (
                clusters_of_kind(conn, "theme", viewer=Viewer.PUBLIC) if meta is not None else []
            )
        if meta is None:
            return None
        stats = dict(meta.get("stats") or {})
        envelope = stats.pop("envelope", None)
        data: dict = {**stats, "clusters": [_theme_cluster_as_file(c) for c in found]}
        return {**envelope, "data": data} if envelope else data

    cached: dict | None = perf_cache.get_or_compute(
        _ARTIFACT_NS, "rows::themes", perf_cache.corpus_mtime(root), _read
    )
    return cached


def groupings_from_rows(root: Path, kind: str) -> dict:
    """Served from rows, a groupings file's clusters holder in the file's shape, from the published
    build's clusters of ``kind`` (``theme``, ``storyline``, ``super_theme``;
    ``intents.clusters_of_kind``), in the file's cluster order: each cluster's other keys (its
    ``detail``), its ``graph_compound_parent_id`` (the natural id), its ``canonical_label`` and its
    members (``topic_id``, ``label``, ``episode_ids``, ``news_item_ids`` and the rest). Cached on
    the corpus mtime as :func:`cached_json_artifact` caches the file."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import clusters_of_kind
    from podcast_scraper.db.viewer import Viewer

    def _read() -> dict:
        with read_connection(corpus_ro_engine()) as conn:
            # One answer for everyone (RFC-138 §4): the public view.
            found = clusters_of_kind(conn, kind, viewer=Viewer.PUBLIC)
        return {
            "clusters": [
                {
                    **(c.get("detail") or {}),
                    "graph_compound_parent_id": c["natural_id"],
                    "canonical_label": c["label"],
                    "members": c["members"],
                }
                for c in found
            ]
        }

    holder: dict = perf_cache.get_or_compute(
        _ARTIFACT_NS, f"groupings::{root}::{kind}", perf_cache.corpus_mtime(root), _read
    )
    return holder


def load_json_artifact(root: Path, relpath: str) -> dict | None:
    """A corpus envelope reassembled from its rows (:func:`_served_envelope`); ``None`` for any
    other relpath, a file the corpus dir may hold included: nothing is read from disk."""
    if not relpath:
        return None
    from_rows, envelope = _served_envelope(root, relpath)
    return envelope if from_rows else None


def cached_json_artifact(root: Path, relpath: str) -> dict | None:
    """:func:`load_json_artifact`, for hot corpus-scope envelopes (``temporal_velocity``, cluster
    maps, ``grounding_rate``) that several routes read, often more than once within one request:
    the rows' envelope is cached on the catalog token (:func:`_envelope_from_rows`). The returned
    dict is **shared**: treat it read-only (callers derive new structures from it; none mutate
    it), the same convention as the shared catalog cache."""
    return load_json_artifact(root, relpath)
