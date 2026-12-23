"""Shared corpus-access helpers for the consumer ``/api/app/*`` routes.

The consumer surface serves the single shared corpus at ``app.state.output_dir`` — there
is no ``?path`` override (that is an operator concern). These two helpers are the only
ways the consumer routes reach the filesystem: resolve the corpus root, and path-safely
load a JSON artifact under it.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from podcast_scraper import perf_cache
from podcast_scraper.grounded_insights_view import gi_read_view
from podcast_scraper.kg.read_view import kg_read_view
from podcast_scraper.utils.path_validation import (
    safe_relpath_under_corpus_root,
    safe_resolve_directory,
)

if TYPE_CHECKING:
    from fastapi import Request

logger = logging.getLogger(__name__)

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


def _served_envelope(root: Path, relpath: str) -> tuple[bool, dict | None]:
    """``(True, envelope)`` when ``relpath`` is a corpus envelope served from rows: an enrichment
    output's (:func:`_envelope_from_rows`), the storyline file's (:func:`_storylines_from_rows`)
    or the theme file's (:func:`_themes_from_rows`)."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if not relpath or not corpus_served_from_rows():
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
    """Path-safe JSON load of a corpus artifact (GI/KG); ``None`` when missing/unreadable.
    Served from rows, a corpus enrichment envelope is reassembled from its rows."""
    if not relpath:
        return None
    from_rows, envelope = _served_envelope(root, relpath)
    if from_rows:
        return envelope
    safe = safe_relpath_under_corpus_root(root, relpath)
    if not safe:
        return None
    path = root / safe
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Unreadable artifact %s: %s", path, exc)
        return None
    if isinstance(loaded, dict) and relpath.endswith(".kg.json"):
        loaded = kg_read_view(loaded)
    if isinstance(loaded, dict) and relpath.endswith(".gi.json"):
        loaded = gi_read_view(loaded)
    return loaded if isinstance(loaded, dict) else None


def cached_json_artifact(root: Path, relpath: str) -> dict | None:
    """:func:`load_json_artifact`, cached by corpus mtime (bumps on ingest).

    For hot corpus-scope artifacts (``temporal_velocity``, cluster maps, ``grounding_rate``) that
    are read by several routes and often multiple times within one request — the momentum layer
    alone loaded ``temporal_velocity.json`` two-to-three times per ``/trending`` call. The returned
    dict is **shared**: treat it read-only (callers derive new structures from it; none mutate it),
    the same convention as the shared catalog cache. Served from rows, a corpus enrichment
    envelope is reassembled from its rows, cached on the catalog token.
    """
    from_rows, envelope = _served_envelope(root, relpath)
    if from_rows:
        return envelope
    # Sanitize + read INLINE (not via load_json_artifact) with a same-function normpath + prefix
    # guard: CodeQL does not propagate the cross-function safe_relpath_under_corpus_root sanitizer
    # (docs/ci/CODEQL_DISMISSALS.md → py/path-injection), so the target must be guarded next to the
    # sink to close the query — the corpus_binary.py pattern.
    resolved = safe_resolve_directory(root)
    if resolved is None:
        return None
    safe_prefix = os.path.normpath(str(resolved)) + os.sep
    target = os.path.normpath(os.path.join(str(resolved), relpath))
    if not target.startswith(safe_prefix):  # traversal → refuse before any filesystem touch
        return None

    def _load() -> dict | None:
        # codeql[py/path-injection] -- target normpath'd + prefix-checked above.
        if not os.path.isfile(target):
            return None
        try:
            # codeql[py/path-injection] -- same: target sanitized above.
            loaded = json.loads(Path(target).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Unreadable artifact %s: %s", target, exc)
            return None
        if isinstance(loaded, dict) and relpath.endswith(".kg.json"):
            loaded = kg_read_view(loaded)
        if isinstance(loaded, dict) and relpath.endswith(".gi.json"):
            loaded = gi_read_view(loaded)
        return loaded if isinstance(loaded, dict) else None

    cached: dict | None = perf_cache.get_or_compute(
        _ARTIFACT_NS,
        f"{safe_prefix}::{relpath}",
        perf_cache.corpus_mtime(root),
        _load,
    )
    return cached
