"""GET /api/corpus/* — Corpus Library catalog."""

from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.content_types import catalogued_types, PODCAST_EPISODE, PODCAST_ONLY
from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.kg.pipeline import _podcast_node_id
from podcast_scraper.search.corpus_similar import episode_scope_key, run_similar_episodes
from podcast_scraper.server.audience_filter import (
    audience_for,
    AUDIENCE_QUERY_DESCRIPTION,
    AudienceFilter,
    narrowed,
)
from podcast_scraper.server.catalog_cache import (
    current_catalog,
    current_catalog_last_run,
    studio_catalog,
)
from podcast_scraper.server.cil_digest_topics import (
    build_cil_digest_topics_for_row,
    cil_digest_topics_for_rows,
    load_topic_cluster_index,
    row_matches_library_topic_cluster_filter,
)
from podcast_scraper.server.corpus_catalog import (
    aggregate_feeds,
    catalog_row_for_metadata_path,
    CatalogEpisodeRow,
    decode_catalog_cursor,
    episode_list_summary_preview,
    episode_list_topics,
    feed_description_by_feed_id,
    feed_display_title_by_feed_id,
    feed_rss_url_by_feed_id,
    filter_rows,
    index_rows_by_episode_id,
    index_rows_by_feed_episode,
    resolve_feed_description,
    resolve_feed_display_title,
    resolve_feed_rss_url,
    slice_page,
)
from podcast_scraper.server.feed_signals import compute_feed_signals
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.rows_transcript_files import derived_transcript_relpath
from podcast_scraper.server.schemas import (
    BridgePartitionSummary,
    CorpusEpisodeDetailResponse,
    CorpusEpisodeListItem,
    CorpusEpisodesResponse,
    CorpusFeedItem,
    CorpusFeedSignalsResponse,
    CorpusFeedsResponse,
    CorpusNodeEpisodeItem,
    CorpusNodeEpisodesRequest,
    CorpusNodeEpisodesResponse,
    CorpusResolvedEpisodeArtifact,
    CorpusResolveEpisodesRequest,
    CorpusResolveEpisodesResponse,
    CorpusSimilarEpisodeItem,
    CorpusSimilarEpisodesResponse,
    NewsItem,
)
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.path_validation import safe_relpath_under_corpus_root

router = APIRouter(tags=["corpus"])

# RFC-088 chunk-8 follow-up: episode-scope enrichers whose envelopes
# we surface availability flags for in the catalog rows. Corpus-scope
# enrichers are catalogued separately via /api/corpus/enrichments.
#
# #1650: this listed only ``insight_density`` while ``insight_sentiment`` had been shipping
# real per-episode sidecars for every episode in the corpus — the endpoint returned 200 with a
# full payload for an enricher this list said was unavailable. A consumer trusting the flags
# could not discover half the per-episode enrichment that existed.


@functools.lru_cache(maxsize=1)
def episode_scope_enricher_ids() -> tuple[str, ...]:
    """Every installed deterministic episode-scope enricher id, platform first.

    Read from the installed enrichers' class-level manifests (the platform's, then each
    extension's), so the list follows what is installed and the request path never builds the
    enrichment registry. ``test_enrichments_available_matches_registry.py`` asserts it equals the
    registry's deterministic episode-scope ids.
    """
    from podcast_scraper.enrichment.enrichers import PUBLIC_ENRICHER_CLASSES
    from podcast_scraper.enrichment.protocol import EnricherScope, EnricherTier
    from podcast_scraper.extensions import enrichment_contributions

    classes = list(PUBLIC_ENRICHER_CLASSES) + [
        cls for c in enrichment_contributions() for cls in c.enricher_classes()
    ]
    return tuple(
        cls.manifest.id
        for cls in classes
        if cls.manifest.scope is EnricherScope.EPISODE
        and cls.manifest.tier is EnricherTier.DETERMINISTIC
    )


def _resolve_episode_enrichments_available(
    corpus_root: Path, metadata_relpath: str
) -> dict[str, bool]:
    """Cheap on-disk probe — does each episode-scope enricher have an
    envelope for this episode? The viewer / consumer uses this to skip
    the GET round-trip when the envelope doesn't exist.
    """
    rel = (metadata_relpath or "").strip()
    if not rel or not rel.endswith(".metadata.json"):
        return {eid: False for eid in episode_scope_enricher_ids()}
    meta_path = corpus_root / rel
    stem = meta_path.name[: -len(".metadata.json")]
    enrich_dir = meta_path.parent / "enrichments"
    return {
        eid: (enrich_dir / f"{stem}.{eid}.json").is_file() for eid in episode_scope_enricher_ids()
    }


def _episode_enrichments_available_by_item(
    rows: list[CatalogEpisodeRow],
) -> Optional[dict[int, dict[str, bool]]]:
    """Served from rows, each row's ``enrichments_available`` from the published per-item
    outputs, for a whole page in calls of ``intents.MAX_KEYS`` ids (``intents.item_enricher_ids``;
    a page takes up to 1000); None from files, where
    :func:`_resolve_episode_enrichments_available` probes each envelope file."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if not corpus_served_from_rows():
        return None
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    item_ids = [r.item_id for r in rows if r.item_id is not None]
    have: set[tuple[int, str]] = set()
    with read_connection(corpus_ro_engine()) as conn:
        for start in range(0, len(item_ids), intents.MAX_KEYS):
            chunk = item_ids[start : start + intents.MAX_KEYS]
            have.update(
                (f["item_id"], f["enricher_id"]) for f in intents.item_enricher_ids(conn, chunk)
            )
    return {
        item_id: {eid: (item_id, eid) in have for eid in episode_scope_enricher_ids()}
        for item_id in item_ids
    }


def _row_enrichments_available(
    corpus_root: Path, row: Any, available: Optional[dict[int, dict[str, bool]]]
) -> dict[str, bool]:
    """One row's ``enrichments_available``: served from rows (``available`` given) the rows'
    answer, none for a row without an item or without outputs, never a probe of the files; from
    files, :func:`_resolve_episode_enrichments_available`."""
    if available is None:
        return _resolve_episode_enrichments_available(corpus_root, row.metadata_relative_path)
    none = {eid: False for eid in episode_scope_enricher_ids()}
    if row.item_id is None:
        return none
    return available.get(row.item_id, none)


def _safe_metadata_path_str(base: Path, relpath: str) -> str:
    rel = relpath.strip().replace("\\", "/")
    if not rel or rel.startswith("/"):
        raise HTTPException(status_code=400, detail="Invalid path.")
    safe = safe_relpath_under_corpus_root(base, rel)
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid path.")
    return safe


def _similar_items_to_response_models(
    items: list[dict[str, Any]],
    by_scope: dict[tuple[str, str], CatalogEpisodeRow],
) -> list[CorpusSimilarEpisodeItem]:
    out: list[CorpusSimilarEpisodeItem] = []
    for it in items:
        meta = dict(it.get("metadata") or {})
        key = episode_scope_key(meta)
        row = by_scope.get(key) if key else None
        fid = key[0] if key else ""
        eid = key[1] if key else None
        dt = it.get("doc_type")
        doc_type = dt if isinstance(dt, str) else None
        out.append(
            CorpusSimilarEpisodeItem(
                score=float(it.get("score", 0.0)),
                feed_id=fid,
                episode_id=eid,
                episode_title=row.episode_title if row else "",
                metadata_relative_path=row.metadata_relative_path if row else None,
                publish_date=row.publish_date if row else None,
                published_at=row.published_at if row else None,
                doc_type=doc_type,
                snippet=str(it.get("text") or ""),
                feed_image_url=row.feed_image_url if row else None,
                episode_image_url=row.episode_image_url if row else None,
                duration_seconds=row.duration_seconds if row else None,
                episode_number=row.episode_number if row else None,
                feed_image_local_relpath=row.feed_image_local_relpath if row else None,
                episode_image_local_relpath=row.episode_image_local_relpath if row else None,
            )
        )
    return out


def _metadata_suffix_ok(name: str) -> bool:
    lower = name.lower()
    return (
        lower.endswith(".metadata.json")
        or lower.endswith(
            ".metadata.yaml",
        )
        or lower.endswith(".metadata.yml")
    )


def _episode_metadata_target(root: Path, metadata_relpath: str) -> tuple[str, str]:
    """The sanitised absolute target and the corpus-relative posix path of an episode's metadata.

    Served from rows the path only names the catalog row, so the file need not exist; from files
    a missing one is a 404."""
    target = _safe_metadata_path_str(root, metadata_relpath)
    # codeql[py/path-injection] -- target from normpath+startswith in safe_relpath.
    if not corpus_served_from_rows() and not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="Metadata file not found.")
    # codeql[py/path-injection] -- target sanitized above.
    if not _metadata_suffix_ok(os.path.basename(target)):
        raise HTTPException(status_code=400, detail="Not an episode metadata file.")
    root_s = os.path.normpath(str(root.resolve()))
    rel_posix = os.path.relpath(target, root_s).replace("\\", "/")
    if rel_posix.startswith(".."):
        raise HTTPException(status_code=400, detail="Invalid path.")
    return target, rel_posix


def _resolve_corpus_root(path: str | None, fallback: Path | None) -> Path:
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, fallback)
    if fallback is not None:
        return Path(fallback).expanduser().resolve()
    raise HTTPException(
        status_code=400,
        detail=(
            "path query parameter is required when the server has no default output_dir "
            "(set PODCAST_SERVE_OUTPUT_DIR or pass output_dir to create_app)."
        ),
    )


@router.post("/corpus/resolve-episode-artifacts", response_model=CorpusResolveEpisodesResponse)
def corpus_resolve_episode_artifacts(
    request: Request,
    body: CorpusResolveEpisodesRequest,
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusResolveEpisodesResponse:
    """Map logical episode ids to corpus-relative GI/KG/bridge paths (catalog scan).

    Sync ``def`` (no awaits) so FastAPI runs the O(corpus) catalog scan in its threadpool instead of
    on the event loop; the scan itself is served from the corpus-mtime cache.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(body.path, anchor)
    rows = current_catalog_last_run(root, viewer=viewer)
    by_eid = index_rows_by_episode_id(rows)
    resolved: list[CorpusResolvedEpisodeArtifact] = []
    missing: list[str] = []
    seen_req: set[str] = set()
    for raw in body.episode_ids:
        eid = str(raw).strip()
        if not eid or eid in seen_req:
            continue
        seen_req.add(eid)
        row = by_eid.get(eid)
        if row is None or not row.has_gi:
            missing.append(eid)
            continue
        resolved.append(
            CorpusResolvedEpisodeArtifact(
                episode_id=eid,
                publish_date=row.publish_date,
                published_at=row.published_at,
                gi_relative_path=row.gi_relative_path or None,
                kg_relative_path=row.kg_relative_path if row.has_kg else None,
                bridge_relative_path=row.bridge_relative_path if row.has_bridge else None,
            )
        )
    return CorpusResolveEpisodesResponse(
        path=str(root),
        resolved=resolved,
        missing_episode_ids=missing,
    )


def _kg_node_episodes(
    root: Path, node_id: str, max_episodes: int | None, *, viewer: Viewer
) -> tuple[str, list[dict[str, Any]], bool, int | None]:
    """The episodes whose KG carries *node_id*, from the KG index, when no stage reads bridges.

    Without the cross-layer stage (a build without GI) the bridge answer is always empty, so the
    graph could never bring in a topic, person or organisation outside its first slice. The KG
    index holds the same "which episodes mention it" for the KG's own nodes.
    """
    from podcast_scraper.server.kg_index import get_kg_index

    canon = re.sub(r"^[gk]:", "", node_id.strip())
    # The current index, not the previous one while it rebuilds (#2486, as current_catalog).
    with perf_cache.fresh():
        index = get_kg_index(root, viewer=viewer)
    if canon.startswith("topic:"):
        found = index.topic_episodes(canon)
    elif canon.startswith("person:"):
        found = index.person_episodes(canon)
    else:
        found = index.org_episodes(canon)
    total = len(found)
    kept = found[:max_episodes] if max_episodes else found
    rows = [
        {
            "gi_relative_path": "",
            "kg_relative_path": e.row.kg_relative_path,
            "bridge_relative_path": "",
            "episode_id": e.row.episode_id,
        }
        for e in kept
        if e.row.kg_relative_path
    ]
    return canon, rows, len(kept) < total, total


def _row_node_episodes(
    root: Path, node_id: str, max_episodes: int | None, *, viewer: Viewer
) -> tuple[str, list[dict[str, Any]], bool, int | None]:
    """The shown episodes that name *node_id*, newest first, from the corpus rows
    (``intents.entity_episodes``); ``total`` is the count before the cap. The relpaths are the
    catalog's, of the kinds the item has, as resolve-episode-artifacts gives them: the paths
    ``GET /api/artifacts/`` serves from rows, which the graph's cross-episode expand loads; ``None``
    for a kind the item lacks or an item the catalog has no row for."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    canon = re.sub(r"^(?:g:|k:|kg:)+", "", node_id.strip())
    # One read a type, so the cap counts each type's items: a type with many names cannot push
    # another's out.
    found: list[dict[str, Any]] = []
    total = 0
    with read_connection(corpus_ro_engine()) as conn:
        for types in [PODCAST_ONLY, *({t} for t in sorted(catalogued_types()))]:
            mine = intents.entity_episodes(
                conn, canon, types, limit=max_episodes or None, viewer=viewer
            )
            total += mine[0]["total"] if mine else 0
            found.extend(mine)
    by_item = {r.item_id: r for r in studio_catalog(root, viewer=viewer) if r.item_id is not None}
    rows = []
    for e in found:
        row = by_item.get(e["item_id"])
        rows.append(
            {
                "gi_relative_path": row.gi_relative_path if row and row.has_gi else None,
                "kg_relative_path": row.kg_relative_path if row and row.has_kg else None,
                "bridge_relative_path": (
                    row.bridge_relative_path if row and row.has_bridge else None
                ),
                "item_id": e["item_id"],
                "episode_id": e["natural_id"],
            }
        )
    return canon, rows, len(rows) < total, total


def node_episodes(
    root: Path,
    anchor: Path | str | None,
    node_id: str,
    max_episodes: int | None,
    *,
    viewer: Viewer,
) -> tuple[str, list[dict[str, Any]], bool, int | None]:
    """The episodes that name *node_id*: served from rows, the rows' (``intents.entity_episodes``);
    else the bridge stage's answer when one is installed, else the KG index's. The one source for
    node-episodes and for anything that links to a node's rail."""
    if corpus_served_from_rows():
        return _row_node_episodes(root, node_id, max_episodes, viewer=viewer)
    root_s = str(root.resolve())
    anchor_path = str(Path(anchor).resolve()) if anchor is not None else root_s
    if read_hooks.bridge_node_episodes_installed():
        return read_hooks.bridge_node_episodes(
            root_s, anchor_path, node_id, max_episodes=max_episodes
        )
    return _kg_node_episodes(root, node_id, max_episodes, viewer=viewer)


def _text_or_none(value: Any) -> str | None:
    """A relpath as the response has it: ``""`` from the files' answers, ``None`` from rows."""
    return None if value is None else str(value)


@router.post("/corpus/node-episodes", response_model=CorpusNodeEpisodesResponse)
def corpus_node_episodes(
    request: Request,
    body: CorpusNodeEpisodesRequest,
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusNodeEpisodesResponse:
    """List episodes whose bridge.json references a canonical CIL id (node-episodes API).

    Sync ``def`` (no awaits) so the bridge scan runs in the threadpool; the scan itself is served
    from the corpus-mtime bridge-bundle cache.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(body.path, anchor)
    root_s = str(root.resolve())
    canon, rows, truncated, total_matched = node_episodes(
        root, anchor, body.node_id, body.max_episodes, viewer=viewer
    )
    # The display fields come from the catalog, joined here on the KG path, so the rails never
    # read or join artifact files in the browser.
    if corpus_served_from_rows():
        by_item = {
            row.item_id: row
            for row in studio_catalog(root, viewer=viewer)
            if row.item_id is not None
        }
        shown = [by_item.get(r["item_id"]) for r in rows]
    else:
        by_kg = {
            row.kg_relative_path: row
            for row in current_catalog(root, viewer=viewer)
            if row.kg_relative_path
        }
        shown = [by_kg.get(str(r["kg_relative_path"])) for r in rows]
    items = []
    for r, row in zip(rows, shown):
        items.append(
            CorpusNodeEpisodeItem(
                gi_relative_path=_text_or_none(r["gi_relative_path"]),
                kg_relative_path=_text_or_none(r["kg_relative_path"]),
                bridge_relative_path=_text_or_none(r["bridge_relative_path"]),
                episode_id=r.get("episode_id") if isinstance(r.get("episode_id"), str) else None,
                content_type=_other_type(row) if row else None,
                episode_title=row.episode_title if row else None,
                feed_id=row.feed_id if row else None,
                feed_title=row.feed_title if row else None,
                publish_date=row.publish_date if row else None,
                published_at=row.published_at if row else None,
                metadata_relative_path=row.metadata_relative_path if row else None,
            )
        )
    news: list[NewsItem] = []
    if "news_article" in (body.content_types or []):
        from podcast_scraper.server.news_access import (
            news_items_in_cluster,
            news_items_naming,
        )

        # A theme or storyline lists its members' articles (Common's grouping files); any other
        # node, the items whose KG names it.
        bare = re.sub(r"^(?:g:|k:|kg:)+", "", body.node_id.strip())
        cluster = next((p for p in ("tc:", "thc:") if bare.startswith(p)), None)
        found = (
            news_items_in_cluster(root, bare, viewer=viewer)
            if cluster
            else news_items_naming(root, canon, viewer=viewer)
        )
        news = [NewsItem(**i) for i in found]
    return CorpusNodeEpisodesResponse(
        path=root_s,
        node_id=canon,
        episodes=items,
        news_items=news,
        truncated=truncated,
        total_matched=total_matched,
    )


def _other_type(row: CatalogEpisodeRow) -> str | None:
    """The row's content type as a response names it: ``None`` for a podcast."""
    return None if row.content_type == PODCAST_EPISODE else row.content_type


@router.get("/corpus/feeds", response_model=CorpusFeedsResponse)
def corpus_feeds(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus root (contains metadata/). Omit to use server default output_dir.",
    ),
    audience: AudienceFilter = Query(default="all", description=AUDIENCE_QUERY_DESCRIPTION),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusFeedsResponse:
    """List feeds and per-feed episode counts for the corpus library API.

    Sync ``def`` (not ``async``) on purpose: the body is CPU and database work
    (the catalog over the corpus rows) with no awaits, so
    FastAPI runs it in its threadpool — it must NOT block the single-worker
    event loop during the page-load burst, or it head-of-line-blocks the first
    /api/search (perf-traces 2026-07-24; #1276).

    v2.6.1 #820: per-feed ``episode_count`` is cumulative-unique across all
    runs (was last-run-only). Dashboard "Total Episodes per Feed" widget
    consumes this; operator's expectation is "how many unique episodes does
    this feed have in the corpus", not "how many were processed in the
    most recent run."
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    # Cumulative catalog scan (~150 ms of Python) only changes on INGEST — served from the shared
    # corpus-mtime cache so it doesn't contend (GIL) with a concurrent search, and so every catalog
    # route (episodes / feeds / stats / coverage) shares ONE warm scan rather than caching its own.
    rows = current_catalog(root, viewer=viewer)
    feeds_raw = aggregate_feeds(rows)
    feeds = [
        CorpusFeedItem(
            feed_id=str(f["feed_id"]),
            source_id=_podcast_node_id(str(f["feed_id"])),
            display_title=f["display_title"],
            title_original=f.get("title_original"),
            episode_count=int(f["episode_count"]),
            language=f.get("language"),
            image_url=f.get("image_url"),
            image_local_relpath=f.get("image_local_relpath"),
            rss_url=f.get("rss_url"),
            description=f.get("description"),
            description_original=f.get("description_original"),
            podcast_ns=f.get("podcast_ns"),
            podcast_ns_episode_tags=f.get("podcast_ns_episode_tags") or {},
            audience=audience_for(viewer, f["audience"]),
        )
        for f in feeds_raw
    ]
    return CorpusFeedsResponse(path=str(root), feeds=narrowed(feeds, audience, viewer))


@router.get("/corpus/feed-signals", response_model=CorpusFeedSignalsResponse)
def corpus_feed_signals(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
    feed_id: str = Query(min_length=1, description="Feed id to aggregate signals for."),
    top_k: int = Query(default=8, ge=1, le=25),
    max_episodes: int = Query(
        default=500, ge=1, le=2000, description="Cap episodes scanned for the aggregate."
    ),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusFeedSignalsResponse:
    """Show-level aggregate signals for the Show rail landing (UXS-015 / RFC-104).

    Counts the Topic + Person nodes across a feed's episode KGs (ranked by episode
    count), then projects corpus-scope enrichment onto the show's entities:
    recurring guests (≥2 episodes), dominant themes (topic_theme_clusters), trending
    topics (temporal_velocity — ranked on ``trend_score``, gate off, see
    ``feed_signals._trending_topics``), a pooled
    per-EPISODE grounding score (grounding_rate — per-person was unanswerable, #1927),
    and per-feed connectivity (recurring topic pairs, #1932 — operator-only). Each
    enrichment fold is best-effort — absent envelopes yield empty/None. Cross-SHOW
    overlap is still a deferred follow-up (needs an all-feeds pass); ``connectivity``
    is the within-show half of that gap.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    return compute_feed_signals(
        root, feed_id, viewer=viewer, top_k=top_k, max_episodes=max_episodes
    )


@router.get("/corpus/episodes", response_model=CorpusEpisodesResponse)
def corpus_episodes(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
    content_type: str | None = Query(
        default=None,
        description="A catalogued content type to list in place of podcast episodes.",
    ),
    feed_id: str | None = Query(default=None, description="Exact feed_id filter."),
    q: str | None = Query(default=None, description="Case-insensitive substring on episode title."),
    topic_q: str | None = Query(
        default=None,
        description="Case-insensitive substring on summary title or any summary bullet.",
    ),
    since: str | None = Query(default=None, description="Publish date on/after YYYY-MM-DD."),
    until: str | None = Query(default=None, description="Publish date on/before YYYY-MM-DD."),
    has_gi: bool | None = Query(
        default=None,
        description="When true, only rows with GI; when false, only rows missing GI.",
    ),
    has_kg: bool | None = Query(
        default=None,
        description="When true, only rows with KG; when false, only rows missing KG.",
    ),
    has_video: bool | None = Query(
        default=None,
        description="When true, only episodes with a video enclosure or alternate; when false, "
        "only episodes without one.",
    ),
    topic_cluster_only: bool = Query(
        default=False,
        description="When true, keep only episodes whose bridge topics appear on a corpus "
        "topic-cluster member that lists this episode's id in episode_ids "
        "(requires bridge.json + search/topic_clusters.json from topic clustering).",
    ),
    limit: int = Query(default=50, ge=1, le=1000),
    cursor: str | None = Query(default=None, description="Pagination cursor from previous page."),
    sort: str = Query(
        default="newest",
        pattern="^(newest|oldest)$",
        description="Publish-date order: newest-first (default) or oldest-first.",
    ),
    with_cil_topics: bool = Query(
        default=False,
        description="When true, populate cil_digest_topics per row (bridge identities + "
        "topic-cluster membership), like the detail endpoint. Off by default to keep the "
        "list light; the show rail opts in for digest-parity topic pills.",
    ),
    audience: AudienceFilter = Query(default="all", description=AUDIENCE_QUERY_DESCRIPTION),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusEpisodesResponse:
    """Paginated episode list with optional feed, title, topic, and date filters.

    The response reflects every served episode in the corpus rows (v2.6.1 #818: not just the
    latest run per feed). ``limit`` raised from 200 → 1000 so callers can fetch the full
    operator-facing set in one request when desired.

    Sync ``def`` (no awaits) so the O(corpus) read runs in FastAPI's threadpool, and it is served
    from the catalog cache, keyed on the row token.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    if content_type in (None, PODCAST_EPISODE):
        rows = current_catalog(root, viewer=viewer)
    elif content_type in catalogued_types():
        rows = [r for r in studio_catalog(root, viewer=viewer) if r.content_type == content_type]
    else:
        raise HTTPException(status_code=400, detail="That content type is not catalogued.")
    titles_by_feed = feed_display_title_by_feed_id(rows)
    rss_by_feed = feed_rss_url_by_feed_id(rows)
    desc_by_feed = feed_description_by_feed_id(rows)
    filtered = filter_rows(
        narrowed(rows, audience, viewer),
        feed_id=feed_id,
        title_q=q,
        topic_q=topic_q,
        since=since,
        until=until,
        has_gi=has_gi,
        has_kg=has_kg,
        has_video=has_video,
    )
    cluster_index = (
        load_topic_cluster_index(root) if (topic_cluster_only or with_cil_topics) else None
    )
    if topic_cluster_only and cluster_index is not None:
        filtered = [
            r
            for r in filtered
            if row_matches_library_topic_cluster_filter(root, r, cluster_index, viewer=viewer)
        ]
    if sort == "oldest":
        # ``filtered`` is newest-first (catalog sort_key); reverse before paginating so the
        # cursor walks oldest-first correctly across pages.
        filtered = list(reversed(filtered))
    offset = decode_catalog_cursor(cursor)
    page_rows, next_cur = slice_page(filtered, offset, limit)
    available = _episode_enrichments_available_by_item(page_rows)
    pills_by_row = (
        cil_digest_topics_for_rows(root, page_rows, cluster_index)
        if with_cil_topics and cluster_index is not None
        else [[] for _ in page_rows]
    )
    items = [
        CorpusEpisodeListItem(
            content_type=_other_type(r),
            metadata_relative_path=r.metadata_relative_path,
            feed_id=r.feed_id,
            # Another type's source is no podcast node.
            source_id=None if _other_type(r) else _podcast_node_id(r.feed_id),
            feed_display_title=resolve_feed_display_title(r, titles_by_feed),
            feed_rss_url=resolve_feed_rss_url(r, rss_by_feed),
            feed_description=resolve_feed_description(r, desc_by_feed),
            feed_display_title_original=r.feed_title_original,
            feed_description_original=r.feed_description_original,
            topics=episode_list_topics(r.summary_bullets),
            summary_title=r.summary_title,
            summary_bullets_preview=list(r.summary_bullets[:4]),
            summary_preview=episode_list_summary_preview(r),
            episode_id=r.episode_id,
            episode_title=r.episode_title,
            episode_title_original=r.episode_title_original,
            publish_date=r.publish_date,
            published_at=r.published_at,
            feed_image_url=r.feed_image_url,
            episode_image_url=r.episode_image_url,
            duration_seconds=r.duration_seconds,
            episode_number=r.episode_number,
            feed_image_local_relpath=r.feed_image_local_relpath,
            episode_image_local_relpath=r.episode_image_local_relpath,
            cil_digest_topics=pills,
            gi_relative_path=r.gi_relative_path or "",
            kg_relative_path=r.kg_relative_path or "",
            has_gi=r.has_gi,
            has_kg=r.has_kg,
            has_video=r.has_video,
            enrichments_available=_row_enrichments_available(root, r, available),
            audience=audience_for(viewer, r.audience),
        )
        for r, pills in zip(page_rows, pills_by_row)
    ]
    feed_echo: str | None = None
    if feed_id is not None:
        feed_echo = feed_id.strip()
    return CorpusEpisodesResponse(
        path=str(root),
        feed_id=feed_echo,
        items=items,
        next_cursor=next_cur,
        total=len(filtered),
    )


@router.get("/corpus/episodes/detail", response_model=CorpusEpisodeDetailResponse)
def corpus_episode_detail(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
    metadata_relpath: str = Query(
        ...,
        description="Metadata file path relative to corpus root (as listed in episodes).",
    ),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusEpisodeDetailResponse:
    """Return full episode metadata and summary fields for one catalog row.

    Sync ``def`` (no awaits) so the catalog scan runs in the threadpool, served from the
    corpus-mtime cache (last-run-only shape, matching this route's existing semantics).
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    target, rel_posix = _episode_metadata_target(root, metadata_relpath)
    rows = current_catalog_last_run(root, viewer=viewer)
    r = next((row for row in rows if row.metadata_relative_path == rel_posix), None)
    if r is None and catalogued_types():
        rows = studio_catalog(root, viewer=viewer)
        r = next((row for row in rows if row.metadata_relative_path == rel_posix), None)
    if r is None:
        raise HTTPException(status_code=404, detail="Metadata not in catalog scan.")
    rss_by_feed = feed_rss_url_by_feed_id(rows)
    desc_by_feed = feed_description_by_feed_id(rows)
    cluster_index = load_topic_cluster_index(root)
    detail_pills = build_cil_digest_topics_for_row(root, r, cluster_index)
    if corpus_served_from_rows():
        bridge_partition = _row_bridge_partition(r.item_id, viewer=viewer)
    else:
        bridge_partition = (
            _load_bridge_partition_summary(root, r.bridge_relative_path) if r.has_bridge else None
        )
    # The metadata file names the transcript. Served from rows there is no file to read: the path
    # derived from the metadata path is the identifier the text-file route reads back from rows.
    if corpus_served_from_rows() and r.item_id is not None:
        transcript_relative_path = (
            derived_transcript_relpath(r.metadata_relative_path) if r.has_transcript else None
        )
    else:
        transcript_relative_path = _read_transcript_relative_path(target, r.metadata_relative_path)
    audio_url, audio_relative_path = episode_audio(root, r)
    transcript_original_relative_path = source_transcript_relpath(root, r, transcript_relative_path)
    return CorpusEpisodeDetailResponse(
        content_type=_other_type(r),
        feed_display_title=r.feed_title if _other_type(r) else None,
        path=str(root),
        metadata_relative_path=r.metadata_relative_path,
        feed_id=r.feed_id,
        feed_rss_url=resolve_feed_rss_url(r, rss_by_feed),
        feed_description=resolve_feed_description(r, desc_by_feed),
        episode_id=r.episode_id,
        episode_title=r.episode_title,
        episode_title_original=r.episode_title_original,
        episode_description=r.episode_description,
        episode_description_original=r.episode_description_original,
        podcast_title_original=r.feed_title_original,
        podcast_description_original=r.feed_description_original,
        publish_date=r.publish_date,
        published_at=r.published_at,
        summary_title=r.summary_title,
        summary_bullets=list(r.summary_bullets),
        summary_text=r.summary_text,
        gi_relative_path=r.gi_relative_path,
        kg_relative_path=r.kg_relative_path,
        bridge_relative_path=r.bridge_relative_path,
        has_gi=r.has_gi,
        has_kg=r.has_kg,
        has_bridge=r.has_bridge,
        feed_image_url=r.feed_image_url,
        episode_image_url=r.episode_image_url,
        duration_seconds=r.duration_seconds,
        episode_number=r.episode_number,
        feed_image_local_relpath=r.feed_image_local_relpath,
        episode_image_local_relpath=r.episode_image_local_relpath,
        cil_digest_topics=detail_pills,
        transcript_relative_path=transcript_relative_path,
        audio_url=audio_url,
        audio_relative_path=audio_relative_path,
        bridge_partition=bridge_partition,
        transcript_original_relative_path=transcript_original_relative_path,
    )


def source_transcript_relpath(
    root: Path, row: CatalogEpisodeRow, transcript_relpath: str | None
) -> str | None:
    """A translated episode's transcript in its own language, ``<stem>.<lang>.txt`` beside the
    English ``<stem>.txt`` (Studio walk S2): served from rows when the item's served transcript
    has both an ``en`` and a ``raw`` variant (``rows_transcript_files`` reads the path back as the
    ``raw`` body), from files when that file exists. None for an episode served in one language."""
    if not transcript_relpath or not transcript_relpath.endswith(".txt"):
        return None
    stem = transcript_relpath[: -len(".txt")]
    if corpus_served_from_rows():
        if row.item_id is None:
            return None
        from podcast_scraper.db import intents
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection

        with read_connection(corpus_ro_engine()) as conn:
            language, variants = intents.served_variants_of(conn, [row.item_id]).get(
                row.item_id, (None, {})
            )
        lang = str(language or "").strip().lower()
        if not lang or lang == "en" or not {"en", "raw"} <= set(variants):
            return None
        return f"{stem}.{lang}.txt"
    lang = str(row.episode_language or "").strip().lower()
    if not lang or lang == "en":
        return None
    candidate = f"{stem}.{lang}.txt"
    safe = safe_relpath_under_corpus_root(root, candidate)
    return candidate if safe and os.path.isfile(safe) else None


def episode_audio(root: Path, row: CatalogEpisodeRow) -> tuple[str | None, str | None]:
    """The episode's ``(audio_url, audio_relative_path)`` for the detail: its enclosure, unchanged
    (the browser plays it; no network here, as Player's ``https_audio_url`` would make), and the
    run's persisted file under the corpus root while it exists. ``content.audio_relpath`` is
    relative to the run, as ``transcript_file_path`` is (``archive/offload._safe_media_path``)."""
    from podcast_scraper.server.content_source import episode_content_block

    content = episode_content_block(root, row)
    url = content.get("media_url")
    audio_url = url.strip() if isinstance(url, str) and url.strip() else None
    relpath = content.get("audio_relpath")
    if not isinstance(relpath, str) or not relpath.strip():
        return audio_url, None
    rel = relpath.strip().replace("\\", "/").lstrip("/")
    meta = row.metadata_relative_path.replace("\\", "/")
    at = meta.rfind("/metadata/")
    corpus_rel = f"{meta[:at]}/{rel}" if at != -1 and not rel.startswith("feeds/") else rel
    safe = safe_relpath_under_corpus_root(root, corpus_rel)
    return audio_url, corpus_rel if safe and os.path.isfile(safe) else None


def _read_transcript_relative_path(
    metadata_abs_path: str, metadata_relative_path: str
) -> str | None:
    """Return the corpus-root-relative transcript path recorded in the
    episode's metadata JSON, or ``None`` when the field is absent.

    Reads ``content.transcript_file_path`` first (canonical, matches
    ``search/indexer.py`` and ``content_source.py``) and falls back
    to ``content.transcript_file`` for legacy metadata. Read errors and
    JSON parse errors return ``None`` — an absent transcript reference
    is expected on episodes ingested by a summary-only path.

    The value stored in the metadata JSON is typically relative to the
    feed-run root (``transcripts/<slug>.txt``), while the client wants a
    corpus-root-relative path (``feeds/<feed>/<run>/transcripts/…``) so
    it can pass it straight to ``GET /api/corpus/text-file`` without a
    second resolution step. Values already starting with ``feeds/`` are
    passed through unchanged.
    """
    try:
        with open(metadata_abs_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    content = payload.get("content") if isinstance(payload, dict) else None
    if not isinstance(content, dict):
        return None
    raw: str | None = None
    for key in ("transcript_file_path", "transcript_file"):
        candidate = content.get(key)
        if isinstance(candidate, str) and candidate.strip():
            raw = candidate.strip().replace("\\", "/")
            break
    if raw is None:
        return None
    if raw.startswith("feeds/"):
        return raw
    if "/" in raw:
        # Prefix with the feed-run root derived from ``feeds/<feed>/<run>/metadata/…``
        parent = metadata_relative_path.replace("\\", "/")
        marker = "/metadata/"
        idx = parent.rfind(marker)
        if idx != -1:
            feed_run_root = parent[:idx]
            return f"{feed_run_root}/{raw}"
    return raw


def _row_bridge_partition(item_id: int | None, *, viewer: Viewer) -> BridgePartitionSummary | None:
    """The identity partition of an item from the rows (``intents.item_identity_partition``),
    summed over the entity types; no bridge.json is read."""
    if item_id is None:
        return None
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        by_type = intents.item_identity_partition(conn, [item_id], viewer=viewer)[item_id].values()
    sums = {k: sum(t[k] for t in by_type) for k in ("gi_only", "kg_only", "both")}
    return BridgePartitionSummary(**sums, total=sum(sums.values()))


def _load_bridge_partition_summary(
    root: Path, bridge_relative_path: str | None
) -> BridgePartitionSummary | None:
    """Read ``bridge.json`` and count ``gi_only`` / ``kg_only`` / ``both`` identities.

    Returns ``None`` on any read / parse failure or when the file is
    missing — callers treat that as "no bridge data", matching the
    legacy per-episode rendering path. #656 Stage B. Served from rows, None: the bridge is not
    imported (operator, 2026-11-30), and the partition counts every identity type by its GI and KG
    sources, which plan row 19 derives from rows (database, 2026-11-30).
    """
    if corpus_served_from_rows():
        return None
    if not bridge_relative_path:
        return None
    root_s = os.path.normpath(str(root.resolve()))
    target = os.path.normpath(os.path.join(root_s, bridge_relative_path))
    if not target.startswith(root_s + os.sep) and target != root_s:
        return None
    try:
        # codeql[py/path-injection] -- target normalized + prefix-guarded above.
        with open(target, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return _bridge_partition(payload)


def _bridge_partition(payload: Any) -> BridgePartitionSummary | None:
    """A bridge document's identities counted by source; None when it holds no identity list."""
    identities = payload.get("identities") if isinstance(payload, dict) else None
    if not isinstance(identities, list):
        return None
    gi_only = 0
    kg_only = 0
    both = 0
    for row in identities:
        if not isinstance(row, dict):
            continue
        sources_raw = row.get("sources")
        sources: dict[str, Any] = sources_raw if isinstance(sources_raw, dict) else {}
        gi = bool(sources.get("gi"))
        kg = bool(sources.get("kg"))
        if gi and kg:
            both += 1
        elif gi:
            gi_only += 1
        elif kg:
            kg_only += 1
    return BridgePartitionSummary(
        gi_only=gi_only, kg_only=kg_only, both=both, total=gi_only + kg_only + both
    )


@router.get("/corpus/episodes/similar", response_model=CorpusSimilarEpisodesResponse)
def corpus_episodes_similar(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
    metadata_relpath: str = Query(
        ...,
        description="Source metadata path relative to corpus root (episodes list).",
    ),
    top_k: int = Query(default=8, ge=1, le=25, description="Max peer episodes after dedupe."),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusSimilarEpisodesResponse:
    """Semantic peers via the LanceDB index; 200 with ``error`` when index missing.

    Sync ``def`` (no awaits) so the catalog scan runs in the threadpool, served from the
    corpus-mtime cache (last-run-only, matching this route's existing semantics).
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    _target, rel_posix = _episode_metadata_target(root, metadata_relpath)
    catalog_rows = current_catalog_last_run(root, viewer=viewer)
    if corpus_served_from_rows():
        r = next((row for row in catalog_rows if row.metadata_relative_path == rel_posix), None)
    else:
        r = catalog_row_for_metadata_path(root, rel_posix)
    if r is None:
        raise HTTPException(status_code=404, detail="Metadata not in catalog scan.")

    by_scope = index_rows_by_feed_episode(catalog_rows)
    outcome = run_similar_episodes(
        root,
        summary_title=r.summary_title,
        summary_bullets=r.summary_bullets,
        episode_title=r.episode_title,
        source_feed_id=r.feed_id,
        source_episode_id=r.episode_id,
        top_k=top_k,
        viewer=viewer,
    )
    if outcome.error:
        return CorpusSimilarEpisodesResponse(
            path=str(root),
            source_metadata_relative_path=r.metadata_relative_path,
            query_used=outcome.query_used,
            items=[],
            error=outcome.error,
            detail=outcome.detail,
        )
    models = _similar_items_to_response_models(outcome.items, by_scope)
    return CorpusSimilarEpisodesResponse(
        path=str(root),
        source_metadata_relative_path=r.metadata_relative_path,
        query_used=outcome.query_used,
        items=models,
    )
