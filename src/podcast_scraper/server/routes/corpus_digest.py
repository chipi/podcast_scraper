"""GET /api/corpus/digest — Corpus Digest."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from podcast_scraper import perf_cache
from podcast_scraper.content_types import catalogued_types, PODCAST_EPISODE
from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.graph_id_utils import topic_node_id
from podcast_scraper.search.corpus_search import run_corpus_search
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.cil_digest_topics import (
    cil_digest_topics_for_rows,
    load_topic_cluster_index,
)
from podcast_scraper.server.corpus_catalog import (
    CatalogEpisodeRow,
    episode_list_summary_preview,
    feed_description_by_feed_id,
    feed_display_title_by_feed_id,
    feed_rss_url_by_feed_id,
    resolve_feed_description,
    resolve_feed_display_title,
    resolve_feed_rss_url,
)
from podcast_scraper.server.corpus_digest import (
    DIGEST_MAX_TOPICS_PER_REQUEST,
    digest_row_dict,
    DIGEST_TOPIC_SEARCH_TOP_K,
    diversify_digest_rows,
    diversify_types_rows,
    episode_in_utc_window,
    filter_rows_in_window,
    load_digest_topics,
    lookup_scope_index,
    meta_episode_key,
    since_str_for_search,
    utc_bounds_for_window,
)
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import (
    CorpusDigestResponse,
    CorpusDigestRow,
    CorpusDigestTopicBand,
    CorpusDigestTopicHit,
)
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["corpus"])

_MAX_ROWS_FULL_DEFAULT = 36
_MAX_ROWS_FULL_ABS = 50
_MAX_ROWS_COMPACT_DEFAULT = 8
_MAX_ROWS_COMPACT_ABS = 8
_PER_FEED_FULL = 3
_PER_FEED_COMPACT = 2
_MAX_HITS_PER_TOPIC = 8

# Central perf_cache namespaces (see podcast_scraper.perf_cache):
#  * digest_bands — the expensive topic-band searches (one hybrid LanceDB search
#    per configured topic; changes on REINDEX, and served from rows on a catalog
#    change too: :func:`_bands_token`).
#  * the catalog rows come from the shared last-run catalog cache
#    (``catalog_cache.cached_catalog_last_run``, corpus-mtime token): one copy for
#    every route, not a second one here.
_BANDS_NS = "digest_bands"
_TOKEN_BITS = (1 << 52) - 1


def _bands_token(lance_dir: Path) -> float:
    """The bands' cache token: the index's mtime, and served from rows the catalog's token too.
    An unpublish moves the corpus revision, not the index (RFC-138): on the mtime alone the
    public's bands kept the unpublished show's hits until the next index build."""
    lance = perf_cache.lance_mtime(lance_dir)
    if not corpus_served_from_rows():
        return lance
    return float(hash((lance, catalog_cache.catalog_token())) & _TOKEN_BITS)


def clear_digest_topics_cache() -> None:
    """Drop the digest band + catalog-rows caches (tests / explicit hooks). The
    caches also self-invalidate via their mtime tokens."""
    perf_cache.clear(_BANDS_NS)
    perf_cache.clear(catalog_cache.CATALOG_LAST_RUN_NS)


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


def _iso_z(dt: datetime) -> str:
    u = dt.astimezone(timezone.utc)
    s = u.isoformat()
    return s.replace("+00:00", "Z")


def _linkable_topic_id(
    root: Path, anchor: Path | str | None, graph_topic_id: str, *, viewer: Viewer
) -> str:
    """*graph_topic_id* when at least one episode names it, else "": the band's heading opens the
    topic's rail, which shows nothing for a topic no episode names (the id is made from the band's
    label, so it need not exist). Asks the rail's own source, so both builds agree with their rail.
    """
    if not graph_topic_id:
        return ""
    from podcast_scraper.server.routes.corpus_library import node_episodes

    _canon, rows, _truncated, _total = node_episodes(root, anchor, graph_topic_id, 1, viewer=viewer)
    return graph_topic_id if rows else ""


def _topic_band_for_query(
    root: Path,
    topic_id: str,
    label: str,
    query: str,
    *,
    anchor: Path | str | None = None,
    start: datetime,
    end: datetime,
    since: str,
    scope: dict[tuple[str, str], CatalogEpisodeRow],
    feed_titles_by_feed_id: dict[str, str],
    feed_rss_urls_by_feed_id: dict[str, str],
    feed_descriptions_by_feed_id: dict[str, str],
    viewer: Viewer,
) -> CorpusDigestTopicBand | None:
    """Run one semantic search; map hits to catalog rows inside the digest window.

    Waits for the search: a band dropped for being slow would leave the digest missing a topic until
    the next reindex, since the digest is cached against the index.
    """
    outcome = run_corpus_search(
        root,
        query,
        since=since,
        top_k=DIGEST_TOPIC_SEARCH_TOP_K,
        dedupe_kg_surfaces=False,
        viewer=viewer,
    )

    if outcome.error:
        return None

    best: dict[str, tuple[float, CorpusDigestTopicHit]] = {}
    for row in outcome.results:
        meta = dict(row.get("metadata") or {})
        key = meta_episode_key(meta)
        if key is None:
            continue
        catalog_row = scope.get(key)
        if catalog_row is None:
            continue
        if not episode_in_utc_window(catalog_row, start, end):
            continue
        score = float(row.get("score", 0.0))
        rel = catalog_row.metadata_relative_path
        prev = best.get(rel)
        if prev is not None and score <= prev[0]:
            continue
        fn = catalog_row.feed_id
        best[rel] = (
            score,
            CorpusDigestTopicHit(
                metadata_relative_path=rel,
                episode_title=catalog_row.episode_title,
                feed_id=fn,
                feed_display_title=resolve_feed_display_title(catalog_row, feed_titles_by_feed_id),
                feed_rss_url=resolve_feed_rss_url(catalog_row, feed_rss_urls_by_feed_id),
                feed_description=resolve_feed_description(
                    catalog_row, feed_descriptions_by_feed_id
                ),
                score=score,
                summary_preview=episode_list_summary_preview(catalog_row),
                episode_id=catalog_row.episode_id,
                publish_date=catalog_row.publish_date,
                published_at=catalog_row.published_at,
                gi_relative_path=catalog_row.gi_relative_path,
                kg_relative_path=catalog_row.kg_relative_path,
                has_gi=catalog_row.has_gi,
                has_kg=catalog_row.has_kg,
                feed_image_url=catalog_row.feed_image_url,
                episode_image_url=catalog_row.episode_image_url,
                duration_seconds=catalog_row.duration_seconds,
                episode_number=catalog_row.episode_number,
                feed_image_local_relpath=catalog_row.feed_image_local_relpath,
                episode_image_local_relpath=catalog_row.episode_image_local_relpath,
            ),
        )

    ranked = sorted(best.values(), key=lambda x: x[0], reverse=True)
    hits = [h for _, h in ranked[:_MAX_HITS_PER_TOPIC]]
    if not hits:
        return None
    # #1933: READ path — the one topic mint GI and KG write with (CADR-003).
    graph_topic_id = _linkable_topic_id(root, anchor, topic_node_id(label), viewer=viewer)
    return CorpusDigestTopicBand(
        topic_id=topic_id,
        label=label,
        query=query,
        graph_topic_id=graph_topic_id,
        hits=hits,
    )


# A plain ``def``: FastAPI runs it in its worker threadpool. As ``async def`` with no await, the
# cold build (113.5 s on the first request after the 2026-10-03 deploy) ran ON the event loop and
# froze every other request — the post-deploy smoke's /api/app/me timed out behind it.
def _other_types_rows(
    root: Path, start: datetime, end: datetime, *, viewer: Viewer
) -> dict[str, list[CatalogEpisodeRow]]:
    """The window's items of each catalogued type but podcasts, newest first, by type."""
    if not catalogued_types():
        return {}
    out: dict[str, list[CatalogEpisodeRow]] = {}
    for r in filter_rows_in_window(catalog_cache.studio_catalog(root, viewer=viewer), start, end):
        if r.content_type != PODCAST_EPISODE:
            out.setdefault(r.content_type, []).append(r)
    return out


@router.get("/corpus/digest", response_model=CorpusDigestResponse)
def corpus_digest(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
    window: Literal["all", "24h", "7d", "1mo", "since"] = Query(
        default="all",
        description=(
            "Time window (UTC). all = no lower bound (publish dates from 1970-01-01). "
            "Rolling: 24h, 7d. 1mo = previous calendar month. since = from YYYY-MM-DD. "
            "Ignored when compact=true (forces 24h)."
        ),
    ),
    since: str | None = Query(
        default=None,
        description="Required when window=since (YYYY-MM-DD).",
    ),
    compact: bool = Query(
        default=False,
        description="Library glance: force 24h, smaller cap, omit topics.",
    ),
    include_topics: bool = Query(
        default=True,
        description="Include semantic topic bands (Digest tab). Ignored when compact=true.",
    ),
    max_rows: int | None = Query(
        default=None,
        description="Optional row cap; server clamps to safe maximum.",
    ),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusDigestResponse:
    """Return digest rows and optional semantic topic bands for the corpus window."""
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    now_utc = datetime.now(timezone.utc)

    eff_window: Literal["all", "24h", "7d", "1mo", "since"] = "24h" if compact else window
    try:
        start, end = utc_bounds_for_window(eff_window, since=since, now_utc=now_utc)
    except ValueError as exc:
        if str(exc) == "since_required":
            raise HTTPException(
                status_code=400,
                detail="Query parameter 'since' (YYYY-MM-DD) is required when window=since.",
            ) from exc
        raise HTTPException(status_code=400, detail="Invalid window.") from exc

    if compact:
        default_cap = _MAX_ROWS_COMPACT_DEFAULT
        abs_cap = _MAX_ROWS_COMPACT_ABS
        per_feed = _PER_FEED_COMPACT
        want_topics = False
    else:
        default_cap = _MAX_ROWS_FULL_DEFAULT
        abs_cap = _MAX_ROWS_FULL_ABS
        per_feed = _PER_FEED_FULL
        want_topics = include_topics

    row_cap = default_cap if max_rows is None else int(max_rows)
    row_cap = max(1, min(row_cap, abs_cap))

    # Catalog rows are a full metadata scan that only changes on INGEST: the shared
    # last-run cache (corpus-mtime token), the same rows build_catalog_rows returns.
    catalog = catalog_cache.current_catalog_last_run(root, viewer=viewer)
    in_window = filter_rows_in_window(catalog, start, end)
    picked = diversify_digest_rows(
        in_window,
        max_rows=row_cap,
        per_feed_cap=per_feed,
    )
    # The other catalogued types, each under the same caps of its own, merged newest first. The
    # topic bands stay the podcasts'.
    others = _other_types_rows(root, start, end, viewer=viewer)
    if others:
        for rows_of_type in others.values():
            picked += diversify_types_rows(rows_of_type, max_rows=row_cap, per_feed_cap=per_feed)
            in_window += rows_of_type
        picked.sort(key=lambda r: r.sort_key())
    titles_by_feed = feed_display_title_by_feed_id(catalog)
    rss_by_feed = feed_rss_url_by_feed_id(catalog)
    desc_by_feed = feed_description_by_feed_id(catalog)
    cluster_index = None if compact else load_topic_cluster_index(root)
    pills_by_row = (
        cil_digest_topics_for_rows(root, picked, cluster_index)
        if cluster_index is not None
        else [[] for _ in picked]
    )
    row_models: list[CorpusDigestRow] = []
    for r, pills in zip(picked, pills_by_row):
        cil_payload: list[dict[str, Any]] = [p.model_dump() for p in pills]
        row_models.append(
            CorpusDigestRow(
                content_type=None if r.content_type == PODCAST_EPISODE else r.content_type,
                **digest_row_dict(
                    r,
                    feed_titles_by_feed_id=titles_by_feed,
                    feed_rss_urls_by_feed_id=rss_by_feed,
                    feed_descriptions_by_feed_id=desc_by_feed,
                    cil_digest_topics=cil_payload,
                ),
            )
        )

    topics: list[CorpusDigestTopicBand] = []
    topics_reason: str | None = None

    if want_topics:
        scope = lookup_scope_index(catalog)
        since_s = since_str_for_search(start)
        topics_cfg = load_digest_topics()[:DIGEST_MAX_TOPICS_PER_REQUEST]

        # ADR-099 (#995): a full probe search (~0.2s) just to detect a missing index is
        # wasteful — check the LanceDB index on disk instead.
        from podcast_scraper.search.hybrid_search import lance_index_dir

        lance_dir = lance_index_dir(root)
        has_index = lance_dir.is_dir() and any(lance_dir.iterdir())
        if not has_index:
            topics_reason = "no_index"
        elif topics_cfg:
            # Cache the expensive bands per (corpus, window, since-day, band-config),
            # stamped with the lance mtime — self-invalidates on reindex (#1276).
            cache_key = (
                str(root.resolve()),
                eff_window,
                since_s or "",
                tuple((t["id"], t["query"]) for t in topics_cfg),
                viewer.value,
            )

            def _compute_bands() -> list[CorpusDigestTopicBand]:
                # ADR-099 Stage 2 (#995): the topic-band searches are independent reads on the
                # shared (pooled, warm) index — run them concurrently instead of one after another.
                # With the per-query cost now ~0.2s, sequential bands made the digest ~Nx0.2s; in
                # parallel the wall-clock is ~one band. LanceDB reads are concurrent-safe.
                def _band(t: dict) -> CorpusDigestTopicBand | None:
                    return _topic_band_for_query(
                        root,
                        t["id"],
                        t["label"],
                        t["query"],
                        anchor=anchor,
                        start=start,
                        end=end,
                        since=since_s,
                        scope=scope,
                        feed_titles_by_feed_id=titles_by_feed,
                        feed_rss_urls_by_feed_id=rss_by_feed,
                        feed_descriptions_by_feed_id=desc_by_feed,
                        viewer=viewer,
                    )

                # #1205: warm the native search stack (query-embedding model + LanceDB) with ONE
                # serial query before fanning out. Concurrent first-touch of the native layers is
                # the fragile moment; one inline query initialises them before the parallel bands
                # hit them. Run the first band inline, then the rest concurrently (order kept).
                warmed = _band(topics_cfg[0])
                out = [warmed] if warmed is not None else []
                rest = topics_cfg[1:]
                if rest:
                    with ThreadPoolExecutor(max_workers=min(len(rest), 8)) as ex:
                        out += [band for band in ex.map(_band, rest) if band is not None]
                return out

            topics = list(
                perf_cache.get_or_compute(
                    _BANDS_NS, cache_key, _bands_token(lance_dir), _compute_bands
                )
            )

    return CorpusDigestResponse(
        path=str(root),
        window=eff_window,
        window_start_utc=_iso_z(start),
        window_end_utc=_iso_z(end),
        compact=compact,
        rows=row_models,
        rows_in_window=len(in_window),
        topics=topics,
        topics_unavailable_reason=topics_reason,
    )
