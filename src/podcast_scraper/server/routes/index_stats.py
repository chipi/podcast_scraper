"""GET /api/index/stats — LanceDB vector index metrics + staleness (GitHub #507).

The index holds every show's vectors, a show in review's too. ``feeds_indexed`` names a show in
review to the admin alone (RFC-138 §3): anyone else reads it less the feeds outside the public
catalog, as a show in review is absent from every other read. The totals (``total_vectors``,
``doc_type_counts``) are screened the same way (database's ruling, 2026-12-13): anyone else counts
the public feeds' rows and the rows naming no feed, summed from the cached scan's per-feed counts,
so no request reads the index for it.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Query, Request

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.corpus_scope import normalize_feed_id
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.index_rebuild import rebuild_status_snapshot
from podcast_scraper.server.index_staleness import compute_index_staleness
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import (
    IndexStatsBody,
    IndexStatsEnvelope,
    IndexTimeseriesMonth,
    IndexTimeseriesResponse,
)
from podcast_scraper.server.single_flight import single_flight
from podcast_scraper.server.viewer_access import operator_viewer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["index"])


def _canonical_feeds_indexed(raw: list[str]) -> list[str]:
    """Deduplicate and sort feed ids the same way as the corpus catalog (strip / normalize)."""
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        n = normalize_feed_id(item)
        if n is None:
            continue
        if n not in seen:
            seen.add(n)
            out.append(n)
    out.sort()
    return out


def _resolve_corpus_root(path: str | None, fallback: Path | None) -> Path | None:
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, fallback)
    return fallback


@router.get("/index/stats", response_model=IndexStatsEnvelope)
def index_stats(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus output dir (contains search/). Omit to use server default output_dir.",
    ),
    embedding_model: str | None = Query(
        default=None,
        description=(
            "Optional embedding model id to compare with the on-disk index; "
            "defaults to Config.vector_embedding_model when omitted."
        ),
    ),
) -> IndexStatsEnvelope:
    """Return LanceDB index statistics when ``<corpus>/search/lance_index`` is loadable."""
    fallback = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, fallback)
    if root is None:
        return IndexStatsEnvelope(available=False, reason="no_corpus_path")
    # Concurrent callers for one corpus + model share ONE computation (single_flight.py: the
    # 2026-10-15 operator smoke saw this at ~200 s per call while retries piled up).
    envelope = single_flight(
        ("index_stats", str(root), embedding_model),
        lambda: _index_stats(request, root, embedding_model),
    )
    if envelope.stats is None or operator_viewer(request).sees_review:
        return envelope
    public = {normalize_feed_id(r.feed_id) for r in cached_catalog(root, viewer=Viewer.PUBLIC)}
    shown = [f for f in envelope.stats.feeds_indexed if f in public]
    update: dict[str, object] = {"feeds_indexed": shown}
    from podcast_scraper.search.hybrid_search import lance_index_dir
    from podcast_scraper.search.lance_index_stats import read_lance_index_stats

    raw = read_lance_index_stats(lance_index_dir(root.resolve()))
    if raw is not None:
        types: dict[str, int] = {}
        for feed, counts in raw.counts_by_feed.items():
            if feed and normalize_feed_id(feed) not in public:
                continue
            for dt, n in counts.items():
                types[dt] = types.get(dt, 0) + n
        update["total_vectors"] = sum(types.values())
        update["doc_type_counts"] = types
    return envelope.model_copy(update={"stats": envelope.stats.model_copy(update=update)})


def _index_stats(request: Request, root: Path, embedding_model: str | None) -> IndexStatsEnvelope:
    rb_prog, rb_queued, rb_err = rebuild_status_snapshot(request.app, root)
    from podcast_scraper.search.hybrid_search import lance_index_dir

    index_dir = (root / "search").resolve()
    lance_dir = lance_index_dir(root.resolve())
    from podcast_scraper.search.lance_index_stats import read_lance_index_stats

    read_error_reason: str | None = None
    try:
        raw = read_lance_index_stats(lance_dir)
    except Exception as exc:  # noqa: BLE001 — a monitoring endpoint must never 500 on an
        # unreadable index. #1546: LanceDB's Rust layer hit a Permission-denied on a build-time
        # ``/root/.cargo`` path under the non-root runtime user, crashing /index/stats on every
        # poll (15 errors in 3 min). Report the index as unavailable instead. The underlying
        # packaging root cause (why LanceDB reaches a build path at runtime) is tracked separately.
        logger.warning(
            "index/stats: LanceDB read failed for %s (%s); reporting index unavailable",
            lance_dir,
            exc,
        )
        raw, read_error_reason = None, "index_unreadable"
    if raw is None:
        reason = read_error_reason or "no_index"
        st = compute_index_staleness(
            root,
            index_available=False,
            index_reason=reason,
            index_last_updated=None,
            index_embedding_model=None,
            embedding_model_query=embedding_model,
        )
        return IndexStatsEnvelope(
            available=False,
            reason=reason,
            index_path=str(index_dir),
            reindex_recommended=st.reindex_recommended,
            reindex_reasons=st.reindex_reasons,
            artifact_newest_mtime=st.artifact_newest_mtime,
            search_root_hints=st.search_root_hints,
            rebuild_in_progress=rb_prog,
            rebuild_queued=rb_queued,
            rebuild_last_error=rb_err,
        )

    body = IndexStatsBody(
        total_vectors=raw.total_vectors,
        doc_type_counts=dict(raw.doc_type_counts),
        feeds_indexed=_canonical_feeds_indexed(list(raw.feeds_indexed)),
        embedding_model=raw.embedding_model or "",
        embedding_dim=raw.embedding_dim or 0,
        last_updated=raw.last_updated or "",
        index_size_bytes=raw.index_size_bytes,
    )
    st = compute_index_staleness(
        root,
        index_available=True,
        index_reason=None,
        index_last_updated=raw.last_updated,
        index_embedding_model=raw.embedding_model,
        embedding_model_query=embedding_model,
        index_embedding_provider=raw.embedding_provider,
    )
    return IndexStatsEnvelope(
        available=True,
        index_path=str(index_dir),
        stats=body,
        reindex_recommended=st.reindex_recommended,
        reindex_reasons=st.reindex_reasons,
        artifact_newest_mtime=st.artifact_newest_mtime,
        search_root_hints=st.search_root_hints,
        rebuild_in_progress=rb_prog,
        rebuild_queued=rb_queued,
        rebuild_last_error=rb_err,
    )


@router.get("/index/timeseries", response_model=IndexTimeseriesResponse)
def index_timeseries(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus output dir (contains search/). Omit to use server default output_dir.",
    ),
) -> IndexTimeseriesResponse:
    """Return indexed-document counts by publish month × doc_type.

    Reads each index row's ``publish_date`` + ``doc_type`` so the Index section
    can chart what the index covers over time, broken down by document type.
    Always 200; empty ``by_month`` when no corpus/index is loadable.
    """
    fallback = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, fallback)
    if root is None:
        return IndexTimeseriesResponse(available=False)

    from podcast_scraper.search.hybrid_search import lance_index_dir

    lance_dir = lance_index_dir(root.resolve())
    from podcast_scraper.search.lance_index_stats import read_lance_doc_type_by_month

    # Counted every row, a show in review's months and counts reached a creator against the
    # screened /index/stats (the fable advisor's review, 2026-12-14): the same public feeds here.
    shows = (
        None
        if operator_viewer(request).sees_review
        else {
            f
            for r in cached_catalog(root, viewer=Viewer.PUBLIC)
            if (f := normalize_feed_id(r.feed_id))
        }
    )
    try:
        by_month = read_lance_doc_type_by_month(lance_dir, shows=shows)
    except Exception as exc:  # noqa: BLE001 — same guard as /index/stats above (#1546): a
        # monitoring endpoint must never 500 on an unreadable index (LanceDB's Rust layer raises on
        # ``/root/.cargo`` build path under the non-root runtime user). Report unavailable instead.
        logger.warning(
            "index/timeseries: LanceDB read failed for %s (%s); reporting index unavailable",
            lance_dir,
            exc,
        )
        return IndexTimeseriesResponse(available=False)
    doc_types = sorted({dt for bucket in by_month.values() for dt in bucket})
    return IndexTimeseriesResponse(
        available=bool(by_month),
        by_month=[IndexTimeseriesMonth(month=m, doc_types=by_month[m]) for m in sorted(by_month)],
        doc_types=doc_types,
    )
