"""GET /api/corpus/coverage — GI/KG artifact presence by month and feed (dashboard)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from fastapi import APIRouter, Depends, Query, Request

from podcast_scraper.content_types import GI, KG, PODCAST_EPISODE, registry, type_label
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.catalog_cache import current_catalog
from podcast_scraper.server.pathutil import resolved_corpus_root_str
from podcast_scraper.server.routes.corpus_library import _resolve_corpus_root
from podcast_scraper.server.schemas import (
    CorpusCoverageResponse,
    CoverageByMonthItem,
    CoverageFeedItem,
    CoverageTypeItem,
)
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["corpus"])


@dataclass
class _MonthAgg:
    total: int = 0
    with_gi: int = 0
    with_kg: int = 0
    with_both: int = 0


@dataclass
class _FeedAgg:
    total: int = 0
    with_gi: int = 0
    with_kg: int = 0
    display_title: str = ""


#: The types whose presence alone leaves the response as it was: the podcast figures.
_BUILT_IN = frozenset({PODCAST_EPISODE, "news_article"})


def _by_type(*, viewer: Viewer) -> list[CoverageTypeItem] | None:
    """What the corpus holds, type by type, or ``None`` when it holds only podcasts and news.

    A type expects KG and GI only when its stage profile runs them. A type nothing registers (an
    uninstalled extension's) is listed and not counted."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        counts = intents.content_type_counts(conn, viewer=viewer)
    if not {c["content_type"] for c in counts} - _BUILT_IN:
        return None
    types = registry()[0]
    out = []
    for c in counts:
        name, total = c["content_type"], c["total"]
        ctype = types.get(name)
        kg = ctype is not None and ctype.stage_profile.runs(KG)
        gi = ctype is not None and ctype.stage_profile.runs(GI)
        listed = ctype is not None and (ctype.catalogued or name == PODCAST_EPISODE)
        # News is listed by its own views (Library, News), whatever the catalog holds.
        unlisted = 0 if name == "news_article" else (c["unpathed"] if listed else total)
        out.append(
            CoverageTypeItem(
                content_type=name,
                label=type_label(name),
                registered=ctype is not None,
                counted=ctype is not None,
                total=total,
                expects_kg=kg,
                expects_gi=gi,
                with_kg=c["with_kg"],
                with_gi=c["with_gi"],
                missing_kg=total - c["with_kg"] if kg else 0,
                missing_gi=total - c["with_gi"] if gi else 0,
                unlisted=unlisted,
            )
        )
    return out


@router.get("/corpus/coverage", response_model=CorpusCoverageResponse)
def corpus_coverage(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus root. Omit to use server default output_dir.",
    ),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusCoverageResponse:
    """Scan catalog once; check sibling ``*.gi.json`` / ``*.kg.json`` existence per episode.

    Uses the cumulative (all-runs, deduped by ``(feed_id, episode_id)``) reader so coverage
    reflects EVERY episode in the corpus, not just the latest run per feed — otherwise an
    episode that lives only in an older ``run_*`` dir is silently dropped from the totals
    and GI/KG percentages (the #877 under-count; cf. library/metrics which already do this).

    Sync ``def`` (no awaits) so the scan runs in the threadpool, served from the shared
    corpus-mtime catalog cache.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    root_safe = resolved_corpus_root_str(root, anchor)
    rows = current_catalog(root, viewer=viewer)

    total_episodes = len(rows)
    with_gi = sum(1 for r in rows if r.has_gi)
    with_kg = sum(1 for r in rows if r.has_kg)
    with_both = sum(1 for r in rows if r.has_gi and r.has_kg)
    with_neither = sum(1 for r in rows if not r.has_gi and not r.has_kg)

    by_month_map: Dict[str, _MonthAgg] = {}
    for r in rows:
        pd = r.publish_date
        if not pd or len(pd) < 7:
            continue
        month = pd[:7]
        agg = by_month_map.setdefault(month, _MonthAgg())
        agg.total += 1
        if r.has_gi:
            agg.with_gi += 1
        if r.has_kg:
            agg.with_kg += 1
        if r.has_gi and r.has_kg:
            agg.with_both += 1

    by_month = [
        CoverageByMonthItem(
            month=m,
            total=a.total,
            with_gi=a.with_gi,
            with_kg=a.with_kg,
            with_both=a.with_both,
        )
        for m, a in sorted(by_month_map.items(), key=lambda kv: kv[0])
    ]

    by_feed_map: Dict[str, _FeedAgg] = {}
    for r in rows:
        fid = (r.feed_id or "").strip() or "(unknown)"
        feed_agg = by_feed_map.setdefault(fid, _FeedAgg())
        feed_agg.total += 1
        if r.has_gi:
            feed_agg.with_gi += 1
        if r.has_kg:
            feed_agg.with_kg += 1
        ft = r.feed_title
        if isinstance(ft, str) and ft.strip() and not feed_agg.display_title:
            feed_agg.display_title = ft.strip()

    by_feed = [
        CoverageFeedItem(
            feed_id=fid,
            display_title=feed_agg.display_title or fid,
            total=feed_agg.total,
            with_gi=feed_agg.with_gi,
            with_kg=feed_agg.with_kg,
        )
        for fid, feed_agg in by_feed_map.items()
    ]
    by_feed.sort(key=lambda x: ((x.with_gi / x.total) if x.total else 0.0, x.feed_id))

    return CorpusCoverageResponse(
        path=str(root_safe),
        total_episodes=total_episodes,
        with_gi=with_gi,
        with_kg=with_kg,
        with_both=with_both,
        with_neither=with_neither,
        by_month=by_month,
        by_feed=by_feed,
        by_type=_by_type(viewer=viewer),
    )
