"""Corpus aggregates and ``run.json`` discovery for the GI/KG dashboard."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.corpus_scope import normalize_feed_id
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.corpus_digest import load_digest_topics
from podcast_scraper.server.public_scope import public_scope
from podcast_scraper.server.routes.corpus_library import _resolve_corpus_root
from podcast_scraper.server.schemas import (
    CorpusRunsSummaryResponse,
    CorpusRunSummaryItem,
    CorpusStatsResponse,
)
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["corpus"])

_MAX_RUN_JSON_FILES = 150


def _float_metric(m: dict[str, Any], key: str) -> float | None:
    v = m.get(key)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _int_metric(m: dict[str, Any], key: str) -> int | None:
    v = m.get(key)
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    return None


# ``run.json`` written before #fix used ``json.dumps(..., default=str)`` on dataclass rows.
_LEGACY_EP_STATUS_RE = re.compile(
    r"""status=(?:'(?P<s1>ok|failed|skipped)'|\"(?P<s2>ok|failed|skipped)\")""",
)


def _episode_outcomes(m: dict[str, Any]) -> dict[str, int]:
    outcomes: dict[str, int] = {"ok": 0, "failed": 0, "skipped": 0}
    statuses = m.get("episode_statuses")
    if not isinstance(statuses, list):
        return outcomes
    for row in statuses:
        if isinstance(row, dict):
            st = row.get("status")
            if st in outcomes:
                outcomes[str(st)] += 1
            continue
        if isinstance(row, str):
            match = _LEGACY_EP_STATUS_RE.search(row)
            if match:
                key = match.group("s1") or match.group("s2")
                if key in outcomes:
                    outcomes[key] += 1
    return outcomes


def _run_item(raw: dict[str, Any], rel: str, feed_id: str | None) -> CorpusRunSummaryItem:
    """A run's compact row from the ``ingestion_runs`` row's ``summary`` (a ``run.json`` body)."""
    metrics_any = raw.get("metrics")
    m: dict[str, Any] = metrics_any if isinstance(metrics_any, dict) else {}
    rid = raw.get("run_id")
    cat = raw.get("created_at")
    return CorpusRunSummaryItem(
        relative_path=rel,
        run_id=str(rid) if rid is not None else "",
        created_at=str(cat) if isinstance(cat, str) else None,
        run_duration_seconds=_float_metric(m, "run_duration_seconds"),
        episodes_scraped_total=_int_metric(m, "episodes_scraped_total"),
        errors_total=_int_metric(m, "errors_total"),
        gi_artifacts_generated=_int_metric(m, "gi_artifacts_generated"),
        kg_artifacts_generated=_int_metric(m, "kg_artifacts_generated"),
        time_scraping_seconds=_float_metric(m, "time_scraping"),
        time_parsing_seconds=_float_metric(m, "time_parsing"),
        time_normalizing_seconds=_float_metric(m, "time_normalizing"),
        time_io_and_waiting_seconds=_float_metric(m, "time_io_and_waiting"),
        episode_outcomes=_episode_outcomes(m),
        # #656 Stage B: #652 Part B filter counters (ads, dialogue, topic
        # normalization, entity-kind repair). ``_int_metric`` returns
        # ``None`` when the field is absent — legacy runs pre-#652 render
        # with "—" in the viewer instead of "0".
        ads_filtered_count=_int_metric(m, "ads_filtered_count"),
        dialogue_insights_dropped_count=_int_metric(m, "dialogue_insights_dropped_count"),
        topics_normalized_count=_int_metric(m, "topics_normalized_count"),
        entity_kinds_repaired_count=_int_metric(m, "entity_kinds_repaired_count"),
        # #656 Stage D: #663 pre-extraction ad-region excision counters.
        ad_chars_excised_preroll=_int_metric(m, "ad_chars_excised_preroll"),
        ad_chars_excised_postroll=_int_metric(m, "ad_chars_excised_postroll"),
        ad_episodes_with_excision_count=_int_metric(m, "ad_episodes_with_excision_count"),
        feed_id=feed_id,
    )


@router.get("/corpus/stats", response_model=CorpusStatsResponse)
def corpus_stats(
    request: Request,
    path: str | None = Query(
        default=None,
        description="Corpus root. Omit to use server default output_dir.",
    ),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusStatsResponse:
    """Publish-month histogram from catalog scan (one pass).

    v2.6.1 #821: ``catalog_episode_count`` is the cumulative-unique total
    across all runs (was last-run sum). Same change for the histogram —
    it now reflects every unique episode in the corpus.

    Sync ``def`` (no awaits) so the scan runs in the threadpool, served from the shared
    corpus-mtime catalog cache.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    rows = cached_catalog(root, viewer=viewer)
    hist: dict[str, int] = {}
    feed_ids: set[str] = set()
    for r in rows:
        fid = normalize_feed_id(r.feed_id)
        if fid:
            feed_ids.add(fid)
        pd = r.publish_date
        if not pd or len(pd) < 7:
            continue
        month = pd[:7]
        hist[month] = hist.get(month, 0) + 1
    topic_bands = load_digest_topics()
    return CorpusStatsResponse(
        path=str(root),
        publish_month_histogram=hist,
        catalog_episode_count=len(rows),
        catalog_feed_count=len(feed_ids),
        digest_topics_configured=len(topic_bands),
    )


def _feeds_as_seen(request: Request, path: str | None) -> Callable[[dict], dict]:
    """The corpus documents list every feed by its RSS URL (``feeds[].feed_url``): anyone but
    the admin reads the public shows' feeds alone (RFC-138 §3; the fable advisor's router sweep,
    2026-12-14). The corpus-wide totals (``cost_rollup``, ``batch_incidents``) are kept."""
    if operator_viewer(request).sees_review:
        return lambda doc: doc
    root = _resolve_corpus_root(path, getattr(request.app.state, "output_dir", None))
    urls = public_scope(root).rss_urls

    def screen(doc: dict) -> dict:
        feeds = doc.get("feeds")
        if not isinstance(feeds, list):
            return doc
        kept = [
            f for f in feeds if isinstance(f, dict) and str(f.get("feed_url") or "").strip() in urls
        ]
        return {**doc, "feeds": kept}

    return screen


@router.get("/corpus/documents/manifest")
def corpus_manifest_document(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
) -> JSONResponse:
    """Return ``corpus_manifest.json`` at corpus root, or ``null`` when the corpus has none.

    A corpus without a manifest (single-feed runs) is a normal state, so it is not a 404: the
    Dashboard asks on every visit, and the browser logged each 404 as a console error. It is the
    ``corpus_manifest`` row.
    """
    screen = _feeds_as_seen(request, path)
    return _meta_document(
        "corpus_manifest", "corpus_manifest.json", missing_is_null=True, screen=screen
    )


def _meta_document(
    key: str,
    filename: str,
    *,
    missing_is_null: bool = False,
    screen: Callable[[dict], dict] = lambda doc: doc,
) -> JSONResponse:
    """The corpus-wide document ``filename`` as the import keeps it: the ``corpus_meta`` row
    ``key``, answered 404 (or ``null`` with ``missing_is_null``) when missing and 500 when not an
    object, and passed through ``screen``."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        row = intents.corpus_meta_values(conn, [key]).get(key)
    if row is None:
        if missing_is_null:
            return JSONResponse(content=None)
        raise HTTPException(status_code=404, detail=f"{filename} not found.")
    if not isinstance(row["value"], dict):
        raise HTTPException(status_code=500, detail=f"{filename} must be a JSON object.")
    return JSONResponse(content=screen(row["value"]))


@router.get("/corpus/documents/run-summary")
def corpus_run_summary_document(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
) -> JSONResponse:
    """Return the corpus run summary, its ``corpus_run_summary`` row."""
    screen = _feeds_as_seen(request, path)
    return _meta_document("corpus_run_summary", "corpus_run_summary.json", screen=screen)


def _runs_from_rows(root: Path, *, viewer: Viewer) -> list[CorpusRunSummaryItem]:
    """The newest runs' rows from ``ingestion_runs`` (database, 2026-11-30):
    ``relative_path`` is the run's natural id (there is no file) and ``feed_id`` its source's feed
    id, the catalog's, so a run names a feed ``/corpus/feeds`` lists. As ``viewer`` sees them
    (``ingestion_run_summaries``). Cached on the corpus token, per viewer."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import ingestion_run_summaries

    def _read() -> list[CorpusRunSummaryItem]:
        with read_connection(corpus_ro_engine()) as conn:
            found = ingestion_run_summaries(conn, _MAX_RUN_JSON_FILES, viewer=viewer)
        items = [
            _run_item(r["summary"], r["natural_id"], r["raw_feed_id"])
            for r in found
            if isinstance(r["summary"], dict)
        ]
        items.sort(key=lambda x: (x.created_at or "", x.relative_path), reverse=True)
        return items

    runs: list[CorpusRunSummaryItem] = perf_cache.get_or_compute(
        "corpus_runs_summary", ("rows", viewer.value), perf_cache.corpus_mtime(root), _read
    )
    return list(runs)


@router.get("/corpus/runs/summary", response_model=CorpusRunsSummaryResponse)
def corpus_runs_summary(
    request: Request,
    path: str | None = Query(default=None, description="Corpus root."),
) -> CorpusRunsSummaryResponse:
    """The newest runs' compact metrics, from ``ingestion_runs`` (capped).

    Sync ``def`` (no awaits) so the read runs in the threadpool, cached on the corpus token.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    return CorpusRunsSummaryResponse(
        path=str(root), runs=_runs_from_rows(root, viewer=operator_viewer(request))
    )
