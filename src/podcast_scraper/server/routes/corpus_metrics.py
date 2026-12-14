"""Corpus aggregates and ``run.json`` discovery for the GI/KG dashboard."""

from __future__ import annotations

import json
import logging
import os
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
from podcast_scraper.server.pathutil import resolved_corpus_root_str
from podcast_scraper.server.public_scope import public_scope
from podcast_scraper.server.routes.corpus_library import _resolve_corpus_root
from podcast_scraper.server.schemas import (
    CorpusRunsSummaryResponse,
    CorpusRunSummaryItem,
    CorpusStatsResponse,
)
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.corpus_walk import prune_corpus_dirs
from podcast_scraper.utils.path_validation import safe_fixed_file_under_root

logger = logging.getLogger(__name__)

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


def _parse_run_json(path_str: str, root_safe: str) -> CorpusRunSummaryItem | None:
    try:
        # codeql[py/path-injection] -- path_str from normpath+startswith in os.walk guard.
        with open(path_str, encoding="utf-8") as fh:
            raw_any: Any = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw_any, dict):
        return None
    rel = os.path.relpath(path_str, root_safe).replace("\\", "/")
    if rel.startswith(".."):
        rel = os.path.basename(path_str)

    # #1269 / UXS-006 §6.5: infer the stable feed directory (``feed_id``)
    # from ``feeds/<stable_feed_dir>/run_*/run.json``. Falls back to
    # ``None`` for legacy layouts that did not nest runs under ``feeds/``.
    feed_id: str | None = None
    parts = rel.split("/")
    try:
        idx = parts.index("feeds")
    except ValueError:
        idx = -1
    if idx >= 0 and idx + 1 < len(parts):
        candidate = parts[idx + 1].strip()
        if candidate:
            feed_id = candidate
    return _run_item(raw_any, rel, feed_id)


def _run_item(raw: dict[str, Any], rel: str, feed_id: str | None) -> CorpusRunSummaryItem:
    """A run's compact row from its ``run.json`` body (a file's, or the ``ingestion_runs`` row's
    ``summary``)."""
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
    Dashboard asks on every visit, and the browser logged each 404 as a console error. Served from
    rows it is the ``corpus_manifest`` row.
    """
    from podcast_scraper.db.settings import corpus_served_from_rows

    screen = _feeds_as_seen(request, path)
    if corpus_served_from_rows():
        return _meta_document(
            "corpus_manifest", "corpus_manifest.json", missing_is_null=True, screen=screen
        )
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    root_safe = resolved_corpus_root_str(root, anchor)
    fp = safe_fixed_file_under_root(Path(root_safe), "corpus_manifest.json")
    # codeql[py/path-injection] -- fp from normpath+startswith in safe_fixed_file.
    if not fp or not os.path.isfile(fp):
        return JSONResponse(content=None)
    try:
        # codeql[py/path-injection] -- fp sanitized above.
        with open(fp, encoding="utf-8") as fh:
            data_any: Any = json.load(fh)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON at %s", fp)
        raise HTTPException(
            status_code=500,
            detail="corpus_manifest.json is not valid JSON.",
        ) from exc
    if not isinstance(data_any, dict):
        raise HTTPException(
            status_code=500,
            detail="corpus_manifest.json must be a JSON object.",
        )
    return JSONResponse(content=screen(data_any))


def _meta_document(
    key: str,
    filename: str,
    *,
    missing_is_null: bool = False,
    screen: Callable[[dict], dict] = lambda doc: doc,
) -> JSONResponse:
    """Served from rows, the corpus-wide document ``filename`` as the import keeps it: the
    ``corpus_meta`` row ``key``, answered as the file route answers a missing (404, or ``null``
    with ``missing_is_null``) or non-object file, and passed through ``screen``."""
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
    """Return ``corpus_run_summary.json`` at corpus root if present; served from rows, its
    ``corpus_run_summary`` row."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    screen = _feeds_as_seen(request, path)
    if corpus_served_from_rows():
        return _meta_document("corpus_run_summary", "corpus_run_summary.json", screen=screen)
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    root_safe = resolved_corpus_root_str(root, anchor)
    fp = safe_fixed_file_under_root(Path(root_safe), "corpus_run_summary.json")
    # codeql[py/path-injection] -- fp from normpath+startswith in safe_fixed_file.
    if not fp or not os.path.isfile(fp):
        raise HTTPException(status_code=404, detail="corpus_run_summary.json not found.")
    try:
        # codeql[py/path-injection] -- fp sanitized above.
        with open(fp, encoding="utf-8") as fh:
            data_any: Any = json.load(fh)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON at %s", fp)
        raise HTTPException(
            status_code=500,
            detail="corpus_run_summary.json is not valid JSON.",
        ) from exc
    if not isinstance(data_any, dict):
        raise HTTPException(
            status_code=500,
            detail="corpus_run_summary.json must be a JSON object.",
        )
    return JSONResponse(content=screen(data_any))


def _runs_from_rows(root: Path, *, viewer: Viewer) -> list[CorpusRunSummaryItem]:
    """Served from rows, the newest runs' rows from ``ingestion_runs`` (database, 2026-11-30):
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
    """Discover ``run.json`` files (mtime order, capped) and return compact metrics.

    Sync ``def`` (no awaits) so the corpus-tree walk runs in the threadpool. The walk + per-file
    parse is cached by corpus mtime — a new run bumps ``corpus_run_summary.json`` (the token) and
    adds a ``run.json``, so the cache turns over exactly when the set of runs changes.
    """
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    from podcast_scraper.db.settings import corpus_served_from_rows

    if corpus_served_from_rows():
        return CorpusRunsSummaryResponse(
            path=str(root), runs=_runs_from_rows(root, viewer=operator_viewer(request))
        )
    root_safe = resolved_corpus_root_str(root, anchor)

    def _compute() -> list[CorpusRunSummaryItem]:
        discovered: list[str] = []
        safe_prefix = root_safe + os.sep
        for dirpath, dirnames, filenames in os.walk(root_safe):
            prune_corpus_dirs(root_safe, dirpath, dirnames)
            if "run.json" not in filenames:
                continue
            candidate = os.path.normpath(os.path.join(dirpath, "run.json"))
            if candidate != root_safe and not candidate.startswith(safe_prefix):
                continue
            if os.path.isfile(candidate):
                discovered.append(candidate)
        discovered.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        discovered = discovered[:_MAX_RUN_JSON_FILES]
        parsed: list[CorpusRunSummaryItem] = []
        for p in discovered:
            item = _parse_run_json(p, root_safe)
            if item is not None:
                parsed.append(item)
        parsed.sort(key=lambda x: (x.created_at or "", x.relative_path), reverse=True)
        return parsed

    runs = perf_cache.get_or_compute(
        "corpus_runs_summary",
        root_safe,
        perf_cache.corpus_mtime(root),
        _compute,
    )
    return CorpusRunsSummaryResponse(path=str(root), runs=list(runs))
