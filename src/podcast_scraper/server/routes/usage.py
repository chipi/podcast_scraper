"""Operator surface for LLM token/cost usage — ``GET /api/usage``.

A normal read (like /api/health, /api/resilience): rolls up the ``llm_cost`` telemetry a run wrote
to disk and slices it by any dimension — model / operation / episode / run / provider — with the
full token breakdown (input / output / cached / cache-write) and de-dup by request_id (no double).
Self-contained: no Loki / Langfuse required. Queryable by the o11y MCP tool and dashboards.

Thin wrapper over ``utils.usage_status`` — the single source of truth.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request

from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.public_scope import public_scope
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.usage_status import usage_rollup_snapshot

router = APIRouter(tags=["usage"])


def _resolve_corpus_root(path: str | None, fallback: Path | None) -> Path:
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, fallback)
    if fallback is not None:
        return Path(fallback).expanduser().resolve()
    raise HTTPException(
        status_code=400,
        detail="path query parameter is required when the server has no default output_dir.",
    )


# A plain ``def``: FastAPI runs it in its worker threadpool. As ``async def`` the synchronous
# rollup (a scan of every run's llm_cost files) ran ON the event loop and stalled every other
# request for its duration — /api/health took 1.08 s instead of 0.008 s behind it (prod,
# 2026-10-03), and it grows with the corpus.
@router.get("/usage")
def usage(
    request: Request,
    path: str | None = Query(
        default=None, description="Corpus root (defaults to server output_dir)."
    ),
    group_by: str = Query(
        default="provider,model",
        description="Comma-separated slice dimensions: provider, model, served_model, operation, "
        "stage, episode_id, run_id, feed_id.",
    ),
    run_id: str | None = Query(default=None, description="Restrict to one run_id."),
) -> dict:
    """Token/cost rollup for the corpus, sliced by ``group_by`` (de-duplicated by request_id)."""
    anchor = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, anchor)
    dims = tuple(d.strip() for d in group_by.split(",") if d.strip())
    if operator_viewer(request).sees_review:
        return usage_rollup_snapshot(root, group_by=dims, run_id=run_id)
    # Grouped by episode or feed, the rollup named a show in review's episodes, RSS URL and spend
    # to a creator on the public operator surface (the fable advisor's router sweep, 2026-12-14):
    # anyone but the admin reads the public shows' events alone (RFC-138 §3).
    scope = public_scope(root)
    base = root.resolve()

    def keep_file(path: Path) -> bool:
        try:
            rel = path.resolve().relative_to(base).as_posix()
        except ValueError:
            return False
        # A file outside feeds/ (a batch's) mixes shows: its events are screened one by one.
        return not rel.startswith("feeds/") or scope.holds_path(rel)

    def keep_event(event: dict) -> bool:
        episode = event.get("episode_id")
        if episode:
            return str(episode) in scope.episode_ids
        feed = str(event.get("feed_id") or "").strip()
        return not feed or feed in scope.rss_urls or feed in scope.feed_ids

    return usage_rollup_snapshot(
        root, group_by=dims, run_id=run_id, keep_file=keep_file, keep_event=keep_event
    )
