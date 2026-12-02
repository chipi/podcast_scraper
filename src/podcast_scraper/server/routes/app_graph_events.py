"""Graph-analytics ingest — ``POST /api/app/graph-events``.

A fire-and-forget batch endpoint the viewer posts graph-usage events to (what users do + how the
graph changes + when it breaks). Always 204; a no-op when there's no data dir. Anonymous sessions
(auth off / signed out) are captured under a shared ``anon`` bucket so open usage still counts.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response

from podcast_scraper.server import app_graph_telemetry
from podcast_scraper.server.app_user_store import User
from podcast_scraper.server.routes.app_auth import get_admin_user, get_current_user
from podcast_scraper.server.schemas import AppGraphEventsBody

router = APIRouter(tags=["app"])

# Cap a single batch so a runaway client can't append unbounded rows in one POST.
_MAX_BATCH = 500


@router.post("/graph-events", status_code=204)
def graph_events(
    request: Request,
    body: AppGraphEventsBody,
    user: User = Depends(get_current_user),
) -> Response:
    """Append a batch of graph events for later analysis (best-effort; never errors the client)."""
    data_dir = getattr(request.app.state, "app_data_dir", None)
    if data_dir is not None and body.events:
        user_id = user.user_id if user is not None else "anon"
        now = int(time.time())
        stamped = [
            {**e, "ts": e.get("ts") or now, "user_id": user_id} for e in body.events[:_MAX_BATCH]
        ]
        app_graph_telemetry.record_events(Path(data_dir), user_id, stamped)
    return Response(status_code=204)


@router.get("/graph-events/summary")
def graph_events_summary(
    request: Request, _admin: User = Depends(get_admin_user)
) -> dict[str, Any]:
    """Aggregate graph analytics across all users (admin only) — usage / size / breakage."""
    data_dir = getattr(request.app.state, "app_data_dir", None)
    if data_dir is None:
        return {**app_graph_telemetry.aggregate([]), "users": 0}
    root = Path(data_dir)
    summary = app_graph_telemetry.aggregate(app_graph_telemetry.read_all_events(root))
    summary["users"] = app_graph_telemetry.users_with_events(root)
    return summary


def _all_events(request: Request) -> list[dict[str, Any]]:
    data_dir = getattr(request.app.state, "app_data_dir", None)
    return app_graph_telemetry.read_all_events(Path(data_dir)) if data_dir is not None else []


@router.get("/graph-events/sessions")
def graph_events_sessions(
    request: Request, _admin: User = Depends(get_admin_user)
) -> dict[str, Any]:
    """List analytics sessions (admin only), most-recent first — one row per session to inspect."""
    return {"sessions": app_graph_telemetry.sessions(_all_events(request))}


def _canonical_ids(ids: list[str]) -> dict[str, str]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    found: dict[str, str] = {}
    with read_connection(corpus_ro_engine()) as conn:
        for start in range(0, len(ids), intents.MAX_KEYS):
            found.update(intents.canonical_ids_of(conn, ids[start : start + intents.MAX_KEYS]))
    return found


@router.get("/graph-events/session/{session_id}")
def graph_events_session(
    request: Request, session_id: str, _admin: User = Depends(get_admin_user)
) -> dict[str, Any]:
    """One session's ordered event timeline (admin only) — the step-by-step view + replay source.
    Served from rows, each replayed node id reads as its canonical (CADR-003 decision 6), so a
    topic re-id since the session still loads; the stored events are not rewritten."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    events = app_graph_telemetry.session_events(_all_events(request), session_id)
    if corpus_served_from_rows():
        ids = sorted(app_graph_telemetry.replayed_ids(events))
        if ids:
            events = app_graph_telemetry.with_canonical_ids(events, _canonical_ids(ids))
    return {"session_id": session_id, "events": events}
