"""GET /api/canonical-insights/{canonical_id}: one statement across episodes (plan row 27,
CRFC-007 §3.4), from the corpus rows only."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.schemas import CanonicalInsightMember, CanonicalInsightResponse
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["canonical-insights"])


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _response(found: dict[str, Any], resolved_from: str | None) -> CanonicalInsightResponse:
    members = [
        CanonicalInsightMember(**{**m, "item_published_at": _iso(m.get("item_published_at"))})
        for m in found["members"]
    ]
    return CanonicalInsightResponse(
        **{k: _iso(v) for k, v in found.items() if k != "members"},
        resolved_from=resolved_from,
        members=members,
    )


@router.get(
    "/canonical-insights/{canonical_id}",
    response_model=CanonicalInsightResponse,
    responses={
        404: {"description": "No canonical insight has this id, now or in its history."},
        409: {"description": "The id was split; ``canonical_ids`` names the ids it became."},
    },
)
def canonical_insight(canonical_id: str, viewer: Viewer = Depends(operator_viewer)) -> Any:
    """The canonical insight and its members. A retired id resolves through the published
    build's id history: merged into one current canonical, that one with ``resolved_from``; split
    into several, 409 with their ids. Two statements for a current id, three for a merged one.
    With the corpus served from files there are none: 404."""
    if not corpus_served_from_rows():
        raise HTTPException(status_code=404, detail="Canonical insights are served from rows.")
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        found = intents.canonical_members(conn, canonical_id, viewer=viewer)
        if found is not None:
            return _response(found, None)
        successors = intents.canonical_successors(conn, canonical_id, viewer=viewer)
        if len(successors) == 1:
            merged = intents.canonical_members(conn, successors[0], viewer=viewer)
            if merged is not None:
                return _response(merged, canonical_id)
    if len(successors) > 1:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "The canonical insight was split.",
                "reason": "split",
                "canonical_ids": successors,
            },
        )
    raise HTTPException(status_code=404, detail="No canonical insight has this id.")
