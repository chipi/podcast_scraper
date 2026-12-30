"""Facts read from texts, for an admin in Studio (RFC-150 §4 to §6).

- ``GET /api/facts?state=&source=&item=&q=&limit=&offset=``: facts with their words, newest first.
- ``PUT /api/facts/{fact_id}/decision``: a person's word, ``right`` or ``wrong``; ``null`` takes the
  last one back.

Under the operator write guard, which audits who called; the route adds what was decided.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.routes.feed_overrides import _audit
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["facts"])


class DecisionBody(BaseModel):
    """``PUT /api/facts/{fact_id}/decision``'s body."""

    model_config = ConfigDict(extra="forbid")

    kind: Optional[Literal["right", "wrong"]]
    reason: Optional[str] = Field(default=None, max_length=500)


@router.get("/facts")
def list_facts(
    state: Literal["shown", "new", "right", "wrong", "refused"] = "shown",
    source: Optional[str] = Query(default=None, max_length=500),
    item: Optional[str] = Query(default=None, max_length=500),
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=100_000),
    viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """Facts of the items the viewer may see."""
    from podcast_scraper.db import facts
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return facts.list_facts(
            conn,
            viewer=viewer,
            state=state,
            source=source,
            item=item,
            q=q,
            limit=limit,
            offset=offset,
        )


@router.put("/facts/{fact_id}/decision")
def decide_fact(
    fact_id: int,
    body: DecisionBody,
    request: Request,
    viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """Keep a person's word on one fact. 404 for a fact the viewer may not see; 503 without a
    pipeline database."""
    from podcast_scraper.db import facts
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        raise HTTPException(status_code=503, detail="A decision needs the pipeline database.")
    who = getattr(request.state, "operator_who", None) or {}
    by = str(who.get("by") or who.get("via") or "operator")
    try:
        with pipeline_rw_engine().begin() as conn:
            facts.decide(conn, fact_id, body.kind, by=by, viewer=viewer, reason=body.reason)
    except facts.NoSuchFact as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit(request, event="fact_decision", fact_id=fact_id, kind=body.kind)
    return {"id": fact_id, "decided": body.kind, "reviewer": by if body.kind else None}
