"""From an attack to who is at risk by it, for an admin in Studio (RFC-151).

- ``GET /api/attacks?q=&touching=&limit=&offset=``: attacks and exploited weaknesses, latest first.
- ``GET /api/attacks/one?id=``: what it struck, who is at risk by which words, how it was done, and
  what to do.
- ``PUT /api/attacks/names``: a person's word on whether a name means a thing or a maker.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.routes.feed_overrides import _audit
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["attacks"])


class NameBody(BaseModel):
    """``PUT /api/attacks/names``'s body."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=500)
    target: str = Field(pattern=r"^(thing|maker):.+$", max_length=600)
    kind: Optional[Literal["same", "different"]]


def _read(fn: Any) -> dict[str, Any]:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        out: dict[str, Any] = fn(conn)
        return out


@router.get("/attacks")
def list_attacks(
    q: str = Query(default="", max_length=200),
    touching: bool = True,
    over: bool = False,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=100_000),
    viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """Attacks, latest first, with how many are at risk by each."""
    from podcast_scraper.db import exposure

    return _read(
        lambda conn: exposure.attacks(
            conn, viewer=viewer, q=q, touching=touching, over=over, limit=limit, offset=offset
        )
    )


@router.get("/attacks/one")
def one_attack(
    id: str = Query(min_length=1, max_length=1200),
    viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """One attack with who is at risk by it."""
    from podcast_scraper.db import exposure

    try:
        return _read(lambda conn: exposure.attack(conn, id, viewer=viewer))
    except exposure.NoSuchAttack as exc:
        raise HTTPException(status_code=404, detail="no such attack") from exc


@router.put("/attacks/names")
def decide_name(body: NameBody, request: Request) -> dict[str, Any]:
    """Keep a person's word on what a name means. 503 without a pipeline database."""
    from podcast_scraper.db import exposure
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        raise HTTPException(status_code=503, detail="A decision needs the pipeline database.")
    who = getattr(request.state, "operator_who", None) or {}
    by = str(who.get("by") or who.get("via") or "operator")
    with pipeline_rw_engine().begin() as conn:
        exposure.decide_name(conn, body.name, body.target, body.kind, by=by)
    _audit(request, event="name_decision", name=body.name, target=body.target, kind=body.kind)
    return {"name": body.name, "target": body.target, "decided": body.kind}
