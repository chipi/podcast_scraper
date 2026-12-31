"""From an attack to who is at risk by it, for an admin in Studio (RFC-151).

- ``GET /api/attacks?q=&touching=&limit=&offset=``: attacks and exploited weaknesses, latest first.
- ``GET /api/attacks/one?id=``: what it bears on, who is stated to depend on that and by which
  words, who is said to be behind it, and what its sources say works against it.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["attacks"])


def _read(fn: Any) -> dict[str, Any]:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        out: dict[str, Any] = fn(conn)
        return out


def _day(fn: Any) -> dict[str, Any]:
    """Read, and answer a day that cannot be one as a request that cannot be met."""
    from podcast_scraper.db import exposure

    try:
        return _read(fn)
    except exposure.BadDay as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/attacks")
def list_attacks(
    q: str = Query(default="", max_length=200),
    touching: bool = True,
    over: bool = False,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=100_000),
    as_of: Optional[date] = Query(default=None),
    viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """Attacks, latest first, with how many are at risk by each; with ``as_of``, as the datasets
    stated it in their releases of that day."""
    from podcast_scraper.db import exposure

    return _day(
        lambda conn: exposure.attacks(
            conn,
            viewer=viewer,
            q=q,
            touching=touching,
            over=over,
            limit=limit,
            offset=offset,
            as_of=as_of,
        )
    )


@router.get("/attacks/one")
def one_attack(
    id: str = Query(min_length=1, max_length=1200),
    as_of: Optional[date] = Query(default=None),
    viewer: Viewer = Depends(operator_viewer),
) -> dict[str, Any]:
    """One attack with who is at risk by it; with ``as_of``, as it stood on that day."""
    from podcast_scraper.db import exposure

    try:
        return _day(lambda conn: exposure.attack(conn, id, viewer=viewer, as_of=as_of))
    except exposure.NoSuchAttack as exc:
        raise HTTPException(status_code=404, detail="no such attack") from exc
