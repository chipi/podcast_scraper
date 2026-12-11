"""The discovery ranking config (batch 3), which Studio's Admin ranking panel edits.

Mounted with ``/api/feeds`` on the operator CONTROL plane, as the feed overrides are: the config is
``<corpus>/ranking_config.json`` beside ``overrides.json``, written here and read by Player from
its read-only corpus mount (``podcast_scraper.ranking_config``). The public planes mount no feeds
API and never this router.

Authorization is the operator API's: ``/api/ranking-config`` is an operator base
(:mod:`~podcast_scraper.server.app_operator_guard`), so every method, reads included, needs an
admin session or the operator key, and the write is audited with WHO. The file's location is the
server's own corpus anchor, never the request's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Body, HTTPException, Request

from podcast_scraper import ranking_config as rc
from podcast_scraper.server.app_audit import append_audit

router = APIRouter(tags=["feeds"])


def _root(request: Request) -> Path:
    anchor = getattr(request.app.state, "output_dir", None)
    if anchor is None:
        raise HTTPException(status_code=400, detail="No corpus anchor configured.")
    return Path(anchor).expanduser().resolve()


@router.get("/ranking-config")
def get_ranking_config(request: Request) -> Dict[str, Any]:
    """The active ranking config; the defaults when the corpus has none."""
    return rc.ranking_config_to_dict(rc.load_ranking_config(_root(request)))


@router.put("/ranking-config")
def put_ranking_config(request: Request, body: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """Replace the ranking config with *body*, parsed totally (an invalid field falls back to its
    default, ``ranking_config_from_dict``); returns what was stored."""
    root = _root(request)
    before = rc.ranking_config_to_dict(rc.load_ranking_config(root))
    after = rc.save_ranking_config(root, rc.ranking_config_from_dict(body))
    who = getattr(request.state, "operator_who", None) or {"via": "none"}
    append_audit(
        getattr(request.app.state, "audit_path", None),
        {"action": "ranking_config_set", "before": before, "after": after, **who},
    )
    return after
