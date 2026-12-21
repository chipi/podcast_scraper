"""GET/PUT /api/feeds — structured corpus feed list (``feeds.spec.yaml``).

Root document: ``{ feeds: [...] }`` (#626). Each entry is a URL string or an object
with ``url`` plus optional per-feed overrides validated server-side.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import ValidationError

from podcast_scraper.rss.feeds_spec import (
    dump_feeds_spec_yaml,
    FEEDS_SPEC_DEFAULT_BASENAME,
    FeedsSpecDocument,
    load_feeds_spec_file,
    require_audience,
)
from podcast_scraper.server.atomic_write import atomic_write_text
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import FeedsListResponse, FeedsPutBody
from podcast_scraper.utils.path_validation import normpath_if_under_root, safe_resolve_directory

logger = logging.getLogger(__name__)

router = APIRouter(tags=["feeds"])

FEEDS_SPEC_BASENAME = FEEDS_SPEC_DEFAULT_BASENAME


def _feeds_path(root: Path) -> Path:
    return root / FEEDS_SPEC_BASENAME


def _dedupe_feeds_put(items: List[Union[str, dict[str, Any]]]) -> List[Union[str, dict[str, Any]]]:
    seen: set[str] = set()
    out: List[Union[str, dict[str, Any]]] = []
    for item in items:
        if isinstance(item, str):
            u = item.strip()
            if not u or u in seen:
                continue
            seen.add(u)
            out.append(u)
        elif isinstance(item, dict):
            u = str(item.get("url") or item.get("rss") or "").strip()
            if not u or u in seen:
                continue
            seen.add(u)
            out.append(dict(item))
        else:
            raise HTTPException(status_code=400, detail="Each feed must be a string or object")
    return out


def _document_feeds_to_api_list(doc: FeedsSpecDocument) -> List[Union[str, dict[str, Any]]]:
    """API list: bare string when only ``url`` is set."""
    out: List[Union[str, dict[str, Any]]] = []
    for e in doc.feeds:
        d = e.model_dump(mode="json", exclude_none=True)
        if set(d.keys()) == {"url"}:
            out.append(str(d["url"]))
        else:
            out.append(d)
    return out


def _registered() -> Dict[str, Any]:
    """The registered content types and transports, for the feed editor's selects."""
    from podcast_scraper.content_types import registry
    from podcast_scraper.server.schemas import FeedContentTypeOption

    types, transports = registry()
    return {
        "content_types": [
            FeedContentTypeOption(
                name=t.name,
                default_transport=t.default_transport,
                source_kind=getattr(t, "source_kind", "") or "",
            )
            for t in types.values()
        ],
        "transports": sorted(transports),
    }


@router.get("/feeds", response_model=FeedsListResponse)
def get_feeds(
    request: Request,
    path: str = Query(..., description="Corpus root directory (resolved under server anchor)."),
) -> FeedsListResponse:
    """Return structured ``feeds.spec.yaml`` for the resolved corpus root."""
    anchor = getattr(request.app.state, "output_dir", None)
    root = resolve_corpus_path_param(path, anchor)
    root_sd = safe_resolve_directory(root)
    if root_sd is None:
        raise HTTPException(status_code=400, detail="Invalid corpus path.")
    root_s = os.path.normpath(str(root_sd.resolve()))
    fp = _feeds_path(root_sd)
    fp_ver = normpath_if_under_root(os.path.normpath(str(fp.resolve())), root_s)
    feeds: List[Union[str, dict[str, Any]]] = []
    if fp_ver and os.path.isfile(fp_ver):
        try:
            doc = load_feeds_spec_file(fp_ver)
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Invalid feeds spec at %s: %s", fp, exc)
            raise HTTPException(
                status_code=500,
                detail=f"Invalid feeds spec file (fix on disk): {exc}",
            ) from exc
        feeds = _document_feeds_to_api_list(doc)
    return FeedsListResponse(
        path=root_s,
        file_relpath=FEEDS_SPEC_BASENAME,
        feeds=feeds,
        **_registered(),
    )


def _stored_audiences(spec: Path) -> Dict[str, Optional[str]]:
    """The spec on disk, url to stated audience; empty when there is none or it does not load,
    so every entry of the write counts as new."""
    if not spec.is_file():
        return {}
    try:
        return {e.url: e.audience for e in load_feeds_spec_file(str(spec)).feeds}
    except (ValidationError, ValueError, OSError):
        return {}


def _refuse_audience_changes(stored: Dict[str, Optional[str]], doc: FeedsSpecDocument) -> None:
    """409 when the write changes a stated audience, or states ``public`` for an entry not stored
    as public (a new one, a removed one added back, an unstated one): publishing and unpublishing
    go only through ``PUT /api/feeds/audience``, which moves the rows and the caches with the file
    (RFC-138 §2; the operator, 2026-12-11). A new entry, or an unstated one, may state ``review``.
    """
    changed = sorted(
        e.url
        for e in doc.feeds
        if (stored.get(e.url) is not None and stored[e.url] != e.audience)
        or (e.audience == "public" and stored.get(e.url) != "public")
    )
    if changed:
        raise HTTPException(
            status_code=409,
            detail="A feed's audience changes through PUT /api/feeds/audience (it moves the rows "
            "and the caches with the file); changed here: " + ", ".join(changed),
        )


@router.put("/feeds", response_model=FeedsListResponse)
def put_feeds(
    request: Request,
    body: FeedsPutBody,
    path: str = Query(..., description="Corpus root directory (resolved under server anchor)."),
) -> FeedsListResponse:
    """Persist structured feeds to ``feeds.spec.yaml`` under the corpus root."""
    anchor = getattr(request.app.state, "output_dir", None)
    root = resolve_corpus_path_param(path, anchor)
    root_sd = safe_resolve_directory(root)
    if root_sd is None:
        raise HTTPException(status_code=400, detail="Invalid corpus path.")
    root_s = os.path.normpath(str(root_sd.resolve()))
    if len(body.feeds) > 5000:
        raise HTTPException(status_code=400, detail="Too many feed entries (max 5000).")
    cleaned = _dedupe_feeds_put(list(body.feeds))
    fp = _feeds_path(root_sd)
    fp_ver = normpath_if_under_root(os.path.normpath(str(fp.resolve())), root_s)
    if not fp_ver:
        raise HTTPException(status_code=400, detail="Invalid feeds spec path.")
    stored = _stored_audiences(Path(fp_ver))
    try:
        doc = require_audience(FeedsSpecDocument.model_validate({"feeds": cleaned}), stored)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _refuse_audience_changes(stored, doc)
    text = dump_feeds_spec_yaml(doc)
    atomic_write_text(Path(fp_ver), text)
    return FeedsListResponse(
        path=root_s,
        file_relpath=FEEDS_SPEC_BASENAME,
        feeds=_document_feeds_to_api_list(doc),
        **_registered(),
    )
