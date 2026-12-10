"""News items over the corpus (News 1.0, RFC-134 §10; UXS-019).

Every item comes from :func:`podcast_scraper.server.news_access.cached_served_items`, so an item
whose ``serveable`` is ``none`` never appears and no response carries the article body (ADR-179).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.news_access import cached_served_items, served_item_kg
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import (
    NewsItem,
    NewsItemDetailResponse,
    NewsItemsResponse,
    NewsKgNode,
    NewsPublisherCount,
    NewsPublishersResponse,
    NewsSummaryResponse,
    NewsViaCount,
)
from podcast_scraper.server.viewer_access import operator_viewer
from podcast_scraper.utils.utc import utc_day

router = APIRouter(tags=["corpus"])


def _root(request: Request, path: Optional[str]) -> Path:
    anchor = getattr(request.app.state, "output_dir", None)
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, anchor)
    if anchor is not None:
        return Path(anchor).expanduser().resolve()
    raise HTTPException(status_code=400, detail="path is required without a default corpus.")


@router.get("/corpus/news/items", response_model=NewsItemsResponse)
def corpus_news_items(
    request: Request,
    path: Optional[str] = Query(default=None, description="Corpus root."),
    publisher_id: Optional[str] = Query(
        default=None, description="Only this publisher's items (a registry org: id)."
    ),
    via_id: Optional[str] = Query(
        default=None,
        description=(
            "Only the items this aggregator surfaced, whatever their publisher (a registry org: "
            "id; the item's via)."
        ),
    ),
    since: Optional[str] = Query(
        default=None, description="Only items published on or after this day (YYYY-MM-DD)."
    ),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    viewer: Viewer = Depends(operator_viewer),
) -> NewsItemsResponse:
    """The news items a surface may show, newest first."""
    root = _root(request, path)
    items = cached_served_items(root, viewer=viewer)
    if since and since.strip():
        day = since.strip()[:10]
        items = [i for i in items if (utc_day(i.get("published_at")) or "") >= day]
    if publisher_id:
        items = [i for i in items if (i.get("publisher") or {}).get("id") == publisher_id]
    if via_id:
        items = [i for i in items if (i.get("via") or {}).get("id") == via_id]
    page = items[offset : offset + limit]
    return NewsItemsResponse(path=str(root), items=[NewsItem(**i) for i in page], total=len(items))


@router.get("/corpus/news/item", response_model=NewsItemDetailResponse)
def corpus_news_item(
    request: Request,
    item_id: str = Query(..., description="The item's id (item:news_article:...)."),
    path: Optional[str] = Query(default=None, description="Corpus root."),
    viewer: Viewer = Depends(operator_viewer),
) -> NewsItemDetailResponse:
    """One news item, its KG file and the topics, people and organisations it names."""
    root = _root(request, path)
    item = next(
        (i for i in cached_served_items(root, viewer=viewer) if i["item_id"] == item_id), None
    )
    if item is None:
        raise HTTPException(status_code=404, detail="No shown news item has this id.")
    kg = served_item_kg(root, item)
    return NewsItemDetailResponse(
        path=str(root),
        item=NewsItem(**item),
        kg_relative_path=kg["kg_relative_path"],
        kg_nodes=[NewsKgNode(**n) for n in kg["kg_nodes"]],
    )


@router.get("/corpus/news/summary", response_model=NewsSummaryResponse)
def corpus_news_summary(
    request: Request,
    path: Optional[str] = Query(default=None, description="Corpus root."),
    viewer: Viewer = Depends(operator_viewer),
) -> NewsSummaryResponse:
    """Counts over every shown news item: items, publishers, teasers (and videos), paywalled."""
    root = _root(request, path)
    items = cached_served_items(root, viewer=viewer)
    return NewsSummaryResponse(
        path=str(root),
        items=len(items),
        publishers=len({(i.get("publisher") or {}).get("id") for i in items} - {None}),
        teasers=sum(1 for i in items if i.get("text_status") in ("teaser", "video")),
        paywalled=sum(1 for i in items if i.get("paywalled") is True),
        via=sum(1 for i in items if i.get("via")),
    )


@router.get("/corpus/news/publishers", response_model=NewsPublishersResponse)
def corpus_news_publishers(
    request: Request,
    path: Optional[str] = Query(default=None, description="Corpus root."),
    viewer: Viewer = Depends(operator_viewer),
) -> NewsPublishersResponse:
    """Every publisher a shown news item names, with its item count, most items first."""
    root = _root(request, path)
    by_id: Dict[str, NewsPublisherCount] = {}
    via: Dict[str, NewsViaCount] = {}
    unattributed = 0
    for item in cached_served_items(root, viewer=viewer):
        if item.get("via"):
            via.setdefault(item["via"]["id"], NewsViaCount(**item["via"])).items += 1
        publisher = item.get("publisher")
        if not publisher or not publisher.get("id"):
            unattributed += 1
            continue
        row = by_id.setdefault(publisher["id"], NewsPublisherCount(**publisher))
        row.items += 1
        published = item.get("published_at")
        if published and (row.latest_published_at is None or published > row.latest_published_at):
            row.latest_published_at = published
    return NewsPublishersResponse(
        path=str(root),
        publishers=sorted(by_id.values(), key=lambda p: (-p.items, p.name.casefold())),
        unattributed=unattributed,
        via=sorted(via.values(), key=lambda v: (-v.items, v.name.casefold())),
    )
