"""GET /api/corpus/query-activity — daily search volume (PRD-033 FR6.2, #888 follow-up).

Counts the ``corpus.search_queries`` rows ``/api/search`` writes (``search.query_log``) and
returns zero-filled daily counts for the Dashboard activity chart.
This is an honest *search-volume-over-time* signal (not the unattainable
"query volume by topic" — queries are not topic-tagged).
"""

from __future__ import annotations

from fastapi import APIRouter, Query

from podcast_scraper.search.query_log import read_query_activity
from podcast_scraper.server.schemas import QueryActivityBucket, QueryActivityResponse

router = APIRouter(tags=["dashboard"])


@router.get("/corpus/query-activity", response_model=QueryActivityResponse)
def query_activity(
    days: int = Query(default=30, ge=1, le=365),
) -> QueryActivityResponse:
    """Daily search counts for the last *days* days (zero-filled, oldest→newest)."""
    data = read_query_activity(days=days)
    buckets = [
        QueryActivityBucket(date=str(b["date"]), count=int(b["count"]))
        for b in data.get("buckets", [])
    ]
    return QueryActivityResponse(total=int(data.get("total", 0)), buckets=buckets)
