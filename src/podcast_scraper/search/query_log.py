"""Search-activity record (PRD-033 FR6.2 — #888 follow-up).

A search is one ``corpus.search_queries`` row (``db.search_queries.record_query``): a UTC
timestamp plus the detected intent (``query_type``) only, **no raw query text**; its event also
goes to the log sink. The Dashboard reads the counts for an honest *search-volume-over-time*
signal (the original FR6.2 "query volume by topic over time" is not achievable without per-query
topic tagging; this is the supported subset, labelled as search activity, not query-by-topic).

Recording is **best-effort**: a logging failure must never break the search read path.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def append_query_event(
    corpus_dir: Optional[Path | str],
    query_type: str,
    *,
    now: Optional[datetime] = None,
) -> None:
    """Record one search: its event to the log sink, and a ``corpus.search_queries`` row.
    Best-effort -- never raises."""
    from ..db.search_queries import record_query
    from ..obs.events import emit_event

    moment = now or datetime.now(timezone.utc)
    emit_event("search_query", ts=moment.isoformat(), query_type=str(query_type or ""))
    record_query(str(query_type or ""), moment)


def read_query_activity(
    corpus_dir: Optional[Path | str],
    *,
    days: int = 30,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Daily search counts for the last *days* days (UTC-date buckets, zero-filled).

    Returns ``{"total": int, "buckets": [{"date": "YYYY-MM-DD", "count": int}, …]}``
    with one bucket per day, oldest→newest, ending at *today* (UTC). ``total`` is the
    sum over the returned window. No rows -> all-zero buckets.
    """
    span = max(1, int(days))
    end = today or datetime.now(timezone.utc).date()
    window = [end - timedelta(days=offset) for offset in range(span - 1, -1, -1)]
    counts: Dict[str, int] = {d.isoformat(): 0 for d in window}
    counts.update(_counts_from_rows(window[0], counts))
    return _activity(window, counts)


def _counts_from_rows(oldest: date, window: Dict[str, int]) -> Dict[str, int]:
    """The window's days' counts from ``search_queries``; none when the rows cannot be read (best
    effort: the dashboard shows zeros, not an error)."""
    from sqlalchemy.exc import SQLAlchemyError

    from ..db import intents
    from ..db.engines import corpus_ro_engine, read_connection
    from ..db.settings import DatabaseNotConfigured

    since = datetime(oldest.year, oldest.month, oldest.day, tzinfo=timezone.utc)
    try:
        with read_connection(corpus_ro_engine()) as conn:
            found = intents.search_query_counts(conn, since)
    except (SQLAlchemyError, DatabaseNotConfigured) as exc:
        logger.warning("search activity rows unreadable: %s", exc)
        return {}
    return {day: n for day, n in found.items() if day in window}


def _activity(window: List[date], counts: Dict[str, int]) -> Dict[str, Any]:
    buckets: List[Dict[str, Any]] = [
        {"date": d.isoformat(), "count": counts[d.isoformat()]} for d in window
    ]
    return {"total": sum(b["count"] for b in buckets), "buckets": buckets}
