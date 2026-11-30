"""A search's activity row, ``corpus.search_queries`` (corpus_0020): when it ran and its detected
intent (``query_type``), never the query text (PRD-033 FR6.2). The rows form of
``search/query_log.jsonl``: served from rows, the search route writes this row in its place and the
dashboard's search activity counts these rows (``search.query_log``; database, 2026-11-30).

The conventions of ``ingestion_runs.record_run``: ``not_configured`` with no pipeline database URL;
a failure is logged and counted, and raised only with ``PODCAST_CORPUS_WRITE_STRICT`` set. A search
never fails over its activity row.
"""

from __future__ import annotations

import collections
import logging
from datetime import datetime

from podcast_scraper.db.corpus_writer import _strict, SyncFailed
from podcast_scraper.db.schema import search_queries
from podcast_scraper.db.settings import pipeline_is_configured

logger = logging.getLogger(__name__)

#: Outcomes of :func:`record_query` since the process started, by outcome.
QUERY_ROWS: collections.Counter[str] = collections.Counter()


def _count(outcome: str) -> str:
    QUERY_ROWS[outcome] += 1
    return outcome


def record_query(query_type: str, at: datetime) -> str:
    """Insert one search's row on the ``pipeline_rw`` engine; ``written``, ``not_configured`` or
    ``failed``."""
    if not pipeline_is_configured():
        return _count("not_configured")
    try:
        from podcast_scraper.db.engines import pipeline_rw_engine

        with pipeline_rw_engine().begin() as conn:
            conn.execute(search_queries.insert().values(at=at, query_type=query_type))
    except Exception as exc:
        _count("failed")
        logger.warning("search activity row failed: %s", exc)
        if _strict():
            raise SyncFailed(f"search activity row: {exc}") from exc
        return "failed"
    return _count("written")
