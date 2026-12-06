"""A search's activity row, ``corpus.search_queries`` (corpus_0020): when it ran and its detected
intent (``query_type``), never the query text (PRD-033 FR6.2). The rows form of
``search/query_log.jsonl``: served from rows, the search route writes this row in its place and the
dashboard's search activity counts these rows (``search.query_log``; database, 2026-11-30).

The conventions of ``ingestion_runs.record_run`` but one: ``not_configured`` with neither a
pipeline database URL nor open plane engines, and a failure (a refused grant included) is logged
and counted, but never raised, not even with ``PODCAST_CORPUS_WRITE_STRICT`` set: a search never
fails over its activity row (database, 2026-11-30).
"""

from __future__ import annotations

import collections
import logging
from datetime import datetime

from podcast_scraper.db.schema import search_queries
from podcast_scraper.db.settings import pipeline_is_configured

logger = logging.getLogger(__name__)

#: Outcomes of :func:`record_query` since the process started, by outcome.
QUERY_ROWS: collections.Counter[str] = collections.Counter()


def _count(outcome: str) -> str:
    QUERY_ROWS[outcome] += 1
    return outcome


def record_query(query_type: str, at: datetime) -> str:
    """Insert one search's row; ``written``, ``not_configured`` or ``failed``.

    On the ``pipeline_rw`` engine when the process has one (the control api), else on its own
    plane's engine: ``player_rw`` and ``operator_rw`` hold INSERT on this one table and nothing else
    in corpus (infra roles.sql; database, 2026-12-05).
    """
    from podcast_scraper.db import engines

    if pipeline_is_configured():
        engine_for = engines.pipeline_rw_engine
    elif engines.engines_open():
        engine_for = engines.rw_engine
    else:
        return _count("not_configured")
    try:
        with engine_for().begin() as conn:
            # No RETURNING: the plane roles hold INSERT on this table and no SELECT to read it back.
            conn.execute(search_queries.insert().values(at=at, query_type=query_type).inline())
    except Exception as exc:
        logger.warning("search activity row failed: %s", exc)
        return _count("failed")
    return _count("written")
