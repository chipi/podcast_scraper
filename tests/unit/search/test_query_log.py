"""The search-activity record: a ``corpus.search_queries`` row per search, counted by day."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, delete, select

from podcast_scraper.db import engines
from podcast_scraper.db.schema import search_queries
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
)
from podcast_scraper.search.query_log import append_query_event, read_query_activity
from tests._database import worker_database_url

pytestmark = pytest.mark.integration


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    url = worker_database_url()
    if url is None:
        pytest.skip("no test database URL")
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
    engines.reset_engines()
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(delete(search_queries))
    try:
        yield engine
    finally:
        with engine.begin() as conn:
            conn.execute(delete(search_queries))
        engine.dispose()
        engines.reset_engines()


def test_append_then_read_buckets_by_day(rows: Any) -> None:
    d = datetime(2026, 6, 3, 12, 0, tzinfo=timezone.utc)
    append_query_event(None, "semantic", now=d)
    append_query_event(None, "entity_lookup", now=d)
    append_query_event(None, "semantic", now=datetime(2026, 6, 5, 9, 0, tzinfo=timezone.utc))

    out = read_query_activity(None, days=5, today=date(2026, 6, 5))
    assert out["total"] == 3
    by_date = {b["date"]: b["count"] for b in out["buckets"]}
    assert by_date["2026-06-03"] == 2
    assert by_date["2026-06-05"] == 1
    assert by_date["2026-06-04"] == 0


def test_read_zero_fills_window_oldest_to_newest(rows: Any) -> None:
    out = read_query_activity(None, days=3, today=date(2026, 6, 5))
    assert [b["date"] for b in out["buckets"]] == ["2026-06-03", "2026-06-04", "2026-06-05"]
    assert out["total"] == 0


def test_events_outside_window_excluded(rows: Any) -> None:
    append_query_event(None, "semantic", now=datetime(2026, 5, 1, tzinfo=timezone.utc))
    out = read_query_activity(None, days=3, today=date(2026, 6, 5))
    assert out["total"] == 0


def test_a_row_keeps_the_intent_and_no_query_text(rows: Any) -> None:
    append_query_event(None, "semantic", now=datetime(2026, 6, 1, tzinfo=timezone.utc))
    with rows.connect() as conn:
        stored = conn.execute(select(search_queries)).mappings().all()
    assert len(stored) == 1
    assert stored[0]["query_type"] == "semantic"
    assert set(stored[0]) == {"query_id", "at", "query_type"}
