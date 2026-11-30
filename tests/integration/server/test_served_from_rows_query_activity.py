"""Served from rows with the corpus directory absent, a search is a ``corpus.search_queries`` row and
the dashboard's search activity counts those rows (PRD-033 FR6.2; database, 2026-11-30). No query
text is kept, and nothing is written under a corpus directory.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, select

from podcast_scraper.db import engines
from podcast_scraper.db.schema import search_queries
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
)
from podcast_scraper.search.corpus_search import CorpusSearchOutcome
from podcast_scraper.search.query_log import append_query_event, query_log_path
from podcast_scraper.server.app import create_app
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]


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


def test_a_search_is_a_row_and_the_activity_counts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: Any
) -> None:
    monkeypatch.setattr(
        "podcast_scraper.search.capability.run_corpus_search",
        lambda *_a, **_k: CorpusSearchOutcome(results=[]),
    )
    missing = tmp_path / "no-corpus-here"
    client = TestClient(create_app(missing, static_dir=False))
    got = client.get("/api/search", params={"q": "a secret question", "path": str(missing)})
    assert got.status_code == 200, got.text
    with rows.connect() as conn:
        stored = conn.execute(select(search_queries)).mappings().all()
    assert len(stored) == 1
    assert set(stored[0]) == {"query_id", "at", "query_type"}
    assert "secret" not in str(dict(stored[0]))
    assert not missing.exists() and not query_log_path(missing).exists()

    body = TestClient(create_app(None, static_dir=False)).get(
        "/api/corpus/query-activity", params={"days": 1}
    )
    assert body.status_code == 200
    assert body.json()["error"] is None
    assert body.json()["total"] == 1


def test_a_refused_row_is_a_warning_and_the_search_still_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A role without INSERT on search_queries (a grant missing in chipi/infra) refuses the row:
    the search answers 200 and a warning is logged, under the strict write mode too."""
    from sqlalchemy.exc import ProgrammingError

    from podcast_scraper.db import search_queries as module

    class _Refusing:
        def begin(self) -> Any:
            raise ProgrammingError("INSERT", {}, Exception("permission denied for table"))

    monkeypatch.setenv("PODCAST_CORPUS_WRITE_STRICT", "1")
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: _Refusing())
    monkeypatch.setattr(
        "podcast_scraper.search.capability.run_corpus_search",
        lambda *_a, **_k: CorpusSearchOutcome(results=[]),
    )
    failed = module.QUERY_ROWS["failed"]
    missing = tmp_path / "no-corpus-here"
    client = TestClient(create_app(missing, static_dir=False))
    with caplog.at_level("WARNING", logger="podcast_scraper.db.search_queries"):
        got = client.get("/api/search", params={"q": "climate", "path": str(missing)})
    assert got.status_code == 200, got.text
    assert module.QUERY_ROWS["failed"] == failed + 1
    assert "permission denied" in caplog.text


def test_the_activity_is_bucketed_by_utc_day_within_the_window(
    rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A session in another time zone (libpq's PGTZ) must still bucket by the UTC day.
    monkeypatch.setenv("PGTZ", "Asia/Tokyo")
    engines.reset_engines()
    now = datetime.now(timezone.utc)
    today = now.date()
    # 02:00 at +05:00 on today's date is 21:00 UTC yesterday: it counts on yesterday.
    plus_five = datetime(today.year, today.month, today.day, 2, tzinfo=timezone(timedelta(hours=5)))
    for at, kind in (
        (now, "semantic"),
        (now, "entity_lookup"),
        (plus_five, "semantic"),
        (now - timedelta(days=3), "semantic"),
    ):
        append_query_event(None, kind, now=at)

    from podcast_scraper.search.query_log import read_query_activity

    got = read_query_activity(None, days=2, today=today)
    assert got["buckets"] == [
        {"date": (today - timedelta(days=1)).isoformat(), "count": 1},
        {"date": today.isoformat(), "count": 2},
    ]
    assert got["total"] == 3
