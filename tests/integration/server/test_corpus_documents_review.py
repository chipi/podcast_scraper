"""``/corpus/documents/manifest`` and ``/corpus/documents/run-summary`` and a show in review
(RFC-138 §3; the fable advisor's router sweep, 2026-12-14). Both documents list every feed by its
RSS URL (``feeds[].feed_url``), with its run's outcome and episode count: a creator on the public
operator surface read a show in review's feed. Anyone but the admin now reads the feeds of public
shows alone; the corpus-wide totals (``cost_rollup``) are unchanged."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, insert, update
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import content_items, corpus_meta, sources
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
    normalize_url,
)
from podcast_scraper.server.app import create_app
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

_REVIEW = "https://documents-review.example/feed.xml"
_PUBLIC = "https://documents-public.example/feed.xml"


def _show(conn: Connection, feed: str, episode: str, audience: str) -> None:
    doc = {
        "feed": {"feed_id": generate_feed_id(feed), "title": feed, "url": feed},
        "episode": {"episode_id": episode, "title": episode, "published_date": "2024-01-02"},
    }
    source_id = ensure_source(conn, doc)
    upsert_item(conn, doc, source_id, metadata_relpath=f"feeds/{episode}/run/e.metadata.json")
    conn.execute(update(sources).where(sources.c.source_id == source_id).values(audience=audience))
    conn.execute(
        update(content_items)
        .where(content_items.c.source_id == source_id)
        .values(audience=audience)
    )


def _feeds_doc(**extra: Any) -> dict[str, Any]:
    return {
        "feeds": [
            {"feed_url": _REVIEW, "ok": True, "episodes_processed": 3},
            {"feed_url": _PUBLIC, "ok": True, "episodes_processed": 2},
        ],
        "cost_rollup": {"total_cost_usd": 1.5, "run_count": 2},
        **extra,
    }


@pytest.fixture
def rows(url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    engine = create_engine(normalize_url(url))
    with engine.begin() as conn:
        _show(conn, _REVIEW, "documents-review-e1", "review")
        _show(conn, _PUBLIC, "documents-public-e1", "public")
        conn.execute(delete(corpus_meta))
        conn.execute(
            insert(corpus_meta),
            [
                {"key": "corpus_manifest", "value": _feeds_doc()},
                {"key": "corpus_run_summary", "value": _feeds_doc(overall_ok=True)},
            ],
        )
    yield tmp_path
    with engine.begin() as conn:
        conn.execute(delete(corpus_meta))
    engine.dispose()
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


def _document(root: Path, route: str, posture: str | None) -> dict[str, Any]:
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer = TestClient(app).get(f"/api/corpus/documents/{route}", params={"path": str(root)})
    assert answer.status_code == 200, answer.text
    body: dict[str, Any] = answer.json()
    return body


@pytest.mark.parametrize("route", ["manifest", "run-summary"])
def test_a_review_shows_feed_is_in_the_admins_document_alone(rows: Path, route: str) -> None:
    admin = _document(rows, route, None)
    assert [f["feed_url"] for f in admin["feeds"]] == [_REVIEW, _PUBLIC]
    public = _document(rows, route, "operator_public")
    assert [f["feed_url"] for f in public["feeds"]] == [_PUBLIC]
    assert public["cost_rollup"] == admin["cost_rollup"]
