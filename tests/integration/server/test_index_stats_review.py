"""``GET /api/index/stats`` and a show in review (RFC-138 §3, player's creator sweep 2026-12-13):
``feeds_indexed`` names the review show's feed to the admin alone. Anyone else (the public, and a
creator on the public operator surface, who reads as the public) reads the index's feeds less those
outside the public catalog, and totals (``total_vectors``, ``doc_type_counts``) less the review
show's rows (database's ruling, 2026-12-13); rows naming no feed stay in."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update
from sqlalchemy.engine import Connection

from podcast_scraper import config_constants, perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
    normalize_url,
)
from podcast_scraper.search.lance_index_stats import LanceIndexStats
from podcast_scraper.server.app import create_app
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

_REVIEW = "https://index-review.example/feed.xml"
_PUBLIC = "https://index-public.example/feed.xml"
_READ_STATS = "podcast_scraper.search.lance_index_stats.read_lance_index_stats"


def _show(conn: Connection, feed: str, episode: str, audience: str) -> None:
    doc = {
        "feed": {"feed_id": generate_feed_id(feed), "title": feed},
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


@pytest.fixture
def rows(url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    engine = create_engine(normalize_url(url))
    with engine.begin() as conn:
        _show(conn, _REVIEW, "index-review-e1", "review")
        _show(conn, _PUBLIC, "index-public-e1", "public")
    engine.dispose()
    (tmp_path / "feeds.spec.yaml").write_text(
        f"feeds:\n  - url: {_REVIEW}\n    audience: review\n  - url: {_PUBLIC}\n", encoding="utf-8"
    )
    yield tmp_path
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


def _feeds(root: Path, posture: str | None) -> tuple[list[str], int, dict[str, int]]:
    from tests._corpus_rows import corpus_rows_settled

    fake = LanceIndexStats(
        total_vectors=7,
        doc_type_counts={"insight": 5, "transcript": 1, "summary": 1},
        counts_by_feed={
            generate_feed_id(_REVIEW): {"insight": 3, "transcript": 1},
            generate_feed_id(_PUBLIC): {"insight": 2},
            "": {"summary": 1},
        },
        feeds_indexed=[generate_feed_id(_REVIEW), generate_feed_id(_PUBLIC)],
        embedding_model=config_constants.DEFAULT_EMBEDDING_MODEL,
        embedding_dim=384,
        last_updated="2024-01-01T00:00:00Z",
        index_size_bytes=100,
    )
    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh(), patch(_READ_STATS, return_value=fake):
        answer = TestClient(app).get("/api/index/stats", params={"path": str(root)})
    assert answer.status_code == 200, answer.text
    stats = answer.json()["stats"]
    assert "counts_by_feed" not in stats
    return list(stats["feeds_indexed"]), int(stats["total_vectors"]), dict(stats["doc_type_counts"])


def test_the_admin_reads_every_indexed_feed(rows: Path) -> None:
    feeds, total, types = _feeds(rows, None)
    assert sorted(feeds) == sorted([generate_feed_id(_REVIEW), generate_feed_id(_PUBLIC)])
    assert total == 7
    assert types == {"insight": 5, "transcript": 1, "summary": 1}


def test_the_public_reads_no_feed_of_a_show_in_review(rows: Path) -> None:
    feeds, total, types = _feeds(rows, "operator_public")
    assert feeds == [generate_feed_id(_PUBLIC)]
    assert total == 3
    assert types == {"insight": 2, "summary": 1}


_READ_BY_MONTH = "podcast_scraper.search.lance_index_stats.read_lance_doc_type_by_month"


def _months(root: Path, posture: str | None) -> dict[str, dict[str, int]]:
    from tests._corpus_rows import corpus_rows_settled

    by_feed = {
        generate_feed_id(_REVIEW): {"2023-11": {"insight": 3}},
        generate_feed_id(_PUBLIC): {"2024-01": {"insight": 2}},
        "": {"2024-01": {"summary": 1}},
    }

    def fake(_dir: object, shows: object = None) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for feed, months in by_feed.items():
            if shows is not None and feed and feed not in shows:  # type: ignore[operator]
                continue
            for month, types in months.items():
                for dt, n in types.items():
                    out.setdefault(month, {})[dt] = out.get(month, {}).get(dt, 0) + n
        return out

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh(), patch(_READ_BY_MONTH, side_effect=fake):
        answer = TestClient(app).get("/api/index/timeseries", params={"path": str(root)})
    assert answer.status_code == 200, answer.text
    return {m["month"]: m["doc_types"] for m in answer.json()["by_month"]}


def test_the_timeseries_counts_no_row_of_a_show_in_review_for_the_public(rows: Path) -> None:
    """``/index/timeseries`` counted every index row: against the screened ``/index/stats`` a
    count oracle, and it named the months the hidden show published (the fable advisor's review,
    2026-12-14). The admin reads every month; anyone else the public feeds' and the rows naming no
    feed."""
    assert _months(rows, None) == {
        "2023-11": {"insight": 3},
        "2024-01": {"insight": 2, "summary": 1},
    }
    assert _months(rows, "operator_public") == {"2024-01": {"insight": 2, "summary": 1}}
