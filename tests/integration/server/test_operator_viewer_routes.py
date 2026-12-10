"""An operator-plane route reads as the admin only on the tailnet operator serve (RFC-138 §3):
``viewer_access.operator_viewer``. With the posture ``full`` a show in review is in the catalog
list; on any other posture, with nobody signed in, it reads as the public and the show is not."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import content_items, sources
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

_FEED = "https://operator-viewer.example/feed.xml"
_EPISODE = "op-viewer-e1"


@pytest.fixture
def rows(url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    engine = create_engine(normalize_url(url))
    doc = {
        "feed": {"feed_id": generate_feed_id(_FEED), "title": "Show"},
        "episode": {"episode_id": _EPISODE, "title": "E1", "published_date": "2024-01-02"},
    }
    with engine.begin() as conn:
        source_id = ensure_source(conn, doc)
        upsert_item(conn, doc, source_id, metadata_relpath="feeds/show/run/e1.metadata.json")
        conn.execute(update(sources).values(audience="review"))
        conn.execute(update(content_items).values(audience="review"))
    engine.dispose()
    (tmp_path / "feeds.spec.yaml").write_text(
        f"feeds:\n  - url: {_FEED}\n    audience: review\n", encoding="utf-8"
    )
    yield tmp_path
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


def _listed(root: Path, posture: str | None) -> list[str]:
    """The episode ids ``GET /api/corpus/episodes`` lists, the app's posture set after boot."""
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer = TestClient(app).get("/api/corpus/episodes", params={"path": str(root)})
    assert answer.status_code == 200, answer.text
    return [item["episode_id"] for item in answer.json()["items"]]


def test_the_tailnet_operator_serve_lists_the_show_in_review(rows: Path) -> None:
    assert _listed(rows, None) == [_EPISODE]


def test_the_public_posture_without_a_user_does_not_list_it(rows: Path) -> None:
    assert _listed(rows, "operator_public") == []
