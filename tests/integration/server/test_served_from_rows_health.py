"""Served from rows with the corpus directory absent, /api/health reads what the corpus produced from
the ``corpus_manifest`` row and finds the news from the news rows (operator route 1, database
2026-11-30)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, insert

from podcast_scraper.db.schema import corpus_meta
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests._database import worker_database_url
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

PRODUCED_BY = {"code_version": "3.0.0", "git_sha": "abc1234", "produced_at": "2026-11-29T04:00:00Z"}


@contextmanager
def manifest_row() -> Iterator[None]:
    """The manifest row, written after the fixture's import (which keeps only the keys the
    files have)."""
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(delete(corpus_meta).where(corpus_meta.c.key == "corpus_manifest"))
        conn.execute(
            insert(corpus_meta).values(key="corpus_manifest", value={"produced_by": PRODUCED_BY})
        )
    try:
        yield
    finally:
        with engine.begin() as conn:
            conn.execute(delete(corpus_meta).where(corpus_meta.c.key == "corpus_manifest"))
        engine.dispose()


def _health(root: Path) -> Dict[str, Any]:
    client = TestClient(create_app(root, static_dir=False), raise_server_exceptions=False)
    got = client.get("/api/health", params={"path": str(root)})
    assert got.status_code == 200, got.text
    body: Dict[str, Any] = got.json()
    return body


def _files_health(root: Path) -> Dict[str, Any]:
    """The oracle: what the fixture's own files say, read straight from them."""
    import json

    manifest = root / "corpus_manifest.json"
    produced = (
        json.loads(manifest.read_text(encoding="utf-8")).get("produced_by")
        if manifest.is_file()
        else None
    )
    news = any((root / "sources" / "news_article").glob("*/*/metadata/*.metadata.json"))
    return {
        "corpus_produced_by": produced,
        "content_types": ["podcast_episode", *(["news_article"] if news else [])],
    }


def test_health_served_from_rows_reads_the_manifest_row_and_the_news_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _files_health(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with manifest_row(), corpus_rows_settled():
        rows = _health(missing)
    assert not missing.exists()

    # The fixture has no corpus_manifest.json, so files say nothing; rows read the row.
    assert files["corpus_produced_by"] is None
    assert rows["corpus_produced_by"] == PRODUCED_BY
    assert rows["corpus_code_version"] == "3.0.0"
    assert files["content_types"] == rows["content_types"] == ["podcast_episode", "news_article"]


def test_health_with_no_path_and_no_corpus_dir_still_lists_the_news_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows, a request with no ``?path=`` and an absent output dir still asks the
    rows whether there is news (review of #2721, item 1)."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with manifest_row(), corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False), raise_server_exceptions=False)
        got = client.get("/api/health")
    assert not missing.exists()
    assert got.status_code == 200, got.text
    assert got.json()["content_types"] == ["podcast_episode", "news_article"]
