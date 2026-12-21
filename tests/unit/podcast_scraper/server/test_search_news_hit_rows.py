"""Plan row 22, item 1, point 2: what a news hit carries when served from rows, with the corpus
dir gone. A news hit never goes through the podcast hits' metadata.json walks: it carries
``doc_type``, ``item_id`` and ``source_id``, and the item itself (title, url, publisher, source,
...) as ``news_item``, built from the rows, whose ``metadata_relative_path`` is
``news_items.rows_metadata_relative_path``, a path no file backs."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.publishers import load_registry
from podcast_scraper.search import cli_handlers, corpus_search, news_index
from podcast_scraper.search.backends import lancedb_backend
from podcast_scraper.server.routes import search as search_route
from tests._corpus_rows import corpus_rows_settled
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "app-validation-corpus" / "v3"


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("served from rows, a corpus metadata.json walk ran")


class _NoIndexMeta:
    """The route's index read, without LanceDB: the unit job has no lancedb, and this test is
    about the hit's item from rows; the model comes from the request."""

    def __init__(self, path: str) -> None:
        self.path = path

    def read_index_meta(self) -> None:
        return None


def test_a_news_hit_carries_its_item_from_rows_and_no_metadata_path(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    root = tmp_path / "corpus"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("lance_index"))
    import_corpus(conn, root, registry=load_registry(), unlisted="public")
    shutil.rmtree(root)
    (root / "search" / "lance_index").mkdir(parents=True)

    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        yield conn

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    monkeypatch.setattr(corpus_search, "_metadata_relpath_by_scope_from_corpus", _refuse)
    monkeypatch.setattr(cli_handlers, "_backfill_display_titles_from_corpus", _refuse)
    monkeypatch.setattr(lancedb_backend, "LanceDBBackend", _NoIndexMeta)
    from podcast_scraper.server import catalog_cache, news_access

    perf_cache.clear()
    with corpus_rows_settled():
        monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
        items = news_access.cached_served_items(root, viewer=Viewer.ADMIN)
        assert items, "the fixture serves news"
        first = items[0]
        monkeypatch.setattr(news_index, "search_news", lambda *_a, **_k: [(first["item_id"], 0.5)])
        hits = search_route._news_hits(root, "anything", 5, None, "a-model", viewer=Viewer.ADMIN)
    perf_cache.clear()
    conn.rollback()
    assert sorted(p.name for p in root.iterdir()) == ["search"]
    assert len(hits) == 1
    hit = hits[0]
    assert hit.metadata == {
        "doc_type": "news_article",
        "item_id": first["item_id"],
        "source_id": first["item_id"],
        # Read as an admin: the hit says its audience (RFC-138 §6.1 (b)).
        "audience": first["audience"],
    }
    assert hit.news_item is not None and hit.news_item.title == first["title"]
    assert hit.source_tier == "news" and hit.text == ""
    # Rows hold no metadata path for a news item: the one the graph's expand reads its KG from.
    from podcast_scraper.news_items import rows_metadata_relative_path

    assert hit.news_item.metadata_relative_path == rows_metadata_relative_path(first["item_id"])
    assert "source_metadata_relative_path" not in hit.metadata
