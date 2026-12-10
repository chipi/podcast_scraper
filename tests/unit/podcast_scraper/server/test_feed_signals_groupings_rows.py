"""A show's themes and storylines served from rows (plan row 22, item 1): ``feed_signals`` reads
the published cluster build through ``corpus_access`` with the corpus dir empty, and the groupings
seam's file reader is not asked."""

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
from podcast_scraper.search import groupings
from podcast_scraper.server import feed_signals
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _groupings, _second_episode


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("served from rows, the groupings seam's file reader was asked")


@pytest.fixture
def served(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> Iterator[Path]:
    _corpus(tmp_path)
    _second_episode(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="public")
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()

    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        yield conn

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    from podcast_scraper.server import catalog_cache

    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
    monkeypatch.setattr(groupings, "load_theme_payload", _refuse)
    perf_cache.clear()
    yield tmp_path
    perf_cache.clear()
    conn.rollback()


_TOPIC_EPS = {"topic:ml": ("ML", {"e1", "e2"})}
_CORPUS = [frozenset({"topic:ml"}), frozenset({"topic:ai"}), frozenset({"topic:other"})]


def test_a_shows_themes_come_from_rows_with_the_corpus_dir_empty(served: Path) -> None:
    themes = feed_signals._dominant_themes(served, _TOPIC_EPS, 5, 2, _CORPUS)
    assert [(t.theme_id, t.label, t.topic_count, t.episode_count) for t in themes] == [
        ("tc:ai", "ai", 1, 2)
    ]
    assert list(served.iterdir()) == []


def test_a_shows_storylines_come_from_rows_with_the_corpus_dir_empty(served: Path) -> None:
    storylines = feed_signals._dominant_storylines(str(served), _TOPIC_EPS, 5, 2, _CORPUS)
    assert [(s.storyline_id, s.label, s.topic_count, s.anchor_topic_id) for s in storylines] == [
        ("thc:machines", "machines", 1, "topic:ml")
    ]
    assert list(served.iterdir()) == []
