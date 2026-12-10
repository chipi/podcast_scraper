"""Served from rows, the umbrella guard's themes and storylines are the published cluster build's
(``intents.clusters_of_kind``), with the corpus dir empty and the extension's file maps not asked
(plan row 22, item 1)."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.search import groupings
from podcast_scraper.server import app_umbrellas
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _groupings, _second_episode


def _refuse(*_a: Any) -> Any:
    raise AssertionError("served from rows, the extension's file map was asked")


def test_served_from_rows_a_theme_and_a_storyline_on_every_episode_are_umbrellas(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _second_episode(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="public")
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()

    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        yield conn

    monkeypatch.setattr(engines, "read_connection", hold)
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr("podcast_scraper.db.settings.corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(app_umbrellas.perf_cache, "corpus_mtime", lambda _root: 1.0)
    episodes = [frozenset({"topic:ai"})] * app_umbrellas.UMBRELLA_MIN_EPISODES
    monkeypatch.setattr(app_umbrellas, "corpus_episode_topics", lambda _root: episodes)
    monkeypatch.setattr(app_umbrellas, "_canonical_topics", lambda: {})
    monkeypatch.setattr(app_umbrellas, "_umbrella_topics_from_rows", lambda: frozenset())
    monkeypatch.setattr(groupings, "theme_map_by_topic", _refuse)
    monkeypatch.setattr(groupings, "storyline_map_by_topic", _refuse)
    try:
        assert app_umbrellas.umbrella_tokens(tmp_path) == {"tc:ai", "thc:machines"}
        assert list(tmp_path.iterdir()) == []
    finally:
        app_umbrellas.perf_cache.clear()
        conn.rollback()
