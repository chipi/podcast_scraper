"""RFC-138 §3 (database, 2026-12-12): the stale_ok caches a public reader reads that list episodes
or groupings name no show the first reads after its unpublish, while the rebuild is held.

Each test reads once published, notes the hidden set at that token as a public catalog read does,
unpublishes (the audience moves and the token with it), and reads again as the public. Only the
background rebuild is held: a reader the guard turns away builds the current value itself.
"""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache

pytestmark = [pytest.mark.unit]


class _Corpus:
    """Two shows' episodes, ``e1`` and ``e2``; the test unpublishes ``e2``'s."""

    def __init__(self) -> None:
        self.token = 1.0
        self.hidden: frozenset[int] = frozenset()
        self.release = threading.Event()

    def shown(self, viewer: Viewer) -> list[int]:
        if threading.current_thread().name == "perf-cache-rebuild":
            self.release.wait(timeout=10)
        return [i for i in (1, 2) if viewer.sees_review or i not in self.hidden]

    def unpublish(self) -> None:
        catalog_cache.hidden_items()
        self.hidden, self.token = frozenset({2}), 2.0


@pytest.fixture
def _groupings_installed() -> Iterator[None]:
    """Rows give themes and storylines only while an installed extension provides groupings."""
    from podcast_scraper.extensions import Extension, use_extensions
    from podcast_scraper.search.groupings import TopicGroupings

    with use_extensions([Extension(name="groupings-provider", groupings=TopicGroupings())]):
        yield


@pytest.fixture
def corpus(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Corpus]:
    from podcast_scraper.db import settings

    state = _Corpus()
    monkeypatch.setattr(settings, "corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: state.token)
    monkeypatch.setattr(catalog_cache, "_not_public_items", lambda: state.hidden)
    perf_cache.clear()
    try:
        yield state
    finally:
        state.release.set()
        perf_cache.wait_for_rebuilds()
        perf_cache.clear()


def _no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.db import engines

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _engine: contextlib.nullcontext())


def test_the_searchs_gi_map_drops_an_unpublished_shows_episodes(
    corpus: _Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import intents
    from podcast_scraper.search import episode_gi

    _no_database(monkeypatch)

    def items(_conn: Any, _types: Any, *, viewer: Viewer) -> dict[str, int]:
        return {f"e{i}": i for i in corpus.shown(viewer)}

    monkeypatch.setattr(intents, "gi_item_ids", items)
    monkeypatch.setattr(intents, "topic_group_labels", lambda _conn: {})

    def episodes() -> set[str]:
        return set(episode_gi.rows_episode_gi(viewer=Viewer.PUBLIC)._item_ids)

    assert episodes() == {"e1", "e2"}
    corpus.unpublish()
    assert episodes() == {"e1"}
    assert set(episode_gi.rows_episode_gi(viewer=Viewer.ADMIN)._item_ids) == {"e1", "e2"}


def test_the_searchs_catalog_by_item_drops_an_unpublished_shows_episodes(
    corpus: _Corpus, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from podcast_scraper.search import corpus_search

    def catalog(_root: Path, *, viewer: Viewer) -> list[SimpleNamespace]:
        return [SimpleNamespace(item_id=i) for i in corpus.shown(viewer)]

    monkeypatch.setattr(catalog_cache, "cached_catalog", catalog)

    def items() -> set[int]:
        return set(corpus_search._catalog_by_item(tmp_path, viewer=Viewer.PUBLIC))

    assert items() == {1, 2}
    corpus.unpublish()
    assert items() == {1}


@pytest.mark.usefixtures("_groupings_installed")
def test_the_themes_and_storylines_drop_an_unpublished_shows_episodes(
    corpus: _Corpus, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from podcast_scraper.db import intents
    from podcast_scraper.search import corpus_search, groupings_rows, groupings_served

    _no_database(monkeypatch)

    def clusters(_conn: Any, kind: str, *, viewer: Viewer) -> list[dict[str, Any]]:
        return [{"natural_id": f"{kind}:e{i}", "episodes": [f"e{i}"]} for i in corpus.shown(viewer)]

    monkeypatch.setattr(intents, "clusters_of_kind", clusters)
    monkeypatch.setattr(
        groupings_rows, "theme_map", lambda themes: {t["natural_id"]: {} for t in themes}
    )
    monkeypatch.setattr(groupings_rows, "storyline_summary", lambda _c: None)
    monkeypatch.setattr(groupings_rows, "storyline_episode_ids", lambda c: frozenset(c["episodes"]))

    def named() -> tuple[set[str], set[str]]:
        themes, storylines = groupings_served._clusters()
        theme_map, _summaries, episodes = corpus_search._served_groupings(tmp_path)
        assert set(theme_map) == {t["natural_id"] for t in themes}
        return {t["natural_id"] for t in themes} | {s["natural_id"] for s in storylines}, set(
            episodes
        )

    assert named() == (
        {"theme:e1", "theme:e2", "storyline:e1", "storyline:e2"},
        {"storyline:e1", "storyline:e2"},
    )
    corpus.unpublish()
    assert named() == ({"theme:e1", "storyline:e1"}, {"storyline:e1"})
