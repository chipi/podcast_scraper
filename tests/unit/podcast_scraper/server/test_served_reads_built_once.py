"""player-api stalled for minutes on one app open after batch 3 (prod 2026-12-22): reads a rail asks
once per theme or storyline rebuilt, on every call, what changes only with the corpus. Each is
now built once per corpus change; what it answers is unchanged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings_served
from podcast_scraper.server import catalog_cache, news_access

pytestmark = pytest.mark.unit

_ITEMS = [
    {"item_id": "n:1", "audience": "public"},
    {"item_id": "n:2", "audience": "review"},
    {"item_id": "n:3", "audience": "public"},
    {"item_id": "n:4", "audience": "public"},
]

_THEMES = {
    "clusters": [
        {"graph_compound_parent_id": "tc:a", "members": [{"news_item_ids": ["n:4", "n:1"]}]},
        {"graph_compound_parent_id": "tc:b", "members": [{"news_item_ids": ["n:2"]}]},
        # A second cluster of the same theme adds to it.
        {"graph_compound_parent_id": "tc:a", "news_members": [{"news_item_ids": ["n:3"]}]},
    ]
}
_STORYLINES = {
    "clusters": [
        {"graph_compound_parent_id": "thc:s", "news_scores": {"n:3": 0.9, "n:2": 0.5}},
    ]
}


@pytest.fixture(autouse=True)
def _rows(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    perf_cache.clear()
    holders: list[str] = []

    def holder(root: Path, relpath: str, kind: str) -> dict[str, Any]:
        holders.append(kind)
        return _THEMES if kind == "theme" else _STORYLINES

    monkeypatch.setattr(news_access, "_from_rows", lambda: True)
    monkeypatch.setattr(news_access, "_served_rows", lambda root: {"items": _ITEMS, "ids": {}})
    monkeypatch.setattr(news_access, "_rows_token", lambda root: 1.0)
    monkeypatch.setattr(news_access, "_holder", holder)
    monkeypatch.setattr(perf_cache, "corpus_mtime", lambda root: 1.0)
    monkeypatch.setattr(groupings_served, "_from_rows", lambda: True)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: 1.0)
    return holders


def test_a_listeners_served_news_is_one_list_until_the_news_changes() -> None:
    first = news_access.cached_served_items(Path("."), viewer=Viewer.PUBLIC)
    assert [i["item_id"] for i in first] == ["n:1", "n:3", "n:4"]
    assert news_access.cached_served_items(Path("."), viewer=Viewer.PUBLIC) is first


def test_the_themes_and_storylines_are_read_once_for_every_cluster(_rows: list[str]) -> None:
    def ids(cluster: str, viewer: Viewer) -> list[str]:
        found = news_access.news_items_in_cluster(Path("."), cluster, viewer=viewer)
        return [i["item_id"] for i in found]

    # The served order, what the viewer may see, a theme's clusters together.
    assert ids("tc:a", Viewer.PUBLIC) == ["n:1", "n:3", "n:4"]
    assert ids("tc:b", Viewer.PUBLIC) == []
    assert ids("tc:b", Viewer.ADMIN) == ["n:2"]
    assert ids("tc:none", Viewer.ADMIN) == []
    assert ids("thc:s", Viewer.ADMIN) == ["n:2", "n:3"]
    assert ids("thc:s", Viewer.PUBLIC) == ["n:3"]
    assert ids("thc:none", Viewer.PUBLIC) == []
    assert sorted(_rows) == ["storyline", "theme"]


def test_the_topic_maps_are_built_once_per_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    clusters = (
        [{"natural_id": "tc:a", "label": "A", "members": [{"topic_id": "topic:x"}]}],
        [{"natural_id": "thc:s", "label": "S", "members": [{"topic_id": "topic:y"}]}],
    )
    monkeypatch.setattr(groupings_served, "_clusters", lambda: clusters)
    built: list[str] = []
    by_topic = groupings_served._by_topic

    def counted(c: Any, id_key: str, *a: str) -> dict[str, dict[str, Any]]:
        built.append(id_key)
        return by_topic(c, id_key, *a)

    monkeypatch.setattr(groupings_served, "_by_topic", counted)
    for _ in range(3):
        themes = groupings_served.theme_map_by_topic(Path("."))
        storylines = groupings_served.storyline_map_by_topic(Path("."))
    assert themes == {"topic:x": {"cluster_id": "tc:a", "cluster_label": "A", "cluster_size": 1}}
    assert storylines == {
        "topic:y": {"storyline_id": "thc:s", "storyline_label": "S", "storyline_size": 1}
    }
    assert built == ["cluster_id", "storyline_id"]
