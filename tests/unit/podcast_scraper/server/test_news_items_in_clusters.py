"""Many themes' and storylines' news in one read: what each one's ``news_items_in_cluster`` returns.

A cold news page asked ``news_items_in_cluster`` once per storyline and theme, about 3,400 times
(rhx, 2026-12-28), and each call read the cache for its map, the served list and its positions
again. ``news_items_in_clusters`` reads each of those once, whatever the number of ids.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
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
        {"graph_compound_parent_id": "tc:a", "news_members": [{"news_item_ids": ["n:3", "n:1"]}]},
    ]
}
_STORYLINES = {
    "clusters": [
        {"graph_compound_parent_id": "thc:s", "news_scores": {"n:3": 0.9, "n:2": 0.5}},
        {"graph_compound_parent_id": "thc:t", "news_scores": {"n:9": 0.9}},
    ]
}
_IDS = ["tc:a", "tc:b", "tc:none", "thc:s", "thc:t", "thc:none"]


@pytest.fixture(autouse=True)
def _rows(monkeypatch: pytest.MonkeyPatch) -> None:
    perf_cache.clear()
    monkeypatch.setattr(news_access, "_from_rows", lambda: True)
    monkeypatch.setattr(news_access, "_served_rows", lambda root: {"items": _ITEMS, "ids": {}})
    monkeypatch.setattr(news_access, "_held", lambda root, read: 1.0)
    monkeypatch.setattr(
        news_access,
        "_holder",
        lambda root, relpath, kind: _THEMES if kind == "theme" else _STORYLINES,
    )
    monkeypatch.setattr(perf_cache, "corpus_mtime", lambda root: 1.0)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: 1.0)


@pytest.mark.parametrize("viewer", list(Viewer))
def test_each_id_gets_what_its_own_call_returns(viewer: Viewer) -> None:
    root = Path(".")
    got = news_access.news_items_in_clusters(root, _IDS, viewer=viewer)
    assert got == {c: news_access.news_items_in_cluster(root, c, viewer=viewer) for c in _IDS}


def test_newest_first_with_what_the_viewer_may_not_see_left_out() -> None:
    got = news_access.news_items_in_clusters(Path("."), _IDS, viewer=Viewer.PUBLIC)
    assert {c: [i["item_id"] for i in items] for c, items in got.items()} == {
        "tc:a": ["n:1", "n:3", "n:4"],
        "tc:b": [],
        "tc:none": [],
        "thc:s": ["n:3"],
        "thc:t": [],
        "thc:none": [],
    }


def test_an_id_asked_twice_is_one_key_and_no_ids_is_empty() -> None:
    root = Path(".")
    got = news_access.news_items_in_clusters(root, iter(["tc:a", "tc:a"]), viewer=Viewer.ADMIN)
    assert list(got) == ["tc:a"]
    assert news_access.news_items_in_clusters(root, [], viewer=Viewer.ADMIN) == {}


def _cache_reads(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    reads: List[str] = []
    real: Callable[..., Any] = perf_cache.get_or_compute

    def counted(namespace: str, *a: Any, **kw: Any) -> Any:
        reads.append(namespace)
        return real(namespace, *a, **kw)

    monkeypatch.setattr(perf_cache, "get_or_compute", counted)
    return reads


def test_the_cache_is_read_the_same_number_of_times_for_many_ids_as_for_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(".")
    news_access.news_items_in_clusters(root, _IDS, viewer=Viewer.ADMIN)  # warm
    reads = _cache_reads(monkeypatch)
    news_access.news_items_in_clusters(root, ["tc:a", "thc:s"], viewer=Viewer.ADMIN)
    two = len(reads)
    reads.clear()
    many = [f"tc:{n}" for n in range(500)] + [f"thc:{n}" for n in range(500)]
    news_access.news_items_in_clusters(root, many, viewer=Viewer.ADMIN)
    assert len(reads) == two
    assert two <= 6
