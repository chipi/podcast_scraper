"""RFC-138 §6.1 (b): a news hit on the Workbench's search says its audience to an admin only, in
``metadata`` as a podcast hit does; ``audience`` narrows an admin's news hits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.routes import search

pytestmark = pytest.mark.unit

_ITEMS = [
    {"item_id": "item:news_article:a", "title": "A", "serveable": "summary", "audience": "public"},
    {"item_id": "item:news_article:b", "title": "B", "serveable": "summary", "audience": "review"},
]


@pytest.fixture(autouse=True)
def _index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import podcast_scraper.search.backends.lancedb_backend as lancedb_backend
    import podcast_scraper.search.hybrid_search as hybrid_search
    import podcast_scraper.search.news_index as news_index
    import podcast_scraper.server.news_access as news_access

    class _Backend:
        def __init__(self, _path: str) -> None:
            pass

        def read_index_meta(self) -> dict[str, str]:
            return {"embedding_model": "m"}

    def served(_root: Path, *, viewer: Viewer) -> list[dict[str, Any]]:
        return [i for i in _ITEMS if viewer.sees_review or i["audience"] == "public"]

    monkeypatch.setattr(hybrid_search, "lance_index_dir", lambda _root: tmp_path)
    monkeypatch.setattr(lancedb_backend, "LanceDBBackend", _Backend)
    monkeypatch.setattr(
        news_index, "search_news", lambda *_a, **_k: [(i["item_id"], 1.0) for i in _ITEMS]
    )
    monkeypatch.setattr(news_access, "cached_served_items", served)


def _hits(viewer: Viewer, audience: str = "all") -> dict[str, Any]:
    found = search._news_hits(
        Path("."), "q", 10, None, None, audience=audience, viewer=viewer  # type: ignore[arg-type]
    )
    return {h.doc_id: h.metadata.get("audience") for h in found}


def test_an_admins_news_hits_say_their_audience() -> None:
    assert _hits(Viewer.ADMIN) == {"item:news_article:a": "public", "item:news_article:b": "review"}


def test_anyone_elses_say_nothing_and_hold_no_review_article() -> None:
    assert _hits(Viewer.PUBLIC) == {"item:news_article:a": None}
    assert _hits(Viewer.PUBLIC, "review") == {"item:news_article:a": None}


def test_audience_narrows_an_admins_news_hits() -> None:
    assert list(_hits(Viewer.ADMIN, "review")) == ["item:news_article:b"]
    assert list(_hits(Viewer.ADMIN, "public")) == ["item:news_article:a"]
