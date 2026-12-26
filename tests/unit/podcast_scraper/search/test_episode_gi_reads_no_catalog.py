"""The search's GI map reads two columns per item (``intents.gi_item_ids``), never the whole
catalog rows: those were 29 MB on the rehearsal clone, and a GIL-starved warm reading them had a
FETCH cancelled by the statement_timeout in 4 of 13 cold passes (load gate, 2026-12-25)."""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer

pytestmark = [pytest.mark.unit]


@pytest.fixture
def rows_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from podcast_scraper.db import engines, intents, settings
    from podcast_scraper.server import catalog_cache

    def whole_catalog(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the GI map read the whole catalog rows")

    monkeypatch.setattr(settings, "corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: 1.0)
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _engine: contextlib.nullcontext())
    monkeypatch.setattr(intents, "catalog_items", whole_catalog)
    monkeypatch.setattr(intents, "topic_group_labels", lambda _conn: {})
    perf_cache.clear()
    yield
    perf_cache.clear()


def test_the_gi_map_is_built_from_the_gi_item_ids(
    rows_only: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import intents
    from podcast_scraper.search import episode_gi

    asked: list[Viewer] = []

    def gi_item_ids(_conn: Any, _types: Any, *, viewer: Viewer) -> dict[str, int]:
        asked.append(viewer)
        return {"e1": 1, "e2": 2}

    monkeypatch.setattr(intents, "gi_item_ids", gi_item_ids, raising=False)
    got = episode_gi.rows_episode_gi(viewer=Viewer.PUBLIC)
    assert dict(got._item_ids) == {"e1": 1, "e2": 2}
    assert asked == [Viewer.PUBLIC]
