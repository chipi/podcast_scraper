"""A storyline or theme id that left the build answers with its live successor (batch 5): followed
through the published build's id history, hop by hop, to an id the build serves; ``None`` when
there is none, so a saved link 404s as today."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.search import groupings_served


def _live(natural_id: str) -> dict[str, Any]:
    return {"natural_id": natural_id, "label": natural_id, "members": []}


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    def serve(
        themes: list[str], storylines: list[str], history: list[tuple[str, str | None]]
    ) -> None:
        perf_cache.clear()
        monkeypatch.setattr(
            groupings_served,
            "_clusters",
            lambda: ([_live(t) for t in themes], [_live(s) for s in storylines]),
        )
        monkeypatch.setattr(groupings_served, "_id_history", lambda: dict(history))

    yield serve
    perf_cache.clear()


def _successor(natural_id: str) -> Any:
    return groupings_served.cluster_successor(Path("."), natural_id)


def test_a_gone_storyline_names_its_live_storyline_successor(served: Callable[..., None]) -> None:
    served([], ["thc:new"], [("thc:old", "thc:new")])
    assert _successor("thc:old") == {"kind": "storyline", "id": "thc:new"}


def test_a_gone_storyline_names_its_live_theme_successor(served: Callable[..., None]) -> None:
    served(["tc:grown"], [], [("thc:old", "tc:grown")])
    assert _successor("thc:old") == {"kind": "theme", "id": "tc:grown"}


def test_the_successor_is_followed_through_two_hops(served: Callable[..., None]) -> None:
    served([], ["thc:c"], [("thc:a", "thc:b"), ("thc:b", "thc:c")])
    assert _successor("thc:a") == {"kind": "storyline", "id": "thc:c"}
    assert _successor(" thc:a ") == {"kind": "storyline", "id": "thc:c"}


def test_none_without_a_live_successor(served: Callable[..., None]) -> None:
    served(
        ["tc:live"],
        ["thc:live"],
        [
            ("thc:gone", None),
            ("thc:to-gone", "thc:gone"),
            ("thc:to-absent", "thc:absent"),
            ("thc:x", "thc:y"),
            ("thc:y", "thc:x"),
        ],
    )
    assert _successor("thc:gone") is None
    assert _successor("thc:to-gone") is None
    assert _successor("thc:to-absent") is None
    assert _successor("thc:x") is None
    assert _successor("thc:unknown") is None
    # A live id has not moved.
    assert _successor("thc:live") is None
