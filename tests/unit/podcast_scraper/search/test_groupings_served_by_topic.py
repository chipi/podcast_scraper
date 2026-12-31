"""A topic in two storylines maps to one of them by Ingestion's rule (CRFC-009, batch 5): the
active storyline it anchors, else the active one where most of its episodes carry the topic, then
the newer last activity, then the smaller id; quiet storylines after active ones, in that order."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.search import groupings_served


def _storyline(
    natural_id: str,
    *members: tuple[str, bool, int],
    episodes: int = 10,
    state: str = "active",
    day: int = 1,
) -> dict[str, Any]:
    return {
        "natural_id": natural_id,
        "label": natural_id.upper(),
        "state": state,
        "last_active_at": datetime(2026, 12, day, tzinfo=timezone.utc),
        "episode_ids": [f"item:{natural_id}-{n}" for n in range(episodes)],
        "members": [
            {
                "topic_id": topic,
                "is_anchor": anchor,
                "episode_ids": [f"item:{natural_id}-{n}" for n in range(carried)],
            }
            for topic, anchor, carried in members
        ],
    }


def _chosen(*storylines: dict[str, Any]) -> dict[str, str]:
    found = groupings_served._storylines_by_topic(list(storylines))
    return {topic: row["storyline_id"] for topic, row in found.items()}


def test_the_storyline_a_topic_anchors_wins() -> None:
    anchored = _storyline("thc:a", ("topic:t", True, 2))
    carried = _storyline("thc:b", ("topic:t", False, 9))
    assert _chosen(carried, anchored)["topic:t"] == "thc:a"
    assert _chosen(anchored, carried)["topic:t"] == "thc:a"


def test_else_the_one_where_most_of_its_episodes_carry_the_topic() -> None:
    # 3 of 4 episodes outweighs 5 of 10, though 5 is more episodes.
    share = _storyline("thc:a", ("topic:t", False, 3), episodes=4)
    count = _storyline("thc:b", ("topic:t", False, 5), episodes=10)
    assert _chosen(count, share)["topic:t"] == "thc:a"


def test_then_the_newer_last_activity_then_the_smaller_id() -> None:
    older = _storyline("thc:a", ("topic:t", False, 5), day=1)
    newer = _storyline("thc:b", ("topic:t", False, 5), day=9)
    assert _chosen(older, newer)["topic:t"] == "thc:b"
    first = _storyline("thc:a", ("topic:t", False, 5), day=9)
    second = _storyline("thc:b", ("topic:t", False, 5), day=9)
    assert _chosen(second, first)["topic:t"] == "thc:a"


def test_quiet_storylines_come_after_active_ones_in_the_same_order() -> None:
    quiet_anchor = _storyline("thc:a", ("topic:t", True, 9), state="quiet", day=9)
    active = _storyline("thc:b", ("topic:t", False, 1))
    assert _chosen(quiet_anchor, active)["topic:t"] == "thc:b"
    quiet_other = _storyline("thc:c", ("topic:u", False, 9), state="quiet")
    quiet_anchors_u = _storyline("thc:d", ("topic:u", True, 1), state="quiet")
    assert _chosen(quiet_other, quiet_anchors_u)["topic:u"] == "thc:d"


def test_the_row_names_the_chosen_storyline() -> None:
    one = _storyline("thc:a", ("topic:t", True, 2), ("topic:u", False, 1))
    found = groupings_served._storylines_by_topic([one])
    assert found["topic:t"] == {
        "storyline_id": "thc:a",
        "storyline_label": "THC:A",
        "storyline_size": 2,
    }
    assert set(found) == {"topic:t", "topic:u"}


@pytest.fixture
def served_clusters(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    def serve(*storylines: dict[str, Any]) -> None:
        perf_cache.clear()
        monkeypatch.setattr(groupings_served, "_clusters", lambda: ([], list(storylines)))

    yield serve
    perf_cache.clear()


def _siblings(topic_id: str) -> list[str]:
    return [s["id"] for s in groupings_served.storyline_siblings_by_topic(Path("."), topic_id)]


def test_a_topics_siblings_come_from_the_storyline_the_map_picks(
    served_clusters: Callable[..., None],
) -> None:
    # thc:a holds topic:t first in file order; topic:t anchors thc:b, so the map picks thc:b.
    first = _storyline("thc:a", ("topic:t", False, 9), ("topic:x", True, 9))
    anchored = _storyline("thc:b", ("topic:t", True, 1), ("topic:y", False, 1))
    served_clusters(first, anchored)
    assert groupings_served.storyline_map_by_topic(Path("."))["topic:t"]["storyline_id"] == "thc:b"
    assert _siblings("topic:t") == ["topic:y"]
    assert _siblings(" topic:t ") == ["topic:y"]


def test_with_no_shared_topic_the_siblings_are_as_before(
    served_clusters: Callable[..., None],
) -> None:
    one = _storyline("thc:a", ("topic:t", True, 2), ("topic:u", False, 1))
    other = _storyline("thc:b", ("topic:v", True, 2), ("topic:w", False, 1))
    served_clusters(one, other)
    assert _siblings("topic:t") == ["topic:u"]
    assert _siblings("topic:w") == ["topic:v"]
    assert _siblings("topic:nowhere") == []
