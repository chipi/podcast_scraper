"""A storyline's share card renders from its own ``thc:`` id (CRFC-009, batch 5: Player links and
shares a storyline by that id) in every build mode, including an episodes build's storyline that
no topic maps to and that has no anchor. A share made before, by a topic id, renders as before."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from podcast_scraper.server.og.build import build_og_model
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.server.test_episode_storyline_cards import (  # noqa: F401
    _EPISODE_STORYLINES,
    _groupings_installed,
    build,
)


def _og(root: Path, ident: str) -> Any:
    return build_og_model(root, "storyline", ident, with_art=False)


def _shown(model: Any) -> tuple[str, str, str | None, str | None]:
    return model.kicker, model.title, model.blurb, model.stats


def test_an_episode_storyline_no_topic_maps_to_renders_by_its_id(
    build: Callable[..., Path],  # noqa: F811
) -> None:
    root = build("episodes", _EPISODE_STORYLINES)
    assert _shown(_og(root, "thc:strike")) == ("Storyline", "strike", "AI", "1 topic · 1 episode")


def test_an_episode_storyline_renders_its_own_members_and_episodes(
    build: Callable[..., Path],  # noqa: F811
) -> None:
    root = build("episodes", _EPISODE_STORYLINES)
    assert _shown(_og(root, "thc:recall")) == (
        "Storyline",
        "recall",
        "AI · ML",
        "2 topics · 1 episode",
    )


def test_a_topics_builds_storyline_renders_by_its_id(
    build: Callable[..., Path],  # noqa: F811
) -> None:
    root = build(None, _EPISODE_STORYLINES)
    assert _shown(_og(root, "thc:recall")) == (
        "Storyline",
        "recall",
        "AI · ML",
        "2 topics · 2 episodes",
    )
    assert _og(root, "thc:strike") is None


def test_a_share_by_topic_id_renders_as_before(build: Callable[..., Path]) -> None:  # noqa: F811
    root = build(None, _EPISODE_STORYLINES)
    assert _shown(_og(root, "topic:ai")) == (
        "Storyline",
        "recall",
        "AI · ML",
        "2 topics · 2 episodes",
    )
