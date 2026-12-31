"""Which mode built the published storylines (CRFC-009, batch 5): the storyline document's
``proposals_from`` as the import keeps it in ``cluster_builds.stats``, ``topics`` when unset."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from podcast_scraper.search import groupings_served
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.server.test_episode_storyline_cards import (  # noqa: F401
    _EPISODE_STORYLINES,
    _groupings_installed,
    build,
)


@pytest.mark.parametrize(
    ("proposals_from", "mode"),
    [(None, "topics"), ("topics", "topics"), ("themes", "themes"), ("episodes", "episodes")],
    ids=["unset", "topics", "themes", "episodes"],
)
def test_the_storyline_mode_is_the_published_builds(
    build: Callable[..., Path], proposals_from: str | None, mode: str  # noqa: F811
) -> None:
    root = build(proposals_from, _EPISODE_STORYLINES)
    assert groupings_served.storyline_mode(root) == mode


def test_the_storyline_mode_is_topics_without_a_storyline_document(
    build: Callable[..., Path],  # noqa: F811
) -> None:
    assert groupings_served.storyline_mode(build()) == "topics"
