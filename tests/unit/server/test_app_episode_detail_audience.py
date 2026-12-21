"""Show and episode answers carry their audience as the episode card does (RFC-138 §6.1: for
admins only). The episode page (Player's ask G6, 2026-12-12), the episode recap and the library's
items (Player's ask, 2026-12-13): Player sets each with ``audience_for(viewer, ...)``, so a
listener's answer has none. A person card's shows are set here (``relational_view``)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from podcast_scraper.server.audience_filter import AUDIENCE_FIELD_DESCRIPTION
from podcast_scraper.server.schemas import (
    AppEpisodeDetail,
    AppEpisodeRecap,
    AppEpisodeSummary,
    AppPersonShow,
    LibraryItem,
)


@pytest.mark.parametrize("model", [AppEpisodeDetail, AppEpisodeRecap, AppPersonShow, LibraryItem])
def test_the_answer_carries_audience_as_the_episode_card_does(model: type[BaseModel]) -> None:
    field = model.model_fields.get("audience")

    assert field is not None, f"{model.__name__} has no audience field"
    assert field.annotation == AppEpisodeSummary.model_fields["audience"].annotation
    assert field.default is None
    assert field.description == AUDIENCE_FIELD_DESCRIPTION
