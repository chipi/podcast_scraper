"""The episode page's answer carries an episode's audience as the episode card does (RFC-138 §6.1:
show and episode answers carry audience for admins only; Player's ask G6, 2026-12-12). Player sets
it with ``audience_for(viewer, row.audience)``, so a listener's answer has none."""

from __future__ import annotations

from podcast_scraper.server.audience_filter import AUDIENCE_FIELD_DESCRIPTION
from podcast_scraper.server.schemas import AppEpisodeDetail, AppEpisodeSummary


def test_the_episode_detail_carries_audience_as_the_episode_card_does() -> None:
    field = AppEpisodeDetail.model_fields.get("audience")

    assert field is not None, "AppEpisodeDetail has no audience field"
    assert field.annotation == AppEpisodeSummary.model_fields["audience"].annotation
    assert field.default is None
    assert field.description == AUDIENCE_FIELD_DESCRIPTION
