"""The hit-timing transcript read straight from the rows' entries is the one the contract segments
gave, for every episode of the fixture corpus, its served timeline and its ad-free one."""

from __future__ import annotations

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import app_episode_search as search
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.segments_view import to_contract_segments
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def test_every_episodes_timed_transcript_is_the_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    compared = 0
    for row in cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN):
        if row.item_id is None:
            continue
        timeline = search._rows_timeline(row)
        for entries in (timeline.entries, timeline.adfree):
            if entries is None:
                continue
            want = search._segments_from(to_contract_segments(entries))
            assert search._segments_of(entries) == want, row.episode_id
            compared += bool(want)
    assert compared >= 3, "too few timed transcripts in the fixture to prove anything"
