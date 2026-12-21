"""Served from rows: the share cards' KG reads (an episode's roster, a show's host and topics)
answer from the KG rebuilt from rows, with the corpus directory absent, as from the files."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.og import build as og_build
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _cards(root: Path) -> tuple:
    rows = catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    rosters = [og_build._episode_roster(root, r) for r in rows]
    feeds = sorted({r.feed_id for r in rows})
    return rosters, [og_build._show_signals(root, f, rows) for f in feeds]


def test_every_roster_and_show_signal_is_the_same_from_rows_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _cards(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _cards(missing)
    assert not missing.exists()
    rosters, shows = files
    assert len(rosters) == 55 and sum(bool(h or g or t) for h, g, t in rosters) == 55
    assert sum(bool(h or t) for h, t in shows) == len(shows)
    assert rows == files
