"""Served from rows with the corpus directory absent, search's GI map is every served item with
GI, built from rows when it is asked for (``search.episode_gi.RowsEpisodeGi``), and the transcript
lift gets no GI files (it reads files itself until plan rows 19 and 13). What the filters, scopes,
visibility and supporting quotes read from it is tested over insight rows in
``tests/unit/podcast_scraper/search/test_episode_gi_rows.py``: this harness imports no GI rows
(the GI import is Common's)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search
from podcast_scraper.search.episode_gi import episode_gi, file_gi_paths, RowsEpisodeGi
from podcast_scraper.server import catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def test_the_gi_map_from_rows_is_every_served_item_with_gi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    # The episodes the fixture's GI files name, read here as the files' map once gave them.
    files = {
        json.loads(p.read_text(encoding="utf-8"))["episode_id"]
        for p in APP_VALIDATION_CORPUS.rglob("*.gi.json")
    }
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = corpus_search.cached_episode_gi_paths(missing, viewer=Viewer.ADMIN)
        assert isinstance(rows, RowsEpisodeGi)
        assert corpus_search.cached_episode_gi_paths(missing, viewer=Viewer.ADMIN) is rows
        assert files and set(rows) == set(files)
        assert file_gi_paths(rows) == {}
        episode = sorted(rows)[0]
        built = episode_gi(rows, episode)
        assert built is not None and built["episode_id"] == episode
        assert [n["type"] for n in built["nodes"]][0] == "Episode"
        assert episode_gi(rows, "no-such-episode") is None
    assert not missing.exists()
