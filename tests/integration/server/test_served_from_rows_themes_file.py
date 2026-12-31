"""Served from rows with the corpus directory absent, ``search/topic_clusters.json`` (the theme file
Common's trending, topic-cluster and momentum readers load through ``corpus_access``) is built from
the published themes (``cluster_builds`` / ``clusters``), not read from a file. Row 19, plan
2026-11-30: Player's file-read probe found it read on 9002dccb."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.corpus_access import (
    cached_json_artifact,
    load_json_artifact,
)
from tests.integration.conftest import APP_VALIDATION_CORPUS, APP_VALIDATION_ONE_EPISODE_THEMES

pytestmark = [pytest.mark.integration, pytest.mark.app]

THEMES = "search/topic_clusters.json"
_WITHHELD = "item:news_article:2043d8230c86beddfb95"


def test_the_theme_file_from_rows_is_the_file_with_the_corpus_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    on_disk = json.loads((APP_VALIDATION_CORPUS / THEMES).read_text(encoding="utf-8"))
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        served = load_json_artifact(missing, THEMES)
        cached = cached_json_artifact(missing, THEMES)
    assert not missing.exists()
    assert served is not None and cached == served
    # The file's scalars (model, threshold, cluster_count, ...) and its clusters, in order.
    assert {k: v for k, v in served.items() if k != "clusters"} == {
        k: v for k, v in on_disk.items() if k != "clusters"
    }
    # Plan row 30 P1: a theme reaching at most one served episode and no served news is hidden.
    # A member's lists name no item that is not served (corpus_0050): the file lists the fixture's
    # withheld article, which the rows do not.
    assert served["clusters"] == [
        {
            **c,
            "members": [
                {**m, "news_item_ids": [i for i in m["news_item_ids"] if i != _WITHHELD]}
                for m in c["members"]
            ],
        }
        for c in on_disk["clusters"]
        if c["graph_compound_parent_id"] not in APP_VALIDATION_ONE_EPISODE_THEMES
    ]
