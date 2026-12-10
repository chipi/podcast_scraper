"""Served from rows with the corpus directory absent, the digest's and library's topic pills and the
library's "clustered episodes only" filter are ``intents.item_topic_pills``' rule (operator,
2026-11-30: an episode's topics have one answer, and the bridge is not imported;
docs/wip/topic-pills-decision-20261130.md). The rule's own parts are tested in
``tests/unit/podcast_scraper/db/test_db_topic_pills.py``; here the readers serve it.

No groupings extension is stood in for: the published build is the fact, so the pills are
clustered from rows whether an extension is installed or not (database, 2026-11-30).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from podcast_scraper.server.cil_digest_topics import (
    cil_digest_topics_for_rows,
    load_topic_cluster_index,
    row_matches_library_topic_cluster_filter,
)
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _rule() -> tuple[Dict[int, List[Dict[str, Any]]], set[int]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    item_ids = [
        r.item_id for r in catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    ]
    with read_connection(corpus_ro_engine()) as conn:
        return (
            intents.item_topic_pills(conn, [i for i in item_ids if i is not None]),
            intents.items_with_cluster_topic(conn, viewer=Viewer.ADMIN),
        )


def test_every_rows_pills_and_library_filter_are_the_rule_with_no_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(groupings, "available", lambda: False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    pills, clustered = _rule()
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
        index = load_topic_cluster_index(missing)
        served = cil_digest_topics_for_rows(missing, rows, index)
        matched = {
            r.item_id
            for r in rows
            if row_matches_library_topic_cluster_filter(missing, r, index, viewer=Viewer.ADMIN)
        }
    assert not missing.exists()
    assert len(rows) == 55
    assert sum(1 for p in served if p) > 40
    assert any(any(p.in_topic_cluster for p in row_pills) for row_pills in served)
    assert matched and matched == clustered & {r.item_id for r in rows}
    assert {
        r.item_id: [p.model_dump() for p in row_pills]
        for r, row_pills in zip(rows, served)
        if row_pills
    } == pills


def test_the_library_routes_pills_and_filter_are_the_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    pills, clustered = _rule()
    by_path = {
        r.metadata_relative_path: r.item_id
        for r in catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
        if r.item_id is not None
    }
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False))
        listed = client.get(
            "/api/corpus/episodes",
            params={"path": str(missing), "with_cil_topics": "true", "limit": 200},
        )
        only = client.get(
            "/api/corpus/episodes",
            params={"path": str(missing), "topic_cluster_only": "true", "limit": 200},
        )
    assert listed.status_code == 200, listed.text
    assert only.status_code == 200, only.text
    items = listed.json()["items"]
    assert len(items) == 55
    for item in items:
        assert item["cil_digest_topics"] == pills.get(by_path[item["metadata_relative_path"]], [])
    assert {by_path[i["metadata_relative_path"]] for i in only.json()["items"]} == clustered & set(
        by_path.values()
    )
    assert not missing.exists()
