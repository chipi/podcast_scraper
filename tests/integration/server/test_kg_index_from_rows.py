"""Served from rows, the corpus KG index and the umbrella guard's topics read no KG file (Player G2).

The app-validation corpus is imported into the test database (``tests._corpus_rows``). The index
is built from the files, then from the rows against a corpus directory that does not exist, and
every map and episode entry is compared. The canonical-id map and the person display are Common's
hooks (``read_hooks``), which read the identity ledger; both builds are given none, so what is
compared is this module's own source of nodes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.identity.display import plain_display
from podcast_scraper.server import app_umbrellas, catalog_cache, feed_signals, kg_index
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _shape(index: kg_index.KgEntityIndex) -> dict[str, Any]:
    return {
        "episodes": [
            (e.row.metadata_relative_path, e.persons, e.topics, e.orgs) for e in index.episodes
        ],
        "person_to_eps": index.person_to_eps,
        "topic_to_eps": index.topic_to_eps,
        "org_to_eps": index.org_to_eps,
        "person_ref_by_norm": index.person_ref_by_norm,
        "topic_ref_by_norm": index.topic_ref_by_norm,
        "org_ref_by_norm": index.org_ref_by_norm,
    }


def _no_file(*_a: object, **_k: object) -> Any:
    raise AssertionError("served from rows, a KG file was read")


def test_the_kg_index_and_umbrella_topics_from_rows_equal_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    from_files = kg_index.build_kg_index(APP_VALIDATION_CORPUS)
    topics_from_files = app_umbrellas.corpus_episode_topics(APP_VALIDATION_CORPUS)

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(kg_index, "load_json_artifact", _no_file)
    monkeypatch.setattr(feed_signals, "_read_kg_artifact", _no_file)
    with corpus_rows_settled():
        from_rows = kg_index.build_kg_index(missing)
        topics_from_rows = app_umbrellas.corpus_episode_topics(missing)

    assert from_files.episodes and from_files.topic_to_eps and from_files.person_to_eps
    assert _shape(from_rows) == _shape(from_files)
    assert topics_from_rows == topics_from_files
    assert any(topics_from_files)
