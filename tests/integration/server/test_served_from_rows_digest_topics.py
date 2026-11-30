"""Served from rows with the corpus directory absent, the digest's and library's topic pills read the
same themes index and bridge topics as from the files (``server.cil_digest_topics``; database,
2026-11-30).

The themes are read through the groupings extension, which a PYTHONPATH-only Common does not
install, so both paths would give an empty index and compare nothing: the extension's
``available`` and ``load_theme_payload`` are stood in for, the latter with the fixture's own themes
file, which the corpus import wrote the theme rows from.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.search import groupings
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.cil_digest_topics import load_topic_cluster_index, TopicClusterIndex
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

THEMES = APP_VALIDATION_CORPUS / "search" / "topic_clusters.json"


def _by_theme(index: TopicClusterIndex) -> List[Tuple[str, Any]]:
    """The index's themes in order, each with its members as a set: within a theme the members'
    order changes no answer (``cluster_for_topic`` takes a topic's first theme)."""
    out: Dict[str, set] = {}
    for topic, theme, episodes in index.rows:
        out.setdefault(theme, set()).add((topic, episodes))
    return list(out.items())


def test_the_themes_index_from_rows_is_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    doc = json.loads(THEMES.read_text(encoding="utf-8"))
    monkeypatch.setattr(groupings, "available", lambda: True)
    monkeypatch.setattr(groupings, "load_theme_payload", lambda _root: doc)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = load_topic_cluster_index(APP_VALIDATION_CORPUS)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = load_topic_cluster_index(missing)
    assert not missing.exists()
    assert len(files.rows) > 100
    assert any(episodes for _t, _c, episodes in files.rows)
    assert _by_theme(rows) == _by_theme(files)


def test_no_groupings_extension_is_an_empty_index_from_rows_as_from_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(groupings, "available", lambda: False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        assert load_topic_cluster_index(tmp_path / "no-corpus-here").rows == ()


def test_every_rows_pills_and_library_filter_from_rows_are_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bridge is each episode's ``bridge`` sidecar, stored whole by the import (database's
    decision (a), 2026-11-30): every row's capped pills and the library's topic_cluster_only
    answer are the files'."""
    from podcast_scraper.server.cil_digest_topics import (
        build_cil_digest_topics_for_row,
        row_matches_library_topic_cluster_filter,
    )
    from tests._corpus_rows import corpus_rows_settled

    doc = json.loads(THEMES.read_text(encoding="utf-8"))
    monkeypatch.setattr(groupings, "available", lambda: True)
    monkeypatch.setattr(groupings, "load_theme_payload", lambda _root: doc)

    def served(root: Path) -> Dict[str, Any]:
        index = load_topic_cluster_index(root)
        return {
            r.metadata_relative_path: (
                [p.model_dump() for p in build_cil_digest_topics_for_row(root, r, index)],
                row_matches_library_topic_cluster_filter(root, r, index),
            )
            for r in catalog_cache.cached_catalog(root)
        }

    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = served(APP_VALIDATION_CORPUS)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = served(missing)
    assert not missing.exists()
    assert len(files) == 55
    assert sum(1 for pills, _ in files.values() if pills) > 40
    assert any(any(p["in_topic_cluster"] for p in pills) for pills, _ in files.values())
    assert any(matched for _, matched in files.values())
    assert rows == files
