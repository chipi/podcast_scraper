"""The label maps' cache token (``relational_view._artifact_mtime``): served from rows it is the
catalog token, so a re-cluster (a groupings publish bumps ``corpus_revision``) refreshes them."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.server import catalog_cache, relational_view


def test_served_from_rows_the_token_is_the_catalog_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("podcast_scraper.db.settings.corpus_served_from_rows", lambda: True)
    tokens = iter([11.0, 12.0])
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: next(tokens))
    assert relational_view._artifact_mtime(tmp_path, "search/topic_clusters.json") == 11.0
    assert relational_view._artifact_mtime(tmp_path, "search/topic_clusters.json") == 12.0


def test_on_files_the_token_is_the_files_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("podcast_scraper.db.settings.corpus_served_from_rows", lambda: False)
    (tmp_path / "search").mkdir()
    f = tmp_path / "search" / "topic_clusters.json"
    f.write_text("{}", encoding="utf-8")
    assert relational_view._artifact_mtime(tmp_path, "search/topic_clusters.json") == (
        f.stat().st_mtime
    )
    assert relational_view._artifact_mtime(tmp_path, "search/absent.json") == 0.0
