"""Served from rows, an episode's metadata ``content`` block (what Player's detail, segments,
audio-source and audio-reference routes read through ``corpus_catalog._load_metadata_doc``) is its
item row's: no metadata file is read, and it names what the file names (row 19, plan 2026-11-30:
Player's file-read probe found those four routes reading it on 9002dccb)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import app_episode_search, catalog_cache, content_source, corpus_catalog
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

KEYS = ("media_url", "media_type", "media_id", "transcript_file_path")


def _no_file(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a metadata file was read with the corpus served from rows")


def test_the_content_block_from_rows_is_the_files_with_the_corpus_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    # What each metadata file's ``content`` block holds: the oracle the rows are compared with.
    files = {}
    for r in rows:
        doc = corpus_catalog._load_metadata_doc(APP_VALIDATION_CORPUS / r.metadata_relative_path)
        content = doc.get("content") if isinstance(doc, dict) else None
        files[r.metadata_relative_path] = {
            k: v for k, v in (content if isinstance(content, dict) else {}).items() if k in KEYS
        }
    assert any(files.values()) and any("transcript_file_path" in b for b in files.values())
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    for module in (corpus_catalog, app_episode_search):
        monkeypatch.setattr(module, "_load_metadata_doc", _no_file)
    with corpus_rows_settled():
        served = catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
        assert len(served) == len(rows)
        for r in served:
            assert (
                content_source.episode_content_block(missing, r) == files[r.metadata_relative_path]
            )
            assert app_episode_search.episode_segments_relpath(missing, r) is None
    assert not missing.exists()


def test_the_detail_s_audio_from_rows_is_the_enclosure_and_no_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio's transcript dialog plays what the detail names (batch 3): from rows the item's
    enclosure, as the files name it, and no local file (rows keep no media path)."""
    from podcast_scraper.server.routes.corpus_library import episode_audio
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    enclosures = {
        r.metadata_relative_path: content_source.episode_content_block(
            APP_VALIDATION_CORPUS, r
        ).get("media_url")
        for r in rows
    }
    assert any(enclosures.values())
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN):
            assert episode_audio(missing, r) == (enclosures[r.metadata_relative_path], None)
