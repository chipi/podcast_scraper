"""Served from rows: the remaining per-episode readers read no file.

The app-validation corpus is imported into the test database (``tests._corpus_rows``); with
``PODCAST_CORPUS_SERVED_FROM_ROWS`` on, each reader is answered against a corpus directory that does
not exist, with the file readers patched to raise, and compared with the files' answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import app_moments, catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.fixture()
def missing(tmp_path: Path) -> Path:
    return tmp_path / "no-corpus-here"


def _no_file(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a file was read with the corpus served from rows")


def test_every_episodes_moments_flag_from_rows_is_the_files(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = {
        r.metadata_relative_path: app_moments.episode_has_moments(APP_VALIDATION_CORPUS, r)
        for r in rows
    }
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(app_moments, "load_json_artifact", _no_file)
    with corpus_rows_settled():
        from_rows = {
            r.metadata_relative_path: app_moments.episode_has_moments(missing, r)
            for r in catalog_cache.cached_catalog(missing)
        }
    assert from_rows == files
    assert not missing.exists()


def test_the_moments_flag_from_rows_is_the_rows_flag_and_reads_no_file(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixture has no episode with a timed quote (all 55 answer False), so the parity above
    cannot tell a flag read from the row from a constant: the answer follows the row's flag both
    ways."""
    from dataclasses import replace

    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(app_moments, "load_json_artifact", _no_file)
    with corpus_rows_settled():
        row = next(r for r in catalog_cache.cached_catalog(missing) if r.has_gi)
    assert app_moments.episode_has_moments(missing, replace(row, has_moments=True)) is True
    assert app_moments.episode_has_moments(missing, replace(row, has_moments=False)) is False
