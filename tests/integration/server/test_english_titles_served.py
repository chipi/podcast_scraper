"""A non-English episode's English title on every surface, its source title beside it (#2776): the
app is English, the transcript the only place a listener chooses a language (the operator,
2026-12-10). The committed corpus's Spanish and Italian shows carry ``title_en`` in their
``.translation.json``."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

pytestmark = [pytest.mark.integration]

_FIXTURE = Path("tests/fixtures/app-validation-corpus/v3")


def _row(relpath_end: str):
    from podcast_scraper.server.catalog_cache import cached_catalog

    if not _FIXTURE.is_dir():
        pytest.skip(f"fixture corpus missing: {_FIXTURE}")
    rows = [
        r
        for r in cached_catalog(_FIXTURE.resolve(), viewer=Viewer.ADMIN)
        if r.metadata_relative_path.endswith(relpath_end)
    ]
    assert len(rows) == 1, relpath_end
    return rows[0]


def test_a_spanish_episode_is_served_under_its_english_title() -> None:
    row = _row("p10_e01.metadata.json")
    assert row.episode_title == "Building Trails That Last"
    assert row.episode_language == "es"


def test_an_english_episode_keeps_its_title() -> None:
    row = _row("p01_e01.metadata.json")
    assert row.episode_title and row.episode_language == "en"
