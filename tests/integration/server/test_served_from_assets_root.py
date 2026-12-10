"""Served from rows with the corpus dir empty: the art comes from the assets root (plan row 14).

The app-validation corpus is imported into the test database (``tests._corpus_rows``), its art
registered as ``corpus.assets`` rows. With ``PODCAST_ASSETS_ROOT`` set and the art copied there,
an episode's art URL is served against a corpus directory that does not exist."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.db.settings import ENV_ASSETS_ROOT, ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.server import catalog_cache  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.artwork import ensure_thumbnail, safe_artwork_target  # noqa: E402
from tests.integration.conftest import APP_VALIDATION_CORPUS  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]

PREFIX = ".podcast_scraper/corpus-art/"


def test_an_episodes_art_is_served_from_the_assets_root_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    ref = next(
        r.episode_image_local_relpath or r.feed_image_local_relpath
        for r in rows
        if r.episode_image_local_relpath or r.feed_image_local_relpath
    )
    assert ref and ref.startswith(PREFIX)
    assets = tmp_path / "assets"
    stored = assets / "corpus-art" / ref[len(PREFIX) :]
    stored.parent.mkdir(parents=True)
    shutil.copyfile(APP_VALIDATION_CORPUS / ref, stored)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_ASSETS_ROOT, str(assets))
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False))
        binary = client.get("/api/corpus/binary", params={"relpath": ref, "path": str(missing)})
    assert binary.status_code == 200, binary.text
    assert binary.content == stored.read_bytes()
    # Player's /api/app/artwork resolves the ref through these two (server.artwork).
    target = safe_artwork_target(missing, ref)
    assert target is not None and Path(target) == stored.resolve()
    thumb, _media_type = ensure_thumbnail(missing, target)
    assert Path(thumb).is_file() and Path(thumb).is_relative_to(assets.resolve())
    assert not missing.exists()
