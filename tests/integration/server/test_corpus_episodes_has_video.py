"""GET /api/corpus/episodes carries ``has_video`` and filters on it (plan row 26)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.integration]


def _write(root: Path, stem: str, published: str, media_type: str) -> None:
    meta = root / "metadata"
    meta.mkdir(exist_ok=True)
    doc = {
        "feed": {"feed_id": "f", "title": "Show"},
        "episode": {"episode_id": stem, "title": stem, "published_date": published},
        "content": {"media_type": media_type},
    }
    (meta / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")


def test_the_episode_list_says_which_rows_have_video_and_filters_on_it(tmp_path: Path) -> None:
    _write(tmp_path, "film", "2026-09-17", "video/mp4")
    _write(tmp_path, "talk", "2026-09-16", "audio/mpeg")
    client = TestClient(create_app(tmp_path, static_dir=False))

    def listed(**params: object) -> tuple[list[tuple[str, bool]], int]:
        body = client.get("/api/corpus/episodes", params={"path": str(tmp_path), **params}).json()
        return [(i["episode_id"], i["has_video"]) for i in body["items"]], body["total"]

    assert listed() == ([("film", True), ("talk", False)], 2)
    assert listed(has_video="true", limit=1) == ([("film", True)], 1)
    assert listed(has_video="false") == ([("talk", False)], 1)


@pytest.mark.app
def test_on_rows_the_filter_holds_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows, with no corpus directory: the same split the files catalog makes."""
    from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
    from podcast_scraper.server import catalog_cache
    from tests._corpus_rows import corpus_rows_settled
    from tests.integration.conftest import APP_VALIDATION_CORPUS

    files = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    video = sorted(str(r.episode_id) for r in files if r.has_video)
    assert video and len(video) < len(files)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))

    def listed(has_video: str) -> tuple[list[str], int, set[bool]]:
        params = {"path": str(missing), "limit": 1000, "has_video": has_video}
        r = client.get("/api/corpus/episodes", params=params)
        assert r.status_code == 200, r.text
        items = r.json()["items"]
        return (
            sorted(i["episode_id"] for i in items),
            r.json()["total"],
            {i["has_video"] for i in items},
        )

    with corpus_rows_settled():
        assert listed("true") == (video, len(video), {True})
        audio = listed("false")
    assert (audio[1], audio[2]) == (len(files) - len(video), {False})
    assert not set(audio[0]) & set(video)
    assert not missing.exists()
