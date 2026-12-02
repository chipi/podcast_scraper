"""GET /api/corpus/episodes carries ``has_video`` and filters on it (plan row 26)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
