"""GET /api/corpus/media — episode audio under media/."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


def test_corpus_media_returns_audio(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True)
    target = media_dir / "ep.mp3"
    target.write_bytes(b"ID3test")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/media",
        params={"path": str(tmp_path), "relpath": "media/ep.mp3"},
    )
    assert r.status_code == 200
    assert r.content == b"ID3test"
    assert r.headers.get("accept-ranges") == "bytes"


def test_a_head_on_an_existing_file_answers_200_without_a_body(tmp_path: Path) -> None:
    """Studio's transcript dialog probes with HEAD before it shows the player (batch 3)."""
    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True)
    (media_dir / "ep.mp3").write_bytes(b"ID3test")

    client = TestClient(create_app(tmp_path, static_dir=False))
    r = client.head("/api/corpus/media", params={"path": str(tmp_path), "relpath": "media/ep.mp3"})
    assert r.status_code == 200
    assert r.content == b""
    assert r.headers.get("content-length") == "7"


def test_a_head_on_a_missing_file_answers_404(tmp_path: Path) -> None:
    (tmp_path / "media").mkdir()
    client = TestClient(create_app(tmp_path, static_dir=False))
    r = client.head("/api/corpus/media", params={"path": str(tmp_path), "relpath": "media/no.mp3"})
    assert r.status_code == 404


def test_corpus_media_resolves_real_extension_by_stem(tmp_path: Path) -> None:
    """A .mp3 request resolves the actually-persisted .m4a for the same stem (I1)."""
    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True)
    (media_dir / "ep.m4a").write_bytes(b"ftypM4A")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/media",
        params={"path": str(tmp_path), "relpath": "media/ep.mp3"},
    )
    assert r.status_code == 200
    assert r.content == b"ftypM4A"


def test_a_run_s_media_on_a_multi_feed_corpus_is_served(tmp_path: Path) -> None:
    """A multi-feed corpus keeps each run's audio at ``feeds/<feed>/run_<id>/media/``."""
    run_media = tmp_path / "feeds" / "rss_show" / "run_20261210-121902" / "media"
    run_media.mkdir(parents=True)
    (run_media / "ep.m4a").write_bytes(b"ftypM4A")

    client = TestClient(create_app(tmp_path, static_dir=False))
    rel = "feeds/rss_show/run_20261210-121902/media/ep.m4a"
    r = client.get("/api/corpus/media", params={"path": str(tmp_path), "relpath": rel})
    assert r.status_code == 200
    assert r.content == b"ftypM4A"


def test_an_audio_file_in_no_media_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "feeds" / "x").mkdir(parents=True)
    (tmp_path / "feeds" / "x" / "ep.mp3").write_bytes(b"ID3")
    client = TestClient(create_app(tmp_path, static_dir=False))
    r = client.get("/api/corpus/media", params={"path": str(tmp_path), "relpath": "feeds/x/ep.mp3"})
    assert r.status_code == 400


def test_corpus_media_rejects_non_media_prefix(tmp_path: Path) -> None:
    p = tmp_path / "secret.mp3"
    p.write_bytes(b"ID3")
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/media",
        params={"path": str(tmp_path), "relpath": "secret.mp3"},
    )
    assert r.status_code == 400


@pytest.mark.parametrize(
    "relpath",
    [
        "media/../secret.mp3",
        "media/../../etc/passwd.mp3",
        "/etc/passwd.mp3",
        "media/sub/../../secret.mp3",
    ],
)
def test_corpus_media_blocks_path_traversal(tmp_path: Path, relpath: str) -> None:
    """Traversal out of media/ is rejected before any file access (G3)."""
    (tmp_path / "media").mkdir(parents=True)
    (tmp_path / "secret.mp3").write_bytes(b"SECRET")
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/media",
        params={"path": str(tmp_path), "relpath": relpath},
    )
    assert r.status_code in (400, 404)
    assert r.content != b"SECRET"


def test_corpus_media_rejects_disallowed_suffix(tmp_path: Path) -> None:
    (tmp_path / "media").mkdir(parents=True)
    (tmp_path / "media" / "notes.txt").write_bytes(b"text")
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/media",
        params={"path": str(tmp_path), "relpath": "media/notes.txt"},
    )
    assert r.status_code == 400
