"""GET /api/corpus/text-file — transcript-oriented files under corpus root."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app
from tests._corpus_rows import write_episode

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


def test_corpus_text_file_returns_plain_text(tmp_path: Path) -> None:
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/notes", feed_id="show", episode_id="e1")
    (tmp_path / run / "transcripts").mkdir(parents=True)
    (tmp_path / run / "transcripts" / "notes.txt").write_text("hello transcript", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/notes.txt"},
    )
    assert r.status_code == 200
    assert r.text == "hello transcript"
    assert "text/plain" in r.headers.get("content-type", "")


def test_corpus_text_file_rejects_bad_suffix(tmp_path: Path) -> None:
    p = tmp_path / "secret.exe"
    p.write_bytes(b"MZ")
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": "secret.exe"},
    )
    assert r.status_code == 404
    assert "MZ" not in r.text


def test_corpus_text_file_returns_json(tmp_path: Path) -> None:
    """An episode's segments are served as JSON, from the rows the import cut them into."""
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/ep", feed_id="show", episode_id="e1")
    sub = tmp_path / run / "transcripts"
    sub.mkdir(parents=True)
    (sub / "ep.txt").write_text("hello world", encoding="utf-8")
    (sub / "ep.segments.json").write_text(
        '[{"start": 0.0, "end": 1.5, "text": "hello world"}]', encoding="utf-8"
    )
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/ep.segments.json"},
    )
    assert r.status_code == 200
    assert [(s["start"], s["end"], s["text"]) for s in r.json()] == [(0.0, 1.5, "hello world")]
    assert "application/json" in r.headers.get("content-type", "")


def test_corpus_text_file_never_serves_the_speakers_diagnostics(tmp_path: Path) -> None:
    """The sidecar holds per-voice embeddings (voiceprints); it is a .json but never served."""
    p = tmp_path / "01 - ep.speakers.diagnostics.json"
    p.write_text('{"voice_embeddings": {"by_voice": {"SPEAKER_00": [0.1]}}}', encoding="utf-8")
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    for relpath in ("01 - ep.speakers.diagnostics.json", "01 - ep.Speakers.Diagnostics.JSON"):
        r = client.get("/api/corpus/text-file", params={"path": str(tmp_path), "relpath": relpath})
        assert r.status_code == 404, relpath
        assert "0.1" not in r.text


def test_corpus_text_file_blocks_traversal(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("outside secret", encoding="utf-8")
    app = create_app(root, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(root), "relpath": "../outside.txt"},
    )
    assert r.status_code == 404
    assert "outside secret" not in r.text


def test_corpus_text_file_missing_404(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": "missing.txt"},
    )
    assert r.status_code == 404


def test_corpus_text_file_serves_cleaned_when_raw_txt_missing(tmp_path: Path) -> None:
    """GI/metadata often reference raw Whisper ``.txt`` while only ``.cleaned.txt`` exists on disk."""
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/ep", feed_id="show", episode_id="e1")
    sub = tmp_path / run / "transcripts"
    sub.mkdir(parents=True)
    (sub / "ep.cleaned.txt").write_text("cleaned only", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/ep.txt"},
    )
    assert r.status_code == 200
    assert r.text == "cleaned only"


def test_corpus_text_file_serves_raw_when_cleaned_path_requested_but_missing(
    tmp_path: Path,
) -> None:
    """Some pipelines store only ``*.txt`` while metadata references ``*.cleaned.txt``."""
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/ep", feed_id="show", episode_id="e1")
    sub = tmp_path / run / "transcripts"
    sub.mkdir(parents=True)
    (sub / "ep.txt").write_text("raw only", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/ep.cleaned.txt"},
    )
    assert r.status_code == 200
    assert r.text == "raw only"


def test_corpus_text_file_serves_adfree_base_when_present(tmp_path: Path) -> None:
    """#974: GI transcript_ref points at the ad-free base; serve it directly."""
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/ep", feed_id="show", episode_id="e1")
    sub = tmp_path / run / "transcripts"
    sub.mkdir(parents=True)
    (sub / "ep.adfree.txt").write_text("ad free base", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/ep.adfree.txt"},
    )
    assert r.status_code == 200
    assert r.text == "ad free base"


def test_corpus_text_file_serves_raw_when_adfree_requested_but_missing(tmp_path: Path) -> None:
    """#974: a `.adfree.txt` reference on a pre-#974 corpus degrades to the raw `.txt`."""
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/ep", feed_id="show", episode_id="e1")
    sub = tmp_path / run / "transcripts"
    sub.mkdir(parents=True)
    (sub / "ep.txt").write_text("raw only", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/ep.adfree.txt"},
    )
    assert r.status_code == 200
    assert r.text == "raw only"


def test_corpus_text_file_prefers_raw_txt_when_both_exist(tmp_path: Path) -> None:
    run = "feeds/show/run_1"
    write_episode(tmp_path, f"{run}/metadata/ep", feed_id="show", episode_id="e1")
    sub = tmp_path / run / "transcripts"
    sub.mkdir(parents=True)
    (sub / "ep.txt").write_text("raw", encoding="utf-8")
    (sub / "ep.cleaned.txt").write_text("cleaned", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/text-file",
        params={"path": str(tmp_path), "relpath": f"{run}/transcripts/ep.txt"},
    )
    assert r.status_code == 200
    assert r.text == "raw"
