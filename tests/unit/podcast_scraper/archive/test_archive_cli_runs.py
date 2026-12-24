"""Item 76: ``archive backfill`` and ``archive pull`` read each episode from its latest run.

``_iter_corpus_episodes`` kept the lexically later path of a guid's runs; with a run id (a uuid on
prod) in the run dir name that is the greater uuid, not the later run. The episode's ``media_url``,
``transcript_source``, ``audio_relpath`` and title, so the pull destination and whether the episode
counts as transcript-only, now come from the run whose name holds the greatest timestamp token; a
guid whose runs cannot be ordered is counted as refused, never picked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from podcast_scraper.archive.cli_handlers import (
    _iter_corpus_episodes,
    parse_archive_argv,
    run_archive,
)

pytestmark = pytest.mark.unit

HI = "ffffffff-ffff-4fff-8fff-ffffffffffff"
LO = "00000000-0000-4000-8000-000000000000"


def _meta(
    corpus: Path,
    run: str,
    guid: str,
    content: Dict[str, Any],
    title: str,
    stamp: Optional[str] = None,
) -> None:
    d = corpus / "feeds" / "feedA" / run / "metadata"
    d.mkdir(parents=True, exist_ok=True)
    doc: Dict[str, Any] = {
        "feed": {"title": "Show A", "feed_id": "show-a"},
        "episode": {"guid": guid, "episode_id": guid, "title": title, "episode_number": 7},
        "content": content,
    }
    if stamp:
        doc["processing"] = {"processing_timestamp": stamp}
    (d / "0007 - Ep.metadata.json").write_text(json.dumps(doc), encoding="utf-8")


def _two_runs(corpus: Path) -> None:
    _meta(
        corpus,
        f"run_{HI}_20260101-000000",
        "g1",
        {"media_url": "https://x/old.mp3", "transcript_source": "direct_download"},
        "Old Title",
    )
    _meta(
        corpus,
        f"run_{LO}_20260301-000000_285e51f2",
        "g1",
        {
            "media_url": "https://x/new.m4a",
            "media_type": "audio/mp4",
            "transcript_source": "whisper_transcription",
            "audio_relpath": "media/0007 - Ep.m4a",
        },
        "New Title",
    )


def test_the_episode_comes_from_the_run_with_the_latest_timestamp_token(tmp_path: Path) -> None:
    _two_runs(tmp_path)
    (ep,) = _iter_corpus_episodes(str(tmp_path))
    assert ep["media_url"] == "https://x/new.m4a"
    assert ep["transcript_source"] == "whisper_transcription"
    assert ep["audio_relpath"] == "media/0007 - Ep.m4a"
    assert ep["title"] == "New Title"


def test_the_pull_destination_comes_from_the_latest_run(tmp_path: Path, capsys) -> None:
    _two_runs(tmp_path)
    args = parse_archive_argv(
        ["pull", "--corpus", str(tmp_path), "--dest", str(tmp_path / "out"), "--dry-run"]
    )
    assert run_archive(args) == 0
    out = capsys.readouterr().out
    assert "0007 - New Title.m4a" in out and "Old Title" not in out


def test_a_guid_whose_runs_cannot_be_ordered_is_refused_not_picked(tmp_path: Path) -> None:
    _meta(tmp_path, f"run_{LO}_20260101-000000", "g2", {"media_url": "https://x/a.mp3"}, "A")
    _meta(tmp_path, "run_append_285e51f2", "g2", {"media_url": "https://x/b.mp3"}, "B")
    refused: list = []
    assert _iter_corpus_episodes(str(tmp_path), refused) == []
    assert [g for g, _why in refused] == ["g2"] and "no timestamp" in refused[0][1]


def test_backfill_and_pull_count_the_refusals(tmp_path: Path, capsys) -> None:
    _two_runs(tmp_path)
    _meta(tmp_path, f"run_{LO}_20260101-000000", "g2", {"media_url": "https://x/a.mp3"}, "A")
    _meta(tmp_path, "run_append_285e51f2", "g2", {"media_url": "https://x/b.mp3"}, "B")
    archive = tmp_path / "archive"
    archive.mkdir()
    back = parse_archive_argv(
        ["backfill", "--corpus", str(tmp_path), "--local-root", str(archive), "--dry-run"]
    )
    assert run_archive(back) == 0
    assert "1 episode(s) refused" in capsys.readouterr().out
    pull = parse_archive_argv(
        ["pull", "--corpus", str(tmp_path), "--dest", str(tmp_path / "out"), "--dry-run"]
    )
    assert run_archive(pull) == 1
    assert "1 episode(s) refused" in capsys.readouterr().out


def test_a_forced_backfill_over_existing_keys_warns_once_and_uploads_nothing(
    tmp_path: Path, capsys, caplog: pytest.LogCaptureFixture
) -> None:
    from podcast_scraper.utils.audio_cache import rel_key_for_guid

    _two_runs(tmp_path)
    archive = tmp_path / "archive"
    key = rel_key_for_guid("g1", ".mp3")
    assert key is not None
    held = archive / key
    held.parent.mkdir(parents=True)
    held.write_bytes(b"held-in-cold")
    args = parse_archive_argv(
        ["backfill", "--corpus", str(tmp_path), "--local-root", str(archive), "--force"]
    )
    with caplog.at_level("WARNING"):
        assert run_archive(args) == 0
    assert "1 already present" in capsys.readouterr().out
    warnings = [
        r for r in caplog.records if r.levelname == "WARNING" and "--force" in r.getMessage()
    ]
    assert len(warnings) == 1 and "archive replace" in warnings[0].getMessage()
    assert held.read_bytes() == b"held-in-cold"
    assert [p for p in archive.rglob("*") if p.is_file()] == [held]
    assert not (tmp_path / ".podcast_scraper" / "audio-archive-provenance.jsonl").exists()
