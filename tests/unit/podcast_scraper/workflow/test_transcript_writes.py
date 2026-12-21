"""The transcript write helpers and their register (``workflow.transcript_writes``)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator, List

import pytest

from podcast_scraper.workflow import metadata_generation, transcript_writes

BASE = "0001 - An episode"


@pytest.fixture(autouse=True)
def _empty_register() -> Iterator[None]:
    transcript_writes._REGISTER.clear()
    yield
    transcript_writes._REGISTER.clear()


def _names(paths: List[Path]) -> List[str]:
    return [p.name for p in paths]


def test_a_write_records_the_file_and_a_sibling_episode_is_not_confused_with_it(
    tmp_path: Path,
) -> None:
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.txt", "one\n")
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.cleaned.txt", "two\n")
    transcript_writes.write_transcript_json(tmp_path / f"{BASE}.segments.json", [], indent=0)
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.es.txt", "tres\n")
    transcript_writes.write_transcript_text(tmp_path / f"{BASE} 2.txt", "another episode\n")
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.speakers.json", "not a variant\n")

    mine = transcript_writes.written_transcripts(tmp_path / f"{BASE}.txt")

    assert _names(mine) == [
        f"{BASE}.cleaned.txt",
        f"{BASE}.es.txt",
        f"{BASE}.segments.json",
        f"{BASE}.txt",
    ]
    assert (tmp_path / f"{BASE}.txt").read_text(encoding="utf-8") == "one\n"


def test_the_files_come_back_beside_the_transcript_path_as_given(tmp_path: Path) -> None:
    """The sync compares them with the paths it builds from ``output_dir`` unresolved."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "real").mkdir()
    transcript_writes.write_transcript_text(link / f"{BASE}.txt", "x")

    assert transcript_writes.written_transcripts(link / f"{BASE}.txt") == [link / f"{BASE}.txt"]
    assert transcript_writes.written_transcripts(tmp_path / "real" / f"{BASE}.vtt") == [
        tmp_path / "real" / f"{BASE}.txt"
    ]


def test_forget_clears_one_episode_and_leaves_another(tmp_path: Path) -> None:
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.txt", "a")
    transcript_writes.write_transcript_text(tmp_path / "0002 - Other.txt", "b")

    transcript_writes.forget(tmp_path / f"{BASE}.txt")

    assert transcript_writes.written_transcripts(tmp_path / f"{BASE}.txt") == []
    assert _names(transcript_writes.written_transcripts(tmp_path / "0002 - Other.txt")) == [
        "0002 - Other.txt"
    ]


def test_a_deleted_variant_is_dropped_from_the_register(tmp_path: Path) -> None:
    cleaned = tmp_path / f"{BASE}.cleaned.txt"
    transcript_writes.write_transcript_text(cleaned, "a")
    cleaned.unlink()

    transcript_writes.discard(cleaned)

    assert transcript_writes.written_transcripts(tmp_path / f"{BASE}.txt") == []
    assert transcript_writes._REGISTER == {}


def test_a_failed_write_records_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        transcript_writes.write_transcript_json(
            tmp_path / f"{BASE}.segments.json", [float("nan")], allow_nan=False
        )

    assert transcript_writes.written_transcripts(tmp_path / f"{BASE}.txt") == []


def test_a_replace_moves_the_mark_with_the_file(tmp_path: Path) -> None:
    """A staged file this run wrote marks the path it lands on; one it did not write unmarks it."""
    canon = tmp_path / f"{BASE}.txt"
    staged = tmp_path / f"{BASE}.txt.swap.tmp"
    transcript_writes.write_transcript_text(staged, "new")
    transcript_writes.replace_transcript(staged, canon)
    assert _names(transcript_writes.written_transcripts(canon)) == [f"{BASE}.txt"]

    older = tmp_path / "older.tmp"
    older.write_text("old", encoding="utf-8")
    transcript_writes.replace_transcript(older, canon)
    assert transcript_writes.written_transcripts(canon) == []


def test_a_rolled_back_swap_leaves_the_restored_path_unmarked(tmp_path: Path) -> None:
    """The swap moves an older canonical file aside and a staged render in; the rollback puts the
    older file back, and its path must not read as written by this run."""
    canon = tmp_path / f"{BASE}.txt"
    aside = tmp_path / f"{BASE}.es.txt"
    staged = tmp_path / f"{BASE}.txt.swap.tmp"
    canon.write_text("older, not this run's", encoding="utf-8")
    transcript_writes.write_transcript_text(staged, "render")
    transcript_writes.replace_transcript(canon, aside)
    transcript_writes.replace_transcript(staged, canon)
    assert _names(transcript_writes.written_transcripts(canon)) == [f"{BASE}.txt"]

    transcript_writes.restore_transcript(canon, staged)
    transcript_writes.restore_transcript(aside, canon)
    assert canon.read_text(encoding="utf-8") == "older, not this run's"
    assert transcript_writes.written_transcripts(canon) == []


def test_the_json_writer_writes_what_the_sites_wrote_before(tmp_path: Path) -> None:
    payload = [{"start": 0.0, "text": "café"}]
    plain = tmp_path / "a.segments.json"
    ascii_only = tmp_path / "b.segments.json"
    atomic = tmp_path / "sub" / "c.segments.json"

    transcript_writes.write_transcript_json(plain, payload, indent=0, allow_nan=False)
    transcript_writes.write_transcript_json(ascii_only, payload, ensure_ascii=False)
    transcript_writes.write_transcript_json(
        atomic, payload, indent=0, allow_nan=False, ensure_ascii=False, atomic=True
    )

    assert plain.read_text(encoding="utf-8") == json.dumps(payload, indent=0, allow_nan=False)
    assert ascii_only.read_text(encoding="utf-8") == json.dumps(payload, ensure_ascii=False)
    assert atomic.read_text(encoding="utf-8") == json.dumps(
        payload, indent=0, allow_nan=False, ensure_ascii=False
    )
    assert sorted(os.listdir(atomic.parent)) == ["c.segments.json"]


def test_the_sync_takes_the_recorded_files_with_the_runs_own_and_clears_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import corpus_writer

    seen: List[List[Path]] = []

    def fake_sync(metadata: Any, transcript: Any, *, change_kind: str, written: Any) -> str:
        seen.append(list(written))
        return "written"

    monkeypatch.setattr(corpus_writer, "sync_episode", fake_sync)
    gi = tmp_path / "x.gi.json"
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.cleaned.txt", "a")

    outcome = metadata_generation._sync_corpus_rows(
        str(tmp_path / "m.metadata.json"), str(tmp_path), f"{BASE}.txt", written=[gi]
    )

    assert outcome == "written"
    assert seen == [[gi, tmp_path / f"{BASE}.cleaned.txt"]]
    assert transcript_writes.written_transcripts(tmp_path / f"{BASE}.txt") == []


def test_a_sync_that_raises_still_clears_the_register(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import corpus_writer

    def failing_sync(*args: Any, **kwargs: Any) -> str:
        raise corpus_writer.SyncFailed("refused")

    monkeypatch.setattr(corpus_writer, "sync_episode", failing_sync)
    transcript_writes.write_transcript_text(tmp_path / f"{BASE}.txt", "a")

    with pytest.raises(corpus_writer.SyncFailed):
        metadata_generation._sync_corpus_rows(
            str(tmp_path / "m.metadata.json"), str(tmp_path), f"{BASE}.txt"
        )

    assert transcript_writes.written_transcripts(tmp_path / f"{BASE}.txt") == []
