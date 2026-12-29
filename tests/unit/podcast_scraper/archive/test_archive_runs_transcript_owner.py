"""Batch 5 row 40: a latest run that names no file takes the audio of the run whose transcript it
reused.

A run that re-derives an episode records the transcript it reused, the one another run wrote
(``content.transcript_file_path``: ``../run_<old>/transcripts/x.txt``, an absolute path before
2026-10-03), and no audio of its own. Prod's dry run of ``archive replace`` (2026-12-28) had 7 guids
of two runs where the newest run named no audio, so cold could not be checked against the latest
run and the older run's file was report only. The audio that made the current transcript is the
file of the run that wrote it, and only when that file is named after the same episode: a media
file is ``media/<transcript stem>.<ext>`` (``corpus_media.audio_relpath_for_transcript``), and
on prod a surviving file in a middle run carried another episode's title.
"""

# mypy: disable-error-code="arg-type"
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from podcast_scraper.archive import replace as rp
from podcast_scraper.archive.runs import index_runs
from tests.unit.podcast_scraper.archive.test_archive_replace import _FakeBackend, _key

pytestmark = [pytest.mark.unit]

GUID = "guid-replace"
STEM = "0001 - the episode"


def _run(
    corpus: Path,
    name: str,
    *,
    media: Optional[str] = None,
    payload: bytes = b"",
    transcript: Optional[str] = None,
    write_transcript: bool = False,
) -> Path:
    """A run dir holding one record of GUID. ``media``: the file it names, written with ``payload``
    (``None``: the record names no audio). ``transcript``: the record's transcript path, as stored.
    Another episode's media file keeps the run's ``media/`` dir, as a run that downloaded others."""
    run_dir = corpus / "feeds" / "feed" / name
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (run_dir / "media" / "0099 - another episode.mp3").write_bytes(b"someone else")
    content: Dict[str, Any] = {"audio_relpath": None}
    if media is not None:
        (run_dir / "media" / media).write_bytes(payload)
        content["audio_relpath"] = f"media/{media}"
    if write_transcript:
        (run_dir / "transcripts").mkdir(exist_ok=True)
        (run_dir / "transcripts" / f"{STEM}.txt").write_text("text", encoding="utf-8")
    if transcript is not None:
        content["transcript_file_path"] = transcript
    doc = {"episode": {"guid": GUID}, "content": content}
    (run_dir / "metadata" / f"{STEM}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    return run_dir


OLD_RUN = "run_20260818-010000"
NEW_RUN = "run_20260826-010000"
REUSED = f"../{OLD_RUN}/transcripts/{STEM}.txt"


def _two_runs(corpus: Path, *, transcript: Optional[str], media: str = f"{STEM}.mp3") -> Path:
    old = _run(
        corpus,
        OLD_RUN,
        media=media,
        payload=b"the bytes the transcript was made from",
        transcript=f"transcripts/{STEM}.txt",
        write_transcript=True,
    )
    _run(corpus, NEW_RUN, transcript=transcript)
    return old / "media" / media


def test_the_latest_run_takes_the_file_of_the_run_whose_transcript_it_reused(
    tmp_path: Path,
) -> None:
    old_file = _two_runs(tmp_path, transcript=REUSED)
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.ambiguous == ""
    assert runs.latest is not None and runs.latest.run_name == NEW_RUN
    assert runs.latest_file() == old_file.resolve()
    assert old_file.resolve() not in runs.other_files()


def test_an_absolute_transcript_path_is_followed_too(tmp_path: Path) -> None:
    absolute = str(tmp_path / "feeds" / "feed" / OLD_RUN / "transcripts" / f"{STEM}.txt")
    old_file = _two_runs(tmp_path, transcript=absolute)
    assert index_runs(str(tmp_path))[GUID].latest_file() == old_file.resolve()


def test_a_file_named_after_another_episode_is_not_taken(tmp_path: Path) -> None:
    _two_runs(tmp_path, transcript=REUSED, media="0001 - a different episode.mp3")
    assert index_runs(str(tmp_path))[GUID].latest_file() is None


@pytest.mark.parametrize(
    "transcript",
    [None, f"transcripts/{STEM}.txt", "../run_20260101-000000/transcripts/x.txt"],
    ids=["no-transcript", "its-own-run", "a-run-not-of-this-guid"],
)
def test_without_a_transcript_in_another_run_of_the_guid_nothing_is_taken(
    tmp_path: Path, transcript: Optional[str]
) -> None:
    _two_runs(tmp_path, transcript=transcript)
    assert index_runs(str(tmp_path))[GUID].latest_file() is None


def test_a_middle_runs_file_is_passed_over_for_the_transcripts_run(tmp_path: Path) -> None:
    old_file = _two_runs(tmp_path, transcript=REUSED)
    _run(
        tmp_path,
        "run_20260822-010000",
        media="0001 - a different episode.mp3",
        payload=b"another title",
        transcript=f"transcripts/{STEM}.txt",
    )
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.latest is not None and runs.latest.run_name == NEW_RUN
    assert runs.latest_file() == old_file.resolve()


def test_a_latest_run_with_its_own_file_keeps_it(tmp_path: Path) -> None:
    _run(
        tmp_path,
        OLD_RUN,
        media=f"{STEM}.mp3",
        payload=b"older",
        transcript=f"transcripts/{STEM}.txt",
        write_transcript=True,
    )
    new = _run(tmp_path, NEW_RUN, media=f"{STEM}.mp3", payload=b"newer", transcript=REUSED)
    assert (
        index_runs(str(tmp_path))[GUID].latest_file() == (new / "media" / f"{STEM}.mp3").resolve()
    )


def test_archive_replace_lists_such_a_guid_in_group_a(tmp_path: Path) -> None:
    old_file = _two_runs(tmp_path, transcript=REUSED)
    backend = _FakeBackend({_key(): b"a truncated cold copy"})
    entries = rp.plan_replace(str(tmp_path), backend)
    assert [(e.group, e.status, e.local_path) for e in entries] == [
        (rp.GROUP_A, rp.WOULD_REPLACE, str(old_file.resolve()))
    ]
