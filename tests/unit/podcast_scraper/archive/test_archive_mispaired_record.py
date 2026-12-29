"""Batch 5 row 47 (b): a record whose audio is another episode's is not that episode's file.

Prod's dry run of archive replace (2026-12-28) listed 9 guids whose middle run (an August
reprocess run, which numbered its work-list by the on-disk index) wrote guid G's record, under G's
file name, with ``audio_relpath`` naming the media of the episode B it shared an index with
(stages/transcription.py found the Episode by ``ep.idx == job.idx``, at a3f80ec82). The archive
read B's file as one of G's: archive replace compared it with G's cold object, and offload would
delete it on a size match with G's. The record's own name says which episode it is; a file whose
stem names another is "mispaired", belongs to no guid, and is never compared or deleted.
"""

# mypy: disable-error-code="arg-type"
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pytest

from podcast_scraper.archive import offload, replace as rp
from podcast_scraper.archive.runs import index_runs
from podcast_scraper.utils.audio_cache import rel_key_for_guid
from tests.unit.podcast_scraper.archive.test_archive_replace import _FakeBackend as _ColdBackend
from tests.unit.podcast_scraper.archive.test_offload import _FakeBackend

pytestmark = [pytest.mark.unit]

GUID = "guid-g"
B_BYTES = b"episode b's audio"
OLD, MIDDLE, LATEST = "run_20260818-010000", "run_20260825-024254_285e51f2", "run_20260901-010000"


def _run(
    corpus: Path, name: str, meta_stem: str, media: Optional[str], payload: bytes = b""
) -> Path:
    run_dir = corpus / "feeds" / "feed" / name
    (run_dir / "metadata").mkdir(parents=True)
    (run_dir / "media").mkdir()
    content: Dict[str, Optional[str]] = {"audio_relpath": None}
    if media is not None:
        if payload:
            (run_dir / "media" / media).write_bytes(payload)
        content["audio_relpath"] = f"media/{media}"
    doc = {"episode": {"guid": GUID}, "content": content}
    (run_dir / "metadata" / f"{meta_stem}.metadata.json").write_text(
        json.dumps(doc), encoding="utf-8"
    )
    return run_dir


def _the_nines_shape(corpus: Path) -> Path:
    """Three runs of G: the oldest's own file gone, the middle's record naming B's media, the
    latest's naming none."""
    _run(corpus, OLD, "0014 - episode g", "0014 - episode g_20260818-010000.mp3")
    middle = _run(
        corpus,
        MIDDLE,
        "0014 - episode g",
        "0014 - episode b_20260825-024254.mp3",
        B_BYTES,
    )
    _run(corpus, LATEST, "0014 - episode g", None)
    return middle / "media" / "0014 - episode b_20260825-024254.mp3"


def _cold_g(size: int) -> _FakeBackend:
    key = rel_key_for_guid(GUID, ".mp3")
    assert key is not None
    return _FakeBackend({key: b"x" * size})


def _cold_g_the_size_of_b() -> _FakeBackend:
    """Offload deletes a local file on a size match with cold: the case that would lose B."""
    return _cold_g(len(B_BYTES))


def test_the_mispaired_file_is_not_the_guids(tmp_path: Path) -> None:
    b_file = _the_nines_shape(tmp_path)
    runs = index_runs(str(tmp_path))[GUID]
    assert b_file.resolve() not in runs.other_files()
    assert runs.mispaired == [b_file.resolve()]
    assert runs.orphans == []


def test_archive_replace_no_longer_lists_it_under_the_guid(tmp_path: Path) -> None:
    b_file = _the_nines_shape(tmp_path)
    key = rel_key_for_guid(GUID, ".mp3")
    assert key is not None
    cold = _ColdBackend({key: b"x" * (len(B_BYTES) + 5)})  # replace lists a size that differs
    entries = rp.plan_replace(str(tmp_path), cold)
    assert str(b_file.resolve()) not in {e.local_path for e in entries}
    assert [e.guid for e in entries] == []


def test_offload_does_not_compare_it_with_the_guids_cold_object(tmp_path: Path) -> None:
    b_file = _the_nines_shape(tmp_path)
    backend = _cold_g_the_size_of_b()
    run_dir = str(tmp_path / "feeds" / "feed" / MIDDLE)
    report = offload.evict_run_dir(run_dir, backend)
    assert b_file.is_file() and report.evicted == 0
    orphan_report = offload.evict_orphan_media(run_dir, backend)
    assert b_file.is_file() and orphan_report.orphans_evicted == 0


def test_a_record_naming_its_own_episodes_file_still_counts(tmp_path: Path) -> None:
    own = _run(
        tmp_path, MIDDLE, "0014 - episode g", "0014 - episode g_20260825-024254.mp3", B_BYTES
    )
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.latest_file() == (own / "media" / "0014 - episode g_20260825-024254.mp3").resolve()
    assert runs.mispaired == []


def test_names_without_the_index_form_are_not_judged(tmp_path: Path) -> None:
    own = _run(tmp_path, MIDDLE, "p01_e01", "episode.mp3", B_BYTES)
    assert (
        index_runs(str(tmp_path))[GUID].latest_file() == (own / "media" / "episode.mp3").resolve()
    )
