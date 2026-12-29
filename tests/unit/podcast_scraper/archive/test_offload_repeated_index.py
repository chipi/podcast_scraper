"""Batch 5 row 47 (c): an unreferenced media file whose index two metadata records share has no
episode.

``_episode_guid_by_idx_prefix`` gives an orphan the guid of the metadata record with its NNNN
prefix. Reprocess runs before 2026-09-19 numbered a work-list drawn from several runs with the
on-disk index, so one run dir could hold two records at the same index (eb43e8da2's 08-25 case:
idx 1-16 twice), and the first one globbed won: an episode's media could be checked against, and
deleted beside, another episode's cold object. With two records at the prefix, no guid is given,
and the file is kept.
"""

# mypy: disable-error-code="arg-type"
from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.archive import offload
from podcast_scraper.archive.runs import index_runs
from tests.unit.podcast_scraper.archive.test_offload import _FakeBackend, _in_cold, _MEDIA_BYTES

pytestmark = [pytest.mark.unit]


def _record(run_dir: Path, stem: str, guid: str) -> None:
    doc = {"episode": {"guid": guid}, "content": {"audio_relpath": None}}
    (run_dir / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "feeds" / "feed" / "run_20260825-024254_285e51f2"
    (run_dir / "metadata").mkdir(parents=True)
    (run_dir / "media").mkdir()
    (run_dir / "media" / "0014 - episode b.mp3").write_bytes(_MEDIA_BYTES)
    return run_dir


def test_one_record_at_the_index_gives_its_guid(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    _record(run_dir, "0014 - episode b", "guid-b")
    assert offload._episode_guid_by_idx_prefix(str(run_dir), "0014 - episode b.mp3") == "guid-b"


def test_two_records_at_the_index_give_no_guid(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    _record(run_dir, "0014 - episode a", "guid-a")
    _record(run_dir, "0014 - episode b", "guid-b")
    assert offload._episode_guid_by_idx_prefix(str(run_dir), "0014 - episode b.mp3") is None


def test_with_two_records_at_the_index_the_orphan_is_kept(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    _record(run_dir, "0014 - episode a", "guid-a")
    _record(run_dir, "0014 - episode b", "guid-b")
    backend = _FakeBackend({**_in_cold("guid-a"), **_in_cold("guid-b")})
    report = offload.evict_orphan_media(str(run_dir), backend)
    assert (run_dir / "media" / "0014 - episode b.mp3").is_file()
    assert report.orphans_kept == 1


def test_with_two_records_at_the_index_the_orphan_belongs_to_no_guid(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    _record(run_dir, "0014 - episode a", "guid-a")
    _record(run_dir, "0014 - episode b", "guid-b")
    runs = index_runs(str(tmp_path))
    assert all(not item.orphans for item in runs.values())
