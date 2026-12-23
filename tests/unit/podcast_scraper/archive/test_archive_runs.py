"""Item 76: the latest run of a guid is ordered by the timestamp token in its run dir name.

Run dirs are ``run_<timestamp>[_<hash>]`` or, with a run id, ``run_<run_id>_<timestamp>[_<hash>]``
(``utils/filesystem.setup_output_directory``); prod's run ids are uuids. A lexical order of the
whole name is an order of uuids. ``archive/runs.py`` parses the token ``TIMESTAMP_FORMAT`` makes,
wherever it sits in the name, and refuses a guid whose order it cannot read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from podcast_scraper.archive import backfill as bf
from podcast_scraper.archive.runs import index_runs

pytestmark = [pytest.mark.unit]

GUID = "guid-runs"
HI = "ffffffff-ffff-4fff-8fff-ffffffffffff"
LO = "00000000-0000-4000-8000-000000000000"


def _run(
    corpus: Path,
    name: str,
    payload: bytes,
    *,
    feed: str = "somefeed",
    stamp: Optional[str] = None,
) -> Path:
    run_dir = corpus / "feeds" / feed / name
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (run_dir / "media" / "0001-ep.mp3").write_bytes(payload)
    doc: Dict[str, Any] = {
        "episode": {"guid": GUID},
        "content": {"audio_relpath": "media/0001-ep.mp3"},
    }
    if stamp:
        doc["processing"] = {"processing_timestamp": stamp}
    (run_dir / "metadata" / "0001-ep.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    return run_dir / "media" / "0001-ep.mp3"


def test_a_uuid_that_sorts_later_does_not_make_an_older_run_the_latest(tmp_path: Path) -> None:
    _run(tmp_path, f"run_{HI}_20260101-000000", b"older")
    newer = _run(tmp_path, f"run_{LO}_20260301-000000", b"newer")
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.ambiguous == ""
    assert runs.latest_file() == newer
    assert bf.build_local_lookup(str(tmp_path))(GUID) == str(newer)


def test_a_config_hash_suffix_does_not_hide_the_token(tmp_path: Path) -> None:
    _run(tmp_path, f"run_{HI}_20260101-000000", b"older")
    newer = _run(tmp_path, f"run_{LO}_20260301-000000_285e51f2", b"newer")
    assert index_runs(str(tmp_path))[GUID].latest_file() == newer


def test_a_run_without_a_token_makes_the_guid_ambiguous(tmp_path: Path) -> None:
    _run(tmp_path, f"run_{LO}_20260101-000000", b"older")
    _run(tmp_path, "run_append_285e51f2", b"stable-dir")
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.latest_file() is None and "no timestamp" in runs.ambiguous
    assert bf.build_local_lookup(str(tmp_path))(GUID) is None


def test_two_runs_sharing_the_greatest_token_are_ambiguous(tmp_path: Path) -> None:
    _run(tmp_path, f"run_{LO}_20260301-000000", b"one", feed="feed-a")
    _run(tmp_path, f"run_{HI}_20260301-000000", b"two", feed="feed-b")
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.latest_file() is None and "same timestamp" in runs.ambiguous


def test_processing_timestamps_that_disagree_with_the_tokens_are_ambiguous(tmp_path: Path) -> None:
    _run(tmp_path, f"run_{LO}_20260101-000000", b"a", stamp="2026-03-05T00:00:00Z")
    _run(tmp_path, f"run_{HI}_20260301-000000", b"b", stamp="2026-03-01T00:00:00Z")
    runs = index_runs(str(tmp_path))[GUID]
    assert runs.latest_file() is None and "disagree" in runs.ambiguous


def test_processing_timestamps_that_agree_leave_the_latest_chosen(tmp_path: Path) -> None:
    _run(tmp_path, f"run_{HI}_20260101-000000", b"a", stamp="2026-01-01T00:00:00Z")
    newer = _run(tmp_path, f"run_{LO}_20260301-000000", b"b", stamp="2026-03-01T00:00:00Z")
    assert index_runs(str(tmp_path))[GUID].latest_file() == newer


def test_a_single_run_is_the_latest_whatever_its_name(tmp_path: Path) -> None:
    only = _run(tmp_path, "run_append_285e51f2", b"only")
    assert index_runs(str(tmp_path))[GUID].latest_file() == only
