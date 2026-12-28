"""Where a re-derive that builds no GI or KG finds the item's stored one, for its context digest.

The newest stored copy is the newest by when it was written, not by run directory name: a run id
or append mode names a run so that its name does not sort by time (``filesystem.py``). In append
mode the item's run directory is reused, so its stored artifact sits beside the metadata being
rewritten, and that one is the item's.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import pytest

from podcast_scraper.workflow import metadata_generation as mg

pytestmark = pytest.mark.unit

ITEM = "item:news_article:abc"


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    mg._copies_by_id.cache_clear()


def _copy(source: Path, run: str, stem: str, kg: Dict[str, Any] | None, mtime: float) -> Path:
    meta = source / run / "metadata" / f"{stem}.metadata.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"item_id": ITEM}), encoding="utf-8")
    if kg is not None:
        meta.with_name(f"{stem}.kg.json").write_text(json.dumps(kg), encoding="utf-8")
    os.utime(meta, (mtime, mtime))
    return meta


def test_the_newest_copy_by_time_wins_whatever_the_run_names(tmp_path: Path) -> None:
    source = tmp_path / "sources" / "news_article" / "src"
    _copy(source, "run_zz-run-id_20261201-000000_aaaa", "0001 - A_x", {"which": "older"}, 1000.0)
    _copy(source, "run_aa-run-id_20261202-000000_bbbb", "0001 - A_y", {"which": "newer"}, 2000.0)
    this = _copy(source, "run_mm_20261203-000000_cccc", "0001 - A_z", None, 3000.0)

    assert mg._stored_artifact(str(this), ".kg.json") == {"which": "newer"}


def test_an_append_runs_own_stored_artifact_is_the_items(tmp_path: Path) -> None:
    source = tmp_path / "feeds" / "show"
    this = _copy(source, "run_append_dddd", "0001 - A", {"which": "own"}, 1000.0)

    assert mg._stored_artifact(str(this), ".kg.json") == {"which": "own"}


def test_no_stored_artifact_anywhere_is_none(tmp_path: Path) -> None:
    source = tmp_path / "feeds" / "show"
    this = _copy(source, "run_20261203-000000_cccc", "0001 - A", None, 1000.0)

    assert mg._stored_artifact(str(this), ".kg.json") is None


def _stamp(meta: Path, **fields: Any) -> None:
    doc = json.loads(meta.read_text(encoding="utf-8"))
    doc.update(fields)
    mtime = meta.stat().st_mtime
    meta.write_text(json.dumps(doc), encoding="utf-8")
    os.utime(meta, (mtime, mtime))


def test_the_copys_own_write_time_wins_over_a_reset_file_time(tmp_path: Path) -> None:
    """A restore or a copy without times gives every file one mtime; the field still orders."""
    source = tmp_path / "sources" / "news_article" / "src"
    older = _copy(source, "run_a_20261201-000000_aaaa", "0001 - A_x", {"which": "older"}, 9000.0)
    newer = _copy(source, "run_b_20261202-000000_bbbb", "0001 - A_y", {"which": "newer"}, 1000.0)
    _stamp(older, ingested_at="2026-12-01T00:00:00Z")
    _stamp(newer, ingested_at="2026-12-02T00:00:00Z")
    this = _copy(source, "run_c_20261203-000000_cccc", "0001 - A_z", None, 5000.0)

    assert mg._stored_artifact(str(this), ".kg.json") == {"which": "newer"}


def test_an_episodes_processing_timestamp_is_its_write_time(tmp_path: Path) -> None:
    source = tmp_path / "feeds" / "show"
    older = _copy(source, "run_a_20261201-000000_aaaa", "0001 - A_x", {"which": "older"}, 9000.0)
    newer = _copy(source, "run_b_20261202-000000_bbbb", "0001 - A_y", {"which": "newer"}, 1000.0)
    _stamp(older, processing={"processing_timestamp": "2026-12-01T00:00:00.000001Z"})
    _stamp(newer, processing={"processing_timestamp": "2026-12-01T00:00:00.000002Z"})
    this = _copy(source, "run_c_20261203-000000_cccc", "0001 - A_z", None, 5000.0)

    assert mg._stored_artifact(str(this), ".kg.json") == {"which": "newer"}


def test_a_copy_without_a_write_time_is_placed_by_its_file_time(tmp_path: Path) -> None:
    source = tmp_path / "sources" / "news_article" / "src"
    stamped = _copy(source, "run_a_20261201-000000_aaaa", "0001 - A_x", {"which": "stamped"}, 1.0)
    _stamp(stamped, ingested_at="1970-01-01T00:00:10Z")
    _copy(source, "run_b_20261202-000000_bbbb", "0001 - A_y", {"which": "unstamped"}, 20.0)
    this = _copy(source, "run_c_20261203-000000_cccc", "0001 - A_z", None, 30.0)

    assert mg._stored_artifact(str(this), ".kg.json") == {"which": "unstamped"}
