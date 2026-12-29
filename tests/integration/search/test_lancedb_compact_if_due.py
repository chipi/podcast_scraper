"""Batch 5 row 48 (4a): an incremental build compacts a table only when it is due.

``compact`` (``optimize``) ran on every table on every night with changes: +359 to +457 MiB native
on ing39 for 179 changed items. What it does, folding new rows into the indices and merging small
fragments, can wait for a few nights: an unindexed row is still found (by a flat scan), only more
slowly. So a table is compacted when its small fragments, its unindexed rows or its deleted rows
pass a threshold; a full reindex compacts every table, and a table whose stats cannot be read is
compacted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

from podcast_scraper.search.backend import SegmentDocument

pytestmark = [pytest.mark.integration]

lancedb = pytest.importorskip("lancedb")

from podcast_scraper.search.backends import lancedb_backend  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402


def _seg(i: int) -> SegmentDocument:
    return SegmentDocument(
        id=f"s{i}",
        text=f"row {i}",
        show_id="A",
        episode_id=f"ep{i // 10}",
        start_time=0.0,
        end_time=1.0,
        embedding=[float(i % 7), 1.0, 0.5, 0.25],
    )


def _backend(path: Path, rows: int = 300, appends: int = 6) -> LanceDBBackend:
    """``rows`` rows in one write, then ``appends`` one-row writes: one small fragment each."""
    b = LanceDBBackend(str(path), embed_dim=4)
    b.upsert_segments([_seg(i) for i in range(rows)])
    for i in range(rows, rows + appends):
        b.upsert_segments([_seg(i)])
    return b


def _fragments(b: LanceDBBackend) -> int:
    table: Any = b._open_if_exists("segment")
    return int(table.stats()["fragment_stats"]["num_fragments"])


@pytest.fixture
def high(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thresholds this fixture's tables are under."""
    monkeypatch.setattr(lancedb_backend, "_COMPACT_SMALL_FRAGMENTS", 1000)
    monkeypatch.setattr(lancedb_backend, "_COMPACT_UNINDEXED_SHARE", 0.9)
    monkeypatch.setattr(lancedb_backend, "_COMPACT_DELETED_SHARE", 0.9)


def test_under_every_threshold_the_table_is_left_as_it_is(tmp_path: Path, high: None) -> None:
    b = _backend(tmp_path / "lance")
    before = _fragments(b)
    b.compact(only_if_due=True)
    assert _fragments(b) == before > 1


def test_past_the_small_fragment_threshold_it_is_compacted(
    tmp_path: Path, high: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _backend(tmp_path / "lance")
    monkeypatch.setattr(lancedb_backend, "_COMPACT_SMALL_FRAGMENTS", 3)
    before = _fragments(b)
    b.compact(only_if_due=True)
    assert _fragments(b) < before


def test_past_the_deleted_share_it_is_compacted(
    tmp_path: Path, high: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _backend(tmp_path / "lance", appends=0)
    b.prune_items_rows("segment", {f"ep{i}": set() for i in range(10)})
    monkeypatch.setattr(lancedb_backend, "_COMPACT_DELETED_SHARE", 0.2)
    table: Any = b._open_if_exists("segment")
    assert table.stats()["num_deleted_rows"] == 100
    b.compact(only_if_due=True)
    assert b._open_if_exists("segment").stats()["num_deleted_rows"] == 0


def test_a_full_compact_ignores_the_thresholds(tmp_path: Path, high: None) -> None:
    b = _backend(tmp_path / "lance")
    before = _fragments(b)
    b.compact()
    assert _fragments(b) < before


def test_a_table_whose_stats_fail_is_compacted(
    tmp_path: Path, high: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _backend(tmp_path / "lance")
    before = _fragments(b)
    real_open = LanceDBBackend._open_if_exists

    class _NoStats:
        def __init__(self, table: Any) -> None:
            self._table = table

        def __getattr__(self, name: str) -> Any:
            return getattr(self._table, name)

        def stats(self) -> Any:
            raise RuntimeError("no stats")

    def opened(self: LanceDBBackend, tier: str) -> Any:
        table = real_open(self, tier)
        return None if table is None else _NoStats(table)

    monkeypatch.setattr(LanceDBBackend, "_open_if_exists", opened)
    b.compact(only_if_due=True)
    monkeypatch.setattr(LanceDBBackend, "_open_if_exists", real_open)
    assert _fragments(b) < before


def test_a_skip_is_logged_with_the_numbers(
    tmp_path: Path, high: None, caplog: pytest.LogCaptureFixture
) -> None:
    b = _backend(tmp_path / "lance")
    with caplog.at_level("INFO"):
        b.compact(only_if_due=True)
    lines: List[str] = [
        r.getMessage() for r in caplog.records if "compaction not due" in r.getMessage()
    ]
    assert any("segment" in line and "small fragment" in line for line in lines)
