"""Batch 5 row 39: the build's finalize compacts before it creates indices, and asks for a rebuild
only of what a full reindex replaced.

``compact`` (``optimize``) folds the build's new rows into the existing indices, so
``create_indices`` after it has only missing indices to make; before it, a new index would be
optimized again at once. An incremental build (the nightly) rebuilds nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

from podcast_scraper.search import two_tier_indexer
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend


class _Backend:
    def __init__(self) -> None:
        self.calls: List[Any] = []

    def write_index_meta(self, _model_id: str) -> None:
        self.calls.append("write_index_meta")

    def create_indices(self, rebuild: frozenset = frozenset()) -> None:
        self.calls.append(("create_indices", rebuild))

    def compact(self, *, only_if_due: bool = False) -> None:
        self.calls.append("compact if due" if only_if_due else "compact")

    def clear_tier_mvcc(self, _tier: str) -> None:
        pass


def _finalize(tmp_path: Path, backend: _Backend, *, clear_requested: bool) -> None:
    lance_path = tmp_path / "search" / "lance_index"
    lance_path.mkdir(parents=True)
    two_tier_indexer._finalize_index_build(
        backend,  # type: ignore[arg-type]
        lance_path,
        clear_requested=clear_requested,
        pre_existing_tiers=set(),
        overwritten_tiers={"segment", "insight", "aux"} if clear_requested else set(),
        index_metadata={},
        model_id="m",
    )


def test_an_incremental_build_compacts_first_and_rebuilds_nothing(tmp_path: Path) -> None:
    backend = _Backend()
    _finalize(tmp_path, backend, clear_requested=False)
    assert backend.calls == ["write_index_meta", "compact if due", ("create_indices", frozenset())]


def test_a_full_reindex_rebuilds_every_tier(tmp_path: Path) -> None:
    backend = _Backend()
    _finalize(tmp_path, backend, clear_requested=True)
    every = frozenset((*LanceDBBackend.DENSE_TIERS, *LanceDBBackend.KEYWORD_ONLY_TIERS))
    assert backend.calls[-2:] == ["compact", ("create_indices", every)]


@pytest.mark.parametrize("clear_requested", [False, True])
def test_the_meta_is_written_before_any_index_work(tmp_path: Path, clear_requested: bool) -> None:
    backend = _Backend()
    _finalize(tmp_path, backend, clear_requested=clear_requested)
    assert backend.calls[0] == "write_index_meta"
