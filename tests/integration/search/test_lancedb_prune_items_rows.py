"""Batch 5 row 48 (5): a save prunes with one delete per tier, not one per item and tier.

``_Pending.save`` pruned each re-indexed item with ``prune_episode_rows``, one LanceDB delete per
item and tier: 538 deletes for 179 changed items on ing39 (run 12), about 2 MiB of native memory
each on aux. ``prune_items_rows`` removes the same rows with one delete per tier. The test that
matters is the first: on the same fixture, both remove exactly the same rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Set

import pytest

from podcast_scraper.search.backend import SegmentDocument

pytestmark = [pytest.mark.integration]

lancedb = pytest.importorskip("lancedb")

from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402

# Item -> the ids this build emitted for it: ep0 keeps two of its rows, ep1 keeps none (it emitted
# nothing in the tier), ep2 keeps all of its rows, and ep3 is not pruned at all. ep0's keep set
# names one of ep2's ids, which must not save that id under ep0 or remove it from ep2.
KEEP: Dict[str, Set[str]] = {"ep0": {"s0", "s1", "s20"}, "ep1": set(), "ep2": {"s20", "s21"}}


def _seg(i: int, episode: str) -> SegmentDocument:
    return SegmentDocument(
        id=f"s{i}",
        text=f"row {i}",
        show_id="A",
        episode_id=episode,
        start_time=0.0,
        end_time=1.0,
        embedding=[float(i % 7), 1.0, 0.5, 0.25],
    )


def _backend(path: Path) -> LanceDBBackend:
    b = LanceDBBackend(str(path), embed_dim=4)
    docs: List[SegmentDocument] = []
    for e, ep in enumerate(("ep0", "ep1", "ep2", "ep3")):
        docs += [_seg(e * 10 + k, ep) for k in range(4)]
    b.upsert_segments(docs)
    return b


def _ids(b: LanceDBBackend) -> Set[str]:
    table: Any = b._open_if_exists("segment")
    return set(table.to_arrow().column("id").to_pylist())


def test_one_delete_removes_what_one_per_item_removed(tmp_path: Path) -> None:
    per_item = _backend(tmp_path / "per-item")
    removed_per_item = sum(per_item.prune_episode_rows("segment", ep, k) for ep, k in KEEP.items())
    batched = _backend(tmp_path / "batched")
    removed_batched = batched.prune_items_rows("segment", KEEP)
    assert _ids(batched) == _ids(per_item)
    assert removed_batched == removed_per_item == 8


def test_it_is_one_delete_for_the_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _backend(tmp_path / "lance")
    table: Any = b._open_if_exists("segment")
    deletes: List[str] = []
    real = type(table).delete

    def counted(self: Any, predicate: str) -> Any:
        deletes.append(predicate)
        return real(self, predicate)

    monkeypatch.setattr(type(table), "delete", counted)
    b.prune_items_rows("segment", KEEP)
    assert len(deletes) == 1


def test_many_items_are_split_into_bounded_predicates(tmp_path: Path) -> None:
    b = _backend(tmp_path / "lance")
    keep: Dict[str, Set[str]] = {f"other{i}": set() for i in range(600)} | KEEP
    assert b.prune_items_rows("segment", keep) == 8
    assert _ids(b) == {"s0", "s1", "s20", "s21", "s30", "s31", "s32", "s33"}


def test_nothing_to_prune_deletes_nothing(tmp_path: Path) -> None:
    b = _backend(tmp_path / "lance")
    assert b.prune_items_rows("segment", {}) == 0
    assert b.prune_items_rows("no_such_tier_table", KEEP) == 0
    assert len(_ids(b)) == 16
