"""Batch 5 row 48 (5): the rows build prunes a save's items, and withdraws items, with one call per
tier (``prune_items_rows``), not one ``prune_episode_rows`` per item and tier; and its default
merge_insert batch is 8192 rows (512 took 369 MiB more at finalize start on ing39, run 12)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Set, Tuple

import pytest

from podcast_scraper import config
from podcast_scraper.language_withdrawal import EPISODE_TIERS
from podcast_scraper.search import two_tier_rows

pytestmark = [pytest.mark.unit]


class _Backend:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, Set[str]]]] = []

    def prune_items_rows(self, tier: str, keep_by_item: Dict[str, Set[str]]) -> int:
        self.calls.append((tier, {k: set(v) for k, v in keep_by_item.items()}))
        return len(keep_by_item)

    def prune_episode_rows(self, *a: Any, **k: Any) -> int:
        raise AssertionError("one call per item and tier")


def _writer(backend: _Backend) -> Any:
    return SimpleNamespace(open_existing=lambda: backend, lance_path="lance")


def test_a_save_prunes_each_tier_once_with_each_items_own_keep_set() -> None:
    backend = _Backend()
    emitted: Dict[str, Dict[str, set]] = {
        "segment": {"a": {"s1"}},
        "insight": {"b": {"i1"}},
        "aux": {},
    }
    pruned = two_tier_rows._prune_exactly(_writer(backend), emitted, {"a", "b", "c"})
    assert [tier for tier, _ in backend.calls] == list(EPISODE_TIERS)
    by_tier = dict(backend.calls)
    assert by_tier["segment"] == {"a": {"s1"}, "b": set(), "c": set()}
    assert by_tier["segment_nonen"] == {"a": {"s1"}, "b": set(), "c": set()}
    assert by_tier["insight"] == {"a": set(), "b": {"i1"}, "c": set()}
    assert by_tier["aux"] == {"a": set(), "b": set(), "c": set()}
    assert pruned == 3 * len(EPISODE_TIERS)


def test_a_withdrawal_removes_each_tier_once(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _Backend()
    monkeypatch.setattr(two_tier_rows, "_forget_fingerprints", lambda *a: None)
    no_engine: Any = None
    removed = two_tier_rows._withdraw(_writer(backend), no_engine, "m", {"x", "y"}, False)
    assert [tier for tier, _ in backend.calls] == list(EPISODE_TIERS)
    assert all(keep == {"x": set(), "y": set()} for _, keep in backend.calls)
    assert removed == 2 * len(EPISODE_TIERS)


def test_the_default_merge_batch_is_8192_rows() -> None:
    cfg = config.Config(rss="https://example.com/feed.xml")
    assert two_tier_rows.config_build_settings(cfg)["upsert_batch_size"] == 8192
