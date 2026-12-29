"""The canonical entity map must not be cached for the life of the process (advisor S6).

``server/cil_queries._cil_entity_id_map`` (``_cil_id_maps``) held the variant->canonical map keyed
on the corpus path alone, so it was never rebuilt after a corpus migration, a ``relabel_only``
re-enrich or an ingest: only a process restart. It keys on ``perf_cache.corpus_mtime`` now, the
token every corpus-derived cache shares.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from podcast_scraper import perf_cache

pytestmark = [pytest.mark.unit]


def _corpus(root: Path, mtime: float) -> None:
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    stamp = root / "corpus_run_summary.json"
    stamp.write_text("{}", encoding="utf-8")
    os.utime(stamp, (mtime, mtime))


class TestTheTokenIsTheSharedOne:
    """The caches key on ``perf_cache.corpus_mtime`` so they invalidate together.

    Two caches with two different notions of "the corpus changed" is how one surface starts
    disagreeing with another — the failure mode this whole arc keeps rediscovering.
    """

    def test_the_migration_ledger_is_part_of_the_token(self, tmp_path: Path) -> None:
        _corpus(tmp_path, 1000.0)
        before = perf_cache.corpus_mtime(tmp_path)
        ledger = tmp_path / "upgrade_ledger.json"
        ledger.write_text("{}", encoding="utf-8")
        os.utime(ledger, (2000.0, 2000.0))
        assert perf_cache.corpus_mtime(tmp_path) != before
