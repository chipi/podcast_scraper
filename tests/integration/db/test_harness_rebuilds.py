"""A perf-cache rebuild a test queued (a ``stale_ok`` read) runs on the background builder and can
outlive the test: its build reads the catalog, and the harness imports the root it loaded last,
while the next test's teardown empties the corpus tables (``DELETE FROM corpus.sources`` with
``content_items`` rows the rebuild had just imported; test_app_catalog_cache, 2026-12-02, in the
gates-changed set and not alone). The harness waits for the builder before it empties the tables."""

from __future__ import annotations

import threading
import time

import pytest

from podcast_scraper import perf_cache
from tests._database import empty_kernel_tables

pytestmark = [pytest.mark.integration]

_NS = "test_harness_rebuilds"


def test_the_tables_are_emptied_only_after_a_queued_rebuild_finished() -> None:
    done = threading.Event()

    def slow() -> int:
        time.sleep(0.5)
        done.set()
        return 2

    # A stale value is served only from a token whose hidden items are known; the catalog notes its
    # own tokens, and this namespace's token is not one of them.
    perf_cache.note_hidden(1.0, frozenset())
    perf_cache.get_or_compute(_NS, "k", 1.0, lambda: 1)
    assert perf_cache.get_or_compute(_NS, "k", 2.0, slow, stale_ok=True) == 1
    empty_kernel_tables()
    assert done.is_set(), "the tables were emptied while a rebuild was still running"
    perf_cache.clear(_NS)
