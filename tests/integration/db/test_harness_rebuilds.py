"""A perf-cache rebuild a test queued (a ``stale_ok`` read) runs on the background builder and can
outlive the test: its build reads the catalog, and the harness imports the root it loaded last,
while the next test's teardown empties the corpus tables (``DELETE FROM corpus.sources`` with
``content_items`` rows the rebuild had just imported; test_app_catalog_cache, 2026-12-02, in the
gates-changed set and not alone). The harness waits for the builder before it empties the tables."""

from __future__ import annotations

import threading
import time
from pathlib import Path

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


def _items() -> int:
    from sqlalchemy import create_engine, func, select

    from podcast_scraper.db.schema import content_items
    from podcast_scraper.db.settings import normalize_url
    from tests._database import worker_database_url

    url = worker_database_url()
    assert url
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(content_items)).scalar_one())
    finally:
        engine.dispose()


def test_a_background_threads_catalog_read_of_another_root_imports_nothing(
    tmp_path: Path,
) -> None:
    """An app's background reader (Player's cache warmer) can run on after its test and read the
    catalog of that test's corpus, an empty one. It imported it on its own thread, emptying the
    corpus tables under the next test's import (a TRUNCATE deadlock, or three shows with no KG
    nodes, under -n 6, 2026-12-31). Only the test's own thread, a request or the perf cache's
    rebuild imports; another thread reads the rows as they are."""
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.server import catalog_cache
    from tests.integration.conftest import APP_VALIDATION_CORPUS

    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    before = _items()
    gone = tmp_path / "a-stopped-apps-corpus"
    gone.mkdir()
    read: list[int] = []

    def warm() -> None:
        read.append(len(catalog_cache.cached_catalog(gone, viewer=Viewer.ADMIN)))

    warmer = threading.Thread(target=warm, name="a-warmer", daemon=True)
    warmer.start()
    warmer.join(timeout=60)

    assert read, "the background read did not finish"
    assert _items() == before > 0
