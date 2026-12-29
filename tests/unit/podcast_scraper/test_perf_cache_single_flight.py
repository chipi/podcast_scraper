"""perf_cache.get_or_compute is single-flight: concurrent misses share ONE build.

Prod 2026-10-03: the post-deploy smoke retried the corpus digest 12 times against a cold api, each
retry started its own cold build, and the duplicates starved each other — 131 s for the first
answer against ~17 s for one build alone, so the probe never passed.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from podcast_scraper import perf_cache

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean():
    perf_cache.clear()
    yield
    perf_cache.clear()


def test_concurrent_misses_run_one_build_and_all_get_its_value() -> None:
    calls = []
    lock = threading.Lock()

    def build():
        with lock:
            calls.append(1)
        time.sleep(0.3)
        return "digest"

    with ThreadPoolExecutor(max_workers=10) as ex:
        out = list(ex.map(lambda _: perf_cache.get_or_compute("ns", "k", 1.0, build), range(10)))

    assert out == ["digest"] * 10
    assert len(calls) == 1


def test_a_failed_build_does_not_strand_its_waiters() -> None:
    attempts = []
    lock = threading.Lock()

    def build():
        with lock:
            attempts.append(1)
            first = len(attempts) == 1
        time.sleep(0.2)
        if first:
            raise RuntimeError("cold build failed")
        return "ok"

    def call():
        try:
            return perf_cache.get_or_compute("ns", "k", 1.0, build)
        except RuntimeError:
            return "raised"

    with ThreadPoolExecutor(max_workers=5) as ex:
        out = list(ex.map(lambda _: call(), range(5)))

    assert out.count("raised") == 1
    assert out.count("ok") == 4
    assert len(attempts) == 2


def test_a_new_token_is_a_new_build() -> None:
    assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "old") == "old"
    assert perf_cache.get_or_compute("ns", "k", 2.0, lambda: "new") == "new"
    assert perf_cache.get_or_compute("ns", "k", 2.0, lambda: "unused") == "new"


def test_a_build_running_when_its_namespace_is_cleared_does_not_store_into_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``clear`` dropped the stored values only: a stale_ok rebuild already queued or running
    stored its value afterwards, so a test whose fixture cleared the namespace read the previous
    test's facts as "stale" (suspected for the scoped-graph flake on 4ec97ee99, CI job
    144384747663)."""
    ns = "test_clear_vs_build"
    # Nothing is hidden now or was at token 1.0: the old value may be served stale.
    monkeypatch.setattr(perf_cache, "_hidden_now", lambda: frozenset())
    perf_cache.note_hidden(1.0, frozenset())
    perf_cache.clear(ns)
    perf_cache.get_or_compute(ns, "k", 1.0, lambda: "old")
    started, release = threading.Event(), threading.Event()

    def slow() -> str:
        started.set()
        release.wait(5)
        return "built before the clear"

    assert perf_cache.get_or_compute(ns, "k", 2.0, slow, stale_ok=True) == "old"
    assert started.wait(5)
    perf_cache.clear(ns)
    release.set()
    assert perf_cache.wait_for_rebuilds(5)
    got = perf_cache.get_or_compute(ns, "k", 3.0, lambda: "after the clear", stale_ok=True)
    assert got == "after the clear"
    perf_cache.clear(ns)
