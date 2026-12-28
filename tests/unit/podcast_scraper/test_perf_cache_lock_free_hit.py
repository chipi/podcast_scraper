"""A cache hit takes no lock: only a miss, a stale value or a build does.

Each hit took the module's one lock, and a cold news page read the cache about 6,800 times a
request (two reads for each of its 3,400 storylines and themes). With 40 worker threads that was
a convoy: 33-39 of them queued on the lock, none holding it long (stack samples, 2026-12-28), and
a sync route that reads nothing (/version) waited for a free thread. A hit reads one dict entry,
a tuple replaced whole, so under the GIL it needs no lock; its count is kept per thread.
"""

from __future__ import annotations

import threading
from typing import Any, Iterator

import pytest

from podcast_scraper import perf_cache

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    perf_cache.clear()
    yield
    perf_cache.clear()


class _CountingLock:
    """The module lock, counting each time it is taken."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.taken = 0

    def __enter__(self) -> Any:
        self.taken += 1
        return self.inner.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        return self.inner.__exit__(*exc)


@pytest.fixture
def lock(monkeypatch: pytest.MonkeyPatch) -> _CountingLock:
    counting = _CountingLock(perf_cache._LOCK)
    monkeypatch.setattr(perf_cache, "_LOCK", counting)
    return counting


def test_a_hit_takes_no_lock(lock: _CountingLock) -> None:
    assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v") == "v"
    # A thread's first hit registers its own counts, once, under the lock.
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    lock.taken = 0
    assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "other") == "v"
    assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "other", stale_ok=True) == "v"
    assert lock.taken == 0


def test_a_peek_at_a_hit_takes_no_lock(lock: _CountingLock) -> None:
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    lock.taken = 0
    assert perf_cache.cache_peek("ns", "k", 1.0) == "v"
    assert perf_cache.cache_peek("ns", "k", 2.0) is None
    assert perf_cache.cache_peek("ns", "other", 1.0) is None
    assert perf_cache.cache_peek("unknown", "k", 1.0) is None
    assert lock.taken == 0


def test_a_miss_still_takes_the_lock(lock: _CountingLock) -> None:
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    lock.taken = 0
    assert perf_cache.get_or_compute("ns", "k", 2.0, lambda: "w") == "w"
    assert lock.taken > 0


def test_hits_on_many_threads_are_all_counted() -> None:
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    threads, per_thread = 8, 2000
    start = threading.Barrier(threads)

    def hit() -> None:
        start.wait()
        for _ in range(per_thread):
            assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "other") == "v"

    workers = [threading.Thread(target=hit) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    s = perf_cache.stats()["ns"]
    assert s["hits"] == threads * per_thread
    assert s["misses"] == 1


def test_a_clear_resets_the_hits_counted_on_each_thread() -> None:
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    assert perf_cache.stats()["ns"]["hits"] == 1
    perf_cache.clear("ns")
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    assert perf_cache.stats()["ns"]["hits"] == 0
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    assert perf_cache.stats()["ns"]["hits"] == 1
    perf_cache.clear()
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: "v")
    assert perf_cache.stats()["ns"]["hits"] == 0


def test_hits_are_counted_per_namespace() -> None:
    perf_cache.get_or_compute("a", "k", 1.0, lambda: 1)
    perf_cache.get_or_compute("b", "k", 1.0, lambda: 2)
    for _ in range(3):
        perf_cache.get_or_compute("a", "k", 1.0, lambda: 0)
    perf_cache.get_or_compute("b", "k", 1.0, lambda: 0)
    s = perf_cache.stats()
    assert (s["a"]["hits"], s["b"]["hits"]) == (3, 1)


def test_a_hit_while_another_thread_replaces_and_clears_is_one_of_the_values_stored() -> None:
    """A reader racing writers sees a whole stored entry: the token and value of one store."""
    perf_cache.get_or_compute("ns", "k", 1.0, lambda: ("v", 1.0))
    stop = threading.Event()

    def churn() -> None:
        n = 1.0
        while not stop.is_set():
            n += 1.0
            value = ("v", n)
            perf_cache.get_or_compute("ns", "k", n, lambda: value)
            if int(n) % 50 == 0:
                perf_cache.clear("ns")

    writer = threading.Thread(target=churn)
    writer.start()
    try:
        for _ in range(20000):
            got = perf_cache.cache_peek("ns", "k", 1.0)
            assert got is None or got == ("v", 1.0)
    finally:
        stop.set()
        writer.join()
