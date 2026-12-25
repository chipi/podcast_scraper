"""A request does not hold a worker thread while it waits on another thread's build.

Load gate, player-api sha-79e4178, cold phase (2026-12-23): all 40 of anyio's worker threads sat
blocked on builds another thread was running (perf_cache single-flight waits, Mine's per-key build
lock), and up to 1,179 requests queued behind them for a thread; /version, which does no work,
answered in a 26-45 s median. Inside :func:`perf_cache.yielding` a caller that would wait raises
:class:`perf_cache.BuildPending` instead, and the request awaits the build without a thread.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from podcast_scraper import perf_cache

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean():
    perf_cache.clear()
    yield
    perf_cache.clear()


def _slow_build_in_thread(ns: str, value: str):
    started, release = threading.Event(), threading.Event()

    def build() -> str:
        started.set()
        release.wait(10)
        return value

    builder = threading.Thread(target=perf_cache.get_or_compute, args=(ns, "k", 1.0, build))
    builder.start()
    assert started.wait(5)
    return release, builder


def test_a_yielding_caller_gets_build_pending_instead_of_waiting() -> None:
    release, builder = _slow_build_in_thread("ns", "built")
    t0 = time.monotonic()
    with perf_cache.yielding(), pytest.raises(perf_cache.BuildPending) as caught:
        perf_cache.get_or_compute("ns", "k", 1.0, lambda: "never")
    assert time.monotonic() - t0 < 1.0
    release.set()
    assert caught.value.flight.wait(5)
    builder.join(5)
    assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "never") == "built"


def test_a_caller_outside_yielding_still_waits_for_the_build() -> None:
    release, builder = _slow_build_in_thread("ns", "built")
    threading.Timer(0.2, release.set).start()
    assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "never") == "built"
    builder.join(5)


def test_yielding_ends_once_the_response_has_started() -> None:
    release, builder = _slow_build_in_thread("ns", "built")
    with perf_cache.yielding() as state:
        state.stop()
        threading.Timer(0.2, release.set).start()
        assert perf_cache.get_or_compute("ns", "k", 1.0, lambda: "never") == "built"
    builder.join(5)


def test_a_flight_wakes_its_async_waiters_from_another_thread() -> None:
    async def main() -> None:
        flight = perf_cache.Flight()
        threading.Timer(0.1, flight.set).start()
        await asyncio.wait_for(flight.wait_async(), 5)
        await asyncio.wait_for(flight.wait_async(), 0.1)  # already set: at once

    asyncio.run(main())


def test_wait_for_raises_when_yielding_and_blocks_otherwise() -> None:
    flight = perf_cache.Flight()
    with perf_cache.yielding(), pytest.raises(perf_cache.BuildPending):
        perf_cache.wait_for(flight)
    threading.Timer(0.1, flight.set).start()
    perf_cache.wait_for(flight)
    assert flight.is_set()


def test_build_pending_is_not_an_exception() -> None:
    """``except Exception`` fallbacks (a probe that turns any error into null) must not swallow it
    and answer from a half-read: it travels to the middleware that awaits the build."""
    assert not issubclass(perf_cache.BuildPending, Exception)
