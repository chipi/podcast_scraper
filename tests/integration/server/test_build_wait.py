"""BuildWaitMiddleware: a GET that would wait on another thread's build gives its worker thread
back, awaits the build, and runs again. Load gate 2026-12-23 (sha-79e4178, cold): with every
worker thread blocked on builds, /version answered in a 26-45 s median."""

from __future__ import annotations

import asyncio
import threading
import time

import anyio.to_thread
import httpx
import pytest
from fastapi import FastAPI
from starlette.middleware.base import BaseHTTPMiddleware

from podcast_scraper import perf_cache
from podcast_scraper.server.build_wait import BuildWaitMiddleware

pytestmark = [pytest.mark.integration]


@pytest.fixture(autouse=True)
def _clean():
    perf_cache.clear()
    yield
    perf_cache.clear()


class _Passthrough(BaseHTTPMiddleware):
    """As app_csrf's guard: a BaseHTTPMiddleware inside BuildWaitMiddleware. It wraps a
    BuildPending in a task group's exception group beside "No response returned." (load gate
    2026-12-23: the first build_wait answered that request 500)."""

    async def dispatch(self, request, call_next):
        return await call_next(request)


def _app(build) -> FastAPI:
    app = FastAPI()

    @app.get("/slow")
    def slow() -> dict:
        return {"value": perf_cache.get_or_compute("ns", "k", 1.0, build)}

    @app.get("/version")
    def version() -> dict:
        return {"ok": True}

    app.add_middleware(_Passthrough)
    app.add_middleware(BuildWaitMiddleware)
    return app


def test_waiters_give_their_threads_back_and_get_the_built_value() -> None:
    started, release = threading.Event(), threading.Event()
    builds = []

    def build() -> str:
        builds.append(1)
        started.set()
        release.wait(10)
        return "built"

    async def main() -> None:
        # Two threads: the builder holds one; six waiters would take the other and queue the rest.
        anyio.to_thread.current_default_thread_limiter().total_tokens = 2
        transport = httpx.ASGITransport(app=_app(build))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            builder = asyncio.ensure_future(client.get("/slow"))
            assert await asyncio.to_thread(started.wait, 5)
            waiters = [asyncio.ensure_future(client.get("/slow")) for _ in range(6)]
            await asyncio.sleep(0.3)
            t0 = time.monotonic()
            version = await asyncio.wait_for(client.get("/version"), 5)
            took = time.monotonic() - t0
            limiter = anyio.to_thread.current_default_thread_limiter()
            borrowed = limiter.borrowed_tokens
            release.set()
            answers = await asyncio.gather(builder, *waiters)
        assert version.status_code == 200
        assert took < 1.0
        assert borrowed == 1  # the builder's thread only
        assert [a.json() for a in answers] == [{"value": "built"}] * 7

    asyncio.run(main())
    assert len(builds) == 1


def test_a_post_is_not_rerun() -> None:
    app = FastAPI()
    calls = []

    @app.post("/write")
    def write() -> dict:
        calls.append(1)
        return {"ok": True}

    app.add_middleware(BuildWaitMiddleware)

    async def main() -> int:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            return (await client.post("/write", json={})).status_code

    assert asyncio.run(main()) == 200
    assert calls == [1]
