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


def test_a_request_that_waited_logs_its_attempts_and_each_build_it_waited_on(caplog) -> None:
    """One INFO line for a request that waited: route template (no ids), attempts, time parked,
    and each build by namespace in the order it waited (load gate 2026-12-23: build-bound routes
    took 10-20 s longer cold under build_wait, and the samples could not say on which builds)."""
    gates = {"ns_a": threading.Event(), "ns_b": threading.Event()}
    started = {"ns_a": threading.Event(), "ns_b": threading.Event()}

    def build_of(ns: str):
        def build() -> str:
            started[ns].set()
            gates[ns].wait(10)
            return ns

        return build

    app = FastAPI()

    @app.get("/build/{ns}")
    def builder(ns: str) -> dict:
        return {"value": perf_cache.get_or_compute(ns, "k", 1.0, build_of(ns))}

    @app.get("/item/{item_id}")
    def item(item_id: str) -> dict:
        a = perf_cache.get_or_compute("ns_a", "k", 1.0, build_of("ns_a"))
        b = perf_cache.get_or_compute("ns_b", "k", 1.0, build_of("ns_b"))
        return {"value": [a, b]}

    @app.get("/version")
    def version() -> dict:
        return {"ok": True}

    app.add_middleware(_Passthrough)
    app.add_middleware(BuildWaitMiddleware)

    async def main() -> dict:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            builders = [asyncio.ensure_future(client.get(f"/build/{ns}")) for ns in gates]
            for ns in gates:
                assert await asyncio.to_thread(started[ns].wait, 5)
            waiter = asyncio.ensure_future(client.get("/item/item-42"))
            await asyncio.sleep(0.3)
            gates["ns_a"].set()
            await asyncio.sleep(0.3)
            gates["ns_b"].set()
            answer = await asyncio.wait_for(waiter, 10)
            await asyncio.gather(*builders)
            assert (await client.get("/version")).status_code == 200
            body: dict = answer.json()
            return body

    with caplog.at_level("INFO", logger="podcast_scraper.server.build_wait"):
        assert asyncio.run(main()) == {"value": ["ns_a", "ns_b"]}
    lines = [
        r.getMessage() for r in caplog.records if r.name == "podcast_scraper.server.build_wait"
    ]
    assert len(lines) == 1, lines
    line = lines[0]
    assert line.startswith("build_wait GET /item/{item_id}: 3 attempts, "), line
    assert "item-42" not in line
    head, waits = line.split(" s parked: ")
    assert float(head.rsplit(", ", 1)[1]) >= 0.5
    names = [w.rsplit(" ", 1)[0] for w in waits.split(", ")]
    assert names == ["ns_a", "ns_b"], line
    assert all(float(w.rsplit(" ", 1)[1]) >= 0.2 for w in waits.split(", ")), line


def test_the_line_lists_at_most_eight_builds() -> None:
    from podcast_scraper.server.build_wait import _waits_text

    waits = {f"ns_{i}": float(i) for i in range(11)}
    text = _waits_text(waits)
    assert text.split(", ")[:8] == [f"ns_{i} {float(i):.1f}" for i in range(8)]
    assert text.endswith("+3 more 27.0"), text


def test_a_rerun_is_not_handed_the_body_the_first_attempt_left_unread() -> None:
    """e2e 2026-12-23: every parked /api/app/artwork rerun failed. The first attempt never read
    the body, so after the replayed one the real channel handed FileResponse's disconnect
    listener the real ``http.request``: "Unexpected message received: http.request", or "Response
    content shorter than Content-Length", and the browser waited on the image for good."""
    from podcast_scraper.server.build_wait import _replay

    channel: list[dict] = [
        {"type": "http.request", "body": b"", "more_body": False},
        {"type": "http.disconnect"},
    ]

    async def real() -> dict:
        return channel.pop(0)

    async def main() -> list:
        again = _replay(real)
        return [(await again())["type"], (await again())["type"]]

    assert asyncio.run(main()) == ["http.request", "http.disconnect"]


def test_a_parked_file_response_is_sent_whole(tmp_path) -> None:
    from starlette.responses import FileResponse

    art = tmp_path / "art.jpg"
    art.write_bytes(b"x" * 200_000)
    started, release = threading.Event(), threading.Event()

    def build() -> str:
        started.set()
        release.wait(10)
        return str(art)

    app = FastAPI()

    @app.get("/art")
    def serve() -> FileResponse:
        return FileResponse(perf_cache.get_or_compute("ns", "art", 1.0, build))

    app.add_middleware(_Passthrough)
    app.add_middleware(BuildWaitMiddleware)

    async def main() -> list:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            builder = asyncio.ensure_future(client.get("/art"))
            assert await asyncio.to_thread(started.wait, 5)
            parked = asyncio.ensure_future(client.get("/art"))
            await asyncio.sleep(0.3)
            release.set()
            return list(await asyncio.wait_for(asyncio.gather(builder, parked), 10))

    answers = asyncio.run(main())
    assert [(a.status_code, len(a.content)) for a in answers] == [(200, 200_000)] * 2
