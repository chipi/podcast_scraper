"""A GET that would wait on another thread's build waits without a worker thread.

Every sync route runs on one of anyio's 40 worker threads. On a cold api the threads blocked on
builds others were running (perf_cache single-flight, Player's Mine pages) until all 40 were, and
up to 1,179 requests queued behind them for a thread: /version, which reads nothing, answered in
a 26-45 s median (load gate, player-api sha-79e4178, 2026-12-23).

Under this middleware a request runs inside :func:`perf_cache.yielding`: where it would wait it
raises :class:`perf_cache.BuildPending` instead, the middleware awaits the build on the event loop
and runs the request again. Only GET and HEAD, which read: running one twice is safe. Once the
response has started the request waits as before.

A request that waited logs one INFO line when it ends: its route template, attempts, the seconds
it was parked, and each build it waited on by name in the order it first did, e.g.
``build_wait GET /api/app/discover/rails: 3 attempts, 41.2 s parked: app_kg_entity_ids 22.0,
app_trending_corpus 19.2``. Under build_wait the cold load gate's build-bound routes took 10-20 s
longer than before it (2026-12-23), and thread samples could not say on which builds.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from podcast_scraper import perf_cache

logger = logging.getLogger(__name__)

#: Builds a request may wait out before it runs once more, waiting on threads as before: each
#: wait is a build that finished, so a request that needs more than this many is a loop.
MAX_WAITS = 50
#: One build awaited longer than this: run once more and wait on a thread (the old behaviour).
WAIT_TIMEOUT_S = 300.0
#: Builds named on a request's line; the rest are counted, so the line stays one bounded line.
LOGGED_BUILDS = 8


class BuildWaitMiddleware:
    """Pure ASGI. Inside the access log, so a request that waited logs once, with its whole time."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return
        attempt_receive = receive
        waits: Dict[str, float] = {}
        attempts = 0
        try:
            for _ in range(MAX_WAITS):
                attempts += 1
                pending = await self._attempt(scope, attempt_receive, send)
                if pending is None:
                    return
                started = time.monotonic()
                try:
                    await asyncio.wait_for(pending.wait_async(), WAIT_TIMEOUT_S)
                except asyncio.TimeoutError:
                    logger.warning(
                        "build_wait: a build ran past %.0f s; %s waits on a thread",
                        WAIT_TIMEOUT_S,
                        _route(scope),
                    )
                    break
                finally:
                    waits[pending.name] = waits.get(pending.name, 0.0) + time.monotonic() - started
                attempt_receive = _replay(receive)
            else:
                logger.warning(
                    "build_wait: %s waited out %d builds; it waits on a thread",
                    _route(scope),
                    MAX_WAITS,
                )
            attempts += 1
            await self.app(scope, _replay(receive), send)
        finally:
            if waits:
                logger.info(
                    "build_wait %s %s: %d attempts, %.1f s parked: %s",
                    scope.get("method"),
                    _route(scope),
                    attempts,
                    sum(waits.values()),
                    _waits_text(waits),
                )

    async def _attempt(self, scope: Any, receive: Any, send: Any) -> Optional[perf_cache.Flight]:
        """Run the request once: ``None`` when it answered, else the build it must wait for.
        Decided by what :func:`perf_cache.wait_for` recorded, not by the exception's shape: a
        BaseHTTPMiddleware inside turns a BuildPending into an exception group, and an answer
        made from one (a 500) is not sent."""
        with perf_cache.yielding() as state:
            sending = False

            async def guarded(message: Any) -> None:
                nonlocal sending
                if message["type"] == "http.response.start":
                    if state.pending is not None:
                        return
                    sending = True
                    state.stop()
                if sending:
                    await send(message)

            try:
                await self.app(scope, receive, guarded)
            except BaseException:  # noqa: BLE001 - re-raised unless a build is pending
                if state.pending is None or sending:
                    raise
            if sending or state.pending is None:
                return None
            return state.pending


def _route(scope: Any) -> str:
    """The matched route's template (``/api/app/items/{item_id}``), never the raw path, which
    carries ids. The router sets it on the scope as it matches; no match yet: ``unmatched``."""
    route = scope.get("route")
    return str(getattr(route, "path", None) or "unmatched")


def _waits_text(waits: Dict[str, float]) -> str:
    """``name seconds`` per build in the order first waited on, at most :data:`LOGGED_BUILDS`."""
    names = list(waits)
    text = ", ".join(f"{name} {waits[name]:.1f}" for name in names[:LOGGED_BUILDS])
    rest = names[LOGGED_BUILDS:]
    if rest:
        text += f", +{len(rest)} more {sum(waits[name] for name in rest):.1f}"
    return text


def _replay(receive: Any) -> Any:
    """The request again: its (empty) body once, then the real channel, which reports a
    disconnect. A body still on the real channel, which an attempt that parked before reading it
    left there, is dropped: handed on after the replayed one, a FileResponse's disconnect listener
    raised "Unexpected message received: http.request" and the file was cut short (every parked
    /api/app/artwork rerun on a cold api, e2e 2026-12-23)."""
    sent = False

    async def again() -> Any:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        message = await receive()
        while message["type"] == "http.request":
            message = await receive()
        return message

    return again
