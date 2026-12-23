"""A GET that would wait on another thread's build waits without a worker thread.

Every sync route runs on one of anyio's 40 worker threads. On a cold api the threads blocked on
builds others were running (perf_cache single-flight, Player's Mine pages) until all 40 were, and
up to 1,179 requests queued behind them for a thread: /version, which reads nothing, answered in
a 26-45 s median (load gate, player-api sha-79e4178, 2026-12-23).

Under this middleware a request runs inside :func:`perf_cache.yielding`: where it would wait it
raises :class:`perf_cache.BuildPending` instead, the middleware awaits the build on the event loop
and runs the request again. Only GET and HEAD, which read: running one twice is safe. Once the
response has started the request waits as before.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from podcast_scraper import perf_cache

logger = logging.getLogger(__name__)

#: Builds a request may wait out before it runs once more, waiting on threads as before: each
#: wait is a build that finished, so a request that needs more than this many is a loop.
MAX_WAITS = 50
#: One build awaited longer than this: run once more and wait on a thread (the old behaviour).
WAIT_TIMEOUT_S = 300.0


def _pending(exc: BaseException) -> Optional[perf_cache.BuildPending]:
    """The :class:`BuildPending` ``exc`` is, or the one it groups alone (a task group's)."""
    if isinstance(exc, perf_cache.BuildPending):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        match, rest = exc.split(perf_cache.BuildPending)
        if match is not None and rest is None:
            leaf: BaseException = match
            while isinstance(leaf, BaseExceptionGroup):
                leaf = leaf.exceptions[0]
            return leaf if isinstance(leaf, perf_cache.BuildPending) else None
    return None


class BuildWaitMiddleware:
    """Pure ASGI. Inside the access log, so a request that waited logs once, with its whole time."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return
        started = False

        async def guarded(message: Any) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                state.stop()
            await send(message)

        attempt_receive = receive
        for _ in range(MAX_WAITS):
            with perf_cache.yielding() as state:
                try:
                    await self.app(scope, attempt_receive, guarded)
                    return
                except BaseException as exc:  # noqa: BLE001 - re-raised unless it is ours
                    pending = _pending(exc)
                    if pending is None or started:
                        raise
            try:
                await asyncio.wait_for(pending.flight.wait_async(), WAIT_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning(
                    "build_wait: a build ran past %.0f s; %s waits on a thread",
                    WAIT_TIMEOUT_S,
                    scope.get("path"),
                )
                break
            attempt_receive = _replay(receive)
        else:
            logger.warning(
                "build_wait: %s waited out %d builds; it waits on a thread",
                scope.get("path"),
                MAX_WAITS,
            )
        await self.app(scope, _replay(receive), send)


def _replay(receive: Any) -> Any:
    """The request again: its (empty) body once, then the real channel, which reports a
    disconnect."""
    sent = False

    async def again() -> Any:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return await receive()

    return again
