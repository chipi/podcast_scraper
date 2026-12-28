"""Central in-process cache for perf-sensitive, index/corpus-derived reads.

One place for the mtime-token-keyed caches that back the api's hot read paths
(search index stats, digest topic bands, catalog rows / feeds). Previously each
call site hand-rolled its own ``dict + lock + mtime token + clear()``; this
consolidates them so the caching **strategy lives in one place** and every cache
gets consistent invalidation + stats.

Freshness model — an entry self-invalidates when its **token** changes:

* :func:`lance_mtime` — the LanceDB index dir mtime; bumps on **reindex**.
* :func:`corpus_mtime` — the corpus run-summary mtime; bumps on **ingest**.

Pick the token that matches what the cached value derives from (index vs corpus).

In-memory only today. This module is the single seam to add file / TTL / LRU
strategies later without touching any call site. Per-namespace hit/miss/size
stats are exposed via :func:`stats` (surfaced at ``GET /api/ops/cache-stats``).

Not for: warm-handle pools that do more than store a value (``search.index_pool``
pre-opens LanceDB tables; ``corpus_graph`` builds graphs) — those stay bespoke.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, Iterator, Optional, Tuple

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
# namespace -> { key -> (token, value) }
_STORE: Dict[str, Dict[Hashable, Tuple[float, Any]]] = {}
# namespace -> [hits, misses, build_seconds_total, stale_served, inline_builds, background_builds,
# failed_builds] — build time lets stats() report whether the cache is actually EARNING its keep
# (time saved on hits) vs just being overhead; where builds ran lets a test assert that requests
# after a warm built nothing.
_STATS: Dict[str, list] = {}
_INLINE_BUILDS, _BACKGROUND_BUILDS, _FAILED_BUILDS = 4, 5, 6
_BUILDER_NAME = "perf-cache-rebuild"
# namespace -> { key -> the items not public when its value was built, as the caller that started
# the build read them before it (no extra read) }; None when unknown or served from files.
_BUILT_HIDDEN: Dict[str, Dict[Hashable, Optional[frozenset]]] = {}
# Stale rebuilds queued: flight key -> what was hidden when the caller queued it.
_QUEUED_HIDDEN: Dict[Tuple[str, Hashable, float], Any] = {}
# (namespace, key, token) -> set when the build in progress for it finishes (single-flight).
_IN_FLIGHT: Dict[Tuple[str, Hashable, float], "Flight"] = {}
# depth > 0 on a thread inside fresh(): no stale values for it.
_FRESH = threading.local()
# The last outermost fresh() block id handed out, under _LOCK.
_BLOCKS = [0]
# Stale rebuilds queued for the one background builder, not yet started: flight key -> compute.
# A caller that needs the value now (inside fresh(), or without stale_ok) claims it and builds it
# itself, so a build that needs a key queued behind it cannot deadlock the builder.
_QUEUED: Dict[Tuple[str, Hashable, float], Callable[[], Any]] = {}
_ORDER: "queue.SimpleQueue[Tuple[str, Hashable, float]]" = queue.SimpleQueue()
_BUILDER: list[threading.Thread] = []
# :func:`clear` calls, per namespace and of the whole cache. A build started before a clear does not
# store its value: a stale rebuild still running when a test cleared the namespace stored the
# previous test's value after the clear, and the next stale_ok read served it.
_CLEARS: Dict[str, int] = {}
_CLEARS_ALL = [0]
# Served from rows, token -> the items not public at that token (:func:`note_hidden`), the last
# few. A stale value is served only while every item hidden now was hidden at its token: one built
# before an unpublish can show the show to anyone (RFC-138 §3, database 2026-12-12), whatever it
# caches. Unknown at its token, the reader waits for the current value.
_HIDDEN_AT: "OrderedDict[float, frozenset]" = OrderedDict()
_HIDDEN_KEPT = 64
_UNREAD = object()
# Hits read without _LOCK (:func:`_hit`), counted by the thread that read them, each in its own
# dict: namespace -> [generation, hits]. Only its thread writes it, so no count is lost; a count
# from before a clear() is left out of stats() by its generation. Registered under _LOCK.
_HIT_COUNTS = threading.local()
_HIT_SHARDS: list[Dict[str, list]] = []
_MISSED = object()


class Flight(threading.Event):
    """A build in progress: set when it ends, however it ends. A thread waits on it as on any
    event; a coroutine awaits :meth:`wait_async`, which holds no thread while it waits."""

    def __init__(self, name: str = "unnamed") -> None:
        super().__init__()
        #: What is being built (a perf_cache namespace): ``server.build_wait`` logs the builds a
        #: request waited on by it.
        self.name = name
        self._async_lock = threading.Lock()
        self._async_waiters: list[Tuple[asyncio.AbstractEventLoop, "asyncio.Future[None]"]] = []

    def set(self) -> None:
        """Set, and wake every coroutine awaiting :meth:`wait_async`, each on its own loop."""
        with self._async_lock:
            super().set()
            waiters, self._async_waiters = self._async_waiters, []
        for loop, future in waiters:
            loop.call_soon_threadsafe(_resolve, future)

    async def wait_async(self) -> None:
        """Return once set; at once when already set."""
        loop = asyncio.get_running_loop()
        future: "asyncio.Future[None]" = loop.create_future()
        with self._async_lock:
            if self.is_set():
                return
            self._async_waiters.append((loop, future))
        await future


def _resolve(future: "asyncio.Future[None]") -> None:
    """On the waiter's loop: a cancelled waiter's future is left alone."""
    if not future.done():
        future.set_result(None)


class BuildPending(BaseException):
    """Raised inside :func:`yielding` where a caller would wait on another thread's build: the
    request gives its worker thread back, awaits :attr:`flight` and runs again
    (``server.build_wait``). Not an ``Exception``, so an ``except Exception`` fallback does not
    answer from a half-read instead."""

    def __init__(self, flight: Flight) -> None:
        super().__init__("a build this read needs is in progress on another thread")
        self.flight = flight


class _Yielding:
    """The request's switch: on until its response starts. Shared, not copied, by the worker
    threads that copy the request's context, so turning it off reaches them. ``pending`` is the
    build its last :class:`BuildPending` named: what the request awaits whatever became of the
    exception on its way out (a BaseHTTPMiddleware wraps it in an exception group beside "No
    response returned.")."""

    __slots__ = ("on", "pending")

    def __init__(self) -> None:
        self.on = True
        self.pending: Optional[Flight] = None

    def stop(self) -> None:
        """The response has started: waits from here on block as before."""
        self.on = False


_YIELDING: "contextvars.ContextVar[Optional[_Yielding]]" = contextvars.ContextVar(
    "perf_cache_yielding", default=None
)


@contextmanager
def yielding() -> Iterator[_Yielding]:
    """Inside this block a wait on another thread's build raises :class:`BuildPending` instead.
    For a request (``server.build_wait``): a thread blocked on a build held one of the 40 worker
    threads every sync route needs, and on a cold api every one of them was (load gate
    2026-12-23: /version, which reads nothing, took a 26-45 s median). Background builds, the
    warmer, and anything after the response started still wait."""
    state = _Yielding()
    token = _YIELDING.set(state)
    try:
        yield state
    finally:
        _YIELDING.reset(token)


def wait_for(flight: Flight) -> None:
    """Wait for ``flight``, or raise :class:`BuildPending` inside :func:`yielding` before the
    response started: for a caller with its own single-flight build (Player's Mine pages)."""
    state = _YIELDING.get()
    if not flight.is_set() and state is not None and state.on:
        state.pending = flight
        raise BuildPending(flight)
    flight.wait()


def note_hidden(token: float, hidden: frozenset) -> None:
    """Record the items not public at ``token`` (``catalog_cache.hidden_items``)."""
    with _LOCK:
        _HIDDEN_AT[token] = hidden
        _HIDDEN_AT.move_to_end(token)
        while len(_HIDDEN_AT) > _HIDDEN_KEPT:
            _HIDDEN_AT.popitem(last=False)


def _hidden_now() -> Optional[frozenset]:
    """The ids of the items not public now, read never stale; ``None`` served from files, where
    nothing has an audience. Call without ``_LOCK`` held: it reads through this cache."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if not corpus_served_from_rows():
        return None
    from podcast_scraper.server.catalog_cache import hidden_items

    return hidden_items()


def _may_serve_stale(token: float, hidden: Optional[frozenset], built: Optional[frozenset]) -> bool:
    """Whether a value cached under ``token`` may be served stale while ``hidden`` is what is not
    public now: only when every item hidden now was hidden when it was built. ``built`` is what
    the value recorded at its build (:data:`_BUILT_HIDDEN`); without one, what was noted at its
    token. A cache whose token is not the catalog's (a hash, a file's time) has nothing noted at
    its token, so before the build record every reader of it waited for each rebuild (player-api,
    2026-12-22). Call with ``_LOCK`` held."""
    if hidden is None:
        return True
    then = built if built is not None else _HIDDEN_AT.get(token)
    return then is not None and hidden <= then


def _generation(namespace: str) -> Tuple[int, int]:
    """Call with ``_LOCK`` held."""
    return _CLEARS_ALL[0], _CLEARS.get(namespace, 0)


def _ns(namespace: str) -> Dict[Hashable, Tuple[float, Any]]:
    store = _STORE.get(namespace)
    if store is None:
        store = {}
        _STORE[namespace] = store
        _STATS[namespace] = [0, 0, 0.0, 0, 0, 0, 0]
    return store


def _hit(namespace: str, key: Hashable, token: float) -> Any:
    """The value stored for ``(namespace, key)`` at ``token``, read without ``_LOCK``; else
    :data:`_MISSED`.

    An entry is a ``(token, value)`` tuple, stored and replaced whole by one dict assignment, and
    a namespace's dict is dropped whole by :func:`clear`. On CPython (3.12 here, with the GIL; a
    free-threaded build locks each dict operation) a reader sees the entry before or after a
    store, never part of one, as it would by taking the lock just before or after it. Only an
    exact hit is read here: a stale value is checked against what is hidden now, under the lock.
    """
    store = _STORE.get(namespace)
    if store is None:
        return _MISSED
    hit = store.get(key)
    if hit is None or hit[0] != token:
        return _MISSED
    return hit[1]


def _count_hit(namespace: str) -> None:
    """Count a hit :func:`_hit` read, on this thread's own counts."""
    shard: Optional[Dict[str, list]] = getattr(_HIT_COUNTS, "shard", None)
    if shard is None:
        shard = {}
        _HIT_COUNTS.shard = shard
        with _LOCK:
            _HIT_SHARDS.append(shard)
    generation = _CLEARS_ALL[0], _CLEARS.get(namespace, 0)
    counted = shard.get(namespace)
    if counted is None or counted[0] != generation:
        shard[namespace] = [generation, 1]
    else:
        counted[1] += 1


def _hits_read_without_lock(namespace: str) -> int:
    """Call with ``_LOCK`` held."""
    generation = _generation(namespace)
    total = 0
    for shard in _HIT_SHARDS:
        counted = shard.get(namespace)
        if counted is not None and counted[0] == generation:
            total += counted[1]
    return total


def cache_peek(namespace: str, key: Hashable, token: float) -> Any:
    """The cached value for ``(namespace, key)`` if its token matches, else ``None``.

    A lock-free read for callers that guard an EXPENSIVE ``compute()`` behind their own
    single-flight lock: peek first, and only contend for that lock on a genuine miss. Without it a
    warm caller would queue behind whoever is currently building.

    Counts as neither a hit nor a miss — the caller's own :func:`get_or_compute` records the
    outcome, and double-counting would make the hit rate meaningless. ``None`` is indistinguishable
    from a cached ``None``; no caller stores one, and the cost of getting that wrong is one extra
    compute, not a wrong answer.
    """
    value = _hit(namespace, key, token)
    return None if value is _MISSED else value


@contextmanager
def fresh() -> Iterator[None]:
    """Inside this block every :func:`get_or_compute` returns a value for the CURRENT token.

    For the cache warmer, whose job is building current values, and for every ``compute()`` (it
    runs inside one), so a value cached under a new token is never built from a stale input.
    """
    depth = getattr(_FRESH, "depth", 0)
    if not depth:
        with _LOCK:
            _BLOCKS[0] += 1
            _FRESH.block = _BLOCKS[0]
    _FRESH.depth = depth + 1
    try:
        yield
    finally:
        _FRESH.depth = depth


def in_fresh() -> bool:
    """Whether this thread is inside :func:`fresh`."""
    return bool(getattr(_FRESH, "depth", 0))


def fresh_block() -> int:
    """The id of this thread's outermost :func:`fresh` block, 0 outside one: a token read once in
    a block holds for the reads after it there, since every input the block reads afterwards is
    at least as new as that token."""
    return getattr(_FRESH, "block", 0) if in_fresh() else 0


def get_or_compute(
    namespace: str,
    key: Hashable,
    token: float,
    compute: Callable[[], Any],
    *,
    stale_ok: bool = False,
) -> Any:
    """Return the cached value for ``(namespace, key)`` when its stored token
    matches *token*; otherwise call *compute*, store, and return it.

    ``compute()`` runs OUTSIDE the lock (it may be slow / do IO). SINGLE-FLIGHT: a caller that
    misses while another is already building the same ``(namespace, key, token)`` waits for that
    build instead of starting its own. Duplicates looked harmless for a 100 ms build, but the
    corpus digest's cold build is seconds of embedding-model and LanceDB warm-up, and on the
    2026-10-03 deploys every retry of the post-deploy smoke started another one: the duplicates
    starved each other (api at 160-180% CPU) and the first answer took 131 s against ~17 s alone,
    so the smoke's digest probe never passed on a cold api. If the build raises, waiters fall
    back to computing themselves.

    ``stale_ok``: when the entry holds an OLDER token's value, return that value at once and queue
    the current one for the background builder, unless the caller is inside :func:`fresh`. One
    builder, not a thread per key: several rebuilds at once competed with the requests they were
    meant to spare. For corpus-wide caches the warmer rebuilds after each ingest: an ingest
    invalidates all of them at the same moment, and requests that arrived before the warmer
    rebuilt them each built several in turn, 8-10 s for Home's burst on a prod-shaped corpus
    against 1.6 s warm (2026-11-13), and 14.4 s for one /your-week on prod (2026-11-07).

    Not a value from before an item became not public (:data:`_HIDDEN_AT`): the caller waits for
    the current one instead.

    A hit takes no lock (:func:`_hit`): only a miss, a stale value or a build does.
    """
    value = _hit(namespace, key, token)
    if value is not _MISSED:
        _count_hit(namespace)
        return value
    flight_key = (namespace, key, token)
    hidden: Any = _UNREAD
    while True:
        with _LOCK:
            store = _ns(namespace)
            hit = store.get(key)
            if hit is not None and hit[0] == token:
                _STATS[namespace][0] += 1
                return hit[1]
            stale = stale_ok and hit is not None and not getattr(_FRESH, "depth", 0)
            unread = stale and hidden is _UNREAD
            built = _BUILT_HIDDEN.get(namespace, {}).get(key)
            if stale and not unread and hit is not None and _may_serve_stale(hit[0], hidden, built):
                _STATS[namespace][3] += 1
                if flight_key not in _IN_FLIGHT:
                    _STATS[namespace][1] += 1
                    _IN_FLIGHT[flight_key] = Flight(namespace)
                    _QUEUED[flight_key] = compute
                    _QUEUED_HIDDEN[flight_key] = hidden
                    _ORDER.put(flight_key)
                    _ensure_builder()
                return hit[1]
            in_flight = None if unread else _IN_FLIGHT.get(flight_key)
            if in_flight is not None and _QUEUED.pop(flight_key, None) is not None:
                done = in_flight  # queued, not started: build it here rather than wait on it
                queued_hidden = _QUEUED_HIDDEN.pop(flight_key, None)
                if hidden is _UNREAD:
                    hidden = queued_hidden
                break
            if in_flight is None and not unread:
                _STATS[namespace][1] += 1
                done = Flight(namespace)
                _IN_FLIGHT[flight_key] = done
                break
        if in_flight is None:
            hidden = _hidden_now()  # outside the lock: it reads through this cache
            continue
        wait_for(in_flight)
        with _LOCK:
            hit = _ns(namespace).get(key)
            if hit is not None and hit[0] == token:
                _STATS[namespace][0] += 1
                return hit[1]
            if flight_key in _IN_FLIGHT:
                continue  # another waiter already took over the build, or it is queued
            _STATS[namespace][1] += 1
            done = Flight(namespace)
            _IN_FLIGHT[flight_key] = done
            break  # the build we waited on failed: compute ourselves
    # What was hidden when this caller decided to build, read before the build reads its rows; not
    # read (nothing was cached, or no stale value was allowed): unknown, and no stale is served
    # from the value unless its token was noted (:data:`_HIDDEN_AT`).
    built_hidden = None if hidden is _UNREAD else hidden
    return _build(namespace, key, token, compute, flight_key, done, built_hidden)


def _build(
    namespace: str,
    key: Hashable,
    token: float,
    compute: Callable[[], Any],
    flight_key: Tuple[str, Hashable, float],
    done: Flight,
    built_hidden: Optional[frozenset],
) -> Any:
    try:
        with _LOCK:
            generation = _generation(namespace)
            _ns(namespace)
            background = threading.current_thread().name == _BUILDER_NAME
            _STATS[namespace][_BACKGROUND_BUILDS if background else _INLINE_BUILDS] += 1
        started = time.perf_counter()
        try:
            with fresh():
                value = compute()
        except BuildPending:
            raise  # not a failure: the build waits for another one and runs again
        except BaseException:
            with _LOCK:
                _ns(namespace)
                _STATS[namespace][_FAILED_BUILDS] += 1
            raise
        elapsed = time.perf_counter() - started
        with _LOCK:
            if _generation(namespace) == generation:
                _ns(namespace)[key] = (token, value)
                _BUILT_HIDDEN.setdefault(namespace, {})[key] = built_hidden
                _STATS[namespace][2] += elapsed
        return value
    finally:
        with _LOCK:
            _IN_FLIGHT.pop(flight_key, None)
        done.set()


def _ensure_builder() -> None:
    """Start the background builder if it is not running. Call with ``_LOCK`` held."""
    if _BUILDER and _BUILDER[0].is_alive():
        return
    thread = threading.Thread(target=_builder_loop, name=_BUILDER_NAME, daemon=True)
    _BUILDER[:] = [thread]
    thread.start()


def _builder_loop() -> None:
    while True:
        flight_key = _ORDER.get()
        with _LOCK:
            compute = _QUEUED.pop(flight_key, None)
            hidden = _QUEUED_HIDDEN.pop(flight_key, None)
            done = _IN_FLIGHT.get(flight_key)
        if compute is None or done is None:
            continue  # a caller that needed it now claimed it
        namespace, key, token = flight_key
        try:
            _build(namespace, key, token, compute, flight_key, done, hidden)
        except Exception:  # noqa: BLE001 - the stale value keeps serving; the next caller retries
            logger.warning("perf_cache: background rebuild of %s failed", namespace, exc_info=True)


def wait_for_rebuilds(timeout: float = 30.0) -> bool:
    """Block until no build is queued or in progress; ``False`` if *timeout* passed first.

    For tests and tools that change the corpus and then need the rebuilt values, which stale
    readers only see once the background builder has finished.
    """
    deadline = time.monotonic() + timeout
    while True:
        with _LOCK:
            pending = list(_IN_FLIGHT.values())
        if not pending:
            return True
        for event in pending:
            if not event.wait(max(0.0, deadline - time.monotonic())):
                return False


def clear(namespace: str | None = None) -> None:
    """Drop one namespace, or the whole cache when *namespace* is None.

    For tests and explicit ingest/reindex hooks; caches also self-invalidate via
    their token, so this is belt-and-suspenders.
    """
    with _LOCK:
        if namespace is None:
            _STORE.clear()
            _BUILT_HIDDEN.clear()
            _STATS.clear()
            _HIDDEN_AT.clear()
            _CLEARS_ALL[0] += 1
        else:
            _STORE.pop(namespace, None)
            _BUILT_HIDDEN.pop(namespace, None)
            _STATS.pop(namespace, None)
            _CLEARS[namespace] = _CLEARS.get(namespace, 0) + 1


def stats() -> Dict[str, Dict[str, Any]]:
    """Per-namespace cache health snapshot.

    Beyond hit/miss/size, reports whether the cache is EARNING its keep: ``avg_build_ms`` is a
    miss's compute cost, and ``est_saved_seconds`` (= hits × avg build) is the wall-clock saved by
    not recomputing on hits. High hit rate + high ``avg_build_ms`` = paying off; low hit rate + low
    ``avg_build_ms`` = ~free overhead to drop — "helping or hurting?" without a profiler.
    """
    with _LOCK:
        out: Dict[str, Dict[str, Any]] = {}
        for ns, counters in _STATS.items():
            hits, misses, build_s = counters[0], counters[1], counters[2]
            hits += _hits_read_without_lock(ns)
            total = hits + misses
            avg_build_s = (build_s / misses) if misses else 0.0
            out[ns] = {
                "hits": hits,
                "misses": misses,
                "entries": len(_STORE.get(ns, {})),
                "hit_rate_pct": round(100.0 * hits / total, 1) if total else 0.0,
                "build_seconds_total": round(build_s, 3),
                "avg_build_ms": round(avg_build_s * 1000.0, 1),
                "est_saved_seconds": round(hits * avg_build_s, 2),
                "stale_served": counters[3],
                # Where builds ran: on the calling thread (a request, or a warmer), on the
                # background builder (a stale value served meanwhile), and how many raised.
                "inline_builds": counters[_INLINE_BUILDS],
                "background_builds": counters[_BACKGROUND_BUILDS],
                "failed_builds": counters[_FAILED_BUILDS],
            }
        return out


def lance_mtime(lance_dir: Path | str) -> float:
    """Reindex signal: the LanceDB index dir mtime (mirrors ``search.index_pool``)."""
    try:
        return os.path.getmtime(lance_dir)
    except OSError:
        return -1.0


#: Files every out-of-band writer of corpus ARTIFACTS touches (see :func:`corpus_mtime`).
_CONTENT_STAMP_NAMES = (
    "corpus_run_summary.json",
    "corpus_manifest.json",
    "upgrade_ledger.json",
    "corpus_edges_stamp.json",
)

#: The identity ledger. Its own write must move the token the projections key on, so
#: person pages and the KG index pick up a rebuilt ledger without a restart.
_IDENTITY_LEDGER_NAME = "identity_ledger.json"


def corpus_mtime(root: Path | str) -> float:
    """Ingest signal: the corpus run-summary mtime (rewritten each run), falling
    back to the manifest, then the corpus dir mtime. Includes the identity ledger.

    Served from rows there are no such files, and this token would never move: it is the
    catalog's row token instead (item rows written, or a row migration's revision bump). It is a
    hash, not a time, so a caller compares it for equality only. It is reused within one request
    or :func:`fresh` block only, so a write reaches these caches from the next request; with the
    database down the read raises, as every rows reader does."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if corpus_served_from_rows():
        from podcast_scraper.server.catalog_cache import catalog_token

        return catalog_token()
    return _stamp_mtime(Path(root), _CONTENT_STAMP_NAMES + (_IDENTITY_LEDGER_NAME,), True)


def corpus_content_mtime(root: Path | str) -> float:
    """:func:`corpus_mtime` without the identity ledger: the state of the corpus CONTENT.

    The ledger records this as the corpus it was built from. A token that included the ledger
    could never match after the ledger is written. For the same reason it never falls
    back to the corpus root's own mtime, which the ledger write moves: a corpus with none of the
    stamp files has no content mtime (-1), and staleness then rests on the kg count.
    """
    return _stamp_mtime(Path(root), _CONTENT_STAMP_NAMES, False)


def _stamp_mtime(root: Path, names: tuple, fall_back_to_root: bool) -> float:
    """MAX mtime over ``names`` under ``root``; else the root's mtime (if allowed), else -1."""
    stamps = []
    for name in names:
        try:
            # callers pass a validated corpus root (platform anchor or _resolve_corpus output);
            # name is a constant; getmtime only stats it for the cache token.
            # codeql[py/path-injection] -- validated corpus root + constant filename (Type 1).
            stamps.append(os.path.getmtime(root / name))
        except OSError:
            continue
    if stamps:
        # MAX, not first-found. A corpus MIGRATION rewrites `*.kg.json` and the upgrade ledger and
        # touches neither run-summary nor manifest (#2065 advisor S6), so tokening on the first
        # file present left every projection serving pre-migration roles until the next ingest or
        # a process restart — the KG entity index, the catalog, momentum person-roles (the exact
        # field m0009 changes), top-persons and the per-artifact loader. An operator who migrated
        # and then looked at the app would see nothing change and conclude it had done nothing.
        #
        # `corpus_edges_stamp.json` is the same hole one path over: `search enrich-edges` rewrites
        # gi.json — SPOKEN_BY, the edges insight attribution reads — and is neither an ingest nor
        # a migration, so it moved none of the three names above. Every out-of-band writer of
        # corpus artifacts needs a name in THIS tuple; adding one is the price of not silently
        # serving stale projections.
        return max(stamps)
    if not fall_back_to_root:
        return -1.0
    try:
        # codeql[py/path-injection] -- same validated corpus root; getmtime stats only (Type 1).
        return os.path.getmtime(root)
    except OSError:
        return -1.0
