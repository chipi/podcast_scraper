"""Process-scoped pool of search-index handles (ADR-099, #995).

Opening a LanceDB backend — ``lancedb.connect`` + opening the segment/insight/aux
tables + loading their IVF-PQ (vector) and FTS (BM25) index readers — costs ~0.8 s on a
99-episode corpus; the actual query on a *warm* table is ~7 ms. The serving path used to
construct a fresh ``LanceDBBackend`` per query (``hybrid_search``) and reload the vector
store per query (``corpus_search``), paying the open cost every time. That is the
"open a database per request" anti-pattern.

This module caches one **warm** handle per index directory and reuses it for the life of
the process, rebuilding only when the on-disk index changes (directory mtime). Handles
are built under a lock and the LanceDB read tables are pre-opened before publication, so
concurrent borrowers (FastAPI's sync-handler threadpool) never trigger a cold open — which
also removes the concurrent-cold-init SIGSEGV. Once a handle exists, a change in place is
re-warmed on a background thread while requests keep the old handle: the reindex rewrites
tables as new LanceDB versions (#1206), so the old handle stays readable, and the rebuild
no longer lands on a request (prod 2026-12-23: a search 11.3 s, an MCP call 20 s). A
directory that was deleted and recreated is still rebuilt on the request, since the old
handle's files are gone. The LanceDB-only / no_index contract
(ADR-098) is unchanged; pooling applies to whichever backend the caller selects.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

logger = logging.getLogger(__name__)

# LanceDB read tables to pre-open when warming a backend (see LanceDBBackend.TABLES).
_LANCE_TIERS: Tuple[str, ...] = ("segment", "insight", "aux")

_lock = threading.Lock()
# resolved index path -> (freshness_token, dir identity, handle)
_lance_pool: Dict[str, Tuple[float, Tuple[int, int], Any]] = {}
# resolved index path -> the background re-warm building its next handle
_rewarms: Dict[str, threading.Thread] = {}
# bumped by clear() so a re-warm in flight never republishes into a cleared pool
_generation = 0


def _freshness_token(index_dir: Path) -> float:
    """Cheap change signal: the index directory's mtime.

    A (re)index via ``cli index-two-tier`` / ``cli index`` rewrites the directory, bumping
    its mtime, which invalidates the cached handle. A stat per call is sub-microsecond.
    Schema-version bumps are handled separately by the caller's ``lance_index_is_stale``
    guard (we never get here for a stale-schema index).
    """
    try:
        return os.path.getmtime(index_dir)
    except OSError:
        return -1.0


def _dir_identity(index_dir: Path) -> Tuple[int, int]:
    """(device, inode): a rewrite in place keeps it, a deleted and recreated dir does not."""
    try:
        st = os.stat(index_dir)
    except OSError:
        return (-1, -1)
    return (st.st_dev, st.st_ino)


def _prewarm_lance(backend: Any) -> None:
    """Open the read tables so the search path is read-only on the backend's table cache."""
    opener = getattr(backend, "_open_if_exists", None)
    if not callable(opener):
        return
    for tier in _LANCE_TIERS:
        try:
            opener(tier)
        except Exception as exc:  # noqa: BLE001 - a missing tier table is fine (opened lazily)
            logger.debug("index_pool: prewarm tier %s skipped: %s", tier, exc)


def _build_warm(build: Callable[[], Any]) -> Any:
    backend = build()
    _prewarm_lance(backend)
    return backend


def _rewarm(
    key: str, token: float, ident: Tuple[int, int], build: Callable[[], Any], generation: int
) -> None:
    try:
        backend = _build_warm(build)
    except Exception as exc:  # noqa: BLE001 - the old handle keeps serving; the next call retries
        logger.warning("index_pool: re-warm of %s failed, keeping the old handle: %s", key, exc)
        backend = None
    with _lock:
        _rewarms.pop(key, None)
        if backend is not None and generation == _generation:
            _lance_pool[key] = (token, ident, backend)
            logger.info("index_pool: re-warmed LanceDB backend for %s", key)


def get_lance_backend(index_dir: str | os.PathLike[str], build: Callable[[], Any]) -> Any:
    """Return a warm, cached ``LanceDBBackend`` for *index_dir*, rebuilt on index change.

    *build* constructs a fresh backend (injected so this module stays free of the lancedb
    import). The returned backend has its read tables pre-opened. Only the first open, and
    the first after the directory was replaced, builds on the calling thread.
    """
    path = Path(index_dir)
    key = str(path.resolve())
    token = _freshness_token(path)
    cached = _lance_pool.get(key)
    if cached is not None and cached[0] == token:
        return cached[2]
    ident = _dir_identity(path)
    with _lock:
        cached = _lance_pool.get(key)  # re-check: another thread may have built it
        if cached is not None and cached[0] == token:
            return cached[2]
        if cached is not None and cached[1] == ident:
            if key not in _rewarms:
                worker = threading.Thread(
                    target=_rewarm,
                    args=(key, token, ident, build, _generation),
                    name="index-pool-rewarm",
                    daemon=True,
                )
                _rewarms[key] = worker
                worker.start()
            return cached[2]
        backend = _build_warm(build)
        _lance_pool[key] = (token, ident, backend)
        logger.info("index_pool: warmed LanceDB backend for %s", key)
        return backend


def wait_for_rewarms(timeout: float) -> bool:
    """Join the re-warms in flight; True when none is left. For tests and shutdown."""
    with _lock:
        workers = list(_rewarms.values())
    for worker in workers:
        worker.join(timeout)
    with _lock:
        return not _rewarms


def clear() -> None:
    """Drop all pooled handles. For tests and explicit reindex hooks."""
    global _generation
    with _lock:
        _generation += 1
        _lance_pool.clear()
