"""The episode catalog for both planes, read from the corpus rows and cached by a row token.

``catalog_rows.catalog_from_rows`` builds the catalog's :class:`CatalogEpisodeRow` list from the
served items in one statement (``intents.catalog_items``), over the ``corpus_ro`` engine. There is
no file scan and no fallback: with no corpus URL a call raises ``DatabaseNotConfigured`` (r-intents;
agreed with the Player 2026-11-26, the way back is the cut-over's rollback).

The cache is the shared :mod:`podcast_scraper.perf_cache`, keyed by :func:`catalog_token`: the
count and newest ``updated_at`` of ``content_items`` and the corpus revision, in one small query.
Every writer of an item row sets ``updated_at``, and a row migration bumps the revision, so the
token moves with every change the catalog shows. The corpus revision alone would not: only corpus
migrations bump it, not an ingest.

A read token is reused for :data:`TOKEN_HOLD_S` outside :func:`perf_cache.fresh`, so a request
that reads the catalog several times pays one token query, not one a read (the Player's
round-trip budgets, 2026-11-27). A change then reaches the catalog that much later. Inside
``fresh()``, as :func:`current_catalog` and every cache build read, it is read once per outermost
block per thread and reused there for the same time: whatever the block reads after it is at
least as new.

The file era had two shapes, the cumulative scan over every run and the last run's. Rows hold one
item per episode, the import's and the writer's newest run, so both names return the same rows; the
``_last_run`` names stay so their callers need no change (the two scans returned the same 3,522
rows on snapshot-prod-20261124).

Rows are immutable (``@dataclass(frozen=True)``); callers get a shallow copy of the list, so one
that sorts or filters in place cannot corrupt the shared entry.

Who sees what (RFC-138 §3): the entry is built once over every served item, each row carrying its
audience, and :func:`cached_catalog` gives a ``Viewer.PUBLIC`` caller the ``public`` rows only.
One build and one token for both classes: a publish or an unpublish bumps the corpus revision,
which is in the token, so the next read after it is rebuilt with the new audiences.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from sqlalchemy import func, select

from podcast_scraper import perf_cache
from podcast_scraper.content_types import PODCAST_EPISODE
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow
from podcast_scraper.utils.path_validation import resolved_root

#: The content type the catalog holds: an item reader, which lists one type (RFC-139 §7 rows 1 and
#: 1a). The entity readers read its items through the catalog's rows and every other registered
#: type through its ``entity_items`` hook, so they name no type themselves.
CATALOG_TYPE = PODCAST_EPISODE
CATALOG_TYPES = frozenset({CATALOG_TYPE})
_CATALOG_NS = "app_catalog_rows"
CATALOG_LAST_RUN_NS = _CATALOG_NS
_NOT_PUBLIC_NS = "app_catalog_not_public"
_TOKEN_BITS = (1 << 52) - 1
#: Seconds a read row token is reused outside ``perf_cache.fresh()``.
TOKEN_HOLD_S = 2.0


def _key(root: Path) -> str:
    return resolved_root(root)


def _read_token() -> float:
    """The catalog's cache token: it changes whenever an item row is written or a row migration
    runs."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return token_of(conn)


def token_of(conn: Any) -> float:
    """:func:`_read_token` on ``conn``: a writer stamps what it built with the token it read."""
    from podcast_scraper.db.schema import content_items, corpus_revision

    revision = select(corpus_revision.c.revision).where(corpus_revision.c.id == 1)
    count, newest, rev = conn.execute(
        select(
            func.count(), func.max(content_items.c.updated_at), revision.scalar_subquery()
        ).select_from(content_items)
    ).one()
    return float(hash((count, newest, rev)) & _TOKEN_BITS)


class _TokenHold:
    """A token reader that reuses its last answer for ``seconds``: outside ``perf_cache.fresh()``
    across threads, inside one within the same outermost block on the same thread. A cold
    reel-topics call read the token 212 times, nearly all inside builds (database's review R3,
    2026-12-03)."""

    def __init__(self, read: Callable[[], float], seconds: float) -> None:
        self._read = read
        self._seconds = seconds
        self._held: Optional[tuple[float, float]] = None
        self._lock = threading.Lock()
        self._in_block = threading.local()

    def __call__(self) -> float:
        block = perf_cache.fresh_block()
        if block:
            mine = getattr(self._in_block, "held", None)
            if mine is not None and mine[0] == block and time.monotonic() - mine[1] < self._seconds:
                return float(mine[2])
        else:
            with self._lock:
                if self._held is not None and time.monotonic() - self._held[0] < self._seconds:
                    return self._held[1]
        token = self._read()
        now = time.monotonic()
        with self._lock:
            self._held = (now, token)
        if block:
            self._in_block.held = (block, now, token)
        return token


_held_token = _TokenHold(lambda: _read_token(), TOKEN_HOLD_S)


def catalog_token() -> float:
    """The catalog's cache token: it changes whenever an item row is written or a row migration
    runs; reused for :data:`TOKEN_HOLD_S` (:class:`_TokenHold`)."""
    return _held_token()


def _catalog_rows(root: Path) -> list[CatalogEpisodeRow]:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_rows import catalog_from_rows

    with read_connection(corpus_ro_engine()) as conn:
        return catalog_from_rows(conn, viewer=Viewer.ADMIN)


def _not_public_items() -> frozenset[int]:
    """The ids of the items whose audience is not public: a show in review's, a few."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items

    statement = select(content_items.c.item_id).where(content_items.c.audience != "public")
    with read_connection(corpus_ro_engine()) as conn:
        return frozenset(int(i) for i in conn.execute(statement).scalars())


def cached_catalog(root: Path, *, viewer: Viewer) -> list[CatalogEpisodeRow]:
    """The catalog of the served podcast items ``viewer`` may see, cached by
    :func:`catalog_token`; a fresh list copy per call. ``viewer`` has no default (RFC-138 §3).

    The catalog is served stale while it rebuilds (``stale_ok``), so its rows' audience can be the
    one before an unpublish. For anyone but an admin, which items are not public is read on the
    token, never stale (one small statement a token), and those are dropped too: the first read
    after an unpublish named the show (Player's review-show guard)."""
    rows = perf_cache.get_or_compute(
        _CATALOG_NS, _key(root), catalog_token(), lambda: _catalog_rows(root), stale_ok=True
    )
    if viewer.sees_review:
        return list(rows)
    hidden = not_public_items(root)
    return [row for row in rows if row.audience == "public" and row.item_id not in hidden]


def not_public_items(root: Path) -> frozenset[int]:
    """The ids of the items not public, read on :func:`catalog_token` and never stale: what a
    reader who does not see review drops from anything cached stale (the catalog, the slug index),
    whose rows' audience can be the one before an unpublish."""
    return hidden_items()


def hidden_items() -> frozenset[int]:
    """:func:`not_public_items`, noted under its token for ``perf_cache``, which serves no stale
    value from a token before one of these became not public."""
    token = catalog_token()
    hidden: frozenset[int] = perf_cache.get_or_compute(
        _NOT_PUBLIC_NS, "rows", token, lambda: _not_public_items()
    )
    perf_cache.note_hidden(token, hidden)
    return hidden


def cached_catalog_last_run(root: Path, *, viewer: Viewer) -> list[CatalogEpisodeRow]:
    """:func:`cached_catalog`: on rows the last run's catalog and the cumulative one are one."""
    return cached_catalog(root, viewer=viewer)


def current_catalog(root: Path, *, viewer: Viewer) -> list[CatalogEpisodeRow]:
    """:func:`cached_catalog` for the CURRENT rows, never the previous ones while it rebuilds.

    The stale answer spares the Player's cold reads after an ingest; the operator's routes need what
    the job just wrote: the Workbench refetches once after a job and showed the pre-job lists until
    reload (#2486). Waits for the rebuild instead (single-flight, so one build serves every waiter).
    """
    with perf_cache.fresh():
        return cached_catalog(root, viewer=viewer)


def current_catalog_last_run(root: Path, *, viewer: Viewer) -> list[CatalogEpisodeRow]:
    """:func:`current_catalog` (see :func:`cached_catalog_last_run`)."""
    return current_catalog(root, viewer=viewer)
