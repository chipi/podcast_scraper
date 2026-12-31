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

A read token is reused within one request (:func:`request_scope`, which the app opens around
every HTTP request), so a request that reads the catalog several times pays one token query, not
one a read (the Player's round-trip budgets, 2026-11-27). It is never reused across requests:
an unpublished show or a revoked news item is gone from the very next request (database,
2026-12-18: rights and audience get no window). Inside ``fresh()``, as :func:`current_catalog`
and every cache build read, it is read once per outermost block per thread and reused there:
whatever the block reads after it is at least as new. Outside both, it is read on every call.
Either reuse ends after :data:`TOKEN_HOLD_S`, so a long request or block reads it again.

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
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from sqlalchemy import func, or_, select

from podcast_scraper import perf_cache
from podcast_scraper.content_types import catalogued_types, PODCAST_EPISODE
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.corpus_catalog import aggregate_feeds, CatalogEpisodeRow
from podcast_scraper.utils.path_validation import resolved_root

#: The content type the catalog holds: an item reader, which lists one type (RFC-139 §7 rows 1 and
#: 1a). The entity readers read its items through the catalog's rows and every other registered
#: type through its ``entity_items`` hook, so they name no type themselves.
CATALOG_TYPE = PODCAST_EPISODE
CATALOG_TYPES = frozenset({CATALOG_TYPE})
_CATALOG_NS = "app_catalog_rows"
CATALOG_LAST_RUN_NS = _CATALOG_NS
_NOT_PUBLIC_NS = "app_catalog_not_public"
_STUDIO_NS = "studio_catalog_rows"
_TOKEN_BITS = (1 << 52) - 1
#: The most seconds a read row token is reused within one request or one ``fresh()`` block.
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


_REQUEST_HOLDS: ContextVar[Optional[Dict[int, Tuple[float, float]]]] = ContextVar(
    "catalog_request_holds", default=None
)


@contextmanager
def request_scope() -> Iterator[None]:
    """One request: each :class:`_TokenHold` read inside it is reused until it ends. The app
    opens one around every HTTP request; threads the request starts copy its context, so they
    share it."""
    reset = _REQUEST_HOLDS.set({})
    try:
        yield
    finally:
        _REQUEST_HOLDS.reset(reset)


class RequestScope:
    """ASGI middleware: :func:`request_scope` around each HTTP request."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        with request_scope():
            await self.app(scope, receive, send)


class _TokenHold:
    """A token reader that reuses its answer for at most ``seconds``, within one request
    (:func:`request_scope`) or, inside ``perf_cache.fresh()``, within the same outermost block on
    the same thread; outside both it reads on every call. Never across requests. A cold
    reel-topics call read the token 212 times, nearly all inside builds (database's review R3,
    2026-12-03)."""

    def __init__(self, read: Callable[[], float], seconds: float) -> None:
        self._read = read
        self._seconds = seconds
        self._in_block = threading.local()

    def __call__(self) -> float:
        block = perf_cache.fresh_block()
        holds = None if block else _REQUEST_HOLDS.get()
        if block:
            mine = getattr(self._in_block, "held", None)
            if mine is not None and mine[0] == block and time.monotonic() - mine[1] < self._seconds:
                return float(mine[2])
        elif holds is not None:
            held = holds.get(id(self))
            if held is not None and time.monotonic() - held[0] < self._seconds:
                return held[1]
        token = self._read()
        now = time.monotonic()
        if block:
            self._in_block.held = (block, now, token)
        elif holds is not None:
            holds[id(self)] = (now, token)
        return token


_held_token = _TokenHold(lambda: _read_token(), TOKEN_HOLD_S)


def catalog_token() -> float:
    """The catalog's cache token: it changes whenever an item row is written or a row migration
    runs; reused within one request or ``fresh()`` block only (:class:`_TokenHold`)."""
    return _held_token()


def _catalog_rows(root: Path) -> list[CatalogEpisodeRow]:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_rows import catalog_from_rows

    with read_connection(corpus_ro_engine()) as conn:
        return catalog_from_rows(conn, viewer=Viewer.ADMIN)


def _not_public_items() -> frozenset[int]:
    """The ids of the items that left what a public reader is shown: a show in review's (audience
    not public) and every item an operator rolled back, whose audience stays public, so the
    audience alone let a stale value built before the rollback list it (Player's real-rollback
    test, 2026-12-31). Not every unserved item: one written unserved at import (about one news
    item in twelve is withheld) was never in any cached value, so no stale value can name it, and
    counting it would make the first readers after nearly every nightly build cold. A served item
    a re-sync later makes unusable stays outside this set."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items

    statement = select(content_items.c.item_id).where(
        or_(content_items.c.audience != "public", content_items.c.rolled_back)
    )
    with read_connection(corpus_ro_engine()) as conn:
        return frozenset(int(i) for i in conn.execute(statement).scalars())


def cached_catalog(root: Path, *, viewer: Viewer) -> list[CatalogEpisodeRow]:
    """The catalog of the served podcast items ``viewer`` may see, cached by
    :func:`catalog_token`; a fresh list copy per call. ``viewer`` has no default (RFC-138 §3).

    The catalog is served stale while it rebuilds (``stale_ok``), so its rows can be the ones
    before an unpublish or a rollback. For anyone but an admin, which items are not shown is read
    on the token, never stale (one small statement a token), and those are dropped too: the first
    read after an unpublish named the show (Player's review-show guard). ``perf_cache`` serves no
    stale value from before an item left that set, for any viewer (:func:`hidden_items`)."""
    rows = _shared_rows(root)
    if viewer.sees_review:
        return list(rows)
    return _visible(rows, not_public_items(root))


def _shared_rows(root: Path) -> list[CatalogEpisodeRow]:
    """The cached catalog itself, every item's row: shared, never changed."""
    rows: list[CatalogEpisodeRow] = perf_cache.get_or_compute(
        _CATALOG_NS, _key(root), catalog_token(), lambda: _catalog_rows(root), stale_ok=True
    )
    return rows


def _visible(rows: list[CatalogEpisodeRow], hidden: frozenset[int]) -> list[CatalogEpisodeRow]:
    """The public rows of ``rows`` but those in ``hidden``."""
    return [row for row in rows if row.audience == "public" and row.item_id not in hidden]


#: ``(root key, sees review) -> (rows, hidden, their feeds)``: the catalog and the set of items not
#: public the feeds were built from, held, not their id()s (a freed list's address can come back).
_FEEDS: Dict[Tuple[str, bool], Tuple[Any, Any, list[dict[str, Any]]]] = {}


def cached_feeds(root: Path, *, viewer: Viewer) -> list[dict[str, Any]]:
    """``aggregate_feeds(cached_catalog(root, viewer=viewer))``, built once per catalog and, for a
    viewer who does not see review, per set of items not public (read on the token, never stale).
    SHARED: callers read it and never change it. Aggregated on every call, it was 2.7 s of the GIL
    on podcasts_list in one cold load-gate pass (py-spy, 2026-12-25)."""
    rows = _shared_rows(root)
    hidden = None if viewer.sees_review else not_public_items(root)
    key = (_key(root), viewer.sees_review)
    hit = _FEEDS.get(key)
    if hit is not None and hit[0] is rows and hit[1] is hidden:
        return hit[2]
    feeds = aggregate_feeds(list(rows) if hidden is None else _visible(rows, hidden))
    _FEEDS[key] = (rows, hidden, feeds)
    return feeds


def _extension_rows(root: Path, types: Tuple[str, ...]) -> list[CatalogEpisodeRow]:
    """Every served item of ``types`` as catalog rows, cached by :func:`catalog_token`.

    An entry holds about 4 KB an item (the database's row alone is 3.7 KB, ``intents.
    gi_item_ids``). Past some tens of thousands of items Studio's routes need a slim statement of
    their own, as search did."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_rows import catalog_from_rows

    def _read() -> list[CatalogEpisodeRow]:
        with read_connection(corpus_ro_engine()) as conn:
            return catalog_from_rows(conn, viewer=Viewer.ADMIN, content_types=types)

    rows: list[CatalogEpisodeRow] = perf_cache.get_or_compute(
        _STUDIO_NS, f"{_key(root)}|{','.join(types)}", catalog_token(), _read
    )
    return rows


def studio_catalog(root: Path, *, viewer: Viewer) -> list[CatalogEpisodeRow]:
    """Studio's catalog: :func:`current_catalog`, the podcasts, and after it the items of every
    other catalogued type (``ContentType.catalogued``), each type newest first. With no such type
    it is :func:`current_catalog` itself. Only Studio's routes read it: the Player's surfaces
    keep to :func:`cached_catalog`."""
    rows = current_catalog(root, viewer=viewer)
    types = tuple(sorted(catalogued_types()))
    if not types:
        return rows
    with perf_cache.fresh():
        other = _extension_rows(root, types)
        if not viewer.sees_review:
            other = _visible(other, not_public_items(root))
    return rows + other


def not_public_items(root: Path) -> frozenset[int]:
    """The ids of the items not public or rolled back (:func:`_not_public_items`), read on
    :func:`catalog_token` and never stale: what a reader who does not see review drops from
    anything cached stale (the catalog, the slug index), whose rows can be the ones before an
    unpublish or a rollback."""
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
