"""Tests keep their file corpora; the catalog reads rows (r-intents).

The catalog (``server.catalog_cache``) reads the corpus rows only. Hundreds of tests build a corpus
as files, under ``tmp_path`` or ``tests/fixtures``, and then call the catalog or a route over it.
:func:`corpus_rows_patch` makes the catalog import the corpus root it is asked for into the
per-process test database (``tests._database``) first, with the importer the cut-over uses
(``importers.corpus_items.import_corpus``), so those tests run the rows path unchanged.

The rows hold one root at a time, because the catalog reads every row: a read of another root, a
file under it written, edited or deleted since the import (its path, size and mtime), or a write by
anything else (the row token moved) empties the corpus tables, but the job and lease rows, and
imports again. ``import_corpus`` refuses a changed item rather than
updating it, so it is never asked to. A check stats the files the last walk of the root found, and
lists the tree again only when one of its directories moved or is too new to trust (``_RACY_NS``).

A corpus checked in under a ``tests/fixtures/`` directory (this repo's, or Common's or Player's) is
stamped once a session and trusted after: re-walking the tree on every catalog token read took 607
of 629 profiled seconds of one Player test (2026-12-15). So **a test must not write into a fixture
corpus**; it copies the corpus to ``tmp_path`` first. The runtime outputs below (an index build, the
jobs queue) are not counted. At the end of the session each fixture root is stamped again, and one
that moved fails the session, naming the root: the rows tests read after the write were stale.

A read that names no root (the catalog token, then a rows query) checks the root of the request
it is read in: the app's ``output_dir``, or the root the request's own reads last named. Outside a
request it checks the root imported last, on the test's own thread only: a server's background
reader, which can run on into a later test, imports nothing. A rows read that is no catalog read
(``read_connection(corpus_ro_engine())``: a graph, a keyed read, a theme count) imports the
request's root when the rows hold another, before its first statement.

The patch is session-wide, so module-scoped fixtures that read the catalog get rows too;
:func:`corpus_rows_fixture` clears the catalog caches around each test. The change check costs
token queries the API never makes: a test that counts statements wraps its measured request in
:func:`corpus_rows_settled`, which puts the API's own catalog functions back while it is open.
All three live outside ``tests/conftest.py`` so the Player's suite, which replaces public's
conftest with its own, can register and use them too.
"""

from __future__ import annotations

import fnmatch
import os
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import parse_qs

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection, Engine

from tests._database import worker_database_url

_NO_DATABASE = "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
_NAMESPACES = (
    "app_catalog_rows",
    "app_catalog_not_public",
    "app_slug_index",
    "search_rows_episode_gi",
    # stale_ok too, and keyed by cluster: they answered the earlier import's groupings to a card
    # built after this one.
    "groupings_served",
    "groupings_served_by_topic",
)
#: The API's own catalog functions, while :func:`corpus_rows_patch` replaces them.
_REAL: dict[str, Any] = {}
#: Open :func:`corpus_rows_settled` blocks: while any is, the harness's catalog functions call the
#: API's own. A flag, not a swap of the module attributes: a test's ``monkeypatch.setattr`` inside
#: the block then records the harness's function and restores it (a swap made it restore the API's,
#: and the worker imported nothing on a read for the rest of its session, test_harness_settled).
_SETTLED = [0]


#: The root the rows hold now, the stamp of its files and the token the import left: ``ensure``'s
#: memory. Reset with every test (:func:`corpus_rows_fixture`): the tables are emptied after each
#: test, and a test that read the same root with the same stamp must import it again.
_LOADED: dict[str, Optional[object]] = {"root": None, "stamp": None, "token": None}
#: The harness's import of a root, while :func:`corpus_rows_patch` is active.
_IMPORT: list[Any] = []

#: Rows ``import_corpus`` never writes; a test's job, lease and query-log rows outlive a re-import.
_KEPT = ("jobs", "job_leases", "search_queries")
#: One check-and-import at a time: a route's worker threads and the perf cache's rebuild thread
#: read the catalog at once, and two imports interleaved commit one's rows between the other's
#: deletes (a ForeignKeyViolation on ``cluster_ids``, Player's suite, 2026-11-27).
_ENSURE = threading.Lock()
#: Set while this thread imports: the import's own token read opens the ``corpus_ro`` engine, which
#: must not ask for an import.
_ENSURING = threading.local()
#: The corpus root of the request being served, while an app serves one (``serving``).
_REQUEST_ROOT: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "corpus_rows_request_root", default=None
)


#: What tests write into a fixture corpus at run time (the .gitignore rules for it): the search
#: index build's output, the e2e api's app state, the jobs queue. No import reads them, and another
#: xdist worker writes them into the same checkout: counted, the app-validation index build on one
#: worker re-imported the corpus under another's scoped-graph test, between its scope read and its
#: catalog read, so every item had a new id and a subject's node was missing (2026-12-09).
_RUNTIME_OUTPUTS = (
    "search/lance_index/",
    "search/metadata.json",
    "search/interest_index.json",
    "search/episode_fingerprints.json",
    ".app/",
    ".viewer/jobs.jsonl",
    ".viewer/jobs.jsonl.lock",
    # The index build's writer lock (9b417d98b). Missing here, it re-imported the corpus under
    # Player's re-anchor test on 2026-12-11, whose batch read then found none of the old ids.
    "search/.index-write.lock",
    "search/query_log.jsonl",
    "upgrade_ledger.json.lock",
)
#: The same, by pattern: a listener's play log, and the two enrichment files the importer skips
#: (``corpus_enrichments._corpus_files``). Any other ``enrichments/`` file is an import input.
_RUNTIME_PATTERNS = (
    "users/*/listen.jsonl",
    "enrichments/*.delta_cursor.json",
    "enrichments/*.vectors_cache.json",
    # The index writer's temp file, renamed to ``search/metadata.json`` (listed above); its leading
    # dot (``two_tier_indexer``, ``f".{name}."``) is why the prefix test above misses it.
    "search/.metadata.json.*.tmp",
)


#: ``{path relative to the root: (size, mtime_ns)}``.
Files = dict[str, tuple[int, int]]


#: A directory's mtime comes from the kernel's coarse clock: an entry added in the tick a walk read
#: it in can leave it unchanged. A walk's directories are trusted only once each is this much older
#: than the walk (git's racy-index rule); until then every check walks again.
_RACY_NS = 100_000_000
#: Each root :func:`_files` walked: when, each directory's mtime (read before it was listed), and
#: the files found. Cleared with every test (:func:`corpus_rows_fixture`).
_WALKED: dict[str, tuple[int, dict[str, int], Files]] = {}


def _runtime_output(rel: str) -> bool:
    return rel.startswith(_RUNTIME_OUTPUTS) or any(
        fnmatch.fnmatchcase(rel, p) for p in _RUNTIME_PATTERNS
    )


def _files(root: Path) -> Files:
    """Every file under ``root`` but :data:`_RUNTIME_OUTPUTS` and :data:`_RUNTIME_PATTERNS`, by
    path, size and mtime: the importer reads more than metadata (transcripts, GI and KG, artwork,
    ``search/``'s themes), and a delete or a same-mtime edit moves no newest mtime. Symlinked
    directories are not entered, as ``Path.rglob`` did not; ``os.scandir``, because pathlib's walk
    took 23.7 ms of a 714-file corpus against 1.5 ms (2027-01-01)."""
    base = os.fspath(root)
    walked_at = time.time_ns()
    dirs: dict[str, int] = {}
    files: Files = {}
    # A root that is no directory has no files, as ``rglob`` found none (a search test's ``/c``);
    # not recorded, so the next check walks it again.
    if not os.path.isdir(base):
        _WALKED.pop(base, None)
        return files
    pending = [""]
    while pending:
        rel_dir = pending.pop()
        path = os.path.join(base, rel_dir)
        dirs[rel_dir] = os.stat(path).st_mtime_ns
        with os.scandir(path) as entries:
            for entry in entries:
                rel = rel_dir + entry.name
                if entry.is_dir(follow_symlinks=False):
                    # Every file under a runtime output directory is one too.
                    if not f"{rel}/".startswith(_RUNTIME_OUTPUTS):
                        pending.append(f"{rel}/")
                elif entry.is_file() and not _runtime_output(rel):
                    stat = entry.stat()
                    files[rel] = (stat.st_size, stat.st_mtime_ns)
    _WALKED[base] = (walked_at, dirs, files)
    return files


def _known_files(root: Path) -> Files:
    """:func:`_files` of ``root``, with no listing when no directory moved since the last walk:
    each file that walk found is stat'ed instead. An entry added or removed moves its directory's
    mtime; a directory newer than :data:`_RACY_NS` at the walk could hide one, so it walks again."""
    base = os.fspath(root)
    held = _WALKED.get(base)
    if held is None:
        return _files(root)
    walked_at, dirs, known = held
    files: Files = {}
    try:
        for rel_dir, mtime in dirs.items():
            if mtime > walked_at - _RACY_NS:
                return _files(root)
            if os.stat(os.path.join(base, rel_dir)).st_mtime_ns != mtime:
                return _files(root)
        for rel in known:
            stat = os.stat(os.path.join(base, rel))
            files[rel] = (stat.st_size, stat.st_mtime_ns)
    except FileNotFoundError:
        return _files(root)
    return files


def _digest(files: Files) -> int:
    return hash(tuple(sorted(files.items())))


def _stamp(root: Path) -> int:
    """:func:`_files` of ``root`` as one number (:func:`_known_files`)."""
    return _digest(_known_files(root))


#: Each checked-in fixture root's files, taken on its first read this session (module docstring),
#: kept so a root that moved can be told file by file.
_FIXTURE_FILES: dict[str, Files] = {}
#: Their stamps.
_FIXTURE_STAMPS: dict[str, int] = {}


def _session_stamp(root: Path) -> int:
    """:func:`_stamp` of ``root``, walked once a session for a fixture corpus."""
    key = str(Path(root).resolve())
    if "/tests/fixtures/" not in f"{key}/":
        return _stamp(Path(root))
    if key not in _FIXTURE_STAMPS:
        _FIXTURE_FILES[key] = _files(Path(root))
        _FIXTURE_STAMPS[key] = _digest(_FIXTURE_FILES[key])
    return _FIXTURE_STAMPS[key]


def _moves(before: Files, after: Files) -> list[str]:
    """Each file added, removed or changed between ``before`` and ``after``, with size and mtime."""

    def at(entry: tuple[int, int]) -> str:
        return f"{entry[0]} bytes, mtime {entry[1]}"

    lines = [f"added {rel} ({at(after[rel])})" for rel in sorted(after.keys() - before.keys())]
    lines += [f"removed {rel} ({at(before[rel])})" for rel in sorted(before.keys() - after.keys())]
    for rel in sorted(before.keys() & after.keys()):
        (size, mtime), (size2, mtime2) = before[rel], after[rel]
        if (size, mtime) != (size2, mtime2):
            lines.append(f"changed {rel} ({size} -> {size2} bytes, mtime {mtime} -> {mtime2})")
    return lines


def _check_fixture_roots() -> None:
    """Fail when a fixture root's files moved since its first read: tests read stale rows after.
    The failure names each file that moved (Player's CI, 2026-12-16, had the root alone)."""
    lines: list[str] = []
    for key in sorted(_FIXTURE_STAMPS):
        now = _files(Path(key))
        if _digest(now) != _FIXTURE_STAMPS[key]:
            lines.append(key)
            lines.extend(f"  {line}" for line in _moves(_FIXTURE_FILES.get(key, {}), now))
    if lines:
        raise AssertionError(
            "a test wrote into a fixture corpus, so the rows read after it were stale (copy it to "
            "tmp_path first; tests/_corpus_rows.py):\n" + "\n".join(lines)
        )


def _empty_corpus_tables(conn: Connection) -> None:
    from podcast_scraper.db.schema import corpus_metadata, corpus_revision

    for table in reversed(corpus_metadata.sorted_tables):
        if table.name in _KEPT:
            continue
        # The revision keeps counting: reset, the next import of the same corpus would give the
        # same token (count, newest ``updated_at``, revision) with new item ids.
        if table is not corpus_revision:
            conn.execute(table.delete())


def _rebind_imported(patch: pytest.MonkeyPatch, name: str, real: Any, replacement: Any) -> None:
    """Patch ``name`` in every loaded podcast_scraper module that holds ``real``.

    A module that imported the name before this session fixture ran (routes.corpus_binary,
    public_scope: imported with the app at collection) keeps the real one, which skips connect():
    alone, such a test met an unconfigured corpus engine (batch 5 row 57)."""
    for module in list(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("podcast_scraper.")
            and getattr(module, name, None) is real
        ):
            patch.setattr(module, name, replacement)


def _query_path(scope: Any) -> Optional[str]:
    """A route's ``?path=`` when it names a directory: the corpus it reads, as the catalog's own
    reads take it."""
    named = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("path")
    return named[0] if named and Path(named[0]).is_dir() else None


def _name_request_root(root: Path) -> None:
    request = _REQUEST_ROOT.get()
    if request is not None:
        request["root"] = Path(root)


def _may_import() -> bool:
    """Whether this thread may import a corpus: the test's own thread, a request (not an app's
    lifespan) or the perf cache's rebuild thread. Any other thread is an app's background reader
    (Player's cache warmer), which can run on into a later test and read the catalog of its own
    test's corpus: it reads the rows as they are, as the token's check already has it."""
    from podcast_scraper import perf_cache

    thread = threading.current_thread()
    if thread is threading.main_thread() or thread.name == perf_cache._BUILDER_NAME:
        return True
    request = _REQUEST_ROOT.get()
    return bool(request is not None and request.get("live"))


def _request_root_to_import(loaded: dict[str, Optional[object]]) -> Optional[Path]:
    """The root of the request this thread serves when the rows hold another one, else None: not in
    a settled block, and not while this thread is importing."""
    request = _REQUEST_ROOT.get()
    if _SETTLED[0] or getattr(_ENSURING, "active", False) or request is None:
        return None
    if not request.get("live"):
        return None
    root = request["root"]
    return root if root.is_dir() and str(root.resolve()) != loaded["root"] else None


def _connect_checked(real_connect: Any, loaded: dict[str, Optional[object]], ensure: Any) -> Any:
    """``Engine.connect`` that imports the request's corpus before the ``corpus_ro`` engine opens a
    connection. Every rows read opens its connection there, however it got the engine, so the
    corpus is imported before the first one, whatever it reads (a graph, a keyed read, a theme
    count), not only before a catalog read. Once per root: a later change is the catalog token's to
    see."""
    from podcast_scraper.db import engines

    def connect_checked(engine: Engine, *args: Any, **kwargs: Any) -> Connection:
        held = engines._corpus
        wanted = _request_root_to_import(loaded) if held and engine is held[1] else None
        if wanted is not None:
            ensure(wanted)
        connection: Connection = real_connect(engine, *args, **kwargs)
        return connection

    return connect_checked


def corpus_rows_patch() -> Iterator[None]:
    """Register as a session-scoped autouse fixture."""
    from podcast_scraper import perf_cache
    from podcast_scraper.db import analyze, engines
    from podcast_scraper.db.importers.corpus_assets import import_assets
    from podcast_scraper.db.importers.corpus_items import import_corpus
    from podcast_scraper.db.settings import CorpusSettings
    from podcast_scraper.search import corpus_search
    from podcast_scraper.search.two_tier_indexer import import_search_chunks
    from podcast_scraper.server import catalog_cache

    read = catalog_cache._catalog_rows
    # The token without its hold: a test reads the rows it just imported.
    token = catalog_cache._read_token
    key_of = catalog_cache._key
    loaded = _LOADED
    # Its own engine: module-scoped fixtures read the catalog before the app engines are set up.
    writer: list[Engine] = []

    def connect() -> None:
        url = worker_database_url()
        if url is None:
            raise AssertionError(_NO_DATABASE)
        engines.init_corpus_engine(CorpusSettings(url=url))
        if not writer:
            writer.append(create_engine(url))

    def ensure(root: Path) -> None:
        _name_request_root(root)
        with _ENSURE:
            _ENSURING.active = True
            try:
                _import_if_changed(root)
            finally:
                _ENSURING.active = False

    def _import_if_changed(root: Path) -> None:
        connect()
        key = str(Path(root).resolve())
        stamp = _session_stamp(Path(root))
        if (key, stamp, token()) == (loaded["root"], loaded["stamp"], loaded["token"]):
            return
        with writer[0].begin() as conn:
            _empty_corpus_tables(conn)
            # The fixture corpora stand for published shows (RFC-138): public, not review.
            import_corpus(conn, Path(key), unlisted="public")
            import_search_chunks(conn, Path(key))
            # The corpus's art, registered in place (no assets root): the catalog's artwork
            # is the registered asset (plan row 14).
            import_assets(conn, Path(key), None)
            written = analyze.written_tables(conn)
        # As ``db import-corpus`` does after its commit: a test must not plan on the empty
        # statistics of tables it has just filled.
        with writer[0].begin() as conn:
            analyze.analyze(conn, written)
        loaded.update(root=key, stamp=stamp, token=token())
        # Every item has a new id now (a real import keeps them): a stale_ok cache entry
        # would serve rows for deleted items to a test that writes after a read (Player #93).
        for namespace in _NAMESPACES:
            perf_cache.clear(namespace)

    _IMPORT[:] = [ensure]

    def key(root: Path) -> str:
        # ``cached_catalog`` evaluates its key before its token: importing here, the token it
        # stores the rows under is the one after the import, so the next read is a hit.
        if not _SETTLED[0] and _may_import():
            ensure(root)
        return key_of(root)

    def rows(root: Path) -> list:
        if not _SETTLED[0] and _may_import():
            ensure(root)
        return read(root)

    hydrate = corpus_search._enrich_lift_and_slice

    def search_rows(filtered: Any, output_dir: Path, *args: Any, **kwargs: Any) -> Any:
        # A search hydrates its transcript hits from search_chunks: the corpus it searches is
        # imported first, as a catalog read imports it. Not in a settled block, which promises no
        # import: a test that wrote a row there would be re-imported mid-test.
        if not _SETTLED[0] and _may_import():
            ensure(Path(output_dir))
        return hydrate(filtered, output_dir, *args, **kwargs)

    # A test of the search with no corpus database restores the real one.
    search_rows.__wrapped__ = hydrate  # type: ignore[attr-defined]

    from podcast_scraper.search import two_tier_rows

    build_from_rows = two_tier_rows.build_two_tier_index_from_rows

    def index_rows(corpus_dir: Any, lance_path: Any, **kwargs: Any) -> Any:
        # The index is built from rows: the corpus a test indexes is imported first, as a catalog
        # read imports it, and built on the test database. Not in a settled block (search_rows).
        if not _SETTLED[0] and _may_import():
            ensure(Path(corpus_dir))
        return build_from_rows(corpus_dir, lance_path, engine=writer[0], **kwargs)

    # A test of the build's own database check restores the real one.
    real_build = two_tier_rows.build_index_from_corpus_rows
    index_rows.__wrapped__ = real_build  # type: ignore[attr-defined]

    real_token = catalog_cache.catalog_token

    def current_token() -> float:
        if _SETTLED[0]:
            return real_token()
        connect()
        request = _REQUEST_ROOT.get()
        if request is not None and request["root"].is_dir():
            ensure(request["root"])
        elif loaded["root"] is not None and threading.current_thread() is threading.main_thread():
            # Only the test's own thread: a server's background reader (health's held values) has
            # no request, and one still running into a later test would import over its rows.
            ensure(Path(str(loaded["root"])))
        return token()

    connect_checked = _connect_checked(Engine.connect, loaded, ensure)

    from starlette.applications import Starlette

    serve = Starlette.__call__

    async def serving(app: Any, scope: Any, receive: Any, send: Any) -> None:
        # A mounted app has no corpus of its own: the outer app's root stays.
        root = getattr(app.state, "output_dir", None)
        if root is None or _REQUEST_ROOT.get() is not None:
            return await serve(app, scope, receive, send)
        # ``live``: a request, not the app's lifespan, whose background threads run on into the
        # teardown and must not import over it (a deadlock against the tables' TRUNCATE).
        root = _query_path(scope) or root
        held = _REQUEST_ROOT.set({"root": Path(root), "live": scope.get("type") != "lifespan"})
        try:
            return await serve(app, scope, receive, send)
        finally:
            _REQUEST_ROOT.reset(held)

    _REAL.update(_key=key_of, _catalog_rows=read, catalog_token=catalog_cache.catalog_token)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(catalog_cache, "_key", key)
        patch.setattr(catalog_cache, "_catalog_rows", rows)
        patch.setattr(catalog_cache, "catalog_token", current_token)
        _rebind_imported(patch, "catalog_token", real_token, current_token)
        patch.setattr(Engine, "connect", connect_checked)
        patch.setattr(corpus_search, "_enrich_lift_and_slice", search_rows)
        patch.setattr(two_tier_rows, "build_index_from_corpus_rows", index_rows)
        patch.setattr(Starlette, "__call__", serving)
        yield
    _REAL.clear()
    _IMPORT.clear()
    for engine in writer:
        engine.dispose()
    _check_fixture_roots()


@contextmanager
def corpus_rows_settled() -> Iterator[None]:
    """While open, the catalog runs the API's own functions: no import and no change check, so a
    request reads the token once, as the API does (``catalog_cache.request_scope``). The corpus
    must already be imported (a read before the block)."""
    if not _REAL:
        raise RuntimeError("corpus_rows_settled needs corpus_rows_patch active")
    _SETTLED[0] += 1
    try:
        yield
    finally:
        _SETTLED[0] -= 1


def import_corpus(root: Path) -> None:
    """Import ``root`` into the corpus rows as the harness does, and remember it as the root the
    rows hold (``_LOADED``: its path, the stamp of its files and the token the import left). For a
    harness that must put a corpus into the database itself: a read that names no root checks the
    root remembered, so a corpus imported with the importer directly is imported over again by the
    next such read, from the root an earlier test served. Empties the corpus tables first, like
    every import of the harness; the jobs, leases and search queries stay."""
    if not _IMPORT:
        raise RuntimeError("import_corpus needs corpus_rows_patch active")
    _IMPORT[0](Path(root))


def publish_corpus(root: Path) -> None:
    """Put ``root``'s files into the corpus rows now: items, KG and GI, transcripts, enrichment
    envelopes (``enrichments/``, and an episode's beside its metadata), the groupings and the
    corpus documents (``corpus_manifest.json``, ``corpus_run_summary.json``), as the importer reads
    them. A test that writes or edits files after a read calls this before the request that must
    see them. The harness imports a root on any catalog read too; this is the read that names it,
    for a test whose request reads no catalog first (a corpus-scope envelope, the corpus documents,
    the artifact listing)."""
    from podcast_scraper.server import catalog_cache

    import_corpus(root)
    # As the API's first read after a publish: it notes what the new token hides, which a stale_ok
    # cache needs to serve its earlier value while it rebuilds (``perf_cache.note_hidden``).
    catalog_cache.hidden_items()


def write_episode(
    root: Path,
    stem: str,
    *,
    feed_id: str = "f",
    episode_id: str,
    title: str = "Episode",
    published: str = "2026-02-01T00:00:00",
    nodes: Optional[list[dict[str, Any]]] = None,
    content: Optional[dict[str, Any]] = None,
    edges: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Write the smallest episode the importer accepts: ``<root>/<stem>.metadata.json`` (the feed
    named, the episode dated) and ``<stem>.kg.json`` (schema 3.0, its ContentItem node, then
    ``nodes``; ``content`` is the metadata's ``content`` block; ``edges`` the KG's). ``stem`` is
    ``feeds/<feed>/<run>/metadata/<name>``. Returns the metadata path relative to ``root``.
    Anything thinner is refused by ``import_corpus`` and the catalog lists
    nothing (it names no source title; its KG is not schema 3.0)."""
    import json

    meta = Path(root) / f"{stem}.metadata.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(
        json.dumps(
            {
                "feed": {"feed_id": feed_id, "title": feed_id.upper()},
                "episode": {
                    "episode_id": episode_id,
                    "title": title,
                    "published_date": f"{published}Z",
                },
                **({"content": content} if content else {}),
            }
        ),
        encoding="utf-8",
    )
    item = {
        "id": f"episode:{episode_id}",
        "type": "ContentItem",
        "properties": {
            "title": title,
            "content_type": "podcast_episode",
            "source_id": f"podcast:{feed_id}",
            "feed_id": feed_id,
            "published_at": published,
        },
    }
    kg = {
        "schema_version": "3.0",
        "extraction": {
            "model_version": "test",
            "extracted_at": published,
            "document_ref": f"transcripts/{Path(stem).name}.txt",
            "variant": "raw",
        },
        "nodes": [item, *(nodes or [])],
        "edges": edges or [],
    }
    (Path(root) / f"{stem}.kg.json").write_text(json.dumps(kg), encoding="utf-8")
    return f"{stem}.metadata.json"


def serve_envelopes(monkeypatch: pytest.MonkeyPatch, envelopes: dict[str, dict]) -> None:
    """Serve ``envelopes`` (enricher id to envelope) as the published corpus builds, for one test.

    The rows keep an enricher's output as entity and pair rows that name entities and items the
    corpus has (``importers.corpus_enrichments`` refuses the rest), so an envelope of made-up
    people cannot be imported. A test of what a route or a reader does with an envelope gives it
    here: the rows' reader (``corpus_access._envelope_from_rows``) and the list of the builds
    (``enrichment_envelopes.corpus_enricher_ids``) answer from this dict, read at call time, so the
    test may fill it after. What the importer and the reassembly keep is
    ``test_db_import_enrich`` and ``test_served_from_rows_enrichments``'s."""
    from podcast_scraper import perf_cache
    from podcast_scraper.db import enrichment_envelopes
    from podcast_scraper.server import corpus_access

    def envelope_of(_root: Path, enricher_id: str) -> Optional[dict]:
        return envelopes.get(enricher_id)

    monkeypatch.setattr(corpus_access, "_envelope_from_rows", envelope_of)
    monkeypatch.setattr(
        enrichment_envelopes, "corpus_enricher_ids", lambda _conn: sorted(envelopes)
    )
    perf_cache.clear(corpus_access._ARTIFACT_NS)


def serve_episode_envelopes(monkeypatch: pytest.MonkeyPatch, envelopes: dict[str, dict]) -> None:
    """The episode-scope twin of :func:`serve_envelopes`: ``envelopes`` (enricher id to envelope)
    answer for the episode the test imported (:func:`write_episode`), whatever its item id."""
    from podcast_scraper.db import enrichment_envelopes

    monkeypatch.setattr(
        enrichment_envelopes,
        "episode_envelope",
        lambda _conn, _item_id, enricher_id: envelopes.get(enricher_id),
    )


def corpus_rows_fixture() -> Iterator[None]:
    """Register as a function-scoped autouse fixture after the database fixture."""
    from podcast_scraper import perf_cache
    from podcast_scraper.server import news_access

    _LOADED.update(root=None, stamp=None, token=None)
    _WALKED.clear()

    # Every cache namespace, not only the four an import clears: the news and groupings caches are
    # keyed by the root, and a fixture corpus is one path for every test of a file, so a former
    # test's entry would answer this test's request. The news tokens' holds go too.
    perf_cache.clear()
    news_access._HOLDS.clear()
    yield
    _LOADED.update(root=None, stamp=None, token=None)
    _WALKED.clear()
    perf_cache.clear()
    news_access._HOLDS.clear()


def every_hit_has_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a search test over an index built from synthetic segments, with no corpus to import:
    each transcript hit gets a served row, so the hit is kept and the test sees what the index
    returned. Search hydrates from ``search_chunks`` only and drops a hit with no row; that is
    ``tests/unit/podcast_scraper/search/test_search_hydrates_from_rows.py``'s to pin."""
    from podcast_scraper.search import corpus_search

    def rows(ids: list) -> list:
        return [
            {
                "natural_id": i,
                "served": 1,
                "withheld": False,
                "audience": "public",
                "text": "",
                "start_ms": None,
                "end_ms": None,
                "title": None,
                "source_title": None,
                "speakers": [],
                "speaker_names": {},
            }
            for i in ids
        ]

    monkeypatch.setattr(corpus_search, "_chunk_rows", rows)


def corpus_database_env(monkeypatch: pytest.MonkeyPatch) -> str:
    """Point a test's CLI and pipeline runs at the per-process test database, its corpus tables
    empty: as the general, pipeline and corpus-read roles at once. A run that writes the corpus
    writes its rows there, and with ``PODCAST_CORPUS_SERVED_FROM_ROWS`` set its reads come back
    from them. Returns the URL."""
    from podcast_scraper.db.settings import ENV_CORPUS_RO_URL, ENV_PIPELINE_RW_URL, ENV_URL

    url = worker_database_url()
    if url is None:
        pytest.fail(_NO_DATABASE)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
    finally:
        engine.dispose()
    for var in (ENV_URL, ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(var, url)
    return url
