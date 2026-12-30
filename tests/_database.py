"""Test database support (ADR-169): one throwaway database per pytest process, kernel and corpus
tables emptied after every test.

``PODCAST_TEST_DATABASE_URL`` points at a Postgres server (``make test-db-up`` starts one and
prints the line to export). Each pytest process (each xdist worker) creates its own database on it,
so parallel workers never truncate each other's rows, upgrades every plane to head, and points the
engine registry at it. With no URL set nothing here connects: a test that needs app state fails
with the "start the test database" message from ``DatabaseSettings.from_env``.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg.types.json  # noqa: F401
import pytest
import sqlalchemy.dialects.postgresql.psycopg  # noqa: F401
from sqlalchemy import (
    create_engine,
    event,
    exists,
    Integer,
    literal,
    select,
    Table,
    text,
    union_all,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Engine
from sqlalchemy.sql.expression import table as table_clause, TableClause

from podcast_scraper.db import (
    engines as _engines,
    init_engines,
    migrate,
    PLANES,
    reset_engines,
    rw_engine,
)
from podcast_scraper.db.migrate import with_kernel
from podcast_scraper.db.schema import app_releases, corpus_metadata, corpus_revision, metadata
from podcast_scraper.db.settings import DatabaseSettings, normalize_url

# Bound at import, not inside the cleanup: a test that strips podcast_scraper from sys.modules
# would otherwise make the cleanup re-import a second copy of the extensions module, whose
# Extension class an installed extension's cached EXTENSION is not an instance of.
from podcast_scraper.extensions import load_extensions

# ``psycopg.types.json`` and ``sqlalchemy.dialects.postgresql.psycopg`` are imported at the top
# because they load lazily, on the first JSONB bind. If that bind happens inside a test's
# ``patch.dict(sys.modules, …)`` window, the window's exit evicts them, the next use re-imports
# them, and psycopg no longer knows the new ``Jsonb`` class ("cannot adapt type 'Jsonb'"). This
# module is imported at collection (tests/conftest.py), before any window opens.


ENV_TEST_URL = "PODCAST_TEST_DATABASE_URL"

_state: dict[str, str] = {}


def _database_name() -> str:
    # The xdist controller is this worker's parent; a plain run is its own controller. Two pytest
    # runs against one server (unit + integration side by side) must not drop each other's database.
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    controller = os.getppid() if worker else os.getpid()
    return f"podcast_test_{controller}_{worker or 'main'}"


#: Every test empties its tables, so they shrink and autovacuum truncates them, holding ACCESS
#: EXCLUSIVE while it does. Common's CI cancelled a statement at its 5 s limit while autovacuum
#: truncated that database's tables (job 149001370746, batch 3 item 7); the wait is inferred, so
#: every lock wait past `deadlock_timeout` (1 s) is logged to confirm or rule it out next time.
_WORKER_SETTINGS = {"vacuum_truncate": "off", "log_lock_waits": "on"}


def _create_worker_database(base_url: str) -> str:
    name = _database_name()
    rendered = migrate.create_database(base_url, name)
    admin = create_engine(normalize_url(base_url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            for setting, value in _WORKER_SETTINGS.items():
                conn.execute(text(f'ALTER DATABASE "{name}" SET {setting} = {value}'))
    finally:
        admin.dispose()
    _state["admin_url"] = base_url
    _state["name"] = name
    return rendered


def worker_database_url() -> str | None:
    """The per-process test database URL, created and migrated on first use; None without a URL."""
    base = os.environ.get(ENV_TEST_URL, "").strip()
    if not base:
        return None
    if "url" not in _state:
        _state["url"] = _create_worker_database(base)
    return _state["url"]


def _qualified(table: Table, plane: str | None = None) -> TableClause:
    return table_clause(table.name, schema=table.schema or plane)


@functools.lru_cache(maxsize=None)
def _probe_sql(listed: tuple[tuple[str, str], ...]) -> str:
    """``SELECT i`` for each listed table that holds a row. Built in Core, so the dialect quotes
    each name, and compiled once per list: building it took 5.8 ms against the join's 0.02 ms,
    after every one of the unit suite's ~14,500 tests (D21)."""
    probe = union_all(
        *(
            select(literal(i, Integer)).where(exists().select_from(table_clause(n, schema=s)))
            for i, (s, n) in enumerate(listed)
        )
    )
    return str(probe.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


def empty_kernel_tables() -> None:
    """Empty every kernel table and every installed module's tables that exist in each plane
    (a module table with no foreign key to ``users`` would otherwise outlive the test)."""
    from podcast_scraper import perf_cache

    # A rebuild a test queued (a stale_ok read) runs on the background builder, and its build
    # imports a corpus through the rows harness: emptied under it, the tables keep half an import
    # and the next test reads it (test_harness_rebuilds).
    if not perf_cache.wait_for_rebuilds():
        raise AssertionError(
            "a perf-cache rebuild still runs after 30 s: the tables stay as they are"
        )
    # An app's lifespan starts the search warm-up on a daemon thread nothing joins; its search
    # reads rows and imports the corpus it serves, so it can still be writing when the TRUNCATE
    # below takes its locks (a deadlock on the worker database, 2026-12-30).
    import threading

    for thread in threading.enumerate():
        if thread.name == "search-warmup":
            thread.join(30)
            if thread.is_alive():
                raise AssertionError("the search warm-up still runs after 30 s: the tables stay")
    modules = [ext.database for ext in load_extensions() if ext.database is not None]
    # One TRUNCATE, not a DELETE per table: a DELETE leaves the table files at their peak size
    # (the worker databases set vacuum_truncate off), and Player CI's 2 GB tmpfs ran out (run
    # 50920496321). TRUNCATE gives the files back. It names every table at once, so foreign keys
    # among them need no order. Sequences carry on, as after a DELETE (no RESTART IDENTITY).
    # CASCADE: a test that stubs extension discovery (test_discovery_runs_once_per_process) is torn
    # down while the stub holds, so a module's table that references users (identity_mcp_tokens)
    # is not in the list, and TRUNCATE refuses users without it, empty or not. A DELETE got by only
    # because that table had no rows. CASCADE empties it with users; the list is otherwise closed,
    # so CASCADE adds nothing on any other run (corpus_revision has no foreign keys).
    names: list[TableClause] = []
    with rw_engine().begin() as conn:
        for plane in PLANES:
            for module in modules:
                if plane not in module.planes:
                    continue
                for table in with_kernel(module.metadata).sorted_tables:
                    if table.name in module.metadata.tables and _exists(conn, plane, table.name):
                        names.append(_qualified(table, plane))
            names.extend(_qualified(table, plane) for table in metadata.sorted_tables)
        names.append(_qualified(app_releases))
        # corpus_0007 seeds corpus_revision's one row, which stays: a test starts from that row,
        # not from none. Its revision is never reset, so the catalog token (item count, newest
        # ``updated_at``, revision) moves when the next test imports the same corpus again, whose
        # item ids are new.
        names.extend(
            _qualified(table)
            for table in corpus_metadata.sorted_tables
            if table is not corpus_revision
        )
        # Only the tables that hold rows: a TRUNCATE of all of them cost ~36 ms a test against
        # DELETE's ~5 ms, run after every one of the unit suite's ~14,500 tests, and #2804's
        # test-unit hit its 25-minute timeout at 71% (job 157476929940). One probe finds them.
        listed = list({(t.schema, t.name): t for t in names}.values())
        probe = _probe_sql(tuple((str(t.schema), t.name) for t in listed))
        held = [listed[i] for (i,) in conn.execute(text(probe))]
        if held:
            quote = conn.dialect.identifier_preparer.format_table
            conn.execute(text("TRUNCATE " + ", ".join(map(quote, held)) + " CASCADE"))
    # In-process memory of what the emptied tables held (imported here: the server modules are
    # heavy and the window comment above applies to them too).
    from podcast_scraper.server import app_outbox_store, app_release_store

    app_release_store.clear_cache()
    app_outbox_store.reset_purge_clock()


@contextmanager
def captured_statements() -> Iterator[list[tuple[str, bool]]]:
    """Every statement any engine runs while the block is open: ``(sql, ran_in_autocommit)``."""
    seen: list[tuple[str, bool]] = []

    def grab(conn: Any, cursor: Any, statement: str, *_a: Any) -> None:
        autocommit = bool(conn.connection.driver_connection.autocommit)
        seen.append((" ".join(statement.split()), autocommit))

    event.listen(Engine, "before_cursor_execute", grab)
    try:
        yield seen
    finally:
        event.remove(Engine, "before_cursor_execute", grab)


def database_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # A developer's real database must never be what a test talks to.
    for var in (
        "PODCAST_DATABASE_URL",
        "PODCAST_DATABASE_RO_URL",
        "PODCAST_DATABASE_CORPUS_RO_URL",
        "PODCAST_DB_PLANE",
    ):
        monkeypatch.delenv(var, raising=False)
    url = worker_database_url()
    if url is None:
        yield
        return
    settings = DatabaseSettings(rw_url=url, ro_url=url)
    if _engines.engines_open() and _engines.current_settings() != settings:
        reset_engines()
    init_engines(settings)
    yield
    if _engines.engines_open():
        empty_kernel_tables()


def served_from_rows_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test serves the corpus from rows, as prod and stage do: the flag is on and the
    ``corpus_ro`` and ``pipeline_rw`` engines open on this process's test database.

    Inert without ``PODCAST_TEST_DATABASE_URL``. Per test, over the monkeypatch, so a test's own
    ``setenv`` or ``delenv`` wins and is undone: a test of the upgrade path over files, or one
    that a missing URL must fail, unsets the variables itself.
    """
    from podcast_scraper.db.settings import (
        ENV_CORPUS_RO_URL,
        ENV_PIPELINE_RW_URL,
        ENV_SERVED_FROM_ROWS,
    )

    url = worker_database_url()
    if url is None:
        yield
        return
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    yield


def drop_worker_database() -> None:
    """Session end: dispose the engines and drop this process's database."""
    reset_engines()
    name = _state.pop("name", None)
    admin_url = _state.pop("admin_url", None)
    _state.pop("url", None)
    if not name or not admin_url:
        return
    admin = create_engine(normalize_url(admin_url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


def register_user(user_id: str, **fields: object) -> None:
    """Insert (idempotently) a user row under a FIXED id, for tests that name their user.

    The store derives ids from ``(provider, subject)``; a test that wants a literal id (and no
    handle) writes the row directly. Stores that gate on "the account exists" then see it.
    """
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from podcast_scraper.db.schema import users

    values: dict[str, object] = {"provider": "test", "subject": user_id, **fields}
    with rw_engine().begin() as conn:
        conn.execute(pg_insert(users).values(user_id=user_id, **values).on_conflict_do_nothing())


def _exists(conn: object, plane: str, table: str) -> bool:
    found = conn.execute(  # type: ignore[attr-defined]
        text("SELECT to_regclass(:name)"), {"name": f'"{plane}".{table}'}
    ).scalar()
    return found is not None


def _empty_job_tables(url: str) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM corpus.jobs"))
            conn.execute(text("DELETE FROM corpus.ingestion_runs"))
    finally:
        engine.dispose()


def job_store_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give the job registry (``corpus.jobs``) this process's test database, empty before and
    after: the registry refuses without ``PODCAST_DATABASE_PIPELINE_RW_URL``. A test that opts
    out sets nothing and gets ``JobStoreNotConfigured``."""
    url = worker_database_url()
    if url is None:
        yield
        return
    from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL

    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    _empty_job_tables(url)
    yield
    _empty_job_tables(url)
