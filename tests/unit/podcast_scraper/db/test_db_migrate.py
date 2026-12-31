"""``db upgrade`` as the prod migrate step runs it (ADR-169)."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, MetaData, text
from sqlalchemy.engine import make_url

from podcast_scraper.db import migrate
from podcast_scraper.db.schema import CORPUS_SCHEMA
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.extensions import load_extensions
from tests._database import worker_database_url

REPO = Path(__file__).resolve().parents[4]
VERSIONS = REPO / "src" / "podcast_scraper" / "db" / "migrations" / "versions"
CORPUS_VERSIONS = REPO / "src" / "podcast_scraper" / "db" / "migrations_corpus" / "versions"


@pytest.fixture
def url() -> str:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    return found


def test_a_migrating_role_that_owns_the_schema_but_cannot_create_in_the_database(url: str) -> None:
    """Prod: infra pre-creates ``player``/``operator``/``shared``/``corpus`` owned by
    ``migrator``, which does not hold CREATE on the database. ``CREATE SCHEMA IF NOT EXISTS``
    needs that privilege even when the schema exists, so ``upgrade`` must only create a schema
    that is missing."""
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    role = f"migrator_{os.getpid()}"
    database = make_url(normalize_url(url)).database
    migrator_url = make_url(normalize_url(url)).set(username=role, password="migrator")
    try:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
            conn.execute(text("DROP SCHEMA IF EXISTS shared CASCADE"))
            conn.execute(text("DROP SCHEMA IF EXISTS corpus CASCADE"))
            conn.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD 'migrator'"))
            conn.execute(text("CREATE SCHEMA operator AUTHORIZATION " + role))
            conn.execute(text("CREATE SCHEMA shared AUTHORIZATION " + role))
            conn.execute(text("CREATE SCHEMA corpus AUTHORIZATION " + role))
            can_create = conn.execute(
                text("SELECT has_database_privilege(:r, :d, 'CREATE')"), {"r": role, "d": database}
            ).scalar()
        assert can_create is False, "the scenario needs a role without CREATE on the database"

        rendered = migrator_url.render_as_string(hide_password=False)
        migrate.upgrade(rendered, "operator")

        current, head = migrate.status(rendered, "operator")
        assert current == head
        assert migrate.shared_status(rendered)[0] == migrate.head_revision("shared")
        assert migrate.corpus_status(rendered)[0] == migrate.head_revision("corpus")
    finally:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
            conn.execute(text("DROP SCHEMA IF EXISTS shared CASCADE"))
            conn.execute(text("DROP SCHEMA IF EXISTS corpus CASCADE"))
            conn.execute(text(f"DROP ROLE IF EXISTS {role}"))
        admin.dispose()
        migrate.upgrade(url, "operator")


def test_a_missing_schema_is_still_created_for_local_and_ci(url: str) -> None:
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
        migrate.upgrade(url, "operator")
        assert migrate.status(url, "operator")[0] == migrate.head_revision()
    finally:
        admin.dispose()


@pytest.mark.parametrize("versions", [VERSIONS, CORPUS_VERSIONS], ids=["kernel", "corpus"])
def test_migrations_only_create_objects_in_the_plane(versions: Path) -> None:
    """Infra owns schemas, extensions and grants; a migration creates objects, on the schema it is
    given."""
    sources = {p.name: p.read_text() for p in versions.glob("*.py") if p.name != "__init__.py"}
    assert sources
    for name, source in sources.items():
        assert not re.search(r"create\s+(schema|extension)|\bgrant\b", source, re.I), name
        # An object names the plane it was given and no other schema.
        assert not re.search(r"\bschema=(?!schema\b)", source), name


def _child_path() -> str:
    """``PYTHONPATH`` of a CLI subprocess: this checkout's ``src`` ahead of the caller's path, so
    that it loads the installed extensions this process loads; otherwise their migration histories
    differ."""
    return os.pathsep.join(filter(None, [str(REPO / "src"), os.environ.get("PYTHONPATH")]))


def _cli(*args: str, url: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PODCAST_DATABASE_URL": url,
        "PYTHONPATH": _child_path(),
    }
    return subprocess.run(
        [sys.executable, "-m", "podcast_scraper.cli", "db", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )


def test_the_cli_entry_point_upgrades_and_reports_status(url: str) -> None:
    """The exact commands the migrate step and the stack run, in a real subprocess."""
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
    admin.dispose()

    behind = _cli("status", "--plane", "operator", url=url)
    assert behind.returncode == 2 and "current none" in behind.stdout, behind.stderr

    head = migrate.head_revision()
    shared_head = migrate.head_revision("shared")
    corpus_head = migrate.head_revision("corpus")
    up = _cli("upgrade", "--plane", "operator", url=url)
    assert up.returncode == 0, up.stderr
    assert f"plane operator: {head} (head {head})" in up.stdout
    assert f"schema shared: {shared_head} (head {shared_head})" in up.stdout
    assert f"schema corpus: {corpus_head} (head {corpus_head})" in up.stdout

    player = _cli("status", "--plane", "player", url=url)
    assert player.returncode == 0
    assert f"current {head}, head {head}" in player.stdout
    assert f"schema shared: current {shared_head}, head {shared_head}" in player.stdout
    assert f"schema corpus: current {corpus_head}, head {corpus_head}" in player.stdout


def test_status_is_behind_when_only_the_shared_schema_is_behind(url: str) -> None:
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS shared CASCADE"))
        behind = _cli("status", "--plane", "player", url=url)
        assert behind.returncode == 2
        assert "schema shared: current none" in behind.stdout
    finally:
        admin.dispose()
        migrate.upgrade_shared(url)


def test_the_cli_fails_loudly_with_no_database_url() -> None:
    env = {k: v for k, v in os.environ.items() if k != "PODCAST_DATABASE_URL"}
    env["PYTHONPATH"] = _child_path()
    done = subprocess.run(
        [sys.executable, "-m", "podcast_scraper.cli", "db", "status", "--plane", "player"],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    assert done.returncode == 1 and "PODCAST_DATABASE_URL" in done.stderr


# --- db upgrade --sql: the dry run -------------------------------------------------------------


def _sql(*args: str, url: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PODCAST_DATABASE_URL"}
    env["PYTHONPATH"] = _child_path()
    if url:
        env["PODCAST_DATABASE_URL"] = url
    return subprocess.run(
        [sys.executable, "-m", "podcast_scraper.cli", "db", "upgrade", "--sql", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )


def test_sql_for_a_fresh_plane_creates_the_plane_tables_and_nothing_in_public() -> None:
    done = _sql("--plane", "player", url=None)
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert re.search(r'CREATE TABLE "?player"?\.users \(', out)
    assert re.search(r'CREATE TABLE "?player"?\.alembic_version \(', out)
    assert re.search(r'INSERT INTO "?player"?\.alembic_version', out)
    assert "CREATE SCHEMA" not in out.upper()
    tables = [t.strip('"') for t in re.findall(r"CREATE TABLE ([^ (]+)", out)]
    # The shared schema's history runs first, then corpus's, then the plane's; nothing else.
    others = [t for t in tables if not t.startswith("player.")]
    assert [t for t in others if t.startswith("shared.")] == [
        "shared.alembic_version",
        "shared.app_releases",
        "shared.schema_history",
    ]
    assert {t.split(".")[0] for t in others} == {"shared", "corpus"}
    assert "corpus.sources" in others and "corpus.content_items" in others
    assert out.index("shared.alembic_version") < out.index("corpus.alembic_version")
    assert out.index("corpus.alembic_version") < out.index("player.alembic_version")
    # Nothing in the `public` schema: no object qualified by it and no search path set to it. The
    # word alone is data since corpus_0034 (`audience` is 'public' or 'review', RFC-138).
    assert not re.search(r'(?<![\w\'])"?public"?\.', out)
    assert not re.search(r"search_path\s*(=|TO)\s*[^;]*\bpublic\b", out, re.IGNORECASE)
    assert not re.search(r'\bSCHEMA\s+"?public"?\b', out, re.IGNORECASE)


def test_sql_against_a_plane_at_head_emits_no_ddl(url: str) -> None:
    migrate.upgrade(url, "player")
    done = _sql("--plane", "player", url=url)
    assert done.returncode == 0, done.stderr
    assert "nothing to run" in done.stdout
    assert not re.search(r"CREATE|ALTER|INSERT|DROP", done.stdout)


def test_sql_starts_from_the_plane_current_revision_and_runs_nothing(url: str) -> None:
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
            conn.execute(text("CREATE SCHEMA operator"))
        done = _sql("--plane", "operator", url=url)
        assert done.returncode == 0, done.stderr
        assert "base -> " in done.stdout and "CREATE TABLE" in done.stdout
        with admin.connect() as conn:
            tables = conn.execute(
                text("SELECT count(*) FROM pg_tables WHERE schemaname = 'operator'")
            ).scalar()
        assert tables == 0, "--sql must execute nothing"
        # --from overrides the database: from head there is nothing to run.
        head = migrate.head_revision()
        again = _sql("--plane", "operator", "--from", head, url=url)
        assert "nothing to run" in again.stdout
    finally:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
        admin.dispose()
        migrate.upgrade(url, "operator")


def test_the_emitted_sql_builds_the_same_table_the_upgrade_does(url: str) -> None:
    """The offline render is applied to an empty database and compared with the online result."""
    done = _sql("--plane", "player", url=None)
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    name = f"sqlcheck_{os.getpid()}"
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{name}"'))
        target = make_url(normalize_url(url)).set(database=name)
        scratch = create_engine(target, isolation_level="AUTOCOMMIT")
        with scratch.connect() as conn:
            conn.execute(text("CREATE SCHEMA player"))
            conn.execute(text("CREATE SCHEMA shared"))
            conn.execute(text("CREATE SCHEMA corpus"))
            conn.execute(text("CREATE EXTENSION pg_trgm"))
            raw = conn.connection.dbapi_connection
            assert raw is not None
            raw.execute(done.stdout)
            shape_sql = _shape(conn)
        scratch.dispose()
        live = create_engine(normalize_url(url))
        with live.connect() as conn:
            shape_live = _shape(conn)
        live.dispose()
        assert shape_sql == shape_live
        assert {t for (_s, t, *_rest) in shape_live["columns"]} >= {"users", "outbox", "comms"}
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def _shape(conn) -> dict[str, list[tuple]]:  # type: ignore[no-untyped-def]
    """Every column, constraint and index of the player, shared and corpus schemas."""
    return {
        "columns": conn.execute(
            text(
                "SELECT table_schema, table_name, column_name, data_type, is_nullable, "
                "column_default FROM information_schema.columns "
                "WHERE table_schema IN ('player', 'shared', 'corpus') ORDER BY 1, 2, 3"
            )
        ).all(),
        "constraints": conn.execute(
            text(
                "SELECT n.nspname, c.conname, pg_get_constraintdef(c.oid) FROM pg_constraint c "
                "JOIN pg_namespace n ON n.oid = c.connamespace "
                "WHERE n.nspname IN ('player', 'shared', 'corpus') ORDER BY 1, 2"
            )
        ).all(),
        "indexes": conn.execute(
            text(
                "SELECT schemaname, indexname, indexdef FROM pg_indexes "
                "WHERE schemaname IN ('player', 'shared', 'corpus') ORDER BY 1, 2"
            )
        ).all(),
    }


def test_the_tables_the_stores_use_are_the_tables_the_migrations_build(url: str) -> None:
    """``schema.py`` (what the stores query) and the revisions (what prod runs) must not drift."""
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    from podcast_scraper.db.schema import metadata, shared_metadata

    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            for plane in ("player", "operator"):
                conn.execute(text(f"SET search_path TO {plane}"))
                ctx = MigrationContext.configure(
                    conn,
                    opts={
                        "compare_type": True,
                        "compare_server_default": True,
                        "include_name": lambda name, kind, _parent: not (name or "").startswith(
                            "alembic_version"
                        ),
                    },
                )
                assert compare_metadata(ctx, _with_installed_modules(metadata, plane)) == [], plane
            conn.execute(text("SET search_path TO public"))
            ctx = MigrationContext.configure(
                conn,
                opts={
                    "compare_type": True,
                    "compare_server_default": True,
                    "include_schemas": True,
                    # schema_history is the kernel's table definition, written there by migrate.
                    "include_name": lambda name, kind, _parent: (
                        name == "shared"
                        if kind == "schema"
                        else name not in ("alembic_version", "schema_history")
                    ),
                },
            )
            assert compare_metadata(ctx, shared_metadata) == []
    finally:
        engine.dispose()


# --- schema_history: what each upgrade applied --------------------------------------------------


def _fresh_operator(url: str) -> None:
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS operator CASCADE"))
    finally:
        admin.dispose()


def test_an_upgrade_from_empty_writes_a_history_row_per_revision_and_a_second_writes_none(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CL_RELEASE", "b5a243d")
    monkeypatch.setenv("PODCAST_RELEASE", "sha-f493b65")
    _fresh_operator(url)
    try:
        applied = migrate.upgrade(url, "operator")
        assert applied == ["0001_users", "0002_schema_history", "0003_kernel_stores", "0004_plans"]
        rows = _kernel_rows(migrate.history_rows(url, "operator", limit=100))
        assert [r["revision"] for r in rows] == [
            "0004_plans",
            "0003_kernel_stores",
            "0002_schema_history",
            "0001_users",
        ]
        assert {r["release"] for r in rows} == {"b5a243d"}
        assert {r["release_source"] for r in rows} == {"CL_RELEASE"}
        assert all(isinstance(r["duration_ms"], int) and r["duration_ms"] >= 0 for r in rows)
        assert all(r["applied_at"] is not None for r in rows)

        assert migrate.upgrade(url, "operator") == []
        assert len(_kernel_rows(migrate.history_rows(url, "operator", limit=100))) == 4
    finally:
        migrate.upgrade(url, "operator")


def test_the_shared_schema_writes_its_own_history_once(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CL_RELEASE", "b5a243d")
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text("DROP SCHEMA IF EXISTS shared CASCADE"))
    admin.dispose()
    try:
        assert migrate.upgrade_shared(url) == ["shared_0001_app_releases"]
        rows = migrate.history_rows(url, "shared")
        assert [(r["revision"], r["release"]) for r in rows] == [
            ("shared_0001_app_releases", "b5a243d")
        ]
        # A plane upgrade after it leaves shared alone.
        migrate.upgrade(url, "player")
        assert len(migrate.history_rows(url, "shared")) == 1
    finally:
        migrate.upgrade(url, "operator")


def test_the_history_falls_back_to_the_image_release_and_names_it(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CL_RELEASE", raising=False)
    monkeypatch.setenv("PODCAST_RELEASE", "sha-f493b65")
    _fresh_operator(url)
    migrate.upgrade(url, "operator")
    row, _ = migrate.history_rows(url, "operator", limit=2)
    assert (row["release"], row["release_source"]) == ("sha-f493b65", "PODCAST_RELEASE")


def test_an_upgrade_with_no_release_set_records_null(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CL_RELEASE", raising=False)
    monkeypatch.delenv("PODCAST_RELEASE", raising=False)
    _fresh_operator(url)
    migrate.upgrade(url, "operator")
    row, *_ = migrate.history_rows(url, "operator")
    assert (row["release"], row["release_source"]) == (None, None)


def test_an_upgrade_that_stops_before_the_history_table_writes_no_rows(url: str) -> None:
    _fresh_operator(url)
    try:
        assert migrate.upgrade(url, "operator", "0001_users") == ["0001_users"]
        assert migrate.history_rows(url, "operator") == []
    finally:
        migrate.upgrade(url, "operator")


def test_the_offline_sql_creates_the_history_table_and_writes_no_rows() -> None:
    done = _sql("--plane", "player", url=None)
    assert done.returncode == 0, done.stderr
    assert re.search(r'CREATE TABLE "?player"?\.schema_history \(', done.stdout)
    assert not re.search(r"INSERT INTO \"?player\"?\.schema_history", done.stdout)


def test_status_prints_the_last_history_rows(url: str) -> None:
    _fresh_operator(url)
    try:
        assert _cli("upgrade", "--plane", "operator", url=url).returncode == 0
        out = _cli("status", "--plane", "operator", url=url)
        assert out.returncode == 0, out.stderr
        plane_part = out.stdout.split("schema shared:")[0]
        last = [str(r["revision"]) for r in migrate.history_rows(url, "operator")]
        assert last and all(revision in plane_part for revision in last)
        assert " ms" in plane_part
    finally:
        migrate.upgrade(url, "operator")


def test_status_on_a_plane_before_the_history_table_prints_no_rows(url: str) -> None:
    _fresh_operator(url)
    try:
        migrate.upgrade(url, "operator", "0001_users")
        out = _cli("status", "--plane", "operator", url=url)
        assert out.returncode == 2 and "current 0001_users" in out.stdout
        plane_part = out.stdout.split("schema shared:")[0]
        assert " ms" not in plane_part
    finally:
        migrate.upgrade(url, "operator")


def _with_installed_modules(kernel: MetaData, plane: str) -> MetaData:
    """The kernel's tables plus those of every module installed on ``plane``: an editable install
    of an extension package in the same venv migrates its tables into the test database too."""
    combined = MetaData()
    for table in kernel.tables.values():
        table.to_metadata(combined)
    for ext in load_extensions():
        if ext.database is not None and plane in ext.database.planes:
            for table in ext.database.metadata.tables.values():
                table.to_metadata(combined)
    return combined


def _kernel_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The kernel history's ``schema_history`` rows, without installed modules' rows."""
    prefixes = tuple(
        f"{ext.database.name}_" for ext in load_extensions() if ext.database is not None
    )
    return [r for r in rows if not str(r["revision"]).startswith(prefixes)]


def test_create_database_replaces_one_of_that_name_with_every_plane_at_head(url: str) -> None:
    from podcast_scraper.db.schema import CORPUS_SCHEMA
    from podcast_scraper.db.settings import PLANES

    server = os.environ["PODCAST_TEST_DATABASE_URL"]
    name = f"podcast_test_create_{os.getpid()}"
    made = migrate.create_database(server, name)
    engine = create_engine(normalize_url(made))
    try:
        with engine.begin() as conn:
            conn.execute(text(f'CREATE TABLE "{CORPUS_SCHEMA}".left_behind (x int)'))
        engine.dispose()
        assert migrate.create_database(server, name) == made
        with engine.connect() as conn:
            assert (
                conn.execute(
                    text("SELECT to_regclass(:t)"), {"t": f'"{CORPUS_SCHEMA}".left_behind'}
                ).scalar()
                is None
            )
            for schema in (*PLANES, CORPUS_SCHEMA):
                assert migrate.readiness(conn, schema)[0] == "at_head", schema
    finally:
        engine.dispose()
        admin = create_engine(normalize_url(server), isolation_level="AUTOCOMMIT")
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.mark.parametrize(
    "name",
    ["podcast", "postgres", 'podcast_test_x"; DROP DATABASE podcast; --', "acceptance_", "test_x"],
)
def test_create_database_refuses_a_name_outside_the_throwaway_ones(name: str) -> None:
    with patch.object(migrate, "create_engine", side_effect=AssertionError("nothing connects")):
        with pytest.raises(ValueError, match="throwaway"):
            migrate.create_database("postgresql://u:p@127.0.0.1:1/postgres", name)


def _corpus_at_0033(url: str) -> None:
    """The corpus one step behind prod's lock: corpus_0034 alters ``content_items``."""
    from alembic import command

    migrate.upgrade_corpus(url)
    engine = create_engine(normalize_url(url))
    with engine.connect() as conn:
        command.downgrade(migrate._config(CORPUS_SCHEMA, conn), "corpus_0033_reimport_storage")
        conn.commit()
    engine.dispose()


def _corpus_version(url: str) -> str | None:
    return migrate.corpus_status(url)[0]


class _Reader:
    """A second session holding ACCESS SHARE on ``content_items``, as an API read in an open
    transaction does: corpus_0034's ``ALTER TABLE`` waits for it."""

    def __init__(self, url: str) -> None:
        self.engine = create_engine(
            normalize_url(url), connect_args={"application_name": "lock-holder-test"}
        )
        self.conn = self.engine.connect()
        self.conn.execute(text(f'LOCK TABLE "{CORPUS_SCHEMA}".content_items IN ACCESS SHARE MODE'))
        self.pid = self.conn.execute(text("SELECT pg_backend_pid()")).scalar()

    def release(self) -> None:
        if not self.conn.closed:
            self.conn.rollback()
            self.conn.close()
        self.engine.dispose()


def _upgrade_in_thread(url: str) -> tuple[threading.Thread, dict[str, object]]:
    done: dict[str, object] = {}

    def run() -> None:
        try:
            done["applied"] = migrate.upgrade_corpus(url)
        except Exception as exc:  # noqa: BLE001 - the test reads what the upgrade raised
            done["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, done


@pytest.fixture
def short_lock_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(migrate, "LOCK_TIMEOUT_MS", 200, raising=False)
    monkeypatch.setattr(migrate, "LOCK_RETRY_BACKOFF_S", (0.2, 0.2, 0.2), raising=False)


def test_a_held_table_lock_times_the_upgrade_out_and_it_retries_until_released(
    url: str, short_lock_waits: None, caplog: pytest.LogCaptureFixture
) -> None:
    """Batch 3, the lock wait limit: the upgrade gives up a lock it cannot get within
    ``LOCK_TIMEOUT_MS`` (readers queue behind a waiting ALTER), rolls back and tries again."""
    _corpus_at_0033(url)
    reader = _Reader(url)
    try:
        with caplog.at_level(logging.WARNING, logger=migrate.__name__):
            thread, done = _upgrade_in_thread(url)
            time.sleep(0.5)
            reader.release()
            thread.join(10)
        assert not thread.is_alive()
        assert "error" not in done, done
        assert done["applied"] == [
            "corpus_0034_audience",
            "corpus_0035_entity_type_counts",
            "corpus_0036_operations_readers",
            "corpus_0037_segments_commercial",
            "corpus_0038_documents_retired",
            "corpus_0039_document_kinds",
            "corpus_0040_job_kind",
            "corpus_0041_written_kinds",
            "corpus_0042_support_score",
            "corpus_0043_evidence_where",
            "corpus_0044_job_skipped",
            "corpus_0045_identity_evidence",
            "corpus_0046_identifier_claims",
            "corpus_0047_identity_decisions",
            "corpus_0049_job_missed",
            "corpus_0050_item_rollbacks",
            "corpus_0051_theme_embeddings",
        ]
        assert any("lock_timeout" in r.getMessage() for r in caplog.records), caplog.text
    finally:
        reader.release()
        migrate.upgrade_corpus(url)


def test_a_lock_never_released_fails_naming_the_holder_and_leaves_the_schema(
    url: str, short_lock_waits: None
) -> None:
    _corpus_at_0033(url)
    reader = _Reader(url)
    try:
        thread, done = _upgrade_in_thread(url)
        thread.join(5)
        assert not thread.is_alive(), "the upgrade is still waiting on the lock"
        error = done.get("error")
        assert isinstance(error, migrate.LockWaitExhausted), done
        assert f"pid {reader.pid}" in str(error)
        assert "lock-holder-test" in str(error)
        assert _corpus_version(url) == "corpus_0033_reimport_storage"
    finally:
        reader.release()
        thread.join(30)
        migrate.upgrade_corpus(url)
