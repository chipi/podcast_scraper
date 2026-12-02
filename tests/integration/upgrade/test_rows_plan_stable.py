"""A rows migration's plan is a fact about the corpus, not about when it was imported: two imports
of one corpus into two databases give equal dry-run plans. The gate measures its plan on a clone
imported once, prod's run measures it on prod's own import; a plan that hashed the columns the
database stamps on write (``created_at``, ``updated_at``) differed on every item read (dry0066,
2026-12-02: 3,552 items, exit 4)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import pytest
from sqlalchemy import (
    BigInteger,
    Column,
    create_engine,
    DateTime,
    func,
    MetaData,
    select,
    Table,
    Text,
    text,
)
from sqlalchemy.engine import Engine

from podcast_scraper.db import migrate
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_migrations,
    job_leases,
    jobs,
    migration_receipts,
    migration_runs,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade import rows as rows_mod
from podcast_scraper.upgrade.migrations import m0063_podcasting_tags as m0063
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowContext,
    RowMigration,
    RowResult,
    run_migration,
)
from tests.integration.upgrade.test_m0063_podcasting_tags import (
    _corpus as _corpus_0063,
    _doc,
    _feed,
    CHANNEL,
    ITEMS,
)

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

#: What the run writes about itself, not what the import made: its ledger, receipts, and the
#: corpus lease it holds while it runs (a random holder, an expiry from the clock).
_BOOKKEEPING = {
    corpus_migrations.name,
    migration_runs.name,
    migration_receipts.name,
    job_leases.name,
    jobs.name,
}


@pytest.fixture
def two_databases() -> Iterator[Tuple[str, str]]:
    """Two fresh databases, so the surrogate ids two equal imports draw are equal too."""
    base = os.environ.get("PODCAST_TEST_DATABASE_URL", "").strip()
    if not base:
        pytest.skip("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    tag = f"{os.getpid()}_{os.environ.get('PYTEST_XDIST_WORKER', 'main')}"
    names = [f"podcast_test_plan_{tag}_{side}" for side in ("a", "b")]
    urls = [migrate.create_database(base, name) for name in names]
    yield urls[0], urls[1]
    admin = create_engine(normalize_url(base), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            for name in names:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


class ReadEveryRow(RowMigration):
    """Reads every corpus row through ``ctx.rows`` and writes nothing: its plan's inputs are the
    hash of every row an import made, the input of any rows migration (0065 and 0066 included)."""

    id = "9101_test_read_every_row"
    to_version = "9.1.1"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        for table in corpus_metadata.sorted_tables:
            if table.name in _BOOKKEEPING or not table.primary_key.columns:
                continue
            pk = [c.name for c in table.primary_key.columns]
            for row in ctx.conn.execute(select(*table.primary_key.columns)):
                ctx.rows.get(table.name, **dict(zip(pk, row)))
        return RowResult(message="read")


def _plan(migrator: Engine, migration: RowMigration, **options: Any) -> List[Dict[str, Any]]:
    outcome = run_migration(migrator, migration, dry_run=True, options=options)
    with migrator.connect() as c:
        plan: List[Dict[str, Any]] = c.execute(
            select(migration_runs.c.plan).where(migration_runs.c.run_id == outcome.run_id)
        ).scalar_one()
    return plan


def _stamps(engine: Engine) -> List[Any]:
    with engine.connect() as c:
        return c.execute(
            select(content_items.c.created_at).order_by(content_items.c.natural_id)
        ).all()


def _plans_of_two_imports(
    urls: Tuple[str, str],
    tmp_path: Path,
    load: Callable[[Engine, Path], Dict[str, Any]],
    migration: RowMigration,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    plans, stamps = [], []
    for side, url in zip("ab", urls):
        engine = create_engine(normalize_url(url))
        migrator = migrator_engine(url)
        try:
            options = load(engine, tmp_path / side)
            stamps.append(_stamps(engine))
            plans.append(_plan(migrator, migration, **options))
        finally:
            migrator.dispose()
            engine.dispose()
    # The premise: the two imports stamped their rows at different times.
    assert stamps[0] and stamps[0] != stamps[1]
    return plans[0], plans[1]


def _load_0063(monkeypatch: pytest.MonkeyPatch) -> Callable[[Engine, Path], Dict[str, Any]]:
    class _Resp:
        content = _feed(CHANNEL, ITEMS)

        def close(self) -> None:
            pass

    monkeypatch.setattr("podcast_scraper.rss.downloader.fetch_url", lambda *a, **k: _Resp())

    def load(engine: Engine, here: Path) -> Dict[str, Any]:
        docs = [_doc("guid-1", "ep-1", "Listed"), _doc("guid-2", "ep-2", "Plain")]
        _corpus_0063(engine, here / "corpus", docs)
        snap = here / "snap"
        m0063.snapshot_feeds(engine, snap)
        return {"feed_snapshot": str(snap)}

    return load


def test_two_imports_of_one_corpus_give_equal_plans_for_any_row_read(
    two_databases: Tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _load_0063(monkeypatch)
    a, b = _plans_of_two_imports(two_databases, tmp_path, load, ReadEveryRow())
    assert a and sum(len(row["inputs"]) for row in a) > 2
    assert a == b


def test_two_imports_of_one_corpus_give_equal_plans_for_0063(
    two_databases: Tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _load_0063(monkeypatch)
    a, b = _plans_of_two_imports(two_databases, tmp_path, load, m0063.PodcastingTagsMigration())
    assert a and all(row["inputs"] for row in a)
    assert a == b


def test_two_imports_of_one_corpus_give_equal_plans_for_0055(
    two_databases: Tuple[str, str], tmp_path: Path
) -> None:
    pytest.importorskip("lancedb")
    from podcast_scraper.upgrade.migrations.m0055_seed_embeddings_from_lance import (
        SeedEmbeddingsFromLanceMigration,
    )
    from tests.integration.upgrade.test_m0055_seed_embeddings import _as_the_file_build_left_it
    from tests.integration.search.test_two_tier_rows import _corpus as _corpus_0055

    def load(engine: Engine, here: Path) -> Dict[str, Any]:
        root, lance = here / "corpus", here / "search" / "lance"
        _corpus_0055(engine, root)
        _as_the_file_build_left_it(engine, root, lance)
        return {"search_index": str(lance)}

    a, b = _plans_of_two_imports(two_databases, tmp_path, load, SeedEmbeddingsFromLanceMigration())
    assert a and all(row["counts"] for row in a)
    assert a == b


def test_an_input_is_named_by_its_natural_key_where_its_table_has_one(
    two_databases: Tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _load_0063(monkeypatch)
    a, _b = _plans_of_two_imports(two_databases, tmp_path, load, ReadEveryRow())
    names = {name for row in a for name in row["inputs"]}
    assert {'content_items:["ep-1"]', 'content_items:["ep-2"]'} <= names
    assert not [n for n in names if n.startswith("content_items:[") and '"' not in n]


def test_the_write_set_is_every_column_the_database_stamps_on_write(
    two_databases: Tuple[str, str],
) -> None:
    """Read from the live catalog, so a clock column a revision adds that the schema module does
    not declare the same way, or a trigger that stamps one, fails here."""
    clocks = [f"%{clock}%" for clock in rows_mod.CLOCKS]
    engine = create_engine(normalize_url(two_databases[0]))
    try:
        with engine.connect() as c:
            stamped = {
                (r.table_name, r.column_name)
                for r in c.execute(
                    text("""
                    SELECT table_name, column_name FROM information_schema.columns
                    WHERE table_schema = 'corpus' AND column_default ILIKE ANY(:clocks)
                    """),
                    {"clocks": clocks},
                )
            }
            triggers = c.execute(text("""
                    SELECT c.relname, t.tgname, p.prosrc
                    FROM pg_trigger t
                    JOIN pg_class c ON c.oid = t.tgrelid
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    JOIN pg_proc p ON p.oid = t.tgfoid
                    WHERE n.nspname = 'corpus' AND NOT t.tgisinternal
                    ORDER BY 1, 2
                    """)).all()
    finally:
        engine.dispose()
    derived = {
        (t.name, col)
        for t in corpus_metadata.sorted_tables
        for col in rows_mod.write_set(t)
    }
    # Alembic's own schema_history lives in the schema too; no migration reads it.
    declared = {t.name for t in corpus_metadata.sorted_tables}
    assert stamped and derived == {(t, c) for t, c in stamped if t in declared}
    # The query sees triggers: corpus_0005's and corpus_0024's on entities, neither a clock.
    assert {(r[0], r[1]) for r in triggers} >= {
        ("entities", "entities_canonical_default"),
        ("entities", "entities_canonical_is_canonical"),
    }
    clocked = [(r[0], r[1]) for r in triggers if any(k in r[2].lower() for k in rows_mod.CLOCKS)]
    assert clocked == [], f"a trigger stamps a column the write set cannot see: {clocked}"


def test_a_clock_default_in_any_form_and_an_onupdate_are_in_the_write_set() -> None:
    """A column someone adds with a clock default is left out of the hash whichever way it is
    spelled; a plain default is not."""
    probe = Table(
        "probe",
        MetaData(),
        Column("id", BigInteger, primary_key=True),
        Column("a", DateTime(timezone=True), server_default=func.now()),
        Column("b", DateTime(timezone=True), server_default=text("CURRENT_TIMESTAMP")),
        Column("c", DateTime(timezone=True), server_default=text("clock_timestamp()")),
        Column("d", DateTime(timezone=True), onupdate=func.now()),
        Column("e", Text, server_default=text("'x'")),
        Column("f", DateTime(timezone=True)),
    )
    assert rows_mod.write_set(probe) == {"a", "b", "c", "d"}
