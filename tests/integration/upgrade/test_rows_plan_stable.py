"""A rows migration's plan is a fact about the corpus, not about when it was imported: two imports
of one corpus into two databases give equal dry-run plans. The gate measures its plan on a clone
imported once, prod's run measures it on prod's own import; a plan that hashed the columns the
database stamps on write (``created_at``, ``updated_at``) differed on every item read (dry0066,
2026-12-02: 3,552 items, exit 4). Nor is it a fact about the sequences: the second database's are
advanced first, as a retried import or a rehearsal leaves prod's, so the two imports draw other
surrogate ids and a plan names and hashes every reference by the referenced row's natural key."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import pytest
from sqlalchemy import (
    BigInteger,
    Column,
    create_engine,
    Date,
    DateTime,
    func,
    Integer,
    MetaData,
    select,
    SmallInteger,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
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
    _advance_sequences(urls[1], OFFSET)
    yield urls[0], urls[1]
    admin = create_engine(normalize_url(base), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            for name in names:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


#: How far the second database's sequences are advanced before its import.
OFFSET = 1000


def _advance_sequences(url: str, by: int) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as c:
            names = c.execute(
                text("SELECT sequencename FROM pg_sequences WHERE schemaname = 'corpus'")
            ).scalars()
            for name in sorted(names):
                c.execute(
                    text(f"SELECT setval('corpus.\"{name}\"', nextval('corpus.\"{name}\"') + {by})")
                )
    finally:
        engine.dispose()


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
    """The gate's plan, each row with the per-key map its ``inputs_sha256`` hashes (``inputs``),
    which the gate report keeps and the shipped outcome does not."""
    report = rows_mod.gate_report(migrator, migration, snapshot="test", options=options)
    plan: List[Dict[str, Any]] = [
        dict(row, inputs=report["plan_inputs"][row["meta"]]) for row in report["plan"]
    ]
    assert all(row["inputs_sha256"] == rows_mod._sha(row["inputs"]) for row in plan)
    return plan


def _stamps(engine: Engine) -> List[Any]:
    with engine.connect() as c:
        return list(
            c.execute(
                select(content_items.c.created_at, content_items.c.item_id).order_by(
                    content_items.c.natural_id
                )
            ).all()
        )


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
    # The premise: the two imports stamped their rows at different times, and drew other ids.
    assert stamps[0] and len(stamps[0]) == len(stamps[1])
    for (at_a, id_a), (at_b, id_b) in zip(stamps[0], stamps[1]):
        assert at_a != at_b and id_b - id_a >= OFFSET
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


#: Rows no natural key, unique key or serial-free primary key names: an identity build (its id
#: drawn, its ``published_at`` stamped by the importer) and a decision (a random uuid), named by
#: the sha256 of their content; a member names both through its references.
_IDENTITY_BUILD = """
INSERT INTO corpus.entities (natural_id, type, label, normalized_label, canonical_id)
VALUES ('person:ida-a', 'person', 'Ida A', 'ida a', 0),
       ('person:ida-b', 'person', 'Ida B', 'ida b', 0);
UPDATE corpus.entities SET canonical_id = entity_id WHERE natural_id IN ('person:ida-a', 'person:ida-b');
INSERT INTO corpus.identity_builds (rule_version, inputs, state, published_at)
VALUES ('r1', '{"rows": 2}', 'published', clock_timestamp());
INSERT INTO corpus.identity_changes
  (build_id, scope, action, subject_a, subject_b, basis, decided_by, decided_at)
SELECT b.build_id, 'person', 'merge', 'person:ida-b', 'person:ida-a', 'rule', 'test',
       '2026-12-01T00:00:00Z'
FROM corpus.identity_builds b;
INSERT INTO corpus.identity_clusters (build_id, cluster_id, scope, canonical_id, member_count)
SELECT b.build_id, e.entity_id, 'person', e.entity_id, 2
FROM corpus.identity_builds b, corpus.entities e WHERE e.natural_id = 'person:ida-a';
INSERT INTO corpus.identity_members (build_id, cluster_id, member_id, scope, decision_id)
SELECT b.build_id, a.entity_id, e.entity_id, 'person',
       CASE WHEN e.natural_id = 'person:ida-b' THEN c.decision_id END
FROM corpus.identity_builds b, corpus.identity_changes c, corpus.entities e, corpus.entities a
WHERE e.natural_id IN ('person:ida-a', 'person:ida-b') AND a.natural_id = 'person:ida-a';
"""


def _with_identity_build(
    load: Callable[[Engine, Path], Dict[str, Any]],
) -> Callable[[Engine, Path], Dict[str, Any]]:
    def both(engine: Engine, here: Path) -> Dict[str, Any]:
        options = load(engine, here)
        with engine.begin() as c:
            c.exec_driver_sql(_IDENTITY_BUILD)
        return options

    return both


_CONTENT_NAMED = re.compile(r'^([a-z_]+):\["[0-9a-f]{64}"\]$')


def test_rows_named_by_their_content_give_equal_plans_on_two_imports(
    two_databases: Tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A content-named row's name hashes its references by their targets' names and leaves out
    the random uuid and the import's stamp (`RANDOM`, `IMPORT_STAMPED`): otherwise the two
    databases' decision ids and publish times would name the build and the decision apart."""
    load = _with_identity_build(_load_0063(monkeypatch))
    a, b = _plans_of_two_imports(two_databases, tmp_path, load, ReadEveryRow())
    names = {name for row in a for name in row["inputs"]}
    content_named = {m.group(1) for n in names if (m := _CONTENT_NAMED.match(n))}
    assert content_named == {"identity_builds", "identity_changes"}
    members = sorted(n for n in names if n.startswith("identity_members:"))
    assert [n.rsplit(",", 1)[1] for n in members] == ['"person:ida-a"]', '"person:ida-b"]']
    assert a == b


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
    from tests.integration.search.test_two_tier_rows import _corpus as _corpus_0055
    from tests.integration.upgrade.test_m0055_seed_embeddings import _as_the_file_build_left_it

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


def test_an_embeddings_row_keeps_its_name_byte_for_byte() -> None:
    """0055's plan was measured with these names (R7 acceptance row 4): a key of text with no
    reference renders as before, and naming it reads nothing."""
    t = rows_mod._table("embeddings")
    state = {"kind": "insight", "object_id": "insight:ab", "model": "m", "dims": 3}
    key = {c: state[c] for c in ("kind", "object_id", "model")}
    name = rows_mod._Names(None).plan_name(t, key, state)  # type: ignore[arg-type]
    assert name == rows_mod._row_name(t, key) == 'embeddings:["insight","insight:ab","m"]'


def test_the_write_set_is_every_column_the_database_stamps_on_write(
    two_databases: Tuple[str, str],
) -> None:
    """Read from the live catalog, so a clock or random default a revision adds that the schema
    module does not declare the same way, or a trigger that stamps one, fails here. The columns an
    importer stamps (:data:`rows.IMPORT_STAMPED`) are in the write set and in no default."""
    clocks = [f"%{clock}%" for clock in rows_mod.CLOCKS + rows_mod.RANDOM]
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
        if col not in rows_mod.IMPORT_STAMPED.get(t.name, ())
    }
    # Alembic's own schema_history lives in the schema too; no migration reads it.
    declared = {t.name for t in corpus_metadata.sorted_tables}
    assert stamped and derived == {(t, c) for t, c in stamped if t in declared}
    # The query sees triggers: corpus_0005's and corpus_0024's on entities, neither a clock.
    assert {(r[0], r[1]) for r in triggers} >= {
        ("entities", "entities_canonical_default"),
        ("entities", "entities_canonical_is_canonical"),
    }
    clocked = [
        (r[0], r[1])
        for r in triggers
        if any(k in r[2].lower() for k in rows_mod.CLOCKS + rows_mod.RANDOM)
    ]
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


#: The time and uuid columns the corpus holds: hashed, as a migration that reads one reads a fact.
#: Every other is stamped (:func:`rows.write_set`). A column in neither fails the test below.
HELD = {
    ("audio_fingerprints", "recorded_at"),
    ("canonical_insight_id_history", "new_id"),
    ("canonical_insight_id_history", "old_id"),
    ("canonical_insight_ids", "natural_id"),
    ("canonical_insights", "first_published_at"),
    ("canonical_insights", "last_published_at"),
    ("cluster_events", "at"),
    ("clusters", "created_at"),
    ("clusters", "last_active_at"),
    ("content_items", "filed_at"),
    ("content_items", "ingested_at"),
    ("content_items", "observed_at"),
    ("content_items", "period_end"),
    ("content_items", "period_start"),
    ("content_items", "published_at"),
    ("dataset_releases", "released_at"),
    ("dataset_releases", "retrieved_at"),
    ("documents", "fetched_at"),
    ("assertions", "valid_from"),
    ("assertions", "valid_until"),
    ("enrichment_builds", "computed_at"),
    ("entity_weeks", "week"),
    ("identity_changes", "decided_at"),
    ("item_entities", "published_at"),
    ("news_recheck", "first_fetched_at"),
    ("news_recheck", "last_checked_at"),
    ("news_recheck", "next_due_at"),
    # Run state, written by the run, not the import: a migration that reads one reads the run.
    ("cluster_registry_seeds", "taken_at"),
    ("cluster_registry_seeds", "withdrawn_at"),
    ("identity_decisions", "withdrawn_at"),
    ("entity_same_decisions", "withdrawn_at"),
    ("corpus_migrations", "finished_at"),
    ("enrichment_runs", "finished_at"),
    ("ingestion_runs", "finished_at"),
    ("job_leases", "expires_at"),
    ("jobs", "finished_at"),
    ("migration_runs", "finished_at"),
    ("parked_items", "released_at"),
    # Operations state its writer stamps from the item's own clock (corpus_0036, item 46): when an
    # item was parked (NULL while counting), and the manifest's own times, as its file holds them.
    ("parked_items", "parked_at"),
    ("processing_manifests", "generated_at"),
    ("processing_manifests", "updated_at"),
}


def test_every_time_and_uuid_column_is_stamped_or_held() -> None:
    """A time or uuid column someone adds is classified before it lands: stamped on write (a
    default, or :data:`rows.IMPORT_STAMPED` for one the importer sets from its clock) or held by
    the corpus. A uuid that is a reference (``identity_members.decision_id``) is a foreign key."""
    unclassified = set()
    for t in corpus_metadata.sorted_tables:
        fks = {fk.parent.name for fk in t.foreign_keys}
        for c in t.columns:
            if not isinstance(c.type, (DateTime, Date, UUID)) or c.name in fks:
                continue
            if c.name not in rows_mod.write_set(t):
                unclassified.add((t.name, c.name))
    assert unclassified == HELD


#: Integer columns that hold a value, not a row's surrogate id.
VALUES = {
    ("canonical_insights", "item_count"),
    # The episode's index in its feed, as the incident line states it (corpus_0036).
    ("corpus_incidents", "episode_idx"),
    ("canonical_insights", "member_count"),
    ("canonical_insights", "publisher_count"),
    ("canonical_insights", "speaker_count"),
    ("cluster_builds", "min_link_weight"),
    ("cluster_links", "weight"),
    ("cluster_members", "position"),
    ("cluster_reach", "reach"),
    ("clusters", "member_count"),
    ("clusters", "position"),
    ("content_items", "duration_s"),
    ("content_items", "served"),
    ("corpus_revision", "revision"),
    # A dataset's releases are counted by it, and named by (dataset_pk, ordinal).
    ("dataset_releases", "ordinal"),
    ("dataset_releases", "size_bytes"),
    ("documents", "version"),
    ("embeddings", "dims"),
    ("enrichment_outputs", "position"),
    ("entity_item_counts", "insights"),
    ("entity_item_counts", "items"),
    ("entity_type_counts", "insights"),
    ("entity_type_counts", "items"),
    ("entity_pairs", "position"),
    ("entity_weeks", "insights"),
    ("entity_weeks", "items"),
    ("evidence", "char_end"),
    ("evidence", "char_start"),
    ("evidence", "end_ms"),
    ("evidence", "end_offset"),
    ("evidence", "end_seq"),
    ("evidence", "page"),
    ("evidence", "start_ms"),
    ("evidence", "start_offset"),
    ("evidence", "start_seq"),
    ("identity_clusters", "member_count"),
    ("insight_mentions", "rank"),
    ("insight_support", "ord"),
    ("insights", "rank"),
    ("insights", "tier"),
    ("item_nodes", "position"),
    ("knowledge_mapping_terms", "position"),
    ("knowledge_sources", "keep_days"),
    ("knowledge_sources", "matters_days"),
    ("knowledge_sources", "position"),
    ("ontology_core_types", "position"),
    ("ontology_rules", "position"),
    ("ontology_known_pairs", "position"),
    ("ontology_looks", "position"),
    ("ontology_looks", "size"),
    ("ontology_properties", "position"),
    ("ontology_source_kinds", "position"),
    ("ontology_rules", "steps"),
    ("ontology_core_relationships", "position"),
    ("ontology_entity_types", "position"),
    ("ontology_relationship_types", "position"),
    ("ontology_questions", "number"),
    ("migration_receipts", "seq"),
    ("news_recheck", "checks_done"),
    ("news_recheck", "gone_in_a_row"),
    ("news_recheck_sources", "window_days"),
    ("person_rankings", "insights"),
    ("person_rankings", "items"),
    ("person_rankings", "rank"),
    ("processing_manifests", "schema_version"),
    ("search_chunks", "end_offset"),
    ("search_chunks", "end_seq"),
    ("search_chunks", "start_offset"),
    ("search_chunks", "start_seq"),
    ("segments", "end_ms"),
    ("segments", "seq"),
    ("segments", "start_ms"),
    ("topic_speakers", "insights"),
    ("topic_speakers", "items"),
    ("topic_speakers", "rank"),
}


def test_every_integer_column_that_names_a_row_is_a_foreign_key_or_a_declared_reference() -> None:
    """A plan names and hashes a reference by the referenced row's natural key, found through the
    schema's foreign keys and :data:`rows.REFERENCES` (one with no foreign key: ``assets``' owner,
    whose table its ``owner_kind`` names). An integer column someone adds is one of those or a
    value before it lands."""
    found = set()
    for t in corpus_metadata.sorted_tables:
        fks = {fk.parent.name for fk in t.foreign_keys}
        pk = [c.name for c in t.primary_key.columns]
        for c in t.columns:
            if not isinstance(c.type, (BigInteger, Integer, SmallInteger)) or c.name in fks:
                continue
            if pk == [c.name]:
                continue  # the row's own surrogate id
            found.add((t.name, c.name))
    assert found == VALUES | set(rows_mod.REFERENCES)
