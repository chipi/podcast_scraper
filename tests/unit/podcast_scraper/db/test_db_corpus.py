"""The ``corpus`` schema's built-in history: its tables, indexes and readiness (ADR-184)."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, exc as sa_exc, func, insert, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Connection, make_url

from podcast_scraper.db import init_engines, migrate, reset_engines, rw_engine
from podcast_scraper.db.cli_handlers import parse_db_argv, run_db_cli
from podcast_scraper.db.corpus_writer import CHANGE_KINDS, DOCUMENT_CHANGE_KINDS, WITHDRAW
from podcast_scraper.db.engines import corpus_ro_engine, DatabaseNotReady, init_corpus_engine
from podcast_scraper.db.schema import corpus_metadata, DECIDED_DISPLAY, identity_clusters
from podcast_scraper.db.settings import CorpusSettings, DatabaseSettings, normalize_url
from tests._database import captured_statements, worker_database_url
from tests.unit.podcast_scraper.db.test_db_migrate import _shape, REPO

TABLES = {
    "alembic_version",
    "documents_retired",
    "schema_history",
    "corpus_meta",
    "corpus_migrations",
    "migration_receipts",
    "migration_runs",
    "processing_stages",
    "jobs",
    "job_leases",
    "ingestion_runs",
    "run_item_outcomes",
    "enrichment_runs",
    "assets",
    "sources",
    "content_items",
    "documents",
    "segments",
    "entities",
    "entity_identifiers",
    "identity_builds",
    "identity_changes",
    "identity_clusters",
    "identity_members",
    "identity_build_evidence",
    "entity_identifier_claims",
    "identity_decisions",
    "datasets",
    "dataset_show_changes",
    "dataset_releases",
    "dataset_entities",
    "dataset_identifiers",
    "claims",
    "assertions",
    "entity_same",
    "entity_same_checks",
    "entity_same_decisions",
    "knowledge_sources",
    "knowledge_source_changes",
    "knowledge_settings",
    "ontology_rules",
    "ontology_known_pairs",
    "ontology_looks",
    "ontology_properties",
    "ontology_source_kinds",
    "knowledge_reference",
    "knowledge_reference_versions",
    "knowledge_mappings",
    "knowledge_mapping_terms",
    "knowledge_mapping_versions",
    "ontology_modules",
    "ontology_versions",
    "ontology_core_types",
    "ontology_core_relationships",
    "ontology_entity_types",
    "ontology_relationship_types",
    "ontology_questions",
    "search_chunks",
    "embeddings",
    "corpus_revision",
    "insights",
    "evidence",
    "insight_support",
    "insight_mentions",
    "insight_attribution",
    "item_entities",
    "person_roles",
    "item_nodes",
    "index_fingerprints",
    "item_sidecars",
    "corpus_incidents",
    "parked_items",
    "processing_manifests",
    "source_events",
    "search_queries",
    "nli_scores",
    "topic_relations",
    "audio_fingerprints",
    "news_recheck_sources",
    "news_recheck",
    "podcast_word_timings",
    "podcast_ad_maps",
    "projection_builds",
    "entity_item_counts",
    "entity_type_counts",
    "entity_weeks",
    "cluster_reach",
    "person_rankings",
    "topic_speakers",
    "cluster_builds",
    "cluster_ids",
    "clusters",
    "cluster_members",
    "cluster_id_history",
    "cluster_events",
    "cluster_registry_seeds",
    "canonical_insight_ids",
    "canonical_insights",
    "canonical_insight_members",
    "canonical_insight_id_history",
    "cluster_links",
    "enrichment_builds",
    "enrichment_outputs",
    "entity_pairs",
}

INDEXES = {
    "knowledge_source_changes_name_idx",
    "knowledge_sources_dataset_key",
    "ontology_rules_module_idx",
    "ontology_known_pairs_module_idx",
    "ontology_looks_module_idx",
    "ontology_properties_module_idx",
    "ontology_source_kinds_module_idx",
    "ontology_core_types_module_idx",
    "ontology_core_relationships_module_idx",
    "ontology_entity_types_module_idx",
    "ontology_entity_types_core_idx",
    "ontology_relationship_types_module_idx",
    "ontology_relationship_types_core_idx",
    "dataset_releases_current_idx",
    "dataset_show_changes_dataset_idx",
    "entities_entity_type_idx",
    "assertions_current_idx",
    "assertions_first_idx",
    "assertions_claim_idx",
    "assertions_until_idx",
    "entity_same_shown_idx",
    "entity_same_decisions_standing_idx",
    "claims_to_type_idx",
    "dataset_identifiers_current_idx",
    "dataset_identifiers_entity_idx",
    "dataset_identifiers_first_idx",
    "dataset_identifiers_until_idx",
    "dataset_entities_current_idx",
    "dataset_entities_entity_idx",
    "dataset_entities_first_idx",
    "dataset_entities_until_idx",
    "migration_receipts_migration_idx",
    "documents_retired_migration_idx",
    "migration_receipts_run_idx",
    "migration_runs_natural_idx",
    "ingestion_runs_created_idx",
    "ingestion_runs_source_idx",
    "ingestion_runs_job_status_idx",
    "run_item_outcomes_run_idx",
    "run_item_outcomes_item_idx",
    "run_item_outcomes_refused_idx",
    "processing_stages_run_idx",
    "processing_stages_item_idx",
    "corpus_incidents_created_idx",
    "corpus_incidents_run_idx",
    "source_events_source_idx",
    "source_events_run_idx",
    "search_queries_at_idx",
    "enrichment_runs_created_idx",
    "jobs_created_idx",
    "job_leases_expires_idx",
    "job_leases_job_idx",
    "sources_artwork_idx",
    "sources_publisher_idx",
    "content_items_artwork_idx",
    "content_items_published_idx",
    "content_items_source_published_idx",
    "content_items_type_published_idx",
    "content_items_title_trgm_idx",
    "entities_canonical_idx",
    "entities_type_label_idx",
    "entities_label_trgm_idx",
    "identity_builds_one_published_idx",
    "identity_changes_build_idx",
    "entity_identifier_claims_item_idx",
    "entity_identifier_claims_identifier_idx",
    "entity_identifiers_build_idx",
    "identity_clusters_canonical_idx",
    "identity_members_member_idx",
    "search_chunks_document_idx",
    "search_chunks_speakers_idx",
    "embeddings_model_idx",
    "insights_item_rank_idx",
    "identity_clusters_decided_idx",
    "evidence_document_idx",
    "insights_document_idx",
    "insight_attribution_item_idx",
    "segments_speaker_idx",
    "segments_commercial_idx",
    "documents_supersedes_idx",
    "documents_series_root_key",
    "cluster_id_history_new_idx",
    "identity_members_cluster_idx",
    "identity_members_decision_idx",
    "corpus_migrations_last_run_idx",
    "evidence_speaker_idx",
    "insight_support_evidence_idx",
    "insight_mentions_entity_rank_idx",
    "insight_mentions_item_idx",
    "insight_attribution_person_idx",
    "item_entities_entity_published_idx",
    "item_entities_entity_type_published_idx",
    "person_roles_person_idx",
    "item_nodes_entity_idx",
    "topic_relations_a_idx",
    "topic_relations_b_idx",
    "audio_fingerprints_item_idx",
    "news_recheck_due_idx",
    "projection_builds_one_published_idx",
    "entity_item_counts_entity_idx",
    "entity_type_counts_entity_idx",
    "entity_weeks_kind_week_idx",
    "entity_weeks_entity_idx",
    "cluster_reach_cluster_idx",
    "person_rankings_entity_idx",
    "topic_speakers_topic_idx",
    "topic_speakers_person_idx",
    "cluster_builds_one_published_idx",
    "clusters_cluster_idx",
    "clusters_build_kind_idx",
    "clusters_parent_idx",
    "clusters_anchor_entity_idx",
    "cluster_members_cluster_idx",
    "cluster_members_entity_idx",
    "cluster_members_insight_idx",
    "cluster_members_entity_key",
    "cluster_members_insight_key",
    "cluster_events_kind_at_idx",
    "cluster_registry_seeds_build_idx",
    "canonical_insights_recent_idx",
    "canonical_insights_id_idx",
    "canonical_insights_representative_idx",
    "canonical_insight_members_canonical_idx",
    "canonical_insight_members_insight_idx",
    "canonical_insight_id_history_old_idx",
    "cluster_links_a_idx",
    "cluster_links_b_idx",
    "enrichment_builds_one_published_idx",
    "enrichment_outputs_lookup_idx",
    "enrichment_outputs_item_idx",
    "enrichment_outputs_entity_idx",
    "entity_pairs_a_idx",
    "entity_pairs_b_idx",
}


@pytest.fixture
def url() -> str:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    return found


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
    engine.dispose()


def _source(conn: Connection, natural_id: str = "source:a", **fields: object) -> int:
    values = {"natural_id": natural_id, "content_type": "podcast_episode", "title": "A", **fields}
    table = corpus_metadata.tables["corpus.sources"]
    source_id: int = conn.execute(
        insert(table).values(values).returning(table.c.source_id)
    ).scalar_one()
    return source_id


def _unserved_reason(values: dict[str, object]) -> dict[str, object]:
    """``served`` 0 with no reason stored is refused (corpus_0027's CHECK): a test that wants an
    item not served and says nothing more makes it unusable."""
    if values.get("served") == 0 and not (
        values.get("unusable") or values.get("withheld") or values.get("text_kept") is False
    ):
        return {**values, "unusable": True}
    return values


def _item(conn: Connection, source_id: int, n: str = "1", **fields: object) -> int:
    raw = bool(fields.pop("_raw", False))
    values = {
        "natural_id": f"item:{n}",
        "slug": f"slug-{n}",
        "source_id": source_id,
        "external_item_id": f"ext-{n}",
        # The value the writers write (``content_types.item_content_type``).
        "content_type": "podcast_episode",
        "title": f"Episode {n}",
        **fields,
    }
    table = corpus_metadata.tables["corpus.content_items"]
    item_id: int = conn.execute(
        insert(table).values(values if raw else _unserved_reason(values)).returning(table.c.item_id)
    ).scalar_one()
    return item_id


def _partitions(conn: Connection) -> set[str]:
    """The hash partitions of ``segments``: the migration makes them, the metadata does not
    list them, so the shape comparisons leave them out."""
    return {
        r[0]
        for r in conn.execute(
            text(
                "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = 'corpus' AND c.relispartition AND c.relkind IN ('r', 'p')"
            )
        ).all()
    }


def _document(conn: Connection, item_id: int, **fields: object) -> int:
    values = {"item_id": item_id, "kind": "transcript", "variant": "cleaned", **fields}
    table = corpus_metadata.tables["corpus.documents"]
    document_id: int = conn.execute(
        insert(table).values(values).returning(table.c.document_id)
    ).scalar_one()
    return document_id


def test_upgrade_to_head_creates_every_table_and_index(conn: Connection) -> None:
    tables = {
        r[0]
        for r in conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'corpus'")
        ).all()
    } - _partitions(conn)
    assert tables == TABLES
    indexes = {
        r[0]
        for r in conn.execute(
            text("SELECT indexname FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    }
    assert INDEXES <= indexes
    assert {i.name for t in corpus_metadata.tables.values() for i in t.indexes} == INDEXES
    # Nothing from the history landed in public.
    assert (
        conn.execute(
            text(
                "SELECT count(*) FROM pg_tables WHERE schemaname = 'public' "
                "AND tablename = ANY(:names)"
            ),
            {"names": sorted(TABLES)},
        ).scalar()
        == 0
    )


def test_the_item_list_indexes_are_partial_on_served_and_the_title_index_is_trigram(
    conn: Connection,
) -> None:
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    for name, shape in {
        "content_items_published_idx": r"\(published_at DESC, item_id\)",
        "content_items_source_published_idx": r"\(source_id, published_at DESC\)",
        "content_items_type_published_idx": r"\(content_type, published_at DESC\)",
    }.items():
        assert re.search(shape + r" WHERE \(served > 0\)$", defs[name]), defs[name]
    assert re.search(r"USING gin \(title gin_trgm_ops\)$", defs["content_items_title_trgm_idx"])
    unique = defs["content_items_source_external_key"]
    assert (
        "UNIQUE" in unique and "(source_id, external_item_id)" in unique and "WHERE" not in unique
    )


def test_the_title_index_serves_a_substring_filter(conn: Connection) -> None:
    source = _source(conn)
    for n in range(300):
        _item(conn, source, str(n), title=f"Episode {n} about something else")
    _item(conn, source, "needle", title="The Needle in the Haystack")
    conn.execute(text("ANALYZE corpus.content_items"))
    conn.execute(text("SET LOCAL enable_seqscan = off"))
    plan = "\n".join(
        r[0]
        for r in conn.execute(
            text("EXPLAIN SELECT item_id FROM corpus.content_items WHERE title ILIKE '%needle%'")
        )
    )
    conn.rollback()
    assert "content_items_title_trgm_idx" in plan


def test_served_is_one_exactly_when_not_unusable_not_withheld_and_text_kept(
    conn: Connection,
) -> None:
    source = _source(conn)
    flags = ("unusable", "withheld", "text_kept")
    for n, (unusable, withheld, kept) in enumerate(
        (
            (False, False, True),
            (True, False, True),
            (False, True, True),
            (False, False, False),
            (True, True, False),
        )
    ):
        wanted = 1 if not unusable and not withheld and kept else 0
        _item(
            conn,
            source,
            str(n),
            served=wanted,
            _raw=True,
            **dict(zip(flags, (unusable, withheld, kept))),
        )
        with _refuses(conn, "content_items_served_check"):
            _item(
                conn,
                source,
                f"x{n}",
                served=1 - wanted,
                _raw=True,
                **dict(zip(flags, (unusable, withheld, kept))),
            )
    with _refuses(conn, "content_items_served_check"):
        _item(conn, source, "two", served=2, _raw=True)


def test_a_video_news_item_is_served_0_with_withheld_false_by_the_check(conn: Connection) -> None:
    """The 58 news items of the drill database: not unusable, not withheld, text not kept."""
    source = _source(conn, content_type="news_article")
    _item(conn, source, "v", content_type="news_article", served=0, text_kept=False)
    with _refuses(conn, "content_items_served_check"):
        _item(conn, source, "w", content_type="news_article", served=1, text_kept=False, _raw=True)


def test_an_item_defaults_to_served_with_every_reason_to_serve_it(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    row = (
        conn.execute(
            text(
                "SELECT served, has_transcript, has_gi, has_kg, has_moments, withheld, unusable, "
                "text_kept, type_attrs FROM corpus.content_items WHERE item_id = :i"
            ),
            {"i": item},
        )
        .mappings()
        .one()
    )
    conn.rollback()
    assert (row["served"], row["text_kept"], row["type_attrs"]) == (1, True, {})
    assert not any(row[k] for k in row.keys() if k not in ("served", "text_kept", "type_attrs"))


def test_a_sources_type_attrs_defaults_to_empty_and_cannot_be_null(conn: Connection) -> None:
    source = _source(conn)
    stored = conn.execute(
        text("SELECT type_attrs FROM corpus.sources WHERE source_id = :s"), {"s": source}
    ).scalar_one()
    assert stored == {}
    with pytest.raises(sa_exc.IntegrityError, match="type_attrs"):
        conn.execute(
            text("UPDATE corpus.sources SET type_attrs = NULL WHERE source_id = :s"),
            {"s": source},
        )
    conn.rollback()


@pytest.mark.parametrize(
    ("column", "constraint"),
    [
        ("natural_id", "content_items_natural_id_key"),
        ("slug", "content_items_slug_key"),
        ("external_item_id", "content_items_source_external_key"),
    ],
)
def test_an_item_is_unique_by_natural_id_slug_and_source_with_external_id(
    conn: Connection, column: str, constraint: str
) -> None:
    source = _source(conn)
    _item(conn, source, "1")
    clash = {
        column: {"natural_id": "item:1", "slug": "slug-1", "external_item_id": "ext-1"}[column]
    }
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        _item(conn, source, "2", **clash)
    conn.rollback()


def test_the_same_external_id_may_belong_to_two_sources(conn: Connection) -> None:
    a, b = _source(conn, "source:a"), _source(conn, "source:b", raw_feed_id="feed-b")
    _item(conn, a, "1", external_item_id="same")
    _item(conn, b, "2", external_item_id="same")
    conn.rollback()


def test_a_source_is_unique_by_natural_id_and_raw_feed_id(conn: Connection) -> None:
    _source(conn, "source:a", raw_feed_id="feed")
    with pytest.raises(sa_exc.IntegrityError, match="sources_natural_id_key"):
        _source(conn, "source:a")
    conn.rollback()
    _source(conn, "source:a", raw_feed_id="feed")
    with pytest.raises(sa_exc.IntegrityError, match="sources_raw_feed_id_key"):
        _source(conn, "source:b", raw_feed_id="feed")
    conn.rollback()
    _source(conn, "source:a")
    _source(conn, "source:b")
    conn.rollback()


def test_an_item_needs_its_source(conn: Connection) -> None:
    source = _source(conn)
    _item(conn, source)
    with pytest.raises(sa_exc.IntegrityError, match="content_items_source_id_fkey"):
        conn.execute(text("DELETE FROM corpus.sources WHERE source_id = :s"), {"s": source})
    conn.rollback()


def test_a_migration_run_ties_the_ledger_row_and_its_receipts(conn: Connection) -> None:
    run = conn.execute(
        text(
            "INSERT INTO corpus.migration_runs (natural_id, kind, status) "
            "VALUES ('0060_x', 'apply', 'ok') RETURNING run_id"
        )
    ).scalar_one()
    migration = conn.execute(
        text(
            "INSERT INTO corpus.corpus_migrations (natural_id, status, to_version, last_run_id) "
            "VALUES ('0060_x', 'applied', '3.0.0', :r) RETURNING migration_id"
        ),
        {"r": run},
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.migration_receipts "
            "(migration_id, run_id, seq, target_table, target_key, before, after) "
            "VALUES (:m, :r, 1, 'content_items', '[1]', NULL, '{\"item_id\": 1}')"
        ),
        {"m": migration, "r": run},
    )
    assert conn.execute(
        text(
            "SELECT m.natural_id, r.kind, count(c.receipt_id) FROM corpus.corpus_migrations m "
            "JOIN corpus.migration_runs r ON r.run_id = m.last_run_id "
            "JOIN corpus.migration_receipts c ON c.run_id = r.run_id GROUP BY 1, 2"
        )
    ).all() == [("0060_x", "apply", 1)]
    for kind, status, check in (
        ("replay", "ok", "migration_runs_kind_check"),
        ("apply", "running", "migration_runs_status_check"),
    ):
        with pytest.raises(sa_exc.IntegrityError, match=check):
            with conn.begin_nested():
                conn.execute(
                    text(
                        "INSERT INTO corpus.migration_runs (natural_id, kind, status) "
                        "VALUES ('0060_x', :kind, :status)"
                    ),
                    {"kind": kind, "status": status},
                )
    with pytest.raises(sa_exc.IntegrityError, match="migration_receipts_run_id_fkey"):
        with conn.begin_nested():
            conn.execute(
                text(
                    "INSERT INTO corpus.migration_receipts "
                    "(migration_id, run_id, seq, target_table, target_key) "
                    "VALUES (:m, :r, 2, 'content_items', '[2]')"
                ),
                {"m": migration, "r": run + 1000},
            )
    conn.rollback()


def test_the_operations_tables_are_usable(conn: Connection) -> None:
    source = _source(conn)
    item = _item(conn, source)
    run = conn.execute(
        text(
            "INSERT INTO corpus.ingestion_runs (natural_id, source_id) "
            "VALUES ('r1', :s) RETURNING run_id"
        ),
        {"s": source},
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.run_item_outcomes (run_id, item_id, outcome) VALUES (:r, :i, 'ok')"
        ),
        {"r": run, "i": item},
    )
    conn.execute(
        text("INSERT INTO corpus.processing_stages (stage, run_id) VALUES ('gi', :r)"), {"r": run}
    )
    job = conn.execute(
        text("INSERT INTO corpus.jobs (natural_id, kind) VALUES ('j1', 'enrich') RETURNING job_id")
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.job_leases (resource, mode, holder, job_id, expires_at) "
            "VALUES ('corpus', 'exclusive', 'me', :j, now() + interval '1 minute')"
        ),
        {"j": job},
    )
    with pytest.raises(sa_exc.IntegrityError, match="job_leases_mode_check"):
        conn.execute(
            text(
                "INSERT INTO corpus.job_leases (resource, mode, holder, expires_at) "
                "VALUES ('x', 'weird', 'me', now())"
            )
        )
    conn.rollback()

    conn.execute(text("INSERT INTO corpus.corpus_meta (key, value) VALUES ('k', '1')"))
    migration = conn.execute(
        text(
            "INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES ('m1', 'applied') "
            "RETURNING migration_id"
        )
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.migration_receipts (migration_id, target_table, target_key) "
            "VALUES (:m, 'content_items', '1')"
        ),
        {"m": migration},
    )
    with pytest.raises(sa_exc.IntegrityError, match="corpus_migrations_status_check"):
        conn.execute(
            text("INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES ('m2', 'nope')")
        )
    conn.rollback()

    asset = conn.execute(
        text(
            "INSERT INTO corpus.assets (owner_kind, owner_id, role, path, content_type) "
            "VALUES ('source', 1, 'artwork', 'a.jpg', 'image/jpeg') RETURNING asset_id"
        )
    ).scalar_one()
    with pytest.raises(sa_exc.IntegrityError, match="assets_owner_role_key"):
        conn.execute(
            text(
                "INSERT INTO corpus.assets (owner_kind, owner_id, role, path, content_type) "
                "VALUES ('source', 1, 'artwork', 'b.jpg', 'image/jpeg')"
            )
        )
    conn.rollback()
    assert asset


def _segment(conn: Connection, item_id: int, document_id: int, seq: int, **fields: object) -> None:
    values = {
        "item_id": item_id,
        "document_id": document_id,
        "seq": seq,
        "text": f"segment {seq}",
        **fields,
    }
    conn.execute(insert(corpus_metadata.tables["corpus.segments"]).values(values))


def test_a_document_is_unique_by_item_kind_variant_and_version(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    first = _document(conn, item)
    _document(conn, item, variant="raw")
    _document(conn, item, kind="article")
    second = _document(conn, item, version=2, supersedes_id=first)
    third = _document(conn, item, version=3, supersedes_id=second)
    with pytest.raises(sa_exc.IntegrityError, match="documents_item_kind_variant_version_key"):
        _document(conn, item, version=2, supersedes_id=third)
    conn.rollback()


@pytest.mark.parametrize(
    ("fields", "constraint"),
    [
        ({"variant": "summary"}, "documents_variant_check"),
        ({"version": 0}, "documents_version_check"),
    ],
)
def test_a_document_refuses_a_bad_variant_or_version(
    conn: Connection, fields: dict[str, object], constraint: str
) -> None:
    item = _item(conn, _source(conn))
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        _document(conn, item, **fields)
    conn.rollback()


def test_a_document_version_defaults_to_one(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    assert (
        conn.execute(
            text("SELECT version FROM corpus.documents WHERE document_id = :d"), {"d": document}
        ).scalar_one()
        == 1
    )
    conn.rollback()


def test_deleting_an_item_deletes_its_documents_and_their_segments(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    _document(conn, item, version=2, supersedes_id=document)
    _segment(conn, item, document, 0)
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.documents")).scalar_one() == 0
    assert conn.execute(text("SELECT count(*) FROM corpus.segments")).scalar_one() == 0
    conn.rollback()


def test_the_served_document_is_the_one_nothing_supersedes(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    first = _document(conn, item)
    second = _document(conn, item, version=2, supersedes_id=first)
    served = (
        conn.execute(
            text(
                "SELECT d.document_id FROM corpus.documents d WHERE d.item_id = :i "
                "AND NOT EXISTS (SELECT 1 FROM corpus.documents s "
                "WHERE s.supersedes_id = d.document_id)"
            ),
            {"i": item},
        )
        .scalars()
        .all()
    )
    assert served == [second]
    with pytest.raises(sa_exc.IntegrityError, match="documents_supersedes_key"):
        _document(conn, item, version=3, supersedes_id=first)
    conn.rollback()


@pytest.mark.parametrize(
    "successor",
    [{"variant": "raw"}, {"kind": "article"}, {"item": "other"}],
    ids=["other variant", "other kind", "other item"],
)
def test_a_version_supersedes_only_a_document_of_its_own_series(
    conn: Connection, successor: dict[str, str]
) -> None:
    source = _source(conn)
    item = _item(conn, source)
    first = _document(conn, item)
    owner = _item(conn, source, n="2") if successor.pop("item", None) else item
    with pytest.raises(sa_exc.IntegrityError, match="documents_supersedes_fkey"):
        _document(conn, owner, version=2, supersedes_id=first, **successor)
    conn.rollback()


def test_a_segment_must_name_its_documents_own_item(conn: Connection) -> None:
    source = _source(conn)
    item, other = _item(conn, source), _item(conn, source, n="2")
    document = _document(conn, item)
    with pytest.raises(sa_exc.IntegrityError, match="segments_document_fkey"):
        _segment(conn, other, document, 0)
    conn.rollback()


def test_a_segment_lands_in_the_hash_partition_of_its_item(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    _segment(conn, item, document, 0)
    landed = conn.execute(
        text(
            "SELECT c.relname FROM corpus.segments s JOIN pg_class c ON c.oid = s.tableoid "
            "WHERE s.item_id = :i"
        ),
        {"i": item},
    ).scalar_one()
    remainder = conn.execute(
        text(
            "SELECT n FROM generate_series(0, 15) n "
            "WHERE satisfies_hash_partition('corpus.segments'::regclass, 16, n, CAST(:i AS bigint))"
        ),
        {"i": item},
    ).scalar_one()
    expected = f"segments_p{remainder:02d}"
    assert landed == expected
    conn.rollback()


def test_segments_has_sixteen_partitions_each_tuned_for_autovacuum(conn: Connection) -> None:
    rows = conn.execute(
        text(
            "SELECT c.relname, c.reloptions FROM pg_class c "
            "JOIN pg_inherits i ON i.inhrelid = c.oid "
            "WHERE i.inhparent = 'corpus.segments'::regclass ORDER BY 1"
        )
    ).all()
    assert [r[0] for r in rows] == [f"segments_p{n:02d}" for n in range(16)]
    for _name, options in rows:
        assert sorted(options) == [
            "autovacuum_analyze_scale_factor=0.005",
            "autovacuum_vacuum_scale_factor=0.01",
        ]
    assert {r[0] for r in rows} == _partitions(conn)


def test_two_documents_of_one_item_each_keep_their_own_segments(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    old = _document(conn, item)
    new = _document(conn, item, version=2, supersedes_id=old)
    _segment(conn, item, old, 0, text="old text")
    _segment(conn, item, new, 0, text="new text")
    rows = conn.execute(
        text("SELECT document_id, text FROM corpus.segments WHERE item_id = :i ORDER BY 1"),
        {"i": item},
    ).all()
    assert rows == [(old, "old text"), (new, "new text")]
    with pytest.raises(sa_exc.IntegrityError, match="segments_span_check"):
        _segment(conn, item, new, 1, start_ms=500, end_ms=100)
    conn.rollback()


# --- entities and identity builds --------------------------------------------------------------


def _entity(conn: Connection, n: str = "1", **fields: object) -> int:
    values = {
        "natural_id": f"person:p{n}",
        "type": "person",
        "label": f"Person {n}",
        "normalized_label": f"person {n}",
        **fields,
    }
    table = corpus_metadata.tables["corpus.entities"]
    entity_id: int = conn.execute(
        insert(table).values(values).returning(table.c.entity_id)
    ).scalar_one()
    return entity_id


def _build(conn: Connection, state: str = "built") -> int:
    table = corpus_metadata.tables["corpus.identity_builds"]
    build_id: int = conn.execute(
        insert(table).values({"rule_version": "r1", "state": state}).returning(table.c.build_id)
    ).scalar_one()
    return build_id


def _decision(conn: Connection, build_id: int, **fields: object) -> uuid.UUID:
    values = {
        "build_id": build_id,
        "scope": "person",
        "action": "merge",
        "subject_a": "person:p1",
        "subject_b": "person:p2",
        "basis": "rule",
        "decided_by": "test",
        "decided_at": text("now()"),
        **fields,
    }
    table = corpus_metadata.tables["corpus.identity_changes"]
    decision_id: uuid.UUID = conn.execute(
        insert(table).values(values).returning(table.c.decision_id)
    ).scalar_one()
    return decision_id


def _cluster(conn: Connection, build_id: int, cluster_id: int, canonical_id: int) -> None:
    conn.execute(
        insert(corpus_metadata.tables["corpus.identity_clusters"]).values(
            build_id=build_id,
            cluster_id=cluster_id,
            scope="person",
            canonical_id=canonical_id,
            member_count=1,
        )
    )


def _member(
    conn: Connection, build_id: int, cluster_id: int, member_id: int, **fields: object
) -> None:
    conn.execute(
        insert(corpus_metadata.tables["corpus.identity_members"]).values(
            {
                "build_id": build_id,
                "cluster_id": cluster_id,
                "member_id": member_id,
                "scope": "person",
                **fields,
            }
        )
    )


def _canonical_of(conn: Connection, entity_id: int) -> int:
    found: int = conn.execute(
        text("SELECT canonical_id FROM corpus.entities WHERE entity_id = :e"), {"e": entity_id}
    ).scalar_one()
    return found


def test_an_entity_inserted_without_a_canonical_is_its_own_canonical(conn: Connection) -> None:
    entity = _entity(conn)
    assert _canonical_of(conn, entity) == entity
    conn.rollback()


def test_the_canonical_trigger_exists_on_entities_only_for_inserts(conn: Connection) -> None:
    rows = conn.execute(
        text(
            "SELECT t.tgname, p.proname, pg_get_triggerdef(t.oid) FROM pg_trigger t "
            "JOIN pg_proc p ON p.oid = t.tgfoid "
            "WHERE t.tgrelid = 'corpus.entities'::regclass AND NOT t.tgisinternal ORDER BY 1"
        )
    ).all()
    assert [(r[0], r[1]) for r in rows] == [
        ("entities_canonical_default", "entities_canonical_default"),
        ("entities_canonical_is_canonical", "entities_canonical_is_canonical"),
        ("entities_reference_alone", "entities_reference_alone"),
        ("entities_reference_id", "entities_reference_id"),
    ]
    assert "BEFORE INSERT" in rows[0][2]
    assert "AFTER INSERT OR UPDATE OF canonical_id" in rows[1][2]
    assert "DEFERRABLE INITIALLY DEFERRED" in rows[1][2]
    assert "BEFORE INSERT OR UPDATE OF canonical_id" in rows[2][2]
    assert "BEFORE INSERT OR UPDATE OF natural_id" in rows[3][2]


def test_a_member_keeps_the_canonical_it_names(conn: Connection) -> None:
    canonical = _entity(conn)
    member = _entity(conn, "2", canonical_id=canonical)
    assert _canonical_of(conn, member) == canonical
    assert _canonical_of(conn, canonical) == canonical
    conn.rollback()


def test_a_canonical_naming_no_row_is_refused_at_commit(conn: Connection) -> None:
    _entity(conn, canonical_id=999_999_999)
    with pytest.raises(sa_exc.IntegrityError, match="entities_canonical_fkey"):
        conn.commit()
    conn.rollback()


def test_a_canonical_lookup_returns_the_canonical_and_its_members(conn: Connection) -> None:
    canonical = _entity(conn)
    member = _entity(conn, "2", canonical_id=canonical)
    _entity(conn, "3")
    found = conn.execute(
        text("SELECT entity_id FROM corpus.entities WHERE canonical_id = :c"), {"c": canonical}
    ).scalars()
    assert sorted(found) == sorted([canonical, member])
    conn.rollback()


def test_an_entity_is_unique_by_natural_id(conn: Connection) -> None:
    _entity(conn)
    with pytest.raises(sa_exc.IntegrityError, match="entities_natural_id_key"):
        _entity(conn, "2", natural_id="person:p1")
    conn.rollback()


def _identifier(conn: Connection, entity_id: int, scheme: str, value: str) -> None:
    conn.execute(
        insert(corpus_metadata.tables["corpus.entity_identifiers"]).values(
            entity_id=entity_id, scheme=scheme, value=value
        )
    )


def test_an_identifier_belongs_to_one_entity_and_one_value_per_scheme(conn: Connection) -> None:
    first, second = _entity(conn), _entity(conn, "2")
    _identifier(conn, first, "wikidata", "Q1")
    _identifier(conn, first, "isni", "Q1")
    _identifier(conn, second, "wikidata", "Q2")
    with pytest.raises(sa_exc.IntegrityError, match="entity_identifiers_scheme_value_key"):
        _identifier(conn, second, "isni", "Q1")
    conn.rollback()
    first = _entity(conn)
    _identifier(conn, first, "wikidata", "Q1")
    with pytest.raises(sa_exc.IntegrityError, match="entity_identifiers_pkey"):
        _identifier(conn, first, "wikidata", "Q9")
    conn.rollback()


def _claim(conn: Connection, entity_id: int, item_id: int, scheme: str, value: str) -> None:
    conn.execute(
        insert(corpus_metadata.tables["corpus.entity_identifier_claims"]).values(
            entity_id=entity_id, item_id=item_id, scheme=scheme, value=value
        )
    )


def _claims(conn: Connection) -> int:
    count = "SELECT count(*) FROM corpus.entity_identifier_claims"
    return int(conn.execute(text(count)).scalar_one())


def test_two_entities_and_two_items_may_each_claim_one_identifier(conn: Connection) -> None:
    source = _source(conn)
    items = [_item(conn, source, n) for n in ("1", "2")]
    first, second = _entity(conn), _entity(conn, "2")
    for entity in (first, second):
        for item in items:
            _claim(conn, entity, item, "reg", "1")
    _claim(conn, first, items[0], "reg", "2")
    assert _claims(conn) == 5
    with pytest.raises(sa_exc.IntegrityError, match="entity_identifier_claims_pkey"):
        _claim(conn, first, items[0], "reg", "1")
    conn.rollback()


@pytest.mark.parametrize(("scheme", "value"), [("", "1"), ("reg", "")])
def test_an_identifier_claim_states_a_scheme_and_a_value(
    conn: Connection, scheme: str, value: str
) -> None:
    item = _item(conn, _source(conn))
    with pytest.raises(sa_exc.IntegrityError, match="entity_identifier_claims_stated_check"):
        _claim(conn, _entity(conn), item, scheme, value)
    conn.rollback()


@pytest.mark.parametrize("parent", ["entities", "content_items"])
def test_an_identifier_claim_goes_with_its_entity_and_with_its_item(
    conn: Connection, parent: str
) -> None:
    item = _item(conn, _source(conn))
    _claim(conn, _entity(conn), item, "reg", "1")
    conn.execute(text(f"DELETE FROM corpus.{parent}"))
    assert _claims(conn) == 0
    conn.rollback()


def test_the_identifier_claims_revision_downgrades_and_upgrades_again(url: str) -> None:
    engine = create_engine(normalize_url(url))
    exists = text("SELECT to_regclass('corpus.entity_identifier_claims') IS NOT NULL")
    try:
        with engine.connect() as c:
            try:
                command.downgrade(migrate._config("corpus", c), "corpus_0045_identity_evidence")
                c.commit()
                assert not c.execute(exists).scalar_one()
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
            assert c.execute(exists).scalar_one()
    finally:
        engine.dispose()


def test_the_identifier_claims_revision_refuses_to_downgrade_while_a_claim_is_stored(
    url: str,
) -> None:
    """A build may have joined by the claims and written rows from them, which the revision
    before this one would read as somebody else's."""
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            item = _item(c, _source(c))
            _claim(c, _entity(c), item, "reg", "1")
            c.commit()
            try:
                with pytest.raises(RuntimeError, match="corpus_0046 downgrade refused"):
                    command.downgrade(migrate._config("corpus", c), "corpus_0045_identity_evidence")
                c.rollback()
                assert _claims(c) == 1
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.execute(text("DELETE FROM corpus.content_items"))
                c.execute(text("DELETE FROM corpus.sources"))
                c.execute(text("DELETE FROM corpus.entities"))
                c.commit()
    finally:
        engine.dispose()


def test_an_entitys_identifiers_go_with_it(conn: Connection) -> None:
    entity = _entity(conn)
    _identifier(conn, entity, "wikidata", "Q1")
    conn.execute(text("DELETE FROM corpus.entities WHERE entity_id = :e"), {"e": entity})
    assert conn.execute(text("SELECT count(*) FROM corpus.entity_identifiers")).scalar_one() == 0
    conn.rollback()


def test_at_most_one_identity_build_is_published(conn: Connection) -> None:
    first = _build(conn, "published")
    with pytest.raises(sa_exc.IntegrityError, match="identity_builds_one_published_idx"):
        _build(conn, "published")
    conn.rollback()
    first = _build(conn, "published")
    _build(conn, "built")
    _build(conn, "retired")
    conn.execute(
        text("UPDATE corpus.identity_builds SET state = 'retired' WHERE build_id = :b"),
        {"b": first},
    )
    _build(conn, "published")
    conn.rollback()


def test_an_identity_build_refuses_a_bad_state(conn: Connection) -> None:
    with pytest.raises(sa_exc.IntegrityError, match="identity_builds_state_check"):
        _build(conn, "draft")
    conn.rollback()


@pytest.mark.parametrize(
    ("fields", "constraint"),
    [
        ({"scope": "place"}, "identity_changes_scope_check"),
        ({"action": "split"}, "identity_changes_action_check"),
        ({"basis": "guess"}, "identity_changes_basis_check"),
        ({"status": "pending"}, "identity_changes_status_check"),
    ],
)
def test_an_identity_change_refuses_a_bad_scope_action_basis_or_status(
    conn: Connection, fields: dict[str, object], constraint: str
) -> None:
    build = _build(conn)
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        _decision(conn, build, **fields)
    conn.rollback()


def test_an_identity_change_gets_a_uuid_and_is_accepted_by_default(conn: Connection) -> None:
    decision = _decision(conn, _build(conn))
    assert isinstance(decision, uuid.UUID)
    assert (
        conn.execute(
            text("SELECT status FROM corpus.identity_changes WHERE decision_id = :d"),
            {"d": decision},
        ).scalar_one()
        == "accepted"
    )
    conn.rollback()


def test_a_cluster_refuses_a_bad_scope_or_an_empty_member_count(conn: Connection) -> None:
    build, entity = _build(conn), _entity(conn)
    table = corpus_metadata.tables["corpus.identity_clusters"]
    values = {"build_id": build, "cluster_id": entity, "canonical_id": entity}
    with pytest.raises(sa_exc.IntegrityError, match="identity_clusters_scope_check"):
        conn.execute(insert(table).values(**values, scope="place", member_count=1))
    conn.rollback()
    build, entity = _build(conn), _entity(conn)
    values = {"build_id": build, "cluster_id": entity, "canonical_id": entity}
    with pytest.raises(sa_exc.IntegrityError, match="identity_clusters_member_count_check"):
        conn.execute(insert(table).values(**values, scope="person", member_count=0))
    conn.rollback()


def test_a_member_must_name_a_cluster_of_its_own_build(conn: Connection) -> None:
    first, second = _build(conn), _build(conn)
    canonical, other = _entity(conn), _entity(conn, "2")
    _cluster(conn, first, canonical, canonical)
    _member(conn, first, canonical, canonical)
    with pytest.raises(sa_exc.IntegrityError, match="identity_members_cluster_fkey"):
        _member(conn, second, canonical, other)
    conn.rollback()


def test_a_member_is_of_its_clusters_scope(conn: Connection) -> None:
    build = _build(conn)
    canonical, other = _entity(conn), _entity(conn, "2")
    _cluster(conn, build, canonical, canonical)
    with pytest.raises(sa_exc.IntegrityError, match="identity_members_cluster_fkey"):
        _member(conn, build, canonical, other, scope="topic")
    conn.rollback()


def test_a_written_id_is_in_one_cluster_per_build(conn: Connection) -> None:
    build = _build(conn)
    canonical, other = _entity(conn), _entity(conn, "2")
    _cluster(conn, build, canonical, canonical)
    _cluster(conn, build, other, other)
    _member(conn, build, canonical, canonical)
    with pytest.raises(sa_exc.IntegrityError, match="identity_members_pkey"):
        _member(conn, build, other, canonical)
    conn.rollback()


def test_deleting_a_build_deletes_its_clusters_members_and_changes(conn: Connection) -> None:
    build = _build(conn)
    canonical = _entity(conn)
    decision = _decision(conn, build)
    _cluster(conn, build, canonical, canonical)
    _member(conn, build, canonical, canonical, decision_id=decision)
    conn.execute(text("DELETE FROM corpus.identity_builds WHERE build_id = :b"), {"b": build})
    for name in ("identity_changes", "identity_clusters", "identity_members"):
        table = corpus_metadata.tables[f"corpus.{name}"]
        assert conn.execute(select(func.count()).select_from(table)).scalar_one() == 0
    conn.rollback()


def test_a_segment_speaker_must_be_an_entity_and_is_cleared_when_it_goes(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    with pytest.raises(sa_exc.IntegrityError, match="segments_speaker_fkey"):
        _segment(conn, item, document, 0, speaker_id=999_999_999)
    conn.rollback()
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    speaker = _entity(conn)
    _segment(conn, item, document, 0, speaker_id=speaker)
    conn.execute(text("DELETE FROM corpus.entities WHERE entity_id = :e"), {"e": speaker})
    assert conn.execute(text("SELECT speaker_id FROM corpus.segments")).scalar_one() is None
    conn.rollback()


def _chunk(conn: Connection, item_id: int, document_id: int, **fields: object) -> int:
    values = {
        "natural_id": "chunk:1",
        "item_id": item_id,
        "document_id": document_id,
        "start_seq": 0,
        "start_offset": 0,
        "end_seq": 0,
        "end_offset": 10,
        **fields,
    }
    table = corpus_metadata.tables["corpus.search_chunks"]
    chunk_id: int = conn.execute(
        insert(table).values(values).returning(table.c.chunk_id)
    ).scalar_one()
    return chunk_id


def test_a_chunk_spans_segments_and_carries_every_speaker_of_its_range(conn: Connection) -> None:
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    chunk = _chunk(conn, item, document, end_seq=3, end_offset=0, speakers=[7, 9])
    assert conn.execute(
        text("SELECT speakers FROM corpus.search_chunks WHERE chunk_id = :c"), {"c": chunk}
    ).scalar_one() == [7, 9]
    # The speaker filter reads the GIN index's operator.
    assert (
        conn.execute(
            text("SELECT count(*) FROM corpus.search_chunks WHERE speakers @> ARRAY[9]::bigint[]")
        ).scalar_one()
        == 1
    )
    conn.rollback()


@pytest.mark.parametrize(
    "span",
    [
        {"end_seq": 0, "end_offset": 0},  # empty
        {"start_seq": 2, "end_seq": 1, "end_offset": 50},  # ends before its start segment
        {"start_offset": 20, "end_offset": 10},  # ends before its start offset
        {"start_offset": -1},
    ],
)
def test_a_chunk_refuses_an_empty_or_backwards_span(
    conn: Connection, span: dict[str, object]
) -> None:
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    with pytest.raises(sa_exc.IntegrityError, match="search_chunks_(span|bounds)_check"):
        _chunk(conn, item, document, **span)
    conn.rollback()


def test_a_chunk_must_name_its_documents_own_item_and_goes_with_it(conn: Connection) -> None:
    source = _source(conn)
    item, other = _item(conn, source, "1"), _item(conn, source, "2")
    document = _document(conn, item)
    with pytest.raises(sa_exc.IntegrityError, match="search_chunks_document_fkey"):
        _chunk(conn, other, document)
    conn.rollback()
    item = _item(conn, _source(conn))
    document = _document(conn, item)
    _chunk(conn, item, document)
    with pytest.raises(sa_exc.IntegrityError, match="search_chunks_natural_id_key"):
        _chunk(conn, item, document)
    conn.rollback()
    item = _item(conn, _source(conn))
    _chunk(conn, item, _document(conn, item))
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.search_chunks")).scalar_one() == 0
    conn.rollback()


def _embedding(conn: Connection, **fields: object) -> None:
    values = {
        "kind": "insight",
        "object_id": "insight:1",
        "model": "minilm-l6-v2",
        "text_hash": "h",
        "dims": 3,
        "vector": [0.1, 0.2, 0.3],
        **fields,
    }
    conn.execute(insert(corpus_metadata.tables["corpus.embeddings"]).values(values))


def test_an_embedding_is_one_per_object_and_model(conn: Connection) -> None:
    _embedding(conn)
    _embedding(conn, model="other")
    with pytest.raises(sa_exc.IntegrityError, match="embeddings_pkey"):
        _embedding(conn)
    conn.rollback()


@pytest.mark.parametrize("kind", ["storyline", "news", "topic_label"])
def test_an_embedding_takes_the_kinds_the_index_and_the_enrichers_write(
    conn: Connection, kind: str
) -> None:
    _embedding(conn, kind=kind, object_id=f"{kind}:1")
    conn.rollback()


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "episode"},
        {"dims": 4},
        {"dims": 0, "vector": []},
        {"vector": [[0.1, 0.2, 0.3]], "dims": 3},
    ],
)
def test_an_embedding_refuses_a_bad_kind_or_a_vector_not_of_its_dims(
    conn: Connection, fields: dict[str, object]
) -> None:
    with pytest.raises(sa_exc.IntegrityError, match="embeddings_(kind|dims)_check"):
        _embedding(conn, **fields)
    conn.rollback()


def test_the_corpus_revision_is_one_row_starting_at_zero(conn: Connection) -> None:
    # The live count is not asserted: the rows harness keeps it counting across this worker's
    # tests (tests/_corpus_rows.py), so it is 0 only when no import ran first.
    assert conn.execute(text("SELECT id FROM corpus.corpus_revision")).scalars().all() == [1]
    default = conn.execute(
        text(
            "SELECT column_default FROM information_schema.columns WHERE table_schema = 'corpus'"
            " AND table_name = 'corpus_revision' AND column_name = 'revision'"
        )
    ).scalar_one()
    assert default == "0"
    with pytest.raises(sa_exc.IntegrityError, match="corpus_revision_revision_check"):
        conn.execute(text("UPDATE corpus.corpus_revision SET revision = -1"))
    conn.rollback()
    with pytest.raises(sa_exc.IntegrityError, match="corpus_revision_one_row_check"):
        conn.execute(text("INSERT INTO corpus.corpus_revision (id) VALUES (2)"))
    conn.rollback()
    with pytest.raises(sa_exc.IntegrityError, match="corpus_revision_pkey"):
        conn.execute(text("INSERT INTO corpus.corpus_revision DEFAULT VALUES"))
    conn.rollback()


def _insight(conn: Connection, item_id: int, document_id: int, **fields: object) -> int:
    values = {
        "natural_id": "insight:1",
        "item_id": item_id,
        "document_id": document_id,
        "insight_type": "claim",
        "rank": 0,
        "routing_tag": "surface",
        "text_origin": "authored",
        "text": "A claim.",
        **fields,
    }
    table = corpus_metadata.tables["corpus.insights"]
    insight_id: int = conn.execute(
        insert(table).values(values).returning(table.c.insight_id)
    ).scalar_one()
    return insight_id


def _evidence(conn: Connection, item_id: int, document_id: int, **fields: object) -> int:
    values = {
        "natural_id": "quote:1",
        "item_id": item_id,
        "document_id": document_id,
        "start_seq": 0,
        "start_offset": 0,
        "end_seq": 0,
        "end_offset": 10,
        "text": "A quote.",
        **fields,
    }
    table = corpus_metadata.tables["corpus.evidence"]
    evidence_id: int = conn.execute(
        insert(table).values(values).returning(table.c.evidence_id)
    ).scalar_one()
    return evidence_id


def _doc(conn: Connection) -> tuple[int, int]:
    item = _item(conn, _source(conn))
    return item, _document(conn, item)


def _cluster_build(conn: Connection, state: str = "built") -> int:
    table = corpus_metadata.tables["corpus.cluster_builds"]
    build: int = conn.execute(
        insert(table).values(rule_version="1", state=state).returning(table.c.build_id)
    ).scalar_one()
    return build


def _group(conn: Connection, build: int, natural_id: str, kind: str = "storyline") -> int:
    ids = corpus_metadata.tables["corpus.cluster_ids"]
    cluster: int = conn.execute(
        insert(ids).values(kind=kind, natural_id=natural_id).returning(ids.c.cluster_id)
    ).scalar_one()
    conn.execute(
        insert(corpus_metadata.tables["corpus.clusters"]).values(
            build_id=build, cluster_id=cluster, kind=kind, label=natural_id, position=0
        )
    )
    return cluster


def test_one_cluster_build_and_one_build_per_enricher_are_published(conn: Connection) -> None:
    _cluster_build(conn, "published")
    with pytest.raises(sa_exc.IntegrityError, match="cluster_builds_one_published_idx"):
        _cluster_build(conn, "published")
    conn.rollback()
    builds = corpus_metadata.tables["corpus.enrichment_builds"]
    conn.execute(insert(builds).values(enricher_id="topic_similarity", state="published"))
    conn.execute(insert(builds).values(enricher_id="guest_coappearance", state="published"))
    with pytest.raises(sa_exc.IntegrityError, match="enrichment_builds_one_published_idx"):
        conn.execute(insert(builds).values(enricher_id="topic_similarity", state="published"))
    conn.rollback()


def _projection_build(conn: Connection, state: str = "built") -> int:
    table = corpus_metadata.tables["corpus.projection_builds"]
    build: int = conn.execute(
        insert(table).values(state=state).returning(table.c.build_id)
    ).scalar_one()
    return build


def test_one_projection_build_is_published_and_a_week_is_a_monday(conn: Connection) -> None:
    _projection_build(conn, "published")
    with pytest.raises(sa_exc.IntegrityError, match="projection_builds_one_published_idx"):
        _projection_build(conn, "published")
    conn.rollback()
    build, entity = _projection_build(conn), _entity(conn)
    weeks = corpus_metadata.tables["corpus.entity_weeks"]
    row = dict(build_id=build, kind="topic", entity_id=entity, items=1, insights=0)
    conn.execute(insert(weeks).values(week=date(2026, 11, 23), **row))
    with pytest.raises(sa_exc.IntegrityError, match="entity_weeks_monday_check"):
        conn.execute(insert(weeks).values(week=date(2026, 11, 24), **row))
    conn.rollback()


def test_a_reach_names_a_group_of_its_cluster_build_and_goes_with_it(conn: Connection) -> None:
    clusters_build = _cluster_build(conn)
    group = _group(conn, clusters_build, "thc:a")
    other_build = _cluster_build(conn)
    reach = corpus_metadata.tables["corpus.cluster_reach"]
    build = _projection_build(conn)
    conn.execute(
        insert(reach).values(
            build_id=build, cluster_build_id=clusters_build, cluster_id=group, reach=3
        )
    )
    with pytest.raises(sa_exc.IntegrityError, match="cluster_reach_cluster_fkey"):
        with conn.begin_nested():
            conn.execute(
                insert(reach).values(
                    build_id=_projection_build(conn),
                    cluster_build_id=other_build,
                    cluster_id=group,
                    reach=1,
                )
            )
    conn.execute(
        corpus_metadata.tables["corpus.cluster_builds"]
        .delete()
        .where(corpus_metadata.tables["corpus.cluster_builds"].c.build_id == clusters_build)
    )
    assert conn.execute(select(func.count()).select_from(reach)).scalar_one() == 0
    conn.rollback()


def test_a_ranking_ranks_once_per_build_and_goes_with_its_build(conn: Connection) -> None:
    build, person, other = _projection_build(conn), _entity(conn, "1"), _entity(conn, "2")
    rankings = corpus_metadata.tables["corpus.person_rankings"]
    conn.execute(
        insert(rankings).values(build_id=build, entity_id=person, items=2, insights=3, rank=0)
    )
    with pytest.raises(sa_exc.IntegrityError, match="person_rankings_rank_key"):
        with conn.begin_nested():
            conn.execute(
                insert(rankings).values(
                    build_id=build, entity_id=other, items=1, insights=1, rank=0
                )
            )
    topic = _entity(conn, "t", natural_id="topic:t", type="topic")
    speakers = corpus_metadata.tables["corpus.topic_speakers"]
    row = dict(build_id=build, topic_id=topic, items=1, insights=1)
    conn.execute(insert(speakers).values(person_id=person, rank=0, **row))
    with pytest.raises(sa_exc.IntegrityError, match="topic_speakers_rank_key"):
        with conn.begin_nested():
            conn.execute(insert(speakers).values(person_id=other, rank=0, **row))
    builds = corpus_metadata.tables["corpus.projection_builds"]
    conn.execute(builds.delete().where(builds.c.build_id == build))
    assert conn.execute(select(func.count()).select_from(rankings)).scalar_one() == 0
    assert conn.execute(select(func.count()).select_from(speakers)).scalar_one() == 0
    conn.rollback()


def test_a_topic_relation_belongs_to_a_projection_build(conn: Connection) -> None:
    a = _entity(conn, "a", natural_id="topic:a", type="topic")
    b = _entity(conn, "b", natural_id="topic:b", type="topic")
    relations = corpus_metadata.tables["corpus.topic_relations"]
    row = dict(topic_a=a, topic_b=b, kind="shares_insight", weight=2.0)
    with pytest.raises(sa_exc.IntegrityError, match="topic_relations_build_fkey"):
        with conn.begin_nested():
            conn.execute(insert(relations).values(build_id=987654321, **row))
    build = _projection_build(conn)
    conn.execute(insert(relations).values(build_id=build, **row))
    builds = corpus_metadata.tables["corpus.projection_builds"]
    conn.execute(builds.delete().where(builds.c.build_id == build))
    assert conn.execute(select(func.count()).select_from(relations)).scalar_one() == 0
    conn.rollback()


def test_a_cluster_member_is_a_topic_or_an_insight_never_both(conn: Connection) -> None:
    item, document = _doc(conn)
    build = _cluster_build(conn)
    group = _group(conn, build, "thc:one")
    members = corpus_metadata.tables["corpus.cluster_members"]
    topic = _entity(conn, natural_id="topic:ai", type="topic", label="AI", normalized_label="ai")
    insight = _insight(conn, item, document)
    conn.execute(insert(members).values(build_id=build, cluster_id=group, entity_id=topic))
    conn.execute(insert(members).values(build_id=build, cluster_id=group, insight_id=insight))
    with pytest.raises(sa_exc.IntegrityError, match="cluster_members_entity_key"):
        conn.execute(insert(members).values(build_id=build, cluster_id=group, entity_id=topic))
    conn.rollback()
    build = _cluster_build(conn)
    group = _group(conn, build, "thc:two")
    for values in ({}, {"entity_id": topic, "insight_id": insight}):
        with pytest.raises(sa_exc.IntegrityError, match="cluster_members_one_member_check"):
            conn.execute(insert(members).values(build_id=build, cluster_id=group, **values))
        conn.rollback()
        build = _cluster_build(conn)
        group = _group(conn, build, f"thc:x{len(values)}")


def test_a_group_id_is_durable_across_builds_and_a_parent_is_in_the_same_build(
    conn: Connection,
) -> None:
    clusters = corpus_metadata.tables["corpus.clusters"]
    first, second = _cluster_build(conn), _cluster_build(conn)
    parent = _group(conn, first, "sth:ai", kind="super_theme")
    child = _group(conn, first, "thc:agents")
    conn.execute(
        clusters.update()
        .where((clusters.c.build_id == first) & (clusters.c.cluster_id == child))
        .values(parent_id=parent)
    )
    conn.execute(
        insert(clusters).values(
            position=0, build_id=second, cluster_id=child, kind="storyline", label="x"
        )
    )
    with pytest.raises(sa_exc.IntegrityError, match="cluster_ids_natural_id_key"):
        _group(conn, second, "thc:agents")
    conn.rollback()
    first, second = _cluster_build(conn), _cluster_build(conn)
    parent = _group(conn, first, "sth:ai", kind="super_theme")
    child = _group(conn, second, "thc:agents")
    with pytest.raises(sa_exc.IntegrityError, match="clusters_parent_fkey"):
        conn.execute(
            clusters.update()
            .where((clusters.c.build_id == second) & (clusters.c.cluster_id == child))
            .values(parent_id=parent)
        )
    conn.rollback()


def test_an_id_change_is_a_successor_with_its_new_id_or_gone_without_one(conn: Connection) -> None:
    history = corpus_metadata.tables["corpus.cluster_id_history"]
    build = _cluster_build(conn)
    _group(conn, build, "tc:b")
    conn.execute(
        insert(history).values(
            build_id=build, old_natural_id="tc:a", new_natural_id="tc:b", change="successor"
        )
    )
    conn.execute(insert(history).values(build_id=build, old_natural_id="tc:c", change="gone"))
    for values in (
        {"old_natural_id": "tc:d", "change": "successor"},
        {"old_natural_id": "tc:e", "new_natural_id": "tc:f", "change": "gone"},
    ):
        with pytest.raises(sa_exc.IntegrityError, match="cluster_id_history_change_check"):
            conn.execute(insert(history).values(build_id=build, **values))
        conn.rollback()
        build = _cluster_build(conn)


def test_an_enrichment_output_is_one_per_scope_and_owner_corpus_rows_included(
    conn: Connection,
) -> None:
    builds = corpus_metadata.tables["corpus.enrichment_builds"]
    outputs = corpus_metadata.tables["corpus.enrichment_outputs"]
    build = conn.execute(
        insert(builds)
        .values(enricher_id="grounding_rate", state="built")
        .returning(builds.c.build_id)
    ).scalar_one()
    row = {"build_id": build, "enricher_id": "grounding_rate", "scope": "corpus", "output": {}}
    conn.execute(insert(outputs).values(**row))
    with pytest.raises(sa_exc.IntegrityError, match="enrichment_outputs_key"):
        conn.execute(insert(outputs).values(**row))
    conn.rollback()


def test_an_insight_is_unique_by_natural_id_and_defaults_to_visible(conn: Connection) -> None:
    item, document = _doc(conn)
    insight = _insight(conn, item, document)
    assert conn.execute(
        text("SELECT visible FROM corpus.insights WHERE insight_id = :i"), {"i": insight}
    ).scalar_one()
    with pytest.raises(sa_exc.IntegrityError, match="insights_natural_id_key"):
        _insight(conn, item, document)
    conn.rollback()


@pytest.mark.parametrize(
    ("fields", "constraint"),
    [
        ({"insight_type": "opinion"}, "insights_type_check"),
        ({"text_origin": "spoken"}, "insights_text_origin_check"),
        ({"rank": -1}, "insights_rank_check"),
        ({"routing_tag": "hide"}, "insights_routing_tag_check"),
        ({"tier": 4}, "insights_tier_check"),
        ({"grounding_confidence": 1.5}, "insights_unit_check"),
        ({"position_hint": -0.1}, "insights_unit_check"),
    ],
)
def test_an_insight_refuses_a_type_origin_rank_or_score_outside_the_gi_ontology(
    conn: Connection, fields: dict[str, object], constraint: str
) -> None:
    item, document = _doc(conn)
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        _insight(conn, item, document, **fields)
    conn.rollback()


def test_an_insight_accepts_every_gi_type_and_unscored_confidence(conn: Connection) -> None:
    item, document = _doc(conn)
    for n, kind in enumerate(("claim", "recommendation", "observation", "question", "unknown")):
        _insight(
            conn, item, document, natural_id=f"insight:{n}", insight_type=kind, position_hint=1
        )
    conn.rollback()


def test_an_insight_must_name_its_documents_own_item_and_goes_with_it(conn: Connection) -> None:
    source = _source(conn)
    item, other = _item(conn, source, "1"), _item(conn, source, "2")
    document = _document(conn, item)
    with pytest.raises(sa_exc.IntegrityError, match="insights_document_fkey"):
        _insight(conn, other, document)
    conn.rollback()
    item, document = _doc(conn)
    _insight(conn, item, document)
    conn.execute(text("DELETE FROM corpus.documents WHERE document_id = :d"), {"d": document})
    assert conn.execute(text("SELECT count(*) FROM corpus.insights")).scalar_one() == 0
    conn.rollback()


def test_an_insights_item_rank_index_orders_by_rank_ascending(conn: Connection) -> None:
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    assert re.search(r"\(item_id, rank\)$", defs["insights_item_rank_idx"])


@pytest.mark.parametrize(
    ("span", "constraint"),
    [
        ({"end_seq": 0, "end_offset": 0}, "evidence_span_check"),  # empty
        ({"start_seq": 2, "end_seq": 1, "end_offset": 50}, "evidence_span_check"),
        ({"start_offset": 20, "end_offset": 10}, "evidence_span_check"),
        ({"start_offset": -1}, "evidence_bounds_check"),
        ({"start_ms": 5}, "evidence_ms_check"),  # one end of the time range only
        ({"start_ms": 9, "end_ms": 5}, "evidence_ms_check"),
        ({"start_ms": -1, "end_ms": 5}, "evidence_ms_check"),
        ({"char_start": 5}, "evidence_char_check"),  # one end of the body span only
        ({"char_start": 9, "char_end": 9}, "evidence_char_check"),
        ({"char_start": -1, "char_end": 5}, "evidence_char_check"),
    ],
)
def test_evidence_refuses_an_empty_backwards_or_half_timed_span(
    conn: Connection, span: dict[str, object], constraint: str
) -> None:
    item, document = _doc(conn)
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        _evidence(conn, item, document, **span)
    conn.rollback()


def test_evidence_keeps_its_body_span_and_translation(conn: Connection) -> None:
    item, document = _doc(conn)
    evidence_id = _evidence(conn, item, document, char_start=0, char_end=12, translated_from="de")
    got = conn.execute(
        text(
            "SELECT char_start, char_end, translated_from FROM corpus.evidence"
            " WHERE evidence_id = :e"
        ),
        {"e": evidence_id},
    ).one()
    assert tuple(got) == (0, 12, "de")


def test_evidence_may_be_untimed_and_is_unique_by_natural_id(conn: Connection) -> None:
    item, document = _doc(conn)
    _evidence(conn, item, document, start_ms=None, end_ms=None)
    _evidence(conn, item, document, natural_id="quote:2", start_ms=0, end_ms=0)
    with pytest.raises(sa_exc.IntegrityError, match="evidence_natural_id_key"):
        _evidence(conn, item, document)
    conn.rollback()


def test_evidence_must_name_its_documents_own_item_and_goes_with_it(conn: Connection) -> None:
    source = _source(conn)
    item, other = _item(conn, source, "1"), _item(conn, source, "2")
    document = _document(conn, item)
    with pytest.raises(sa_exc.IntegrityError, match="evidence_document_fkey"):
        _evidence(conn, other, document)
    conn.rollback()
    item, document = _doc(conn)
    _evidence(conn, item, document)
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.evidence")).scalar_one() == 0
    conn.rollback()


def test_an_evidence_speaker_must_be_an_entity_and_is_cleared_when_it_goes(
    conn: Connection,
) -> None:
    item, document = _doc(conn)
    with pytest.raises(sa_exc.IntegrityError, match="evidence_speaker_fkey"):
        _evidence(conn, item, document, speaker_id=999_999_999)
    conn.rollback()
    item, document = _doc(conn)
    speaker = _entity(conn)
    _evidence(conn, item, document, speaker_id=speaker)
    conn.execute(text("DELETE FROM corpus.entities WHERE entity_id = :e"), {"e": speaker})
    assert conn.execute(text("SELECT speaker_id FROM corpus.evidence")).scalar_one() is None
    conn.rollback()


def test_the_evidence_speaker_index_is_partial_on_a_known_speaker(conn: Connection) -> None:
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    assert re.search(
        r"\(speaker_id, item_id\) WHERE \(speaker_id IS NOT NULL\)$", defs["evidence_speaker_idx"]
    )


def test_the_segments_commercial_index_is_partial_on_commercial(conn: Connection) -> None:
    """Common's canonical insights read the insights a quote's commercial segments cover; with no
    index on ``voice_type`` that read scanned every segment and passed corpus_ro's 5 s timeout on
    prod (2026-12-13 02:09Z). The index holds the commercial segments only (corpus_0037)."""
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    assert re.search(
        r"ON ONLY corpus\.segments USING btree \(item_id, document_id, seq\) "
        r"WHERE \(voice_type = 'commercial'::text\)$",
        defs["segments_commercial_idx"],
    )
    children = conn.execute(
        text(
            "SELECT count(*) FROM pg_inherits WHERE inhparent = "
            "'corpus.segments_commercial_idx'::regclass"
        )
    ).scalar_one()
    assert children == len(_partitions(conn)) == 16


def test_documents_retired_is_keyed_by_the_series_and_names_its_item_and_migration(
    conn: Connection,
) -> None:
    """corpus_0038: the marker the writers read before they write a document (migration 0084's
    cleaned transcripts). One row per (item, kind, variant); it follows its item, not its
    migration; the lists of ``documents`` are its checks."""
    columns = [
        (r[0], r[1], r[2])
        for r in conn.execute(
            text(
                "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = 'corpus' AND table_name = 'documents_retired' "
                "ORDER BY ordinal_position"
            )
        ).all()
    ]
    assert columns == [
        ("item_id", "bigint", "NO"),
        ("kind", "text", "NO"),
        ("variant", "text", "NO"),
        ("migration_id", "bigint", "NO"),
        ("retired_at", "timestamp with time zone", "NO"),
    ]
    constraints: dict[str, str] = dict(
        conn.execute(
            text(
                "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                "WHERE conrelid = 'corpus.documents_retired'::regclass"
            )
        ).all()
    )
    assert constraints["documents_retired_pkey"] == "PRIMARY KEY (item_id, kind, variant)"
    assert constraints["documents_retired_item_fkey"] == (
        "FOREIGN KEY (item_id) REFERENCES corpus.content_items(item_id) ON DELETE CASCADE"
    )
    assert constraints["documents_retired_migration_fkey"] == (
        "FOREIGN KEY (migration_id) REFERENCES corpus.corpus_migrations(migration_id)"
    )
    assert "'cleaned'" in constraints["documents_retired_variant_check"]
    assert (
        conn.execute(
            text(
                "SELECT indexdef FROM pg_indexes WHERE schemaname = 'corpus' "
                "AND indexname = 'documents_retired_migration_idx'"
            )
        )
        .scalar_one()
        .endswith("USING btree (migration_id)")
    )
    # The kind is the content type's declaration, checked by the writers (corpus_0039).
    assert "documents_retired_kind_check" not in constraints
    assert conn.execute(text("SELECT count(*) FROM corpus.documents_retired")).scalar_one() == 0


def test_a_quotes_commercial_probe_reads_the_commercial_index(conn: Connection) -> None:
    """The covered read's probe, a quote's own document and seq range among the commercial
    segments, is answered from the partial index (on a fixture too small for the planner to choose
    it, so sequential scans are off, as they cost the most on the full corpus)."""
    item = _item(conn, _source(conn))
    doc = _document(conn, item, variant="adfree")
    for seq, voice in ((0, "commercial"), (1, None), (2, "commercial")):
        conn.execute(
            insert(corpus_metadata.tables["corpus.segments"]).values(
                item_id=item, document_id=doc, seq=seq, text=f"s{seq}", voice_type=voice
            )
        )
    conn.execute(text("ANALYZE corpus.segments"))
    conn.execute(text("SET LOCAL enable_seqscan = off"))
    plan = "\n".join(
        r[0]
        for r in conn.execute(
            text(
                "EXPLAIN SELECT 1 FROM corpus.segments WHERE item_id = :i AND document_id = :d "
                "AND seq BETWEEN 0 AND 1 AND voice_type = 'commercial'"
            ),
            {"i": item, "d": doc},
        ).all()
    )
    children = {
        r[0]
        for r in conn.execute(
            text(
                "SELECT inhrelid::regclass::text FROM pg_inherits WHERE inhparent = "
                "'corpus.segments_commercial_idx'::regclass"
            )
        ).all()
    }
    assert any(c.split(".")[-1] in plan for c in children), plan


def test_every_foreign_key_has_an_index_that_starts_with_its_columns(conn: Connection) -> None:
    # A delete of a parent row checks (and cascades into) its children by these columns; with no
    # index each one scans the child table. A wipe after the KG importer stalled for 27+ minutes on
    # segments.speaker_id (public, 2026-11-27).
    unindexed = conn.execute(
        text(
            "SELECT c.conname FROM pg_constraint c "
            "JOIN pg_namespace n ON n.oid = c.connamespace AND n.nspname = 'corpus' "
            "WHERE c.contype = 'f' AND c.conparentid = 0 AND NOT EXISTS ("
            "  SELECT 1 FROM pg_index i WHERE i.indrelid = c.conrelid"
            "  AND (i.indkey::int2[])[0:array_length(c.conkey, 1) - 1] @> c.conkey"
            "  AND (i.indkey::int2[])[0:array_length(c.conkey, 1) - 1] <@ c.conkey) "
            "ORDER BY 1"
        )
    ).scalars()
    assert list(unindexed) == []


def test_a_support_is_one_per_insight_and_evidence_and_goes_with_either(conn: Connection) -> None:
    item, document = _doc(conn)
    insight, evidence = _insight(conn, item, document), _evidence(conn, item, document)
    support = corpus_metadata.tables["corpus.insight_support"]
    conn.execute(insert(support).values(insight_id=insight, evidence_id=evidence, ord=0))
    with pytest.raises(sa_exc.IntegrityError, match="insight_support_pkey"):
        conn.execute(insert(support).values(insight_id=insight, evidence_id=evidence, ord=1))
    conn.rollback()
    item, document = _doc(conn)
    insight, evidence = _insight(conn, item, document), _evidence(conn, item, document)
    with pytest.raises(sa_exc.IntegrityError, match="insight_support_ord_check"):
        conn.execute(insert(support).values(insight_id=insight, evidence_id=evidence, ord=-1))
    conn.rollback()
    for parent in ("insight", "evidence"):
        item, document = _doc(conn)
        insight, evidence = _insight(conn, item, document), _evidence(conn, item, document)
        conn.execute(insert(support).values(insight_id=insight, evidence_id=evidence, ord=0))
        if parent == "insight":
            conn.execute(text("DELETE FROM corpus.insights WHERE insight_id = :i"), {"i": insight})
        else:
            conn.execute(
                text("DELETE FROM corpus.evidence WHERE evidence_id = :e"), {"e": evidence}
            )
        assert conn.execute(text("SELECT count(*) FROM corpus.insight_support")).scalar_one() == 0
        conn.rollback()


def _mention(
    conn: Connection, insight_id: int, entity_id: int, item_id: int, **fields: object
) -> None:
    values = {
        "insight_id": insight_id,
        "entity_id": entity_id,
        "kind": "ABOUT",
        "item_id": item_id,
        "rank": 0,
        **fields,
    }
    conn.execute(insert(corpus_metadata.tables["corpus.insight_mentions"]).values(values))


def test_a_mention_is_one_per_insight_kind_and_entity(conn: Connection) -> None:
    item, document = _doc(conn)
    insight, entity = _insight(conn, item, document), _entity(conn)
    _mention(conn, insight, entity, item)
    _mention(conn, insight, entity, item, kind="MENTIONS_PERSON")
    with pytest.raises(sa_exc.IntegrityError, match="insight_mentions_pkey"):
        _mention(conn, insight, entity, item)
    conn.rollback()


@pytest.mark.parametrize(
    ("fields", "constraint"),
    [
        ({"kind": "MENTIONS"}, "insight_mentions_kind_check"),
        ({"kind": "about"}, "insight_mentions_kind_check"),
        ({"rank": -1}, "insight_mentions_rank_check"),
    ],
)
def test_a_mention_refuses_a_kind_outside_the_gi_edge_types_or_a_negative_rank(
    conn: Connection, fields: dict[str, object], constraint: str
) -> None:
    item, document = _doc(conn)
    insight, entity = _insight(conn, item, document), _entity(conn)
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        _mention(conn, insight, entity, item, **fields)
    conn.rollback()


def test_a_mention_needs_its_entity_and_item_and_goes_with_its_insight(conn: Connection) -> None:
    item, document = _doc(conn)
    insight, entity = _insight(conn, item, document), _entity(conn)
    with pytest.raises(sa_exc.IntegrityError, match="insight_mentions_entity_fkey"):
        _mention(conn, insight, 999_999_999, item)
    conn.rollback()
    item, document = _doc(conn)
    insight, entity = _insight(conn, item, document), _entity(conn)
    with pytest.raises(sa_exc.IntegrityError, match="insight_mentions_item_fkey"):
        _mention(conn, insight, entity, 999_999_999)
    conn.rollback()
    item, document = _doc(conn)
    insight, entity = _insight(conn, item, document), _entity(conn)
    _mention(conn, insight, entity, item)
    conn.execute(text("DELETE FROM corpus.insights WHERE insight_id = :i"), {"i": insight})
    assert conn.execute(text("SELECT count(*) FROM corpus.insight_mentions")).scalar_one() == 0
    conn.rollback()


def test_the_mention_index_covers_a_topics_top_insights_with_the_item(conn: Connection) -> None:
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    assert re.search(
        r"\(entity_id, kind, rank, insight_id\) INCLUDE \(item_id\)$",
        defs["insight_mentions_entity_rank_idx"],
    )


def test_an_attribution_is_one_per_insight_and_person_and_goes_with_its_insight(
    conn: Connection,
) -> None:
    item, document = _doc(conn)
    insight, person = _insight(conn, item, document), _entity(conn)
    table = corpus_metadata.tables["corpus.insight_attribution"]
    values = {"insight_id": insight, "person_id": person, "item_id": item}
    conn.execute(insert(table).values(values))
    with pytest.raises(sa_exc.IntegrityError, match="insight_attribution_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()
    item, document = _doc(conn)
    insight = _insight(conn, item, document)
    values = {"insight_id": insight, "person_id": 0, "item_id": item}
    with pytest.raises(sa_exc.IntegrityError, match="insight_attribution_person_fkey"):
        conn.execute(insert(table).values({**values, "person_id": 999_999_999}))
    conn.rollback()
    item, document = _doc(conn)
    insight, person = _insight(conn, item, document), _entity(conn)
    conn.execute(insert(table).values(insight_id=insight, person_id=person, item_id=item))
    conn.execute(text("DELETE FROM corpus.insights WHERE insight_id = :i"), {"i": insight})
    assert conn.execute(text("SELECT count(*) FROM corpus.insight_attribution")).scalar_one() == 0
    conn.rollback()


def test_an_item_entity_is_one_per_item_entity_and_role_and_goes_with_its_item(
    conn: Connection,
) -> None:
    item = _item(conn, _source(conn))
    entity = _entity(conn)
    table = corpus_metadata.tables["corpus.item_entities"]
    values = {"item_id": item, "entity_id": entity, "role": "mentions", "content_type": "podcast"}
    conn.execute(insert(table).values(values))
    conn.execute(insert(table).values({**values, "role": "about"}))
    with pytest.raises(sa_exc.IntegrityError, match="item_entities_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()
    item = _item(conn, _source(conn))
    with pytest.raises(sa_exc.IntegrityError, match="item_entities_entity_fkey"):
        conn.execute(insert(table).values({**values, "item_id": item, "entity_id": 999_999_999}))
    conn.rollback()
    item, entity = _item(conn, _source(conn)), _entity(conn)
    conn.execute(insert(table).values({**values, "item_id": item, "entity_id": entity}))
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.item_entities")).scalar_one() == 0
    conn.rollback()


def test_the_item_entity_indexes_serve_newest_first_of_every_type_or_of_one(
    conn: Connection,
) -> None:
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    assert re.search(
        r"\(entity_id, published_at DESC, item_id\)$", defs["item_entities_entity_published_idx"]
    )
    assert re.search(
        r"\(entity_id, content_type, published_at DESC, item_id\)$",
        defs["item_entities_entity_type_published_idx"],
    )


def test_a_person_role_is_one_per_item_person_and_role_of_a_known_role(conn: Connection) -> None:
    item, person = _item(conn, _source(conn)), _entity(conn)
    table = corpus_metadata.tables["corpus.person_roles"]
    values = {"item_id": item, "person_id": person, "role": "host"}
    conn.execute(insert(table).values(values))
    conn.execute(insert(table).values({**values, "role": "guest"}))
    with pytest.raises(sa_exc.IntegrityError, match="person_roles_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()
    item, person = _item(conn, _source(conn)), _entity(conn)
    with pytest.raises(sa_exc.IntegrityError, match="person_roles_role_check"):
        conn.execute(
            insert(table).values(
                {**values, "item_id": item, "person_id": person, "role": "co-host"}
            )
        )
    conn.rollback()
    item = _item(conn, _source(conn))
    with pytest.raises(sa_exc.IntegrityError, match="person_roles_person_fkey"):
        conn.execute(insert(table).values({**values, "item_id": item, "person_id": 999_999_999}))
    conn.rollback()
    item, person = _item(conn, _source(conn)), _entity(conn)
    conn.execute(insert(table).values({**values, "item_id": item, "person_id": person}))
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.person_roles")).scalar_one() == 0
    conn.rollback()


def test_an_item_node_is_one_per_item_and_entity_at_a_position_and_goes_with_its_item(
    conn: Connection,
) -> None:
    item, entity = _item(conn, _source(conn)), _entity(conn)
    table = corpus_metadata.tables["corpus.item_nodes"]
    values = {"item_id": item, "entity_id": entity, "position": 0, "props": {"label": "AI"}}
    conn.execute(insert(table).values(values))
    with pytest.raises(sa_exc.IntegrityError, match="item_nodes_pkey"):
        conn.execute(insert(table).values({**values, "position": 1}))
    conn.rollback()
    item, entity = _item(conn, _source(conn)), _entity(conn)
    with pytest.raises(sa_exc.IntegrityError, match="item_nodes_position_check"):
        conn.execute(
            insert(table).values({**values, "item_id": item, "entity_id": entity, "position": -1})
        )
    conn.rollback()
    item, entity = _item(conn, _source(conn)), _entity(conn)
    conn.execute(insert(table).values({**values, "item_id": item, "entity_id": entity}))
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.item_nodes")).scalar_one() == 0
    conn.rollback()


def test_an_index_fingerprint_is_one_per_scope_object_and_model(conn: Connection) -> None:
    table = corpus_metadata.tables["corpus.index_fingerprints"]
    values = {"scope": "item", "object_id": "episode:1", "model": "m", "fingerprint": "f"}
    conn.execute(insert(table).values(values))
    conn.execute(insert(table).values({**values, "scope": "storyline"}))
    with pytest.raises(sa_exc.IntegrityError, match="index_fingerprints_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()
    with pytest.raises(sa_exc.IntegrityError, match="index_fingerprints_scope_check"):
        conn.execute(insert(table).values({**values, "scope": "episode"}))
    conn.rollback()


def test_an_item_sidecar_is_one_per_item_and_kind_and_goes_with_its_item(
    conn: Connection,
) -> None:
    item = _item(conn, _source(conn))
    table = corpus_metadata.tables["corpus.item_sidecars"]
    values = {"item_id": item, "kind": "translation", "body": {"status": "done"}}
    conn.execute(insert(table).values(values))
    conn.execute(insert(table).values({**values, "kind": "audio_time_map"}))
    # corpus_0028: an item's bridge identities (plan row 22, read by Common's read_inputs).
    conn.execute(insert(table).values({**values, "kind": "bridge"}))
    with pytest.raises(sa_exc.IntegrityError, match="item_sidecars_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()
    item = _item(conn, _source(conn))
    with pytest.raises(sa_exc.IntegrityError, match="item_sidecars_kind_check"):
        conn.execute(insert(table).values({**values, "item_id": item, "kind": "manifest"}))
    conn.rollback()
    item = _item(conn, _source(conn))
    conn.execute(insert(table).values({**values, "item_id": item}))
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.item_sidecars")).scalar_one() == 0
    conn.rollback()


def test_a_processing_stage_row_is_an_items_manifest_entry_and_goes_with_its_item(
    conn: Connection,
) -> None:
    item = _item(conn, _source(conn))
    table = corpus_metadata.tables["corpus.processing_stages"]
    conn.execute(
        insert(table).values(
            {"stage": "summary", "item_id": item, "status": "ok", "detail": {"ms": 12}}
        )
    )
    conn.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
    assert conn.execute(text("SELECT count(*) FROM corpus.processing_stages")).scalar_one() == 0
    conn.rollback()


def test_a_segment_voice_type_is_one_of_the_five_or_null(conn: Connection) -> None:
    columns = corpus_metadata.tables["corpus.segments"].c
    assert {"speaker_label", "voice_type", "speaker_role", "source_segment_id"} <= set(
        columns.keys()
    )
    check = conn.execute(
        text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conname = 'segments_voice_type_check' "
            "AND conrelid = 'corpus.segments'::regclass"
        )
    ).scalar_one()
    for value in ("person", "cameo", "commercial", "unknown", "unidentified"):
        assert f"'{value}'" in check
    assert "IS NULL" in check


def test_a_source_event_goes_with_its_source_and_outlives_its_run(conn: Connection) -> None:
    source = _source(conn)
    run = conn.execute(
        text("INSERT INTO corpus.ingestion_runs (natural_id) VALUES ('r1') RETURNING run_id")
    ).scalar_one()
    table = corpus_metadata.tables["corpus.source_events"]
    conn.execute(insert(table).values({"source_id": source, "run_id": run, "event": {"e": 1}}))
    conn.execute(text("DELETE FROM corpus.ingestion_runs WHERE run_id = :r"), {"r": run})
    assert conn.execute(text("SELECT run_id FROM corpus.source_events")).scalar_one() is None
    conn.execute(text("DELETE FROM corpus.sources WHERE source_id = :s"), {"s": source})
    assert conn.execute(text("SELECT count(*) FROM corpus.source_events")).scalar_one() == 0
    conn.rollback()


def test_an_nli_score_is_one_per_pair_and_model(conn: Connection) -> None:
    table = corpus_metadata.tables["corpus.nli_scores"]
    values = {"insight_a": "i:1", "insight_b": "i:2", "model": "m@1", "cosine": 0.9}
    conn.execute(insert(table).values(values))
    conn.execute(insert(table).values({**values, "model": "m@2", "contradiction": 0.1}))
    with pytest.raises(sa_exc.IntegrityError, match="nli_scores_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()


def test_a_topic_relation_is_per_build_and_kind_between_two_distinct_topics(
    conn: Connection,
) -> None:
    a, b = _entity(conn, "a"), _entity(conn, "b")
    table = corpus_metadata.tables["corpus.topic_relations"]
    build, second = _projection_build(conn), _projection_build(conn)
    values = {"topic_a": a, "topic_b": b, "kind": "related", "weight": 0.5, "build_id": build}
    conn.execute(insert(table).values(values))
    conn.execute(insert(table).values({**values, "build_id": second}))
    conn.execute(insert(table).values({**values, "kind": "co_occurs"}))
    with pytest.raises(sa_exc.IntegrityError, match="topic_relations_pkey"):
        conn.execute(insert(table).values(values))
    conn.rollback()
    a = _entity(conn, "a")
    values["build_id"] = _projection_build(conn)
    with pytest.raises(sa_exc.IntegrityError, match="topic_relations_distinct_check"):
        conn.execute(insert(table).values({**values, "topic_a": a, "topic_b": a}))
    conn.rollback()
    a = _entity(conn, "a")
    for column in ("topic_a", "topic_b"):
        values["build_id"] = _projection_build(conn)
        other = {"topic_a": a, "topic_b": a, "kind": "related"}
        other["topic_b" if column == "topic_a" else "topic_a"] = _entity(conn, "x")
        other[column] = 999_999_999
        with pytest.raises(sa_exc.IntegrityError, match=f"topic_relations_{column}_fkey"):
            conn.execute(insert(table).values({**values, **other}))
        conn.rollback()
        a = _entity(conn, "a")


def test_the_topic_relation_indexes_read_both_directions_by_weight(conn: Connection) -> None:
    defs: dict[str, str] = dict(
        conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'corpus'")
        ).all()
    )
    assert re.search(r"\(topic_a, kind, weight DESC, topic_b\)$", defs["topic_relations_a_idx"])
    assert re.search(r"\(topic_b, kind, weight DESC, topic_a\)$", defs["topic_relations_b_idx"])


def test_the_edge_tables_vacuum_and_analyse_at_crfc_005s_scale_factors(conn: Connection) -> None:
    options: dict[str, list[str] | None] = dict(
        conn.execute(
            text(
                "SELECT c.relname, c.reloptions FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'corpus'"
            )
        ).all()
    )
    expected = [
        "autovacuum_analyze_scale_factor=0.005",
        "autovacuum_vacuum_scale_factor=0.01",
    ]
    for name in (
        "insight_mentions",
        "insight_support",
        "insight_attribution",
        "item_entities",
        "evidence",
        # corpus_0033: the tables an item's re-import rewrites (database's review M2).
        "insights",
        "search_chunks",
        "entities",
        "topic_relations",
        "item_nodes",
        "embeddings",
        # corpus_0046: an item's re-import replaces its claims.
        "entity_identifier_claims",
    ):
        assert sorted(options[name] or []) == expected, name


def test_the_decided_names_map_is_written_with_the_partial_index_predicate(
    conn: Connection,
) -> None:
    """The planner proves a partial index serves a scan only from the scan's own predicate, so the
    map ``graph._display_name`` reads and the index it reads through carry one text (R5)."""
    from podcast_scraper.db import graph
    from podcast_scraper.db.migrations_corpus.versions import corpus_0033_reimport_storage as m33

    assert DECIDED_DISPLAY == "display_evidence <> '{}'::jsonb"
    index = next(i for i in identity_clusters.indexes if i.name == "identity_clusters_decided_idx")
    assert str(index.dialect_options["postgresql"]["where"]) == DECIDED_DISPLAY
    assert m33._DECIDED_DISPLAY == DECIDED_DISPLAY
    cte = str(select(graph._DECIDED_NAMES.c.names).compile(dialect=postgresql.dialect()))
    assert f"AND {DECIDED_DISPLAY})" in cte, cte
    indexdef = conn.execute(
        text(
            "SELECT indexdef FROM pg_indexes "
            "WHERE schemaname = 'corpus' AND indexname = 'identity_clusters_decided_idx'"
        )
    ).scalar_one()
    assert indexdef.endswith(f"(build_id) WHERE ({DECIDED_DISPLAY})"), indexdef


def test_the_corpus_history_has_one_head() -> None:
    scripts = ScriptDirectory.from_config(migrate._config(history=migrate.CORPUS))
    assert scripts.get_heads() == ["corpus_0048_reference_knowledge"]
    assert [r.revision for r in reversed(list(scripts.walk_revisions()))] == [
        "corpus_0001_bookkeeping",
        "corpus_0002_operations",
        "corpus_0003_sources_and_items",
        "corpus_0004_documents",
        "corpus_0005_entities",
        "corpus_0006_migration_runs",
        "corpus_0007_search_chunks",
        "corpus_0008_source_attrs",
        "corpus_0009_intelligence",
        "corpus_0010_source_type_attrs",
        "corpus_0011_foreign_key_indexes",
        "corpus_0012_audio_fingerprints",
        "corpus_0013_groupings",
        "corpus_0014_projections",
        "corpus_0015_news_recheck",
        "corpus_0016_rankings",
        "corpus_0017_insight_fields",
        "corpus_0018_person_top_topics",
        "corpus_0019_item_nodes",
        "corpus_0020_no_files",
        "corpus_0021_author_role",
        "corpus_0022_run_job_status",
        "corpus_0023_podcast_word_timings",
        "corpus_0024_integrity",
        "corpus_0025_content_types",
        "corpus_0026_enrichment_runs",
        "corpus_0027_model_converges",
        "corpus_0028_bridge_sidecar",
        "corpus_0029_cluster_member_key",
        "corpus_0030_segment_voice_id",
        "corpus_0031_registry_seeds",
        "corpus_0032_canonical_insights",
        "corpus_0033_reimport_storage",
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
        "corpus_0048_reference_knowledge",
    ]
    assert migrate.head_revision("corpus") == "corpus_0048_reference_knowledge"


def test_the_metadata_is_the_migrated_shape(conn: Connection) -> None:
    partitions = _partitions(conn)
    ctx = MigrationContext.configure(
        conn,
        opts={
            "compare_type": True,
            "compare_server_default": True,
            "include_schemas": True,
            # schema_history is the kernel's table definition, written there by migrate; the
            # partitions of segments are the migration's, not the metadata's.
            "include_name": lambda name, kind, _parent: (
                name == "corpus"
                if kind == "schema"
                else name not in ("alembic_version", "schema_history") and name not in partitions
            ),
        },
    )
    assert compare_metadata(ctx, corpus_metadata) == []


def test_the_shape_names_every_corpus_table_and_index(conn: Connection) -> None:
    shape = _shape(conn)
    partitions = _partitions(conn)
    assert {t for (s, t, *_r) in shape["columns"] if s == "corpus"} - partitions == TABLES
    assert {i for (s, i, _d) in shape["indexes"] if s == "corpus"} >= INDEXES


def test_the_offline_sql_creates_the_corpus_tables_without_schema_or_extension() -> None:
    out = migrate.upgrade_sql(None, "player")
    corpus = out[out.index("-- schema corpus:") : out.index("-- plane player:")]
    for table in TABLES:
        assert re.search(rf'CREATE TABLE "?corpus"?\.{table} \(', corpus), table
    assert re.search(r"CREATE INDEX content_items_published_idx ON corpus\.content_items", corpus)
    assert "WHERE served > 0" in corpus
    assert "gin_trgm_ops" in corpus
    assert "PARTITION BY HASH (item_id)" in corpus
    assert "CREATE FUNCTION corpus.entities_canonical_default()" in corpus
    assert re.search(
        r"CREATE TRIGGER entities_canonical_default BEFORE INSERT ON corpus\.entities", corpus
    )
    assert "ADD CONSTRAINT segments_speaker_fkey FOREIGN KEY(speaker_id)" in corpus
    for n in range(16):
        assert re.search(
            rf"CREATE TABLE corpus\.segments_p{n:02d} PARTITION OF corpus\.segments "
            rf"FOR VALUES WITH \(MODULUS 16, REMAINDER {n}\)",
            corpus,
        ), n
    assert not re.search(r"CREATE (SCHEMA|EXTENSION)|GRANT", corpus, re.I)
    assert not re.search(r"INSERT INTO \"?corpus\"?\.schema_history", corpus)
    assert out.index("-- schema shared:") < out.index("-- schema corpus:")


# --- corpus_0024: the integrity the rows hold themselves ---------------------------------------

_INTEGRITY = "corpus_0024_integrity"
_BEFORE_INTEGRITY = "corpus_0023_podcast_word_timings"


@contextmanager
def _refuses(conn: Connection, constraint: str) -> Iterator[None]:
    """The statement inside is refused by ``constraint``; the transaction goes on without it."""
    with pytest.raises(sa_exc.IntegrityError, match=constraint):
        with conn.begin_nested():
            yield


def _refused(conn: Connection, constraint: str, sql: str, **params: object) -> None:
    with _refuses(conn, constraint):
        conn.execute(text(sql), params)


def _item_entity(conn: Connection, item: int, entity: int, **fields: object) -> None:
    values = {
        "item_id": item,
        "entity_id": entity,
        "role": "mentions",
        "content_type": "podcast_episode",
        **fields,
    }
    columns = ", ".join(values)
    binds = ", ".join(f":{k}" for k in values)
    # The columns are this helper's own keys, not input.
    statement = f"INSERT INTO corpus.item_entities ({columns}) VALUES ({binds})"  # nosec B608
    conn.execute(text(statement), values)


def _integrity_names(conn: Connection) -> dict[str, set[str]]:
    return {
        "constraints": {
            r[0]
            for r in conn.execute(
                text(
                    "SELECT conname FROM pg_constraint c JOIN pg_namespace n "
                    "ON n.oid = c.connamespace WHERE n.nspname = 'corpus'"
                )
            )
        },
        "indexes": {
            r[0]
            for r in conn.execute(
                text("SELECT indexname FROM pg_indexes WHERE schemaname = 'corpus'")
            )
        },
        "triggers": {
            r[0]
            for r in conn.execute(
                text(
                    "SELECT tgname FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = 'corpus' AND NOT tgisinternal"
                )
            )
        },
        "functions": {
            r[0]
            for r in conn.execute(
                text(
                    "SELECT proname FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
                    "WHERE n.nspname = 'corpus'"
                )
            )
        },
        "columns": {
            r[0]
            for r in conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'corpus' AND table_name = 'item_entities'"
                )
            )
        },
    }


_INTEGRITY_CONSTRAINTS = {
    "item_entities_edge_props_check",
    "item_entities_role_check",
    "sources_publisher_fkey",
    "documents_change_kind_check",
    "enrichment_outputs_scope_check",
    "identity_clusters_cluster_id_check",
    "insights_speaker_voice_type_check",
    "cluster_id_history_new_natural_id_fkey",
}


def test_the_integrity_revision_downgrades_and_upgrades_again(url: str) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            before = _integrity_names(c)
            assert _INTEGRITY_CONSTRAINTS <= before["constraints"]
            assert "documents_series_root_key" in before["indexes"]
            assert "sources_publisher_idx" in before["indexes"]
            assert "entities_canonical_is_canonical" in before["triggers"]
            assert "entities_canonical_is_canonical" in before["functions"]
            assert "edge_props" in before["columns"]
            try:
                command.downgrade(migrate._config("corpus", c), _BEFORE_INTEGRITY)
                c.commit()
                gone = _integrity_names(c)
                assert not _INTEGRITY_CONSTRAINTS & gone["constraints"]
                assert not {"documents_series_root_key", "sources_publisher_idx"} & gone["indexes"]
                assert "entities_canonical_is_canonical" not in gone["triggers"]
                assert "entities_canonical_is_canonical" not in gone["functions"]
                assert "edge_props" not in gone["columns"]
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
            assert _integrity_names(c) == before
    finally:
        engine.dispose()


def test_an_item_entity_edge_props_is_an_array_and_defaults_to_empty(conn: Connection) -> None:
    item = _item(conn, _source(conn, content_type="podcast_episode"))
    entity = _entity(conn, "a")
    _item_entity(conn, item, entity)
    assert conn.execute(text("SELECT edge_props FROM corpus.item_entities")).scalar_one() == []
    _item_entity(conn, item, entity, role="contributes_to", edge_props='[{"role": "host"}, {}]')
    _refused(
        conn,
        "item_entities_edge_props_check",
        "UPDATE corpus.item_entities SET edge_props = '{}'::jsonb",
    )


def test_an_item_entity_role_is_one_of_the_three(conn: Connection) -> None:
    item = _item(conn, _source(conn, content_type="podcast_episode"))
    entity = _entity(conn, "a")
    for role in ("mentions", "contributes_to", "about"):
        _item_entity(conn, item, entity, role=role)
    with _refuses(conn, "item_entities_role_check"):
        _item_entity(conn, item, entity, role="hosts")


def test_an_entity_type_is_one_of_the_four(conn: Connection) -> None:
    for n, type_ in enumerate(("person", "org", "topic", "object")):
        _entity(conn, str(n), type=type_)
    with _refuses(conn, "entities_type_check"):
        _entity(conn, "place", type="place")


def test_a_content_type_an_extension_registers_is_stored_on_a_source_and_an_item(
    conn: Connection,
) -> None:
    """corpus_0025: the rows take any content type; which are served is the registry's rule in
    code (ADR-177, ADR-181), so an extension's type needs no migration."""
    for n, content_type in enumerate(("podcast_episode", "news_article", "test_text_item")):
        source = _source(conn, f"source:{n}", content_type=content_type)
        _item(conn, source, str(n), content_type=content_type)
    assert conn.execute(text("SELECT count(*) FROM corpus.content_items")).scalar_one() == 3
    conn.rollback()


def test_the_content_types_revision_downgrades_to_the_checks_and_upgrades_again(
    url: str,
) -> None:
    names = (
        "SELECT conname FROM pg_constraint c JOIN pg_namespace n ON n.oid = c.connamespace "
        "WHERE n.nspname = 'corpus' AND conname LIKE '%content_type_check' ORDER BY 1"
    )
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            assert c.execute(text(names)).scalars().all() == []
            try:
                command.downgrade(migrate._config("corpus", c), _INTEGRITY)
                c.commit()
                assert c.execute(text(names)).scalars().all() == [
                    "content_items_content_type_check",
                    "sources_content_type_check",
                ]
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
            assert c.execute(text(names)).scalars().all() == []
    finally:
        engine.dispose()


def test_a_document_change_kind_is_created_or_a_later_versions_kind(conn: Connection) -> None:
    item = _item(conn, _source(conn, content_type="podcast_episode"))
    first = _document(conn, item, change_kind="created")
    _document(conn, item, change_kind=None, variant="raw")
    previous = first
    for version, kind in enumerate((*CHANGE_KINDS, WITHDRAW), start=2):
        previous = _document(conn, item, change_kind=kind, version=version, supersedes_id=previous)
    with _refuses(conn, "documents_change_kind_check"):
        _document(conn, item, change_kind="rewritten", variant="en")


def test_the_schema_check_on_change_kind_is_the_writers_list() -> None:
    constraint = next(
        c
        for c in corpus_metadata.tables["corpus.documents"].constraints
        if c.name == "documents_change_kind_check"
    )
    assert str(constraint.sqltext) == (
        "change_kind IN (" + ", ".join(f"'{k}'" for k in DOCUMENT_CHANGE_KINDS) + ")"
    )


def test_an_enrichment_output_has_the_null_pattern_of_its_scope(conn: Connection) -> None:
    item = _item(conn, _source(conn, content_type="podcast_episode"))
    entity = _entity(conn, "a")
    build = conn.execute(
        text(
            "INSERT INTO corpus.enrichment_builds (enricher_id, state) VALUES ('e', 'built') "
            "RETURNING build_id"
        )
    ).scalar_one()
    insert_sql = (
        "INSERT INTO corpus.enrichment_outputs (build_id, enricher_id, scope, item_id, entity_id, "
        "output) VALUES (:b, 'e', :s, :i, :e, '{}')"
    )
    for scope, item_id, entity_id in (
        ("corpus", None, None),
        ("entity", None, entity),
        ("episode", item, None),
    ):
        conn.execute(text(insert_sql), {"b": build, "s": scope, "i": item_id, "e": entity_id})
    for scope, item_id, entity_id in (
        ("corpus", item, None),
        ("corpus", None, entity),
        ("entity", None, None),
        ("entity", item, entity),
        ("episode", None, None),
        ("episode", item, entity),
        ("other", None, None),
    ):
        _refused(
            conn,
            "enrichment_outputs_scope_check",
            insert_sql,
            b=build,
            s=scope,
            i=item_id,
            e=entity_id,
        )


def test_an_identity_cluster_is_numbered_by_its_canonical(conn: Connection) -> None:
    entity = _entity(conn, "a")
    build = conn.execute(
        text(
            "INSERT INTO corpus.identity_builds (rule_version, state) VALUES ('r', 'built') "
            "RETURNING build_id"
        )
    ).scalar_one()
    sql = (
        "INSERT INTO corpus.identity_clusters (build_id, cluster_id, scope, canonical_id, "
        "member_count) VALUES (:b, :c, 'person', :e, 1)"
    )
    conn.execute(text(sql), {"b": build, "c": entity, "e": entity})
    _refused(conn, "identity_clusters_cluster_id_check", sql, b=1, c=2, e=1)


def test_an_insight_voice_type_is_null_or_a_voice_type(conn: Connection) -> None:
    item = _item(conn, _source(conn, content_type="podcast_episode"))
    document = _document(conn, item)
    sql = (
        "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank, "
        "routing_tag, text_origin, text, speaker_voice_type) VALUES (:n, :i, :d, 'claim', 0, "
        "'surface', 'authored', 't', :v)"
    )
    for n, voice in enumerate((None, "person", "cameo", "commercial", "unknown", "unidentified")):
        conn.execute(text(sql), {"n": f"i{n}", "i": item, "d": document, "v": voice})
    _refused(conn, "insights_speaker_voice_type_check", sql, n="bad", i=item, d=document, v="host")


def test_a_second_served_document_of_a_series_is_refused(conn: Connection) -> None:
    item = _item(conn, _source(conn, content_type="podcast_episode"))
    first = _document(conn, item)
    _document(conn, item, version=2, supersedes_id=first, change_kind="corrected")
    _document(conn, item, variant="raw")
    with _refuses(conn, "documents_series_root_key"):
        _document(conn, item, version=3)


def test_a_canonical_chain_is_refused_at_commit(conn: Connection) -> None:
    root = _entity(conn, "root")
    member = _entity(conn, "member", canonical_id=root)
    _entity(conn, "chained", canonical_id=member)
    with pytest.raises(sa_exc.IntegrityError, match="not canonical"):
        conn.commit()
    conn.rollback()
    assert conn.execute(text("SELECT count(*) FROM corpus.entities")).scalar_one() == 0


def test_pointing_at_a_committed_alias_row_is_refused_at_commit(conn: Connection) -> None:
    """CADR-003's alias row: A and its alias Y (Y -> A) are committed; a later transaction that
    points X at Y builds a chain and is refused at its commit (review of #2718, item 3)."""
    a = _entity(conn, "a")
    y = _entity(conn, "y", canonical_id=a)
    conn.commit()
    try:
        _entity(conn, "x", canonical_id=y)
        with pytest.raises(sa_exc.IntegrityError, match="not canonical"):
            conn.commit()
        conn.rollback()
        assert (
            conn.execute(
                text("SELECT count(*) FROM corpus.entities WHERE natural_id = 'person:px'")
            ).scalar_one()
            == 0
        )
    finally:
        conn.rollback()
        for entity in (y, a):
            conn.execute(text("DELETE FROM corpus.entities WHERE entity_id = :e"), {"e": entity})
        conn.commit()


def test_making_a_row_non_canonical_while_others_point_at_it_is_refused(conn: Connection) -> None:
    root = _entity(conn, "root")
    other = _entity(conn, "other")
    _entity(conn, "member", canonical_id=root)
    conn.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
    with pytest.raises(sa_exc.IntegrityError, match="still point at it"):
        conn.execute(
            text("UPDATE corpus.entities SET canonical_id = :o WHERE entity_id = :r"),
            {"o": other, "r": root},
        )
    conn.rollback()


def test_a_merge_that_repoints_the_whole_group_in_one_transaction_is_accepted(
    conn: Connection,
) -> None:
    root = _entity(conn, "root")
    member = _entity(conn, "member", canonical_id=root)
    other = _entity(conn, "other")
    conn.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
    conn.execute(
        text("UPDATE corpus.entities SET canonical_id = :o WHERE entity_id IN (:r, :m)"),
        {"o": other, "r": root, "m": member},
    )
    conn.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
    conn.rollback()


def test_the_canonical_check_reads_the_row_as_it_is_at_commit_not_as_each_change_left_it(
    conn: Connection,
) -> None:
    """A deferred trigger fires with each change's row: a change undone, or a row deleted, later
    in the transaction must not refuse a final state that holds."""
    root = _entity(conn, "root")
    other = _entity(conn, "other")
    member = _entity(conn, "member", canonical_id=root)
    repoint = text("UPDATE corpus.entities SET canonical_id = :c WHERE entity_id = :e")
    conn.execute(repoint, {"c": other, "e": root})
    conn.execute(repoint, {"c": root, "e": root})
    chained = _entity(conn, "chained", canonical_id=member)
    conn.execute(text("DELETE FROM corpus.entities WHERE entity_id = :e"), {"e": chained})
    conn.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
    conn.rollback()


def test_deleting_a_publisher_entity_clears_the_source_publisher(conn: Connection) -> None:
    publisher = _entity(conn, "pub", type="org")
    source = _source(conn, content_type="podcast_episode", publisher_id=publisher)
    conn.execute(text("DELETE FROM corpus.entities WHERE entity_id = :e"), {"e": publisher})
    assert (
        conn.execute(
            text("SELECT publisher_id FROM corpus.sources WHERE source_id = :s"), {"s": source}
        ).scalar_one()
        is None
    )
    with _refuses(conn, "sources_publisher_fkey"):
        _source(conn, "source:dangling", content_type="podcast_episode", publisher_id=987654321)


def test_a_cluster_id_history_successor_is_a_live_cluster_id_and_the_old_id_is_free(
    conn: Connection,
) -> None:
    build = conn.execute(
        text(
            "INSERT INTO corpus.cluster_builds (rule_version, state) VALUES ('r', 'built') "
            "RETURNING build_id"
        )
    ).scalar_one()
    conn.execute(
        text("INSERT INTO corpus.cluster_ids (kind, natural_id) VALUES ('theme', 'tc:new')")
    )
    sql = (
        "INSERT INTO corpus.cluster_id_history (build_id, old_natural_id, new_natural_id, change) "
        "VALUES (:b, :o, :n, :c)"
    )
    conn.execute(text(sql), {"b": build, "o": "tc:retired", "n": "tc:new", "c": "successor"})
    conn.execute(text(sql), {"b": build, "o": "tc:gone", "n": None, "c": "gone"})
    _refused(
        conn,
        "cluster_id_history_new_natural_id_fkey",
        sql,
        b=build,
        o="tc:x",
        n="tc:nowhere",
        c="successor",
    )


# --- readiness ---------------------------------------------------------------------------------


def _set_corpus_revision(conn: Connection, revision: str) -> None:
    conn.execute(text("UPDATE corpus.alembic_version SET version_num = :r"), {"r": revision})
    conn.commit()


@pytest.fixture
def restore_corpus(conn: Connection) -> Iterator[None]:
    head = migrate.head_revision("corpus")
    yield
    conn.rollback()
    conn.execute(text("DELETE FROM corpus.schema_history WHERE revision LIKE '9999%'"))
    # A test that deletes the head's history row takes the upgrade's own with it: put one back, or
    # the next test on this worker reads a corpus ahead of this code as "unknown".
    conn.execute(
        text(
            "INSERT INTO corpus.schema_history (revision) SELECT CAST(:r AS text) WHERE NOT EXISTS "
            "(SELECT 1 FROM corpus.schema_history WHERE revision = :r)"
        ),
        {"r": head},
    )
    _set_corpus_revision(conn, head)


def test_corpus_readiness_at_head_behind_and_ahead(conn: Connection, restore_corpus: None) -> None:
    head = migrate.head_revision("corpus")
    assert migrate.readiness(conn, "corpus") == ("at_head", head, head)

    _set_corpus_revision(conn, "corpus_0002_operations")
    assert migrate.readiness(conn, "corpus") == ("behind", "corpus_0002_operations", head)

    # A later release migrated past this code: its head was applied here before.
    conn.execute(text("INSERT INTO corpus.schema_history (revision) VALUES (:r)"), {"r": head})
    _set_corpus_revision(conn, "9999_later")
    assert migrate.readiness(conn, "corpus") == ("ahead", "9999_later", head)
    conn.execute(text("DELETE FROM corpus.schema_history WHERE revision = :r"), {"r": head})
    conn.commit()
    assert migrate.readiness(conn, "corpus")[0] == "unknown"


def test_the_corpus_engine_refuses_a_corpus_behind_the_code_and_accepts_one_ahead(
    url: str, conn: Connection, restore_corpus: None
) -> None:
    settings = CorpusSettings(url=url)
    head = migrate.head_revision("corpus")
    reset_engines()
    _set_corpus_revision(conn, "corpus_0001_bookkeeping")
    with pytest.raises(DatabaseNotReady, match=r"schema 'corpus' is at revision corpus_0001"):
        init_corpus_engine(settings)

    conn.execute(text("INSERT INTO corpus.schema_history (revision) VALUES (:r)"), {"r": head})
    _set_corpus_revision(conn, "9999_later")
    init_corpus_engine(settings)
    assert corpus_ro_engine() is not None
    reset_engines()


def _check(url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> int:
    monkeypatch.setenv("PODCAST_DATABASE_CORPUS_RO_URL", url)
    code = run_db_cli(parse_db_argv(["check"]), logging.getLogger("t"))
    return code


def test_db_check_passes_at_head_and_ahead_and_fails_behind(
    url: str,
    conn: Connection,
    restore_corpus: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    head = migrate.head_revision("corpus")
    assert _check(url, monkeypatch, capsys) == 0
    assert f"schema corpus: at_head, current {head}, head {head}" in capsys.readouterr().out

    _set_corpus_revision(conn, "corpus_0002_operations")
    assert _check(url, monkeypatch, capsys) == 2
    assert "schema corpus: behind, current corpus_0002_operations" in capsys.readouterr().out

    # This code's head is in schema_history, so a later revision is a release migrated past it.
    _set_corpus_revision(conn, "9999_later")
    assert _check(url, monkeypatch, capsys) == 0
    assert "schema corpus: ahead, current 9999_later" in capsys.readouterr().out


def test_db_check_runs_as_a_role_that_may_only_read_the_corpus_version(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prod runs it as corpus_ro: USAGE on corpus and SELECT on its version tables, no write."""
    name = f"corpus_ro_probe_{uuid.uuid4().hex[:10]}"
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as c:
            c.execute(text(f"CREATE ROLE {name} LOGIN PASSWORD 'probe'"))
            c.execute(text(f"GRANT USAGE ON SCHEMA corpus TO {name}"))
            c.execute(
                text(f"GRANT SELECT ON corpus.alembic_version, corpus.schema_history TO {name}")
            )
        role_url = (
            make_url(url).set(username=name, password="probe").render_as_string(hide_password=False)
        )
        assert _check(role_url, monkeypatch, capsys) == 0
        assert "schema corpus: at_head" in capsys.readouterr().out
    finally:
        with admin.connect() as c:
            c.execute(text(f"DROP OWNED BY {name}"))
            c.execute(text(f"DROP ROLE IF EXISTS {name}"))
        admin.dispose()


def test_the_plane_engines_start_on_a_role_with_no_corpus_privilege(url: str) -> None:
    """Prod: the plane roles hold nothing on ``corpus``; only corpus_ro reads its version."""
    name = f"plane_probe_{uuid.uuid4().hex[:10]}"
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    reset_engines()
    try:
        with admin.connect() as c:
            c.execute(text(f"CREATE ROLE {name} LOGIN PASSWORD 'probe'"))
            for schema in ("player", "shared"):
                c.execute(text(f"GRANT USAGE ON SCHEMA {schema} TO {name}"))
                c.execute(text(f"GRANT SELECT ON ALL TABLES IN SCHEMA {schema} TO {name}"))
        role_url = (
            make_url(url).set(username=name, password="probe").render_as_string(hide_password=False)
        )
        init_engines(DatabaseSettings(rw_url=role_url, ro_url=role_url))
        assert rw_engine() is not None
    finally:
        reset_engines()
        with admin.connect() as c:
            c.execute(text(f"DROP OWNED BY {name}"))
            c.execute(text(f"DROP ROLE IF EXISTS {name}"))
        admin.dispose()


def test_a_fresh_corpus_schema_writes_a_history_row_per_revision(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CL_RELEASE", "b5a243d")
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    reset_engines()
    with admin.connect() as c:
        c.execute(text("DROP SCHEMA IF EXISTS corpus CASCADE"))
    try:
        assert migrate.upgrade_corpus(url) == [
            "corpus_0001_bookkeeping",
            "corpus_0002_operations",
            "corpus_0003_sources_and_items",
            "corpus_0004_documents",
            "corpus_0005_entities",
            "corpus_0006_migration_runs",
            "corpus_0007_search_chunks",
            "corpus_0008_source_attrs",
            "corpus_0009_intelligence",
            "corpus_0010_source_type_attrs",
            "corpus_0011_foreign_key_indexes",
            "corpus_0012_audio_fingerprints",
            "corpus_0013_groupings",
            "corpus_0014_projections",
            "corpus_0015_news_recheck",
            "corpus_0016_rankings",
            "corpus_0017_insight_fields",
            "corpus_0018_person_top_topics",
            "corpus_0019_item_nodes",
            "corpus_0020_no_files",
            "corpus_0021_author_role",
            "corpus_0022_run_job_status",
            "corpus_0023_podcast_word_timings",
            "corpus_0024_integrity",
            "corpus_0025_content_types",
            "corpus_0026_enrichment_runs",
            "corpus_0027_model_converges",
            "corpus_0028_bridge_sidecar",
            "corpus_0029_cluster_member_key",
            "corpus_0030_segment_voice_id",
            "corpus_0031_registry_seeds",
            "corpus_0032_canonical_insights",
            "corpus_0033_reimport_storage",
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
            "corpus_0048_reference_knowledge",
        ]
        rows = migrate.history_rows(url, "corpus", limit=50)
        assert [r["revision"] for r in rows] == [
            "corpus_0048_reference_knowledge",
            "corpus_0047_identity_decisions",
            "corpus_0046_identifier_claims",
            "corpus_0045_identity_evidence",
            "corpus_0044_job_skipped",
            "corpus_0043_evidence_where",
            "corpus_0042_support_score",
            "corpus_0041_written_kinds",
            "corpus_0040_job_kind",
            "corpus_0039_document_kinds",
            "corpus_0038_documents_retired",
            "corpus_0037_segments_commercial",
            "corpus_0036_operations_readers",
            "corpus_0035_entity_type_counts",
            "corpus_0034_audience",
            "corpus_0033_reimport_storage",
            "corpus_0032_canonical_insights",
            "corpus_0031_registry_seeds",
            "corpus_0030_segment_voice_id",
            "corpus_0029_cluster_member_key",
            "corpus_0028_bridge_sidecar",
            "corpus_0027_model_converges",
            "corpus_0026_enrichment_runs",
            "corpus_0025_content_types",
            "corpus_0024_integrity",
            "corpus_0023_podcast_word_timings",
            "corpus_0022_run_job_status",
            "corpus_0021_author_role",
            "corpus_0020_no_files",
            "corpus_0019_item_nodes",
            "corpus_0018_person_top_topics",
            "corpus_0017_insight_fields",
            "corpus_0016_rankings",
            "corpus_0015_news_recheck",
            "corpus_0014_projections",
            "corpus_0013_groupings",
            "corpus_0012_audio_fingerprints",
            "corpus_0011_foreign_key_indexes",
            "corpus_0010_source_type_attrs",
            "corpus_0009_intelligence",
            "corpus_0008_source_attrs",
            "corpus_0007_search_chunks",
            "corpus_0006_migration_runs",
            "corpus_0005_entities",
            "corpus_0004_documents",
            "corpus_0003_sources_and_items",
            "corpus_0002_operations",
            "corpus_0001_bookkeeping",
        ]
        assert {r["release"] for r in rows} == {"b5a243d"}
        assert migrate.upgrade_corpus(url) == []
    finally:
        admin.dispose()
        migrate.upgrade(url, "operator")


def test_an_upgrade_waits_while_another_holds_the_schemas_migration_lock(url: str) -> None:
    holder = create_engine(normalize_url(url))
    done = threading.Event()
    failed: list[BaseException] = []

    def upgrade() -> None:
        try:
            migrate.upgrade_corpus(url)
        except BaseException as exc:  # handed to the test thread below
            failed.append(exc)
        finally:
            done.set()

    try:
        with holder.connect() as c:
            c.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:name, 0))"),
                {"name": migrate.migration_lock_name("corpus")},
            )
            worker = threading.Thread(target=upgrade)
            worker.start()
            assert not done.wait(2.0), "the upgrade ran while the lock was held"
            c.rollback()
        assert done.wait(60.0)
        worker.join()
        assert not failed, failed
    finally:
        holder.dispose()


def test_two_parallel_corpus_upgrades_apply_each_revision_once(url: str) -> None:
    """Prod's plane deploys migrate in parallel; each brings corpus to head."""
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    reset_engines()
    with admin.connect() as c:
        c.execute(text("DROP SCHEMA IF EXISTS corpus CASCADE"))
    start = threading.Barrier(2)
    results: list[list[str]] = []
    failed: list[BaseException] = []

    def upgrade() -> None:
        start.wait()
        try:
            results.append(migrate.upgrade_corpus(url))
        except BaseException as exc:  # handed to the test thread below
            failed.append(exc)

    try:
        workers = [threading.Thread(target=upgrade) for _ in range(2)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(120)
        assert not failed, failed
        assert sorted(len(r) for r in results) == [0, 48]
        assert len(migrate.history_rows(url, "corpus", limit=18)) == 18
    finally:
        admin.dispose()
        migrate.upgrade(url, "operator")


def test_upgrade_all_runs_corpus_between_shared_and_the_kernel(url: str) -> None:
    applied = migrate.upgrade_all(url, "player")
    assert list(applied)[:3] == ["shared", "corpus", "kernel"]


def test_every_corpus_table_names_its_schema_so_no_translate_map_is_needed(
    conn: Connection,
) -> None:
    """The ``corpus_ro`` engine carries no ``schema_translate_map``: a query built from the
    metadata must render ``corpus.<table>`` by itself, and run on a connection with no map."""

    assert {t.schema for t in corpus_metadata.tables.values()} == {"corpus"}
    for table in corpus_metadata.sorted_tables:
        sql = str(select(table).compile(dialect=postgresql.dialect()))
        assert f"FROM corpus.{table.name}" in sql, sql
        conn.execute(select(table).limit(1))
    assert not conn.get_execution_options().get("schema_translate_map")


def test_the_two_plane_upgrades_prod_runs_apply_corpus_once(url: str) -> None:
    """Prod runs ``db upgrade --plane player`` then ``--plane operator``, never a corpus step."""

    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    reset_engines()
    with admin.connect() as c:
        c.execute(text("DROP SCHEMA IF EXISTS corpus CASCADE"))
    env = {**os.environ, "PODCAST_DATABASE_URL": url, "PYTHONPATH": str(REPO / "src")}
    try:
        for plane in ("player", "operator"):
            done = subprocess.run(
                [sys.executable, "-m", "podcast_scraper.cli", "db", "upgrade", "--plane", plane],
                capture_output=True,
                text=True,
                env=env,
                timeout=180,
                check=False,
            )
            assert done.returncode == 0, done.stderr
            head = migrate.head_revision("corpus")
            assert f"schema corpus: {head} (head {head})" in done.stdout
            first = plane == "player"
            assert ("corpus_0001_bookkeeping" in done.stdout.split("schema corpus:")[1]) is first
        revisions = [r["revision"] for r in migrate.history_rows(url, "corpus", limit=24)]
        assert len(revisions) == 24
    finally:
        admin.dispose()
        migrate.upgrade(url, "operator")


def test_the_shared_schema_ahead_is_read_through_an_app_engine(url: str) -> None:
    """The engines carry a connection-level ``None -> plane`` map; the history read must still
    be the schema's own, as for corpus."""
    settings = DatabaseSettings(rw_url=url, ro_url=url)
    head = migrate.head_revision("shared")
    reset_engines()
    admin = create_engine(normalize_url(url))
    try:
        with admin.begin() as c:
            c.execute(text("UPDATE shared.alembic_version SET version_num = '9999_later'"))
            c.execute(text("INSERT INTO shared.schema_history (revision) VALUES (:r)"), {"r": head})
        init_engines(settings)
        with rw_engine().connect() as c:
            assert migrate.readiness(c, "shared") == ("ahead", "9999_later", head)
            assert migrate.readiness(c, "player")[0] == "at_head"
    finally:
        reset_engines()
        with admin.begin() as c:
            c.execute(text("DELETE FROM shared.schema_history WHERE revision = :r"), {"r": head})
            c.execute(text("UPDATE shared.alembic_version SET version_num = :r"), {"r": head})
        admin.dispose()


def test_upgrade_creates_pg_trgm_only_when_it_is_missing(url: str) -> None:
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    name = f"trgm_{os.getpid()}"
    try:
        with admin.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            c.execute(text(f'CREATE DATABASE "{name}"'))
        scratch = (
            make_url(normalize_url(url)).set(database=name).render_as_string(hide_password=False)
        )
        assert migrate.upgrade_corpus(scratch)[-1] == migrate.head_revision("corpus")
        probe = create_engine(normalize_url(scratch))
        with probe.connect() as c:
            assert c.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm'")).first()
        probe.dispose()
        with captured_statements() as seen:
            migrate.upgrade_corpus(scratch)
        assert not [sql for sql, _ in seen if "CREATE EXTENSION" in sql.upper()]
    finally:
        with admin.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def test_the_integrity_revision_numbers_rows_written_before_and_keeps_a_lift_exactly(
    url: str,
) -> None:
    """Rows written before corpus_0024 have no position: a pair is numbered in the order it was
    served then (its entities' natural ids), a group by its own within build and kind, so no
    reader's order changes. A pair's lift moves from ``detail`` (the file's value) into ``score``,
    now double precision, so it is kept once and exactly; a downgrade puts it back."""
    lift = 1.2345678901234
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            command.downgrade(migrate._config("corpus", c), _BEFORE_INTEGRITY)
            c.commit()
            e: dict[str, int] = {}
            build = groups = None
            made: list[int] = []
            try:
                e = {n: _entity(c, n) for n in ("topic:z", "topic:a", "topic:m")}
                build = c.execute(
                    text(
                        "INSERT INTO corpus.enrichment_builds (enricher_id, state) "
                        "VALUES ('topic_cooccurrence_corpus', 'built') RETURNING build_id"
                    )
                ).scalar_one()
                pairs = [("topic:z", "topic:m"), ("topic:a", "topic:z"), ("topic:a", "topic:m")]
                for x, y in pairs:
                    a, b = sorted((e[x], e[y]))
                    c.execute(
                        text(
                            "INSERT INTO corpus.entity_pairs (build_id, enricher_id, a, b, score,"
                            " detail) VALUES (:build, 'topic_cooccurrence_corpus', :a, :b, :lift,"
                            " CAST(:detail AS jsonb))"
                        ),
                        dict(build=build, a=a, b=b, lift=lift, detail=f'{{"lift": {lift}}}'),
                    )
                groups = c.execute(
                    text(
                        "INSERT INTO corpus.cluster_builds (rule_version, state) "
                        "VALUES ('r', 'built') RETURNING build_id"
                    )
                ).scalar_one()
                for natural_id, kind in (
                    ("tc:b", "theme"),
                    ("tc:a", "theme"),
                    ("thc:c", "storyline"),
                ):
                    cluster = c.execute(
                        text(
                            "INSERT INTO corpus.cluster_ids (kind, natural_id) "
                            "VALUES (:kind, :n) RETURNING cluster_id"
                        ),
                        dict(kind=kind, n=natural_id),
                    ).scalar_one()
                    made.append(cluster)
                    c.execute(
                        text(
                            "INSERT INTO corpus.clusters (build_id, cluster_id, kind, label) "
                            "VALUES (:build, :cluster, :kind, :n)"
                        ),
                        dict(build=groups, cluster=cluster, kind=kind, n=natural_id),
                    )
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                served = c.execute(
                    text(
                        "SELECT ea.natural_id, eb.natural_id, p.position, p.score, p.detail "
                        "FROM corpus.entity_pairs p "
                        "JOIN corpus.entities ea ON ea.entity_id = p.a "
                        "JOIN corpus.entities eb ON eb.entity_id = p.b ORDER BY p.position"
                    )
                ).all()
                assert len(served) == 3
                assert [(r[0], r[1]) for r in served] == sorted((r[0], r[1]) for r in served)
                assert [r[2] for r in served] == [0, 1, 2]
                assert [(r[3], r[4]) for r in served] == [(lift, {})] * 3
                assert c.execute(
                    text(
                        "SELECT i.natural_id, c.position FROM corpus.clusters c JOIN"
                        " corpus.cluster_ids i USING (cluster_id) ORDER BY i.natural_id"
                    )
                ).all() == [("tc:a", 0), ("tc:b", 1), ("thc:c", 0)]
                command.downgrade(migrate._config("corpus", c), _BEFORE_INTEGRITY)
                c.commit()
                assert c.execute(
                    text("SELECT DISTINCT (detail->>'lift')::float8 FROM corpus.entity_pairs")
                ).all() == [(lift,)]
            finally:
                c.rollback()
                # Only this test's rows: the worker database is shared with the other tests.
                for statement, ids in (
                    ("DELETE FROM corpus.enrichment_builds WHERE build_id = ANY(:ids)", [build]),
                    ("DELETE FROM corpus.cluster_builds WHERE build_id = ANY(:ids)", [groups]),
                    ("DELETE FROM corpus.cluster_ids WHERE cluster_id = ANY(:ids)", made),
                    ("DELETE FROM corpus.entities WHERE entity_id = ANY(:ids)", list(e.values())),
                ):
                    c.execute(text(statement), {"ids": [i for i in ids if i is not None]})
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


def test_the_enrichment_runs_revision_downgrades_to_a_nullable_enricher_id_and_back(
    url: str,
) -> None:
    """corpus_0026 also lets a cluster member keep its place in the file; down, the position
    goes."""
    has_column = (
        "SELECT is_nullable FROM information_schema.columns WHERE table_schema = 'corpus' "
        "AND table_name = 'enrichment_runs' AND column_name = 'enricher_id'"
    )
    position = (
        "SELECT is_nullable FROM information_schema.columns WHERE table_schema = 'corpus' "
        "AND table_name = 'cluster_members' AND column_name = 'position'"
    )
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            assert c.execute(text(has_column)).scalars().all() == []
            assert c.execute(text(position)).scalars().all() == ["YES"]
            try:
                command.downgrade(migrate._config("corpus", c), "corpus_0025_content_types")
                c.commit()
                assert c.execute(text(has_column)).scalars().all() == ["YES"]
                assert c.execute(text(position)).scalars().all() == []
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
            assert c.execute(text(has_column)).scalars().all() == []
    finally:
        engine.dispose()


# --- corpus_0027: the model converges ------------------------------------------------------------

_BEFORE_CONVERGES = "corpus_0026_enrichment_runs"


def _scalar(c: Connection, sql: str, **params: object) -> Any:
    return c.execute(text(sql), params).scalar_one()


def _rows_at_0025(c: Connection) -> dict[str, int]:
    """One of each thing corpus_0027 reads or rewrites, in the shape before it; returns the ids."""
    ids: dict[str, int] = {}
    ids["source"] = int(
        _scalar(
            c,
            "INSERT INTO corpus.sources (natural_id, content_type, title, language, type_attrs) "
            "VALUES ('source:conv', 'podcast_episode', 'Show', 'en', '{}') RETURNING source_id",
        )
    )
    for key, natural_id, kind, label, scope in (
        ("voice", "person:speaker-ep1-03", "person", "SPEAKER_03", "person"),
        ("jane", "person:jane-doe", "person", "Jane Doe", "person"),
        ("filler", "topic:welcome-back", "topic", "Welcome back", "topic"),
        ("topic", "topic:inflation", "topic", "Inflation", "topic"),
        ("org", "org:acme", "org", "Acme", "organisation"),
    ):
        ids[key] = int(
            _scalar(
                c,
                "INSERT INTO corpus.entities (natural_id, type, label, normalized_label, scope) "
                "VALUES (:n, :t, :l, lower(:l), :s) RETURNING entity_id",
                n=natural_id,
                t=kind,
                l=label,
                s=scope,
            )
        )
    for key, status, item_class, served in (
        ("video", "video", None, 0),
        ("teaser", "teaser", "not_article", 0),
        ("summary", "teaser", "news_summary", 1),
        ("full", "full", None, 1),
    ):
        attrs = {"text_status": status, **({"item_class": item_class} if item_class else {})}
        ids[key] = int(
            _scalar(
                c,
                "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id, "
                "content_type, title, served, type_attrs, source_attrs) VALUES "
                "(:n, :n, :s, :n, 'news_article', 't', :served, CAST(:a AS jsonb), '{}') "
                "RETURNING item_id",
                n=f"item:{key}",
                s=ids["source"],
                served=served,
                a=json.dumps(attrs),
            )
        )
    ids["episode"] = int(
        _scalar(
            c,
            "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id, "
            "content_type, title, served, type_attrs, source_attrs) VALUES "
            "('item:ep', 'ep', :s, 'ep', 'podcast_episode', 'Ep', 1, CAST(:a AS jsonb), "
            '\'{"type_attrs": {"feed_image_local_relpath": "feeds/x.jpg"}}\') '
            "RETURNING item_id",
            s=ids["source"],
            a=json.dumps(
                {
                    "description": "d",
                    "episode_description": "d",
                    "episode_image_url": "https://x/i.jpg",
                    "licence": {"b": 1, "a": "é"},
                    "episode_licence_json": '{"a": "é", "b": 1}',
                    "feed_image_local_relpath": "feeds/x.jpg",
                }
            ),
        )
    )
    ids["asset"] = int(
        _scalar(
            c,
            "INSERT INTO corpus.assets (owner_kind, owner_id, role, path, content_type) "
            "VALUES ('item', :i, 'artwork', 'ep.jpg', 'image/jpeg') RETURNING asset_id",
            i=ids["episode"],
        )
    )
    c.execute(
        text(
            "INSERT INTO corpus.item_cards (item_id, title, source_title, artwork_asset_id) "
            "VALUES (:i, 'Ep', 'Show', :a)"
        ),
        {"i": ids["episode"], "a": ids["asset"]},
    )
    for key, props in (
        ("jane", {"role": "host", "name": "Jane Doe", "label": "Jane Doe"}),
        ("org", {"role": "mentioned", "name": "Acme", "label": "Acme corp"}),
        ("topic", {"label": "inflation", "slug": "inflation", "description": "d"}),
        ("voice", {"name": "SPEAKER_03"}),
    ):
        c.execute(
            text(
                "INSERT INTO corpus.item_nodes (item_id, entity_id, position, props) "
                "VALUES (:i, :e, 0, CAST(:p AS jsonb))"
            ),
            {"i": ids["episode"], "e": ids[key], "p": json.dumps(props)},
        )
    c.execute(
        text("INSERT INTO corpus.person_roles (item_id, person_id, role) VALUES (:i, :p, 'host')"),
        {"i": ids["episode"], "p": ids["jane"]},
    )
    return ids


def _forget_converges_rows(c: Connection, ids: dict[str, int]) -> None:
    """Only this test's rows: the worker database is shared with the other tests."""
    items = [v for k, v in ids.items() if k in ("video", "teaser", "summary", "full", "episode")]
    c.execute(text("DELETE FROM corpus.content_items WHERE item_id = ANY(:i)"), {"i": items})
    c.execute(
        text("DELETE FROM corpus.entities WHERE entity_id = ANY(:e)"),
        {"e": [ids[k] for k in ("voice", "jane", "filler", "topic", "org")]},
    )
    c.execute(text("DELETE FROM corpus.sources WHERE source_id = :s"), {"s": ids["source"]})
    c.commit()


def test_the_converges_revision_backfills_flags_and_drops_the_doubles(url: str) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            command.downgrade(migrate._config("corpus", c), _BEFORE_CONVERGES)
            c.commit()
            ids: dict[str, int] = {}
            try:
                ids = _rows_at_0025(c)
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                flags = {
                    r[0]: (r[1], r[2])
                    for r in c.execute(
                        text("SELECT natural_id, placeholder, filler FROM corpus.entities")
                    )
                }
                assert flags["person:speaker-ep1-03"] == (True, False)
                assert flags["person:jane-doe"] == (False, False)
                assert flags["topic:welcome-back"] == (False, True)
                assert flags["topic:inflation"] == (False, False)
                assert flags["org:acme"] == (False, False)
                kept: dict[str, bool] = dict(
                    c.execute(text("SELECT natural_id, text_kept FROM corpus.content_items")).all()
                )
                assert (kept["item:video"], kept["item:teaser"]) == (False, False)
                assert (kept["item:summary"], kept["item:full"], kept["item:ep"]) == (True,) * 3
                columns = {
                    r[0]
                    for r in c.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_schema = 'corpus' AND table_name IN "
                            "('entities', 'content_items')"
                        )
                    )
                }
                assert not columns & {"scope", "flags"}
                assert _scalar(c, "SELECT to_regclass('corpus.item_cards') IS NULL")
                # The asset inserted before the migration reads back an empty sidecar body.
                assert (
                    _scalar(
                        c, "SELECT attrs FROM corpus.assets WHERE asset_id = :a", a=ids["asset"]
                    )
                    == {}
                )
                # The card's one column with no other home moved to the item.
                assert (
                    _scalar(
                        c,
                        "SELECT artwork_asset_id FROM corpus.content_items WHERE item_id = :i",
                        i=ids["episode"],
                    )
                    == ids["asset"]
                )
                twin_free = _scalar(
                    c,
                    "SELECT type_attrs FROM corpus.content_items WHERE item_id = :i",
                    i=ids["episode"],
                )
                assert twin_free == {
                    "description": "d",
                    "image_url": "https://x/i.jpg",
                    "licence": {"a": "é", "b": 1},
                }
                # The source and the item's own statement of it are not touched.
                assert (
                    _scalar(
                        c,
                        "SELECT type_attrs FROM corpus.sources WHERE source_id = :s",
                        s=ids["source"],
                    )
                    == {}
                )
                assert _scalar(
                    c,
                    "SELECT source_attrs FROM corpus.content_items WHERE item_id = :i",
                    i=ids["episode"],
                ) == {"type_attrs": {"feed_image_local_relpath": "feeds/x.jpg"}}
                nodes = {
                    r[0]: r[1]
                    for r in c.execute(
                        text(
                            "SELECT e.natural_id, n.props FROM corpus.item_nodes n "
                            "JOIN corpus.entities e USING (entity_id)"
                        )
                    )
                }
                assert nodes["person:jane-doe"] == {"label": "Jane Doe"}
                assert nodes["org:acme"] == {"name": "Acme", "label": "Acme corp"}
                assert nodes["topic:inflation"] == {"label": "inflation", "description": "d"}
                assert nodes["person:speaker-ep1-03"] == {"name": "SPEAKER_03"}
                command.downgrade(migrate._config("corpus", c), _BEFORE_CONVERGES)
                c.commit()
                restored = {
                    r[0]: r[1]
                    for r in c.execute(
                        text(
                            "SELECT e.natural_id, n.props FROM corpus.item_nodes n "
                            "JOIN corpus.entities e USING (entity_id)"
                        )
                    )
                }
                assert restored["person:jane-doe"] == {
                    "role": "host",
                    "name": "Jane Doe",
                    "label": "Jane Doe",
                }
                assert restored["topic:inflation"]["slug"] == "inflation"
                assert _scalar(c, "SELECT count(*) FROM corpus.item_cards") == 1
                assert _scalar(c, "SELECT artwork_asset_id FROM corpus.item_cards") == ids["asset"]
                assert not _scalar(
                    c,
                    "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'corpus' "
                    "AND table_name = 'content_items' AND column_name = 'artwork_asset_id'",
                )
                assert (
                    _scalar(
                        c,
                        "SELECT type_attrs->>'episode_licence_json' FROM corpus.content_items "
                        "WHERE item_id = :i",
                        i=ids["episode"],
                    )
                    == '{"a": "é", "b": 1}'
                )
                assert (
                    _scalar(
                        c,
                        "SELECT scope FROM corpus.entities WHERE natural_id = 'org:acme'",
                    )
                    == "organisation"
                )
            finally:
                c.rollback()
                if ids:
                    _forget_converges_rows(c, ids)
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


def test_the_converges_revision_fails_when_a_row_still_breaks_the_served_rule(url: str) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            command.downgrade(migrate._config("corpus", c), _BEFORE_CONVERGES)
            c.commit()
            source = None
            try:
                source = _scalar(
                    c,
                    "INSERT INTO corpus.sources (natural_id, content_type, title) "
                    "VALUES ('source:broken', 'podcast_episode', 'S') RETURNING source_id",
                )
                c.execute(
                    text(
                        "INSERT INTO corpus.content_items (natural_id, slug, source_id, "
                        "external_item_id, content_type, title, served, unusable) VALUES "
                        "('item:broken', 'broken', :s, 'b', 'podcast_episode', 't', 1, true)"
                    ),
                    {"s": source},
                )
                c.commit()
                with pytest.raises(RuntimeError, match="item:broken"):
                    command.upgrade(migrate._config("corpus", c), "head")
            finally:
                c.rollback()
                c.execute(text("DELETE FROM corpus.content_items WHERE natural_id = 'item:broken'"))
                if source is not None:
                    c.execute(
                        text("DELETE FROM corpus.sources WHERE source_id = :s"), {"s": source}
                    )
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()


def test_the_bridge_sidecar_revision_downgrades_without_its_rows_and_upgrades_again(
    url: str,
) -> None:
    """corpus_0028's downgrade drops the bridge sidecars before it narrows the kind, so it never
    fails on a row the old CHECK refuses; the upgrade admits the kind again."""
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            item = _item(c, _source(c, "source:bridge-down"), "bridge-down")
            table = corpus_metadata.tables["corpus.item_sidecars"]
            c.execute(insert(table).values(item_id=item, kind="bridge", body={"identities": []}))
            c.commit()
            try:
                command.downgrade(migrate._config("corpus", c), "corpus_0027_model_converges")
                c.commit()
                assert (
                    c.execute(
                        text("SELECT count(*) FROM corpus.item_sidecars WHERE kind = 'bridge'")
                    ).scalar_one()
                    == 0
                )
                with pytest.raises(sa_exc.IntegrityError, match="item_sidecars_kind_check"):
                    c.execute(insert(table).values(item_id=item, kind="bridge", body={}))
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
            c.execute(insert(table).values(item_id=item, kind="bridge", body={}))
            c.execute(text("DELETE FROM corpus.content_items WHERE item_id = :i"), {"i": item})
            c.execute(text("DELETE FROM corpus.sources WHERE natural_id = 'source:bridge-down'"))
            c.commit()
    finally:
        engine.dispose()
