"""``podcast_scraper db check-corpus``: each check passes on a consistent corpus, and one broken row
fails exactly that check (CRFC-005 §3.2/§3.4)."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine, insert, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import InternalError

from podcast_scraper.db import corpus_checks
from podcast_scraper.db.cli_handlers import parse_db_argv, run_db_cli
from podcast_scraper.db.corpus_checks import CHECKS, NAMES, run_check, run_checks
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.schema import (
    canonical_insight_ids,
    canonical_insight_members,
    canonical_insights,
    cluster_builds,
    cluster_ids,
    cluster_members,
    clusters,
    content_items,
    documents,
    embeddings,
    enrichment_builds,
    enrichment_outputs,
    entities,
    evidence,
    index_fingerprints,
    insight_attribution,
    insight_mentions,
    insights,
    item_entities,
    item_nodes,
    nli_scores,
    person_rankings,
    projection_builds,
    search_chunks,
    segments,
    sources,
)
from tests._corpus_rows import _empty_corpus_tables
from tests._database import worker_database_url

LOG = logging.getLogger(__name__)
PUBLISHED = datetime(2026, 1, 2, tzinfo=timezone.utc)
CANONICAL_ID = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c11"


@pytest.fixture
def engine() -> Iterator[Engine]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    made = create_engine(url)
    yield made
    made.dispose()


def _entity(conn: Connection, natural_id: str, label: str) -> int:
    return int(
        conn.execute(
            insert(entities).values(**entity_row(natural_id, label)).returning(entities.c.entity_id)
        ).scalar_one()
    )


def _insights(conn: Connection, item_id: int, document_id: int, natural_id: str) -> int:
    return int(
        conn.execute(
            insert(insights)
            .values(
                natural_id=natural_id,
                item_id=item_id,
                document_id=document_id,
                insight_type="claim",
                rank=0,
                routing_tag="surface",
                grounded=False,
                text_origin="authored",
                text="a claim",
            )
            .returning(insights.c.insight_id)
        ).scalar_one()
    )


def _second_item(conn: Connection, source: int) -> None:
    """ep-2: a second served episode with an insight, so a case that withdraws ep-1 still leaves
    the corpus one (check-corpus present_insights)."""
    item = conn.execute(
        insert(content_items)
        .values(
            natural_id="ep-2",
            slug="ep-2",
            source_id=source,
            external_item_id="ep-2",
            content_type="podcast_episode",
            title="Second",
            published_at=PUBLISHED,
            served=1,
            has_gi=True,
            has_transcript=True,
        )
        .returning(content_items.c.item_id)
    ).scalar_one()
    document = conn.execute(
        insert(documents)
        .values(item_id=item, kind="transcript", variant="raw")
        .returning(documents.c.document_id)
    ).scalar_one()
    conn.execute(
        insert(search_chunks).values(
            natural_id="chunk:ep-2:0",
            item_id=item,
            document_id=document,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=5,
        )
    )
    conn.execute(
        insert(index_fingerprints).values(
            scope="item", object_id="ep-2", model="m", fingerprint="f"
        )
    )
    _insights(conn, item, document, "insight:2")


def _canonical(conn: Connection, item: int, document: int, build: int) -> None:
    """insight:c1 and insight:c2 on ep-1, shown (grounded, quoted by quote:1), one canonical
    insight of the published build with c1 its representative."""
    members = [_insights(conn, item, document, n) for n in ("insight:c1", "insight:c2")]
    conn.execute(
        text("UPDATE corpus.insights SET grounded = true WHERE insight_id = ANY(:m)"),
        dict(m=members),
    )
    conn.execute(
        text(
            "INSERT INTO corpus.insight_support (insight_id, evidence_id, ord) SELECT m, "
            "evidence_id, 0 FROM corpus.evidence, unnest(CAST(:m AS bigint[])) m "
            "WHERE natural_id = 'quote:1'"
        ),
        dict(m=members),
    )
    canonical = conn.execute(
        insert(canonical_insight_ids)
        .values(natural_id=CANONICAL_ID)
        .returning(canonical_insight_ids.c.canonical_insight_id)
    ).scalar_one()
    conn.execute(
        insert(canonical_insights).values(
            build_id=build,
            canonical_insight_id=canonical,
            representative_insight_id=members[0],
            insight_type="claim",
            member_count=2,
            item_count=1,
            speaker_count=0,
            publisher_count=1,
        )
    )
    conn.execute(
        insert(canonical_insight_members),
        [dict(build_id=build, insight_id=m, canonical_insight_id=canonical) for m in members],
    )


def _corpus(conn: Connection) -> SimpleNamespace:
    """One consistent corpus: every table a check reads has a row, and each row agrees."""
    source = conn.execute(
        insert(sources)
        .values(natural_id="podcast:s1", content_type="podcast_episode", title="A show")
        .returning(sources.c.source_id)
    ).scalar_one()
    item = conn.execute(
        insert(content_items)
        .values(
            natural_id="ep-1",
            slug="ep-1",
            source_id=source,
            external_item_id="ep-1",
            content_type="podcast_episode",
            title="First",
            published_at=PUBLISHED,
            duration_s=60,
            served=1,
            has_gi=True,
            has_transcript=True,
            has_kg=True,
            # Translated (#2776): its source title kept beside the English, embedded "#original".
            type_attrs={"title_original": "Primeiro"},
        )
        .returning(content_items.c.item_id)
    ).scalar_one()
    person = _entity(conn, "person:jane-doe", "Jane Doe")
    topic = _entity(conn, "topic:vibes", "Vibes")
    alias = _entity(conn, "person:j-doe", "J Doe")
    conn.execute(
        text("UPDATE corpus.entities SET canonical_id = :p WHERE entity_id = :a"),
        dict(p=person, a=alias),
    )
    document = conn.execute(
        insert(documents)
        .values(item_id=item, kind="transcript", variant="raw")
        .returning(documents.c.document_id)
    ).scalar_one()
    conn.execute(
        insert(segments).values(
            item_id=item, document_id=document, seq=0, start_ms=1000, end_ms=2000, text="Hello"
        )
    )
    conn.execute(
        insert(evidence).values(
            natural_id="quote:1",
            item_id=item,
            document_id=document,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=5,
            start_ms=1000,
            end_ms=2000,
            text="Hello",
        )
    )
    # A second quote carries the speaker (check-corpus present_speakers); quote:1 names no one,
    # which the attribution cases below rely on.
    conn.execute(
        insert(evidence).values(
            natural_id="quote:2",
            item_id=item,
            document_id=document,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=5,
            start_ms=1000,
            end_ms=2000,
            text="Hello",
            speaker_id=person,
        )
    )
    insight = _insights(conn, item, document, "insight:1")
    _second_item(conn, source)
    org = _entity(conn, "org:acme", "Acme")
    conn.execute(
        insert(insight_mentions),
        [
            dict(insight_id=insight, entity_id=entity, kind=kind, item_id=item, rank=0)
            for kind, entity in (
                ("MENTIONS_PERSON", person),
                ("MENTIONS_ORG", org),
                ("MENTIONS_OBJECT", topic),
            )
        ],
    )
    conn.execute(
        insert(insight_attribution).values(insight_id=insight, person_id=person, item_id=item)
    )
    # The topic's mentions edge has its node (kg_edges_have_nodes), as corpus_kg writes one.
    from podcast_scraper.db.corpus_entities import stored_node_props

    conn.execute(
        insert(item_nodes).values(
            item_id=item,
            entity_id=topic,
            position=0,
            props=stored_node_props({"label": "Vibes"}, "topic:vibes"),
        )
    )
    conn.execute(
        insert(item_entities),
        [
            dict(
                item_id=item,
                entity_id=person,
                role="about",
                published_at=PUBLISHED,
                content_type="podcast_episode",
            ),
            dict(
                item_id=item,
                entity_id=topic,
                role="mentions",
                published_at=PUBLISHED,
                content_type="podcast_episode",
            ),
        ],
    )
    conn.execute(
        insert(search_chunks).values(
            natural_id="chunk:ep-1:0",
            item_id=item,
            document_id=document,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=5,
            speakers=[person],
        )
    )
    build = conn.execute(
        insert(cluster_builds)
        .values(rule_version="t", state="published", published_at=PUBLISHED)
        .returning(cluster_builds.c.build_id)
    ).scalar_one()
    cluster = conn.execute(
        insert(cluster_ids)
        .values(kind="theme", natural_id="thc:vibes")
        .returning(cluster_ids.c.cluster_id)
    ).scalar_one()
    conn.execute(
        insert(clusters).values(
            position=0,
            build_id=build,
            cluster_id=cluster,
            kind="theme",
            label="Vibes",
            member_count=1,
            detail={"member_items": {"topic:vibes": {"episode_ids": ["ep-1"]}}},
        )
    )
    conn.execute(
        insert(cluster_members).values(
            build_id=build, cluster_id=cluster, entity_id=topic, position=0
        )
    )
    _canonical(conn, item, document, build)
    projection = conn.execute(
        insert(projection_builds)
        .values(state="published", published_at=PUBLISHED)
        .returning(projection_builds.c.build_id)
    ).scalar_one()
    conn.execute(
        insert(person_rankings).values(
            build_id=projection,
            entity_id=person,
            items=1,
            insights=1,
            rank=1,
            top_topic_ids=[topic],
        )
    )
    enrichment = conn.execute(
        insert(enrichment_builds)
        .values(enricher_id="e", state="published", published_at=PUBLISHED)
        .returning(enrichment_builds.c.build_id)
    ).scalar_one()
    for scope, item_id, entity_id, output in (
        ("episode", item, None, {"episode_id": "ep-1", "insights": []}),
        ("entity", None, person, {"person_id": "person:jane-doe"}),
        (
            "corpus",
            None,
            None,
            {"communities": [{"member_ids": ["person:jane-doe", "person:j-doe"]}]},
        ),
    ):
        conn.execute(
            insert(enrichment_outputs).values(
                build_id=enrichment,
                enricher_id="e",
                scope=scope,
                item_id=item_id,
                entity_id=entity_id,
                output=output,
            )
        )
    for kind, object_id in (
        ("insight", "insight:1"),
        ("transcript", "chunk:ep-1:0"),
        ("episode_title", "ep-1"),
        # A translated episode's source title, beside its English (#2776).
        ("episode_title", "ep-1#original"),
        ("summary", "ep-1#b0"),
        ("kg_topic", "ep-1#topic:vibes"),
        ("storyline", "storyline:thc:vibes"),
    ):
        conn.execute(
            insert(embeddings).values(
                kind=kind, object_id=object_id, model="m", text_hash="h", dims=1, vector=[0.5]
            )
        )
    conn.execute(
        insert(index_fingerprints),
        [
            dict(scope="item", object_id="ep-1", model="m", fingerprint="f"),
            dict(scope="storyline", object_id="storyline:thc:vibes", model="m", fingerprint="f"),
        ],
    )
    conn.execute(
        insert(nli_scores).values(
            insight_a="insight:1", insight_b="insight:1", model="m", cosine=0.5
        )
    )
    return SimpleNamespace(
        source=source, item=item, person=person, topic=topic, alias=alias, document=document,
        insight=insight, build=build, cluster=cluster, projection=projection, enrichment=enrichment,
    )  # fmt: skip


@pytest.fixture
def conn(engine: Engine) -> Iterator[Connection]:
    """A connection inside a transaction that is rolled back: nothing a test writes is kept."""
    with engine.connect() as connection:
        tx = connection.begin()
        yield connection
        tx.rollback()


@pytest.fixture
def corpus(conn: Connection) -> SimpleNamespace:
    return _corpus(conn)


def _failed(conn: Connection) -> dict[str, int]:
    results = [run_check(conn, c) for c in CHECKS]
    return {r.name: r.count for r in results if not r.passed}


def test_a_consistent_corpus_passes_every_check(conn: Connection, corpus: SimpleNamespace) -> None:
    assert _failed(conn) == {}


#: The checks that something exists (plan row 22: corpus_completeness's walks, as rows).
PRESENCE = {
    "present_insights": 1,
    "present_typed_mentions": 3,
    "present_enrichment_build": 1,
    "present_theme_build": 1,
    "present_speakers": 1,
}


@pytest.fixture(autouse=True)
def themes_expected(monkeypatch: pytest.MonkeyPatch) -> None:
    """An extension offers themes, so ``present_theme_build`` asks for one (it is off without)."""
    monkeypatch.setattr(corpus_checks, "_themes_expected", lambda: True)


def test_an_empty_corpus_fails_exactly_the_presence_checks(conn: Connection) -> None:
    assert _failed(conn) == PRESENCE


def test_with_no_extension_offering_themes_no_theme_build_is_asked_for(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpus_checks, "_themes_expected", lambda: False)
    assert "present_theme_build" not in _failed(conn)


def test_the_theme_check_asks_the_extension_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.search import groupings

    monkeypatch.undo()
    for offered in (True, False):
        monkeypatch.setattr(groupings, "available", lambda offered=offered: offered)
        assert corpus_checks._themes_expected() is offered


def _drop(index: str) -> str:
    return f"DROP INDEX corpus.{index}"


def _update(table: str, assignment: str, where: str = "true") -> str:
    return f"UPDATE corpus.{table} SET {assignment} WHERE {where}"  # nosec B608


#: A listed item of migration 0084 (shipped list) that has its cleaned transcript document again,
#: with 0084 applied: the item is a second podcast episode, withheld so no served-item rule reads
#: it.
_LISTED_BY_0084 = "1_2721875"
_ITEM_OF_0084 = (
    "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id,"
    " content_type, title, served, withheld, has_transcript) VALUES"
    " ('1_2721875', 'listed', :source, 'listed', 'podcast_episode', 'T', 0, true, true)"
)
_CLEANED_OF_0084 = (
    "INSERT INTO corpus.documents (item_id, kind, variant) SELECT item_id, 'transcript', 'cleaned'"
    " FROM corpus.content_items WHERE natural_id = '1_2721875'"
)
_LEDGER_0084 = (
    "INSERT INTO corpus.corpus_migrations (natural_id, status)"
    " VALUES ('0084_cleaned_documents_deleted', '{status}')"
)
_CLEANED_BACK = [_ITEM_OF_0084, _CLEANED_OF_0084, _LEDGER_0084.format(status="applied")]

_MIGRATION_OF_RETIRED = (
    "INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES ('0099_retiring', 'applied')"
)
#: A marker for the series of a document the fixture item has: the retiring migration's rows
#: are gone and a writer wrote the series again.
_RETIRED_WITH_DOCUMENT = (
    "INSERT INTO corpus.documents_retired (item_id, kind, variant, migration_id) "
    "SELECT d.item_id, d.kind, d.variant, m.migration_id FROM corpus.documents d, "
    "corpus.corpus_migrations m WHERE d.item_id = :item AND m.natural_id = '0099_retiring' "
    "LIMIT 1"
)

_HAS_BRIDGE = """type_attrs = type_attrs || '{"has_bridge": true}'"""
_ENTITY_COLUMNS = "natural_id, type, label, normalized_label, canonical_id"


def _entity_sql(natural_id: str, canonical: str) -> str:
    select = f"SELECT '{natural_id}', 'person', 'x', 'x', entity_id"  # nosec B608
    where = f"WHERE natural_id = '{canonical}'"
    return f"INSERT INTO corpus.entities ({_ENTITY_COLUMNS}) {select} FROM corpus.entities {where}"


def _embedding(kind: str, object_id: str) -> list[str]:
    # One row of the kind: the fixture's translated title ("#original") is left as it is.
    where = f"kind = '{kind}' AND object_id NOT LIKE '%#original'"
    return [_update("embeddings", f"object_id = '{object_id}'", where)]


_ITEM_ENTITY = (
    "INSERT INTO corpus.item_entities (item_id, entity_id, role, published_at, content_type)"
)
_BUILD = "INSERT INTO corpus.{}_builds ({}) VALUES ({})"
#: insight:1 shown (graph.insight_shown): grounded, and supported by quote:1.
_SHOWN = [
    "INSERT INTO corpus.insight_support (insight_id, evidence_id, ord) "
    "SELECT :insight, evidence_id, 0 FROM corpus.evidence WHERE natural_id = 'quote:1'",
    _update("insights", "grounded = true", "natural_id = 'insight:1'"),
]

# (check, the statements that break one row of the consistent corpus, with ``:name`` binds from
# the corpus namespace). Each must fail that check and no other.
BROKEN: list[tuple[str, list[str]]] = [
    (
        "canonical_insight_members_served",
        [_update("insights", "visible = false", "natural_id = 'insight:c2'")],
    ),
    (
        "canonical_insight_one_per_insight",
        [
            # canonical_insight_members' key refuses this row; the check stays for a key that
            # changes, so the key is dropped in the rolled-back transaction to build the row.
            "ALTER TABLE corpus.canonical_insight_members"
            " DROP CONSTRAINT canonical_insight_members_pkey",
            "INSERT INTO corpus.canonical_insight_ids (natural_id)"
            " VALUES ('019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c22')",
            "INSERT INTO corpus.canonical_insights (build_id, canonical_insight_id,"
            " representative_insight_id, member_count, item_count, speaker_count, publisher_count)"
            " SELECT build_id,"
            " (SELECT max(canonical_insight_id) FROM corpus.canonical_insight_ids),"
            " representative_insight_id, 2, 1, 0, 1 FROM corpus.canonical_insights",
            "INSERT INTO corpus.canonical_insight_members (build_id, insight_id,"
            " canonical_insight_id) SELECT build_id, insight_id,"
            " (SELECT max(canonical_insight_id) FROM corpus.canonical_insight_ids)"
            " FROM corpus.canonical_insight_members",
        ],
    ),
    ("canonical_insight_counts", [_update("canonical_insights", "member_count = 3")]),
    ("canonical_insight_counts", [_update("canonical_insights", "item_count = 2")]),
    (
        "canonical_insight_representative",
        [_update("canonical_insights", "representative_insight_id = :insight")],
    ),
    (
        "canonical_no_chain",
        [_entity_sql("person:y", "person:j-doe"), _entity_sql("person:z", "person:y")],
    ),
    (
        "canonical_target_same_type",
        [
            "INSERT INTO corpus.entities (natural_id, type, label, normalized_label,"
            " canonical_id) VALUES ('topic:t2', 'topic', 'T2', 't2', :person)"
        ],
    ),
    (
        "one_served_document",
        [
            # corpus_0024's documents_series_root_key refuses this row at write time; the check
            # stays for a database that predates it, so the index is dropped in the rolled-back
            # transaction to build the row.
            "DROP INDEX corpus.documents_series_root_key",
            "INSERT INTO corpus.documents (item_id, kind, variant, version)"
            " VALUES (:item, 'transcript', 'raw', 2)",
        ],
    ),
    (
        "attribution_on_canonical",
        [
            "INSERT INTO corpus.insight_attribution (insight_id, person_id, item_id)"
            " VALUES (:insight, :alias, :item)"
        ],
    ),
    (
        "about_on_canonical",
        [_ITEM_ENTITY + " VALUES (:item, :alias, 'about', :published, 'podcast_episode')"],
    ),
    (
        "item_entities_copies",
        [_update("item_entities", "content_type = 'news_article'", "role = 'mentions'")],
    ),
    (
        "kg_edges_have_nodes",
        [_ITEM_ENTITY + " VALUES (:item, :alias, 'mentions', :published, 'podcast_episode')"],
    ),
    (
        "kg_bylines_have_nodes",
        [
            "INSERT INTO corpus.person_roles (item_id, person_id, role)"
            " VALUES (:item, :alias, 'author')"
        ],
    ),
    (
        "item_entities_copies",
        [_update("item_entities", "published_at = NULL", "role = 'mentions'")],
    ),
    ("item_flags", [_update("entities", "placeholder = true", "natural_id = 'person:jane-doe'")]),
    ("item_flags", [_update("entities", "filler = true", "natural_id = 'topic:vibes'")]),
    ("item_flags", [_update("content_items", "has_gi = false", "natural_id = 'ep-1'")]),
    ("item_flags", [_update("content_items", "has_transcript = false")]),
    ("item_flags", [_update("content_items", "has_kg = true")]),
    (
        "item_flags",
        [
            # A video page is not text-kept: this row says it is.
            "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id,"
            " content_type, title, served, type_attrs) VALUES ('news:1', 'news-1', :source,"
            " 'news-1', 'news_article', 'T', 1, '{\"text_status\": \"video\"}')"
        ],
    ),
    ("index_is_the_served_items", ["DELETE FROM corpus.index_fingerprints WHERE scope = 'item'"]),
    (
        "index_is_the_served_items",
        [
            "INSERT INTO corpus.sources (natural_id, content_type, title)"
            " VALUES ('podcast:s2', 'podcast_episode', 'Gone')",
            "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id,"
            " content_type, title, served, unusable)"
            " SELECT 'ep-gone', 'ep-gone', source_id, 'ep-gone', 'podcast_episode', 'Gone', 0, true"
            " FROM corpus.sources WHERE natural_id = 'podcast:s2'",
            "INSERT INTO corpus.index_fingerprints (scope, object_id, model, fingerprint)"
            " VALUES ('item', 'ep-gone', 'm', 'f')",
        ],
    ),
    (
        "transcript_has_chunks",
        [
            "DELETE FROM corpus.embeddings WHERE kind = 'transcript'",
            "DELETE FROM corpus.search_chunks",
        ],
    ),
    (
        "gi_labelled_segments_unnamed_for_a_shared_canonical",
        [
            # quote:2 is spoken by the person and quote:3 by its alias: one person, two ids, and
            # the segment saying "Jane Doe" names neither.
            "INSERT INTO corpus.evidence (natural_id, item_id, document_id, start_seq,"
            " start_offset, end_seq, end_offset, start_ms, end_ms, text, speaker_id) VALUES"
            " ('quote:3', :item, :document, 0, 0, 0, 5, 1000, 2000, 'Hello', :alias)",
            "UPDATE corpus.entities SET label = (SELECT label FROM corpus.entities WHERE"
            " entity_id = :person) WHERE entity_id = :alias",
            "UPDATE corpus.segments SET speaker_label = 'Jane Doe'",
        ],
    ),
    (
        "served_vs_flags",
        [
            # corpus_0027's CHECK refuses this row at write time; the check stays for a database
            # that predates it, so the constraint is dropped in the rolled-back transaction.
            "ALTER TABLE corpus.content_items DROP CONSTRAINT content_items_served_check",
            _update("content_items", "text_kept = false"),
        ],
    ),
    ("evidence_ms", [_update("evidence", "start_ms = 1001")]),
    ("evidence_ms", [_update("evidence", "end_ms = 1999")]),
    ("cluster_member_count", [_update("clusters", "member_count = 2")]),
    ("cluster_member_count", [_update("clusters", "member_count = NULL")]),
    (
        "enrichment_json_ids",
        [
            _update(
                "enrichment_outputs",
                """output = '{"communities": [{"member_ids": ["person:ghost"]}]}'""",
                "scope = 'corpus'",
            )
        ],
    ),
    (
        "enrichment_json_ids",
        [
            _update(
                "enrichment_outputs",
                """output = '{"person_id": "person:ghost"}'""",
                "scope = 'entity'",
            )
        ],
    ),
    (
        "enrichment_json_ids",
        [
            _update(
                "enrichment_outputs", """output = '{"episode_id": "ghost"}'""", "scope = 'episode'"
            )
        ],
    ),
    (
        "cluster_detail_ids",
        [_update("clusters", """detail = '{"member_items": {"topic:ghost": {}}}'""")],
    ),
    (
        "cluster_detail_ids",
        [
            _update(
                "clusters",
                """detail = '{"member_items": {"topic:vibes": {"news_item_ids": ["ghost"]}}}'""",
            )
        ],
    ),
    # An item no longer served is withdrawn from the index too (index_is_the_served_items).
    (
        "cluster_detail_ids",
        [
            _update("content_items", "served = 0, unusable = true", "natural_id = 'ep-1'"),
            "DELETE FROM corpus.index_fingerprints WHERE scope = 'item' AND object_id = 'ep-1'",
            # ... and the next build drops the canonical insight whose members it held.
            "DELETE FROM corpus.canonical_insights",
        ],
    ),
    (
        "news_publisher_ids",
        [
            _update(
                "content_items",
                """type_attrs = type_attrs || '{"publisher_id": "no-such-publisher"}'""",
                "natural_id = 'ep-1'",
            ),
            _update("content_items", "content_type = 'news_article'", "natural_id = 'ep-1'"),
            _update("item_entities", "content_type = 'news_article'"),
            # A news item's document is an article (document_kinds_declared).
            _update(
                "documents",
                "kind = 'article'",
                "item_id = (SELECT item_id FROM corpus.content_items WHERE natural_id = 'ep-1')",
            ),
            "DELETE FROM corpus.index_fingerprints WHERE scope = 'item' AND object_id = 'ep-1'",
        ],
    ),
    (
        "news_mineable_only_false",
        [_update("content_items", """type_attrs = type_attrs || '{"mineable": true}'""")],
    ),
    ("cluster_member_positions", [_update("cluster_members", "position = NULL")]),
    (
        "cluster_member_positions",
        [
            """INSERT INTO corpus.cluster_members (build_id, cluster_id, entity_id, position)
            SELECT build_id, cluster_id, :person, position FROM corpus.cluster_members""",
            _update("clusters", "member_count = member_count + 1"),
        ],
    ),
    ("array_entity_ids", [_update("search_chunks", "speakers = ARRAY[:person, 999999999]")]),
    ("array_entity_ids", [_update("person_rankings", "top_topic_ids = ARRAY[:topic, 999999999]")]),
    ("natural_id_refs", _embedding("insight", "insight:ghost")),
    ("natural_id_refs", _embedding("episode_title", "ghost")),
    ("natural_id_refs", _embedding("episode_title", "ghost#original")),
    # Public's review: a "#original" vector of an item that keeps no original is stray.
    (
        "natural_id_refs",
        [
            _update(
                "content_items", "type_attrs = type_attrs - 'title_original'", "natural_id = 'ep-1'"
            )
        ],
    ),
    ("natural_id_refs", _embedding("summary", "ghost#b0")),
    ("natural_id_refs", _embedding("kg_topic", "ep-1#topic:ghost")),
    ("natural_id_refs", _embedding("kg_topic", "ghost#topic:vibes")),
    ("natural_id_refs", _embedding("transcript", "chunk:ghost:0")),
    ("natural_id_refs", _embedding("storyline", "storyline:thc:ghost")),
    # The cluster's bare id: the writer keys a storyline "storyline:" + it (groupings_rows).
    ("natural_id_refs", _embedding("storyline", "thc:vibes")),
    (
        "natural_id_refs",
        [
            "INSERT INTO corpus.index_fingerprints (scope, object_id, model, fingerprint)"
            " VALUES ('item', 'ghost', 'm', 'f')"
        ],
    ),
    (
        "natural_id_refs",
        [_update("index_fingerprints", "object_id = 'storyline:thc:ghost'", "scope = 'storyline'")],
    ),
    ("natural_id_refs", [_update("nli_scores", "insight_b = 'insight:ghost'")]),
    (
        "one_published_build",
        [
            _drop("cluster_builds_one_published_idx"),
            _BUILD.format("cluster", "rule_version, state", "'t2', 'published'"),
        ],
    ),
    (
        "one_published_build",
        [
            _drop("identity_builds_one_published_idx"),
            _BUILD.format("identity", "rule_version, state", "'a', 'published'")
            + ", ('b', 'published')",
        ],
    ),
    # The same, with insight:1 shown by jane's quote:2, so the attribution check reads a shown
    # label (graph._display_name, "the published identity build"): it still fails only this
    # check, whatever plan the database picks (gates-changed, 2026-12-02).
    (
        "one_published_build",
        [
            _SHOWN[0].replace("quote:1", "quote:2"),
            _SHOWN[1],
            _drop("identity_builds_one_published_idx"),
            _BUILD.format("identity", "rule_version, state", "'a', 'published'")
            + ", ('b', 'published')",
        ],
    ),
    (
        "one_published_build",
        [
            _drop("projection_builds_one_published_idx"),
            _BUILD.format("projection", "state", "'published'"),
        ],
    ),
    (
        "one_published_build",
        [
            _drop("enrichment_builds_one_published_idx"),
            _BUILD.format("enrichment", "enricher_id, state", "'e', 'published'"),
        ],
    ),
    ("insight_grounded_is_quoted", [_update("insights", "grounded = true")]),
    (
        "insight_grounded_is_quoted",
        [_update("insights", "grounded = NULL", "natural_id = 'insight:1'")],
    ),
    # insight:1 shown: grounded and quoted. Its quote names no one, so its attribution is extra.
    ("attribution_is_first_speaker", _SHOWN),
    # ... its quote is jane's, and the attribution row is gone: missing.
    (
        "attribution_is_first_speaker",
        [
            *_SHOWN,
            _update("evidence", "speaker_id = :person"),
            "DELETE FROM corpus.insight_attribution",
        ],
    ),
    # ... its quote is jane's, the row names the topic: another person.
    (
        "attribution_is_first_speaker",
        [
            *_SHOWN,
            _update("evidence", "speaker_id = :person"),
            _update("insight_attribution", "person_id = :topic"),
        ],
    ),
    (
        "json_entity_ids",
        [
            "INSERT INTO corpus.corpus_meta (key, value) VALUES ('interest_index', "
            '\'{"topic:vibes": ["a.json"], "topic:gone": ["b.json"]}\')'
        ],
    ),
    (
        "json_entity_ids",
        [_update("item_entities", 'edge_props = \'[{"role": "host", "of": "person:gone"}]\'')],
    ),
    (
        "json_entity_ids",
        [
            "INSERT INTO corpus.item_sidecars (item_id, kind, body) VALUES "
            '(:item, \'turns\', \'{"turns": [{"person": "person:gone"}]}\')'
        ],
    ),
    # A bridge identity's own id names a row; only its aliases and the fuzzy merges are exempt.
    (
        "json_entity_ids",
        [
            "INSERT INTO corpus.item_sidecars (item_id, kind, body) VALUES "
            '(:item, \'bridge\', \'{"identities": [{"id": "person:gone"}]}\')'
        ],
    ),
    ("served_bridge_has_its_sidecar", [_update("content_items", _HAS_BRIDGE)]),
    # ep-1 withheld: no served item is left, so none with insights; its index fingerprint and
    # its place in the theme's detail go with it, as the writers withdraw them.
    (
        "present_insights",
        [
            _update("content_items", "withheld = true, served = 0"),
            "DELETE FROM corpus.index_fingerprints WHERE scope = 'item'",
            _update("clusters", "detail = '{}'"),
            "DELETE FROM corpus.canonical_insights",
        ],
    ),
    (
        "present_typed_mentions",
        ["DELETE FROM corpus.insight_mentions WHERE kind = 'MENTIONS_ORG'"],
    ),
    ("present_enrichment_build", ["DELETE FROM corpus.enrichment_outputs"]),
    (
        "present_theme_build",
        [_update("cluster_builds", "state = 'retired', published_at = NULL")],
    ),
    ("present_speakers", ["DELETE FROM corpus.evidence WHERE natural_id = 'quote:2'"]),
    (
        "segment_voice_ids",
        [_update("segments", "speaker_label = 'Jane Doe', source_segment_id = '0'")],
    ),
    ("cleaned_documents_stay_deleted", _CLEANED_BACK),
    ("retired_series_have_no_document", [_MIGRATION_OF_RETIRED, _RETIRED_WITH_DOCUMENT]),
    (
        "served_bridge_has_its_sidecar",
        [
            "INSERT INTO corpus.content_items (natural_id, slug, source_id, external_item_id,"
            " content_type, title, served, type_attrs) VALUES ('news:1', 'news-1', :source,"
            " 'news-1', 'news_article', 'T', 1,"
            ' \'{"text_status": "full", "has_bridge": true}\')'
        ],
    ),
    # A document of a kind its item's type does not declare, as a raw INSERT can write (#2830).
    (
        "document_kinds_declared",
        [
            "INSERT INTO corpus.documents (item_id, kind, variant) SELECT item_id, 'attachment',"
            " 'raw' FROM corpus.content_items WHERE natural_id = 'ep-1'"
        ],
    ),
]


def test_a_served_item_with_its_bridge_sidecar_and_an_unserved_one_without_pass(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    conn.execute(text(_update("content_items", _HAS_BRIDGE, "natural_id = 'ep-1'")))
    conn.execute(
        text("INSERT INTO corpus.item_sidecars (item_id, kind, body) VALUES (:i, 'bridge', '{}')"),
        dict(i=corpus.item),
    )
    assert _failed(conn) == {}
    conn.execute(text("DELETE FROM corpus.item_sidecars WHERE kind = 'bridge'"))
    conn.execute(text(_update("content_items", "withheld = true, served = 0")))
    assert "served_bridge_has_its_sidecar" not in _failed(conn)


def test_every_check_has_a_broken_case() -> None:
    assert {name for name, _ in BROKEN} == set(NAMES)


@pytest.mark.parametrize(
    "name,statements", BROKEN, ids=[f"{n}-{i}" for i, (n, _) in enumerate(BROKEN)]
)
def test_a_broken_row_fails_exactly_its_check(
    conn: Connection,
    corpus: SimpleNamespace,
    name: str,
    statements: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A real registry, so news_publisher_ids judges the row and does not refuse the example one.
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", _registry_file(tmp_path, "org:bbc"))
    binds: dict[str, Any] = {**vars(corpus), "published": PUBLISHED}
    for statement in statements:
        used = {k: v for k, v in binds.items() if f":{k}" in statement}
        conn.execute(text(statement), used)
    failed = _failed(conn)
    assert list(failed) == [name], failed
    result = run_check(conn, next(c for c in CHECKS if c.name == name))
    assert 1 <= len(result.examples) <= corpus_checks.EXAMPLES and result.count >= 1


def _cleaned_back(conn: Connection) -> Any:
    return run_check(conn, next(c for c in CHECKS if c.name == "cleaned_documents_stay_deleted"))


def test_a_cleaned_document_that_is_back_is_reported_by_the_item_it_names(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """0084 deleted the cleaned transcript of its listed items; a sync or import of one of them
    from an old file writes it again, and ``check-corpus`` names the item."""
    for statement in _CLEANED_BACK:
        conn.execute(text(statement), {"source": corpus.source})
    result = _cleaned_back(conn)
    assert (result.count, result.examples) == (1, (f"{_LISTED_BY_0084} cleaned",))


@pytest.mark.parametrize("status", ["undone", "dry_run", None])
def test_a_cleaned_document_of_a_listed_item_is_not_reported_unless_0084_is_applied(
    conn: Connection, corpus: SimpleNamespace, status: str | None
) -> None:
    for statement in _CLEANED_BACK[:2]:
        conn.execute(text(statement), {"source": corpus.source})
    if status:
        conn.execute(text(_LEDGER_0084.format(status=status)))
    assert _cleaned_back(conn).passed


def test_an_applied_0084_with_no_cleaned_document_back_or_an_unlisted_item_passes(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    conn.execute(text(_LEDGER_0084.format(status="applied")))
    assert _cleaned_back(conn).passed
    conn.execute(
        text(
            "INSERT INTO corpus.documents (item_id, kind, variant) "
            "VALUES (:i, 'transcript', 'cleaned')"
        ),
        {"i": corpus.item},
    )
    assert _cleaned_back(conn).passed


def test_a_listed_item_without_its_cleaned_document_passes_with_0084_applied(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    conn.execute(text(_ITEM_OF_0084), {"source": corpus.source})
    conn.execute(text(_LEDGER_0084.format(status="applied")))
    assert _cleaned_back(conn).passed


def test_a_retired_series_with_no_document_passes_and_one_with_a_document_names_the_item(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    check = next(c for c in CHECKS if c.name == "retired_series_have_no_document")
    conn.execute(text(_MIGRATION_OF_RETIRED))
    conn.execute(
        text(
            "INSERT INTO corpus.documents_retired (item_id, kind, variant, migration_id) "
            "SELECT :item, 'article', 'en', migration_id FROM corpus.corpus_migrations "
            "WHERE natural_id = '0099_retiring'"
        ),
        {"item": corpus.item},
    )
    assert run_check(conn, check).passed
    conn.execute(
        text(_RETIRED_WITH_DOCUMENT.replace("LIMIT 1", "ON CONFLICT DO NOTHING")),
        {"item": corpus.item},
    )
    result = run_check(conn, check)
    assert result.count >= 1 and all(" " in e for e in result.examples)


def test_a_cut_label_topic_is_filler_by_its_stored_slug_and_the_check_agrees(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """CADR-003: the id is word-sorted with stopwords dropped, so only the node's plain slug shows
    that the label was cut. The import sets ``filler`` from that slug and the check reads the slug
    ``item_nodes`` stores; a flag no slug of the entity explains is still flagged."""
    from podcast_scraper.db.corpus_entities import stored_node_props
    from podcast_scraper.graph_id_utils import slugify_label, topic_node_id

    whole, label = (
        "Trust in the age of AI and the role of the state in it",
        "Trust in the age of AI",
    )
    written_id, slug = topic_node_id(whole), slugify_label(whole)
    row = entity_row(written_id, label, slug)
    assert row["filler"]
    entity_id = conn.execute(
        insert(entities).values(**row).returning(entities.c.entity_id)
    ).scalar_one()
    conn.execute(
        insert(item_nodes).values(
            item_id=corpus.item,
            entity_id=entity_id,
            position=99,
            props=stored_node_props({"label": label, "slug": slug}, written_id),
        )
    )
    conn.execute(
        text("UPDATE corpus.content_items SET has_kg = true WHERE item_id = :i"), {"i": corpus.item}
    )
    flags = next(c for c in CHECKS if c.name == "item_flags")
    assert run_check(conn, flags).passed
    conn.execute(
        text("UPDATE corpus.entities SET filler = false WHERE entity_id = :e"), {"e": entity_id}
    )
    assert run_check(conn, flags).count == 1


def test_a_retired_cluster_build_is_not_checked(conn: Connection, corpus: SimpleNamespace) -> None:
    """A retired build is history, not served; an insight a GI rewrite deletes cascades out of its
    members (corpus_writer), so a retired build's stored counts may disagree."""
    conn.execute(text("UPDATE corpus.cluster_builds SET state = 'retired', published_at = NULL"))
    conn.execute(text(_update("clusters", "member_count = 2")))
    conn.execute(text(_update("clusters", """detail = '{"member_items": {"topic:ghost": {}}}'""")))
    # Only that no theme build is published any more.
    assert _failed(conn) == {"present_theme_build": 1}


def test_the_examples_are_capped_and_the_count_is_whole(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    conn.execute(
        text("UPDATE corpus.enrichment_outputs SET output = :o WHERE scope = 'corpus'"),
        dict(o=_ghosts(8)),
    )
    result = run_check(conn, next(c for c in CHECKS if c.name == "enrichment_json_ids"))
    assert (result.count, len(result.examples)) == (8, corpus_checks.EXAMPLES)


def _ghosts(n: int) -> str:
    import json

    return json.dumps({"communities": [{"member_ids": [f"person:ghost-{i}" for i in range(n)]}]})


def test_the_checks_run_in_a_read_only_transaction(engine: Engine) -> None:
    with engine.connect() as connection:
        run_checks(connection, [])
        with pytest.raises(InternalError, match="read-only transaction"):
            connection.execute(text("UPDATE corpus.corpus_revision SET revision = revision"))


def test_a_check_is_a_name_a_reason_and_one_id_column() -> None:
    assert len(set(NAMES)) == len(NAMES) == 40
    assert all(c.why for c in CHECKS)
    assert all(
        c.offenders is not None or ("corpus." in c.sql and " AS id" in c.sql) for c in CHECKS
    )


# The command, against rows it commits.


@pytest.fixture
def committed(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    # check-corpus reads as corpus_ro (plan row 22 H4); the test database's owner stands in.
    monkeypatch.setenv(
        "PODCAST_DATABASE_CORPUS_RO_URL", str(engine.url.render_as_string(hide_password=False))
    )
    yield engine
    with engine.begin() as connection:
        _empty_corpus_tables(connection)


def _run(argv: list[str]) -> int:
    return run_db_cli(parse_db_argv(["check-corpus", *argv]), LOG)


def test_it_exits_0_and_prints_a_line_per_check_on_a_consistent_corpus(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    with committed.begin() as connection:
        _corpus(connection)
    assert _run([]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [*(f"PASS {n}" for n in NAMES), "CHECK-CORPUS: PASS"]


def test_it_exits_1_and_names_the_failing_check_with_its_count_and_examples(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    with committed.begin() as connection:
        _corpus(connection)
        connection.execute(text("UPDATE corpus.clusters SET member_count = 2"))
    assert _run([]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(
        r"FAIL cluster_member_count: 1 e\.g\. thc:vibes build \d+",
        lines[NAMES.index("cluster_member_count")],
    )
    assert lines[-1] == "CHECK-CORPUS: FAIL"
    assert sum(1 for line in lines if line.startswith("FAIL")) == 1


def test_only_runs_the_named_checks(committed: Engine, capsys: pytest.CaptureFixture[str]) -> None:
    with committed.begin() as connection:
        _corpus(connection)
        connection.execute(text("UPDATE corpus.clusters SET member_count = 2"))
    assert _run(["--only", "canonical_no_chain,one_served_document"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "PASS canonical_no_chain",
        "PASS one_served_document",
        "CHECK-CORPUS: PASS",
    ]
    assert _run(["--only", "cluster_member_count"]) == 1


def test_only_with_an_unknown_name_exits_1_and_runs_nothing(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(["--only", "nope"]) == 1
    captured = capsys.readouterr()
    assert "unknown check nope" in captured.err and "PASS" not in captured.out


def test_list_names_every_check_and_needs_no_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PODCAST_DATABASE_URL", raising=False)
    assert _run(["--list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in out] == list(NAMES)


def _registry_file(tmp_path: Path, *ids: str) -> str:
    body = "publishers:\n" + "".join(f"- id: {i}\n  name: P\n" for i in ids)
    path = tmp_path / "publishers.yaml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def _news_items_with_publisher(conn: Connection, publisher_id: str) -> None:
    conn.execute(
        text(
            "UPDATE corpus.content_items SET content_type = 'news_article', "
            "type_attrs = type_attrs || jsonb_build_object('publisher_id', CAST(:p AS text))"
        ),
        {"p": publisher_id},
    )


def _news_check() -> corpus_checks.Check:
    return next(c for c in CHECKS if c.name == "news_publisher_ids")


def test_a_news_items_publisher_id_of_the_registry_passes(
    conn: Connection,
    corpus: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", _registry_file(tmp_path, "org:bbc", "org:vox"))
    _news_items_with_publisher(conn, "org:bbc")
    assert run_check(conn, _news_check()).count == 0


def test_a_news_items_publisher_id_the_registry_lacks_fails(
    conn: Connection,
    corpus: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", _registry_file(tmp_path, "org:bbc", "org:vox"))
    _news_items_with_publisher(conn, "org:elsewhere")
    assert run_check(conn, _news_check()).count > 0


def test_the_shipped_example_registry_with_news_items_refuses_the_check(
    conn: Connection, corpus: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped ``config/publishers.yaml`` holds made-up ``org:example-*`` publishers: against
    it every real news item fails, so the check says so instead of reporting them."""
    monkeypatch.delenv("PODCAST_PUBLISHERS_FILE", raising=False)
    _news_items_with_publisher(conn, "org:bbc")
    with pytest.raises(corpus_checks.CheckRefused, match="PODCAST_PUBLISHERS_FILE"):
        run_check(conn, _news_check())


def test_a_registry_of_only_example_ids_with_news_items_refuses_the_check(
    conn: Connection,
    corpus: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    registry = _registry_file(tmp_path, "org:example-a", "org:example-b")
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", registry)
    _news_items_with_publisher(conn, "org:example-a")
    with pytest.raises(corpus_checks.CheckRefused, match="PODCAST_PUBLISHERS_FILE") as raised:
        run_check(conn, _news_check())
    assert registry in str(raised.value)


def test_the_example_registry_with_no_news_item_runs_the_check(
    conn: Connection, corpus: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PODCAST_PUBLISHERS_FILE", raising=False)
    assert run_check(conn, _news_check()).count == 0


def test_a_refused_check_exits_1_with_the_message_and_no_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(_checks: Any) -> list[Any]:
        raise corpus_checks.CheckRefused("news_publisher_ids: set PODCAST_PUBLISHERS_FILE")

    monkeypatch.setattr(corpus_checks, "run_on_corpus_db", refuse)
    assert _run(["--only", "news_publisher_ids"]) == 1
    captured = capsys.readouterr()
    assert "PODCAST_PUBLISHERS_FILE" in captured.err and "PASS" not in captured.out


def test_a_bridge_names_folded_ids_in_its_aliases_and_fuzzy_merges_and_passes(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """A bridge records the ids it folded into an identity: its aliases, and the GI / KG ids its
    fuzzy merges joined. Like identity_changes, they name ids no row keeps (rehearsal loop 1: 18
    bridge offenders on gate0063, 4 of them aliases, 14 fuzzy-merge ids)."""
    body = (
        '{"identities": [{"id": "person:jane-doe", "aliases": ["person:dr-jane-doe"]}],'
        ' "fuzzy_merges": [{"gi_id": "person:jd", "kg_id": "person:jane-d", "similarity": 0.9}]}'
    )
    conn.execute(
        text("INSERT INTO corpus.item_sidecars (item_id, kind, body) VALUES (:i, 'bridge', :b)"),
        dict(i=corpus.item, b=body),
    )
    assert "json_entity_ids" not in _failed(conn)


#: Both ids of the twin answer to the label: the alias is stored as the person is (a label that
#: one id alone answers is the GI write's to name, not the check's).
_ALIAS_LABELLED_LIKE_PERSON = (
    "UPDATE corpus.entities SET label = (SELECT label FROM corpus.entities WHERE entity_id ="
    " :person) WHERE entity_id = :alias"
)

#: A quote of ep-1 that supports no insight, named ``:nid`` and spoken by the entity ``:spk``.
_SPOKEN = (
    "INSERT INTO corpus.evidence (natural_id, item_id, document_id, start_seq, start_offset,"
    " end_seq, end_offset, start_ms, end_ms, text, speaker_id) VALUES"
    " (:nid, :item, :document, 0, 0, 0, 5, 1000, 2000, 'Hello', :spk)"
)


def test_the_shared_canonical_check_compares_labels_as_the_writer_does(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """The writer compares labels NFKC-folded (``db_write._comparable``): a segment labelled in
    full-width letters is the stored "Jane Doe", so the check must flag it too."""
    check = next(
        c for c in CHECKS if c.name == "gi_labelled_segments_unnamed_for_a_shared_canonical"
    )
    conn.execute(text(_SPOKEN), {**vars(corpus), "nid": "quote:3", "spk": vars(corpus)["alias"]})
    conn.execute(text(_ALIAS_LABELLED_LIKE_PERSON), vars(corpus))
    conn.execute(
        text("UPDATE corpus.segments SET speaker_label = :label"), {"label": "ＪＡＮＥ　ＤＯＥ"}
    )
    assert run_check(conn, check).count == 1


def test_the_shared_canonical_check_folds_case_as_the_writer_does(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """``casefold`` is not ``lower``: "Straße" and "STRASSE" are one name to the writer, so a
    segment labelled "STRASSE" of the person stored as "Straße" is flagged."""
    check = next(
        c for c in CHECKS if c.name == "gi_labelled_segments_unnamed_for_a_shared_canonical"
    )
    conn.execute(text(_SPOKEN), {**vars(corpus), "nid": "quote:3", "spk": vars(corpus)["alias"]})
    conn.execute(text(_ALIAS_LABELLED_LIKE_PERSON), vars(corpus))
    conn.execute(
        text("UPDATE corpus.entities SET label = 'Straße' WHERE entity_id IN (:person, :alias)"),
        vars(corpus),
    )
    conn.execute(text("UPDATE corpus.segments SET speaker_label = 'STRASSE'"))
    assert run_check(conn, check).count == 1


def test_a_label_only_one_id_of_the_canonical_answers_to_is_not_flagged(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    check = next(
        c for c in CHECKS if c.name == "gi_labelled_segments_unnamed_for_a_shared_canonical"
    )
    conn.execute(text(_SPOKEN), {**vars(corpus), "nid": "quote:3", "spk": vars(corpus)["alias"]})
    conn.execute(text("UPDATE corpus.segments SET speaker_label = 'Jane Doe'"))
    conn.execute(
        text("UPDATE corpus.entities SET label = 'Someone Else' WHERE entity_id = :alias"),
        vars(corpus),
    )
    assert run_check(conn, check).passed


def test_a_labelled_segment_of_a_shared_canonical_is_flagged_only_while_it_is_unnamed(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """Two evidence speakers of one canonical (the person and its alias), both stored with the
    segment's label: the segment is that person's, so a NULL speaker is the defect (a fresh
    twin the GI write could not name); named, voiced, spoken by one id only, or with the label
    also held by another person, it is not."""
    check = next(
        c for c in CHECKS if c.name == "gi_labelled_segments_unnamed_for_a_shared_canonical"
    )
    binds = vars(corpus)
    assert run_check(conn, check).passed
    conn.execute(text(_SPOKEN), {**binds, "nid": "quote:3", "spk": binds["alias"]})
    conn.execute(text(_ALIAS_LABELLED_LIKE_PERSON), binds)
    conn.execute(text("UPDATE corpus.segments SET speaker_label = 'jane  DOE'"))
    flagged = run_check(conn, check)
    assert (flagged.count, flagged.examples) == (1, ("ep-1 jane  DOE",))
    conn.execute(text("UPDATE corpus.segments SET voice_type = 'commercial'"))
    assert run_check(conn, check).passed
    conn.execute(text("UPDATE corpus.segments SET voice_type = NULL, speaker_id = :person"), binds)
    assert run_check(conn, check).passed
    conn.execute(text("UPDATE corpus.segments SET speaker_id = NULL"))
    assert run_check(conn, check).count == 1
    other = _entity(conn, "person:jane-doe-2", "Jane Doe")
    conn.execute(text(_SPOKEN), {**binds, "nid": "quote:4", "spk": other})
    assert run_check(conn, check).passed
    conn.execute(text("DELETE FROM corpus.evidence WHERE natural_id IN ('quote:3', 'quote:4')"))
    assert run_check(conn, check).passed


def test_it_exits_1_on_a_kg_edge_with_no_node(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    """A KG edge the artifact from rows skips (row 62) cannot hide: check-corpus names it."""
    with committed.begin() as connection:
        corpus = _corpus(connection)
        connection.execute(
            text(_ITEM_ENTITY + " VALUES (:i, :e, 'mentions', :p, 'podcast_episode')"),
            {"i": corpus.item, "e": corpus.alias, "p": PUBLISHED},
        )
    assert _run(["--only", "kg_edges_have_nodes"]) == 1
    line, last = capsys.readouterr().out.splitlines()
    assert line == "FAIL kg_edges_have_nodes: 1 e.g. ep-1 person:j-doe" and last.endswith("FAIL")


def test_it_exits_1_on_a_kg_byline_with_no_node(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    """A byline the artifact from rows skips cannot hide either: check-corpus names it."""
    with committed.begin() as connection:
        corpus = _corpus(connection)
        connection.execute(
            text(
                "INSERT INTO corpus.person_roles (item_id, person_id, role)"
                " VALUES (:i, :e, 'author')"
            ),
            {"i": corpus.item, "e": corpus.alias},
        )
    assert _run(["--only", "kg_bylines_have_nodes"]) == 1
    line, last = capsys.readouterr().out.splitlines()
    assert line == "FAIL kg_bylines_have_nodes: 1 e.g. ep-1 person:j-doe" and last.endswith("FAIL")


def test_a_byline_on_an_item_with_no_kg_is_not_reported(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    """An item with no node has no KG, so a byline there skips nothing."""
    with committed.begin() as connection:
        corpus = _corpus(connection)
        connection.execute(
            text(
                "INSERT INTO corpus.person_roles (item_id, person_id, role)"
                " SELECT item_id, :e, 'author' FROM corpus.content_items WHERE natural_id = 'ep-2'"
            ),
            {"e": corpus.person},
        )
    assert _run(["--only", "kg_bylines_have_nodes"]) == 0


def test_a_host_with_no_node_is_not_a_byline(
    committed: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only an author is a byline; a host or guest role is read from its node, so none is lost."""
    with committed.begin() as connection:
        corpus = _corpus(connection)
        connection.execute(
            text(
                "INSERT INTO corpus.person_roles (item_id, person_id, role)"
                " VALUES (:i, :e, 'host')"
            ),
            {"i": corpus.item, "e": corpus.alias},
        )
    assert _run(["--only", "kg_bylines_have_nodes"]) == 0


def _served_members(conn: Connection) -> Any:
    return run_check(conn, next(c for c in CHECKS if c.name == "canonical_insight_members_served"))


def test_a_member_of_a_rolled_back_item_is_not_a_served_member_offender(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """A rollback is the operator's, and the build keeps its members until the next one; a member
    hidden any other way still fails (the ``visible = false`` case of BROKEN)."""
    conn.execute(
        text(_update("content_items", "rolled_back = true, served = 0", "natural_id = 'ep-1'"))
    )
    assert _served_members(conn).passed
    assert "served_vs_flags" not in _failed(conn)


def test_a_member_of_a_rolled_back_item_hidden_for_another_reason_too_still_fails(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    """The rollback is not the only reason insight:c2 is hidden, so it is the one offender; c1
    would be shown with the item served and is allowed."""
    conn.execute(
        text(_update("content_items", "rolled_back = true, served = 0", "natural_id = 'ep-1'"))
    )
    conn.execute(text(_update("insights", "visible = false", "natural_id = 'insight:c2'")))
    assert _served_members(conn).count == 1


def test_a_member_of_an_item_withheld_without_a_rollback_still_fails(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    conn.execute(
        text(_update("content_items", "unusable = true, served = 0", "natural_id = 'ep-1'"))
    )
    assert _served_members(conn).count == 2


def test_a_rolled_back_item_that_still_says_served_fails_the_flag_rule(
    conn: Connection, corpus: SimpleNamespace
) -> None:
    conn.execute(
        text("ALTER TABLE corpus.content_items DROP CONSTRAINT content_items_served_check")
    )
    conn.execute(text(_update("content_items", "rolled_back = true", "natural_id = 'ep-1'")))
    assert _failed(conn)["served_vs_flags"] == 1
