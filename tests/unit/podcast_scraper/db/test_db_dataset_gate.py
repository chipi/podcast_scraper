"""No reader gives out a thing a dataset states because an item links to it, under its own id or as
an alias (``graph.of_no_dataset``, ``graph.served_canonical``). Every reader is read twice on the
same rows: before a dataset states the thing, where the name must be there, and after."""

from __future__ import annotations

import json
from typing import Any, Callable

import pytest
from sqlalchemy import insert, select, text, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import enrichment_envelopes, graph, intents
from podcast_scraper.db.corpus_checks import CHECKS, run_check
from podcast_scraper.db.corpus_entities import entity_row, NotAnEntity, reference_entity_row
from podcast_scraper.db.schema import (
    assets,
    cluster_builds,
    cluster_ids,
    clusters,
    content_items,
    dataset_releases,
    datasets,
    enrichment_builds,
    enrichment_outputs,
    entities,
    entity_pairs,
    evidence,
    identity_clusters,
    identity_decisions,
    insight_attribution,
    insight_mentions,
    item_entities,
    item_nodes,
    person_rankings,
    person_roles,
    projection_builds,
    dataset_entities,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import rows_source
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_graph import Corpus, T0
from tests.unit.podcast_scraper.db.test_db_intents import (
    _build,
    _insight,
    _named,
    _quote,
    _typed,
)
from tests.unit.podcast_scraper.db.test_db_trending import _load, _mentions, NOW

pytestmark = pytest.mark.unit
ADMIN = Viewer.ADMIN


def _state(conn: Connection, entity_id: int) -> None:  # noqa: F811
    """A dataset nobody cleared states ``entity_id``."""
    pk = conn.execute(
        insert(datasets)
        .values(provider="p", dataset_id=str(entity_id), title="T")
        .returning(datasets.c.dataset_pk)
    ).scalar_one()
    conn.execute(
        insert(dataset_releases).values(
            dataset_pk=pk,
            ordinal=1,
            version="1",
            retrieved_at=T0,
            source_url="u",
            sha256="0" * 64,
            size_bytes=0,
            state="current",
        )
    )
    conn.execute(
        insert(dataset_entities).values(
            dataset_pk=pk,
            external_key="k",
            first_ordinal=1,
            entity_id=entity_id,
            entity_type="product",
            label="Hidden",
        )
    )


class Linked:
    """One served item that names a person by an alias everywhere an item can."""

    def __init__(self, conn: Connection) -> None:  # noqa: F811
        source = _source(conn)
        self.item = _item(
            conn,
            source,
            "1",
            served=1,
            published_at=T0,
            has_gi=True,
            has_kg=True,
            audience="public",
        )
        self.written: str = conn.execute(
            select(content_items.c.natural_id).where(content_items.c.item_id == self.item)
        ).scalar_one()
        self.doc = _document(conn, self.item)
        # Made first, so that a pair with it holds the hidden person as its second.
        early = _typed(conn, "person:amy", "person", "Amy")
        self.canonical = _typed(conn, "person:hidden", "person", "Hidden")
        self.alias = _typed(conn, "person:other", "person", "Other", canonical_id=self.canonical)
        build = _build(conn, "published")
        conn.execute(
            insert(identity_clusters).values(
                _named(build, self.canonical, "Hidden Name", {"rule": "t"})
            )
        )
        insight = _insight(conn, self.item, self.doc, "a", 1)
        _quote(conn, self.item, self.doc, "q", insight, 0, speaker_id=self.alias)
        common = {"item_id": self.item, "entity_id": self.alias}
        conn.execute(
            insert(insight_mentions).values(
                insight_id=insight, kind="MENTIONS_PERSON", rank=0, **common
            )
        )
        conn.execute(
            insert(item_entities).values(
                role="mentions", published_at=T0, content_type="podcast_episode", **common
            )
        )
        conn.execute(insert(item_nodes).values(position=0, props={"label": "Other"}, **common))
        conn.execute(
            insert(person_roles).values(item_id=self.item, person_id=self.alias, role="guest")
        )
        span = {"item_id": self.item, "document_id": self.doc}
        conn.execute(
            insert(segments).values(
                seq=0, start_ms=0, end_ms=9, speaker_id=self.alias, text="Hello.", **span
            )
        )
        conn.execute(
            insert(search_chunks).values(
                natural_id="chunk:1",
                start_seq=0,
                start_offset=0,
                end_seq=0,
                end_offset=5,
                speakers=[self.alias],
                **span,
            )
        )
        conn.execute(
            insert(assets).values(
                owner_kind="entity",
                owner_id=self.alias,
                role="photo",
                path="people/hidden.jpg",
                content_type="image/jpeg",
            )
        )
        friend = _typed(conn, "person:zoe", "person", "Zoe")
        for enricher, table, rows in (
            (
                "person_web",
                enrichment_outputs,
                [{"scope": "entity", "entity_id": self.alias, "output": {"name": "Hidden"}}],
            ),
            (
                "guest_coappearance",
                entity_pairs,
                [
                    {"a": self.alias, "b": friend, "score": 1, "position": 0},
                    {"a": early, "b": self.alias, "score": 1, "position": 1},
                ],
            ),
        ):
            made = conn.execute(
                insert(enrichment_builds)
                .values(
                    enricher_id=enricher,
                    enricher_version="1",
                    state="published",
                    computed_at=T0,
                    published_at=T0,
                )
                .returning(enrichment_builds.c.build_id)
            ).scalar_one()
            for values in rows:
                conn.execute(insert(table).values(build_id=made, enricher_id=enricher, **values))
        ranked = conn.execute(
            insert(projection_builds)
            .values(state="published", published_at=T0)
            .returning(projection_builds.c.build_id)
        ).scalar_one()
        conn.execute(
            insert(person_rankings).values(
                build_id=ranked,
                entity_id=friend,
                items=1,
                insights=1,
                rank=1,
                top_topic_ids=[self.alias],
            )
        )
        grouped = conn.execute(
            insert(cluster_builds)
            .values(rule_version="t", state="published", published_at=T0)
            .returning(cluster_builds.c.build_id)
        ).scalar_one()
        theme = conn.execute(
            insert(cluster_ids)
            .values(kind="theme", natural_id="thc:t")
            .returning(cluster_ids.c.cluster_id)
        ).scalar_one()
        conn.execute(
            insert(clusters).values(
                position=0,
                build_id=grouped,
                cluster_id=theme,
                kind="theme",
                label="T",
                aliases=["person:other"],
            )
        )


OTHER = ["person:other"]
#: Each reader, and what of its answer names the person.
READERS: dict[str, Callable[[Connection, Linked], Any]] = {
    "item_insights": lambda c, x: intents.item_insights(c, [x.item], viewer=ADMIN),
    "chunks": lambda c, x: intents.chunks_by_natural_ids(c, ["chunk:1"]),
    "document_page": lambda c, x: intents.document_page(c, x.item, x.doc, offset=0, limit=5),
    "item_clip_insights": lambda c, x: intents.item_clip_insights(c, [x.item], viewer=ADMIN),
    "quotes_by_natural_ids": lambda c, x: intents.quotes_by_natural_ids(
        c, ["quote:q"], viewer=ADMIN
    ),
    "transcript_lifts": lambda c, x: intents.transcript_lifts(c, ["chunk:1"], viewer=ADMIN),
    "search index": lambda c, x: rows_source._kg_rows(c, x.item, "t", "e", None, None),
    "entity_assets": lambda c, x: intents.entity_assets(c, "photo", OTHER),
    "entity_enrichments": lambda c, x: intents.entity_enrichments(c, "person_web", OTHER),
    "entity_enrichments, all": lambda c, x: intents.entity_enrichments(c, "person_web", None),
    "written_pairs": lambda c, x: intents.written_pairs(c, "guest_coappearance"),
    "entity_pairs_of": lambda c, x: intents.entity_pairs_of(c, "guest_coappearance", OTHER),
    "enrichment envelope": lambda c, x: enrichment_envelopes.corpus_envelope(c, "person_web"),
    "shown_quote_speakers": lambda c, x: intents.shown_quote_speakers(c, viewer=ADMIN),
    "speaker_sources": lambda c, x: sorted(intents.speaker_sources(c)),
    "shown_label": lambda c, x: intents.shown_label(c, [x.alias, x.canonical]),
    "shown_speakers": lambda c, x: intents.shown_speakers(c, [x.alias, x.canonical]),
    "shown_labels_by_type": lambda c, x: intents.shown_labels_by_type(c, ["person"]),
    "shown_labels_of": lambda c, x: intents.shown_labels_of(c, OTHER, viewer=ADMIN),
    "shown_labels_of, public": lambda c, x: intents.shown_labels_of(c, OTHER, viewer=Viewer.PUBLIC),
    "attributions_of": lambda c, x: intents.attributions_of(c, OTHER, viewer=ADMIN),
    "canonical_ids_of": lambda c, x: intents.canonical_ids_of(c, OTHER),
    "entity_id_map": lambda c, x: intents.entity_id_map(c, ["person"]),
    "entity_id_map_of": lambda c, x: intents.entity_id_map_of(c, OTHER, ["person"]),
    "item_entities_of": lambda c, x: intents.item_entities_of(c, [x.item]),
    "slice_items": lambda c, x: graph.slice_items(c, [x.written], viewer=ADMIN),
}


@pytest.mark.parametrize("name", READERS)
def test_a_reader_leaves_out_an_alias_of_a_datasets_thing(
    conn: Connection, name: str  # noqa: F811
) -> None:
    linked = Linked(conn)

    def names_it() -> bool:
        return "hidden" in json.dumps(READERS[name](conn, linked), default=str).lower()

    assert names_it()
    _state(conn, linked.canonical)
    assert not names_it()


def test_the_graph_reads_no_type_of_a_datasets_thing(conn: Connection) -> None:  # noqa: F811
    linked = Linked(conn)
    ids = [linked.alias, linked.canonical]
    assert set(graph._entity_types(conn, ids)) == set(ids)
    _state(conn, linked.canonical)
    assert set(graph._entity_types(conn, ids)) == {linked.alias}


def _by_role(c: Corpus, entity: int) -> None:
    values = {"item_id": c.items["1"][0], "person_id": entity, "role": "host"}
    c.conn.execute(insert(person_roles).values(values))


def _by_attribution(c: Corpus, entity: int) -> None:
    c.conn.execute(
        update(insight_attribution)
        .where(insight_attribution.c.item_id == c.items["1"][0])
        .values(person_id=entity)
    )


def _by_quote(c: Corpus, entity: int) -> None:
    c.conn.execute(
        update(evidence).where(evidence.c.item_id == c.items["1"][0]).values(speaker_id=entity)
    )


def _by_insight(c: Corpus, entity: int) -> None:
    c.conn.execute(
        insert(insight_mentions).values(
            insight_id=c.n1,
            entity_id=entity,
            kind="MENTIONS_PERSON",
            item_id=c.items["1"][0],
            rank=9,
        )
    )


def _by_publisher(c: Corpus, entity: int) -> None:
    c.conn.execute(
        update(sources).where(sources.c.source_id == c.source).values(publisher_id=entity)
    )


@pytest.mark.parametrize("link", [_by_role, _by_attribution, _by_quote, _by_insight, _by_publisher])
def test_no_way_an_item_carries_a_thing_gets_past_a_dataset(
    conn: Connection, link: Callable[[Corpus, int], None]  # noqa: F811
) -> None:
    corpus = Corpus(conn)
    new = _typed(conn, "person:new", "person", "New")
    assert graph.carried_by(conn, ["person:new"], viewer=ADMIN) == set()
    link(corpus, new)
    assert graph.carried_by(conn, ["person:new"], viewer=ADMIN) == {"person:new"}
    _state(conn, new)
    assert graph.carried_by(conn, ["person:new"], viewer=ADMIN) == set()


def test_an_alias_a_dataset_states_is_not_carried(conn: Connection) -> None:  # noqa: F811
    corpus = Corpus(conn)
    both = ["topic:ai", "topic:ai-2"]
    assert graph.carried_by(conn, both, viewer=ADMIN) == set(both)
    _state(conn, corpus.e["topic:ai-2"])
    assert graph.carried_by(conn, both, viewer=ADMIN) == {"topic:ai"}


def test_a_datasets_thing_is_not_trending(conn: Connection) -> None:  # noqa: F811
    day = "2026-11-10T10:00:00Z"
    _load(conn, _mentions({"solar": [day] * 3, "wind": [day] * 3}))

    def listed() -> set[str]:
        return {r["natural_id"] for r in intents.trending(conn, now=NOW, viewer=ADMIN)}

    assert listed() == {"topic:solar", "topic:wind"}
    _state(
        conn,
        conn.execute(
            select(entities.c.entity_id).where(entities.c.natural_id == "topic:solar")
        ).scalar_one(),
    )
    assert listed() == {"topic:wind"}


def test_an_item_cannot_write_a_datasets_id() -> None:
    with pytest.raises(NotAnEntity, match="only a dataset"):
        entity_row("object:stix:1", "X")
    with pytest.raises(NotAnEntity, match="not a dataset's id"):
        reference_entity_row("object:x", "X")
    assert entity_row("object:x", "X")["type"] == "object"
    assert reference_entity_row("object:stix:1", "X")["type"] == "object"


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO corpus.entities (natural_id, type, label, normalized_label)"
        " VALUES ('object:stix:1', 'object', 'X', 'x')",
        "UPDATE corpus.entities SET natural_id = 'object:stix:1' WHERE natural_id = 'object:x'",
    ],
)
def test_a_statement_past_the_writers_cannot_either(
    conn: Connection, statement: str  # noqa: F811
) -> None:
    _typed(conn, "object:x", "object", "X")
    with pytest.raises(IntegrityError, match="only a dataset gives"):
        conn.execute(text(statement))


def test_no_row_is_inserted_as_an_alias_of_a_datasets_thing(conn: Connection) -> None:  # noqa: F811
    conn.execute(text("SELECT set_config('podcast.reference_load', 'on', true)"))
    thing = conn.execute(
        insert(entities)
        .values(**reference_entity_row("object:stix:1", "Hidden"))
        .returning(entities.c.entity_id)
    ).scalar_one()
    with pytest.raises(IntegrityError, match="cannot be one with another thing"):
        _typed(conn, "object:y", "object", "Y", canonical_id=thing)


@pytest.mark.parametrize("alias, canonical", [("object:x", "ref"), ("ref", "object:x")])
def test_a_datasets_thing_is_one_with_no_other(
    conn: Connection, alias: str, canonical: str  # noqa: F811
) -> None:
    conn.execute(text("SELECT set_config('podcast.reference_load', 'on', true)"))
    ids = {
        "ref": conn.execute(
            insert(entities)
            .values(**reference_entity_row("object:stix:1", "Hidden"))
            .returning(entities.c.entity_id)
        ).scalar_one(),
        "object:x": _typed(conn, "object:x", "object", "X"),
    }
    with pytest.raises(IntegrityError, match="cannot be one with another thing"):
        conn.execute(
            update(entities)
            .where(entities.c.entity_id == ids[alias])
            .values(canonical_id=ids[canonical])
        )


def test_the_check_names_every_row_that_points_at_a_datasets_thing(
    conn: Connection,  # noqa: F811
) -> None:
    linked = Linked(conn)
    _state(conn, linked.alias)
    (check,) = (c for c in CHECKS if c.name == "dataset_things_stand_alone")
    conn.execute(
        insert(identity_decisions).values(
            kind="apart", ids=["person:other", "person:zoe"], reviewer="r", reason="r"
        )
    )
    assert run_check(conn, check).count == 14
    found = conn.execute(text(check.sql)).scalars()
    assert {e.removeprefix("person:other ") for e in found} == {
        "assets.owner_id",
        "clusters.aliases",
        "enrichment_outputs.entity_id",
        "entity_pairs.a",
        "entity_pairs.b",
        "evidence.speaker_id",
        "identity_decisions.ids",
        "insight_mentions.entity_id",
        "item_entities.entity_id",
        "item_nodes.entity_id",
        "person_rankings.top_topic_ids",
        "person_roles.person_id",
        "search_chunks.speakers",
        "segments.speaker_id",
    }
