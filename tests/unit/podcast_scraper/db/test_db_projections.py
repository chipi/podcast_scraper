"""The projections job (CRFC-005 §5, r-projections): entity_item_counts, entity_weeks and
cluster_reach count what the graph serves, under canonical ids, and the build is published as the
graph's ``graph_build_id`` with the previous build kept."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pytest
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents, leases, projections
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_ids,
    cluster_members,
    cluster_reach,
    clusters,
    content_items,
    documents,
    entities,
    entity_item_counts,
    entity_type_counts,
    entity_weeks,
    insight_mentions,
    person_rankings,
    projection_builds,
    sources,
    topic_relations,
    topic_speakers,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import _one, conn, Corpus  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_intents import _statements

SUNDAY_LATE = datetime(2026, 11, 15, 23, 30, tzinfo=timezone.utc)


def _by_natural(c: Corpus, table: Any, build_id: int) -> dict[str, tuple[int, ...]]:
    names = {v: k for k, v in c.e.items()}
    rows = c.conn.execute(select(table).where(table.c.build_id == build_id)).mappings().all()
    return {names[r["entity_id"]]: (r["items"], r["insights"]) for r in rows}


def _group(c: Corpus, build: int, kind: str, n: str, parent: int | None = None) -> int:
    cluster = _one(c.conn, cluster_ids, kind=kind, natural_id=n)
    c.conn.execute(
        insert(clusters).values(
            position=0, build_id=build, cluster_id=cluster, kind=kind, label=n, parent_id=parent
        )
    )
    return cluster


def _member(c: Corpus, build: int, cluster: int, **member: int) -> None:
    c.conn.execute(insert(cluster_members).values(build_id=build, cluster_id=cluster, **member))


def test_counts_are_distinct_shown_items_and_current_insights_under_the_canonical_id(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    built = projections.build_in(conn)
    counts = _by_natural(c, entity_item_counts, built.build_id)
    # topic:ai-2 is merged into topic:ai: items 1 and 2 (3 is not served), insights n1 and n3
    # (n4 is on a superseded document, n5 is hidden).
    assert counts == {"topic:ai": (2, 2), "person:ann": (1, 1)}
    assert built.stats["entity_item_counts"] == 2


def test_weeks_are_utc_iso_weeks_whatever_the_session_zone(conn: Connection) -> None:  # noqa: F811
    c = Corpus(conn)
    late, _ = c.item("late", SUNDAY_LATE)
    c.mention(late, "topic:ai")
    conn.execute(text("SET LOCAL TimeZone = 'Europe/Belgrade'"))
    built = projections.build_in(conn)
    names = {v: k for k, v in c.e.items()}
    rows = conn.execute(
        select(entity_weeks).where(entity_weeks.c.build_id == built.build_id)
    ).mappings()
    weeks = {
        (names[r["entity_id"]], r["kind"], r["week"]): (r["items"], r["insights"]) for r in rows
    }
    # In Belgrade the late item is Monday 2026-11-16 00:30; in UTC it is still the week before.
    assert weeks == {
        ("topic:ai", "topic", date(2026, 11, 16)): (2, 2),
        ("topic:ai", "topic", date(2026, 11, 9)): (1, 0),
        ("person:ann", "person", date(2026, 11, 16)): (1, 1),
    }


def test_an_entity_only_insights_mention_is_counted_with_no_items(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    c.entity("topic:only")
    c.insight("n9", c.items["1"], 3, about=["topic:only"])
    built = projections.build_in(conn)
    assert _by_natural(c, entity_item_counts, built.build_id)["topic:only"] == (0, 1)
    weeks = conn.execute(
        select(entity_weeks.c.kind, entity_weeks.c["items"], entity_weeks.c.insights).where(
            entity_weeks.c.build_id == built.build_id,
            entity_weeks.c.entity_id == c.e["topic:only"],
        )
    ).all()
    assert [tuple(w) for w in weeks] == [("topic", 0, 1)]


def _plan_nodes(plan: dict[str, Any]) -> list[str]:
    return [plan["Node Type"]] + [n for p in plan.get("Plans", []) for n in _plan_nodes(p)]


@pytest.mark.parametrize("writer", ["_write_counts", "_write_weeks"])
def test_the_counts_count_items_and_insights_each_on_its_own(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, writer: str  # noqa: F811
) -> None:
    """Both distinct counts over the union of items and insights sorted every reached row on all
    its columns (batch 3 item 42): no Append, so no union, under the counting."""
    Corpus(conn)
    seen: list[Any] = []

    def kept(_conn: Connection, statement: Any) -> int:
        seen.append(statement)
        return 0

    monkeypatch.setattr(projections, "_written", kept)
    getattr(projections, writer)(conn, 1, viewer=Viewer.PUBLIC)
    compiled = seen[0].compile(dialect=conn.dialect, compile_kwargs={"literal_binds": True})
    plan = conn.exec_driver_sql(f"EXPLAIN (FORMAT JSON) {compiled}").scalar_one()
    assert "Append" not in _plan_nodes(plan[0]["Plan"])


def test_reach_per_group_kind_and_zero_for_a_group_that_reaches_nothing(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    build = _one(conn, cluster_builds, rule_version="test/1", state="published")
    storyline = _group(c, build, "storyline", "thc:s")
    _member(c, build, storyline, entity_id=c.e["topic:ai-2"])
    sup = _group(c, build, "super_theme", "sth:x")
    conn.execute(
        clusters.update()
        .where(clusters.c.build_id == build, clusters.c.cluster_id == storyline)
        .values(parent_id=sup)
    )
    insight_cluster = _group(c, build, "insight", "ic:i")
    _member(c, build, insight_cluster, insight_id=c.n3)
    _member(c, build, insight_cluster, insight_id=c.n4)
    quiet = _group(c, build, "theme", "tc:quiet")
    _member(c, build, quiet, entity_id=c.e["topic:other"])
    built = projections.build_in(conn)
    reach = dict(
        conn.execute(
            select(cluster_reach.c.cluster_id, cluster_reach.c.reach).where(
                cluster_reach.c.build_id == built.build_id,
                cluster_reach.c.cluster_build_id == build,
            )
        ).all()
    )
    # The storyline's member topic:ai-2 reaches every item of its canonical topic:ai (1 and 2),
    # the super-theme reaches them through its storyline, the insight cluster reaches item 2
    # through n3 only (n4 is on a superseded document), and the quiet theme reaches nothing.
    assert reach == {storyline: 2, sup: 2, insight_cluster: 1, quiet: 0}


def test_a_build_is_published_as_graph_build_id_and_keeps_the_one_before(
    conn: Connection,  # noqa: F811
) -> None:
    Corpus(conn)
    assert projections.graph_build_id(conn) is None
    first = projections.build_in(conn).build_id
    second = projections.build_in(conn).build_id
    assert projections.graph_build_id(conn) == second
    third = projections.build_in(conn)
    states = dict(
        conn.execute(select(projection_builds.c.build_id, projection_builds.c.state)).all()
    )
    assert states == {second: "retired", third.build_id: "published"}
    assert third.stats["builds_deleted"] == 1
    gone = conn.execute(
        select(entity_item_counts).where(entity_item_counts.c.build_id == first)
    ).first()
    assert gone is None
    inputs = conn.execute(
        select(projection_builds.c.inputs).where(projection_builds.c.build_id == third.build_id)
    ).scalar_one()
    assert set(inputs) == {"identity_build_id", "cluster_build_id", "corpus_revision"}
    stored = conn.execute(
        select(projection_builds.c.stats).where(projection_builds.c.build_id == third.build_id)
    ).scalar_one()
    assert stored == third.stats


def test_a_build_analyzes_the_tables_it_wrote_before_it_publishes(
    conn: Connection,  # noqa: F811
) -> None:
    # Autoanalyze has not seen the new build's rows when a reader first queries them (the planner
    # then estimates one row and nests loops: 15 minutes for 0070's verify on prod, 0.13 s with
    # statistics), so the build analyzes in its own transaction. A manual ANALYZE sets
    # last_analyze; autoanalyze sets only last_autoanalyze.
    Corpus(conn)
    started = conn.execute(text("SELECT clock_timestamp()")).scalar_one()
    built = projections.build_in(conn)
    # The transaction's own ANALYZE is in this session's pending stats until flushed.
    conn.execute(text("SELECT pg_stat_force_next_flush()"))
    conn.execute(text("SELECT pg_stat_clear_snapshot()"))
    written = [name for name in built.stats if name not in ("builds_deleted", "analyzed")]
    assert len(written) == 7
    analyzed: dict[str, Any] = dict(
        conn.execute(
            text(
                "SELECT relname, last_analyze FROM pg_stat_user_tables "
                "WHERE schemaname = 'corpus' AND relname = ANY(:names)"
            ),
            {"names": written},
        ).all()
    )
    stale = sorted(n for n in written if analyzed.get(n) is None or analyzed[n] < started)
    assert not stale, f"not analyzed by the build: {stale}"
    assert built.stats["analyzed"] == 7


def test_after_batch_builds_on_the_pipeline_engine_and_is_refused_while_another_build_runs(
    pipeline_db: None, url: str, conn: Connection  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    leases.acquire(engine, [leases.LeaseRequest(projections.RESOURCE, leases.EXCLUSIVE)], "o:t")
    assert projections.after_batch() == "lease_refused"
    leases.release(engine, "o:t")
    engine.dispose()
    assert projections.after_batch() == "published"
    assert projections.graph_build_id(conn) is not None
    assert conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one() == 0


def test_after_batch_builds_again_only_when_an_input_changed(
    pipeline_db: None, url: str, conn: Connection  # noqa: F811
) -> None:
    assert projections.after_batch() == "published"
    first = projections.graph_build_id(conn)
    assert projections.after_batch() == "unchanged"
    assert projections.graph_build_id(conn) == first
    engine = create_engine(normalize_url(url))
    with engine.begin() as bump:
        bump.execute(text("UPDATE corpus.corpus_revision SET revision = revision + 1"))
    engine.dispose()
    assert projections.after_batch() == "published"
    assert projections.graph_build_id(conn) != first


def test_after_batch_counts_its_outcome_and_raises_only_when_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.db import corpus_writer, settings

    projections.OUTCOMES.clear()
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: False)
    assert projections.after_batch() == "not_configured"
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: object())

    def refused(_engine: Any, **_options: Any) -> None:
        raise leases.LeaseRefused("held")

    def broken(_engine: Any, **_options: Any) -> None:
        raise RuntimeError("database down")

    monkeypatch.setattr(projections, "build", refused)
    assert projections.after_batch() == "lease_refused"
    monkeypatch.setattr(projections, "build", broken)
    monkeypatch.delenv(corpus_writer.ENV_STRICT, raising=False)
    assert projections.after_batch() == "failed"
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    with pytest.raises(corpus_writer.SyncFailed):
        projections.after_batch()
    assert projections.OUTCOMES == {"not_configured": 1, "lease_refused": 1, "failed": 2}


def test_person_rankings_count_the_insights_a_persons_quotes_support_under_the_canonical(
    conn: Connection,  # noqa: F811
) -> None:
    # Common's _rank_all_persons on rows (database, 2026-11-27), with the one attribution rule
    # (plan row 22 H1): an insight is its first quote's speaker's, distinct current insights on
    # shown items; rank by insights, then the canonical natural id; an unresolved voice never
    # ranks.
    c = Corpus(conn)
    bob_2 = _one(
        conn,
        entities,
        natural_id="person:bob-2",
        type="person",
        label="Bob",
        normalized_label="bob",
        canonical_id=c.e["person:bob"],
    )
    c.e["person:bob-2"] = bob_2
    c.entity("person:speaker-03")
    c.entity("person:carl")
    d2 = c.items["2"]
    # The fixture's q1: bob's quote supports n1 (item 1). bob-2 is bob: n3 on item 2.
    c.quote(d2, "person:bob-2", c.n3, "b2")
    # ann's second quotes on n1 and n3 do not make them hers; she speaks first in x1 and x3, so 2
    # and 2 like bob; the tie goes to the natural id, person:ann first.
    c.quote(c.items["1"], "person:ann", c.n1, "a1")
    c.quote(d2, "person:ann", c.n3, "a3")
    c.quote(c.items["1"], "person:ann", c.insight("x1", c.items["1"], 5), "ax1")
    c.quote(d2, "person:ann", c.insight("x3", d2, 6), "ax3")
    # A diarization voice ranks for nothing, even speaking first.
    c.quote(d2, "person:speaker-03", c.insight("s3", d2, 7), "s3")
    # carl supports only insights the graph does not serve: on a superseded document, hidden.
    c.quote(c.stale, "person:carl", c.n4, "c4")
    c.quote(d2, "person:carl", c.n5, "c5")
    built = projections.build_in(conn)
    rows = conn.execute(
        select(entities.c.natural_id, person_rankings.c["items"], person_rankings.c.insights)
        .join(entities, entities.c.entity_id == person_rankings.c.entity_id)
        .where(person_rankings.c.build_id == built.build_id)
        .order_by(person_rankings.c.rank)
    ).all()
    assert [tuple(r) for r in rows] == [("person:ann", 2, 2), ("person:bob", 2, 2)]
    assert built.stats["person_rankings"] == 2
    ranks = conn.execute(
        select(person_rankings.c.rank)
        .where(person_rankings.c.build_id == built.build_id)
        .order_by(person_rankings.c.rank)
    ).scalars()
    assert list(ranks) == [1, 2]


def _ranked_corpus(conn: Connection) -> Corpus:  # noqa: F811
    """bob quotes n1 and n3 under topics ai (20000), c and other (10000 each), b (2500) and an
    org; ann quotes only n2, which has no ABOUT edge."""
    c = Corpus(conn)
    for natural_id in ("topic:b", "topic:c"):
        c.entity(natural_id)
    item1, _ = c.items["1"]
    item2, _ = c.items["2"]
    for insight, item, natural_id, confidence in (
        (c.n1, item1, "topic:other", 0.5),
        (c.n3, item2, "topic:other", 0.5),
        (c.n1, item1, "topic:c", 1.0),
        (c.n1, item1, "topic:b", 0.25),
        (c.n1, item1, "org:acme", 1.0),
    ):
        conn.execute(
            insert(insight_mentions).values(
                insight_id=insight,
                entity_id=c.e[natural_id],
                kind="ABOUT",
                item_id=item,
                rank=0,
                confidence=confidence,
            )
        )
    # bob: n1 (the fixture's q1, and a second quote that must not count it twice) and n3.
    # topic:ai is n1's ai and n3's ai-2 at 1.0 each (20000); topic:c and topic:other tie at
    # 10000 and go by natural id; topic:b (2500) is fourth; org:acme is not a topic.
    c.quote(c.items["1"], "person:bob", c.n1, "b1")
    c.quote(c.items["2"], "person:bob", c.n3, "b3")
    # ann's only quoted insight has no ABOUT edge.
    c.quote(c.items["1"], "person:ann", c.n2, "a2")
    return c


def test_person_top_topics_are_the_count_of_their_quoted_insights_about_each(
    conn: Connection,  # noqa: F811
) -> None:
    # Each quoted insight once per canonical topic, the top three by that count, ties by natural
    # id; the edge's confidence weighs nothing (it has no source, ingestion 2026-11-30).
    c = _ranked_corpus(conn)
    built = projections.build_in(conn)
    rows = conn.execute(
        select(entities.c.natural_id, person_rankings.c.insights, person_rankings.c.top_topic_ids)
        .join(entities, entities.c.entity_id == person_rankings.c.entity_id)
        .where(person_rankings.c.build_id == built.build_id)
    ).all()
    names = {v: k for k, v in c.e.items()}
    got = {r.natural_id: (r.insights, [names[t] for t in r.top_topic_ids]) for r in rows}
    # topic:ai (n1's ai, n3's ai-2) and topic:other (n1, n3) are two insights each; topic:b and
    # topic:c are one each and b comes first.
    assert got == {
        "person:bob": (2, ["topic:ai", "topic:other", "topic:b"]),
        "person:ann": (1, []),
    }


def test_top_persons_reads_the_published_build_in_rank_order_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    c = _ranked_corpus(conn)
    assert intents.top_persons(conn) == {"graph_build_id": None, "total": 0, "persons": []}
    built = projections.build_in(conn)
    with _statements(conn) as seen:
        got = intents.top_persons(conn)
    assert len(seen) == 1
    assert got["graph_build_id"] == built.build_id and got["total"] == 2
    assert [
        (p["natural_id"], p["label"], p["items"], p["insights"], p["rank"], p["top_topics"])
        for p in got["persons"]
    ] == [
        ("person:bob", "Person:Bob", 2, 2, 1, ["topic:ai", "topic:other", "topic:b"]),
        ("person:ann", "Person:Ann", 1, 1, 2, []),
    ]
    first = intents.top_persons(conn, limit=1)
    assert [p["natural_id"] for p in first["persons"]] == ["person:bob"] and first["total"] == 2
    # A second build, with the first kept: ann now speaks first in x1 and x3 too, so she ranks
    # first (her later quotes on n1 and n3 do not count, plan row 22 H1). The intent reads the
    # published build, not the older one.
    c.quote(c.items["1"], "person:ann", c.n1, "a1")
    c.quote(c.items["2"], "person:ann", c.n3, "a3")
    c.quote(c.items["1"], "person:ann", c.insight("x1", c.items["1"], 5), "ax1")
    c.quote(c.items["2"], "person:ann", c.insight("x3", c.items["2"], 6), "ax3")
    rebuilt = projections.build_in(conn)
    assert rebuilt.build_id != built.build_id
    again = intents.top_persons(conn)
    assert again["graph_build_id"] == rebuilt.build_id
    assert [(p["natural_id"], p["items"], p["insights"], p["rank"]) for p in again["persons"]] == [
        ("person:ann", 2, 3, 1),
        ("person:bob", 2, 2, 2),
    ]
    with pytest.raises(ValueError, match="between 1 and"):
        intents.top_persons(conn, limit=0)
    # Common's route reads up to 1000 (#1654); past that it is refused.
    assert len(intents.top_persons(conn, limit=intents.MAX_TOP_PERSONS)["persons"]) == 2
    with pytest.raises(ValueError, match="between 1 and 1000"):
        intents.top_persons(conn, limit=intents.MAX_TOP_PERSONS + 1)


def test_the_placeholder_column_is_the_file_codes_test_on_the_speakers_id_and_label(
    conn: Connection,  # noqa: F811
) -> None:
    from podcast_scraper.graph_id_utils import is_unresolved_speaker_placeholder

    c = Corpus(conn)
    ids = ("person:speaker-03", "person:speaker-ep1-host", "person:speaker-john-knight")
    for n, natural_id in enumerate(ids):
        c.entity(natural_id)
        c.quote(c.items["2"], natural_id, c.insight(f"p{n}", c.items["2"], 10 + n), natural_id)
    stored = {
        natural_id: placeholder
        for natural_id, placeholder in conn.execute(
            select(entities.c.natural_id, entities.c.placeholder).where(
                entities.c.natural_id.in_(ids)
            )
        )
    }
    assert stored == {n: is_unresolved_speaker_placeholder(n, n.title()) for n in ids}
    assert stored["person:speaker-03"] and not stored["person:speaker-john-knight"]
    built = projections.build_in(conn)
    ranked = set(
        conn.execute(
            select(entities.c.natural_id)
            .join(person_rankings, person_rankings.c.entity_id == entities.c.entity_id)
            .where(person_rankings.c.build_id == built.build_id)
        ).scalars()
    )
    assert "person:speaker-03" not in ranked and "person:speaker-john-knight" in ranked
    conn.rollback()


def _relations(conn: Connection, build_id: int) -> list[tuple[str, str, float]]:  # noqa: F811
    a, b = entities.alias("a"), entities.alias("b")
    return [
        tuple(r)
        for r in conn.execute(
            select(a.c.natural_id, b.c.natural_id, topic_relations.c.weight)
            .select_from(
                topic_relations.join(a, a.c.entity_id == topic_relations.c.topic_a).join(
                    b, b.c.entity_id == topic_relations.c.topic_b
                )
            )
            .where(
                topic_relations.c.build_id == build_id,
                topic_relations.c.kind == projections.SHARES_INSIGHT,
            )
            .order_by(a.c.natural_id, topic_relations.c.weight.desc(), b.c.natural_id)
        )
    ]


def test_topic_relations_count_the_current_shown_insights_two_canonical_topics_share(
    conn: Connection,  # noqa: F811
) -> None:
    # relational_queries.related_topics on rows (database, 2026-11-27): topic ABOUT insight ABOUT
    # other topic, the distinct insights the two share, both directions, canonical ids.
    c = Corpus(conn)
    c.entity("topic:ml")
    # n1 (item 1) is about topic:ai; n3 (item 2) about topic:ai-2, which is topic:ai.
    c.tag(c.n1, "topic:other", "ABOUT")
    c.tag(c.n1, "topic:ml", "ABOUT")
    c.tag(c.n3, "topic:ml", "ABOUT")
    # Not counted: a stale document's insight, a hidden one, a person mention.
    c.tag(c.n4, "topic:other", "ABOUT")
    c.tag(c.n5, "topic:other", "ABOUT")
    c.tag(c.n3, "person:ann", "ABOUT")
    built = projections.build_in(conn)
    assert _relations(conn, built.build_id) == [
        ("topic:ai", "topic:ml", 2.0),
        ("topic:ai", "topic:other", 1.0),
        ("topic:ml", "topic:ai", 2.0),
        ("topic:ml", "topic:other", 1.0),
        ("topic:other", "topic:ai", 1.0),
        ("topic:other", "topic:ml", 1.0),
    ]
    assert built.stats["topic_relations"] == 6


def test_each_topic_keeps_its_strongest_related_topics_ties_by_natural_id(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(projections, "RELATED_PER_TOPIC", 2)
    c = Corpus(conn)
    for name in ("topic:b", "topic:c", "topic:d"):
        c.entity(name)
        c.tag(c.n1, name, "ABOUT")
    c.tag(c.n3, "topic:d", "ABOUT")
    built = projections.build_in(conn)
    kept = [r for r in _relations(conn, built.build_id) if r[0] == "topic:ai"]
    # topic:d shares 2, then topic:b before topic:c on the id; topic:c is cut.
    assert kept == [("topic:ai", "topic:d", 2.0), ("topic:ai", "topic:b", 1.0)]


def _speakers(
    conn: Connection, build_id: int  # noqa: F811
) -> list[tuple[str, str, int, int, int]]:
    t, p = entities.alias("t"), entities.alias("p")
    return [
        tuple(r)
        for r in conn.execute(
            select(
                t.c.natural_id,
                p.c.natural_id,
                topic_speakers.c["items"],
                topic_speakers.c.insights,
                topic_speakers.c.rank,
            )
            .select_from(
                topic_speakers.join(t, t.c.entity_id == topic_speakers.c.topic_id).join(
                    p, p.c.entity_id == topic_speakers.c.person_id
                )
            )
            .where(topic_speakers.c.build_id == build_id)
            .order_by(t.c.natural_id, topic_speakers.c.rank)
        )
    ]


def test_topic_speakers_attribute_each_insight_to_its_first_quotes_speaker(
    conn: Connection,  # noqa: F811
) -> None:
    # cil_queries.topics_perspectives on rows, one topic, unscoped (database, 2026-11-27).
    c = Corpus(conn)
    c.e["person:bob-2"] = _one(
        conn,
        entities,
        natural_id="person:bob-2",
        type="person",
        label="Bob",
        normalized_label="bob",
        canonical_id=c.e["person:bob"],
    )
    c.entity("person:speaker-03")
    d2 = c.items["2"]
    # n1 (topic:ai, item 1): the fixture's q1 by bob is its first quote (ord 0); ann's later
    # quote does not take it.
    c.quote(c.items["1"], "person:ann", c.n1, "a1")
    # n3 (topic:ai-2, which is topic:ai; item 2): first quote by bob-2, so bob again.
    c.quote(d2, "person:bob-2", c.n3, "b3")
    # An insight about topic:other first spoken by ann, and one by a diarization voice.
    other = c.insight("o1", d2, 3, about=["topic:other"])
    c.quote(d2, "person:ann", other, "a-o1")
    voice = c.insight("o2", d2, 4, about=["topic:other"])
    c.quote(d2, "person:speaker-03", voice, "s-o2")
    # Not counted: a hidden insight's quote.
    c.quote(d2, "person:ann", c.n5, "a5")
    built = projections.build_in(conn)
    assert _speakers(conn, built.build_id) == [
        ("topic:ai", "person:bob", 2, 2, 1),
        ("topic:other", "person:ann", 1, 1, 1),
    ]
    assert built.stats["topic_speakers"] == 2


def test_topic_speakers_rank_by_insights_then_the_speakers_natural_id(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    c.entity("person:abe")
    d2 = c.items["2"]
    # topic:other: abe and ann one insight each; the tie goes to person:abe.
    for n, person in (("x1", "person:ann"), ("x2", "person:abe")):
        insight = c.insight(n, d2, 5 + len(n), about=["topic:other"])
        c.quote(d2, person, insight, n)
    built = projections.build_in(conn)
    other = [r for r in _speakers(conn, built.build_id) if r[0] == "topic:other"]
    assert other == [
        ("topic:other", "person:abe", 1, 1, 1),
        ("topic:other", "person:ann", 1, 1, 2),
    ]


def article(c: Corpus, n: str, *, served: int = 1, audience: str = "public") -> tuple[int, int]:
    """A news article (with its transcript document) on a news source of its own, to set beside
    the corpus's podcast episodes."""
    source = c.conn.execute(
        select(sources.c.source_id).where(sources.c.natural_id == "news:s")
    ).scalar_one_or_none()
    if source is None:
        source = _one(
            c.conn,
            sources,
            natural_id="news:s",
            content_type="news_article",
            title="The Paper",
            audience="public",
        )
    published = datetime(2026, 11, 18, 9, 0, tzinfo=timezone.utc)
    item = _one(
        c.conn,
        content_items,
        natural_id=f"article:{n}",
        slug=f"slug-article-{n}",
        source_id=source,
        external_item_id=f"ext-article-{n}",
        content_type="news_article",
        title=f"Article {n}",
        published_at=published,
        served=served,
        unusable=not served,
        audience=audience,
    )
    document = _one(c.conn, documents, item_id=item, kind="transcript", variant="cleaned")
    c._published[item] = published
    return item, document


def _types(c: Corpus, build_id: int) -> dict[str, dict[str, tuple[int, int]]]:
    """``{entity: {content_type: (items, insights)}}`` of a build's ``entity_type_counts``."""
    names = {v: k for k, v in c.e.items()}
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for r in c.conn.execute(
        select(entity_type_counts).where(entity_type_counts.c.build_id == build_id)
    ).mappings():
        out.setdefault(names[r["entity_id"]], {})[r["content_type"]] = (r["items"], r["insights"])
    return out


def test_an_entity_on_an_episode_and_an_article_has_a_row_per_type_that_sum_to_its_totals(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    a_item, a_doc = article(c, "a")
    c.mention(a_item, "topic:ai-2")
    c.insight("a1", (a_item, a_doc), 0, about=["topic:ai"])
    built = projections.build_in(conn)
    types = _types(c, built.build_id)
    # The corpus's own: topic:ai is on episodes 1 and 2 with insights n1 and n3; the article adds
    # one item (written under the merged spelling) and one insight, under the canonical id.
    assert types["topic:ai"] == {"podcast_episode": (2, 2), "news_article": (1, 1)}
    assert types["person:ann"] == {"podcast_episode": (1, 1)}
    totals = _by_natural(c, entity_item_counts, built.build_id)
    assert totals["topic:ai"] == (3, 3)
    for name, per_type in types.items():
        assert tuple(sum(v[k] for v in per_type.values()) for k in (0, 1)) == totals[name]
    assert built.stats["entity_type_counts"] == 3


def test_an_item_in_review_or_unserved_counts_under_no_type(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    review, review_doc = article(c, "r", audience="review")
    unserved, unserved_doc = article(c, "u", served=0)
    for item, doc, n in ((review, review_doc, "r1"), (unserved, unserved_doc, "u1")):
        c.mention(item, "topic:other")
        c.insight(n, (item, doc), 0, about=["topic:other"])
    built = projections.build_in(conn)
    assert "topic:other" not in _types(c, built.build_id)
    assert "topic:other" not in _by_natural(c, entity_item_counts, built.build_id)


def test_an_insight_counts_under_the_type_of_its_item_with_no_item_edge(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    item, doc = article(c, "i")
    c.entity("topic:only")
    c.insight("i1", (item, doc), 0, about=["topic:only"])
    built = projections.build_in(conn)
    assert _types(c, built.build_id)["topic:only"] == {"news_article": (0, 1)}
    assert _by_natural(c, entity_item_counts, built.build_id)["topic:only"] == (0, 1)


def test_the_type_rows_of_every_entity_sum_to_its_counts_row(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    item, doc = article(c, "s")
    c.mention(item, "person:ann")
    c.insight("s1", (item, doc), 0, people=["person:ann"])
    built = projections.build_in(conn)
    types = _types(c, built.build_id)
    for name, totals in _by_natural(c, entity_item_counts, built.build_id).items():
        got = tuple(sum(v[k] for v in types.get(name, {}).values()) for k in (0, 1))
        assert got == totals, name
