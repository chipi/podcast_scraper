"""The CIL intents (plan row 19): a person's insights and brief, a topic's weekly arc, the episodes
that name an entity and an item's identity partition by source. One statement each (two for the
brief), the visibility rule of ``graph._insight_ok``, canonical ids throughout."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.graph import first_speaker, insight_shown
from podcast_scraper.db.schema import (
    content_items,
    enrichment_outputs,
    entities,
    insights,
    item_nodes,
    person_roles,
)
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import _one, Corpus, T0
from tests.unit.podcast_scraper.db.test_db_intents import _enrichment_build, _statements


def _alias_of(c: Corpus, natural_id: str, of: str) -> int:
    entity = c.entity(natural_id)
    c.conn.execute(
        update(entities).where(entities.c.entity_id == entity).values(canonical_id=c.e[of])
    )
    return entity


def _sentiment(c: Corpus, item: int, rows: list[tuple[str, float, str]], build: int) -> None:
    c.conn.execute(
        insert(enrichment_outputs).values(
            build_id=build,
            enricher_id="insight_sentiment",
            scope="episode",
            item_id=item,
            output={
                "insights": [
                    {"insight_id": f"insight:{n}", "compound": compound, "label": label}
                    for n, compound, label in rows
                ]
            },
        )
    )


def _week(when: Any) -> str:
    iso = when.isocalendar()
    return f"{iso[0]:04d}-W{iso[1]:02d}"


# --- A. topic_insights(speaker=) ---------------------------------------------------------------


def test_topic_insights_keep_those_a_person_spoke_by_the_canonical_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    _alias_of(c, "person:bob-2", "person:bob")
    c.quote(c.items["2"], "person:bob-2", c.n3, "a3")
    c.quote(c.items["2"], "person:ann", c.n3, "a4")
    # A quote of a superseded document is no longer a supporting quote.
    c.quote(c.stale, "person:ann", c.n1, "old")
    with _statements(conn) as seen:
        by_bob = intents.topic_insights(
            conn, ["topic:ai"], speaker="person:bob-2", viewer=Viewer.ADMIN
        )
    assert len(seen) == 1
    assert [r["natural_id"] for r in by_bob] == ["insight:n1", "insight:n3"]
    # Plan row 22 H1: an insight is its first quote's speaker's. n3's first quote is bob-2's, so
    # ann's later quote does not make it hers (it did when any quote counted).
    assert (
        intents.topic_insights(conn, ["topic:ai"], speaker="person:ann", viewer=Viewer.ADMIN) == []
    )
    assert (
        intents.topic_insights(conn, ["topic:ai"], speaker="person:nobody", viewer=Viewer.ADMIN)
        == []
    )
    assert (
        intents.topic_insights(
            conn, ["topic:ai"], ["question"], speaker="person:bob", viewer=Viewer.ADMIN
        )
        == []
    )
    assert len(intents.topic_insights(conn, ["topic:ai"], viewer=Viewer.ADMIN)) == 2
    conn.rollback()


def test_topic_insights_order_topics_by_code_point_whatever_the_database_collation(
    conn: Connection,  # noqa: F811
) -> None:
    """A chunking caller (Common's ``cil_rows.topic_insights``) re-sorts topics in Python, which
    orders by code point; one call must give the same order, not the database collation's. Under
    en_US.utf8 punctuation is ignored first, so ``topic:ab`` sorts before ``topic:a-c`` (row 31)."""
    c = Corpus(conn)
    topics = ["topic:a-c", "topic:ab", "topic:a-b"]
    for n, topic in enumerate(topics):
        c.entity(topic)
        c.insight(f"p{n}", c.items["1"], 10 + n, about=[topic])
    rows = intents.topic_insights(conn, topics, viewer=Viewer.ADMIN)
    assert list(dict.fromkeys(r["topic_id"] for r in rows)) == sorted(topics)
    assert sorted(topics) == ["topic:a-b", "topic:a-c", "topic:ab"]
    conn.rollback()


def test_topic_perspective_takes_are_read_in_fetches(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The warm's rising-topic quotes read 96 topics' takes as one statement: 43,881 rows, 21 MB,
    1.4 s on the server, and with 10 or 30 CPU-bound threads in the client the 5 s
    statement_timeout cancelled it 4 times of 4, skipping the warm step. In FETCHes of a cursor
    the same read finished 6 times of 6 with the same rows (rhx_clone_rebuild4, 2026-12-26)."""
    from podcast_scraper.db import engines

    c = Corpus(conn)
    c.entity("topic:law")
    c.insight("law", c.items["2"], 6, about=["topic:law"])
    fetched: list[int] = []
    read = engines.bulk_rows

    def counted(conn: Any, statement: Any, **kw: Any) -> list[tuple[Any, ...]]:
        rows = read(conn, statement, **kw)
        fetched.append(len(rows))
        return rows

    monkeypatch.setattr(engines, "bulk_rows", counted)
    rows = intents.topic_perspective_takes(conn, ["topic:law"], viewer=Viewer.ADMIN)
    assert [r["natural_id"] for r in rows] == ["insight:law"]
    assert fetched == [1]


def test_topic_perspective_takes_say_which_asked_topics_each_insight_is_about(
    conn: Connection,  # noqa: F811
) -> None:
    """Database's review R10: ``about`` holds the asked ids whose canonical each insight is about,
    sorted, so a caller asking for many topics in one statement can group the takes per topic.
    Two written ids of one canonical are each named; the rest of each row is unchanged."""
    c = Corpus(conn)
    conn.execute(
        update(entities)
        .where(entities.c.entity_id == c.e["topic:ai-2"])
        .values(canonical_id=c.e["topic:ai"])
    )
    c.entity("topic:law")
    c.insight("both", c.items["1"], 5, about=["topic:ai-2", "topic:law"])
    c.insight("law", c.items["2"], 6, about=["topic:law"])
    asked = ["topic:law", "topic:ai", "topic:ai-2"]
    with _statements(conn) as seen:
        rows = intents.topic_perspective_takes(conn, asked, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    ai = ["topic:ai", "topic:ai-2"]
    assert {r["natural_id"]: r["about"] for r in rows} == {
        "insight:n1": ai,
        "insight:n3": ai,
        "insight:both": ai + ["topic:law"],
        "insight:law": ["topic:law"],
    }
    alone = intents.topic_perspective_takes(conn, ["topic:law"], viewer=Viewer.ADMIN)
    assert sorted(r["natural_id"] for r in alone) == ["insight:both", "insight:law"]
    assert {r["natural_id"]: r["about"] for r in alone}["insight:both"] == ["topic:law"]
    columns = {
        "item_natural_id",
        "has_gi",
        "insight_id",
        "natural_id",
        "item_id",
        "salience",
        "routing_tag",
        "position_hint",
        "quotes",
        "attributed",
        "translated_from",
        "about",
    }
    assert {k for r in rows for k in r} == columns
    conn.rollback()


# --- B. topic_arc -----------------------------------------------------------------------------


def test_topic_arc_is_the_weekly_volume_and_sentiment_mix_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    one, two, old = c.items["1"][0], c.items["2"][0], c.items["old"][0]
    c.insight("x1", c.items["1"], 5, about=["topic:ai"])
    c.insight("o1", c.items["old"], 0, about=["topic:ai-2"])
    undated = c.item("undated", T0)
    conn.execute(
        update(content_items).where(content_items.c.item_id == undated[0]).values(published_at=None)
    )
    c.insight("u1", undated, 0, about=["topic:ai"])
    live = _enrichment_build(conn, "insight_sentiment")
    retired = _enrichment_build(conn, "insight_sentiment", state="retired")
    _sentiment(c, one, [("n1", -0.5, "negative"), ("x1", 0.25, "positive")], live)
    _sentiment(c, old, [("o1", 0.9, "positive")], live)
    _sentiment(c, two, [("n3", -0.9, "negative")], retired)
    with _statements(conn) as seen:
        arc = intents.topic_arc(conn, "topic:ai-2", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    week_one, week_old = _week(c._published[one]), _week(c._published[old])
    assert week_one == _week(c._published[two]) != week_old
    assert arc == [
        {
            "week": week_old,
            "volume": 1,
            "negative": 0,
            "neutral": 0,
            "positive": 1,
            "avg_compound": 0.9,
        },
        {
            "week": week_one,
            "volume": 3,
            "negative": 1,
            "neutral": 1,
            "positive": 1,
            "avg_compound": round((-0.5 + 0.25 + 0.0) / 3, 4),
        },
    ]
    assert [
        r["volume"] for r in intents.topic_arc(conn, "topic:ai", ["claim"], viewer=Viewer.ADMIN)
    ] == [1, 3]
    assert intents.topic_arc(conn, "topic:ai", ["question"], viewer=Viewer.ADMIN) == []
    assert intents.topic_arc(conn, "topic:ai", [], viewer=Viewer.ADMIN) == []
    assert intents.topic_arc(conn, "topic:missing", viewer=Viewer.ADMIN) == []
    conn.rollback()


# --- C. person_brief --------------------------------------------------------------------------


def test_person_brief_is_the_persons_insights_and_quotes_in_two_statements(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    _alias_of(c, "person:bob-2", "person:bob")
    c.quote(c.items["2"], "person:bob-2", c.n3, "a3")
    c.tag(c.n1, "topic:ai-2", "ABOUT")
    c.tag(c.n1, "person:ann", "ABOUT")
    c.tag(c.n1, "topic:other", "ABOUT")
    c.quote(c.stale, "person:bob", c.n1, "old")
    with _statements(conn) as seen:
        brief = intents.person_brief(conn, "person:bob-2", viewer=Viewer.ADMIN)
    assert len(seen) == 2
    assert brief["canonical"] == "person:bob"
    got = brief["insights"]
    # Oldest item first: item 2 (n3) before item 1 (n1).
    assert [(r["natural_id"], r["item_natural_id"]) for r in got] == [
        ("insight:n3", "episode:2"),
        ("insight:n1", "episode:1"),
    ]
    assert got[0]["published_at"] < got[1]["published_at"]
    assert {"rank", "salience", "quotes", "mentions", "attributed", "topics"} <= set(got[0])
    # ABOUT topics, deduped on the canonical, labelled as everywhere else.
    assert got[0]["topics"] == [{"natural_id": "topic:ai", "label": "Topic:Ai"}]
    assert got[1]["topics"] == [
        {"natural_id": "topic:ai", "label": "Topic:Ai"},
        {"natural_id": "topic:other", "label": "Topic:Other"},
    ]
    quotes = brief["quotes"]
    assert [(q["natural_id"], q["item_natural_id"]) for q in quotes] == [
        ("quote:a3", "episode:2"),
        ("quote:1", "episode:1"),
    ]
    assert quotes[0]["speaker_natural_id"] == "person:bob"
    assert quotes[0]["speaker"] == "Person:Bob"
    assert {"text", "start_ms", "start_seq", "start_offset", "published_at"} <= set(quotes[0])
    conn.rollback()


def test_person_brief_keeps_the_insights_first_speaker_gives_every_shown_insight(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    _alias_of(c, "person:bob-2", "person:bob")
    c.quote(c.items["2"], "person:bob-2", c.n3, "a3")
    c.quote(c.items["1"], "person:ann", c.n1, "second")
    c.quote(c.stale, "person:ann", c.n2, "stale")
    c.quote(c.stale, "person:bob", c.n1, "old")
    i = insights.alias("i")
    for person in ("person:bob-2", "person:bob", "person:ann", "org:acme", "person:nobody"):
        before = set(
            conn.execute(
                select(i.c.natural_id).where(
                    insight_shown(i, viewer=Viewer.ADMIN),
                    first_speaker(i) == intents._canonical_of(person),
                )
            ).scalars()
        )
        brief = intents.person_brief(conn, person, viewer=Viewer.ADMIN)
        assert {r["natural_id"] for r in brief["insights"]} == before, person
    assert {
        r["natural_id"]
        for r in intents.person_brief(conn, "person:bob", viewer=Viewer.ADMIN)["insights"]
    } == {
        "insight:n1",
        "insight:n3",
    }
    assert intents.person_brief(conn, "person:ann", viewer=Viewer.ADMIN)["insights"] == []
    conn.rollback()


def test_person_brief_of_a_person_with_nothing_or_nobody(conn: Connection) -> None:  # noqa: F811
    Corpus(conn)
    assert intents.person_brief(conn, "person:ann", viewer=Viewer.ADMIN) == {
        "canonical": "person:ann",
        "insights": [],
        "quotes": [],
    }
    assert intents.person_brief(conn, "person:nobody", viewer=Viewer.ADMIN) == {
        "canonical": None,
        "insights": [],
        "quotes": [],
    }
    conn.rollback()


# --- D. entity_episodes -----------------------------------------------------------------------


def test_entity_episodes_are_the_shown_items_newest_first_with_the_total_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    one, two, three = c.items["1"][0], c.items["2"][0], c.items["3"][0]
    undated = c.item("u", T0)[0]
    conn.execute(
        update(content_items).where(content_items.c.item_id == undated).values(published_at=None)
    )
    c._published[undated] = None
    c.mention(undated, "topic:ai")
    withheld = c.item("w", T0)[0]
    conn.execute(
        update(content_items)
        .where(content_items.c.item_id == withheld)
        .values(withheld=True, served=0)
    )
    c.mention(withheld, "topic:ai")
    with _statements(conn) as seen:
        rows = intents.entity_episodes(conn, "topic:ai-2", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    # topic:ai-2 is topic:ai's alias; item 3 is not served; the withheld one is not shown.
    assert [(r["item_id"], r["natural_id"], r["total"]) for r in rows] == [
        (one, "episode:1", 3),
        (two, "episode:2", 3),
        (undated, "episode:u", 3),
    ]
    assert rows[0]["published_at"] > rows[1]["published_at"] and rows[2]["published_at"] is None
    page = intents.entity_episodes(conn, "topic:ai", limit=1, viewer=Viewer.ADMIN)
    assert [(r["item_id"], r["total"]) for r in page] == [(one, 3)]
    assert three not in [r["item_id"] for r in rows]
    assert (
        intents.entity_episodes(
            conn, "topic:ai", content_types={"news_article"}, viewer=Viewer.ADMIN
        )
        == []
    )
    assert intents.entity_episodes(conn, "topic:missing", viewer=Viewer.ADMIN) == []
    with pytest.raises(ValueError):
        intents.entity_episodes(conn, "topic:ai", limit=0, viewer=Viewer.ADMIN)
    conn.rollback()


def test_entity_episodes_of_a_person_add_the_items_they_host_or_guest(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    one, two = c.items["1"][0], c.items["2"][0]
    got = intents.entity_episodes(conn, "person:bob", viewer=Viewer.ADMIN)
    assert [r["item_id"] for r in got] == [one, two]
    # ann is mentioned in item 1 (item_entities) and also its guest: one row.
    conn.execute(
        insert(person_roles).values(item_id=one, person_id=c.e["person:ann"], role="guest")
    )
    ann = intents.entity_episodes(conn, "person:ann", viewer=Viewer.ADMIN)
    assert [(r["item_id"], r["total"]) for r in ann] == [(one, 1)]
    conn.rollback()


# --- E. item_identity_partition ---------------------------------------------------------------


def test_item_identity_partition_counts_canonical_entities_by_source_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    one, two = c.items["1"][0], c.items["2"][0]
    # The KG holds the topic under both of its written ids: one canonical, counted once.
    for position, name in enumerate(["topic:ai-2", "person:bob", "org:acme", "topic:ai"]):
        _one(conn, item_nodes, item_id=one, entity_id=c.e[name], position=position)
    # n1 is about topic:ai (the KG holds it as topic:ai-2), q1 is spoken by bob, n2 mentions ann
    # (GI only). n4, on the superseded document, is about topic:ai too and counts for nothing.
    c.tag(c.n4, "topic:other", "ABOUT")
    with _statements(conn) as seen:
        got = intents.item_identity_partition(conn, [one, two, one], viewer=Viewer.ADMIN)
    assert len(seen) == 1
    zero = {"kg_only": 0, "gi_only": 0, "both": 0}
    # Item 2 has no KG; its n3 is about topic:ai-2.
    assert got[two] == {
        "topic": {"kg_only": 0, "gi_only": 1, "both": 0},
        **{t: zero for t in ("person", "org", "object")},
    }
    assert got[one] == {
        "topic": {"kg_only": 0, "gi_only": 0, "both": 1},
        "person": {"kg_only": 0, "gi_only": 1, "both": 1},
        "org": {"kg_only": 1, "gi_only": 0, "both": 0},
        "object": zero,
    }
    assert intents.item_identity_partition(conn, [], viewer=Viewer.ADMIN) == {}
    conn.rollback()


def test_a_quote_speaker_is_a_gi_identity(conn: Connection) -> None:  # noqa: F811
    c = Corpus(conn)
    one = c.items["1"][0]
    # q1 (bob speaks n1) and n2's mention of ann: two persons, neither in a KG.
    got = intents.item_identity_partition(conn, [one], viewer=Viewer.ADMIN)
    assert got[one]["person"] == {"kg_only": 0, "gi_only": 2, "both": 0}
    conn.rollback()


def test_a_host_with_no_quote_or_mention_is_kg_only_a_role_is_not_gi_evidence(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    two = c.items["2"][0]
    host = c.entity("person:host-h")
    _one(conn, item_nodes, item_id=two, entity_id=host, position=0)
    conn.execute(insert(person_roles).values(item_id=two, person_id=host, role="host"))
    got = intents.item_identity_partition(conn, [two], viewer=Viewer.ADMIN)
    assert got[two]["person"] == {"kg_only": 1, "gi_only": 0, "both": 0}
    conn.rollback()
