"""The decision intents (plan row 16, architecture review 2026-11-30): each decision about the
corpus is made once, in the data layer. One test per rule; the rules that change what a surface
served before were written red first."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import insert, select, text, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import graph, intents, projections
from podcast_scraper.db.importers.corpus_documents import (
    ANALYSIS,
    PLAYBACK,
    READING,
    variant_for,
)
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_ids,
    cluster_members,
    clusters,
    entities,
    identity_clusters,
    insights,
    item_entities,
    item_nodes,
    person_rankings,
    person_roles,
)
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _build,
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_graph import _one, Corpus
from tests.unit.podcast_scraper.db.test_db_intents import (
    _insight,
    _named,
    _quote,
    _segment,
    _statements,
    _typed,
)

# --- shown_label (D2.2) -----------------------------------------------------------------------


def _people(conn: Connection) -> tuple[int, int, int]:  # noqa: F811
    """A canonical person, an alias of it, and a published build naming the canonical."""
    canon = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "ada", canonical_id=canon)
    build = _build(conn, "published")
    conn.execute(
        insert(identity_clusters).values(_named(build, canon, "Ada, Countess", {"rule": "t"}))
    )
    return canon, alias, build


def test_shown_label_is_the_published_display_name_of_the_canonical_else_its_label(
    conn: Connection,  # noqa: F811
) -> None:
    canon, alias, _ = _people(conn)
    plain = _typed(conn, "topic:rome", "topic", "Rome")
    roma = _typed(conn, "topic:roma", "topic", "Roma", canonical_id=plain)
    with _statements(conn) as seen:
        got = intents.shown_label(conn, [alias, canon, roma, plain, alias])
    assert len(seen) == 1
    # An alias shows its canonical's published name; a canonical with no published cluster
    # shows its own label, and an alias of it the canonical's, never its own spelling.
    assert got == {
        alias: "Ada, Countess",
        canon: "Ada, Countess",
        roma: "Rome",
        plain: "Rome",
    }
    assert intents.shown_label(conn, []) == {}
    conn.rollback()


def test_shown_label_uses_a_display_name_only_where_it_is_a_decided_display(
    conn: Connection,  # noqa: F811
) -> None:
    """Operator, 2026-11-28 ("match files"): a cluster's display_name with no display_evidence
    is the ledger's default spelling, not a decided display; the canonical's label shows."""
    undecided = _typed(conn, "person:x", "person", "X")
    decided = _typed(conn, "person:y", "person", "Y")
    topic = _typed(conn, "topic:t", "topic", "Tea Time")
    build = _build(conn, "published")
    conn.execute(
        insert(identity_clusters).values(
            [
                _named(build, undecided, "Prof X", {}),
                _named(build, decided, "Prof Y", {"rule": "title"}),
                _named(build, topic, "Tea time.", {}, scope="topic"),
            ]
        )
    )
    assert intents.shown_label(conn, [undecided, decided, topic]) == {
        undecided: "X",
        decided: "Prof Y",
        topic: "Tea Time",
    }
    conn.rollback()


def test_shown_label_ignores_a_build_that_is_not_published(
    conn: Connection,  # noqa: F811
) -> None:
    canon = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "ada", canonical_id=canon)
    old = _build(conn, "retired")
    conn.execute(insert(identity_clusters).values(_named(old, canon, "Old Name", {})))
    assert intents.shown_label(conn, [alias]) == {alias: "Ada Lovelace"}
    conn.rollback()


def test_one_person_has_one_label_on_every_intent(conn: Connection) -> None:  # noqa: F811
    """D2.2: item_entities_of, item_insights (a quote's speaker), top_persons and a cluster's
    members each used their own rule; all four show shown_label's."""
    c = Corpus(conn)
    bob = c.e["person:bob"]
    bob_2 = _one(
        conn,
        entities,
        natural_id="person:bob-2",
        type="person",
        label="bob",
        normalized_label="bob",
        canonical_id=bob,
    )
    build = _build(conn, "published")
    conn.execute(
        insert(identity_clusters).values(_named(build, bob, "Robert Bobson", {"rule": "t"}))
    )
    item, _ = c.items["1"]
    conn.execute(
        text("UPDATE corpus.evidence SET speaker_id = :s WHERE natural_id = 'quote:1'"),
        {"s": bob_2},
    )
    conn.execute(
        text("INSERT INTO corpus.person_roles (item_id, person_id, role) VALUES (:i, :p, 'guest')"),
        {"i": item, "p": bob_2},
    )
    c.quote(c.items["1"], "person:bob", c.n1, "z1")
    built = projections.build_in(conn)
    assert built.stats["person_rankings"] >= 1

    people = [
        r for r in intents.item_entities_of(conn, [item]) if r["natural_id"] == "person:bob-2"
    ]
    assert {r["label"] for r in people} == {"Robert Bobson"}
    # Plan row 22 (M3, M5): the row also names the group, its shown label and whether the entity
    # is an unresolved voice (the canonical's ``placeholder``) or a filler topic (the written
    # entity's ``filler``), so no reader re-derives either.
    assert {
        (r["canonical_id"], r["shown_label"], r["placeholder"], r["filler"]) for r in people
    } == {("person:bob", "Robert Bobson", False, False)}
    conn.execute(update(entities).where(entities.c.entity_id == bob).values(placeholder=True))
    conn.execute(update(entities).where(entities.c.entity_id == bob_2).values(filler=True))
    flagged = [
        r for r in intents.item_entities_of(conn, [item]) if r["natural_id"] == "person:bob-2"
    ]
    assert {(r["placeholder"], r["filler"]) for r in flagged} == {(True, True)}
    conn.execute(
        update(entities)
        .where(entities.c.entity_id.in_([bob, bob_2]))
        .values(placeholder=False, filler=False)
    )
    quoted = intents.item_insights(conn, [item], viewer=Viewer.ADMIN)
    speakers = {q["speaker"] for r in quoted for q in r["quotes"] if q["speaker"]}
    assert speakers == {"Robert Bobson"}
    ranked = {p["natural_id"]: p["label"] for p in intents.top_persons(conn)["persons"]}
    assert ranked["person:bob"] == "Robert Bobson"

    cb = _one(conn, cluster_builds, rule_version="test/1", state="published")
    theme = _one(conn, cluster_ids, kind="theme", natural_id="tc:t")
    conn.execute(
        insert(clusters).values(build_id=cb, cluster_id=theme, kind="theme", label="T", position=0)
    )
    conn.execute(
        insert(cluster_members).values(build_id=cb, cluster_id=theme, entity_id=c.e["topic:ai-2"])
    )
    # A one-topic theme is not served (plan row 30 M4); the stored read labels its member.
    [cluster] = intents._clusters(conn, "theme", None, shown=False, viewer=Viewer.ADMIN)
    # The member's written id is topic:ai-2 ("AI again"); its canonical topic:ai shows "Topic:Ai".
    assert [m["label"] for m in cluster["members"]] == ["Topic:Ai"]
    conn.rollback()


# --- variant_for (D1.3) -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("purpose", "variants", "language", "expected"),
    [
        (ANALYSIS, {"raw", "adfree", "en"}, "de", "adfree"),
        (ANALYSIS, {"raw", "adfree"}, None, "adfree"),
        (ANALYSIS, {"raw", "en"}, "de", "en"),
        (ANALYSIS, {"raw", "en"}, "en", "raw"),
        (ANALYSIS, {"raw", "en"}, None, "raw"),
        (ANALYSIS, {"raw"}, "de", "raw"),
        (ANALYSIS, {"en"}, "de", "en"),
        (ANALYSIS, {"cleaned"}, None, None),
        (ANALYSIS, set(), None, None),
        (PLAYBACK, {"raw", "adfree", "en"}, "de", "raw"),
        (PLAYBACK, {"adfree"}, None, None),
        (PLAYBACK, set(), None, None),
        (READING, {"raw", "adfree", "en"}, "de", "en"),
        (READING, {"raw", "adfree"}, "de", "raw"),
        (READING, {"raw", "adfree", "en"}, "en", "raw"),
        (READING, {"adfree"}, None, "adfree"),
        (READING, {"cleaned"}, None, None),
        (READING, set(), None, None),
    ],
)
def test_variant_for_orders_the_variants_by_what_the_reader_is_for(
    purpose: str, variants: set[str], language: Any, expected: Any
) -> None:
    assert variant_for(purpose, variants, language) == expected


def test_variant_for_refuses_a_purpose_it_does_not_know() -> None:
    with pytest.raises(ValueError, match="purpose"):
        variant_for("browsing", {"raw"}, None)


def test_item_segments_default_to_the_variant_variant_for_names_per_item(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    ad = _item(conn, source, "ad", language="en")
    plain = _item(conn, source, "plain", language="en")
    foreign = _item(conn, source, "foreign", language="de")
    raw_ad = _document(conn, ad, variant="raw")
    free = _document(conn, ad, variant="adfree")
    raw_plain = _document(conn, plain, variant="raw")
    raw_de = _document(conn, foreign, variant="raw")
    english = _document(conn, foreign, variant="en")
    for item, document, body in (
        (ad, raw_ad, "ad raw"),
        (ad, free, "ad free"),
        (plain, raw_plain, "plain raw"),
        (foreign, raw_de, "de raw"),
        (foreign, english, "de english"),
    ):
        _segment(conn, item, document, 0, text=body)
    with _statements(conn) as seen:
        analysis = intents.item_segments(conn, [ad, plain, foreign])
    assert len(seen) == 2
    assert sorted((r["item_id"], r["text"]) for r in analysis) == sorted(
        [(ad, "ad free"), (plain, "plain raw"), (foreign, "de english")]
    )
    playback = intents.item_segments(conn, [ad, plain, foreign], purpose=PLAYBACK)
    assert sorted((r["item_id"], r["text"]) for r in playback) == sorted(
        [(ad, "ad raw"), (plain, "plain raw"), (foreign, "de raw")]
    )
    reading = intents.item_segments(conn, [ad, plain, foreign], purpose=READING)
    assert sorted((r["item_id"], r["text"]) for r in reading) == sorted(
        [(ad, "ad raw"), (plain, "plain raw"), (foreign, "de english")]
    )
    assert intents.served_variant(conn, foreign, READING) == "en"
    assert intents.served_variant(conn, ad, ANALYSIS) == "adfree"
    assert intents.served_variant(conn, ad, PLAYBACK) == "raw"
    assert intents.served_variant(conn, 0, READING) is None
    # Database's review R9: Player batches its highlights re-anchor on the public name.
    with _statements(conn) as seen:
        served = intents.served_variants_of(conn, [ad, plain, foreign, 0])
    assert len(seen) == 1
    assert served == {
        ad: ("en", {"raw": raw_ad, "adfree": free}),
        plain: ("en", {"raw": raw_plain}),
        foreign: ("de", {"raw": raw_de, "en": english}),
    }
    assert intents._served_variants_of is intents.served_variants_of
    explicit = intents.item_segments(conn, [ad], "raw")
    assert [r["text"] for r in explicit] == ["ad raw"]
    with pytest.raises(ValueError, match="purpose"):
        intents.item_segments(conn, [ad], purpose="browsing")
    conn.rollback()


# --- insight visibility (D5.1) ----------------------------------------------------------------


def test_item_insights_leave_out_what_routing_dropped(conn: Connection) -> None:  # noqa: F811
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    kept = _insight(conn, item, doc, "kept", 1, routing_tag="surface")
    linked = _insight(conn, item, doc, "linked", 2, routing_tag="connect")
    dropped = _insight(conn, item, doc, "dropped", 3, routing_tag="drop")
    for n, insight in (("k", kept), ("l", linked), ("d", dropped)):
        _quote(conn, item, doc, n, insight, 1)
    got = [r["insight_id"] for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)]
    assert got == [kept, linked]
    conn.rollback()


def test_every_reader_names_the_first_quotes_speaker(conn: Connection) -> None:  # noqa: F811
    """Plan row 22 H1: one attribution rule (``graph.first_speaker``). An insight quoted first by
    ann and then twice by bob is ann's in the speaker filters, ``topic_speakers`` and
    ``person_rankings``; before, the filters and the rankings took any quote and named bob too."""
    c = Corpus(conn)
    doc = c.items["2"]
    x = c.insight("x", doc, 7, about=["topic:other"])
    c.quote(doc, "person:ann", x, "xa")
    c.quote(doc, "person:bob", x, "xb1")
    c.quote(doc, "person:bob", x, "xb2")
    assert (
        conn.execute(
            select(graph.first_speaker(insights)).where(insights.c.insight_id == x)
        ).scalar_one()
        == c.e["person:ann"]
    )
    by = {
        who: [
            r["insight_id"]
            for r in intents.topic_insights(conn, ["topic:other"], speaker=who, viewer=Viewer.ADMIN)
        ]
        for who in ("person:ann", "person:bob")
    }
    assert by == {"person:ann": [x], "person:bob": []}
    projections.build_in(conn)
    speakers = (
        conn.execute(
            text(
                "SELECT p.natural_id FROM corpus.topic_speakers s"
                " JOIN corpus.entities p ON p.entity_id = s.person_id"
                " JOIN corpus.entities t ON t.entity_id = s.topic_id"
                " WHERE t.natural_id = 'topic:other'"
            )
        )
        .scalars()
        .all()
    )
    assert speakers == ["person:ann"]
    ranked: dict[str, int] = dict(
        conn.execute(
            text(
                "SELECT p.natural_id, r.insights FROM corpus.person_rankings r"
                " JOIN corpus.entities p ON p.entity_id = r.entity_id"
            )
        ).all()
    )
    assert ranked.get("person:ann") == 1
    # bob speaks the first quote of n1 only (quote:1); x is not his.
    assert ranked.get("person:bob") == 1
    conn.rollback()


def test_item_insights_say_which_insights_the_panel_surfaces_as_commons_fallback_does(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 22: ``surfaced`` is the Knowledge panel's rule, exactly as Common's
    ``insights_from_gi(unattributed_fallback=True)`` and Player's filter give it today: an
    attributed insight is surfaced; an unattributed one (``connect``) only in an item with no
    attributed one, and never an advert read or a tier below USEFUL."""
    source = _source(conn)
    named = _item(conn, source, "named", served=1)
    unnamed = _item(conn, source, "unnamed", served=1)
    d1, d2 = _document(conn, named), _document(conn, unnamed)
    kept = _insight(conn, named, d1, "kept", 1, routing_tag="surface")
    beside = _insight(conn, named, d1, "beside", 3, routing_tag="connect", tier=3)
    fallback = _insight(conn, unnamed, d2, "fallback", 1, routing_tag="connect", tier=3)
    advert = _insight(
        conn, unnamed, d2, "advert", 2, routing_tag="connect", speaker_voice_type="commercial"
    )
    low = _insight(conn, unnamed, d2, "low", 3, routing_tag="connect", tier=1)
    untiered = _insight(conn, unnamed, d2, "untiered", 4, routing_tag="connect")
    for n, (item, doc, insight) in enumerate(
        (
            (named, d1, kept),
            (named, d1, beside),
            (unnamed, d2, fallback),
            (unnamed, d2, advert),
            (unnamed, d2, low),
            (unnamed, d2, untiered),
        )
    ):
        _quote(conn, item, doc, f"s{n}", insight, 1)
    got = {
        r["insight_id"]: r["surfaced"]
        for r in intents.item_insights(conn, [named, unnamed], viewer=Viewer.ADMIN)
    }
    assert got == {
        kept: True,
        beside: False,
        fallback: True,
        advert: False,
        low: False,
        untiered: True,
    }
    conn.rollback()


def test_insights_read_by_natural_id_are_item_insights_rows_judged_over_their_whole_item(
    conn: Connection,  # noqa: F811
) -> None:
    """Database's review R1: a page of topic perspectives reads only the insights it shows, and
    each is the row ``item_insights`` returns for it, ``mentions`` aside: ``surfaced`` is still
    judged over the whole item, so a ``connect`` insight beside an attributed one is not surfaced
    and one in an item with none is, though its peers are not asked for."""
    source = _source(conn)
    named = _item(conn, source, "named", served=1)
    unnamed = _item(conn, source, "unnamed", served=1)
    d1, d2 = _document(conn, named), _document(conn, unnamed)
    kept = _insight(conn, named, d1, "kept", 1, routing_tag="surface")
    beside = _insight(conn, named, d1, "beside", 3, routing_tag="connect", tier=3)
    fallback = _insight(conn, unnamed, d2, "fallback", 1, routing_tag="connect", tier=3)
    advert = _insight(
        conn, unnamed, d2, "advert", 2, routing_tag="connect", speaker_voice_type="commercial"
    )
    for n, (item, doc, insight) in enumerate(
        ((named, d1, kept), (named, d1, beside), (unnamed, d2, fallback), (unnamed, d2, advert))
    ):
        _quote(conn, item, doc, f"s{n}", insight, 1)
    whole = {
        r["natural_id"]: {k: v for k, v in r.items() if k != "mentions"}
        for r in intents.item_insights(conn, [named, unnamed], viewer=Viewer.ADMIN)
    }
    asked = sorted(n for n, r in whole.items() if r["insight_id"] in (beside, fallback))
    got = intents.insights_by_natural_id(conn, asked, viewer=Viewer.ADMIN)
    assert got == [whole[n] for n in sorted(asked, key=lambda n: whole[n]["item_id"])]
    assert {r["insight_id"]: r["surfaced"] for r in got} == {beside: False, fallback: True}
    assert intents.insights_by_natural_id(conn, [], viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_the_graph_and_the_projections_leave_out_drop_tagged_insights_too(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    dropped = c.insight("dropped", c.items["1"], 9, about=["topic:ai"])
    conn.execute(
        update(insights).where(insights.c.insight_id == dropped).values(routing_tag="drop")
    )
    got = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert "insight:dropped" not in {n["id"] for n in got["nodes"]}
    assert "insight:n1" in {n["id"] for n in got["nodes"]}
    built = projections.build_in(conn)
    counts = conn.execute(
        text(
            "SELECT insights FROM corpus.entity_item_counts WHERE build_id = :b AND entity_id = :e"
        ),
        {"b": built.build_id, "e": c.e["topic:ai"]},
    ).scalar_one()
    assert counts == 2


# --- umbrella (D4.2) --------------------------------------------------------------------------


def _kg_items(
    conn: Connection, n: int, with_topic: int, *, alias: bool = False  # noqa: F811
) -> int:
    """``n`` served KG items, the first ``with_topic`` carrying topic:u; returns the topic's id."""
    source = _source(conn)
    topic = _typed(conn, "topic:u", "topic", "U")
    other = _typed(conn, "topic:u-alias", "topic", "U again", canonical_id=topic)
    for k in range(n):
        item = _item(conn, source, str(k), served=1, has_kg=True, audience="public")
        if k < with_topic:
            rows = [{"item_id": item, "entity_id": topic, "position": 0}]
            if alias:
                rows.append({"item_id": item, "entity_id": other, "position": 1})
            conn.execute(insert(item_nodes), rows)
    return topic


def test_a_topic_on_nine_tenths_of_twenty_served_kg_items_is_an_umbrella(
    conn: Connection,  # noqa: F811
) -> None:
    topic = _kg_items(conn, 20, 18)
    with _statements(conn) as seen:
        assert intents.umbrella(conn) == {topic}
    assert len(seen) == 3  # the published-build probe, then the rule's two
    conn.rollback()


def test_a_topic_one_item_short_of_nine_tenths_is_not_an_umbrella(
    conn: Connection,  # noqa: F811
) -> None:
    _kg_items(conn, 20, 17)
    assert intents.umbrella(conn) == set()
    conn.rollback()


def test_there_is_no_umbrella_below_the_floor_of_twenty_kg_items(
    conn: Connection,  # noqa: F811
) -> None:
    _kg_items(conn, 19, 19)
    assert intents.umbrella(conn) == set()
    conn.rollback()


def test_an_umbrella_counts_an_item_once_however_many_ids_of_the_topic_it_carries(
    conn: Connection,  # noqa: F811
) -> None:
    """Row 12: 18 items carrying the topic under two written ids are 18 items, not 36."""
    topic = _kg_items(conn, 20, 18, alias=True)
    assert intents.umbrella(conn) == {topic}
    conn.rollback()
    _kg_items(conn, 40, 18, alias=True)
    assert intents.umbrella(conn) == set()
    conn.rollback()


def test_umbrella_counts_only_shown_items_with_a_kg_of_the_catalogs_types(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    topic = _typed(conn, "topic:u", "topic", "U")
    for k in range(20):
        item = _item(conn, source, str(k), served=1, has_kg=True, audience="public")
        conn.execute(insert(item_nodes).values(item_id=item, entity_id=topic, position=0))
    # Neither of these is in the denominator, though the topic is on them.
    outside: list[dict[str, Any]] = [
        {"served": 0},
        {"served": 0, "withheld": True},
        {"has_kg": False},
    ]
    for k, fields in enumerate(outside, start=100):
        item = _item(
            conn, source, str(k), **{"served": 1, "has_kg": True, "audience": "public", **fields}
        )
        conn.execute(insert(item_nodes).values(item_id=item, entity_id=topic, position=0))
    news = _item(
        conn, source, "n", served=1, has_kg=True, audience="public", content_type="news_article"
    )
    conn.execute(insert(item_nodes).values(item_id=news, entity_id=topic, position=0))
    assert intents.umbrella(conn) == {topic}
    conn.rollback()


# --- related_topics ---------------------------------------------------------------------------


def test_related_topics_are_the_topics_sharing_the_most_insights_ranked_then_by_id(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    c.entity("topic:b")
    c.entity("topic:c")
    # ai shares two insights with other, one with b, one with c; b and c tie, b first.
    c.insight("x1", c.items["1"], 5, about=["topic:ai", "topic:other"])
    c.insight("x2", c.items["2"], 6, about=["topic:ai-2", "topic:other"])
    c.insight("x3", c.items["1"], 7, about=["topic:ai", "topic:c"])
    c.insight("x4", c.items["1"], 8, about=["topic:ai", "topic:b"])
    assert intents.related_topics(conn, "topic:ai") == []
    projections.build_in(conn)
    with _statements(conn) as seen:
        got = intents.related_topics(conn, "topic:ai-2", limit=10)
    assert len(seen) == 1
    assert [(r["natural_id"], r["weight"]) for r in got] == [
        ("topic:other", 2),
        ("topic:b", 1),
        ("topic:c", 1),
    ]
    assert got[0]["label"] == "Topic:Other"
    assert [r["natural_id"] for r in intents.related_topics(conn, "topic:ai", limit=2)] == [
        "topic:other",
        "topic:b",
    ]
    skipped = intents.related_topics(conn, "topic:ai", exclude=[c.e["topic:other"]])
    assert [r["natural_id"] for r in skipped] == ["topic:b", "topic:c"]
    assert intents.related_topics(conn, "topic:missing") == []
    with pytest.raises(ValueError, match="between 1 and"):
        intents.related_topics(conn, "topic:ai", limit=0)
    conn.rollback()


# --- placeholders and the explicit count (projections) -----------------------------------------


def test_person_rankings_test_the_canonical_speaker_by_id_and_label(
    conn: Connection,  # noqa: F811
) -> None:
    """D2.1: persons/top and the perspectives test the same thing, the canonical entity's id and
    label. A real-looking id labelled ``Host`` ranks for nothing, and a diarization voice merged
    into a real person counts for that person."""
    c = Corpus(conn)
    c.entity("person:jane")
    conn.execute(
        update(entities)
        .where(entities.c.entity_id == c.e["person:jane"])
        .values(label="Host", placeholder=True)  # as entity_row("person:jane", "Host") sets it
    )
    merged = _one(
        conn,
        entities,
        natural_id="person:speaker-04",
        type="person",
        label="SPEAKER_04",
        normalized_label="speaker 04",
        placeholder=True,
        canonical_id=c.e["person:ann"],
    )
    c.e["person:speaker-04"] = merged
    c.quote(c.items["1"], "person:jane", c.n1, "j1")
    c.quote(c.items["2"], "person:speaker-04", c.n3, "s4")
    built = projections.build_in(conn)
    ranked = conn.execute(
        select(entities.c.natural_id)
        .join(person_rankings, person_rankings.c.entity_id == entities.c.entity_id)
        .where(person_rankings.c.build_id == built.build_id)
    ).scalars()
    assert set(ranked) == {"person:bob", "person:ann"}
    conn.rollback()


def test_a_persons_top_topics_count_their_quoted_insights_not_edge_confidence(
    conn: Connection,  # noqa: F811
) -> None:
    """Ingestion, 2026-11-30: ``insight_mentions.confidence`` has no source (77 of 1.74M edges
    carry one) and is dropped in corpus_0025, so a topic weighs one per quoted insight ABOUT it."""
    from podcast_scraper.db.schema import insight_mentions

    c = Corpus(conn)
    for natural_id in ("topic:b", "topic:c"):
        c.entity(natural_id)
    item, _ = c.items["1"]
    # By confidence topic:ai (0.1) would come last, b (1.0) second; by count ai and b tie at one
    # quoted insight and ai wins on its natural id, while c (two insights) leads either way.
    conn.execute(
        update(insight_mentions)
        .where(
            insight_mentions.c.insight_id == c.n1, insight_mentions.c.entity_id == c.e["topic:ai"]
        )
        .values(confidence=0.1)
    )
    for insight, name, confidence in (
        (c.n1, "topic:b", 1.0),
        (c.n1, "topic:c", None),
        (c.n2, "topic:c", None),
    ):
        conn.execute(
            insert(insight_mentions).values(
                insight_id=insight,
                entity_id=c.e[name],
                kind="ABOUT",
                item_id=item,
                rank=0,
                confidence=confidence,
            )
        )
    c.quote(c.items["1"], "person:bob", c.n1, "b1")
    c.quote(c.items["1"], "person:bob", c.n2, "b2")
    built = projections.build_in(conn)
    top = conn.execute(
        select(person_rankings.c.top_topic_ids)
        .join(entities, entities.c.entity_id == person_rankings.c.entity_id)
        .where(person_rankings.c.build_id == built.build_id, entities.c.natural_id == "person:bob")
    ).scalar_one()
    names = {v: k for k, v in c.e.items()}
    assert [names[t] for t in top] == ["topic:c", "topic:ai", "topic:b"]
    conn.rollback()


# --- ingestion's row 13 intents --------------------------------------------------------------


def test_person_group_members_count_each_written_members_shown_items(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    bob_2 = _one(
        conn,
        entities,
        natural_id="person:bob-2",
        type="person",
        label="bob two",
        normalized_label="bob two",
        canonical_id=c.e["person:bob"],
    )
    c.e["person:bob-2"] = bob_2
    build = _build(conn, "published")
    conn.execute(
        insert(identity_clusters).values(_named(build, c.e["person:bob"], "Bob B.", {"rule": "t"}))
    )
    c.mention(c.items["1"][0], "person:bob")
    c.mention(c.items["1"][0], "person:bob-2")
    c.mention(c.items["2"][0], "person:bob-2")
    c.mention(c.items["3"][0], "person:bob-2")  # not served
    with _statements(conn) as seen:
        got = intents.person_group_members(
            conn, ["person:bob", "person:bob-2", "person:ann"], viewer=Viewer.ADMIN
        )
    assert len(seen) == 1
    assert [(r["canonical"], r["member"], r["shown_label"], r["episode_count"]) for r in got] == [
        ("person:ann", "person:ann", "Person:Ann", 1),
        ("person:bob", "person:bob", "Bob B.", 1),
        ("person:bob", "person:bob-2", "Bob B.", 2),
    ]
    assert intents.person_group_members(conn, [], viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_canonical_item_counts_count_each_canonicals_served_items_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 49: the MCP resolver ranks two canonicals sharing a name by these counts."""
    c = Corpus(conn)
    c.e["person:bob-2"] = _one(
        conn,
        entities,
        natural_id="person:bob-2",
        type="person",
        label="bob two",
        normalized_label="bob two",
        canonical_id=c.e["person:bob"],
    )
    c.mention(c.items["1"][0], "person:bob")
    c.mention(c.items["1"][0], "person:bob-2")  # the same item through a member: once
    c.mention(c.items["2"][0], "person:bob-2")
    c.mention(c.items["3"][0], "person:bob-2")  # not served
    with _statements(conn) as seen:
        got = intents.canonical_item_counts(conn, "person", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    # person:ann is the fixture's, on one served item; its topics are another type.
    assert got == {"person:bob": 2, "person:ann": 1}
    assert set(intents.canonical_item_counts(conn, "topic", viewer=Viewer.ADMIN)).isdisjoint(got)
    assert (
        intents.canonical_item_counts(conn, "person", ["news_article"], viewer=Viewer.ADMIN) == {}
    )
    assert intents.canonical_item_counts(conn, "person", ["podcast"], viewer=Viewer.ADMIN) == got
    conn.rollback()


def test_topic_insights_are_those_about_the_canonical_topic_with_the_visibility_rule(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    conn.execute(
        update(insights)
        .where(insights.c.insight_id == c.n3)
        .values(insight_type="question", salience=0.5)
    )
    c.quote(c.items["2"], "person:ann", c.n3, "a3")
    dropped = c.insight("dropped", c.items["1"], 9, about=["topic:ai"])
    conn.execute(
        update(insights).where(insights.c.insight_id == dropped).values(routing_tag="drop")
    )
    with _statements(conn) as seen:
        got = intents.topic_insights(conn, ["topic:ai-2"], viewer=Viewer.ADMIN)
    assert len(seen) == 1
    # topic:ai-2 is topic:ai's alias; n1 is on the newer item 1, n3 on item 2; n4 (a superseded
    # document), n5 (hidden) and the dropped one are not served.
    assert [(r["topic_id"], r["natural_id"], r["item_natural_id"]) for r in got] == [
        ("topic:ai", "insight:n1", "episode:1"),
        ("topic:ai", "insight:n3", "episode:2"),
    ]
    first, second = got
    assert first["published_at"] > second["published_at"]
    assert (second["type"], second["salience"]) == ("question", pytest.approx(0.5))
    assert {"rank", "position_hint", "grounded", "grounding_confidence", "quotes"} <= set(first)
    assert [q["speaker"] for q in second["quotes"]] == ["Person:Ann"]
    assert [
        (r["natural_id"])
        for r in intents.topic_insights(conn, ["topic:ai"], ["question"], viewer=Viewer.ADMIN)
    ] == ["insight:n3"]
    assert intents.topic_insights(conn, [], viewer=Viewer.ADMIN) == []
    # A limit keeps the newest: the umbrella-sized topic's caller asks for a page, not every row.
    assert [
        r["natural_id"]
        for r in intents.topic_insights(conn, ["topic:ai"], limit=1, viewer=Viewer.ADMIN)
    ] == ["insight:n1"]
    assert len(intents.topic_insights(conn, ["topic:ai"], limit=5, viewer=Viewer.ADMIN)) == 2
    with pytest.raises(ValueError):
        intents.topic_insights(conn, ["topic:ai"], limit=0, viewer=Viewer.ADMIN)
    conn.rollback()


def test_topic_perspective_leaders_are_topics_with_two_speakers_most_speakers_first(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    c.quote(c.items["2"], "person:ann", c.n3, "a3")
    c.quote(c.items["1"], "person:ann", c.n2, "a2")
    x = c.insight("x", c.items["1"], 7, about=["topic:other"])
    c.quote(c.items["1"], "person:ann", x, "ax")
    assert intents.topic_perspective_leaders(conn, 12) == []
    projections.build_in(conn)
    with _statements(conn) as seen:
        got = intents.topic_perspective_leaders(conn, 12)
    assert len(seen) == 1
    # topic:ai: bob (n1) and ann (n3) are two speakers on two insights; topic:other has one.
    assert [(r["natural_id"], r["label"], r["speaker_count"], r["insight_count"]) for r in got] == [
        ("topic:ai", "Topic:Ai", 2, 2)
    ]
    assert intents.topic_perspective_leaders(conn, 1) == got
    with pytest.raises(ValueError, match="between 1 and"):
        intents.topic_perspective_leaders(conn, 0)
    conn.rollback()


def test_person_topics_rank_the_topics_of_a_persons_attributed_insights(
    conn: Connection,  # noqa: F811
) -> None:
    c = Corpus(conn)
    c.stated(c.n3, "person:bob")
    other = c.insight("o", c.items["1"], 7, about=["topic:other"])
    c.stated(other, "person:bob")
    gone = c.insight("gone", c.items["1"], 8, about=["topic:other"])
    c.stated(gone, "person:bob")
    conn.execute(update(insights).where(insights.c.insight_id == gone).values(routing_tag="drop"))
    with _statements(conn) as seen:
        got = intents.person_topics(conn, "person:bob", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    # n1 and n3 are about topic:ai (n3 under its alias); the dropped insight does not count.
    assert [(r["natural_id"], r["label"], r["insights"]) for r in got] == [
        ("topic:ai", "Topic:Ai", 2),
        ("topic:other", "Topic:Other", 1),
    ]
    assert [
        r["natural_id"]
        for r in intents.person_topics(conn, "person:bob", limit=1, viewer=Viewer.ADMIN)
    ] == ["topic:ai"]
    assert intents.person_topics(conn, "person:missing", viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_item_insights_carry_their_mentions_as_the_written_entities_in_the_same_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """Common's GI-from-rows builder rebuilds the GI file's edges from the rows: each mention is
    the written entity (its own natural id, type and label), by kind then natural id, and beside
    them its group's canonical id and ``shown_label`` (plan row 22, M3) for a reader that shows
    the entity."""
    c = Corpus(conn)
    item, _ = c.items["1"]
    shown = c.insight(
        "m", c.items["1"], 9, about=["topic:other", "topic:ai-2"], people=["person:ann"]
    )
    c.tag(shown, "org:acme", "MENTIONS_ORG")
    with _statements(conn) as seen:
        got = {r["insight_id"]: r for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)}
    assert len(seen) == 1
    assert got[shown]["mentions"] == [
        {
            "kind": "ABOUT",
            "natural_id": "topic:ai-2",
            "type": "topic",
            "label": "AI again",
            "canonical_id": "topic:ai",
            "shown_label": "Topic:Ai",
        },
        {
            "kind": "ABOUT",
            "natural_id": "topic:other",
            "type": "topic",
            "label": "Topic:Other",
            "canonical_id": "topic:other",
            "shown_label": "Topic:Other",
        },
        {
            "kind": "MENTIONS_ORG",
            "natural_id": "org:acme",
            "type": "org",
            "label": "Org:Acme",
            "canonical_id": "org:acme",
            "shown_label": "Org:Acme",
        },
        {
            "kind": "MENTIONS_PERSON",
            "natural_id": "person:ann",
            "type": "person",
            "label": "Person:Ann",
            "canonical_id": "person:ann",
            "shown_label": "Person:Ann",
        },
    ]
    assert got[c.n2]["mentions"] == [
        {
            "kind": "MENTIONS_PERSON",
            "natural_id": "person:ann",
            "type": "person",
            "label": "Person:Ann",
            "canonical_id": "person:ann",
            "shown_label": "Person:Ann",
        },
    ]
    assert intents.topic_insights(conn, ["topic:ai"], viewer=Viewer.ADMIN)[0]["mentions"]
    conn.rollback()


def test_attributed_is_judged_on_the_canonical_person_not_the_written_label(
    conn: Connection,  # noqa: F811
) -> None:
    """A ``SPEAKER_07`` written id joined to a named person is that person (Common reads
    ``attributed`` and stops recomputing it); a named written id joined to a canonical that is
    itself a diarization voice is no speaker."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    ada = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    voice = _typed(conn, "person:speaker-07", "person", "SPEAKER_07", canonical_id=ada)
    unresolved = _typed(conn, "person:speaker-03", "person", "SPEAKER_03")
    named = _typed(conn, "person:ann", "person", "Ann", canonical_id=unresolved)
    joined = _insight(conn, item, doc, "joined", 1)
    _quote(conn, item, doc, "j1", joined, 1, speaker_id=voice)
    lost = _insight(conn, item, doc, "lost", 2)
    _quote(conn, item, doc, "l1", lost, 1, speaker_id=named)
    got = {r["insight_id"]: r for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)}
    assert got[joined]["attributed"] is True
    assert [(q["speaker"], q["speaker_natural_id"]) for q in got[joined]["quotes"]] == [
        ("Ada Lovelace", "person:ada-lovelace")
    ]
    assert got[lost]["attributed"] is False
    assert [q["speaker"] for q in got[lost]["quotes"]] == [None]
    assert "canonical_natural_id" not in got[joined]["quotes"][0]
    conn.rollback()


def test_position_hint_is_the_number_gi_wrote_not_float4s_widening(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    for n, rank, hint in (("a", 1, 0.3), ("b", 2, 0.125), ("c", 3, None)):
        _quote(conn, item, doc, n, _insight(conn, item, doc, n, rank, position_hint=hint), 1)
    hints = [r["position_hint"] for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)]
    assert hints == [0.3, 0.125, None]
    assert all(h is None or type(h) is float for h in hints)
    conn.rollback()


def test_a_role_word_and_an_unresolved_id_with_a_real_name_stay_speakers(
    conn: Connection,  # noqa: F811
) -> None:
    """Common's rule: "Host" is a name, and so is "Ilya" of ``person:unresolved-...`` (an
    episode-scoped person with a real name); only a raw diarization label is no speaker."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    host = _typed(conn, "person:jo-ellis", "person", "Host")
    unresolved = _typed(conn, "person:unresolved-ilya-7c125595", "person", "Ilya")
    said = _insight(conn, item, doc, "said", 1)
    _quote(conn, item, doc, "s1", said, 1, speaker_id=host)
    nobody = _insight(conn, item, doc, "nobody", 2)
    _quote(conn, item, doc, "n1", nobody, 1, speaker_id=unresolved)
    got = {r["insight_id"]: r for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)}
    assert got[said]["attributed"] is True
    assert [q["speaker"] for q in got[said]["quotes"]] == ["Host"]
    assert got[nobody]["attributed"] is True
    assert [q["speaker"] for q in got[nobody]["quotes"]] == ["Ilya"]
    conn.rollback()


def test_shown_labels_by_type_names_every_entity_of_the_type_by_its_canonicals_shown_label(
    conn: Connection,  # noqa: F811
) -> None:
    canon = _typed(conn, "topic:ai", "topic", "AI")
    alias = _typed(conn, "topic:ai-2", "topic", "AI again", canonical_id=canon)
    _typed(conn, "person:z", "person", "Z")
    build = _build(conn, "published")
    conn.execute(
        insert(identity_clusters).values(
            _named(build, canon, "Artificial Intelligence", {"rule": "t"}, scope="topic")
        )
    )
    assert intents.shown_labels_by_type(conn, ["topic"]) == {
        "topic:ai": "Artificial Intelligence",
        "topic:ai-2": "Artificial Intelligence",
    }
    assert intents.shown_labels_by_type(conn, []) == {}
    assert alias
    conn.rollback()


def test_shown_labels_of_names_each_written_id_by_its_canonicals_shown_label_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """The viewer's label for a topic it holds only by id (an out-of-slice node, plan row 22): an
    alias shows its canonical's label, an unknown id is left out."""
    canon = _typed(conn, "topic:ai", "topic", "AI")
    _typed(conn, "topic:ai-2", "topic", "AI again", canonical_id=canon)
    _typed(conn, "topic:integration-technology", "topic", "technology integration")
    build = _build(conn, "published")
    conn.execute(
        insert(identity_clusters).values(
            _named(build, canon, "Artificial Intelligence", {"rule": "t"}, scope="topic")
        )
    )
    with _statements(conn) as seen:
        got = intents.shown_labels_of(
            conn,
            ["topic:ai-2", "topic:integration-technology", "topic:nowhere"],
            viewer=Viewer.ADMIN,
        )
    assert got == {
        "topic:ai-2": "Artificial Intelligence",
        "topic:integration-technology": "technology integration",
    }
    assert len(seen) == 1
    assert intents.shown_labels_of(conn, [], viewer=Viewer.ADMIN) == {}
    conn.rollback()


def test_shown_labels_of_names_for_the_public_only_what_an_item_it_sees_carries(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-138 §3: an entity only a show in review carries is that show's; the public is told no
    label for it. An alias is reached through its canonical, a person through ``person_roles``."""
    canon = _typed(conn, "topic:ai", "topic", "AI")
    alias = _typed(conn, "topic:ai-2", "topic", "AI again", canonical_id=canon)
    review_only = _typed(conn, "topic:secret", "topic", "Secret")
    host = _typed(conn, "person:host", "person", "Host")
    source = _source(conn)
    public = _item(conn, source, "pub", served=1, audience="public")
    review = _item(conn, source, "rev", served=1, audience="review")
    for item, entity in ((public, alias), (review, review_only)):
        conn.execute(
            insert(item_entities).values(
                item_id=item, entity_id=entity, role="mentions", content_type="podcast"
            )
        )
    conn.execute(insert(person_roles).values(item_id=public, person_id=host, role="host"))
    ids = ["topic:ai", "topic:secret", "person:host"]
    assert intents.shown_labels_of(conn, ids, viewer=Viewer.PUBLIC) == {
        "topic:ai": "AI",
        "person:host": "Host",
    }
    assert set(intents.shown_labels_of(conn, ids, viewer=Viewer.ADMIN)) == set(ids)
    conn.rollback()


def test_canonical_ids_of_maps_each_alias_to_its_canonicals_written_id_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """For a stored reference read back after 0066 (CADR-003 decision 6, graph_events): an alias
    reads as its canonical's written id; a canonical itself and an unknown id are left out."""
    new = _typed(conn, "topic:ai-education", "topic", "ai education")
    _typed(conn, "topic:ai-in-education", "topic", "ai in education", canonical_id=new)
    _typed(conn, "topic:trails", "topic", "trails")
    with _statements(conn) as seen:
        got = intents.canonical_ids_of(
            conn, ["topic:ai-in-education", "topic:ai-education", "topic:trails", "topic:nowhere"]
        )
    assert got == {"topic:ai-in-education": "topic:ai-education"}
    assert len(seen) == 1
    assert intents.canonical_ids_of(conn, []) == {}
    conn.rollback()


def test_the_umbrella_is_the_published_builds_column_not_a_recount(
    conn: Connection,  # noqa: F811
) -> None:
    """The projections build stores the rule's answer (entity_item_counts.umbrella); the intent
    reads it: one statement for the probe of the build, one for its rows."""
    topic = _kg_items(conn, 20, 18)
    built = projections.build_in(conn)
    stored = conn.execute(
        text(
            "SELECT entity_id FROM corpus.entity_item_counts "
            "WHERE build_id = :b AND umbrella ORDER BY entity_id"
        ),
        {"b": built.build_id},
    ).scalars()
    assert list(stored) == [topic]
    # The rows the rule counts are gone; the published build still says so.
    conn.execute(text("DELETE FROM corpus.item_nodes"))
    assert projections.umbrella_rule(conn, viewer=Viewer.PUBLIC) == set()
    with _statements(conn) as seen:
        assert intents.umbrella(conn) == {topic}
    assert len(seen) == 2
    conn.rollback()


def test_the_projections_umbrella_is_false_below_the_floor_and_for_a_topic_one_item_short(
    conn: Connection,  # noqa: F811
) -> None:
    _kg_items(conn, 20, 17)
    built = projections.build_in(conn)
    assert not conn.execute(
        text("SELECT count(*) FROM corpus.entity_item_counts WHERE build_id = :b AND umbrella"),
        {"b": built.build_id},
    ).scalar_one()
    conn.rollback()


# --- item_clip_insights (batch 3 item 40) ------------------------------------------------------


def _cut_to_clip_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: row[k] for k in (*intents.CLIP_INSIGHT_COLUMNS, "attributed")},
        "quotes": [{k: q[k] for k in intents.CLIP_QUOTE_FIELDS} for q in row["quotes"]],
        "mentions": [
            {k: m[k] for k in ("kind", "natural_id", "type", "label")}
            for m in row["mentions"]
            if m["kind"] == "ABOUT"
        ],
    }


def test_item_clip_insights_are_item_insights_cut_to_what_clip_scoring_reads(
    conn: Connection,  # noqa: F811
) -> None:
    """Player's reel scores clips from the shown insights' text, kind, tier and attribution, their
    quotes' times and speakers and their ABOUT topics; it read every field of every insight with
    every mention, three statements of 500 items that each hit prod's 5 s cap. The narrow read is
    the same rows, in the same order, with the same values, cut to those fields."""
    c = Corpus(conn)
    shown = c.insight(
        "m", c.items["1"], 9, about=["topic:other", "topic:ai-2"], people=["person:ann"]
    )
    c.tag(shown, "org:acme", "MENTIONS_ORG")
    items = [c.items["1"][0], c.items["2"][0], c.items["3"][0]]
    full = intents.item_insights(conn, items, viewer=Viewer.ADMIN)
    with _statements(conn) as seen:
        narrow = intents.item_clip_insights(conn, items, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert narrow == [_cut_to_clip_fields(r) for r in full]
    assert any(m["kind"] != "ABOUT" for r in full for m in r["mentions"])
    about = [m["natural_id"] for r in narrow if r["insight_id"] == shown for m in r["mentions"]]
    assert about == ["topic:ai-2", "topic:other"]
    conn.rollback()


def test_the_clip_artifact_is_the_gi_artifact_without_what_scoring_does_not_read(
    conn: Connection,  # noqa: F811
) -> None:
    """``gi_clip_artifacts_from_rows`` (Player's reel cold path): the same insights, quotes,
    speakers and topics, each property it carries the full artifact's value, and of the mention
    edges only ``ABOUT``."""
    from podcast_scraper.db import artifacts_from_rows as afr
    from podcast_scraper.db.schema import content_items

    c = Corpus(conn)
    shown = c.insight("m", c.items["1"], 9, about=["topic:other"], people=["person:ann"])
    c.tag(shown, "org:acme", "MENTIONS_ORG")
    items = [c.items["1"][0], c.items["2"][0]]
    conn.execute(
        update(content_items).where(content_items.c.item_id.in_(items)).values(has_gi=True)
    )
    full = afr.gi_artifacts_from_rows(conn, items, viewer=Viewer.ADMIN)
    clip = afr.gi_clip_artifacts_from_rows(conn, items, viewer=Viewer.ADMIN)
    read = {"SUPPORTED_BY", "SPOKEN_BY", "HAS_INSIGHT", "ABOUT"}
    assert sorted(clip) == sorted(full) == sorted(items)
    for item in items:
        assert clip[item]["edges"] == [e for e in full[item]["edges"] if e["type"] in read]
        nodes = {n["id"]: n for n in full[item]["nodes"]}
        for node in clip[item]["nodes"]:
            if node["type"] in ("Insight", "Quote", "Person"):
                kept = nodes[node["id"]]["properties"]
                assert {k: kept[k] for k in node["properties"]} == node["properties"]
    assert any(e["type"] == "MENTIONS_ORG" for e in full[items[0]]["edges"])
    conn.rollback()


def test_item_clip_insights_read_quotes_and_topics_by_join_not_once_an_insight(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The per-insight subqueries ran once for each of 23,147 insights, serially (2.1 s for 500
    items on prod's corpus of 2026-12-11): the narrow read aggregates each in one grouped join, so
    its plan has no SubPlan."""
    c = Corpus(conn)
    seen: list[Any] = []

    def kept(_conn: Connection, statement: Any) -> list[dict[str, Any]]:
        seen.append(statement)
        return []

    monkeypatch.setattr(intents, "_rows", kept)
    intents.item_clip_insights(conn, [c.items["1"][0]], viewer=Viewer.ADMIN)
    compiled = seen[0].compile(dialect=conn.dialect, compile_kwargs={"literal_binds": True})
    plan = conn.exec_driver_sql(f"EXPLAIN (FORMAT JSON) {compiled}").scalar_one()

    def parents(node: dict[str, Any]) -> list[str]:
        own = [node.get("Parent Relationship", "")]
        return own + [p for child in node.get("Plans", []) for p in parents(child)]

    assert "SubPlan" not in parents(plan[0]["Plan"])
    conn.rollback()
