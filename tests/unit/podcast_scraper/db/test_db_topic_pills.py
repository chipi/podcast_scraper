"""An episode's topics, one answer (operator, 2026-11-30;
docs/wip/topic-pills-decision-20261130.md): ``intents.item_topic_pills`` and the library filter
``intents.items_with_cluster_topic``, a test for each stated part of the rule."""

from __future__ import annotations

from typing import Any, Optional

import pytest
from sqlalchemy import insert, select
from sqlalchemy.engine import Connection

from podcast_scraper.db import graph, intents
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_ids,
    cluster_members,
    clusters,
    content_items,
    entities,
    item_entities,
    item_nodes,
)
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _statements


def _topic(c: Connection, natural_id: str, label: str, canonical: Optional[int] = None) -> int:
    values: dict[str, Any] = {
        "natural_id": natural_id,
        "type": "topic",
        "label": label,
        "normalized_label": label.lower(),
    }
    if canonical is not None:
        values["canonical_id"] = canonical
    entity_id: int = c.execute(
        insert(entities).values(values).returning(entities.c.entity_id)
    ).scalar_one()
    return entity_id


def _carry(c: Connection, item: int, entity: int, role: str, position: Optional[int]) -> None:
    c.execute(
        insert(item_entities).values(
            item_id=item, entity_id=entity, role=role, content_type="podcast"
        )
    )
    if position is not None:
        c.execute(insert(item_nodes).values(item_id=item, entity_id=entity, position=position))


def _theme(
    c: Connection,
    build: int,
    natural_id: str,
    position: int,
    members: list[int],
    detail: Optional[dict] = None,
) -> None:
    cluster_id = c.execute(
        insert(cluster_ids)
        .values(kind="theme", natural_id=natural_id)
        .returning(cluster_ids.c.cluster_id)
    ).scalar_one()
    c.execute(
        insert(clusters).values(
            build_id=build,
            cluster_id=cluster_id,
            kind="theme",
            label=natural_id,
            position=position,
            member_count=len(members),
            detail=detail or {},
        )
    )
    for i, entity_id in enumerate(members):
        c.execute(
            insert(cluster_members).values(
                build_id=build, cluster_id=cluster_id, entity_id=entity_id, position=i
            )
        )


def _build(c: Connection, state: str) -> int:
    build_id: int = c.execute(
        insert(cluster_builds)
        .values(rule_version="files", state=state)
        .returning(cluster_builds.c.build_id)
    ).scalar_one()
    return build_id


def _world(c: Connection) -> dict[str, int]:
    """Item ``one`` carries: a canonical and its alias (KG nodes 4 and 1); ``two`` (2); a topic only
    in a one-topic theme (3); two GI ``about`` topics with no node (Beta, Alpha); a topic in two
    themes (9) whose theme membership lists another episode only; and a topic whose canonical's
    other alias is the theme member (8). ``other`` carries only the one-topic theme's topic and
    ``two`` (in a theme of a retired build only); ``hidden`` is not served."""
    source = _source(c)
    one = _item(c, source, "1", served=1)
    other = _item(c, source, "2", served=1)
    hidden = _item(c, source, "3", served=0)
    kg_one = _topic(c, "topic:kg-one", "KG one")
    alias = _topic(c, "topic:one-kg", "one KG (alias)", canonical=kg_one)
    two = _topic(c, "topic:two", "Two")
    single = _topic(c, "topic:single", "Single")
    beta = _topic(c, "topic:beta", "Beta")
    alpha = _topic(c, "topic:alpha", "Alpha")
    clustered = _topic(c, "topic:clustered", "Clustered")
    c2 = _topic(c, "topic:c2", "C2")
    c2_written = _topic(c, "topic:c2-written", "C2 written", canonical=c2)
    c2_member = _topic(c, "topic:c2-member", "C2 member", canonical=c2)
    elsewhere = _topic(c, "topic:elsewhere", "Elsewhere")
    person = c.execute(
        insert(entities)
        .values(natural_id="person:p", type="person", label="P", normalized_label="p")
        .returning(entities.c.entity_id)
    ).scalar_one()
    for entity, role, position in (
        (kg_one, "mentions", 4),
        (alias, "mentions", 1),
        (two, "contributes_to", 2),
        (single, "mentions", 3),
        (beta, "about", None),
        (alpha, "about", None),
        (clustered, "mentions", 9),
        (c2_written, "mentions", 8),
        (person, "mentions", 0),
    ):
        _carry(c, one, entity, role, position)
    _carry(c, other, single, "mentions", 1)
    _carry(c, other, two, "mentions", 2)
    _carry(c, hidden, clustered, "mentions", 1)
    retired = _build(c, "retired")
    _theme(c, retired, "tc:retired", 0, [two, elsewhere])
    published = _build(c, "published")
    _theme(
        c,
        published,
        "tc:second",
        1,
        [clustered, elsewhere],
        detail={"member_items": {"topic:clustered": {"episode_ids": ["another-episode"]}}},
    )
    _theme(c, published, "tc:first", 0, [c2_member, clustered])
    _theme(c, published, "tc:solo", 2, [single])
    return {"one": one, "other": other, "hidden": hidden}


def _pill(topic_id: str, label: str, cluster: Optional[str] = None) -> dict[str, Any]:
    return {
        "topic_id": topic_id,
        "label": label,
        "in_topic_cluster": cluster is not None,
        "topic_cluster_compound_id": cluster,
    }


#: Item ``one``'s every pill, uncapped, in the rule's order.
EVERY = [
    _pill("topic:c2", "C2", "tc:first"),
    _pill("topic:clustered", "Clustered", "tc:first"),
    _pill("topic:kg-one", "KG one"),
    _pill("topic:two", "Two"),
    _pill("topic:single", "Single"),
    _pill("topic:alpha", "Alpha"),
    _pill("topic:beta", "Beta"),
]


def test_an_items_pills_follow_every_part_of_the_rule(conn: Connection) -> None:  # noqa: F811
    """One pill per canonical, under the canonical's id and label (the alias at node 1 and its
    canonical at 4 are one ``topic:kg-one`` at 1); KG node order; GI ``about`` topics with no node
    after, by label; a topic is clustered through its canonical (``topic:c2``'s theme member is its
    other alias) whatever the member's episode list says (``topic:clustered`` lists another
    episode); a one-topic theme is not a cluster; a topic in two themes takes the first by
    position; a retired build is not read; a person is not a topic; clustered topics first."""
    world = _world(conn)
    got = intents.item_topic_pills(conn, [world["one"]], cap=50)
    assert got == {world["one"]: EVERY}
    conn.rollback()


def test_without_themes_no_pill_is_clustered_and_the_pills_keep_node_order(
    conn: Connection,  # noqa: F811
) -> None:
    """``themes=False`` (no groupings extension installed, ADR-168): the same topics under the same
    ids and labels, none in a cluster, in node order with the ``about`` topics after by label, and
    no theme is read: one statement."""
    world = _world(conn)
    with _statements(conn) as seen:
        got = intents.item_topic_pills(conn, [world["one"]], cap=50, themes=False)
    assert len(seen) == 1
    assert got == {
        world["one"]: [
            _pill("topic:kg-one", "KG one"),
            _pill("topic:two", "Two"),
            _pill("topic:single", "Single"),
            _pill("topic:c2", "C2"),
            _pill("topic:clustered", "Clustered"),
            _pill("topic:alpha", "Alpha"),
            _pill("topic:beta", "Beta"),
        ]
    }
    conn.rollback()


def test_the_cap_keeps_the_first_pills(conn: Connection) -> None:  # noqa: F811
    world = _world(conn)
    assert intents.item_topic_pills(conn, [world["one"]]) == {world["one"]: EVERY[:5]}
    assert intents.TOPIC_PILL_CAP == 5
    assert intents.item_topic_pills(conn, [world["one"]], cap=2) == {world["one"]: EVERY[:2]}
    conn.rollback()


def test_items_are_read_in_two_statements_and_one_with_no_topic_is_left_out(
    conn: Connection,  # noqa: F811
) -> None:
    world = _world(conn)
    empty = _item(conn, _source(conn, "source:b"), "4", served=1)
    graph.clusters_named_for_unseen(conn, viewer=Viewer.PUBLIC)
    with _statements(conn) as seen:
        got = intents.item_topic_pills(conn, [world["one"], world["other"], empty])
    # The two, and the token of the themes whose id names an unseen topic (kept per process).
    assert len(seen) == 3
    assert set(got) == {world["one"], world["other"]}
    assert got[world["other"]] == [_pill("topic:single", "Single"), _pill("topic:two", "Two")]
    with _statements(conn) as seen:
        assert intents.item_topic_pills(conn, []) == {}
    assert seen == []
    with pytest.raises(ValueError, match="more than 500"):
        intents.item_topic_pills(conn, list(range(501)))
    conn.rollback()


def test_the_library_filter_is_the_served_items_whose_pills_have_a_cluster(
    conn: Connection,  # noqa: F811
) -> None:
    """The same predicate as the pills, uncapped: ``other`` has only a one-topic theme's topic and
    a retired build's; ``hidden`` is not served."""
    world = _world(conn)
    graph.clusters_named_for_unseen(conn, viewer=Viewer.PUBLIC)
    with _statements(conn) as seen:
        got = intents.items_with_cluster_topic(conn, viewer=Viewer.ADMIN)
    assert len(seen) == 2  # and the token, as the pills
    assert got == {world["one"]}
    pills = intents.item_topic_pills(conn, [world["one"], world["other"]], cap=1)
    assert got == {i for i, p in pills.items() if any(x["in_topic_cluster"] for x in p)}
    conn.rollback()


def test_a_pill_names_no_theme_whose_id_spells_a_review_show_s_topic(
    conn: Connection,  # noqa: F811
) -> None:
    """Database's ruling (a): tc:first renamed tc:secret, the slug of a member only a review
    item carries, names that topic by its id. The pills are one answer for everyone, the
    public's: topic:clustered takes its next theme, topic:c2 (in tc:secret only) is unclustered,
    and the library's filter agrees."""
    world = _world(conn)
    conn.execute(content_items.update().values(audience="public"))
    source = _source(conn, "source:review")
    review = _item(conn, source, "r", served=1, audience="review")
    secret = _topic(conn, "topic:secret", "Secret")
    _carry(conn, review, secret, "mentions", 1)
    first = conn.execute(
        select(cluster_ids.c.cluster_id).where(cluster_ids.c.natural_id == "tc:first")
    ).scalar_one()
    conn.execute(
        cluster_ids.update().where(cluster_ids.c.cluster_id == first).values(natural_id="tc:secret")
    )
    build = conn.execute(
        select(cluster_builds.c.build_id).where(cluster_builds.c.state == "published")
    ).scalar_one()
    conn.execute(
        insert(cluster_members).values(
            build_id=build, cluster_id=first, entity_id=secret, position=2
        )
    )
    got = intents.item_topic_pills(conn, [world["one"]], cap=50)[world["one"]]
    assert {p["topic_id"]: p["topic_cluster_compound_id"] for p in got} == {
        "topic:clustered": "tc:second",
        "topic:c2": None,
        "topic:kg-one": None,
        "topic:two": None,
        "topic:single": None,
        "topic:alpha": None,
        "topic:beta": None,
    }
    assert world["one"] in intents.items_with_cluster_topic(conn, viewer=Viewer.PUBLIC)
    conn.rollback()
