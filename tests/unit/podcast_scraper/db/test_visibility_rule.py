"""The visibility rule (RFC-138 §3): ``visible(item, viewer) = served(item) and (item.audience ==
'public' or viewer == admin)``. The public viewer never reads a show in review; the admin reads
every served item. Aggregates (the projections build) are one answer for everyone: public items
only (RFC-138 §4)."""

from __future__ import annotations

from typing import Iterator

import pytest
from sqlalchemy import create_engine, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import graph, intents, projections
from podcast_scraper.db.schema import content_items, entity_item_counts
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_graph import Corpus, T0

pytestmark = pytest.mark.integration


@pytest.fixture
def conn() -> Iterator[Connection]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        transaction = connection.begin()
        yield connection
        transaction.rollback()
    engine.dispose()


def _corpus(conn: Connection) -> tuple[Corpus, int, int]:
    """The graph corpus with episode 1 public and episode 2 in review; returns both item ids."""
    corpus = Corpus(conn)
    public, _ = corpus.items["1"]
    review, _ = corpus.items["2"]
    conn.execute(update(content_items).values(audience="public"))
    conn.execute(
        update(content_items).where(content_items.c.item_id == review).values(audience="review")
    )
    return corpus, public, review


def _visible(conn: Connection, viewer: Viewer) -> set[int]:
    c = content_items
    return set(conn.execute(select(c.c.item_id).where(graph._served(c, viewer))).scalars())


def test_served_hides_a_review_item_from_the_public_and_not_from_the_admin(
    conn: Connection,
) -> None:
    corpus, public, review = _corpus(conn)
    unserved, _ = corpus.items["3"]
    assert review not in _visible(conn, Viewer.PUBLIC)
    assert public in _visible(conn, Viewer.PUBLIC)
    assert {public, review} <= _visible(conn, Viewer.ADMIN)
    assert unserved not in _visible(conn, Viewer.ADMIN)


def test_shown_follows_the_same_rule(conn: Connection) -> None:
    _, public, review = _corpus(conn)
    for viewer, expected in ((Viewer.PUBLIC, {public}), (Viewer.ADMIN, {public, review})):
        found = set(
            conn.execute(
                select(content_items.c.item_id).where(
                    content_items.c.item_id.in_([public, review]),
                    graph._shown(content_items.c.item_id, viewer),
                )
            ).scalars()
        )
        assert found == expected


def test_an_intent_returns_the_review_item_to_the_admin_only(conn: Connection) -> None:
    _, public, review = _corpus(conn)
    types = ["podcast_episode"]
    public_rows = intents.catalog_items(conn, types, viewer=Viewer.PUBLIC)
    admin_rows = intents.catalog_items(conn, types, viewer=Viewer.ADMIN)
    assert review not in {r["item_id"] for r in public_rows}
    assert {public, review} <= {r["item_id"] for r in admin_rows}
    assert {r["audience"] for r in admin_rows if r["item_id"] == review} == {"review"}


def test_an_intent_over_insights_hides_a_review_items_insights_from_the_public(
    conn: Connection,
) -> None:
    corpus, public, review = _corpus(conn)
    for viewer, expected in ((Viewer.PUBLIC, {public}), (Viewer.ADMIN, {public, review})):
        rows = intents.item_insights(conn, [public, review], viewer=viewer, shown_only=False)
        assert {r["item_id"] for r in rows} == expected


def test_a_graph_slice_leaves_the_review_item_out_for_the_public(conn: Connection) -> None:
    _corpus(conn)
    public = graph.slice_recent(conn, window="all", min_items=1, now=T0, viewer=Viewer.PUBLIC)
    admin = graph.slice_recent(conn, window="all", min_items=1, now=T0, viewer=Viewer.ADMIN)
    assert "episode:2" not in [i["item_id"] for i in public["items"]]
    assert "episode:1" in [i["item_id"] for i in public["items"]]
    assert {"episode:1", "episode:2"} <= {i["item_id"] for i in admin["items"]}


def test_a_graph_slice_by_item_treats_a_review_seed_as_unknown_for_the_public(
    conn: Connection,
) -> None:
    _corpus(conn)
    got = graph.slice_items(conn, ["episode:2"], viewer=Viewer.PUBLIC)
    assert got["unknown_seeds"] == ["episode:2"]
    assert graph.slice_items(conn, ["episode:2"], viewer=Viewer.ADMIN)["unknown_seeds"] == []


def test_a_neighbourhood_walk_does_not_reach_a_review_item_for_the_public(
    conn: Connection,
) -> None:
    _corpus(conn)
    public = graph.slice_neighbourhood(conn, "topic:ai", "node.items", viewer=Viewer.PUBLIC)
    admin = graph.slice_neighbourhood(conn, "topic:ai", "node.items", viewer=Viewer.ADMIN)
    assert "episode:2" not in [i["item_id"] for i in public["items"]]
    assert "episode:2" in [i["item_id"] for i in admin["items"]]


def test_the_projections_count_no_review_item(conn: Connection) -> None:
    corpus, _, _ = _corpus(conn)
    topic = corpus.e["topic:ai"]

    def counted() -> int:
        built = projections.build_in(conn)
        return int(
            conn.execute(
                select(entity_item_counts.c["items"]).where(
                    entity_item_counts.c.build_id == built.build_id,
                    entity_item_counts.c.entity_id == topic,
                )
            ).scalar_one()
        )

    assert counted() == 1
    conn.execute(update(content_items).values(audience="public"))
    assert counted() == 2
