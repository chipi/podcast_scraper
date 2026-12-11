"""L3 read-time fixes (plan row 30, operator 2026-12-02, database docs/wip/l3-review-20261202.md):
the cluster intents serve what a listener may see, so every surface agrees. One test per rule."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import update
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_groupings import (
    Groupings,
    publish_groupings,
    STORYLINES,
    THEMES,
)
from podcast_scraper.db.schema import corpus_metadata
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _item,
    _item_entity,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _typed, T0


def _corpus(conn: Connection) -> dict[str, int]:  # noqa: F811
    """Served episodes item:1..3, 5, 6 (item:1 oldest), an unserved item:4, a served news item:n1
    and an unserved one item:n2; topics ai (its alias a-i), ml (its alias m-l), x, news-only z and
    filler um. item:1 names ai and item:2 names ml, so a theme of ai and ml reaches two episodes."""
    pod = _source(conn, "source:pod")
    news = _source(conn, "source:news", content_type="news_article")
    ids = {
        n: _item(conn, pod, n, served=1, published_at=T0 + timedelta(days=int(n)))
        for n in ("1", "2", "3", "5", "6")
    }
    ids["4"] = _item(conn, pod, "4", served=0, withheld=True, published_at=T0)
    for n, served in (("n1", 1), ("n2", 0)):
        extra: dict[str, Any] = {} if served else {"withheld": True}
        ids[n] = _item(
            conn, news, n, served=served, content_type="news_article", published_at=T0, **extra
        )
    ai = _typed(conn, "topic:ai", "topic", "AI")
    ml = _typed(conn, "topic:ml", "topic", "ML")
    ids["ai"], ids["ml"] = ai, ml
    ids["a-i"] = _typed(conn, "topic:a-i", "topic", "artificial intelligence", canonical_id=ai)
    ids["m-l"] = _typed(conn, "topic:m-l", "topic", "machine learning", canonical_id=ml)
    ids["x"] = _typed(conn, "topic:x", "topic", "X")
    ids["z"] = _typed(conn, "topic:z", "topic", "Z")
    ids["um"] = _typed(conn, "topic:um", "topic", "um", filler=True)
    _item_entity(conn, ids["1"], ai)
    _item_entity(conn, ids["2"], ml)
    _item_entity(conn, ids["n1"], ids["z"], content_type="news_article")
    _item_entity(conn, ids["n2"], ids["x"], content_type="news_article")
    return ids


def _theme(
    natural_id: str, label: str, anchor: str, *topics: str, news: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "canonical_label": label,
        "cil_alias_target_topic_id": anchor,
        "graph_compound_parent_id": natural_id,
        "member_count": len(topics),
        "members": [{"topic_id": t} for t in topics],
        "news_members": [{"topic_id": t} for t in news],
    }


def _storyline(**over: Any) -> dict[str, Any]:
    return {
        "cluster_type": "theme",
        "canonical_label": "machines",
        "graph_compound_parent_id": "thc:machines",
        "member_count": 3,
        "members": [
            {"topic_id": "topic:ai", "anchor": True, "lift_to_cluster": 3.0},
            {"topic_id": "topic:ml", "anchor": False, "lift_to_cluster": 2.0},
            {"topic_id": "topic:x", "anchor": False, "lift_to_cluster": 1.0},
        ],
        "news_scores": {"item:n1": 1.0, "item:n2": 2.0, "item:nowhere": 3.0},
        "super_theme_id": "sth:tech",
        "super_theme_label": "tech",
        "super_theme_is_long_tail": False,
        **over,
    }


def _publish(conn: Connection, *themes: dict[str, Any], **storyline: Any) -> None:  # noqa: F811
    publish_groupings(
        conn,
        Groupings(
            payloads={
                THEMES: {"schema_version": "3", "clusters": list(themes)},
                STORYLINES: {"clusters": [_storyline(**storyline)]},
            }
        ),
    )


def _theme_ids(conn: Connection) -> list[str]:  # noqa: F811
    return [c["natural_id"] for c in intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN)]


KEEP = _theme("tc:keep", "ai and ml", "topic:ai", "topic:ai", "topic:ml")


def test_m5_a_filler_member_topic_is_dropped(conn: Connection) -> None:  # noqa: F811
    _corpus(conn)
    _publish(
        conn,
        _theme("tc:filler", "ai talk", "topic:ai", "topic:ai", "topic:ml", "topic:um"),
    )
    [theme] = intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN)
    assert [m["topic_id"] for m in theme["members"]] == ["topic:ai", "topic:ml"]
    assert theme["member_count"] == 2
    conn.rollback()


def test_m4_a_theme_that_collapses_to_one_canonical_topic_is_hidden(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    collapse = _theme("tc:collapse", "ai", "topic:ai", "topic:ai", "topic:a-i")
    _publish(conn, KEEP, collapse)
    assert _theme_ids(conn) == ["tc:keep"]
    assert [
        c["natural_id"]
        for c in intents.clusters_of_topics(conn, "theme", ["topic:a-i"], viewer=Viewer.ADMIN)
    ] == []
    conn.rollback()


def test_m1_a_raw_topic_id_label_is_the_anchors_shown_label(conn: Connection) -> None:  # noqa: F811
    _corpus(conn)
    raw = _theme("tc:raw", "topic:ai", "topic:ai", "topic:ai", "topic:ml")
    _publish(conn, raw, canonical_label="topic:ml")
    [theme] = intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN)
    assert theme["label"] == "AI"
    [storyline] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert storyline["label"] == "AI"  # a storyline's anchor is its anchor member, topic:ai
    conn.rollback()


def test_p1_a_theme_reaching_served_episodes_through_alias_groups_is_kept(
    conn: Connection,  # noqa: F811
) -> None:
    ids = _corpus(conn)
    _item_entity(conn, ids["3"], ids["m-l"])  # ml's alias group: item:2 and item:3
    _item_entity(conn, ids["4"], ids["x"])  # not served
    _item_entity(conn, ids["5"], ids["x"])
    two = _theme("tc:two", "ml and x", "topic:ml", "topic:ml", "topic:x")
    one = _theme("tc:one", "x and z", "topic:x", "topic:x", "topic:um", "topic:ai")
    _publish(conn, two, one)
    assert _theme_ids(conn) == ["tc:two", "tc:one"]
    conn.rollback()


def test_p1_a_theme_reaching_at_most_one_served_episode_and_no_served_news_is_hidden(
    conn: Connection,  # noqa: F811
) -> None:
    ids = _corpus(conn)
    _item_entity(conn, ids["4"], ids["x"])
    one = _theme("tc:one", "one", "topic:x", "topic:x", "topic:z")  # z: served news only
    unserved_news = _theme("tc:unserved-news", "x", "topic:x", "topic:x", "topic:m-l")
    news_member = _theme(
        "tc:news-member", "x", "topic:x", "topic:x", "topic:a-i", news=("topic:z",)
    )
    _publish(conn, one, unserved_news, news_member)
    assert _theme_ids(conn) == ["tc:one", "tc:news-member"]
    conn.rollback()


def test_p3_super_themes_are_not_served(conn: Connection) -> None:  # noqa: F811
    _corpus(conn)
    _publish(conn, KEEP)
    assert intents.clusters_of_kind(conn, "super_theme", viewer=Viewer.ADMIN) == []
    assert intents.clusters_of_topics(conn, "super_theme", ["topic:ai"], viewer=Viewer.ADMIN) == []
    [storyline] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert storyline["parent"] is None
    conn.rollback()


def test_m2_a_super_themes_member_count_is_its_child_storylines(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    _publish(conn, KEEP)
    [super_theme] = intents._clusters(conn, "super_theme", None, shown=False, viewer=Viewer.ADMIN)
    assert (super_theme["natural_id"], super_theme["member_count"]) == ("sth:tech", 1)
    conn.rollback()


def test_p2_a_storylines_news_is_its_scored_set_served_only(conn: Connection) -> None:  # noqa: F811
    _corpus(conn)
    _publish(conn, KEEP)
    [storyline] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert storyline["news_item_ids"] == ["item:n1"]
    conn.rollback()


def test_p4_a_storylines_episodes_cover_its_anchor_or_two_member_topics(
    conn: Connection,  # noqa: F811
) -> None:
    ids = _corpus(conn)
    # item:1 names the anchor (from _corpus); item:2 names ml (from _corpus) and the anchor's alias.
    _item_entity(conn, ids["2"], ids["a-i"], role="about")
    _item_entity(conn, ids["3"], ids["ml"])  # two member topics
    _item_entity(conn, ids["3"], ids["x"])
    _item_entity(conn, ids["5"], ids["ml"])  # one member topic only
    _item_entity(conn, ids["6"], ids["ml"])  # one canonical member topic, written twice
    _item_entity(conn, ids["6"], ids["m-l"])
    _item_entity(conn, ids["4"], ids["ai"])  # not served
    _publish(conn, KEEP)
    [storyline] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert storyline["episode_ids"] == ["item:3", "item:2", "item:1"]
    conn.rollback()


def test_a_members_item_lists_name_no_item_of_a_show_in_review_to_the_public(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-138: a member's ``episode_ids`` and ``news_item_ids`` come from the stored file lists,
    which no audience filter had read; the public read named a review show's items (Common's
    storylines and themes routes, 2026-12-11). The admin read keeps them."""
    _corpus(conn)
    # The column's default is review; the corpus here stands for published shows.
    items = corpus_metadata.tables["corpus.content_items"]
    conn.execute(update(items).values(audience="public"))
    review = _source(conn, "source:review")
    review_news = _source(conn, "source:review-news", content_type="news_article")
    _item(conn, review, "r1", served=1, audience="review", published_at=T0)
    _item(
        conn,
        review_news,
        "rn",
        served=1,
        audience="review",
        content_type="news_article",
        published_at=T0,
    )
    lists = {"episode_ids": ["item:1", "item:r1"], "news_item_ids": ["item:n1", "item:rn"]}
    theme = {**KEEP, "members": [{"topic_id": "topic:ai", **lists}, {"topic_id": "topic:ml"}]}
    storyline_members = [
        {"topic_id": "topic:ai", "anchor": True, "lift_to_cluster": 3.0, **lists},
        {"topic_id": "topic:ml", "anchor": False, "lift_to_cluster": 2.0},
    ]
    _publish(conn, theme, members=storyline_members)

    def member_lists(kind: str, viewer: Viewer) -> dict[str, list[str]]:
        [cluster] = intents.clusters_of_kind(conn, kind, viewer=viewer)
        ai = next(m for m in cluster["members"] if m["topic_id"] == "topic:ai")
        return {"episode_ids": ai["episode_ids"], "news_item_ids": ai["news_item_ids"]}

    for kind in ("theme", "storyline"):
        assert member_lists(kind, Viewer.PUBLIC) == {
            "episode_ids": ["item:1"],
            "news_item_ids": ["item:n1"],
        }, kind
        assert member_lists(kind, Viewer.ADMIN) == lists, kind
    conn.rollback()


def test_a_theme_or_storyline_names_the_public_no_topic_or_article_only_a_show_in_review_carries(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-138 (Public's review, reproduced): 8b202c9eb filtered the members' item lists only.
    A public theme still listed a member topic only a review show carries, by its label, and its
    ``detail`` named a review source's article; a storyline's ``news_scores`` too, and its members'
    labels are the storyline's search text. The admin read keeps them all."""
    ids = _corpus(conn)
    items = corpus_metadata.tables["corpus.content_items"]
    conn.execute(update(items).values(audience="public"))
    review = _source(conn, "source:review")
    review_news = _source(conn, "source:review-news", content_type="news_article")
    r1 = _item(conn, review, "r1", served=1, audience="review", published_at=T0)
    rn = _item(
        conn,
        review_news,
        "rn",
        served=1,
        audience="review",
        content_type="news_article",
        published_at=T0,
    )
    secret = _typed(conn, "topic:secret", "topic", "SECRET REVIEW TOPIC")
    _item_entity(conn, r1, secret)
    _item_entity(conn, rn, ids["z"], content_type="news_article")
    theme = {
        **_theme("tc:keep", "ai and ml", "topic:ai", "topic:ai", "topic:ml", "topic:secret"),
        "news_members": [
            {"topic_id": "topic:z", "news_item_ids": ["item:n1", "item:rn"]},
            {"topic_id": "topic:only-review", "news_item_ids": ["item:rn"]},
        ],
    }
    storyline_members = [
        {"topic_id": "topic:ai", "anchor": True, "lift_to_cluster": 3.0},
        {"topic_id": "topic:ml", "anchor": False, "lift_to_cluster": 2.0},
        {"topic_id": "topic:secret", "anchor": False, "lift_to_cluster": 1.0},
    ]
    _publish(
        conn,
        theme,
        members=storyline_members,
        news_scores={"item:n1": 1.0, "item:rn": 2.0},
    )

    def read(kind: str, viewer: Viewer) -> tuple[list[str], dict[str, Any]]:
        [cluster] = intents.clusters_of_kind(conn, kind, viewer=viewer)
        return [m["label"] for m in cluster["members"]], cluster["detail"]

    labels, detail = read("theme", Viewer.PUBLIC)
    assert labels == ["AI", "ML"]
    assert detail["news_members"] == [{"topic_id": "topic:z", "news_item_ids": ["item:n1"]}]
    labels, detail = read("storyline", Viewer.PUBLIC)
    assert labels == ["AI", "ML"] and detail["news_scores"] == {"item:n1": 1.0}
    labels, detail = read("theme", Viewer.ADMIN)
    assert labels == ["AI", "ML", "SECRET REVIEW TOPIC"] and len(detail["news_members"]) == 2
    labels, detail = read("storyline", Viewer.ADMIN)
    assert "SECRET REVIEW TOPIC" in labels and "item:rn" in detail["news_scores"]
    conn.rollback()
