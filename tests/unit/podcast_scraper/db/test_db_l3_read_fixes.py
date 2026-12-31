"""L3 read-time fixes (plan row 30, operator 2026-12-02, database docs/wip/l3-review-20261202.md):
the cluster intents serve what a listener may see, so every surface agrees. One test per rule."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import update
from sqlalchemy.engine import Connection

from podcast_scraper.db import graph, intents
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


def _publish(
    conn: Connection,  # noqa: F811
    *themes: dict[str, Any],
    proposals_from: str | None = None,
    **storyline: Any,
) -> None:
    document: dict[str, Any] = {"clusters": [_storyline(**storyline)]}
    if proposals_from is not None:
        # The enricher writes the mode only when it is not "topics" (CRFC-009, Ingestion).
        document["proposals_from"] = proposals_from
    publish_groupings(
        conn,
        Groupings(
            payloads={
                THEMES: {"schema_version": "3", "clusters": list(themes)},
                STORYLINES: document,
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


def test_the_build_as_built_holds_what_the_listener_read_leaves_out(
    conn: Connection,  # noqa: F811
) -> None:
    """What a build reads its own previous build with: none of the listener's read rules."""
    _corpus(conn)
    collapse = _theme("tc:collapse", "ai", "topic:ai", "topic:ai", "topic:a-i", "topic:um")
    _publish(conn, KEEP, collapse)
    assert _theme_ids(conn) == ["tc:keep"]
    built = intents.clusters_as_built(conn, "theme")
    assert [c["natural_id"] for c in built] == ["tc:keep", "tc:collapse"]
    assert [m["topic_id"] for m in built[1]["members"]] == ["topic:ai", "topic:a-i", "topic:um"]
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


def test_p1_a_theme_made_only_of_article_topics_is_kept_by_its_members_news(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-139 row 4a, Common e3abc707: article topics are theme members (``news_members`` is
    empty), so a theme of article topics alone reaches its served news through its members."""
    ids = _corpus(conn)
    w = _typed(conn, "topic:w", "topic", "W")
    _item_entity(conn, ids["n1"], w, content_type="news_article")
    articles = _theme("tc:articles", "z and w", "topic:z", "topic:z", "topic:w")
    unserved = _theme("tc:unserved", "x and w", "topic:x", "topic:x", "topic:um")
    _publish(conn, articles, unserved)
    assert _theme_ids(conn) == ["tc:articles"]
    conn.rollback()


def test_a_theme_p1_hides_is_no_bubble_and_super_theme_parents_stay(
    conn: Connection,  # noqa: F811
) -> None:
    """groups.summary's themes are clusters_of_kind's (database, 2026-12-13): a theme reaching one
    served episode and no served news is not a bubble, for the public and the admin. Storylines
    and the super-theme parents, the bubbles' structure, are unchanged."""
    ids = _corpus(conn)
    items = corpus_metadata.tables["corpus.content_items"]
    conn.execute(update(items).values(audience="public"))
    _item_entity(conn, ids["4"], ids["x"])
    one = _theme("tc:one", "one", "topic:x", "topic:x", "topic:z")
    unserved_news = _theme("tc:unserved-news", "x", "topic:x", "topic:x", "topic:m-l")
    _publish(conn, one, unserved_news)
    for viewer in (Viewer.PUBLIC, Viewer.ADMIN):
        bubbles = {g["id"] for g in graph.groups_summary(conn, "theme", viewer=viewer)["groups"]}
        assert bubbles == {"tc:one"}, viewer
    assert [
        g["id"] for g in graph.groups_summary(conn, "super_theme", viewer=Viewer.ADMIN)["groups"]
    ] == ["sth:tech"]
    assert [
        g["id"] for g in graph.groups_summary(conn, "storyline", viewer=Viewer.ADMIN)["groups"]
    ] == ["thc:machines"]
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


def test_p4_an_episode_storyline_serves_its_own_episodes(
    conn: Connection,  # noqa: F811
) -> None:
    """A storyline the ``episodes`` build formed carries its own episodes (CRFC-009 step 7): P4
    serves those, served ones only and newest first, not what its topics reach."""
    ids = _corpus(conn)
    _item_entity(conn, ids["3"], ids["ml"])  # its topics reach item:1 (anchor) and item:3
    _item_entity(conn, ids["3"], ids["x"])
    own = ["item:2", "item:4", "item:5", "item:6"]  # item:4 is not served
    _publish(conn, KEEP, proposals_from="episodes", episode_ids=own)
    [storyline] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert storyline["episode_ids"] == ["item:6", "item:5", "item:2"]
    conn.rollback()


def test_p4_a_topics_build_ignores_a_storylines_own_episodes(
    conn: Connection,  # noqa: F811
) -> None:
    """Unset, the mode is ``topics``: a list on a storyline changes nothing."""
    ids = _corpus(conn)
    _item_entity(conn, ids["3"], ids["ml"])
    _item_entity(conn, ids["3"], ids["x"])
    _publish(conn, KEEP, episode_ids=["item:5", "item:6"])
    [storyline] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert storyline["episode_ids"] == ["item:3", "item:1"]
    conn.rollback()


def test_p4_an_episode_storylines_own_episodes_follow_the_audience(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-138: the public read names no episode of a show in review."""
    ids = _corpus(conn)
    items = corpus_metadata.tables["corpus.content_items"]
    conn.execute(update(items).values(audience="public"))
    conn.execute(update(items).where(items.c.item_id == ids["5"]).values(audience="review"))
    _publish(conn, KEEP, proposals_from="episodes", episode_ids=["item:2", "item:5"])
    [public] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.PUBLIC)
    [admin] = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert public["episode_ids"] == ["item:2"]
    assert admin["episode_ids"] == ["item:5", "item:2"]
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


def _review_show(conn: Connection) -> None:  # noqa: F811
    """The corpus with everything public, and a review show's episode r1, which alone names
    topic:secret ("SECRET REVIEW TOPIC"), and a review news article rn, which names z."""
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
    _item_entity(conn, r1, _typed(conn, "topic:secret", "topic", "SECRET REVIEW TOPIC"))
    _item_entity(conn, rn, ids["z"], content_type="news_article")


def _members(*topics: str) -> list[dict[str, Any]]:
    return [
        {"topic_id": t, "anchor": n == 0, "lift_to_cluster": 3.0 - n} for n, t in enumerate(topics)
    ]


def _read(conn: Connection, kind: str, viewer: Viewer) -> list[dict[str, Any]]:  # noqa: F811
    return intents.clusters_of_kind(conn, kind, viewer=viewer)


def test_a_theme_or_storyline_lists_the_public_no_member_only_a_show_in_review_carries(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-138 (Public's review, reproduced): 8b202c9eb filtered the members' item lists only;
    a public theme still listed a member topic only a review show carries, by its label, and the
    members' labels are a storyline's search text. The admin read keeps it."""
    _review_show(conn)
    theme = _theme("tc:keep", "ai and ml", "topic:ai", "topic:ai", "topic:ml", "topic:secret")
    # A storyline's earlier names can be a dropped member's label too.
    _publish(
        conn,
        theme,
        members=_members("topic:ai", "topic:ml", "topic:secret"),
        aliases=["SECRET REVIEW TOPIC", "machines"],
    )
    for kind in ("theme", "storyline"):
        [public] = _read(conn, kind, Viewer.PUBLIC)
        [admin] = _read(conn, kind, Viewer.ADMIN)
        assert [m["label"] for m in public["members"]] == ["AI", "ML"], kind
        assert "SECRET REVIEW TOPIC" in [m["label"] for m in admin["members"]], kind
    [public] = _read(conn, "storyline", Viewer.PUBLIC)
    assert public["aliases"] == ["machines"]
    conn.rollback()


def test_a_theme_or_storyline_detail_names_the_public_no_article_of_a_source_in_review(
    conn: Connection,  # noqa: F811
) -> None:
    """A theme's news_members and a storyline's news_scores named a review source's article."""
    _review_show(conn)
    theme = {
        **KEEP,
        "news_members": [
            {"topic_id": "topic:z", "news_item_ids": ["item:n1", "item:rn"]},
            {"topic_id": "topic:only-review", "news_item_ids": ["item:rn"]},
        ],
    }
    _publish(conn, theme, news_scores={"item:n1": 1.0, "item:rn": 2.0})
    [public] = _read(conn, "theme", Viewer.PUBLIC)
    assert public["detail"]["news_members"] == [
        {"topic_id": "topic:z", "news_item_ids": ["item:n1"]}
    ]
    [public] = _read(conn, "storyline", Viewer.PUBLIC)
    assert public["detail"]["news_scores"] == {"item:n1": 1.0}
    [admin] = _read(conn, "theme", Viewer.ADMIN)
    assert len(admin["detail"]["news_members"]) == 2
    [admin] = _read(conn, "storyline", Viewer.ADMIN)
    assert "item:rn" in admin["detail"]["news_scores"]
    conn.rollback()


def test_a_cluster_anchored_on_a_review_show_s_topic_does_not_name_it_to_the_public(
    conn: Connection,  # noqa: F811
) -> None:
    """Public's review of 74b201fbc, reproduced: the members were filtered, the anchor not. A
    theme anchored on topic:secret kept it as its anchor and its label; a storyline is read
    through its anchor, so one anchored there is not the public's at all."""
    _review_show(conn)
    theme = _theme(
        "tc:keep", "topic:secret", "topic:secret", "topic:ai", "topic:ml", "topic:secret"
    )
    _publish(conn, theme, members=_members("topic:secret", "topic:ai", "topic:ml"))
    [public] = _read(conn, "theme", Viewer.PUBLIC)
    assert public["anchor"] is None and public["label"] == "AI"
    assert "secret" not in repr(public).lower()
    assert _read(conn, "storyline", Viewer.PUBLIC) == []
    [admin] = _read(conn, "theme", Viewer.ADMIN)
    assert admin["anchor"] == "topic:secret" and admin["label"] == "SECRET REVIEW TOPIC"
    assert [s["anchor"] for s in _read(conn, "storyline", Viewer.ADMIN)] == ["topic:secret"]
    conn.rollback()


def test_a_storyline_only_a_show_in_review_carries_is_not_the_public_s(
    conn: Connection,  # noqa: F811
) -> None:
    """Public's reviewer reported one coming back with member_count 0 (not reproduced there)."""
    _review_show(conn)
    _publish(conn, KEEP, members=_members("topic:secret"))
    assert _read(conn, "storyline", Viewer.PUBLIC) == []
    assert len(_read(conn, "storyline", Viewer.ADMIN)) == 1
    conn.rollback()


def test_a_cluster_whose_id_spells_a_review_show_s_topic_is_not_the_public_s(
    conn: Connection,  # noqa: F811
) -> None:
    """Database's ruling (a): a cluster's id is a slug of its label, one member's name, so a
    theme that kept its public members still named topic:secret by its id. For the public, a
    cluster whose id slug is an unseen member's or anchor's name is not there, by kind or by
    topic; the admin keeps it. A same-named cluster with only public members stays."""
    _review_show(conn)
    theme = _theme(
        "tc:secret-review-topic", "ai and ml", "topic:ai", "topic:ai", "topic:ml", "topic:secret"
    )
    _publish(
        conn,
        theme,
        KEEP,
        graph_compound_parent_id="thc:secret-review-topic-2",
        members=_members("topic:ai", "topic:ml", "topic:secret"),
    )
    public = [c["natural_id"] for c in _read(conn, "theme", Viewer.PUBLIC)]
    assert public == ["tc:keep"]
    assert _read(conn, "storyline", Viewer.PUBLIC) == []
    by_topic = intents.clusters_of_topics(conn, "theme", ["topic:ai"], viewer=Viewer.PUBLIC)
    assert [c["natural_id"] for c in by_topic] == ["tc:keep"]
    admin = {c["natural_id"] for c in _read(conn, "theme", Viewer.ADMIN)}
    assert admin == {"tc:keep", "tc:secret-review-topic"}
    assert [c["natural_id"] for c in _read(conn, "storyline", Viewer.ADMIN)] == [
        "thc:secret-review-topic-2"
    ]
    conn.rollback()


def test_a_cluster_s_detail_gives_the_public_only_the_keys_it_may_see(
    conn: Connection,  # noqa: F811
) -> None:
    """Database's ruling: the detail is whatever the builder wrote beyond the importer's columns,
    over every audience, so a viewer who does not see review gets an allow-list of it, the news
    filtered and recounted; a key nobody listed (a new builder field) is the admin's alone."""
    _review_show(conn)
    theme = {**KEEP, "unlisted": ["topic:secret"]}
    _publish(
        conn,
        theme,
        news_scores={"item:n1": 1.0, "item:rn": 2.0},
        news_count=2,
        voices={"item:rn": "a review voice"},
    )
    [public] = _read(conn, "storyline", Viewer.PUBLIC)
    assert public["detail"] == {"news_scores": {"item:n1": 1.0}, "news_count": 1}
    [public_theme] = _read(conn, "theme", Viewer.PUBLIC)
    assert "unlisted" not in public_theme["detail"]
    [admin] = _read(conn, "storyline", Viewer.ADMIN)
    assert admin["detail"]["voices"] == {"item:rn": "a review voice"}
    assert admin["detail"]["news_count"] == 2
    [admin_theme] = _read(conn, "theme", Viewer.ADMIN)
    assert admin_theme["detail"]["unlisted"] == ["topic:secret"]
    conn.rollback()


def test_the_clustering_history_names_to_the_public_only_the_storylines_it_is_served(
    conn: Connection,  # noqa: F811
) -> None:
    """Leak 3 (database's audit): /corpus/clustering/health served the last run's changes, by id
    and name, over every storyline. For a viewer who does not see review a change stays only when
    every id it names is a storyline that viewer is served; the admin reads every one."""
    from sqlalchemy import insert

    from podcast_scraper.db.schema import cluster_events

    _review_show(conn)
    _publish(conn, KEEP)
    changes = {
        "created": [
            {"id": "thc:machines", "name": "machines"},
            {"id": "thc:secret-review-topic", "name": "SECRET REVIEW TOPIC"},
        ],
        "absorbed": [
            {"id": "thc:old", "name": "old", "into": "thc:machines", "into_name": "machines"}
        ],
        "gone": [{"id": "thc:gone", "name": "gone"}],
    }
    conn.execute(
        insert(cluster_events).values(
            kind="storyline",
            at=T0,
            source="clustering_history.jsonl",
            changes={"storylines": 2, "changes": changes},
        )
    )
    [public] = intents.cluster_history(conn, "storyline", viewer=Viewer.PUBLIC)
    assert public["changes"] == {
        "created": [{"id": "thc:machines", "name": "machines"}],
        "absorbed": [],
        "gone": [],
    }
    assert public["storylines"] == 2
    [admin] = intents.cluster_history(conn, "storyline", viewer=Viewer.ADMIN)
    assert admin["changes"] == changes
    conn.rollback()
