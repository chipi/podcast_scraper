"""A cluster member's stored ``episode_ids`` and ``news_item_ids`` (the enricher's lists, kept as
written) name only items that are served now (corpus_0050): an item an operator rolled back, or
that became unusable, is in the stored list until the next build and in no read."""

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_ids,
    cluster_members,
    clusters,
    entities,
    item_entities,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings_rows
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _item,
    _source,
    conn,
    url,
)

pytestmark = pytest.mark.unit


def _topic(c: Connection, natural_id: str) -> int:
    entity_id: int = c.execute(
        insert(entities)
        .values(
            natural_id=natural_id, type="topic", label=natural_id[6:], normalized_label=natural_id
        )
        .returning(entities.c.entity_id)
    ).scalar_one()
    return entity_id


def _cluster(
    c: Connection,
    build: int,
    kind: str,
    natural_id: str,
    members: list[int],
    detail: dict[str, Any] | None = None,
) -> None:
    cluster_id = c.execute(
        insert(cluster_ids)
        .values(kind=kind, natural_id=natural_id)
        .returning(cluster_ids.c.cluster_id)
    ).scalar_one()
    c.execute(
        insert(clusters).values(
            build_id=build,
            cluster_id=cluster_id,
            kind=kind,
            label=natural_id,
            position=0,
            member_count=len(members),
            detail={
                **(detail or {}),
                "member_items": {
                    "topic:one": {
                        "episode_ids": ["ep-a", "ep-rolled", "ep-unusable", "ep-ghost"],
                        "news_item_ids": ["news-a", "news-rolled"],
                    }
                },
            },
        )
    )
    for position, entity_id in enumerate(members):
        c.execute(
            insert(cluster_members).values(
                build_id=build, cluster_id=cluster_id, entity_id=entity_id, position=position
            )
        )


def _world(c: Connection, detail: dict[str, Any] | None = None) -> None:
    source = _source(c, audience="public")
    items: dict[str, dict[str, Any]] = {
        "ep-a": {},
        "ep-b": {},
        "ep-rolled": {"served": 0, "rolled_back": True},
        "ep-unusable": {"served": 0, "unusable": True},
        "news-a": {"content_type": "news_article"},
        "news-rolled": {"content_type": "news_article", "served": 0, "rolled_back": True},
    }
    ids = {n: _item(c, source, n, natural_id=n, audience="public", **f) for n, f in items.items()}
    one, two = _topic(c, "topic:one"), _topic(c, "topic:two")
    for item in (ids["ep-a"], ids["ep-b"]):
        for entity in (one, two):
            c.execute(
                insert(item_entities).values(
                    item_id=item, entity_id=entity, role="mentions", content_type="podcast_episode"
                )
            )
    build = c.execute(
        insert(cluster_builds)
        .values(rule_version="files", state="published")
        .returning(cluster_builds.c.build_id)
    ).scalar_one()
    _cluster(c, build, "theme", "tc:one", [one, two], detail)
    _cluster(c, build, "storyline", "thc:one", [one, two], detail)


def _member(found: list[dict[str, Any]], natural_id: str) -> dict[str, Any]:
    cluster = next(row for row in found if row["natural_id"] == natural_id)
    return next(m for m in cluster["members"] if m["topic_id"] == "topic:one")


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN], ids=["public", "admin"])
def test_a_theme_members_stored_lists_name_only_served_items(
    conn: Connection, viewer: Viewer  # noqa: F811
) -> None:
    trans = conn.begin()
    try:
        _world(conn)
        member = _member(intents.clusters_of_kind(conn, "theme", viewer=viewer), "tc:one")
        # ep-ghost has no row: only a row can say an item is not served.
        assert member["episode_ids"] == ["ep-a", "ep-ghost"]
        assert member["news_item_ids"] == ["news-a"]
    finally:
        trans.rollback()


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN], ids=["public", "admin"])
def test_a_storylines_episodes_are_only_served_ones(
    conn: Connection, viewer: Viewer  # noqa: F811
) -> None:
    trans = conn.begin()
    try:
        _world(conn)
        storylines = intents.clusters_of_kind(conn, "storyline", viewer=viewer)
        storyline = next(row for row in storylines if row["natural_id"] == "thc:one")
        assert groupings_rows.storyline_episode_ids(storyline) == frozenset({"ep-a", "ep-ghost"})
    finally:
        trans.rollback()


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN], ids=["public", "admin"])
def test_a_rolled_back_news_item_leaves_the_theme_and_storyline_detail(
    conn: Connection, viewer: Viewer  # noqa: F811
) -> None:
    """Whoever reads, the detail's ``news_members`` and ``news_scores`` do not name an unserved
    news item (a member whose only article it was goes with it); the admin keeps the other keys."""
    trans = conn.begin()
    try:
        _world(
            conn,
            {
                "news_members": [
                    {"topic_id": "topic:two", "news_item_ids": ["news-a", "news-rolled"]},
                    {"topic_id": "topic:three", "news_item_ids": ["news-rolled"]},
                ],
                "news_scores": {"news-a": 0.5, "news-rolled": 0.7},
                "news_count": 2,
                "builder_note": "kept for the admin",
            },
        )
        for kind in ("theme", "storyline"):
            row = intents.clusters_of_kind(conn, kind, viewer=viewer)[0]
            detail = row["detail"]
            assert "news-rolled" not in json.dumps(row, default=str), kind
            assert detail["news_members"] == [
                {"topic_id": "topic:two", "news_item_ids": ["news-a"]}
            ]
            assert detail["news_scores"] == {"news-a": 0.5} and detail["news_count"] == 1
            assert ("builder_note" in detail) is (viewer is Viewer.ADMIN)
    finally:
        trans.rollback()
