"""Umbrellas among a few topics and groups, without the corpus's node set (prod #46): the board
summarizer's recap leaves an umbrella topic, and an umbrella storyline, out of a material. The
topics are the published projection build's column; a group's reach is ``app_umbrellas``' rule
(the public catalog's KG episodes that name a member's canonical topic), counted keyed."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.content_types import PODCAST_ONLY
from podcast_scraper.db import intents, projections
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.groupings_rows import cluster_members
from podcast_scraper.server.catalog_rows import catalog_from_rows
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = [pytest.mark.integration]

_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


def _counting(db: Connection) -> tuple[list[str], Callable[..., None]]:
    seen: list[str] = []

    def on(*a: object) -> None:
        seen.append(str(a[2]))

    event.listen(db, "before_cursor_execute", on)
    return seen, on


def _episode_topics(db: Connection) -> list[frozenset[str]]:
    """``app_umbrellas.corpus_episode_topics`` from rows, canonicalised as its build does."""
    canonical = intents.entity_id_map(db, ("topic",))
    by_item = intents.kg_item_nodes(db, PODCAST_ONLY, viewer=Viewer.PUBLIC)
    out = []
    for r in catalog_from_rows(db, viewer=Viewer.PUBLIC):
        if not r.has_kg or r.item_id is None:
            continue
        topics = {str(n["id"]) for n in by_item.get(r.item_id, []) if n.get("type") == "Topic"}
        out.append(frozenset(canonical.get(t, t) for t in topics))
    return out


def test_group_reach_is_app_umbrellas_rule_counted_keyed(conn: Connection) -> None:  # noqa: F811
    import_corpus(conn, _CORPUS, unlisted="public")
    canonical = intents.entity_id_map(conn, ("topic",))
    episodes = _episode_topics(conn)
    groups = cluster_members(conn, ("theme", "storyline"))
    assert len(groups) >= 6 and len(episodes) >= 6, "the fixture must hold groups and episodes"
    expected = {
        g: sum(1 for ep in episodes if ep & {canonical.get(t, t) for t in tids})
        for g, tids in groups.items()
    }
    assert any(expected.values()), "no group reaches an episode: this proves nothing"
    seen, on = _counting(conn)
    try:
        total, reach = intents.topic_group_reach(conn, groups)
        empty = intents.topic_group_reach(conn, {})
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert total == len(episodes)
    assert reach == {g: n for g, n in expected.items() if n}
    assert empty == (total, {})
    assert len(seen) == 3, seen  # the total and the reach; the total alone for no groups
    needed = math.ceil(intents.UMBRELLA_SHARE * total)
    assert intents.umbrella_groups_among(conn, groups) == (
        {g for g, n in expected.items() if n >= needed}
        if total >= intents.UMBRELLA_MIN_ITEMS
        else set()
    )
    conn.rollback()


def test_umbrella_topics_among_read_the_published_projection_build(
    conn: Connection,  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    topics = (
        conn.exec_driver_sql(
            "SELECT natural_id FROM corpus.entities WHERE type = 'topic' ORDER BY natural_id"
        )
        .scalars()
        .all()
    )
    asked = list(topics[:40]) + ["topic:no-such"]
    assert len(asked) == 41, "the fixture must hold topics, or this proves nothing"
    assert intents.umbrella_topics_among(conn, asked) is None, "no published build: no answer"
    projections.build_in(conn)
    # The fixture is too small for an umbrella by the rule; the read is the stored column, so
    # three of the asked topics' canonicals are marked, as a larger corpus's build would.
    marked = conn.exec_driver_sql(
        "UPDATE corpus.entity_item_counts c SET umbrella = true FROM corpus.entities e"
        " WHERE c.entity_id = e.canonical_id AND e.natural_id = ANY(%s)"
        " AND c.build_id = (SELECT build_id FROM corpus.projection_builds"
        " WHERE state = 'published') RETURNING c.entity_id",
        (topics[3:12:3],),
    ).all()
    assert marked, "the marked topics must have counts rows"
    seen, on = _counting(conn)
    try:
        found = intents.umbrella_topics_among(conn, asked)
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert found == intents.umbrella_natural_ids(conn) & set(asked)
    assert found >= set(topics[3:12:3]), found
    assert len(seen) == 1, seen
    conn.rollback()
