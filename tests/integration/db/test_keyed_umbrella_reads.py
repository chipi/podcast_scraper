"""Umbrellas among a few topics and groups, without the corpus's node set (prod #46): the board
summarizer's recap leaves an umbrella topic, and an umbrella storyline, out of a material. The
topics are the published projection build's column; a group's reach is ``app_umbrellas``' rule
(the catalog's KG episodes that name a member's canonical topic), counted keyed."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Mapping

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.content_types import PODCAST_ONLY
from podcast_scraper.db import intents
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


def _ids(db: Connection, sql: str, *args: object) -> list:
    return list(db.exec_driver_sql(sql, args or None).scalars().all())


def _join_topics(db: Connection) -> None:
    """The import writes no join: join every fifth topic to the one before it, as a ledger would,
    so an episode reaches a group through an alias of a member, not only the member itself."""
    db.exec_driver_sql(
        "UPDATE corpus.entities e SET canonical_id = j.prev_id FROM ("
        " SELECT entity_id, lag(entity_id) OVER (ORDER BY natural_id) AS prev_id,"
        " row_number() OVER (ORDER BY natural_id) AS n"
        " FROM corpus.entities WHERE type = 'topic') j"
        " WHERE e.entity_id = j.entity_id AND j.n %% 5 = 0"
    )


def _vary_items(db: Connection) -> None:
    """Items the rule must leave out or tell apart: one unserved, one with no KG, one made a news
    article, and one show's items put in review (served, not public: ADMIN sees them)."""
    items = _ids(
        db,
        "SELECT item_id FROM corpus.content_items WHERE has_kg AND served = 1"
        " AND content_type = 'podcast_episode' ORDER BY item_id",
    )
    assert len(items) >= 8, "the fixture must hold KG episodes, or this proves nothing"
    db.exec_driver_sql(
        "UPDATE corpus.content_items SET served = 0, unusable = true WHERE item_id = %s",
        (items[0],),
    )
    db.exec_driver_sql(
        "UPDATE corpus.content_items SET has_kg = false WHERE item_id = %s", (items[1],)
    )
    db.exec_driver_sql(
        "UPDATE corpus.content_items SET content_type = 'news_article' WHERE item_id = %s",
        (items[2],),
    )
    db.exec_driver_sql(
        "UPDATE corpus.content_items SET audience = 'review' WHERE source_id = ("
        " SELECT source_id FROM corpus.content_items WHERE item_id = %s)",
        (items[-1],),
    )


def _expected(db: Connection, groups: Mapping[str, list[str]], viewer: Viewer) -> dict[str, int]:
    """``app_umbrellas``' group reach, as its build computes it, over the rows for ``viewer``."""
    canonical = intents.entity_id_map(db, ("topic",))
    by_item = intents.kg_item_nodes(db, PODCAST_ONLY, viewer=viewer)
    episodes = []
    for r in catalog_from_rows(db, viewer=viewer):
        if not r.has_kg or r.item_id is None:
            continue
        topics = {str(n["id"]) for n in by_item.get(r.item_id, []) if n.get("type") == "Topic"}
        episodes.append(frozenset(canonical.get(t, t) for t in topics))
    reach = {
        g: sum(1 for ep in episodes if ep & {canonical.get(t, t) for t in tids})
        for g, tids in groups.items()
    }
    return {g: n for g, n in reach.items() if n} | {"": len(episodes)}


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_group_reach_is_app_umbrellas_rule_counted_keyed(
    conn: Connection, viewer: Viewer  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    groups = cluster_members(conn, ("theme", "storyline"))
    assert len(groups) >= 6, "the fixture must hold groups, or this proves nothing"
    unjoined = _expected(conn, groups, viewer)
    _join_topics(conn)
    _vary_items(conn)
    # A person under a topic's canonical: a node of another type is no topic of the group.
    conn.exec_driver_sql(
        "UPDATE corpus.entities SET canonical_id = (SELECT canonical_id FROM corpus.entities"
        " WHERE natural_id = %s) WHERE entity_id = (SELECT min(entity_id) FROM corpus.entities"
        " WHERE type = 'person')",
        (next(t for tids in groups.values() for t in tids),),
    )
    expected = _expected(conn, groups, viewer)
    total = expected.pop("")
    assert expected != {g: n for g, n in unjoined.items() if g}, "the joins must change a reach"
    seen, on = _counting(conn)
    try:
        got_total, reach = intents.topic_group_reach(conn, groups, viewer=viewer)
        empty = intents.topic_group_reach(conn, {}, viewer=viewer)
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert got_total == total
    assert reach == expected
    assert empty == (total, {})
    assert len(seen) == 3, seen  # the total and the reach; the total alone for no groups
    conn.rollback()


def test_group_reach_is_bounded_like_every_keyed_read(conn: Connection) -> None:  # noqa: F811
    with pytest.raises(ValueError):
        intents.topic_group_reach(conn, {f"g{i}": ["topic:a"] for i in range(intents.MAX_KEYS + 1)})
    with pytest.raises(ValueError):
        intents.topic_group_reach(
            conn, {"g": [f"topic:{i}" for i in range(intents.MAX_GROUP_TOPICS + 1)]}
        )


def test_an_umbrella_group_is_one_at_exactly_the_share(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The fixture is too small for an umbrella at the real share, so the share is set to put the
    line exactly on a reach the corpus has: that reach is an umbrella, one less is not."""
    import_corpus(conn, _CORPUS, unlisted="public")
    topics = _ids(conn, "SELECT natural_id FROM corpus.entities WHERE type = 'topic'")
    total, reach = intents.topic_group_reach(conn, {t: [t] for t in topics})
    by_reach: dict[int, str] = {}
    for t, n in sorted(reach.items()):
        by_reach.setdefault(n, t)
    line = next(n for n in sorted(by_reach, reverse=True) if n - 1 in by_reach)
    at, below = by_reach[line], by_reach[line - 1]
    monkeypatch.setattr(intents, "UMBRELLA_SHARE", (line - 0.5) / total)
    monkeypatch.setattr(intents, "UMBRELLA_MIN_ITEMS", total)
    assert math.ceil(intents.UMBRELLA_SHARE * total) == line
    assert intents.umbrella_groups_among(conn, {"at": [at], "below": [below]}) == {"at"}
    monkeypatch.setattr(intents, "UMBRELLA_MIN_ITEMS", total + 1)
    assert intents.umbrella_groups_among(conn, {"at": [at], "below": [below]}) == set()
    conn.rollback()


def test_umbrella_topics_among_read_the_published_projection_build(
    conn: Connection,  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    topics = _ids(
        conn, "SELECT natural_id FROM corpus.entities WHERE type = 'topic' ORDER BY natural_id"
    )
    asked = list(topics[:40]) + ["topic:no-such"]
    assert len(asked) == 41, "the fixture must hold topics, or this proves nothing"
    # An alias whose canonical is an umbrella is an umbrella, though its own row is not marked.
    conn.exec_driver_sql(
        "UPDATE corpus.entities SET canonical_id = (SELECT entity_id FROM corpus.entities"
        " WHERE natural_id = %s) WHERE natural_id = %s",
        (topics[60], topics[30]),
    )
    assert intents.umbrella_topics_among(conn, asked) is None, "no published build: no answer"
    # The read is the stored column: a retired build and a published one, written as the
    # projections build writes them (the whole build is not needed to read one column).
    build = (
        "INSERT INTO corpus.projection_builds (state, published_at) VALUES (%s, now())"
        " RETURNING build_id"
    )
    old = conn.exec_driver_sql(build, ("retired",)).scalar_one()
    published = conn.exec_driver_sql(build, ("published",)).scalar_one()
    assert intents.umbrella_topics_among(conn, asked) == set(), "a build, no umbrella: none"
    mark = (
        "INSERT INTO corpus.entity_item_counts (build_id, entity_id, items, insights, umbrella)"
        " SELECT DISTINCT %s, e.canonical_id, 0, 0, true FROM corpus.entities e"
        " WHERE e.natural_id = ANY(%s) RETURNING entity_id"
    )
    assert conn.exec_driver_sql(mark, (published, list(topics[3:12:3]) + [topics[60]])).all()
    assert conn.exec_driver_sql(mark, (old, [topics[20]])).all(), "the old build's mark"
    seen, on = _counting(conn)
    try:
        found = intents.umbrella_topics_among(conn, asked)
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert found == intents.umbrella_natural_ids(conn) & set(asked)
    assert found == set(topics[3:12:3]) | {topics[30]}, found
    assert len(seen) == 1, seen
    conn.rollback()
