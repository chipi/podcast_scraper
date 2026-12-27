"""A few entities' canonical ids, and which of them a viewer is shown, without the corpus's node
set (prod #46): the board summarizer's reference pass judges a listener's followed topics, people
and organisations, and the recap names an episode's. Each is the whole read's answer for those ids:
``entity_id_map``'s, and the KG index's entity ids (``kg_entity_ids``)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Connection

from podcast_scraper.content_types import PODCAST_ONLY
from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = [pytest.mark.integration]

_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


def _counting(db: Connection) -> tuple[list[str], Callable[..., None]]:
    seen: list[str] = []

    def on(*a: object) -> None:
        seen.append(str(a[2]))

    event.listen(db, "before_cursor_execute", on)
    return seen, on


def _ids(db: Connection) -> list[str]:
    return list(
        db.exec_driver_sql(
            "SELECT natural_id FROM corpus.entities WHERE type IN ('person', 'org', 'topic')"
            " ORDER BY natural_id"
        )
        .scalars()
        .all()
    )


def _join_some(db: Connection) -> None:
    """The import writes no join (the identity ledger's step does): join every fifth entity of
    each type to the one before it, as a ledger would."""
    db.exec_driver_sql(
        "UPDATE corpus.entities e SET canonical_id = prev.entity_id FROM ("
        " SELECT entity_id, lag(entity_id) OVER (PARTITION BY type ORDER BY natural_id) AS prev_id,"
        " row_number() OVER (PARTITION BY type ORDER BY natural_id) AS n"
        " FROM corpus.entities WHERE type IN ('person', 'org', 'topic')) j"
        " JOIN corpus.entities prev ON prev.entity_id = j.prev_id"
        " WHERE e.entity_id = j.entity_id AND j.n %% 5 = 0"
    )


def test_entity_id_map_of_is_the_whole_maps_entries_of_those_ids(
    conn: Connection,  # noqa: F811
) -> None:
    import_corpus(conn, _CORPUS, unlisted="public")
    _join_some(conn)
    types = ("person", "org", "topic")
    whole = intents.entity_id_map(conn, types)
    ids = _ids(conn)
    assert whole, "the fixture must join some entities, or this proves nothing"
    asked = sorted(set(list(whole)[::2]) | set(ids[::7])) + ["topic:no-such"]
    seen, on = _counting(conn)
    try:
        found = intents.entity_id_map_of(conn, asked, types)
        none = intents.entity_id_map_of(conn, [], types)
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert found == {k: v for k, v in whole.items() if k in set(asked)}
    assert none == {}
    assert len(seen) == 1, seen
    assert len({k.split(":", 1)[0] for k in found}) >= 2, found
    topics_only = intents.entity_id_map_of(conn, asked, ("topic",))
    assert topics_only == {k: v for k, v in found.items() if k.startswith("topic:")}
    assert topics_only and len(topics_only) < len(found)
    assert intents.entity_id_map_of(conn, asked, ()) == {}
    conn.rollback()


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_items_naming_are_the_kg_items_naming_each_ids_canonical_group(
    conn: Connection,  # noqa: F811
    viewer: Viewer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole reads' answer: an item names an id when one of its KG nodes (``kg_item_nodes``)
    has the same canonical (``entity_id_map``). With joins, so a node names an id through an alias;
    a show in review (ADMIN sees it), an unserved item and an item with no KG."""
    from tests._small_intent_cap import at_the_real_cap

    # One statement up to the real cap; its callers chunk by it (``tests._small_intent_cap``).
    at_the_real_cap(monkeypatch)
    import_corpus(conn, _CORPUS, unlisted="public")
    _join_some(conn)
    items = list(
        conn.exec_driver_sql(
            "SELECT item_id FROM corpus.content_items WHERE has_kg AND served = 1"
            " AND content_type = 'podcast_episode' ORDER BY item_id"
        ).scalars()
    )
    assert len(items) >= 6, "the fixture must hold KG episodes, or this proves nothing"
    conn.exec_driver_sql(
        "UPDATE corpus.content_items SET served = 0, unusable = true WHERE item_id = %s",
        (items[0],),
    )
    conn.exec_driver_sql(
        "UPDATE corpus.content_items SET has_kg = false WHERE item_id = %s", (items[1],)
    )
    conn.exec_driver_sql(
        "UPDATE corpus.content_items SET audience = 'review' WHERE source_id = ("
        " SELECT source_id FROM corpus.content_items WHERE item_id = %s)",
        (items[-1],),
    )
    conn.exec_driver_sql(
        "UPDATE corpus.content_items SET content_type = 'news_article' WHERE item_id = %s",
        (items[2],),
    )
    asked = _ids(conn)[::3] + ["topic:no-such"]
    canonical = intents.entity_id_map(conn, ("person", "org", "topic"))

    def expected(types: tuple[str, ...]) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        for item_id, of_item in intents.kg_item_nodes(conn, types, viewer=viewer).items():
            groups = {canonical.get(n["id"], n["id"]) for n in of_item}
            for a in asked:
                if canonical.get(a, a) in groups:
                    out.setdefault(a, set()).add(item_id)
        return out

    podcasts, news = expected(tuple(PODCAST_ONLY)), expected(("news_article",))
    nodes = intents.kg_item_nodes(conn, PODCAST_ONLY, viewer=viewer)
    assert any(
        canonical.get(a, a) != a for a in podcasts
    ), "no asked alias is named: the canonical join is not proven"
    # The other way: a canonical asked, and an item that holds only an alias of it.
    assert any(
        canonical.get(a, a) == a and a not in {n["id"] for n in nodes[i]}
        for a, of_a in podcasts.items()
        for i in of_a
    ), "no item names an asked canonical by an alias alone: the group join is not proven"
    assert news, "the news article names nothing asked: the type filter is not proven"
    seen, on = _counting(conn)
    try:
        found = intents.items_naming(conn, asked, PODCAST_ONLY, viewer=viewer)
        assert intents.items_naming(conn, [], PODCAST_ONLY, viewer=viewer) == {}
        assert intents.items_naming(conn, asked, (), viewer=viewer) == {}
    finally:
        event.remove(conn, "before_cursor_execute", on)
    assert found == podcasts
    assert len(seen) == 1, seen
    assert intents.items_naming(conn, asked, ("news_article",), viewer=viewer) == news
    with pytest.raises(ValueError):
        intents.items_naming(
            conn, [f"topic:{i}" for i in range(intents.MAX_KEYS + 1)], PODCAST_ONLY, viewer=viewer
        )
    conn.rollback()


def test_items_naming_tell_the_viewers_apart(conn: Connection) -> None:  # noqa: F811
    import_corpus(conn, _CORPUS, unlisted="public")
    conn.exec_driver_sql(
        "UPDATE corpus.content_items SET audience = 'review' WHERE source_id = ("
        " SELECT min(source_id) FROM corpus.content_items WHERE content_type = 'podcast_episode')"
    )
    asked = _ids(conn)
    public = intents.items_naming(conn, asked, PODCAST_ONLY, viewer=Viewer.PUBLIC)
    admin = intents.items_naming(conn, asked, PODCAST_ONLY, viewer=Viewer.ADMIN)
    assert public != admin
    assert all(public.get(a, set()) <= admin.get(a, set()) for a in asked)
    conn.rollback()
