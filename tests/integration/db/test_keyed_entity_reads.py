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

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_items import import_corpus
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
