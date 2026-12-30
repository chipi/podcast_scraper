"""An item's KG edge whose entity has no node in that item (row 62): the KG built from rows skips
that edge with one warning per item, and serves every item of the chunk; ``db check-corpus``'s
``kg_edges_have_nodes`` reports the edge."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
from podcast_scraper.db.corpus_entities import stored_node_props
from podcast_scraper.db.schema import content_items, item_nodes
from tests.unit.podcast_scraper.db.test_db_check_corpus import (  # noqa: F401
    _ITEM_ENTITY,
    conn,
    corpus,
    engine,
    PUBLISHED,
)


def _second_with_a_node(conn: Connection, corpus: SimpleNamespace) -> int:  # noqa: F811
    ep2 = conn.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == "ep-2")
    ).scalar_one()
    conn.execute(
        insert(item_nodes).values(
            item_id=ep2,
            entity_id=corpus.person,
            position=0,
            props=stored_node_props({"name": "Jane Doe"}, "person:jane-doe"),
        )
    )
    return int(ep2)


def test_an_edge_with_no_node_is_skipped_and_every_item_is_served(
    conn: Connection, corpus: SimpleNamespace, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    ep2 = _second_with_a_node(conn, corpus)
    before = kg_artifacts_from_rows(conn, [corpus.item, ep2])
    assert not conn.execute(
        text("SELECT 1 FROM corpus.item_nodes WHERE item_id = :i AND entity_id = :e"),
        {"i": corpus.item, "e": corpus.alias},
    ).first()
    conn.execute(
        text(_ITEM_ENTITY + " VALUES (:i, :e, 'mentions', :p, 'podcast_episode')"),
        {"i": corpus.item, "e": corpus.alias, "p": PUBLISHED},
    )
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.db.artifacts_from_rows"):
        after = kg_artifacts_from_rows(conn, [corpus.item, ep2])
    assert after == before
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"item {corpus.item}" in warnings[0] and "1 edge" in warnings[0]
    assert f"({corpus.item}, {corpus.alias})" in warnings[0]


def test_one_warning_per_item_counts_its_skipped_edges(
    conn: Connection, corpus: SimpleNamespace, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    for role in ("mentions", "contributes_to"):
        conn.execute(
            text(_ITEM_ENTITY + " VALUES (:i, :e, :r, :p, 'podcast_episode')"),
            {"i": corpus.item, "e": corpus.alias, "r": role, "p": PUBLISHED},
        )
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.db.artifacts_from_rows"):
        kg_artifacts_from_rows(conn, [corpus.item])
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "2 edge" in warnings[0]
