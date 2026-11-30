"""``db.sidecars.put_sidecar``, the one ``item_sidecars`` writer: the import's no-replace form and
a live stage's upsert (database, 2026-11-30: Common's GI stage stores the bridge through it)."""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_documents import DocumentRefused
from podcast_scraper.db.schema import item_sidecars
from podcast_scraper.db.sidecars import put_sidecar
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

BRIDGE = {"schema_version": "1", "identities": [{"id": "topic:ai", "display_name": "AI"}]}


def _stored(conn: Connection, item_id: int) -> list[tuple]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            select(item_sidecars.c.kind, item_sidecars.c.body, item_sidecars.c.updated_at).where(
                item_sidecars.c.item_id == item_id
            )
        ).all()
    ]


def test_a_live_write_upserts_one_row_per_item_and_kind(conn: Connection) -> None:  # noqa: F811
    item_id = _item(conn, _source(conn), "1")
    assert put_sidecar(conn, item_id, "bridge", BRIDGE) is True
    first = _stored(conn, item_id)
    assert [(k, b) for k, b, _ in first] == [("bridge", BRIDGE)]
    assert put_sidecar(conn, item_id, "bridge", BRIDGE) is False
    assert _stored(conn, item_id) == first
    changed = {**BRIDGE, "identities": []}
    assert put_sidecar(conn, item_id, "bridge", changed) is True
    assert [(k, b) for k, b, _ in _stored(conn, item_id)] == [("bridge", changed)]
    conn.rollback()


def test_the_imports_write_keeps_an_equal_row_and_refuses_another(
    conn: Connection,  # noqa: F811
) -> None:
    item_id = _item(conn, _source(conn), "1")
    assert put_sidecar(conn, item_id, "bridge", BRIDGE, replace=False) is True
    assert put_sidecar(conn, item_id, "bridge", BRIDGE, replace=False) is False
    with pytest.raises(DocumentRefused, match="already has another value"):
        put_sidecar(conn, item_id, "bridge", {"identities": []}, replace=False)
    assert [(k, b) for k, b, _ in _stored(conn, item_id)] == [("bridge", BRIDGE)]
    conn.rollback()
