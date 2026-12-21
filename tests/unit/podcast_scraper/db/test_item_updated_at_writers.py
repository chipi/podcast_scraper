"""Plan row 46: every public writer of what an item serves (its documents, KG rows, sidecars,
bridge and flags) sets that item's ``content_items.updated_at`` to ``now()`` in the same
transaction, and an unrelated item's does not move; a write that changes nothing stamps nothing.
Readers key per-item caches on it (player-api's reel key; row 45's nightly scoring)."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pytest
from sqlalchemy import select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import corpus_writer
from podcast_scraper.db.corpus_writer import sync_documents, transcript_files
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

PAST = datetime(2020, 1, 1, tzinfo=timezone.utc)
BASE = "0001 - An episode_abc"
KG = (
    Path(__file__).resolve().parents[3]
    / "fixtures/app-validation-corpus/v3/feeds/p01/run_20260101-000000/metadata/p01_e01.kg.json"
)
ITEM = {"published_at": None, "content_type": "podcast_episode"}


def _two_items(db: Connection) -> tuple[int, int]:
    source = _source(db)
    return _item(db, source, "a"), _item(db, source, "b")


def _age(db: Connection) -> None:
    db.execute(update(content_items).values(updated_at=PAST))


def _stamped(db: Connection, *items: int) -> dict[int, bool]:
    rows = db.execute(
        select(content_items.c.item_id, content_items.c.updated_at > PAST).where(
            content_items.c.item_id.in_(items)
        )
    ).all()
    return {int(r[0]): bool(r[1]) for r in rows}


def _documents(tmp_path: Path) -> Callable[[Connection, int], object]:
    (tmp_path / f"{BASE}.txt").write_text("Hello.\n", encoding="utf-8")
    files = transcript_files(tmp_path, BASE, "en")
    return lambda db, item: sync_documents(db, item, files, change_kind="corrected")


def _kg(tmp_path: Path) -> Callable[[Connection, int], object]:
    meta = tmp_path / "ep.metadata.json"
    shutil.copy(KG, tmp_path / "ep.kg.json")
    return lambda db, item: corpus_writer.write_kg(db, meta, item, ITEM)


def _sidecar(tmp_path: Path) -> Callable[[Connection, int], object]:
    meta = tmp_path / "ep.metadata.json"
    (tmp_path / "ep.context.json").write_text('{"context": 1}', encoding="utf-8")
    transcript = tmp_path / f"{BASE}.txt"
    return lambda db, item: corpus_writer.write_modules(db, item, [], [], transcript, meta, None)


def _bridge(tmp_path: Path) -> Callable[[Connection, int], object]:
    meta = tmp_path / "ep.metadata.json"
    (tmp_path / "ep.bridge.json").write_text('{"identities": []}', encoding="utf-8")
    return lambda db, item: corpus_writer.write_bridge(db, item, meta)


@pytest.mark.parametrize("writer", [_documents, _kg, _sidecar, _bridge])
def test_a_writer_stamps_its_item_and_not_another_and_an_unchanged_write_stamps_nothing(
    conn: Connection, tmp_path: Path, writer: Callable  # noqa: F811
) -> None:
    write = writer(tmp_path)
    item, other = _two_items(conn)
    _age(conn)
    write(conn, item)
    assert _stamped(conn, item, other) == {item: True, other: False}
    _age(conn)
    write(conn, item)
    assert _stamped(conn, item, other) == {item: False, other: False}
    conn.rollback()


def test_the_flags_writer_stamps_its_item_and_not_another(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    item, other = _two_items(conn)
    _age(conn)
    shown = {"has_gi": False, "has_kg": False, "has_moments": True}
    monkeypatch.setattr(corpus_writer, "item_flags", lambda *args: shown)
    assert corpus_writer.write_flags(conn, tmp_path, "m.json", item, ITEM) is True
    assert _stamped(conn, item, other) == {item: True, other: False}
    _age(conn)
    assert corpus_writer.write_flags(conn, tmp_path, "m.json", item, ITEM) is False
    assert _stamped(conn, item, other) == {item: False, other: False}
    conn.rollback()


def test_the_served_catalog_reads_the_items_updated_at(conn: Connection) -> None:  # noqa: F811
    from podcast_scraper.db import intents

    source = _source(conn)
    item = _item(conn, source, "c", type_attrs={"metadata_relative_path": "m/c.metadata.json"})
    _age(conn)
    [row] = [
        r
        for r in intents.catalog_items(conn, ["podcast_episode"], viewer=Viewer.ADMIN)
        if r["item_id"] == item
    ]
    assert row["updated_at"] == PAST
    conn.rollback()
