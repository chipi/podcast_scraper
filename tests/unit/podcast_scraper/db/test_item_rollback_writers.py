"""``content_items.rolled_back`` is an operator's (corpus_0050), never a document's: both writers
compute ``served`` with the stored value and never write it, so a re-sync or a re-import of a
rolled-back episode neither serves it again nor refuses it."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_rows import served_from
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import normalize_url
from tests._corpus_rows import write_episode
from tests._database import worker_database_url


@pytest.fixture
def conn() -> Iterator[Connection]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        transaction = connection.begin()
        yield connection
        transaction.rollback()
    engine.dispose()


def _doc(title: str) -> dict[str, Any]:
    return {
        "feed": {"feed_id": "rb-feed", "title": "Show"},
        "episode": {"episode_id": "rb-1", "title": title, "published_date": "2024-01-02"},
    }


def _row(conn: Connection, natural_id: str) -> Any:
    return (
        conn.execute(select(content_items).where(content_items.c.natural_id == natural_id))
        .mappings()
        .one()
    )


def _roll_back(conn: Connection, natural_id: str) -> None:
    conn.execute(
        update(content_items)
        .where(content_items.c.natural_id == natural_id)
        .values(rolled_back=True, served=0)
    )


def test_the_rule_gives_a_rolled_back_item_no_service() -> None:
    kept = {"unusable": False, "withheld": False, "text_kept": True}
    assert served_from(**kept) == 1
    assert served_from(**kept, rolled_back=True) == 0


def test_a_re_sync_of_a_rolled_back_episode_writes_its_title_and_keeps_it_rolled_back(
    conn: Connection,
) -> None:
    source_id = ensure_source(conn, _doc("First"))
    item_id = upsert_item(conn, _doc("First"), source_id, metadata_relpath="m/rb-1.json")
    assert _row(conn, "rb-1")["served"] == 1
    _roll_back(conn, "rb-1")

    again = upsert_item(conn, _doc("Renamed"), source_id, metadata_relpath="m/rb-1.json")

    stored = _row(conn, "rb-1")
    assert again == item_id
    assert (stored["title"], stored["rolled_back"], stored["served"]) == ("Renamed", True, 0)


def test_an_import_over_the_same_files_finds_a_rolled_back_item_equal(
    conn: Connection, tmp_path: Path
) -> None:
    write_episode(tmp_path, "feeds/f/run_R1/metadata/0001 - Ep", episode_id="rb-imp", title="Ep")
    first = import_corpus(conn, tmp_path, derived=False, unlisted="public")
    assert not first.refused, first.refused
    assert _row(conn, "rb-imp")["served"] == 1
    _roll_back(conn, "rb-imp")

    second = import_corpus(conn, tmp_path, derived=False, unlisted="public")

    stored = _row(conn, "rb-imp")
    assert not second.refused, second.refused
    assert (stored["rolled_back"], stored["served"]) == (True, 0)
