"""corpus_0034_audience (RFC-138 §2, §7): who sees a source's items, on the source and on each
item, ``review`` by default (fail-closed), every row that exists when it lands ``public``."""

from __future__ import annotations

from typing import Iterator

import pytest
from alembic import command
from sqlalchemy import create_engine, select, text, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import migrate
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.db.settings import normalize_url
from tests._database import worker_database_url

_BEFORE = "corpus_0033_reimport_storage"
_TABLES = {"sources": (sources, "source_id"), "content_items": (content_items, "item_id")}


@pytest.fixture
def url() -> str:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    return found


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _source(conn: Connection, natural_id: str) -> int:
    return int(
        conn.execute(
            text(
                "INSERT INTO corpus.sources (natural_id, content_type, title) "
                "VALUES (:n, 'podcast_episode', 'A') RETURNING source_id"
            ),
            {"n": natural_id},
        ).scalar_one()
    )


def _item(conn: Connection, source_id: int, natural_id: str) -> int:
    return int(
        conn.execute(
            text(
                "INSERT INTO corpus.content_items "
                "(natural_id, slug, source_id, external_item_id, content_type, title) "
                "VALUES (:n, :n, :s, :n, 'podcast_episode', 'T') RETURNING item_id"
            ),
            {"n": natural_id, "s": source_id},
        ).scalar_one()
    )


def _audience(conn: Connection, table: str, value: int) -> str:
    t, key = _TABLES[table]
    return str(conn.execute(select(t.c.audience).where(t.c[key] == value)).scalar_one())


def _columns(conn: Connection) -> set[tuple[str, str]]:
    return {
        (r.table_name, r.column_name)
        for r in conn.execute(
            text(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = 'corpus' AND column_name = 'audience'"
            )
        )
    }


def test_a_new_source_and_item_are_in_review_by_default(conn: Connection) -> None:
    source = _source(conn, "podcast:new")
    item = _item(conn, source, "e1")
    assert _audience(conn, "sources", source) == "review"
    assert _audience(conn, "content_items", item) == "review"


@pytest.mark.parametrize("table", ["sources", "content_items"])
def test_an_audience_is_public_or_review(conn: Connection, table: str) -> None:
    source = _source(conn, "podcast:new")
    _item(conn, source, "e1")
    with pytest.raises(Exception, match=f"{table}_audience_check"):
        conn.execute(update(_TABLES[table][0]).values(audience="everyone"))


def test_the_rows_that_exist_when_it_lands_are_public_and_the_downgrade_drops_it(
    url: str,
) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.commit()
                assert _columns(c) == set()
                source = _source(c, "podcast:old")
                item = _item(c, source, "old-1")
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                assert _columns(c) == {("sources", "audience"), ("content_items", "audience")}
                assert _audience(c, "sources", source) == "public"
                assert _audience(c, "content_items", item) == "public"
                later = _source(c, "podcast:later")
                assert _audience(c, "sources", later) == "review"
            finally:
                c.rollback()
                c.execute(text("DELETE FROM corpus.content_items WHERE natural_id = 'old-1'"))
                c.execute(text("DELETE FROM corpus.sources WHERE natural_id LIKE 'podcast:%'"))
                c.commit()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()
