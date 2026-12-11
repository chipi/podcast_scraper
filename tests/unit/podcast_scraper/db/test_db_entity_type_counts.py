"""corpus_0035_entity_type_counts (RFC-139 §1): the table the projection build writes, an entity's
counts per source type; the downgrade drops it and the upgrade makes it again, empty."""

from __future__ import annotations

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import migrate
from podcast_scraper.db.settings import normalize_url
from tests._database import worker_database_url

_BEFORE = "corpus_0034_audience"


@pytest.fixture
def url() -> str:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    return found


def _exists(conn: Connection) -> bool:
    return bool(
        conn.execute(
            text("SELECT to_regclass('corpus.entity_type_counts') IS NOT NULL")
        ).scalar_one()
    )


def _constraints(conn: Connection) -> set[tuple[str, str]]:
    return {
        (r[0], r[1])
        for r in conn.execute(
            text(
                "SELECT conname, contype::text FROM pg_constraint "
                "WHERE conrelid = 'corpus.entity_type_counts'::regclass AND contype IN ('p', 'f')"
            )
        )
    }


def test_the_table_has_its_key_and_its_two_foreign_keys(url: str) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            assert _constraints(c) == {
                ("entity_type_counts_pkey", "p"),
                ("entity_type_counts_build_fkey", "f"),
                ("entity_type_counts_entity_fkey", "f"),
            }
            assert (
                c.execute(
                    text(
                        "SELECT confdeltype::text FROM pg_constraint "
                        "WHERE conname = 'entity_type_counts_build_fkey'"
                    )
                ).scalar_one()
                == "c"
            )
    finally:
        engine.dispose()


def test_the_downgrade_drops_the_table_and_the_upgrade_makes_it_again(url: str) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            try:
                command.downgrade(migrate._config("corpus", c), _BEFORE)
                c.commit()
                assert not _exists(c)
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
                assert _exists(c)
                assert (
                    c.execute(text("SELECT count(*) FROM corpus.entity_type_counts")).scalar_one()
                    == 0
                )
            finally:
                c.rollback()
                command.upgrade(migrate._config("corpus", c), "head")
                c.commit()
    finally:
        engine.dispose()
