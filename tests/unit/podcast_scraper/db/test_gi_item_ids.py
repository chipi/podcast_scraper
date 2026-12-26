"""``intents.gi_item_ids`` is what the search's GI map kept of ``catalog_items``' rows: each served
item of the types with GI, ``natural_id`` to ``item_id`` in ``item_id`` order, per viewer. It reads
two columns, not the 3.7 KB catalog rows whose transfer a GIL-starved warm could not finish
inside the statement_timeout (load gate, 2026-12-25)."""

from __future__ import annotations

from typing import Iterator

import pytest
from sqlalchemy import create_engine, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_graph import Corpus

pytestmark = pytest.mark.integration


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


def _before(conn: Connection, types: list[str], viewer: Viewer) -> dict[str, int]:
    rows = intents.catalog_items(conn, types, viewer=viewer)
    return {str(i["natural_id"]): int(i["item_id"]) for i in rows if i.get("has_gi")}


def test_the_gi_items_are_the_catalogs_items_with_gi(conn: Connection) -> None:
    corpus = Corpus(conn)
    public, _ = corpus.items["1"]
    review, _ = corpus.items["2"]
    conn.execute(update(content_items).values(audience="public", has_gi=True))
    conn.execute(
        update(content_items).where(content_items.c.item_id == review).values(audience="review")
    )
    without = sorted(i for i, _ in corpus.items.values() if i not in (public, review))
    assert without, "the case needs an item without GI"
    conn.execute(
        update(content_items).where(content_items.c.item_id == without[0]).values(has_gi=False)
    )
    for types in (["podcast_episode"], ["news_article", "podcast_episode"], []):
        for viewer in (Viewer.PUBLIC, Viewer.ADMIN):
            got = intents.gi_item_ids(conn, types, viewer=viewer)
            assert got == _before(conn, types, viewer)
            assert list(got.values()) == sorted(got.values())
    public_ids = set(intents.gi_item_ids(conn, ["podcast_episode"], viewer=Viewer.PUBLIC).values())
    admin_ids = set(intents.gi_item_ids(conn, ["podcast_episode"], viewer=Viewer.ADMIN).values())
    assert public in public_ids and review not in public_ids and review in admin_ids
    assert without[0] not in admin_ids
