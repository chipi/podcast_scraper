"""The rows harness (``tests._corpus_rows``) re-imports the corpus imported last when a read outside
a request finds the rows changed. A server's background reader (health's held values, on a daemon
thread with no request) took that path too: when it ran on into a later test, it emptied the
tables that test had written and imported the former corpus over them. Public CI job 156739931534:
its import committed ``clusters`` rows between a fixture teardown's delete of ``clusters`` and its
delete of ``cluster_ids``, and the rest of that file's tests found the fixture's rows still there.
"""

from __future__ import annotations

import threading

import pytest
from sqlalchemy import create_engine, select

from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _item_ids() -> list[str]:
    with read_connection(corpus_ro_engine()) as conn:
        return [row[0] for row in conn.execute(select(content_items.c.external_item_id))]


def test_a_read_on_a_background_thread_does_not_import_over_the_tests_own_rows(
    url: str,  # noqa: F811
) -> None:
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    _empty_corpus(url)
    engine = create_engine(normalize_url(url))
    doc = {
        "feed": {"feed_id": "harness-background", "title": "Show"},
        "episode": {"episode_id": "own-e1", "title": "E1", "published_date": "2024-01-02"},
    }
    with engine.begin() as conn:
        upsert_item(conn, doc, ensure_source(conn, doc), metadata_relpath="feeds/show/e1.json")
    engine.dispose()

    reader = threading.Thread(target=catalog_cache.catalog_token, name="health-has_news")
    reader.start()
    reader.join()

    try:
        assert _item_ids() == ["own-e1"]
    finally:
        _empty_corpus(url)
