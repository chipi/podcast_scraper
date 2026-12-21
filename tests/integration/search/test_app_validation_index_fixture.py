"""The shared fixture index builds from the corpus rows.

No public test requested ``app_validation_search_index`` after #2681 made ``index-two-tier`` refuse
without a pipeline URL, so the fixture's build failed only in Player's suite (95 errors at
4f0e4c9ae, 2026-11-29). This test is its public consumer.
"""

import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select

from podcast_scraper.db.corpus_rows import SERVED
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.search.corpus_scope import discover_metadata_files
from tests._corpus_rows import _empty_corpus_tables
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]


def test_the_fixture_index_covers_every_episode_the_import_served(
    app_validation_search_index: Path,
) -> None:
    """An index built before the corpus was imported is built from zero items and still writes
    ``lance_index/`` and ``metadata.json`` (database's review of #2692), so the episodes are
    counted: the index's, the served podcast items the import wrote, and the episodes on disk."""
    search = app_validation_search_index / "search"
    assert (search / "lance_index").is_dir()
    docs = json.loads((search / "metadata.json").read_text(encoding="utf-8"))
    indexed = {str(d.get("episode_id")) for d in docs.values() if d.get("episode_id")}
    url = worker_database_url()
    assert url
    engine = create_engine(normalize_url(url))
    # The import is this test's own, rolled back: only the xdist worker that builds the index
    # imports the corpus, so another worker's database (or a re-run's, the index already on disk)
    # holds none of it, or another test's corpus.
    try:
        with engine.connect() as conn, conn.begin() as tx:
            _empty_corpus_tables(conn)
            import_corpus(conn, app_validation_search_index, unlisted="review")
            served = conn.execute(
                select(func.count()).where(
                    content_items.c.served == SERVED,
                    content_items.c.content_type == "podcast_episode",
                )
            ).scalar_one()
            tx.rollback()
    finally:
        engine.dispose()
    on_disk = len(discover_metadata_files(app_validation_search_index))
    assert served > 0
    assert len(indexed) == served == on_disk, (len(indexed), served, on_disk)
