"""A corpus imported straight into the database must not be re-imported over by the harness.

``tests._corpus_rows`` remembers the root it imported last (``_LOADED``). A read that names no root
(the catalog token, outside a request) checks that root, on the test's own thread. A test that
imports another corpus with the importer directly, as Common's harness does, leaves the memory on
the first root: the next rootless read finds that root's token changed and imports it again,
emptying the corpus tables first, so the corpus the test just imported is gone.
``tests._corpus_rows.import_corpus`` imports a root the way the harness does and remembers it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, select

from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.importers.corpus_items import import_corpus as import_straight
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from tests._corpus_rows import _empty_corpus_tables, import_corpus, write_episode
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _corpus(root: Path, episode_id: str) -> Path:
    write_episode(root, f"feeds/{episode_id}/run_1/metadata/{episode_id}", episode_id=episode_id)
    return root


def _episodes_held() -> set[str]:
    with read_connection(corpus_ro_engine()) as conn:
        return {
            str(n).removeprefix("episode:")
            for n in conn.execute(select(content_items.c.natural_id)).scalars()
        }


def _import_straight_into_the_database(root: Path) -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
            import_straight(conn, root, unlisted="public")
    finally:
        engine.dispose()


def test_a_corpus_imported_after_a_served_one_survives_a_read_that_names_no_root(
    tmp_path: Path,
) -> None:
    first = _corpus(tmp_path / "a", "a1")
    second = _corpus(tmp_path / "b", "b1")
    assert catalog_cache.cached_catalog(first, viewer=Viewer.ADMIN)
    assert _episodes_held() == {"a1"}

    import_corpus(second)
    catalog_cache.catalog_token()

    assert _episodes_held() == {"b1"}


def test_the_straight_import_is_what_the_next_rootless_read_imports_over(
    tmp_path: Path,
) -> None:
    """The defect this module's helper is for, kept as the control: the importer alone leaves the
    harness remembering the first root."""
    first = _corpus(tmp_path / "a", "a1")
    second = _corpus(tmp_path / "b", "b1")
    assert catalog_cache.cached_catalog(first, viewer=Viewer.ADMIN)

    _import_straight_into_the_database(second)
    assert _episodes_held() == {"b1"}
    catalog_cache.catalog_token()

    assert _episodes_held() == {"a1"}
