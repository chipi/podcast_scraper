"""The test harness empties the corpus tables between tests and imports a corpus again
(``tests._corpus_rows``): the catalog token must move across that, or a cache keyed on it serves the
rows of the previous import, whose item ids are gone (Player measured two consecutive tests on the
same token, revision 2, with item ids 63 and 125). The token hashes the item count, the newest
``updated_at`` and ``corpus_revision``; the revision is the part that must keep counting."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.schema import corpus_revision
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from tests._database import empty_kernel_tables
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _import_and_read() -> tuple[float, int]:
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    with read_connection(corpus_ro_engine()) as conn:
        revision = conn.execute(select(corpus_revision.c.revision)).scalar_one()
    return catalog_cache._read_token(), int(revision)


def test_the_revision_and_token_move_across_an_empty_and_an_import_of_the_same_corpus() -> None:
    seen = []
    for _ in range(3):
        seen.append(_import_and_read())
        empty_kernel_tables()
    revisions = [r for _, r in seen]
    assert revisions == sorted(set(revisions)), revisions
    assert len({t for t, _ in seen}) == 3, seen
