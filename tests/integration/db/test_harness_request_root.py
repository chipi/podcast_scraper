"""The rows harness (``tests._corpus_rows``) holds one corpus at a time, and a read that names no
root (the catalog token, then a rows query) used to re-import the corpus imported last, not the
one the request is for: a test whose first read was such a read saw the former test's rows. The
token now follows the root of the app serving the request."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

_OTHER_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "viewer-validation-corpus" / "v3"


def _item_count() -> int:
    with read_connection(corpus_ro_engine()) as conn:
        return int(conn.execute(select(func.count()).select_from(content_items)).scalar_one())


def test_a_request_whose_first_read_names_no_root_reads_its_own_corpus() -> None:
    # One test, not two, so that xdist cannot run the two reads on different workers.
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    first = _item_count()

    app = create_app(output_dir=_OTHER_CORPUS)

    def probe(request: Request) -> dict:
        catalog_cache.catalog_token()
        return {"items": _item_count()}

    app.add_api_route("/__probe", probe)
    with TestClient(app) as client:
        seen = client.get("/__probe").json()["items"]

    catalog_cache.cached_catalog(_OTHER_CORPUS, viewer=Viewer.ADMIN)
    own = _item_count()
    assert first != own, (first, own)
    assert seen == own, (seen, first, own)
