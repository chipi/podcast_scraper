"""Fable review C4: ``kg_artifacts_from_rows`` serves callers that pass every served item (the
identity ledger's read, the corpus graph). A statement may bind at most 65,535 parameters, so an
IN list of the ids failed past that many items; the ids go as one array parameter."""

from __future__ import annotations

from typing import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
from podcast_scraper.db.settings import normalize_url
from tests._database import worker_database_url

pytestmark = pytest.mark.integration

#: Past the protocol's limit of 65,535 bound parameters.
PAST_THE_LIMIT = 70_000


@pytest.fixture
def engine() -> Iterator[Engine]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    made = create_engine(normalize_url(url))
    yield made
    made.dispose()


def test_the_kg_read_takes_more_ids_than_a_statement_can_bind(engine: Engine) -> None:
    ids = list(range(10**9, 10**9 + PAST_THE_LIMIT))
    with engine.connect() as conn:
        assert kg_artifacts_from_rows(conn, ids) == {}
