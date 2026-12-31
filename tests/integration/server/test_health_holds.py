"""/api/health reads nothing on the event loop (plan row 37): served from rows, the manifest row,
the news rows and the released versions are held and read on a background thread, so health
answers while the corpus database hangs and runs no statement on the loop."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, Iterator, List

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from podcast_scraper.server.routes import health as health_route
from tests.integration.conftest import APP_VALIDATION_CORPUS
from tests.integration.server.test_served_from_rows_health import manifest_row, PRODUCED_BY

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.fixture
def from_rows(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with manifest_row(), corpus_rows_settled():
        yield


@pytest.fixture
def statements_on_the_loop() -> Iterator[List[str]]:
    """Every statement any engine runs while a coroutine loop is running in its thread."""
    seen: List[str] = []

    def record(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        seen.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(Engine, "before_cursor_execute", record)


def test_no_statement_runs_on_the_loop_and_the_fields_are_the_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    from_rows: None,
    statements_on_the_loop: List[str],
) -> None:
    monkeypatch.setattr(health_route, "REVISION_HOLD_S", 0.0)
    client = TestClient(create_app(tmp_path / "no-corpus-here", static_dir=False))
    bodies = [client.get("/api/health").json() for _ in range(3)]
    assert statements_on_the_loop == []
    for body in bodies:
        assert body["corpus_produced_by"] == PRODUCED_BY
        assert body["corpus_code_version"] == "3.0.0"
        assert body["content_types"] == ["podcast_episode", "news_article"]


def test_health_answers_while_the_corpus_engine_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, from_rows: None
) -> None:
    from podcast_scraper.db import engines

    hung = threading.Event()
    real = engines.corpus_ro_engine

    def hanging() -> Any:
        hung.wait(30)
        return real()

    perf_cache.clear()  # the news rows an earlier test read would answer without the engine
    monkeypatch.setattr(engines, "corpus_ro_engine", hanging)
    monkeypatch.setattr(health_route, "FIRST_READ_WAIT_S", 0.3)
    client = TestClient(create_app(tmp_path / "no-corpus-here", static_dir=False))
    try:
        started = time.monotonic()
        first = client.get("/api/health")
        first_s = time.monotonic() - started
        started = time.monotonic()
        second = client.get("/api/health")
        second_s = time.monotonic() - started
    finally:
        hung.set()
    assert first.status_code == second.status_code == 200
    # The first call waits once for the read; once that wait ran out, no call waits again.
    assert first_s < 5.0
    assert second_s < 0.3
    for body in (first.json(), second.json()):
        assert body["corpus_produced_by"] is None
        assert body["content_types"] == ["podcast_episode"]
    # The hung read lands once the engine answers, and the next call serves it.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        body = client.get("/api/health").json()
        if body["corpus_produced_by"] == PRODUCED_BY and len(body["content_types"]) == 2:
            break
        time.sleep(0.05)
    assert body["corpus_produced_by"] == PRODUCED_BY
    assert body["content_types"] == ["podcast_episode", "news_article"]


def test_a_scrape_reads_the_schema_revision_from_the_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``MigrationContext`` logs two INFO lines each time it is configured, and a ``/metrics``
    scrape a minute configured it (prod, 2026-12-02: ``GET /metrics`` from Alloy, about 360 lines
    per 3 h per api). A snapshot now serves the database probe's last read: no statement, no
    ``MigrationContext``."""
    from alembic.runtime.migration import MigrationContext

    from podcast_scraper import health_contract
    from podcast_scraper.server.routes import version as route

    configured: List[int] = []
    real = MigrationContext.configure.__func__  # type: ignore[attr-defined]

    def counting(cls: Any, *args: Any, **kwargs: Any) -> Any:
        configured.append(1)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(MigrationContext, "configure", classmethod(counting))
    monkeypatch.setattr(route, "CACHE_SECONDS", 0.0)
    here = threading.get_ident()
    mine: List[str] = []

    def record(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        # The corpus stamp is the manifest row, read for each snapshot as health reads it; the
        # probe's schema revision is what a scrape must not read again.
        if threading.get_ident() == here and "corpus_meta" not in statement:
            mine.append(statement)

    app = create_app(tmp_path, static_dir=False)
    with TestClient(app):
        probe = health_contract.component("database")
        assert probe is not None
        probe.probe_once()
        # The app's start checks the schema revision once (the corpus engine's readiness), unless
        # an earlier test set the engine up: only what a scrape configures counts.
        configured.clear()
        event.listen(Engine, "before_cursor_execute", record)
        try:
            for _ in range(3):
                assert route.snapshot(app)["database"]["schema_at_head"] is True
        finally:
            event.remove(Engine, "before_cursor_execute", record)
    assert mine == []
    assert configured == []
