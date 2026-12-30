"""Viewer API: GET /api/corpus/query-activity + /api/search logging (FR6.2, #888 follow-up).

Requires ``fastapi``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.search.corpus_search import CorpusSearchOutcome
from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


def test_search_records_its_activity_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows the record is a database insert: it must not block the event loop (review
    of #2721, item 5)."""
    import asyncio

    from podcast_scraper.server.routes import search as search_route

    def fake_run(*_a: Any, **_k: Any) -> CorpusSearchOutcome:
        return CorpusSearchOutcome(results=[])

    on_loop: list[bool] = []

    def recording(*_a: Any, **_k: Any) -> None:
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)

    monkeypatch.setattr("podcast_scraper.search.capability.run_corpus_search", fake_run)
    monkeypatch.setattr(search_route, "append_query_event", recording)
    client = TestClient(create_app(tmp_path, static_dir=False))
    r = client.get("/api/search", params={"q": "climate", "path": str(tmp_path)})
    assert r.status_code == 200
    assert on_loop == [False]
