"""/enrichment/status, /enrichment/health and /enrichment/events read the operator plane's own run
files (``status.json``, the health file, ``run.jsonl``), which stay files past the cut-over. A fresh
deploy, or the files-empty e2e's corpus directory, may hold none of them: each route answers 200
with its empty state (database, 2026-11-30)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.mark.parametrize("route", ["status", "health", "events"])
def test_each_operator_run_route_answers_its_empty_state_with_no_files(
    tmp_path: Path, route: str
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    client = TestClient(
        create_app(corpus, static_dir=False, enable_jobs_api=True), raise_server_exceptions=False
    )
    got = client.get(f"/api/enrichment/{route}", params={"path": str(corpus)})
    assert got.status_code == 200, got.text
    assert not (corpus / "enrichments").exists() or not any((corpus / "enrichments").iterdir())
    assert (
        got.json()
        == {
            "status": {"available": False, "reason": "no status yet"},
            "health": {"enrichers": {}},
            "events": {"events": [], "count": 0},
        }[route]
    )
