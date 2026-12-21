"""Served from rows with the corpus directory absent, the last enrichment run is the newest
``enrichment_runs`` row, which the corpus import writes from ``enrichments/run_summary.json``
(operator routes 2 and 7, database 2026-11-30): /enrichment/run-summary, /enrichment/metrics'
``per_enricher`` and /enrichment/stats' last run answer as from the file.

Named, not hidden: /enrichment/metrics' ``window_rollup`` is built from each run's summary under
rows and from ``run.jsonl``'s completion events from files, so rows count only the runs they hold
(the fixture's file keeps one run, its event log 44 completions). Public knows no episode-scope
enricher manifest, with or without Common 8354f46, so /enrichment/stats has no episode-scope row
to compare; its read of the last run is compared through ``last_run_status`` and
``last_run_finished_at``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _served(root: Path) -> Dict[str, Any]:
    client = TestClient(
        create_app(root, static_dir=False, enable_jobs_api=True), raise_server_exceptions=False
    )
    p = {"path": str(root)}
    got = {
        "summary": client.get("/api/enrichment/run-summary", params=p),
        "metrics": client.get("/api/enrichment/metrics", params={**p, "window": "36500d"}),
        "stats": client.get("/api/enrichment/stats", params=p),
    }
    for name, response in got.items():
        assert response.status_code == 200, (name, response.text)
    return {name: response.json() for name, response in got.items()}


def test_the_last_enrichment_run_served_from_rows_is_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _served(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _served(missing)
    assert not missing.exists()

    assert files["summary"].get("run_id") and files["summary"]["per_enricher"]
    assert rows["summary"] == files["summary"]
    assert rows["metrics"]["per_enricher"] == files["metrics"]["per_enricher"]
    per = files["summary"]["per_enricher"]
    rollup = rows["metrics"]["window_rollup"]
    assert set(rollup) == set(per) and all(r["runs"] == 1 for r in rollup.values())
    assert {e: r["records_written"] for e, r in rollup.items()} == {
        e: int(p.get("records_written") or 0) for e, p in per.items()
    }

    assert files["stats"]["last_run_status"] and files["stats"]["last_run_finished_at"]
    assert rows["stats"]["last_run_status"] == files["stats"]["last_run_status"]
    assert rows["stats"]["last_run_finished_at"] == files["stats"]["last_run_finished_at"]
