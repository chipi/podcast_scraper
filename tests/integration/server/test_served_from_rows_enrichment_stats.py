"""Served from rows with the corpus directory absent, /api/enrichment/stats judges each corpus
enricher from its published build, as it judges the files' envelopes (operator route 2, database
2026-11-30): no enricher with a build reads as never run.

Named, not hidden: the "artifacts newer" clock is the newest item's processing time under rows and
the newest GI/KG file's mtime from files (a checkout's time), so ``artifacts_newer`` is compared
only through the clock's own test (test_corpus_writer); ``topic_similarity`` is not imported
(``corpus_enrichments.NOT_IMPORTED``), so under rows it has no envelope.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from podcast_scraper.server.enrichment_staleness import REASON_ARTIFACTS_NEWER
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

ARTIFACTS_NEWER = REASON_ARTIFACTS_NEWER


def _stats(root: Path) -> Dict[str, Dict[str, Any]]:
    app = create_app(root, static_dir=False, enable_jobs_api=True)
    client = TestClient(app, raise_server_exceptions=False)
    got = client.get("/api/enrichment/stats", params={"path": str(root)})
    assert got.status_code == 200, got.text
    return {r["enricher_id"]: r for r in got.json()["enrichers"] if r["scope"] == "corpus"}


def test_enrichment_stats_served_from_rows_judge_each_corpus_enricher_by_its_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _stats(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _stats(missing)
    assert not missing.exists()

    ran = {e for e, r in files.items() if r["last_status"] == "ok"} - {"topic_similarity"}
    assert ran, files
    assert set(rows) == set(files)
    for enricher_id in sorted(ran):
        r, f = rows[enricher_id], files[enricher_id]
        assert r["last_status"] == "ok" and r["output_version"] == f["output_version"], enricher_id
        assert [x for x in r["reasons"] if x != ARTIFACTS_NEWER] == [
            x for x in f["reasons"] if x != ARTIFACTS_NEWER
        ], enricher_id
        assert r["last_computed_at"] and f["last_computed_at"]
