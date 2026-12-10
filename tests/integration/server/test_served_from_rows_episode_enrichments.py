"""Served from rows with the corpus directory absent, an episode's enrichment envelopes and the
library's ``enrichments_available`` flags are the files' (operator route 4, database 2026-11-30).

Named, not hidden: under rows an envelope carries its build's ``computed_at`` (the newest of the
build's envelopes), not the item's own, and none of the run's own fields (``circuit_state``,
``duration_ms``, errors and the like), which no row keeps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

ENRICHERS = ("insight_density", "insight_sentiment")


def _flags(client: TestClient, root: Path) -> Dict[str, Any]:
    listed = client.get("/api/corpus/episodes", params={"path": str(root), "limit": 500})
    assert listed.status_code == 200, listed.text
    return {i["metadata_relative_path"]: i["enrichments_available"] for i in listed.json()["items"]}


def _served(root: Path) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], Any]]:
    client = TestClient(create_app(root, static_dir=False), raise_server_exceptions=False)
    flags = _flags(client, root)
    envelopes: Dict[Tuple[str, str], Any] = {}
    for rel in flags:
        for enricher_id in ENRICHERS:
            got = client.get(
                f"/api/corpus/episode/enrichments/{enricher_id}",
                params={"path": str(root), "metadata_relpath": rel},
            )
            assert got.status_code in (200, 404), got.text
            envelopes[(rel, enricher_id)] = got.json() if got.status_code == 200 else None
    return flags, envelopes


def test_an_episodes_enrichments_served_from_rows_are_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.server.routes import corpus_library
    from tests._corpus_rows import corpus_rows_settled

    # The two enrichers are Common's, installed by distribution metadata; the flags list the
    # installed ones, so they are named here for both the files' probe and the rows' batch.
    monkeypatch.setattr(corpus_library, "episode_scope_enricher_ids", lambda: ENRICHERS)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files_flags, files = _served(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows_flags, rows = _served(missing)
    assert not missing.exists()

    assert rows_flags == files_flags
    # Each flag is true exactly when the episode has that envelope.
    for enricher_id in ENRICHERS:
        assert {rel: flags[enricher_id] for rel, flags in rows_flags.items()} == {
            rel: files[(rel, enricher_id)] is not None for rel in rows_flags
        }
    assert set(rows) == set(files)
    present = [k for k, v in files.items() if v is not None]
    assert len(present) >= 50
    for key in present:
        r, f = rows[key], files[key]
        assert r is not None, key
        assert (r["enricher_id"], r["enricher_version"], r["status"], r["data"]) == (
            f["enricher_id"],
            f["enricher_version"],
            f["status"],
            f["data"],
        ), key
        assert r["computed_at"]
    assert all(rows[k] is None for k, v in files.items() if v is None)


def test_a_library_page_larger_than_one_intent_call_has_the_files_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library takes ``limit`` up to 1000, more than one by-key call takes, so the page's
    flags are read in calls of at most ``MAX_KEYS`` ids (row 31)."""
    from podcast_scraper.db import intents
    from podcast_scraper.server.routes import corpus_library
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(corpus_library, "episode_scope_enricher_ids", lambda: ENRICHERS)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files_client = TestClient(create_app(APP_VALIDATION_CORPUS, static_dir=False))
    files_flags = _flags(files_client, APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(intents, "MAX_KEYS", 2)
    with corpus_rows_settled():
        client = TestClient(create_app(missing, static_dir=False), raise_server_exceptions=False)
        rows_flags = _flags(client, missing)
    assert len(rows_flags) > 2
    assert rows_flags == files_flags
