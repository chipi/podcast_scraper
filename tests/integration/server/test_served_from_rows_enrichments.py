"""Served from rows with the corpus directory absent, the corpus enrichment envelopes the routes
and the signal readers serve are the files' (``db.enrichment_envelopes``; Player census items
8-10, 2026-11-30).

Named, not hidden: person_web's three unresolved diarization voices have no entity row, so the
rows lack them; the run's own fields and ``schema_version`` are no row's (``computed_at`` is the
same instant).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

ENRICHERS = [
    "grounding_rate",
    "guest_coappearance",
    "person_web",
    "temporal_velocity",
    "topic_consensus",
    "topic_cooccurrence_corpus",
]
VOICES = {"person:speaker-01", "person:speaker-02", "person:speaker-03"}


def _instant(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _served(monkeypatch: pytest.MonkeyPatch, rows: bool, root: Path) -> Dict[str, Any]:
    from podcast_scraper.server.corpus_signals import read_corpus_signals
    from tests._corpus_rows import corpus_rows_settled

    if rows:
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    else:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    client = TestClient(create_app(root, static_dir=False), raise_server_exceptions=False)
    with corpus_rows_settled() if rows else _nothing():
        got: Dict[str, Any] = {
            e: client.get(f"/api/corpus/enrichments/{e}", params={"path": str(root)})
            for e in ENRICHERS
        }
        got["list"] = client.get("/api/corpus/enrichments", params={"path": str(root)})
        got["signals"] = read_corpus_signals(root, set(ENRICHERS))
    return got


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: Any) -> None:
        return None


def test_the_envelopes_served_from_rows_are_the_files_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "no-corpus-here"
    files = _served(monkeypatch, False, APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    rows = _served(monkeypatch, True, missing)
    assert not missing.exists()

    for e in ENRICHERS:
        assert rows[e].status_code == files[e].status_code == 200, (e, rows[e].text)
        r, f = rows[e].json(), files[e].json()
        if e == "person_web":
            f["data"]["persons"] = [p for p in f["data"]["persons"] if p["person_id"] not in VOICES]
        assert (r["enricher_id"], r["enricher_version"], r["status"]) == (
            f["enricher_id"],
            f["enricher_version"],
            f["status"],
        )
        assert _instant(r["computed_at"]) == _instant(f["computed_at"])
        assert r["data"] == f["data"], e

    listed = {i["enricher_id"]: i for i in rows["list"].json()["enrichments"]}
    assert set(listed) == set(ENRICHERS)
    assert all(i["size_bytes"] > 0 and i["produced_by_latest_run"] is None for i in listed.values())

    assert set(rows["signals"]) == set(files["signals"]) == set(ENRICHERS)
    for e in ENRICHERS:
        if e != "person_web":
            assert rows["signals"][e] == files["signals"][e], e
