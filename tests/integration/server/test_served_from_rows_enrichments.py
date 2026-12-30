"""Served from rows with the corpus directory absent, the corpus enrichment envelopes the routes
and the signal readers serve are the files' (``db.enrichment_envelopes``; Player census items
8-10, 2026-11-30).

Named, not hidden: person_web's three unresolved diarization voices have no entity row, so the
rows lack them; the run's own fields and ``schema_version`` are no row's (``computed_at`` is the
same instant).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search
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
#: The storyline groupings file: kept as the cluster build with its envelope, not as an output.
STORYLINES = "topic_theme_clusters"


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
    with corpus_rows_settled():
        got: Dict[str, Any] = {
            e: client.get(f"/api/corpus/enrichments/{e}", params={"path": str(root)})
            for e in ENRICHERS
        }
        got["list"] = client.get("/api/corpus/enrichments", params={"path": str(root)})
        got[STORYLINES] = client.get(
            f"/api/corpus/enrichments/{STORYLINES}", params={"path": str(root)}
        )
        got["signals"] = read_corpus_signals(root, set(ENRICHERS))
    return got


class _File:
    """What a route answered, as the fixture's own file holds it (read straight from the json)."""

    status_code = 200

    def __init__(self, body: Any) -> None:
        self._body = body

    def json(self) -> Any:
        return self._body


def _files(root: Path) -> Dict[str, Any]:
    """The oracle: the fixture's envelope files, never through a route or a reader of ours."""
    from podcast_scraper.server.routes.corpus_enrichments import _enricher_ids_from_summary

    def load(name: str) -> Any:
        return json.loads((root / "enrichments" / f"{name}.json").read_text(encoding="utf-8"))

    got: Dict[str, Any] = {e: _File(load(e)) for e in [*ENRICHERS, STORYLINES]}
    latest = _enricher_ids_from_summary(load("run_summary"))
    got["list"] = _File(
        {
            "enrichments": [
                {"enricher_id": e, "produced_by_latest_run": e in (latest or set())}
                for e in [*ENRICHERS, STORYLINES]
            ]
        }
    )
    got["signals"] = {
        e: got[e].json()["data"] for e in ENRICHERS if got[e].json()["status"] == "ok"
    }
    return got


def test_the_envelopes_served_from_rows_are_the_files_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    files = _files(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    rows = _served(monkeypatch, True, missing)
    assert not missing.exists()

    # The route serves a consensus pair only when the episode view shows both its insights (the
    # enricher pairs every insight): the same rule is applied to the files' pairs, so the answer
    # holds with and without Common's GI import (which writes the insight rows).
    ids = [
        p.get(k)
        for p in files["topic_consensus"].json()["data"]["consensus"]
        for k in ("insight_a_id", "insight_b_id")
    ]
    with corpus_rows_settled():
        shown = corpus_search.shown_insight_ids_among(missing, ids, viewer=Viewer.ADMIN)
    pairs = files["topic_consensus"].json()["data"]["consensus"]
    shown_pairs = [p for p in pairs if {p["insight_a_id"], p["insight_b_id"]} <= shown]

    for e in ENRICHERS:
        assert rows[e].status_code == files[e].status_code == 200, (e, rows[e].text)
        r, f = rows[e].json(), files[e].json()
        if e == "person_web":
            f["data"]["persons"] = [p for p in f["data"]["persons"] if p["person_id"] not in VOICES]
        if e == "topic_consensus":
            f["data"] = {**f["data"], "consensus": shown_pairs}
        assert (r["enricher_id"], r["enricher_version"], r["status"]) == (
            f["enricher_id"],
            f["enricher_version"],
            f["status"],
        )
        assert _instant(r["computed_at"]) == _instant(f["computed_at"])
        assert r["data"] == f["data"], e

    # The operator route answers for the storyline file too (review of #2721, item 2).
    assert rows[STORYLINES].status_code == files[STORYLINES].status_code == 200, rows[
        STORYLINES
    ].text
    r, f = rows[STORYLINES].json(), files[STORYLINES].json()
    assert (r.get("enricher_id"), r.get("status")) == (f.get("enricher_id"), f.get("status"))
    assert len(r["data"]["clusters"]) == len(f["data"]["clusters"])

    listed = {i["enricher_id"]: i for i in rows["list"].json()["enrichments"]}
    listed_files = {i["enricher_id"]: i for i in files["list"].json()["enrichments"]}
    assert set(listed) == set(ENRICHERS) | {STORYLINES}
    assert all(i["size_bytes"] > 0 for i in listed.values())
    # Freshness is the newest enrichment_runs row's, as the file listing reads run_summary.json
    # (review of #2721, item 3).
    assert {e: listed[e]["produced_by_latest_run"] for e in listed} == {
        e: listed_files[e]["produced_by_latest_run"] for e in listed
    }
    assert any(i["produced_by_latest_run"] is not None for i in listed.values())

    assert set(rows["signals"]) == set(files["signals"]) == set(ENRICHERS)
    for e in ENRICHERS:
        if e != "person_web":
            assert rows["signals"][e] == files["signals"][e], e
