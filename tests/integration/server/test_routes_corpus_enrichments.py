"""Integration tests for the user-facing corpus_enrichments routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app
from tests._corpus_rows import (
    corpus_database_env,
    serve_envelopes,
    serve_episode_envelopes,
    write_episode,
)

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _rows_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The corpus rows are read and written on the worker's test database, as each role."""
    corpus_database_env(monkeypatch)


def _envelope(enricher_id: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "enricher_id": enricher_id,
        "enricher_version": "1.0.0",
        "data": data,
    }


# ---------------------------------------------------------------------------
# GET /api/corpus/enrichments — listing
# ---------------------------------------------------------------------------


def test_list_enrichments_empty_when_no_enrichments_dir(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/enrichments", params={"path": str(tmp_path)})
    assert r.status_code == 200
    assert r.json() == {"enrichments": []}


def test_list_enrichments_returns_each_envelope_compactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_envelopes(
        monkeypatch,
        {
            "grounding_rate": _envelope("grounding_rate", {"persons": []}),
            "guest_coappearance": _envelope("guest_coappearance", {"pairs": []}),
        },
    )
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/enrichments", params={"path": str(tmp_path)})
    assert r.status_code == 200
    items = r.json()["enrichments"]
    ids = {row["enricher_id"] for row in items}
    assert ids == {"grounding_rate", "guest_coappearance"}
    assert all(row["enricher_version"] == "1.0.0" for row in items)
    assert all(row["size_bytes"] > 0 for row in items)


# ---------------------------------------------------------------------------
# GET /api/corpus/enrichments/{enricher_id} — corpus-scope envelope
# ---------------------------------------------------------------------------


def test_get_corpus_enrichment_returns_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _envelope("grounding_rate", {"topic_count": 3, "topics": []})
    serve_envelopes(monkeypatch, {"grounding_rate": payload})

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/enrichments/grounding_rate",
        params={"path": str(tmp_path)},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["enricher_id"] == "grounding_rate"
    assert body["data"]["topic_count"] == 3


def test_get_corpus_enrichment_returns_404_when_missing(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/enrichments/grounding_rate",
        params={"path": str(tmp_path)},
    )
    assert r.status_code == 404


@pytest.mark.parametrize("enricher_id", ["topic_similarity", "run_summary", "storyline_registry"])
def test_an_id_the_rows_do_not_serve_is_a_404_whatever_file_lies_in_the_corpus_dir(
    tmp_path: Path, enricher_id: str
) -> None:
    """The import keeps no rows of the bookkeeping files or of an output no surface reads
    (``topic_similarity``), and the listing never shows them: asked for by id they are a 404 like any
    unserved id, not the file a corpus directory may still hold."""
    out = tmp_path / "enrichments"
    out.mkdir()
    (out / f"{enricher_id}.json").write_text(
        json.dumps(_envelope(enricher_id, {"topic_count": 3})), encoding="utf-8"
    )
    client = TestClient(create_app(tmp_path, static_dir=False))
    r = client.get(f"/api/corpus/enrichments/{enricher_id}", params={"path": str(tmp_path)})
    assert r.status_code == 404, r.text


def test_get_corpus_enrichment_rejects_bad_enricher_id(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/enrichments/..%2Fetc%2Fpasswd",
        params={"path": str(tmp_path)},
    )
    # Path traversal sequence — must be rejected as a malformed id.
    assert r.status_code in (400, 404)


# ---------------------------------------------------------------------------
# GET /api/corpus/episode/enrichments/{enricher_id} — episode-scope
# ---------------------------------------------------------------------------


def test_get_episode_enrichment_returns_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_episode(tmp_path, "metadata/ep1", episode_id="ep1")
    payload = _envelope("topic_cooccurrence", {"pairs": []})
    serve_episode_envelopes(monkeypatch, {"topic_cooccurrence": payload})

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/episode/enrichments/topic_cooccurrence",
        params={
            "path": str(tmp_path),
            "metadata_relpath": "metadata/ep1.metadata.json",
        },
    )
    assert r.status_code == 200
    assert r.json()["enricher_id"] == "topic_cooccurrence"


def test_get_episode_enrichment_404_when_missing(tmp_path: Path) -> None:
    (tmp_path / "metadata").mkdir()
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/episode/enrichments/insight_density",
        params={
            "path": str(tmp_path),
            "metadata_relpath": "metadata/ep1.metadata.json",
        },
    )
    assert r.status_code == 404


def test_get_episode_enrichment_rejects_relpath_traversal(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/episode/enrichments/x",
        params={"path": str(tmp_path), "metadata_relpath": "../etc/passwd"},
    )
    assert r.status_code == 400


def test_get_episode_enrichment_rejects_non_metadata_relpath(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/episode/enrichments/x",
        params={"path": str(tmp_path), "metadata_relpath": "metadata/notmeta.json"},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Default-anchor fallback
# ---------------------------------------------------------------------------


def test_routes_use_server_anchor_when_path_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_envelopes(
        monkeypatch, {"grounding_rate": _envelope("grounding_rate", {"topic_count": 1})}
    )
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/enrichments/grounding_rate")
    assert r.status_code == 200


def test_routes_400_when_no_path_and_no_anchor() -> None:
    app = create_app(None, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/enrichments")
    assert r.status_code == 400
