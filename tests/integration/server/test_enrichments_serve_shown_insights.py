"""An enrichment output served to a reader names only insights the reader is shown (batch 4 item
71, audit D29): the enrichers read every current insight, grounded or not (plan row 31), and
their outputs name them by id, so the serving route filters them (``server.shown_enrichments``).

The shown set is stubbed here; ``test_episode_gi_rows`` pins the rule itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.search import corpus_search
from podcast_scraper.server.app import create_app
from tests._corpus_rows import serve_envelopes, serve_episode_envelopes, write_episode

pytestmark = pytest.mark.integration

SHOWN = {"insight:a", "insight:b", "insight:c"}


@pytest.fixture(autouse=True)
def _shown(monkeypatch: pytest.MonkeyPatch) -> None:
    def shown_among(_root: Path, ids: Any, *, viewer: Any) -> set[str]:
        return {i for i in ids if i in SHOWN}

    monkeypatch.setattr(corpus_search, "shown_insight_ids_among", shown_among)


def _envelope(enricher_id: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"enricher_id": enricher_id, "enricher_version": "1.0.0", "data": data}


def _episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enricher_id: str, data: dict[str, Any]
) -> dict[str, Any]:
    write_episode(tmp_path, "metadata/ep1", episode_id="ep1")
    serve_episode_envelopes(monkeypatch, {enricher_id: _envelope(enricher_id, data)})
    got = TestClient(create_app(tmp_path, static_dir=False)).get(
        f"/api/corpus/episode/enrichments/{enricher_id}",
        params={"path": str(tmp_path), "metadata_relpath": "metadata/ep1.metadata.json"},
    )
    assert got.status_code == 200, got.text
    data_out: dict[str, Any] = got.json()["data"]
    return data_out


def test_insight_density_serves_only_shown_insights_and_counts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _episode(
        tmp_path,
        monkeypatch,
        "insight_density",
        {
            "episode_id": "e1",
            "has_timing": True,
            "duration_seconds": 600.0,
            "total_insights": 4,
            "counts": {"early": 2, "mid": 1, "late": 1, "unknown": 0},
            "insight_segments": [
                {"insight_id": "insight:a", "segment": "early"},
                {"insight_id": "insight:ungrounded", "segment": "early"},
                {"insight_id": "insight:b", "segment": "mid"},
                {"insight_id": "insight:unquoted", "segment": "late"},
            ],
        },
    )
    assert [e["insight_id"] for e in data["insight_segments"]] == ["insight:a", "insight:b"]
    assert data["counts"] == {"early": 1, "mid": 1, "late": 0, "unknown": 0}
    assert data["total_insights"] == 2
    assert data["duration_seconds"] == 600.0


def test_insight_sentiment_serves_only_shown_insights_and_counts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _episode(
        tmp_path,
        monkeypatch,
        "insight_sentiment",
        {
            "episode_id": "e1",
            "total_insights": 3,
            "counts": {"positive": 1, "negative": 2},
            "insights": [
                {"insight_id": "insight:a", "label": "positive", "compound": 0.5},
                {"insight_id": "insight:hidden", "label": "negative", "compound": -0.4},
                {"insight_id": "insight:c", "label": "negative", "compound": -0.2},
            ],
        },
    )
    assert [e["insight_id"] for e in data["insights"]] == ["insight:a", "insight:c"]
    assert data["counts"] == {"positive": 1, "negative": 1}
    assert data["total_insights"] == 2


def test_an_output_naming_only_shown_insights_is_served_as_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = {
        "episode_id": "e1",
        "total_insights": 1,
        "counts": {"positive": 1},
        "insights": [{"insight_id": "insight:a", "label": "positive", "compound": 0.5}],
    }
    assert _episode(tmp_path, monkeypatch, "insight_sentiment", stored) == stored


def test_topic_consensus_serves_no_pair_with_an_insight_not_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def pair(a: str, b: str) -> dict[str, Any]:
        return {
            "topic_id": "topic:t",
            "person_a_id": "person:p",
            "person_b_id": "person:q",
            "insight_a_id": a,
            "insight_b_id": b,
            "insight_a_text": f"text of {a}",
            "insight_b_text": f"text of {b}",
        }

    pairs = [
        pair("insight:a", "insight:b"),
        pair("insight:a", "insight:ungrounded"),
        pair("insight:hidden", "insight:c"),
    ]
    serve_envelopes(
        monkeypatch, {"topic_consensus": _envelope("topic_consensus", {"consensus": pairs})}
    )
    got = TestClient(create_app(tmp_path, static_dir=False)).get(
        "/api/corpus/enrichments/topic_consensus", params={"path": str(tmp_path)}
    )
    assert got.status_code == 200, got.text
    assert got.json()["data"]["consensus"] == pairs[:1]
