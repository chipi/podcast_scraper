"""Integration tests for CIL topic pills on digest and library APIs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app
from tests._corpus_rows import write_episode

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


def _write_minimal_corpus(
    root: Path,
    *,
    episode_id: str = "ep-1",
    feed_id: str = "feed-a",
) -> None:
    write_episode(
        root,
        "metadata/one",
        feed_id=feed_id,
        episode_id=episode_id,
        title="Episode One",
        published="2024-06-15T12:00:00",
        nodes=[
            {"id": f"topic:{n}", "type": "Topic", "properties": {"label": n.title()}}
            for n in ("alpha", "beta", "gamma")
        ],
        edges=[
            {"type": "MENTIONS", "from": f"topic:{n}", "to": f"episode:{episode_id}"}
            for n in ("alpha", "beta")
        ],
    )
    search = root / "search"
    search.mkdir(parents=True, exist_ok=True)
    clusters = {
        "schema_version": "2",
        "clusters": [
            {
                "graph_compound_parent_id": "tc:ab",
                "canonical_label": "AB",
                "member_count": 2,
                "members": [
                    {"topic_id": "topic:alpha", "episode_ids": [episode_id]},
                    {"topic_id": "topic:gamma", "episode_ids": [episode_id]},
                ],
            }
        ],
    }
    (search / "topic_clusters.json").write_text(json.dumps(clusters), encoding="utf-8")


def test_episodes_detail_includes_cil_digest_topics(tmp_path: Path) -> None:
    _write_minimal_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": "metadata/one.metadata.json"},
    )
    assert r.status_code == 200
    body = r.json()
    pills = body.get("cil_digest_topics") or []
    assert any(p.get("topic_id") == "topic:alpha" for p in pills)


def test_episodes_list_omits_cil_digest_topics(tmp_path: Path) -> None:
    """List rows do not load bridge/CIL pills (detail + digest only)."""
    _write_minimal_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r_all = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 50})
    assert r_all.status_code == 200
    items = r_all.json().get("items") or []
    assert len(items) >= 1
    for it in items:
        assert it.get("cil_digest_topics") == []
