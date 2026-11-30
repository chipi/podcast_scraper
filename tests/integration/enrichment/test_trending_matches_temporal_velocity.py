"""``intents.trending`` equals the ``temporal_velocity`` enricher (Common) on the same episodes:
velocity, total and trend score, as KG files and as rows."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_trending import _by_id, _load, _topic, Episode, NOW

pytestmark = [pytest.mark.integration]


def _enricher_rows(tmp_path: Path, episodes: list[Episode], now: datetime) -> dict[str, Any]:
    pytest.importorskip("closelistening_common.intelligence.enrichers.temporal_velocity")
    from closelistening_common.intelligence.enrichers import temporal_velocity as tv

    from podcast_scraper.enrichment.protocol import EpisodeArtifactBundle

    bundles = []
    for n, (published, topics) in enumerate(episodes):
        path = tmp_path / f"{n}.kg.json"
        path.write_text(
            json.dumps(
                {
                    "nodes": [
                        {
                            "type": "Episode",
                            "id": f"episode:{n}",
                            "properties": {"publish_date": published},
                        },
                        *[
                            {"type": "Topic", "id": i, "properties": {"label": label}}
                            for i, label in topics
                        ],
                    ],
                    "edges": [],
                }
            )
        )
        bundles.append(
            EpisodeArtifactBundle(path, None, path, None, episode_id=str(n), stem=str(n))
        )
    ctx = SimpleNamespace(run_id="parity", enricher_id="temporal_velocity")
    out = tv._compute(None, tmp_path, bundles, {"now": now.isoformat()}, ctx)
    return {t["topic_id"]: t for t in out["topics"]}


@pytest.mark.parametrize("now", [NOW, datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)])
def test_velocity_total_and_trend_score_equal_the_temporal_velocity_enrichers(
    conn: Connection, tmp_path: Path, now: datetime  # noqa: F811
) -> None:
    """The same episodes as KG files and as rows, at a ``now`` in November and one in December
    (no episode in December: the last month is November, as the enricher takes it). Month and week
    edges are in: 31 October 23:30 UTC, 1 November 00:30 UTC, and a Sunday-night/Monday pair."""
    a, b, c, d, e = (_topic(x) for x in ("a", "b", "c", "d", "e"))
    filler = _topic("welcome-back-to")
    episodes: list[Episode] = [
        ("2026-11-03T10:00:00Z", [a, d, filler]),
        ("2026-11-10T10:00:00Z", [a, d]),
        ("2026-11-20T10:00:00Z", [a, filler]),
        ("2026-10-05T10:00:00Z", [a, b]),
        ("2026-09-09T10:00:00Z", [a, b]),
        ("2026-06-01T10:00:00Z", [a]),
        ("2026-08-01T10:00:00Z", [b]),
        ("2026-08-15T10:00:00Z", [b]),
        ("2026-11-05T10:00:00Z", [c]),
        ("2026-10-31T23:30:00Z", [e]),
        ("2026-11-01T00:30:00Z", [e]),
        ("2026-11-02T00:10:00Z", [e]),
        ("2025-12-24T10:00:00Z", [a, b, e]),
        ("2026-01-04T22:00:00Z", [a]),
        ("2026-01-05T01:00:00Z", [a, e]),
    ]
    _load(conn, episodes)
    expected = _enricher_rows(tmp_path, episodes, now)
    got = _by_id(intents.trending(conn, now=now))
    assert set(got) == set(expected) and got
    for topic_id, row in expected.items():
        assert got[topic_id]["total"] == row["total"], topic_id
        assert got[topic_id]["velocity"] == row["velocity_last_over_6mo"], topic_id
        assert got[topic_id]["trend_score"] == row["trend_score"], topic_id
    assert "topic:welcome-back-to" not in got and "topic:c" not in got
    conn.rollback()
