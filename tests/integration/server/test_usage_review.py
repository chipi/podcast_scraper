"""``GET /api/usage`` and a show in review (RFC-138 §3; the fable advisor's router sweep,
2026-12-14): the rollup grouped every ``llm_cost`` event, so a creator on the public operator
surface could group by ``episode_id`` or ``feed_id`` and read a show in review's episode ids, RSS
URL and spend, and ``source_files`` named its feed directory. Anyone but the admin now reads only
the events of public shows' episodes (or naming no episode and no other feed) from files outside
another show's feed directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from podcast_scraper import perf_cache
from podcast_scraper.server.app import create_app
from tests.integration.server.test_corpus_binary_review_art import (  # noqa: F401
    _REVIEW,
    rows,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]


def _event(request_id: str, **ids: str) -> str:
    return json.dumps(
        {
            "event_type": "llm_cost",
            "request_id": request_id,
            "provider": "p",
            "model": "m",
            "input_tokens": 10,
            "output_tokens": 5,
            "estimated_cost_usd": 0.01,
            **ids,
        }
    )


def _usage(root: Path, posture: str | None) -> dict[str, Any]:
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer = TestClient(app).get(
            "/api/usage", params={"path": str(root), "group_by": "episode_id,feed_id"}
        )
    assert answer.status_code == 200, answer.text
    body: dict[str, Any] = answer.json()
    return body


def test_a_review_shows_usage_is_the_admins_alone(rows: Path) -> None:  # noqa: F811
    review_log = rows / "feeds" / "review-e1" / "run" / "run.log"
    public_log = rows / "feeds" / "public-e1" / "run" / "run.log"
    for log, episode, rid in ((review_log, "review-e1", "r1"), (public_log, "public-e1", "p1")):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(_event(rid, episode_id=episode) + "\n", encoding="utf-8")
    (rows / "metrics_events.jsonl").write_text(
        "\n".join(
            [
                _event("b1", episode_id="review-e1"),
                _event("b2", episode_id="public-e1"),
                _event("b3", feed_id=_REVIEW),
                _event("b4"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    admin = _usage(rows, None)
    assert {g["episode_id"] for g in admin["groups"]} >= {"review-e1", "public-e1"}
    assert any(_REVIEW == g["feed_id"] for g in admin["groups"])

    public = _usage(rows, "operator_public")
    named = {g["episode_id"] for g in public["groups"]} | {g["feed_id"] for g in public["groups"]}
    assert "review-e1" not in named and _REVIEW not in named
    assert "public-e1" in named
    assert not any("review-e1" in f for f in public["source_files"])
    assert public["total"]["calls"] == 3  # p1, b2 and b4
