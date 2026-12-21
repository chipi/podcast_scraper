"""GET /api/canonical-insights/{canonical_id} (plan row 27): a current canonical, a merged old id
that resolves, a split one answered 409 with the new ids, and nothing when not served from rows."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import Connection

from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_groupings import CANONICAL, Groupings, publish_groupings
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server.routes import canonical_insights
from tests.unit.podcast_scraper.db.test_db_canonical_insights import (
    _canonical,
    _corpus,
    _doc,
    C1,
    C2,
    C3,
    C4,
)
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

pytestmark = [pytest.mark.integration]


@pytest.fixture
def client(conn: Connection, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    """The route alone, reading the test's connection inside its rolled-back transaction."""

    @contextmanager
    def hold(_engine: Any) -> Any:
        yield conn

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    app = FastAPI()
    # The tailnet operator serve, whose routes read as the admin (``viewer_access.operator_viewer``).
    app.state.serve_posture = "full"
    app.include_router(canonical_insights.router, prefix="/api")
    return TestClient(app)


def test_the_route_serves_a_canonical_resolves_a_merge_and_refuses_a_split(
    conn: Connection, client: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _corpus(conn)
    publish_groupings(
        conn,
        Groupings(
            payloads={
                CANONICAL: _doc(
                    _canonical(C1, "a", "a", "b"),
                    history=[{"old_id": C3, "new_id": C1, "kind": "merge"}],
                )
            }
        ),
    )
    current = client.get(f"/api/canonical-insights/{C1}")
    assert current.status_code == 200
    body = current.json()
    assert (body["canonical_id"], body["resolved_from"], body["representative"]) == (
        C1,
        None,
        "insight:a",
    )
    assert (body["member_count"], body["item_count"], body["publisher_count"]) == (2, 2, 1)
    assert body["first_published_at"].startswith("2026-11-01")
    assert [(m["natural_id"], m["item_natural_id"]) for m in body["members"]] == [
        ("insight:b", "item:2"),
        ("insight:a", "item:1"),
    ]
    assert body["members"][0]["quotes"][0]["natural_id"] == "quote:b"
    merged = client.get(f"/api/canonical-insights/{C3}")
    assert (merged.status_code, merged.json()["canonical_id"], merged.json()["resolved_from"]) == (
        200,
        C1,
        C3,
    )
    publish_groupings(
        conn,
        Groupings(
            payloads={
                CANONICAL: _doc(
                    _canonical(C2, "a", "a", "b"),
                    _canonical(C4, "c", "c", "d"),
                    history=[
                        {"old_id": C1, "new_id": C2, "kind": "split"},
                        {"old_id": C1, "new_id": C4, "kind": "split"},
                    ],
                )
            }
        ),
    )
    split = client.get(f"/api/canonical-insights/{C1}")
    assert split.status_code == 409
    assert split.json() == {
        "detail": "The canonical insight was split.",
        "reason": "split",
        "canonical_ids": [C2, C4],
    }
    assert client.get("/api/canonical-insights/not-a-uuid").status_code == 404
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "0")
    assert client.get(f"/api/canonical-insights/{C2}").status_code == 404
    conn.rollback()


def test_a_canonical_only_a_show_in_review_carries_answers_the_public_as_an_unknown_id(
    conn: Connection, client: Any  # noqa: F811
) -> None:
    """Database's ruling (2026-12-13, Public's finding): canonical_members returned a canonical's
    head (counts, representative insight id) with no member the viewer sees, so the public got 200
    and an empty member list, both a leak and an oracle beside an unknown id's 404."""
    from sqlalchemy import text

    _corpus(conn)
    conn.execute(text("update corpus.content_items set audience = 'public'"))
    conn.execute(
        text(
            "update corpus.content_items set audience = 'review'"
            " where natural_id in ('item:1', 'item:2')"
        )
    )
    publish_groupings(conn, Groupings(payloads={CANONICAL: _doc(_canonical(C1, "a", "a", "b"))}))
    assert client.get(f"/api/canonical-insights/{C1}").status_code == 200  # the admin's
    client.app.state.serve_posture = "operator_public"
    hidden = client.get(f"/api/canonical-insights/{C1}")
    unknown = client.get(f"/api/canonical-insights/{C4}")
    assert (hidden.status_code, hidden.json()) == (unknown.status_code, unknown.json())
    assert hidden.status_code == 404
    conn.rollback()
