"""``intents.trending``: one owner of "is a topic trending" (D4.1, operator 2026-11-30): a ranked
list and a ``rising`` flag, reproducing the ``temporal_velocity`` enricher over the rows."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest
from sqlalchemy import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.schema import item_nodes
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _typed

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

#: ``(published, topics)``: a topic is ``(id, label)``.
Episode = tuple[str, list[tuple[str, str]]]


def _topic(name: str) -> tuple[str, str]:
    return (f"topic:{name}", name.replace("-", " "))


def _load(
    conn: Connection, episodes: list[Episode], source: int | None = None  # noqa: F811
) -> None:
    source = source or _source(conn)
    made: dict[str, int] = {}
    for n, (published, topics) in enumerate(episodes):
        item = _item(
            conn,
            source,
            f"e{n}",
            served=1,
            has_kg=True,
            published_at=datetime.fromisoformat(published.replace("Z", "+00:00")),
        )
        for position, (natural_id, label) in enumerate(topics):
            if natural_id not in made:
                made[natural_id] = _typed(conn, natural_id, "topic", label)
            conn.execute(
                insert(item_nodes).values(
                    item_id=item,
                    entity_id=made[natural_id],
                    position=position,
                    props={"label": label},
                )
            )


def _mentions(counts: dict[str, list[str]]) -> list[Episode]:
    """One episode per mention: ``{topic: [iso dates]}``."""
    return [(date, [_topic(name)]) for name, dates in counts.items() for date in dates]


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["natural_id"]: r for r in rows}


def test_rising_is_velocity_at_least_one_and_a_half_and_a_total_of_three(
    conn: Connection,  # noqa: F811
) -> None:
    """velocity = (6 * last + 3) / (total6 + 3) with the last month's count ``last`` over
    ``total6`` in the six months ending there: 7 with last 2 is exactly 1.5, 8 is 1.36."""
    earlier = [f"2026-{m:02d}-10T10:00:00Z" for m in (6, 7, 8, 9, 10)]
    nov = "2026-11-10T10:00:00Z"
    _load(
        conn,
        _mentions(
            {
                "exactly": [nov, nov, *earlier],  # total6 7: 1.5
                "almost": [nov, nov, *earlier, "2026-10-11T10:00:00Z"],  # total6 8: 1.3636
                # total6 16 with last 4: 27 / 19 = 1.4211, in [1.4, 1.5): below the gate
                "nearly": [nov] * 4
                + [f"2026-{m:02d}-1{d}T10:00:00Z" for m in range(6, 11) for d in (0, 1)]
                + ["2026-10-12T10:00:00Z", "2026-10-13T10:00:00Z"],
                "three": [nov, nov, nov],  # total 3, velocity 3.5
                "two": [nov, nov],  # velocity 3.0 but total 2
                "once": [nov],  # below the floor: not listed
            }
        ),
    )
    got = _by_id(intents.trending(conn, now=NOW, viewer=Viewer.ADMIN))
    assert set(got) == {
        "topic:exactly",
        "topic:almost",
        "topic:nearly",
        "topic:three",
        "topic:two",
    }
    assert (got["topic:exactly"]["velocity"], got["topic:exactly"]["rising"]) == (1.5, True)
    assert (got["topic:almost"]["velocity"], got["topic:almost"]["rising"]) == (1.3636, False)
    assert (got["topic:nearly"]["velocity"], got["topic:nearly"]["rising"]) == (1.4211, False)
    assert (got["topic:three"]["total"], got["topic:three"]["rising"]) == (3, True)
    assert (got["topic:two"]["total"], got["topic:two"]["velocity"]) == (2, 3.0)
    assert got["topic:two"]["rising"] is False
    conn.rollback()


def test_trending_is_ranked_by_trend_score_and_limited_and_counts_an_alias_once(
    conn: Connection,  # noqa: F811
) -> None:
    nov, old = "2026-11-10T10:00:00Z", "2026-02-10T10:00:00Z"
    canon = _typed(conn, "topic:ai", "topic", "AI")
    alias = _typed(conn, "topic:ai-2", "topic", "AI again", canonical_id=canon)
    source = _source(conn)
    for n in range(3):
        item = _item(
            conn,
            source,
            f"ai{n}",
            served=1,
            has_kg=True,
            published_at=datetime.fromisoformat(nov.replace("Z", "+00:00")),
        )
        conn.execute(
            insert(item_nodes),
            [
                {"item_id": item, "entity_id": canon, "position": 0, "props": {"label": "AI"}},
                {"item_id": item, "entity_id": alias, "position": 1, "props": {"label": "AI"}},
            ],
        )
    _load(conn, _mentions({"recent": [nov] * 4, "stale": [old] * 4}), source)
    got = intents.trending(conn, now=NOW, viewer=Viewer.ADMIN)
    assert [r["natural_id"] for r in got] == ["topic:recent", "topic:ai", "topic:stale"]
    ai = _by_id(got)["topic:ai"]
    assert ai["total"] == 3 and ai["label"] == "AI"
    assert [
        r["natural_id"] for r in intents.trending(conn, limit=1, now=NOW, viewer=Viewer.ADMIN)
    ] == ["topic:recent"]
    with pytest.raises(ValueError, match="topics"):
        intents.trending(conn, "person", viewer=Viewer.ADMIN)
    with pytest.raises(ValueError, match="limit"):
        intents.trending(conn, limit=0, viewer=Viewer.ADMIN)
    conn.rollback()


def test_filler_topics_are_not_trending(conn: Connection) -> None:  # noqa: F811
    nov = "2026-11-10T10:00:00Z"
    _load(conn, _mentions({"welcome-back-to": [nov, nov, nov], "real-subject": [nov, nov, nov]}))
    assert [r["natural_id"] for r in intents.trending(conn, now=NOW, viewer=Viewer.ADMIN)] == [
        "topic:real-subject"
    ]
    conn.rollback()
