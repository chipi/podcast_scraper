"""A topic's perspectives served from rows (``server.rows_perspectives``): the insight stage's
rules over ``intents.topic_insights``. Each speaker is the canonical person of the first supporting
quote, the groups are most-insights first and a speaker's takes salience first, and an insight whose
first quote names nobody is no perspective. With the corpus served from rows
``relational_view`` runs no file walk and reads no corpus directory."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import read_hooks
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import relational_view, rows_perspectives
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _mention,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight, _quote, _typed

pytestmark = pytest.mark.unit


def _corpus(conn: Connection) -> list[Any]:  # noqa: F811
    source = _source(conn)
    ada = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "Ada", canonical_id=ada)
    babbage = _typed(conn, "person:charles-babbage", "person", "Charles Babbage")
    raw = _typed(conn, "person:speaker-07", "person", "SPEAKER_07")
    topic = _typed(conn, "topic:engines", "topic", "engines")
    twin = _typed(
        conn, "topic:analytical-engines", "topic", "analytical engines", canonical_id=topic
    )
    other = _typed(conn, "topic:weather", "topic", "weather")
    catalog = []
    for n, episode in (("1", "ep-1"), ("2", "ep-2")):
        item = _item(conn, source, n, served=1, has_gi=True)
        doc = _document(conn, item)
        catalog.append(SimpleNamespace(item_id=item, episode_id=episode))
        if n == "1":
            low = _insight(conn, item, doc, "low", 1, salience=0.2, position_hint=0.5)
            high = _insight(conn, item, doc, "high", 2, salience=0.9, position_hint=0.9)
            _quote(conn, item, doc, "q-low", low, 1, speaker_id=alias, start_ms=1000, end_ms=1500)
            _quote(conn, item, doc, "q-high", high, 1, speaker_id=ada, start_ms=2000, end_ms=2500)
            for i in (low, high):
                _mention(conn, i, topic, item)
            nobody = _insight(conn, item, doc, "nobody", 3)
            _quote(conn, item, doc, "q-nobody", nobody, 1)
            _mention(conn, nobody, topic, item)
            voice = _insight(conn, item, doc, "voice", 4)
            _quote(conn, item, doc, "q-voice", voice, 1, speaker_id=raw)
            _mention(conn, voice, topic, item)
            off = _insight(conn, item, doc, "off", 5)
            _quote(conn, item, doc, "q-off", off, 1, speaker_id=babbage)
            _mention(conn, off, other, item)
        else:
            both = _insight(conn, item, doc, "both", 1, salience=0.5)
            _quote(
                conn, item, doc, "q-both", both, 1, speaker_id=babbage, start_ms=7000, end_ms=7500
            )
            _quote(conn, item, doc, "q-both2", both, 2, speaker_id=ada)
            _mention(conn, both, topic, item)
            _mention(conn, both, twin, item)
    return catalog


def test_the_groups_are_the_insight_stage_s(conn: Connection) -> None:  # noqa: F811
    catalog = _corpus(conn)
    groups = rows_perspectives.topic_perspectives(
        conn, ["topic:engines"], catalog, slug_by_episode={"ep-1": "slug-1", "ep-2": "slug-2"}
    )
    # Ada (two takes, one episode, the alias folded into the canonical) leads Babbage (one take,
    # attributed by the first quote); unnamed and raw-labelled first quotes are no perspective.
    assert [
        (g["person_id"], g["person_name"], g["insight_count"], g["episode_count"]) for g in groups
    ] == [
        ("person:ada-lovelace", "Ada Lovelace", 2, 1),
        ("person:charles-babbage", "Charles Babbage", 1, 1),
    ]
    ada = groups[0]["insights"]
    assert [i.id for i in ada] == ["insight:high", "insight:low"]
    top = ada[0]
    assert (top.episode_slug, top.start_ms, top.salience, top.grounded) == (
        "slug-1",
        2000,
        0.9,
        True,
    )
    assert [(q.text, q.start_ms, q.end_ms) for q in top.quotes] == [("Quote q-high", 2000, 2500)]
    # A topic named by its alias finds the same group; two ABOUT edges count an insight once.
    twin = rows_perspectives.topic_perspectives(conn, ["topic:analytical-engines"], catalog)
    assert [(g["person_id"], g["insight_count"]) for g in twin] == [
        (g["person_id"], g["insight_count"]) for g in groups
    ]
    union = rows_perspectives.topic_perspectives(conn, ["topic:engines", "topic:weather"], catalog)
    assert {g["person_id"]: g["insight_count"] for g in union} == {
        "person:ada-lovelace": 2,
        "person:charles-babbage": 2,
    }
    conn.rollback()


def test_scope_mine_keeps_the_heard_episodes_only(conn: Connection) -> None:  # noqa: F811
    catalog = _corpus(conn)
    mine = rows_perspectives.topic_perspectives(
        conn, ["topic:engines"], catalog, keep_episode_ids={"ep-2"}
    )
    assert [(g["person_id"], g["insight_count"]) for g in mine] == [("person:charles-babbage", 1)]
    assert (
        rows_perspectives.topic_perspectives(
            conn, ["topic:engines"], catalog, keep_episode_ids=set()
        )
        == []
    )
    assert rows_perspectives.topic_perspectives(conn, [], catalog) == []
    conn.rollback()


def test_the_view_served_from_rows_runs_no_file_walk(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from podcast_scraper.db import engines

    catalog = _corpus(conn)

    @contextmanager
    def connect(_engine: Any) -> Iterator[Connection]:
        yield conn

    def no_walk(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the insight stage's file walk ran with the corpus served from rows")

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(read_hooks, "topic_perspectives", no_walk)
    monkeypatch.setattr(engines, "read_connection", connect)
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(relational_view, "cached_catalog", lambda _root: catalog)
    monkeypatch.setattr(relational_view, "slug_for_row", lambda r: f"slug-{r.episode_id}")
    monkeypatch.setattr(relational_view, "hosted_photo_urls", lambda _root: {})
    missing = Path("/no-corpus-here")
    resp = relational_view.build_topic_perspectives(missing, "topic:engines")
    assert resp is not None and resp.perspective_count == 2
    assert resp.perspectives[0].insights[0].episode_slug == "slug-ep-1"
    assert relational_view.build_topic_perspectives(missing, "topic:nothing") is None
    assert not missing.exists()
    conn.rollback()
