"""An item's GI graph from rows (``artifacts_from_rows.gi_artifacts_from_rows``, ported from
Common's ``stages/gi/rows_artifact`` with its tests, plan row 13): item_insights rows to the GI 4.0
nodes and edges ``gi_read_view`` maps to 3.1, and the items it reads."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import artifacts_from_rows as afr
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.grounded_insights_view import gi_read_view
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _item,
    _source,
    conn,
    url,
)

ITEM = SimpleNamespace(
    item_id=7,
    natural_id="examplecast:01ABC",
    title="An episode",
    content_type="podcast_episode",
    published_at=datetime(2026, 11, 18, 18, 19, 30, tzinfo=timezone.utc),
    duration_s=2025,
    raw_feed_id="sha256:feed",
)


def _row(**extra: Any) -> dict:
    return {
        "item_id": 7,
        "natural_id": "insight:a",
        "text": "a claim",
        "insight_type": "claim",
        "position_hint": "0.2",
        "attributed": True,
        "quotes": [
            {
                "natural_id": "quote:a",
                "text": "a quote",
                "start_ms": 0,
                "end_ms": 900,
                "char_start": 10,
                "char_end": 17,
                "speaker_natural_id": "person:jane-doe",
                "speaker": "Jane Doe",
                "translated_from": None,
            },
            {
                "natural_id": "quote:b",
                "text": "un quote",
                "start_ms": 1000,
                "end_ms": 1900,
                "speaker_natural_id": None,
                "speaker": None,
                "translated_from": "fr",
            },
        ],
        "mentions": [
            {"kind": "ABOUT", "natural_id": "topic:ai", "type": "topic", "label": "ai"},
            {
                "kind": "MENTIONS_PERSON",
                "natural_id": "person:jane-doe",
                "type": "person",
                "label": "Jane Doe (written)",
            },
            {"kind": "MENTIONS_ORG", "natural_id": "org:acme", "type": "org", "label": "ACME"},
        ],
        **extra,
    }


def test_an_items_graph_has_its_item_insights_quotes_speakers_and_mentions() -> None:
    doc = afr._gi_artifact(ITEM, [_row()])
    nodes = {n["id"]: (n["type"], n["properties"]) for n in doc["nodes"]}
    assert nodes["episode:examplecast:01ABC"] == (
        "ContentItem",
        {
            "title": "An episode",
            "content_type": "podcast_episode",
            "published_at": "2026-11-18T18:19:30+00:00",
            "duration_ms": 2025000,
            "feed_id": "sha256:feed",
        },
    )
    assert nodes["topic:ai"] == ("Topic", {"label": "ai"})
    assert nodes["org:acme"] == ("Organization", {"name": "ACME"})
    # The speaker and the mention are one node, named by the speaker's shown label.
    assert [(i, p) for i, (t, p) in nodes.items() if t == "Person"] == [
        ("person:jane-doe", {"name": "Jane Doe"})
    ]
    assert nodes["insight:a"] == (
        "Insight",
        {
            "text": "a claim",
            "insight_type": "claim",
            "position_hint": 0.2,
            "attributed": True,
        },
    )
    assert nodes["quote:a"][1]["speaker_id"] == "person:jane-doe"
    assert nodes["quote:b"][1] == {
        "text": "un quote",
        "start_ms": 1000,
        "end_ms": 1900,
        "translation": {"translated": True, "source_language": "fr"},
    }
    assert [(e["type"], e["from"], e["to"]) for e in doc["edges"]] == [
        ("SUPPORTED_BY", "insight:a", "quote:a"),
        ("SPOKEN_BY", "quote:a", "person:jane-doe"),
        ("SUPPORTED_BY", "insight:a", "quote:b"),
        ("HAS_INSIGHT", "episode:examplecast:01ABC", "insight:a"),
        ("ABOUT", "insight:a", "topic:ai"),
        ("MENTIONS_PERSON", "insight:a", "person:jane-doe"),
        ("MENTIONS_ORG", "insight:a", "org:acme"),
    ]
    assert (doc["schema_version"], doc["item_id"], doc["content_type"]) == (
        "4.0",
        "examplecast:01ABC",
        "podcast_episode",
    )


def test_the_read_view_gives_the_31_names_the_readers_use() -> None:
    view = gi_read_view(afr._gi_artifact(ITEM, [_row()]))
    nodes = {n["id"]: n for n in view["nodes"]}
    assert view["episode_id"] == "examplecast:01ABC"
    assert nodes["insight:a"]["properties"]["episode_id"] == "examplecast:01ABC"
    assert nodes["quote:a"]["properties"]["episode_id"] == "examplecast:01ABC"
    assert nodes["episode:examplecast:01ABC"]["type"] == "Episode"
    quote = nodes["quote:a"]["properties"]
    assert (quote["timestamp_start_ms"], quote["timestamp_end_ms"]) == (0, 900)


def test_the_graph_ingests_it_with_the_files_edge_types() -> None:
    from podcast_scraper.search.corpus_graph import CorpusGraph

    graph = CorpusGraph()
    graph._ingest(afr._gi_artifact(ITEM, [_row()]), "gi")
    assert graph.typed_neighbors("insight:a", "ABOUT") == ["topic:ai"]
    assert graph.typed_neighbors("episode:examplecast:01ABC", "HAS_INSIGHT") == ["insight:a"]


def test_the_items_with_gi_are_read_and_an_item_without_insights_is_its_node(
    conn: Connection,  # noqa: F811
) -> None:
    from tests.unit.podcast_scraper.db.test_db_intents import _statements

    source = _source(conn)
    with_gi = _item(conn, source, "1", has_gi=True, served=0)
    without = _item(conn, source, "2", has_gi=False, served=1)
    with _statements(conn) as seen:
        got = afr.gi_artifacts_from_rows(conn, [without, with_gi], viewer=Viewer.ADMIN)
    assert len(seen) == 2
    assert list(got) == [with_gi]
    assert [n["type"] for n in got[with_gi]["nodes"]] == ["ContentItem"]
    assert got[with_gi]["edges"] == []
    assert afr.gi_from_rows(conn, without, viewer=Viewer.ADMIN) is None
    with _statements(conn) as seen:
        assert afr.gi_artifacts_from_rows(conn, [], viewer=Viewer.ADMIN) == {}
    assert seen == []
    conn.rollback()


def test_more_items_than_the_intents_key_cap_are_read_in_batches(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from podcast_scraper.db import intents

    monkeypatch.setattr(intents, "MAX_KEYS", 2)
    source = _source(conn)
    items = [_item(conn, source, str(n), has_gi=True) for n in range(5)]
    assert sorted(afr.gi_artifacts_from_rows(conn, items, viewer=Viewer.ADMIN)) == sorted(items)
    conn.rollback()
