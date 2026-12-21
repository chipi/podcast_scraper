"""The search path lifts a transcript hit to the shown insight whose quote overlaps its chunk,
read from rows (``intents.transcript_lifts``, plan row 22 search M2): the hits carry no char
offsets, so the GI-file lift never fired on /api/search."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search

pytestmark = pytest.mark.unit

LIFTED = {"insight": {"id": "insight:a"}, "quote": {"timestamp_start_ms": 0}}


def _hit(doc_id: str, doc_type: str = "transcript", **meta: Any) -> Dict[str, Any]:
    return {"doc_id": doc_id, "metadata": {"doc_type": doc_type, "episode_id": "ep-1", **meta}}


def _lift(rows: List[Dict[str, Any]], visible: Any = None) -> List[List[str]]:
    asked: List[List[str]] = []

    def fetch(ids: List[str]) -> Dict[str, Dict[str, Any]]:
        asked.append(ids)
        return {i: LIFTED for i in ids if i != "chunk:none"}

    corpus_search._lift_transcript_hits(rows, visible, fetch, viewer=Viewer.ADMIN)
    return asked


def test_transcript_hits_are_lifted_in_one_call_and_other_hits_are_not_asked() -> None:
    rows = [
        _hit("chunk:a"),
        _hit("chunk:none"),
        _hit("chunk:a"),
        _hit("insight:x", "insight"),
        _hit("chunk:es", index_layer="source"),
    ]
    assert _lift(rows) == [["chunk:a", "chunk:none"]]
    assert [r.get("lifted") for r in rows] == [LIFTED, None, LIFTED, None, None]


def test_a_lift_to_an_insight_the_scope_does_not_hold_is_left_off() -> None:
    rows = [_hit("chunk:a"), _hit("chunk:b")]
    _lift(rows, visible={("ep-1", "insight:other")})
    assert [r.get("lifted") for r in rows] == [None, None]
    _lift(rows, visible={("ep-1", "insight:a")})
    assert [r.get("lifted") for r in rows] == [LIFTED, LIFTED]


def test_no_transcript_hit_reads_nothing() -> None:
    assert _lift([_hit("insight:x", "insight")]) == []
