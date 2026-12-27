"""Podcast's and news's index parts do what their ``IndexSpec`` declares (#2835): an item that is
not ``searchable`` is no hit, its KG rows still indexed (ADR-185), and only the declared document
kinds are cut into passages. Today's declarations keep today's rows."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pytest

from podcast_scraper import content_types as ct
from podcast_scraper.search import two_tier_rows

pytestmark = pytest.mark.unit

Row = Tuple[str, str, Dict[str, Any]]
DOC_TYPES = [
    "transcript",
    "insight",
    "quote",
    "summary",
    "summary_short",
    "episode_title",
    "episode_description",
    "kg_topic",
    "kg_entity",
]


def _rows() -> List[Row]:
    return [(f"doc-{t}", f"text {t}", {"doc_type": t}) for t in DOC_TYPES]


def _types(rows: List[Row]) -> List[str]:
    return [m["doc_type"] for _d, _t, m in rows]


def test_podcasts_declared_spec_keeps_every_row() -> None:
    spec = ct.content_type(ct.PODCAST_EPISODE).index_spec
    assert spec is not None
    assert two_tier_rows.rows_by_spec(_rows(), spec) == _rows()


def test_an_unsearchable_spec_keeps_only_the_kg_rows() -> None:
    spec = ct.IndexSpec(document_kinds=(ct.TRANSCRIPT,), searchable=False)
    assert _types(two_tier_rows.rows_by_spec(_rows(), spec)) == ["kg_topic", "kg_entity"]


def test_a_spec_without_the_transcript_kind_drops_only_the_transcript_chunks() -> None:
    spec = ct.IndexSpec(document_kinds=(), searchable=True)
    assert _types(two_tier_rows.rows_by_spec(_rows(), spec)) == DOC_TYPES[1:]
