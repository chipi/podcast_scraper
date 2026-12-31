"""The ``summary_short:<scope>`` search row's text: the prose where the episode has it, else today's
``short_summary`` (summary_prose D5, commit 5; the operator, 2026-12-23; Database's ruling).

The row id and its ``source_id`` stay, so the incremental index re-embeds only the episodes whose
text changed. On rows the writer keeps ``summary_short`` as today's text, and the row reads the
prose only when ``summary_is_prose`` is set, so today's text stays recoverable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.db import corpus_rows
from podcast_scraper.search import rows_source
from podcast_scraper.search.indexer import _collect_docs_for_episode

pytestmark = pytest.mark.unit

PROSE = "The guest explains why the ports moved north."
TODAY = "A stored join."


def _file_rows(root: Path, summary: Dict[str, Any]) -> List[Any]:
    doc = {
        "feed": {"feed_id": "showx", "title": "Show X"},
        "episode": {"episode_id": "ep1", "title": "T", "published_date": "2026-06-15T00:00:00Z"},
        "summary": summary,
    }
    (root / "metadata").mkdir()
    path = root / "metadata" / "ep.metadata.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    rows = _collect_docs_for_episode(
        root,
        path,
        doc,
        target_tokens=200,
        overlap_tokens=20,
        metadata_relative_path="metadata/ep.metadata.json",
    )
    return [r for r in rows if r[2].get("doc_type") == "summary_short"]


class TestTheFileBuild:
    def test_the_row_is_the_prose_where_there_is_prose(self, tmp_path: Path) -> None:
        rows = _file_rows(
            tmp_path, {"summary": f" {PROSE} ", "bullets": ["One."], "short_summary": TODAY}
        )
        assert [(r[1], r[2]["source_id"]) for r in rows] == [(PROSE, "short_summary")]
        assert rows[0][0].startswith("summary_short:")

    def test_without_prose_the_row_is_todays_text(self, tmp_path: Path) -> None:
        rows = _file_rows(tmp_path, {"summary": "  ", "bullets": ["One."], "short_summary": TODAY})
        assert [r[1] for r in rows] == [TODAY]


class TestTheRows:
    def test_the_writer_keeps_todays_short_summary(self) -> None:
        doc = {"summary": {"summary": PROSE, "bullets": ["One."], "short_summary": TODAY}}
        attrs = corpus_rows._catalog_type_attrs(doc, "m.json", None)
        assert (attrs["summary_short"], attrs["summary_text"], attrs["summary_is_prose"]) == (
            TODAY,
            PROSE,
            True,
        )

    @pytest.mark.parametrize(
        "attrs, text",
        [
            ({"summary_text": PROSE, "summary_is_prose": True, "summary_short": TODAY}, PROSE),
            ({"summary_text": "A failed reply.", "summary_short": TODAY}, TODAY),
            ({"summary_text": PROSE, "summary_is_prose": "yes", "summary_short": TODAY}, TODAY),
            ({"summary_is_prose": True, "summary_short": TODAY}, TODAY),
            ({}, None),
        ],
    )
    def test_the_row_reads_the_prose_only_under_the_flag(
        self, attrs: Dict[str, Any], text: Any
    ) -> None:
        assert rows_source._summary_row_text(attrs) == text

    def test_the_rule_is_public_under_its_own_name(self) -> None:
        # Common's episode reader takes the index's own text rule (batch 5); the old name stays.
        assert rows_source._summary_row_text is rows_source.summary_row_text
        attrs = {"summary_text": PROSE, "summary_is_prose": True, "summary_short": TODAY}
        assert rows_source.summary_row_text(attrs) == PROSE
