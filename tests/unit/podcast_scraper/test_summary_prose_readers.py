"""What an episode shows as its summary (summary_prose D5; the operator, 2026-12-23).

Record: ``docs/wip/changes/summary_prose.md``. "After we deploy batch 4 all summaries everywhere
should stay as they are, BUT after we backfill prose summaries they should simply take over
everywhere." So every reader shows the stored prose ``summary`` when there is one
(:func:`~podcast_scraper.summarization.summary_prose.prose_summary`), and otherwise exactly what it
showed before the prose: the catalog ``raw_text`` then ``short_summary``, news the first two
bullets then ``raw_text``, the OG blurb the first bullet then ``summary_text``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import pytest

from podcast_scraper import content_types as ct
from podcast_scraper.builders import context_digest_builder
from podcast_scraper.db import corpus_rows
from podcast_scraper.news import document
from podcast_scraper.publishers import Registry
from podcast_scraper.server import catalog_rows, content_source
from podcast_scraper.server.corpus_catalog import (
    build_catalog_rows,
    build_catalog_rows_cumulative,
    catalog_row_for_metadata_path,
)
from podcast_scraper.server.og import build as og_build
from podcast_scraper.summarization.summary_prose import prose_summary
from podcast_scraper.workflow import append_resume, show_metadata

pytestmark = pytest.mark.unit

PROSE = "The guest explains why the ports moved north."
OLD = {
    "bullets": ["One.", "Two.", "Three."],
    "raw_text": "A failed reply.",
    "short_summary": "A stored join.",
}


class TestProseSummary:
    def test_the_prose_stripped(self) -> None:
        assert prose_summary(dict(summary=f"  {PROSE} ", **OLD)) == PROSE

    @pytest.mark.parametrize(
        "summary",
        [OLD, {"summary": "  "}, {"summary": 3}, {"bullets": ["One."]}, None, "text"],
    )
    def test_no_prose_is_none(self, summary: Any) -> None:
        assert prose_summary(summary) is None


def _meta(summary: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "episode": {"title": "E", "guid": "g1"},
        "feed": {"title": "F", "url": "https://example.com/f.xml"},
        "summary": summary,
    }


class TestTheCatalog:
    @pytest.mark.parametrize(
        "summary, shown, is_prose",
        [
            ({"summary": PROSE, **OLD}, PROSE, True),
            (OLD, "A failed reply.", False),
            ({"bullets": ["One."], "short_summary": "One."}, "One.", False),
            ({"raw_text": "r"}, "r", False),
            ({"bullets": ["One."]}, None, False),
        ],
    )
    def test_the_three_builders_show_the_prose_else_todays_text(
        self, tmp_path: Path, summary: Dict[str, Any], shown: Optional[str], is_prose: bool
    ) -> None:
        rel = "run_1/metadata/e.metadata.json"
        (tmp_path / "run_1" / "metadata").mkdir(parents=True)
        (tmp_path / rel).write_text(json.dumps(_meta(summary)), encoding="utf-8")
        rows = [
            catalog_row_for_metadata_path(tmp_path, rel),
            *build_catalog_rows(tmp_path),
            *build_catalog_rows_cumulative(tmp_path),
        ]
        assert len(rows) == 3
        assert [(r.summary_text, r.summary_is_prose) for r in rows if r] == [(shown, is_prose)] * 3


class TestTheRows:
    def test_the_writer_stores_the_prose_and_its_flag(self) -> None:
        attrs = corpus_rows._catalog_type_attrs(
            {"summary": {"summary": PROSE, **OLD}}, "m.json", None
        )
        assert (attrs["summary_text"], attrs["summary_is_prose"]) == (PROSE, True)

    def test_without_prose_the_writer_stores_todays_text_and_no_flag(self) -> None:
        attrs = corpus_rows._catalog_type_attrs({"summary": OLD}, "m.json", None)
        assert attrs["summary_text"] == "A failed reply."
        assert "summary_is_prose" not in attrs
        assert attrs["summary_bullets"] == OLD["bullets"]

    @pytest.mark.parametrize("flag, is_prose", [(True, True), (None, False), ("yes", False)])
    def test_the_reader_reads_the_flag(self, flag: Any, is_prose: bool) -> None:
        attrs: Dict[str, Any] = {
            "metadata_relative_path": "m/e.metadata.json",
            "summary_text": PROSE,
        }
        if flag is not None:
            attrs["summary_is_prose"] = flag
        row = catalog_rows.catalog_row({"title": "E", "type_attrs": attrs})
        assert row is not None and row.summary_is_prose is is_prose


class TestNewsAndTheDigest:
    @staticmethod
    def _news(summary: Dict[str, Any]) -> Optional[str]:
        item = ct.ItemContext(
            content_type=ct.content_type("news_article"),
            item_id="item:news_article:abc",
            source_id="source:agg",
            transport="rss",
            times={"published_at": "2026-11-17T08:00:00Z"},
            fields={"url": "https://daily.test/a", "title": "T", "body_sha256": "f" * 64},
        )
        return document.shape({"summary": summary}, item, registry=Registry(())).get("summary")

    @pytest.mark.parametrize(
        "summary, shown",
        [({"summary": PROSE, **OLD}, PROSE), (OLD, "One. Two."), ({"raw_text": "r"}, "r")],
    )
    def test_news_shows_the_prose_else_todays_text(
        self, summary: Dict[str, Any], shown: Optional[str]
    ) -> None:
        assert self._news(summary) == shown

    @pytest.mark.parametrize(
        "summary, shown",
        [
            ({"summary": PROSE, "long_summary": "x", **OLD}, PROSE),
            ({"long_summary": "x", **OLD}, "x"),
        ],
    )
    def test_the_digest_shows_the_prose_else_todays_text(
        self, summary: Dict[str, Any], shown: str
    ) -> None:
        assert context_digest_builder._summary_text({"summary": summary}) == shown


class TestPresence:
    @pytest.mark.parametrize(
        "summary, present",
        [
            ({"summary": PROSE}, True),
            ({"bullets": ["One."]}, True),
            ({"raw_text": "r"}, True),
            ({}, False),
        ],
    )
    def test_append_resume(self, summary: Dict[str, Any], present: bool) -> None:
        assert append_resume._summary_looks_present(summary) is present

    @pytest.mark.parametrize(
        "summary, missing",
        [({"summary": PROSE}, False), ({"short_summary": "s"}, False), ({"raw_text": "r"}, True)],
    )
    def test_show_metadata(self, tmp_path: Path, summary: Dict[str, Any], missing: bool) -> None:
        issues = show_metadata._episode_issues(tmp_path / "m.json", {"summary": summary})
        assert (show_metadata.ISSUE_SUMMARY_MISSING in issues) is missing


class TestTheOgBlurb:
    @staticmethod
    def _row(**fields: Any) -> Any:
        base = dict(
            summary_bullets=("One.", "Two."), summary_text="A stored join.", summary_is_prose=False
        )
        return SimpleNamespace(**{**base, **fields})

    def test_the_prose_when_the_row_has_it(self) -> None:
        assert (
            og_build._summary_blurb(self._row(summary_text=PROSE, summary_is_prose=True)) == PROSE
        )

    def test_without_prose_the_first_bullet_as_today(self) -> None:
        assert og_build._summary_blurb(self._row()) == "One."

    def test_without_bullets_the_summary_text_as_today(self) -> None:
        assert og_build._summary_blurb(self._row(summary_bullets=())) == "A stored join."
        assert og_build._summary_blurb(self._row(summary_bullets=(), summary_text=None)) is None

    def test_a_bullets_only_episode_has_a_summary(self, tmp_path: Path) -> None:
        (tmp_path / "metadata").mkdir()
        meta = _meta({"bullets": ["One.", "Two."]})
        (tmp_path / "metadata" / "e.metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        row = catalog_row_for_metadata_path(tmp_path, "metadata/e.metadata.json")
        assert row is not None
        assert content_source.row_to_summary(tmp_path, row).has_summary is True
