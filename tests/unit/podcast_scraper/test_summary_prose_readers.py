"""What an episode shows as its summary (summary_prose D5; the operator's decision of 2026-12-23).

Record: ``docs/wip/changes/summary_prose.md``. The shown summary was ``raw_text`` (a failed parse's
reply) or ``short_summary``, by a different rule in each reader. It is now one rule,
:func:`~podcast_scraper.summarization.summary_prose.shown_summary`: the stored prose ``summary``,
else the first two stored bullets joined, else nothing. ``raw_text`` and ``short_summary`` are not
read. The old builders stay, unused by these readers, for the m0068 / m0077 migrations until
their deletion.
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
from podcast_scraper.server import content_source
from podcast_scraper.server.corpus_catalog import (
    build_catalog_rows,
    build_catalog_rows_cumulative,
    catalog_row_for_metadata_path,
)
from podcast_scraper.server.og import build as og_build
from podcast_scraper.summarization.summary_prose import shown_summary
from podcast_scraper.workflow import append_resume, show_metadata

pytestmark = pytest.mark.unit

PROSE = "The guest explains why the ports moved north."
OLD = {
    "bullets": ["One.", "Two.", "Three."],
    "raw_text": "A failed reply.",
    "short_summary": "A stored join.",
}
JOINED = "One. Two."


def _doc(**summary: Any) -> Dict[str, Any]:
    return {"summary": summary}


class TestShownSummary:
    def test_the_prose_stripped_over_the_bullets(self) -> None:
        assert shown_summary(dict(summary=f"  {PROSE} ", **OLD)) == PROSE

    def test_no_prose_shows_the_first_two_bullets_joined(self) -> None:
        assert shown_summary(dict(**OLD)) == JOINED

    def test_one_bullet_shows_itself(self) -> None:
        assert shown_summary(dict(bullets=["One."])) == "One."

    def test_blank_prose_shows_the_bullets(self) -> None:
        assert shown_summary(dict(summary="  ", bullets=["One.", "Two."])) == JOINED

    def test_blank_and_non_text_bullets_are_skipped(self) -> None:
        assert shown_summary(dict(bullets=["", " One. ", None, 3, "Two."])) == JOINED

    @pytest.mark.parametrize(
        "summary",
        [
            {"raw_text": "r"},
            {"short_summary": "s"},
            {"bullets": [], "raw_text": "r", "short_summary": "s"},
            {"bullets": "One."},
            {"summary": "  "},
        ],
    )
    def test_without_prose_or_bullets_nothing_is_shown(self, summary: Dict[str, Any]) -> None:
        assert shown_summary(summary) is None

    def test_no_summary_block_shows_nothing(self) -> None:
        assert shown_summary(None) is None and shown_summary("text") is None


class TestTheRowsAndTheCatalog:
    def test_the_rows_summary_text_is_the_prose(self) -> None:
        attrs = corpus_rows._catalog_type_attrs(_doc(summary=PROSE, **OLD), "m.json", None)
        assert attrs["summary_text"] == PROSE

    def test_a_row_without_prose_shows_its_bullets_joined(self) -> None:
        attrs = corpus_rows._catalog_type_attrs(_doc(**OLD), "m.json", None)
        assert attrs["summary_text"] == JOINED
        assert attrs["summary_bullets"] == OLD["bullets"]

    def test_a_row_with_only_a_failed_reply_has_no_summary_text(self) -> None:
        attrs = corpus_rows._catalog_type_attrs(_doc(raw_text="r"), "m.json", None)
        assert "summary_text" not in attrs

    @pytest.mark.parametrize(
        "summary, shown",
        [({"summary": PROSE, **OLD}, PROSE), (OLD, JOINED), ({"raw_text": "r"}, None)],
    )
    def test_the_catalogs_three_readers_read_the_same_rule(
        self, tmp_path: Path, summary: Dict[str, Any], shown: Optional[str]
    ) -> None:
        meta = {
            "episode": {"title": "E", "guid": "g1"},
            "feed": {"title": "F", "url": "https://example.com/f.xml"},
            "summary": summary,
        }
        rel = "run_1/metadata/e.metadata.json"
        (tmp_path / "run_1" / "metadata").mkdir(parents=True)
        (tmp_path / rel).write_text(json.dumps(meta), encoding="utf-8")
        row = catalog_row_for_metadata_path(tmp_path, rel)
        assert row is not None and row.summary_text == shown
        assert [r.summary_text for r in build_catalog_rows(tmp_path)] == [shown]
        assert [r.summary_text for r in build_catalog_rows_cumulative(tmp_path)] == [shown]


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
        shaped = document.shape({"summary": summary}, item, registry=Registry(()))
        return shaped.get("summary")

    def test_the_news_document_carries_the_prose(self) -> None:
        assert self._news({"summary": PROSE, **OLD}) == PROSE

    def test_a_news_document_without_prose_carries_its_bullets_joined(self) -> None:
        assert self._news(OLD) == JOINED

    def test_a_news_document_with_only_a_failed_reply_has_no_summary(self) -> None:
        assert self._news({"raw_text": "r"}) is None

    def test_the_digest_reads_the_same_rule(self) -> None:
        assert context_digest_builder._summary_text(_doc(summary=PROSE, **OLD)) == PROSE
        assert context_digest_builder._summary_text(_doc(long_summary="x", **OLD)) == JOINED
        assert context_digest_builder._summary_text(_doc(short_summary="s")) is None


class TestPresence:
    @pytest.mark.parametrize(
        "summary, present",
        [({"summary": PROSE}, True), ({"bullets": ["One."]}, True), ({"raw_text": "r"}, False)],
    )
    def test_append_resume(self, summary: Dict[str, Any], present: bool) -> None:
        assert append_resume._summary_looks_present(summary) is present

    @pytest.mark.parametrize(
        "summary, missing",
        [
            ({"summary": PROSE}, False),
            ({"bullets": ["One."]}, False),
            ({"short_summary": "s"}, True),
        ],
    )
    def test_show_metadata(self, tmp_path: Path, summary: Dict[str, Any], missing: bool) -> None:
        issues = show_metadata._episode_issues(tmp_path / "m.json", {"summary": summary})
        assert (show_metadata.ISSUE_SUMMARY_MISSING in issues) is missing


class TestWhatAnEpisodeShows:
    @staticmethod
    def _row(**fields: Any) -> Any:
        base = dict(summary_title="T", summary_bullets=["One.", "Two."], summary_text=None)
        return SimpleNamespace(**{**base, **fields})

    def test_the_blurb_is_the_shown_summary(self) -> None:
        assert og_build._summary_blurb(self._row(summary_text=PROSE)) == PROSE
        assert og_build._summary_blurb(self._row(summary_text=JOINED)) == JOINED

    def test_no_shown_summary_is_no_blurb(self) -> None:
        assert og_build._summary_blurb(self._row(summary_bullets=[])) is None

    def test_a_bullets_only_episode_has_a_summary(self, tmp_path: Path) -> None:
        meta = {
            "episode": {"title": "E", "guid": "g1"},
            "feed": {"title": "F", "url": "https://example.com/f.xml"},
            "summary": {"bullets": ["One.", "Two."]},
        }
        (tmp_path / "metadata").mkdir()
        (tmp_path / "metadata" / "e.metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        row = catalog_row_for_metadata_path(tmp_path, "metadata/e.metadata.json")
        assert row is not None
        card = content_source.row_to_summary(tmp_path, row)
        assert card.has_summary is True
