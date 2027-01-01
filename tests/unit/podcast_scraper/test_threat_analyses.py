"""Threat reports as a content type, and the library they come from."""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper import content_types as ct
from podcast_scraper.modules.security import analyses as reports
from podcast_scraper.modules.security.analyses import orkl
from podcast_scraper.server.corpus_digest import diversify_types_rows, TYPE_ROWS
from tests.unit.podcast_scraper._held_to_mapping import held_to_mapping  # noqa: F401

pytestmark = pytest.mark.unit

TODAY = date.today()
SOURCE = SimpleNamespace(url="https://orkl.test/entries")


def _row(number: int, **own: Any) -> Dict[str, Any]:
    row = {
        "sha1_hash": f"h{number}",
        "title": f"  Report\n{number} ",
        "file_creation_date": f"{TODAY}T00:00:00Z",
        "created_at": f"2026-12-01T00:{number // 60:02}:{number % 60:02}Z",
        "plain_text": "word " * 200,
        "language": "EN",
        "authors": "Ann, Lab",
        "references": ["file.pdf", f"https://lab.test/{number}"],
    }
    return {**row, **own}


def _library(monkeypatch: pytest.MonkeyPatch, rows: Optional[List[Any]]) -> List[str]:
    """The library holding ``rows``, newest first; the addresses it was asked for."""
    asked: List[str] = []

    def fetch(url: str, *_: Any) -> Any:
        asked.append(url)
        if rows is None:
            return None
        start = int(url.split("offset=")[1].split("&")[0])
        page = rows[start : start + orkl.PAGE] or None
        return SimpleNamespace(content=json.dumps({"data": page}).encode())

    monkeypatch.setattr(orkl.downloader, "fetch_url", fetch)
    return asked


def test_the_first_run_takes_the_newest_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _library(monkeypatch, [_row(n) for n in range(200, 0, -1)])
    items, cursor = orkl.list_items(SOURCE, None)
    assert [i.item_id for i in items[:2]] == ["h200", "h199"] and len(asked) == 1
    assert cursor == _row(200)["created_at"]
    first = items[0]
    assert (first.metadata["title"], first.metadata["language"]) == ("Report 200", "en")
    assert first.url == "https://lab.test/200" and first.text is not None


def test_a_later_run_takes_what_came_after_oldest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _library(monkeypatch, [_row(n) for n in range(200, 0, -1)])
    items, cursor = orkl.list_items(SOURCE, _row(130)["created_at"])
    assert [i.item_id for i in items] == [f"h{n}" for n in range(131, 201)] and len(asked) == 2
    assert cursor == _row(200)["created_at"]
    assert orkl.list_items(SOURCE, cursor) == ([], cursor)


def test_after_a_long_pause_no_report_is_passed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """1,400 new ones are more than the first run's 1,000: the oldest come first, and the cursor
    goes no further than those, so the next run goes on from there."""
    _library(monkeypatch, [_row(n) for n in range(1500, 0, -1)])
    seen: List[str] = []
    cursor: Optional[str] = _row(100)["created_at"]
    for _ in range(8):
        items, cursor = orkl.list_items(SOURCE, cursor)
        seen += [i.item_id for i in items]
        assert len(items) <= orkl.KEEP and (not items or cursor == items[-1].cursor)
    assert seen == [f"h{n}" for n in range(101, 1501)]
    # Many that entered at one moment are never cut in two.
    same = [_row(n, created_at="2026-12-02T00:00:00Z") for n in range(2000, 2150)]
    _library(monkeypatch, [*same, *(_row(n) for n in range(1500, 1350, -1))])
    seen, cursor = [], _row(1350)["created_at"]
    for _ in range(3):
        items, cursor = orkl.list_items(SOURCE, cursor)
        seen += [i.item_id for i in items]
    assert sorted(seen) == sorted(f"h{n}" for n in [*range(1351, 1501), *range(2000, 2150)])
    assert len(seen) == len(set(seen))
    _library(monkeypatch, [_row(n, created_at="2026-12-02T00:00:00Z") for n in range(300)])
    with pytest.raises(orkl.NotAnswered, match="of one moment"):
        orkl.list_items(SOURCE, _row(1)["created_at"])
    _library(monkeypatch, [_row(n) for n in range(1500, 0, -1)])
    monkeypatch.setattr(orkl, "ALL_PAGES", 3)
    with pytest.raises(orkl.NotAnswered, match="more than 150 reports as new"):
        orkl.list_items(SOURCE, _row(100)["created_at"])


def test_what_cannot_be_read_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    old = f"{TODAY - timedelta(days=orkl.MAX_AGE_DAYS + 1)}T00:00:00Z"
    rows = [
        _row(9, file_creation_date=old),
        _row(8, file_creation_date="0001-01-01T00:00:00Z"),
        _row(7, plain_text="Access denied"),
        _row(6, title=" "),
        _row(5, plain_text="a\x00b " * 200, references=None),
    ]
    _library(monkeypatch, rows)
    (item,), cursor = orkl.list_items(SOURCE, None)
    assert item.item_id == "h5" and item.url is None and "\x00" not in str(item.text)
    # The cursor goes past them: they would be left out again.
    assert cursor == _row(9)["created_at"]


def test_a_library_that_does_not_answer_fails_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _library(monkeypatch, None)
    with pytest.raises(orkl.NotAnswered, match="did not answer"):
        orkl.list_items(SOURCE, None)
    html = SimpleNamespace(content=b"<html>")
    monkeypatch.setattr(orkl.downloader, "fetch_url", lambda *_: html)
    with pytest.raises(orkl.NotAnswered, match="no list of reports"):
        orkl.list_items(SOURCE, None)


def test_a_report_is_listed_in_studio_and_its_text_is_not_shown() -> None:
    kind = ct.content_type(reports.NAME)
    assert reports.NAME in ct.catalogued_types() and not kind.shows_text
    one = ct.SourceItem(item_id="h1", url="https://www.lab.test/a?utm_source=x")
    same = ct.SourceItem(item_id="h2", url="https://www.lab.test/a")
    assert ct.item_id(kind, one) == ct.item_id(kind, same)
    assert ct.item_id(kind, ct.SourceItem(item_id="h3")) == "item:threat_analysis:h3"
    assert kind.shape_metadata is not None
    context = ct.ItemContext(content_type=kind, transport=orkl.NAME)
    doc = kind.shape_metadata({"feed": {"title": "https://orkl.test", "feed_id": "f"}}, context)
    assert doc == {"content_type": "threat_analysis", "feed": {"title": "ORKL", "feed_id": "f"}}


def test_a_reports_details_say_what_its_library_allows_and_lead_to_the_catalogue() -> None:
    kind = ct.content_type(reports.NAME)
    assert kind.terms_of is not None and kind.catalogue_number is not None
    terms = kind.terms_of("ORKL")
    assert terms is not None and "no licence" in terms.licence and terms.url == "https://orkl.eu"
    assert kind.terms_of("Another library") is None and kind.terms_of(None) is None
    # The number is the one the catalogue's reader gives the same report (report_knowledge).
    from podcast_scraper.modules.security import libraries as rk

    link = "https://www.lab.test/a/#top"
    thing = rk._report("h1", "orkl", "T", link, "2026-01-01", "", "")
    assert kind.catalogue_number(link) in thing.identifiers


@pytest.mark.parametrize("link", ["https://lab.test/a", None])
def test_a_stored_report_is_read_again_as_the_same_item(link: Optional[str]) -> None:
    kind = ct.content_type(reports.NAME)
    first = ct.SourceItem(item_id="h1", url=link, metadata={"title": "A report"})
    written = ct.item_id(kind, first)
    episode = {"title": "A report", "published_date": "2026-12-01T00:00:00Z", "guid": written}
    assert kind.restore_item is not None
    again = kind.restore_item({"episode": {**episode, "link": link}}, "the text")
    assert ct.item_id(kind, again) == written
    assert again.metadata == {"title": "A report", "published_at": "2026-12-01T00:00:00Z"}
    assert (again.text, again.url) == ("the text", link)


def test_one_library_fills_more_of_the_digest_than_one_show() -> None:
    def rows(feeds: int, each: int) -> Any:
        return [
            SimpleNamespace(feed_id=f"f{f}", episode_id=f"{f}-{n}", sort_key=lambda n=n: n)
            for n in range(each)
            for f in range(feeds)
        ]

    def counted(feeds: int) -> int:
        return len(diversify_types_rows(rows(feeds, 20), max_rows=36, per_feed_cap=3))

    assert (counted(1), counted(2), counted(5)) == (TYPE_ROWS, TYPE_ROWS, 15)
