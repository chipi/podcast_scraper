"""The catalogues of threat reports, Malpedia and ORKL, each from a few rows in its own form."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

import pytest

from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset
from podcast_scraper.modules.security import libraries as rk
from tests.unit.podcast_scraper._held_to_mapping import held_to_mapping  # noqa: F401

pytestmark = pytest.mark.unit

LIBRARY = """@online{a:20260102:fast:1,
   author = {Ann},
   title = {{Fast {Cash} returns}},
   date = {2026-01-02},
   organization = {Lab},
   url = {https://www.lab.test/fast/},
   language = {English},
   urldate = {2026-01-03}
}

@techreport{b:2026:group:2,
   author = {Bob},
   title = {{On a group}},
   date = {2026-02},
   institution = {Office},
   url = {https://office.test/g.pdf}
}

@online{c:2026:alone:3,
   author = {Cid},
   title = {{On nothing we know}},
   date = {2026-03-01},
   url = {https://c.test}
}
"""


def _malpedia(**families: Any) -> bytes:
    first = {
        "common_name": "FastCash",
        "alt_names": ["Fast"],
        "attribution": ["Lazarus Group", "Nobody"],
        "library_entries": ["a:20260102:fast:1", "gone"],
    }
    groups = {"Lazarus Group": {"uuid": "u-1", "meta": {"refs": ["https://office.test/g.pdf"]}}}
    answers = {
        "version": {"version": 7, "date": "2026-12-18T15:36:23Z"},
        "families": {"aix.fastcash": first, **families},
        "actors": groups,
    }

    def fetch(url: str, *_: Any) -> bytes:
        part = url.rsplit("/", 1)[1]
        return LIBRARY.encode() if part == "bib" else json.dumps(answers[part]).encode()

    return rk.gather_malpedia(fetch, DatasetSpec("m", "d", "D", "https://m.test/get/", *[""] * 4))


def test_a_report_leads_to_its_malware_and_its_group() -> None:
    got = rk.read_malpedia(_malpedia())
    named = {t.key: t for t in got.entities}
    assert set(named) == {"aix.fastcash", "a:20260102:fast:1", "b:2026:group:2"}
    assert named["aix.fastcash"].props["platforms"] == ["AIX"]
    report = named["a:20260102:fast:1"]
    assert (report.label, report.props["publisher"]) == ("Fast {Cash} returns", "Lab")
    assert report.identifiers == (("url", "lab.test/fast"),)
    assert {(k.type, k.from_key, k.to_key) for k in got.relationships} == {
        ("security.uses", "id:object:misp:u-1", "aix.fastcash"),
        ("security.covers", "a:20260102:fast:1", "aix.fastcash"),
        ("security.covers", "b:2026:group:2", "id:object:misp:u-1"),
    }
    assert dict(got.skipped) == {
        "group that is not in the list of groups": 1,
        "report that is not in the library": 1,
        "report on no malware and no group": 1,
    }
    assert got.version == "7"


def _row(key: str, title: str, day: str, *named: str) -> dict[str, Any]:
    actors = [{"main_name": n, "aliases": None} for n in named]
    return {
        "sha1_hash": key,
        "title": title,
        "authors": "Ann, Lab",
        "language": "EN",
        "references": ["http://lab.test/" + key],
        "file_creation_date": day + "T00:00:00Z",
        "threat_actors": actors,
        "files": {"pdf": f"https://files.test/{key}.pdf"},
        "plain_text": "never kept",
    }


def _orkl(*rows: dict[str, Any]) -> tuple[bytes, list[str]]:
    asked: list[str] = []
    galaxy = [
        {"value": "Turla", "uuid": "u-1", "meta": {"synonyms": ["Secret Blizzard", "Twice"]}},
        {"value": "Cron", "uuid": "u-2"},
        {"value": "Other", "uuid": "u-3", "meta": {"synonyms": ["Twice"]}},
    ]

    def fetch(url: str, *_: Any) -> bytes:
        asked.append(url)
        if "misp-galaxy" in url:
            return json.dumps({"values": galaxy}).encode()
        start = int(url.split("offset=")[1].split("&")[0])
        return json.dumps({"data": list(rows[start : start + 100]) or None}).encode()

    raw = rk.gather_orkl(fetch, DatasetSpec("o", "d", "D", "https://o.test/entries", *[""] * 4))
    return raw, asked


def test_a_report_is_on_a_group_only_when_its_title_names_it() -> None:
    day = date.today().isoformat()
    raw, _ = _orkl(
        _row("1", "Secret Blizzard's toolkit", day, "Turla", "Secret Blizzard", "Cron"),
        _row("2", "A plugin is attacked", day, "Cron"),
        _row("3", "Crontab and Twice", day, "Cron", "Twice"),
        _row("4", " ", day),
        _row("5", "Nobody is named", day),
    )
    assert b"never kept" not in raw
    got = rk.read_orkl(raw)
    assert [(k.from_key, k.to_key) for k in got.relationships] == [("1", "id:object:misp:u-1")]
    # The library ties a report to a group by text only: the relationship is this reader's.
    assert "title names the group" in got.relationships[0].props["derived_by"]
    assert dict(got.skipped) == {
        "report without a title": 1,
        "report whose title names none of the groups found in its text": 2,
    }
    first = next(t for t in got.entities if t.key == "1")
    assert first.identifiers == (("url", "lab.test/1"),)
    assert first.props["file"] == "https://files.test/1.pdf" and got.version == day


def test_reports_are_read_page_by_page_until_they_are_too_old() -> None:
    day, old = date.today().isoformat(), (date.today() - timedelta(days=400)).isoformat()
    rows = [_row(str(i), f"Report {i}", day) for i in range(150)]
    rows += [_row(f"old{i}", "Old", old) for i in range(150)]
    raw, asked = _orkl(*rows)
    assert len(json.loads(raw)["reports"]) == 150
    assert sum("offset=" in u for u in asked) == 2


@pytest.mark.parametrize("read", [rk.read_malpedia, rk.read_orkl])
@pytest.mark.parametrize("raw", [b"<html>", b"[]", b"{}"])
def test_another_answer_is_refused(read: Any, raw: bytes) -> None:
    with pytest.raises(UnreadableDataset):
        read(raw)


def test_an_empty_catalogue_is_refused() -> None:
    with pytest.raises(UnreadableDataset, match="holds no report"):
        rk.read_orkl(_orkl()[0])
    with pytest.raises(UnreadableDataset, match="not ORKL"):
        rk.gather_orkl(lambda *_: b"<html>", DatasetSpec("o", "d", "D", "u", *[""] * 4))
    with pytest.raises(UnreadableDataset, match="not Malpedia"):
        rk.gather_malpedia(lambda *_: b"<html>", DatasetSpec("m", "d", "D", "u", *[""] * 4))
