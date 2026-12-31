"""Events other than attacks: FDA's list of medicines that are short."""

from __future__ import annotations

import json
from typing import Any

import pytest

from podcast_scraper import event_knowledge as ek
from podcast_scraper.countries import named_in
from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset

pytestmark = pytest.mark.unit

SPEC = DatasetSpec("fda", "d", "D", "https://api.test/s?limit=1000", "", "L", "", "C")


def _row(drug: str = "Lidocaine Injection", **over: Any) -> dict[str, Any]:
    return {
        "generic_name": drug,
        "status": "Current",
        "company_name": "Eugia",
        "availability": "Unavailable",
        "shortage_reason": "Demand increase",
        "initial_posting_date": "06/13/2018",
        "update_date": "12/16/2026",
        "therapeutic_category": ["Anesthesia"],
        "openfda": {"brand_name": ["XYLOCAINE"], "substance_name": ["LIDOCAINE"]},
        **over,
    }


def _read(*rows: dict[str, Any]) -> Any:
    return ek.read_fda(json.dumps({"results": rows, "total": len(rows)}).encode())


def test_packages_of_one_medicine_are_one_shortage() -> None:
    second = _row(
        "LIDOCAINE  Injection",
        company_name="Hikma",
        availability="Available",
        initial_posting_date="02/01/2017",
        shortage_reason="",
    )
    got = _read(_row(), second, _row(status="Resolved"), _row(""))
    drug, short, *firms = got.entities
    assert (drug.entity_type, drug.label) == ("product", "Lidocaine Injection")
    assert drug.props["aliases"] == ["Lidocaine", "Xylocaine"]
    assert [(f.entity_type, f.label) for f in firms] == [("company", "Eugia"), ("company", "Hikma")]
    assert short.props["known_on"] == "2017-02-01" and short.props["updated_on"] == "2026-12-16"
    assert short.props["description"] == (
        "1 of 2 packages cannot be had, from 2 companies. Reasons given: Demand increase."
    )
    assert [(k.type, k.to_key) for k in got.relationships] == [
        ("makes", drug.key),
        ("makes", drug.key),
        ("event.short_of", drug.key),
    ]
    assert got.version == "2026-12-16" and dict(got.skipped) == {
        "row that is not a current shortage": 1,
        "row without a medicine": 1,
    }


def test_an_everyday_substance_is_not_another_name_of_a_medicine() -> None:
    row = _row("Sterile Water Injection", openfda={"substance_name": ["WATER"]})
    assert "aliases" not in _read(row).entities[0].props


def test_all_pages_are_read_and_the_time_of_the_answer_is_left_out() -> None:
    def fetch(url: str) -> bytes:
        skip = int(url.partition("&skip=")[2] or 0)
        rows = [{"n": i} for i in range(skip, min(skip + 1000, 1500))]
        meta = {"results": {"total": 1500}, "last_updated": f"now {skip}"}
        return json.dumps({"meta": meta, "results": rows}).encode()

    raw = ek.gather_fda(fetch, SPEC)
    assert len(json.loads(raw)["results"]) == 1500 and b"now" not in raw


@pytest.mark.parametrize(
    "raw", [b"<html>", b"[]", b'{"results": []}', b'{"results": [], "total": 5}']
)
def test_what_is_not_the_whole_list_is_refused(raw: bytes) -> None:
    with pytest.raises(UnreadableDataset):
        ek.read_fda(raw)


def _links(release: Any) -> dict[str, list[str]]:
    names = {t.key: t.label for t in release.entities}
    out: dict[str, list[str]] = {
        t.key: [] for t in release.entities if t.entity_type.startswith("event.")
    }
    for link in release.relationships:
        out[link.from_key].append(names[link.to_key])
    return out


def _quake(key: str, mag: float, place: str, alert: str | None = None, **over: Any) -> Any:
    properties = {
        "mag": mag,
        "place": place,
        "alert": alert,
        "type": "earthquake",
        "time": 1_798_000_000_000,
        "url": "https://q.test",
        "tsunami": 0,
        "felt": 3,
        **over,
    }
    return {"id": key, "properties": properties, "geometry": {"coordinates": [1.0, 2.0, 3.0]}}


def test_an_earthquake_counts_by_its_size_or_by_the_harm_it_does() -> None:
    rows = [
        _quake("big", 6.0, "southern East Pacific Rise"),
        _quake("harm", 5.4, "75 km ENE of Dingxi, China", "yellow"),
        _quake("small", 5.9, "Fiji region", "green"),
        _quake("blast", 6.5, "Nevada", type="nuclear explosion"),
        _quake("us", 7.0, "10 km S of Homer, Alaska"),
    ]

    def answer(generated: int, felt: int) -> bytes:
        rows[0]["properties"]["felt"] = felt
        doc = {"metadata": {"generated": generated}, "features": rows}
        return ek.gather_usgs(lambda _url: json.dumps(doc).encode(), SPEC)

    raw = answer(1, 1)
    assert raw == answer(2, 9)
    got = ek.read_usgs(raw)
    assert _links(got) == {"big": [], "harm": ["China"], "us": ["United States"]}
    harm = next(t for t in got.entities if t.key == "harm")
    assert harm.label == "M 5.4 earthquake, 75 km ENE of Dingxi, China"
    assert harm.props["known_on"] == "2026-12-23" and "yellow" in harm.props["description"]


def _gdacs(level: str, kind: str, country: str, iso3: str, current: str = "true") -> str:
    day = "Mon, 28 Dec 2026 00:00:00 GMT"
    fields = {
        "alertlevel": level,
        "eventtype": kind,
        "eventid": "7",
        "eventname": "",
        "country": country,
        "iso3": iso3,
        "iscurrent": current,
        "fromdate": "Thu, 21 May 2026 00:00:00 GMT",
        "todate": day,
        "severity": "Medium impact",
    }
    inside = "".join(f"<gdacs:{k}>{v}</gdacs:{k}>" for k, v in fields.items())
    return f"<item>{inside}</item>"


def test_a_disaster_has_all_its_countries_and_the_days_it_lasts() -> None:
    raw = _gdacs("Orange", "DR", "Papua New Guinea, , Trinidad &amp; Tobago", "PNG", "false")
    got = ek.read_gdacs((raw + _gdacs("Green", "WF", "Chad", "TCD")).encode())
    assert _links(got) == {"DR7": ["Papua New Guinea", "Trinidad and Tobago"]}
    event = got.entities[0]
    assert event.label == "Drought, Papua New Guinea, Trinidad and Tobago"
    assert (event.props["known_on"], event.props["ended_on"]) == ("2026-05-21", "2026-12-28")
    assert dict(got.skipped) == {"event rated green": 1}


def test_a_season_without_storms_is_an_answer_and_a_broken_page_is_not() -> None:
    assert ek.read_nhc(b'{"activeStorms": []}').entities == ()
    storm = {"id": "al012027", "name": "Ana", "lastUpdate": "2027-06-03T09:00:00Z", "intensity": 60}
    (event,) = ek.read_nhc(json.dumps({"activeStorms": [storm]}).encode()).entities
    assert event.label == "Tropical storm Ana, 2027" and event.props["known_on"] == "2027-06-03"
    for reader in (ek.read_nhc, ek.read_gdacs, ek.read_bis):
        with pytest.raises(UnreadableDataset):
            reader(b"<html>moved</html>")


def _rule(number: str, title: str, abstract: str = "", action: str = "Final rule.") -> Any:
    return {
        "document_number": number,
        "title": title,
        "abstract": abstract,
        "action": action,
        "publication_date": "2026-12-15",
        "effective_on": None,
        "html_url": "https://f.test",
    }


def test_a_rule_strikes_the_goods_of_its_title_and_the_countries_it_names() -> None:
    rows = [
        _rule("1", "Controls on Quantum and Semiconductor Technologies", "Drones are not meant."),
        _rule("2", "Revisions to the Entity List", "Under China, Taiwan and the United States."),
        _rule("3", "Controls on Semiconductors; Correction"),
        _rule("4", "Controls", action="Final rule; stay."),
    ]
    got = ek.read_bis(json.dumps({"results": rows}).encode())
    assert _links(got) == {"1": ["Semiconductors", "Quantum technology"], "2": ["China", "Taiwan"]}
    assert dict(got.skipped) == {"a correction, a stay or a notice": 2}


@pytest.mark.parametrize(
    "text, codes",
    [
        ("Papua New Guinea and Guinea", ["PNG", "GIN"]),
        ("South Sudan", ["SSD"]),
        ("the Nigerian market", []),
        ("Republic of Korea; PRC", ["KOR", "CHN"]),
        ("C\u00f4te d\u2019Ivoire", ["CIV"]),
        ("The US and New Jersey", []),
        ("The UK and Tuvalu", ["GBR", "TUV"]),
    ],
)
def test_a_country_is_named_by_its_whole_name(text: str, codes: list[str]) -> None:
    assert named_in(text) == codes


def test_one_earthquake_or_storm_that_cannot_be_read_is_left_out_and_counted() -> None:
    from podcast_scraper.knowledge_data import BAD_ROW

    def quake(n: int, **more: object) -> dict[str, object]:
        row = {"id": f"q{n}", "time": 1_767_000_000_000, "place": "10 km N of Tokyo, Japan"}
        return {
            **row,
            "mag": 6.1,
            "alert": "",
            "tsunami": 0,
            "url": "https://u.test",
            "where": [1, 2],
            **more,
        }

    got = ek.read_usgs(json.dumps([quake(1), quake(2, time=None), quake(3)]).encode())
    assert {t.key for t in got.entities if t.entity_type == "event.disaster"} == {"q1", "q3"}
    assert got.skipped[BAD_ROW] == 1
    storm = {"id": "al01", "name": "Ana", "lastUpdate": "2026-08-01T00:00:00Z"}
    storms = {"activeStorms": [storm, {"id": "al02", "name": "Bo"}, {**storm, "id": "al03"}]}
    got = ek.read_nhc(json.dumps(storms).encode())
    assert {t.key for t in got.entities} == {"al01", "al03"} and got.skipped[BAD_ROW] == 1
