"""Events other than attacks: FDA's list of medicines that are short."""

from __future__ import annotations

import json
from typing import Any

import pytest

from podcast_scraper import event_knowledge as ek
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
    drug, short, *firms = got.things
    assert (drug.kind, drug.label) == ("product", "Lidocaine Injection")
    assert drug.props["aliases"] == ["Lidocaine", "Xylocaine"]
    assert [(f.kind, f.label) for f in firms] == [("company", "Eugia"), ("company", "Hikma")]
    assert short.props["known_on"] == "2017-02-01" and short.props["updated_on"] == "2026-12-16"
    assert short.props["description"] == (
        "1 of 2 packages cannot be had, from 2 companies. Reasons given: Demand increase."
    )
    assert [(k.type, k.to_key) for k in got.links] == [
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
    assert "aliases" not in _read(row).things[0].props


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
