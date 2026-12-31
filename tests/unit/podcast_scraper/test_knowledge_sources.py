"""The list of sources: the defaults that ship, and those that a deployment adds (RFC-148)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from podcast_scraper import (
    knowledge_refresh as kr,
    knowledge_sources as ks,
    security_knowledge as sk,
)
from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset

pytestmark = pytest.mark.unit

MINE = """
sources:
  - name: ours
    reader: stix
    url: https://intel.example.org/bundle.json
    title: Ours
    licence: Internal
    credit: Us
    headers: {Authorization: "Bearer ${OUR_TOKEN}"}
"""


@pytest.fixture
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "sources.yaml"
    monkeypatch.setenv(ks.ENV_SOURCES, str(path))
    monkeypatch.setenv("OUR_TOKEN", "s3cret")
    return path


def test_every_default_says_what_it_is_for_and_what_its_publisher_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ks.ENV_SOURCES, raising=False)
    defaults = ks.listed()
    assert len(defaults) >= 8 and set(kr.known()) >= {s.name for s in defaults}
    for source in defaults:
        assert source.about and source.terms, source.name
        assert source.terms.says or source.terms.show == "unclear", source.name
        assert source.provider != "local" and not source.headers, source.name


def test_which_defaults_one_agreement_to_all_does_not_cover() -> None:
    held = {s.name: s.reserve for s in ks.listed() if s.reserve}
    assert held == {
        "malpedia": "its terms do not allow commercial use",
        "orkl": "whether its terms allow showing it is unclear",
        "us-export-rules": "whether its terms allow showing it is unclear",
        "gdacs": "whether its terms allow showing it is unclear",
    }
    assert all(s.spec().reserve == s.reserve for s in ks.listed())


def test_a_deployment_adds_its_own_and_does_without_some(file: Path) -> None:
    file.write_text("without: [capec]\n" + MINE)
    names = [s.name for s in ks.listed()]
    assert "capec" not in names and names[0] == "attack-enterprise" and names[-1] == "ours"
    _reader, spec = kr.known()["ours"]
    assert (spec.provider, spec.dataset_id, spec.show) == ("local", "ours", False)
    file.write_text("defaults: false\n" + MINE)
    assert [s.name for s in ks.listed()] == ["ours"]


def test_a_key_is_read_from_the_environment_and_told_to_nobody(
    file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file.write_text(MINE)
    _reader, spec = kr.known()["ours"]
    assert spec.headers == {"Authorization": "Bearer s3cret"}
    assert "s3cret" not in repr(spec) and "Authorization" not in json.dumps(ks.describe())
    monkeypatch.delenv("OUR_TOKEN")
    with pytest.raises(ks.SourceError, match="ours.*OUR_TOKEN"):
        kr.known()


@pytest.mark.parametrize(
    "text, why",
    [
        (MINE.replace("${OUR_TOKEN}", "abc"), "a key stands in the file"),
        (MINE.replace("reader: stix", "reader: magic"), "no reader 'magic'"),
        (MINE.replace("reader: stix", "reader: stix\n    keep_days: 9"), "keeps: true"),
        (MINE.replace("https://", "file:///"), "url"),
        (MINE.replace("name: ours", "name: capec"), "named twice"),
        ("without: [nothing]\n", "no default source is named nothing"),
        (MINE.replace("licence: Internal", "licence: ''"), "licence"),
        ("- a\n", "sources.yaml"),
    ],
)
def test_what_a_list_is_refused_for(file: Path, text: str, why: str) -> None:
    file.write_text(text)
    with pytest.raises(ks.SourceError, match=why):
        kr.known()


SPEC = DatasetSpec(
    "local", "t", "T", "https://t.test/api/collections/1/", "", "L", "", "C", headers={"K": "v"}
)


def _object(number: str, name: str, modified: str) -> dict[str, Any]:
    created = "2026-01-01T00:00:00.000Z"
    return {
        "type": "malware",
        "spec_version": "2.1",
        "id": f"malware--00000000-0000-4000-8000-00000000000{number}",
        "created": created,
        "modified": modified,
        "name": name,
        "is_family": True,
    }


def test_a_taxii_collection_is_read_to_its_end_with_the_latest_of_each_object() -> None:
    old, new = (_object("1", n, f"2026-0{m}-01T00:00:00.000Z") for n, m in (("Old", 2), ("New", 3)))
    other = _object("2", "Other", "2026-02-01T00:00:00.000Z")
    pages = {
        "": {"more": True, "next": "a b", "objects": [new]},
        "a%20b": {"objects": [old, other]},
    }
    asked: list[tuple[str, Optional[dict[str, str]]]] = []

    def fetching(url: str, headers: Optional[dict[str, str]] = None) -> bytes:
        asked.append((url, headers))
        return json.dumps(pages[url.partition("&next=")[2]]).encode()

    reader, _ = kr.known()["example-apt1"]
    taxii = sk.dataset_readers["taxii"]
    raw = kr.fetched(taxii, SPEC, fetching)
    assert {t.label for t in reader.read(raw).things} == {"New", "Other"}
    assert asked[0][0] == "https://t.test/api/collections/1/objects/?limit=1000"
    accept = "application/taxii+json;version=2.1"
    assert [h for _url, h in asked] == [{"K": "v", "Accept": accept}] * 2


def test_what_is_not_a_taxii_collection_is_refused() -> None:
    with pytest.raises(UnreadableDataset, match="not a TAXII 2.1 collection"):
        kr.fetched(sk.dataset_readers["taxii"], SPEC, lambda *_a: b"<html>")
