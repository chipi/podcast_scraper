"""The list of sources: the defaults that ship, and those that a deployment adds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from podcast_scraper import knowledge_refresh as kr, knowledge_sources as ks
from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset
from podcast_scraper.modules.security import readers as sk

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


def test_what_the_list_notes_of_each_defaults_terms() -> None:
    notes = {s.name: s.terms_note for s in ks.listed() if s.terms_note}
    assert notes["malpedia"] == "commercial use is not allowed"
    assert notes["orkl"] == (
        "whether its terms allow showing it is unclear; commercial use is unclear"
    )
    assert notes["cisa-ics"] == "commercial use is unclear" and "attack-enterprise" not in notes
    assert all(s.spec().terms_note == s.terms_note for s in ks.listed())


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
    # A key that is not set holds up that one source, when it is fetched, and no other.
    monkeypatch.delenv("OUR_TOKEN")
    found = kr.known()
    reader, spec = found["ours"]
    assert len(found) > 20 and spec.headers == {} and "OUR_TOKEN" in spec.missing
    with pytest.raises(UnreadableDataset, match="ours.*OUR_TOKEN, which is not set"):
        kr.fetched(reader, spec, lambda *_a: b"{}")


@pytest.mark.parametrize(
    "text, why",
    [
        (MINE.replace("${OUR_TOKEN}", "abc"), "a key is named as"),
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
    assert {t.label for t in reader.read(raw).entities} == {"New", "Other"}
    assert asked[0][0] == "https://t.test/api/collections/1/objects/?limit=1000"
    accept = "application/taxii+json;version=2.1"
    assert [h for _url, h in asked] == [{"K": "v", "Accept": accept}] * 2


def test_what_is_not_a_taxii_collection_is_refused() -> None:
    with pytest.raises(UnreadableDataset, match="not a TAXII 2.1 collection"):
        kr.fetched(sk.dataset_readers["taxii"], SPEC, lambda *_a: b"<html>")


def test_every_default_says_on_what_ground_it_asserts_and_what_it_covers() -> None:
    from podcast_scraper.knowledge_types import registry

    declared = set(registry().relationship_types)
    for source in ks.listed():
        assert source.authority == "curator", source.name
        assert source.asserts and set(source.asserts) <= declared, source.name
        assert source.covers and source.lacks, source.name
        spec = source.spec()
        assert spec.authority == "curator" and spec.asserts == frozenset(source.asserts)


def test_a_source_may_assert_only_declared_relationship_types(
    file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file.write_text(
        "defaults: false\nsources:\n  - name: mine\n    reader: stix\n"
        "    url: https://x.test/b.json\n    title: Mine\n    licence: L\n    credit: C\n"
        "    authority: own_records\n    asserts: [depends_on_everything]\n"
    )
    monkeypatch.setenv(ks.ENV_SOURCES, str(file))
    with pytest.raises(ks.SourceError, match="not depends_on_everything"):
        ks.datasets({"stix": sk.dataset_readers["stix"]})
