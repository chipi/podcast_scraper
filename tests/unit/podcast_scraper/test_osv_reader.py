"""The reader of package ecosystems' vulnerability records (OSV), on a cut of the real records
about exploited vulnerabilities."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import knowledge_sources as ks
from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset
from podcast_scraper.modules.security import readers as sk
from tests.unit.podcast_scraper._held_to_mapping import held_to_mapping  # noqa: F401

pytestmark = pytest.mark.unit

CUT = Path(__file__).resolve().parents[2] / "fixtures" / "knowledge" / "osv_exploited_cut.json"
SPEC = DatasetSpec("osv", "osv-exploited", "OSV", "https://osv.test/bucket", "", "L", "", "C")


def test_each_vulnerability_names_its_packages_by_identifier_with_ranges_and_listed_versions() -> (
    None
):
    got = sk.read_osv(CUT.read_bytes())
    by_key = {e.key: e for e in got.entities}
    assert sum(e.entity_type == "security.weakness" for e in got.entities) == 8
    core = by_key["maven/org.apache.logging.log4j/log4j-core"]
    assert (core.natural_id, core.entity_type) == (
        "object:purl:maven/org.apache.logging.log4j/log4j-core",
        "product",
    )
    assert core.identifiers == (("purl", "pkg:maven/org.apache.logging.log4j/log4j-core"),)
    assert core.label == "org.apache.logging.log4j:log4j-core (Maven)"
    # The vulnerability is the one its number names: the same entity as CISA's list and the NVD.
    flaw = by_key["CVE-2021-44228"]
    assert flaw.natural_id == "object:cve:CVE-2021-44228"
    stated = {r.key: r.props for r in got.relationships}
    log4j = stated["CVE-2021-44228|in|maven/org.apache.logging.log4j/log4j-core"]
    assert log4j["versions"] == [
        {"from": "2.13.0", "to_excluding": "2.15.0"},
        {"from": "2.0-beta9", "to_excluding": "2.3.1"},
        {"from": "2.4", "to_excluding": "2.12.2"},
    ]
    # The versions the record lists one by one are kept: one of them is affected whatever
    # its form.
    assert "2.14.1" in log4j["listed"] and "2.15.0" not in log4j["listed"]
    spring = stated["CVE-2022-22965|in|maven/org.springframework/spring-beans"]
    assert spring["versions"] == [
        {"to_excluding": "5.2.20.RELEASE"},
        {"from": "5.3.0", "to_excluding": "5.3.18"},
    ]
    assert "5.2.19.RELEASE" in spring["listed"]
    # Brought in and never fixed: every version. Several ranges of one entry are each kept.
    assert stated["CVE-2024-37152|in|golang/github.com/argoproj/argo-cd"]["versions"] == [
        {"any": True}
    ]
    assert stated["CVE-2024-37152|in|golang/github.com/argoproj/argo-cd/v2"]["versions"] == [
        {"from": "2.9.3", "to_excluding": "2.9.17"},
        {"from": "2.10.0", "to_excluding": "2.10.12"},
        {"from": "2.11.0", "to_excluding": "2.11.3"},
    ]
    # An entry that lists versions and states no range keeps the list, and no range.
    trivy = stated["CVE-2026-33634|in|golang/github.com/aquasecurity/trivy"]
    assert trivy["versions"] == [] and len(trivy["listed"]) == 1
    # Entries of an ecosystem that is not read here (GitHub Actions) are counted, not kept.
    assert got.skipped["entry of an ecosystem that is not read"] == 2
    assert got.version == max(r["modified"] for r in json.loads(CUT.read_bytes())["records"])[:10]


def _zipped(*records: dict[str, Any]) -> bytes:
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as files:
        for record in records:
            files.writestr(f"{record['id']}.json", json.dumps(record))
    return held.getvalue()


def _record(key: str, *aliases: str, **more: Any) -> dict[str, Any]:
    package = {"ecosystem": "PyPI", "name": "Gate_Keeper", "purl": "pkg:pypi/Gate_Keeper"}
    ranges = [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.0"}]}]
    affected = [{"package": package, "ranges": ranges}]
    return {
        "id": key,
        "aliases": list(aliases),
        "modified": "2026-12-01T00:00:00Z",
        "affected": affected,
        **more,
    }


def test_only_the_records_of_exploited_vulnerabilities_are_kept_of_each_ecosystem() -> None:
    asked: list[str] = []
    listed = {"vulnerabilities": [{"cveID": "CVE-2026-0001"}, {"cveID": "CVE-2026-0002"}]}
    one = _record("GHSA-1", "CVE-2026-0001", published="2026-01-01T00:00:00Z")
    files = {
        "PyPI": _zipped(
            one,
            _record("GHSA-2", "CVE-2026-9999"),
            _record("GHSA-3", "CVE-2026-0002", withdrawn="2026-02-02T00:00:00Z"),
        ),
        "Maven": _zipped(_record("GHSA-4", upstream=["CVE-2026-0002"])),
        # A notice of a malicious package is no vulnerability: of npm's 235,000 records 226,000
        # are such notices. They are passed over unread, even one that names a listed number.
        "npm": _zipped(_record("MAL-2026-1", "CVE-2026-0001"), _record("GHSA-5", "CVE-2026-0001")),
    }

    def fetch(url: str) -> bytes:
        asked.append(url)
        if "cisa.gov" in url:
            return json.dumps(listed).encode()
        return files.get(url.split("/")[-2], _zipped())

    raw = sk.gather_osv(fetch, SPEC)
    doc = json.loads(raw)
    assert [r["id"] for r in doc["records"]] == ["GHSA-1", "GHSA-4", "GHSA-5"]
    assert "npm" in sk.OSV_ECOSYSTEMS
    assert doc["exploited"] == ["CVE-2026-0001", "CVE-2026-0002"]
    # What moves by itself, or is not read, is not kept: the same records give the same file.
    assert "published" not in doc["records"][0] and raw == sk.gather_osv(fetch, SPEC)
    assert asked[1 : 1 + len(sk.OSV_ECOSYSTEMS)] == [
        f"https://osv.test/bucket/{name}/all.zip" for name in sk.OSV_ECOSYSTEMS
    ]
    # A package's name is written the way its ecosystem compares names.
    got = sk.read_osv(raw)
    assert {e.key for e in got.entities if e.entity_type == "product"} == {"pypi/gate-keeper"}
    for wrong in (lambda _url: b"<html>", lambda _url: json.dumps(listed).encode()):
        with pytest.raises(UnreadableDataset):
            sk.gather_osv(wrong, SPEC)
    with pytest.raises(UnreadableDataset):
        sk.read_osv(b"{}")


def test_a_range_by_commits_is_left_out_and_an_entry_with_nothing_states_no_version() -> None:
    by_commit = [{"type": "GIT", "events": [{"introduced": "0"}, {"fixed": "abc123"}]}]
    last = [{"type": "SEMVER", "events": [{"introduced": "1.0.0"}, {"last_affected": "1.4.2"}]}]
    package = {"ecosystem": "Go", "name": "x/y", "purl": "pkg:golang/x/y"}
    doc = {
        "exploited": ["CVE-2026-0001"],
        "records": [
            {
                "id": "GO-1",
                "aliases": ["CVE-2026-0001"],
                "modified": "2026-12-01T00:00:00Z",
                "affected": [
                    {
                        "package": {**package, "name": "x/a", "purl": "pkg:golang/x/a"},
                        "ranges": by_commit,
                    },
                    {
                        "package": {**package, "name": "x/b", "purl": "pkg:golang/x/b"},
                        "ranges": last,
                    },
                ],
            }
        ],
    }
    stated = {r.key: r.props for r in sk.read_osv(json.dumps(doc).encode()).relationships}
    # Commits say nothing of a released version: the package is named, and no version stated.
    assert stated["CVE-2026-0001|in|golang/x/a"] == {"versions": [{"unstated": True}]}
    assert stated["CVE-2026-0001|in|golang/x/b"] == {"versions": [{"from": "1.0.0", "to": "1.4.2"}]}


def test_the_source_is_listed_with_what_its_publisher_says_of_licences() -> None:
    (source,) = [s for s in ks.listed() if s.name == "osv-exploited"]
    assert source.reader == "osv" and source.authority == "curator"
    assert source.asserts == ["security.weakness_in"]
    assert source.url == "https://storage.googleapis.com/osv-vulnerabilities"
    assert "CC-BY" in source.licence and "by database" in source.licence


@pytest.mark.parametrize(
    "events, ranges",
    [
        # Brought in twice before a fix: the first is where it began.
        (
            [{"introduced": "1.0"}, {"introduced": "2.0"}, {"fixed": "3.0"}],
            [{"from": "1.0", "to_excluding": "3.0"}],
        ),
        # A limit ends a range as a fix does: it is not "every version".
        ([{"introduced": "0"}, {"limit": "2.0"}], [{"to_excluding": "2.0"}]),
        # An end with no beginning: what it began with is not stated, and is not made up.
        ([{"fixed": "3.0"}], [{"unstated": True}]),
        (
            [{"introduced": "1.0"}, {"fixed": "2.0"}, {"introduced": "3.0"}],
            [{"from": "1.0", "to_excluding": "2.0"}, {"from": "3.0"}],
        ),
    ],
)
def test_a_sequence_of_events_is_read_as_it_is_written(events: Any, ranges: Any) -> None:
    assert sk._osv_ranges({"ranges": [{"type": "ECOSYSTEM", "events": events}]}) == ranges


def test_only_the_ecosystems_that_are_read_give_packages() -> None:
    # A record of several ecosystems: an entry of one that is not read whole here would make
    # its packages look watched, for the few of them such a record happens to name.
    def entry(ecosystem: str, purl: str) -> dict[str, Any]:
        package = {"ecosystem": ecosystem, "name": purl.rpartition("/")[2], "purl": purl}
        return {"package": package, "versions": ["1.0"]}

    affected = [
        entry("SwiftURL", "pkg:swift/gate"),
        entry("PyPI", "pkg:pypi/gate"),
        entry("Maven:central", "pkg:maven/a/gate"),
    ]
    record = {
        "id": "GHSA-1",
        "aliases": ["CVE-2026-0001"],
        "modified": "2026-12-01T00:00:00Z",
        "affected": affected,
    }
    got = sk.read_osv(json.dumps({"exploited": ["CVE-2026-0001"], "records": [record]}).encode())
    assert {e.key for e in got.entities if e.entity_type == "product"} == {
        "pypi/gate",
        "maven/a/gate",
    }
    assert got.skipped["entry of an ecosystem that is not read"] == 1


@pytest.mark.parametrize(
    "purl, package, version",
    [
        (
            "pkg:golang/github.com/argoproj/argo-cd@v2.9.17#v2",
            "pkg:golang/github.com/argoproj/argo-cd/v2",
            "2.9.17",
        ),
        (
            "pkg:golang/github.com/argoproj/argo-cd/v2@v2.9.17",
            "pkg:golang/github.com/argoproj/argo-cd/v2",
            "2.9.17",
        ),
        (
            "pkg:golang/github.com/argoproj/argo-cd@v1.8.7",
            "pkg:golang/github.com/argoproj/argo-cd",
            "1.8.7",
        ),
        # A subpath that is no major version, and one of another ecosystem, name no other package.
        ("pkg:golang/github.com/x/y@v1.0.0#cmd/tool", "pkg:golang/github.com/x/y", "1.0.0"),
        ("pkg:npm/gate@1.0#v2", "pkg:npm/gate", "1.0"),
        ("pkg:golang/x/y@v8-something", "pkg:golang/x/y", "8-something"),
    ],
)
def test_a_go_module_of_a_later_major_version_is_another_package(
    purl: str, package: str, version: str
) -> None:
    from podcast_scraper import purl_names

    assert (purl_names.package(purl), purl_names.version(purl)) == (package, version)
