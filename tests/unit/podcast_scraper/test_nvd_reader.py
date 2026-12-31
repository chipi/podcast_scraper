"""The reader of the NVD's records of exploited vulnerabilities, on a cut of the real records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import knowledge_sources as ks, security_knowledge as sk
from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset

pytestmark = pytest.mark.unit

CUT = Path(__file__).resolve().parents[2] / "fixtures" / "knowledge" / "nvd_exploited_cut.json"


def test_each_vulnerability_names_its_products_by_identifier_with_the_affected_versions() -> None:
    got = sk.read_nvd(CUT.read_bytes())
    assert (got.version, dict(got.skipped)) == ("2026-12-31", {})
    by_key = {e.key: e for e in got.entities}
    assert sum(e.entity_type == "security.weakness" for e in got.entities) == 28
    assert sum(e.entity_type == "product" for e in got.entities) == 8
    broker = by_key["a:apache:activemq"]
    assert (broker.natural_id, broker.label) == ("object:cpe:a:apache:activemq", "Apache Activemq")
    assert broker.identifiers == (("cpe", "cpe:2.3:a:apache:activemq"),)
    assert broker.props == {"vendor": "apache", "product": "activemq", "part": "application"}
    # The vulnerability is the one its number names: the same entity as CISA's list states.
    flaw = by_key["CVE-2023-46604"]
    assert flaw.natural_id == "object:cve:CVE-2023-46604" and flaw.identifiers == (
        ("cve", "CVE-2023-46604"),
    )
    assert flaw.props["listed_on"] == "2023-11-02" and flaw.props["action"]
    stated = {r.key: r for r in got.relationships}
    one = stated["CVE-2023-46604|in|a:apache:activemq"]
    assert (one.type, one.from_key, one.to_key) == (
        "security.weakness_in",
        "CVE-2023-46604",
        "a:apache:activemq",
    )
    assert one.props["versions"] == [
        {"to_excluding": "5.15.16"},
        {"from": "5.16.0", "to_excluding": "5.16.7"},
        {"from": "5.17.0", "to_excluding": "5.17.6"},
        {"from": "5.18.0", "to_excluding": "5.18.3"},
    ]
    # An exact version, and a version in a form of its own, are kept as the record writes them.
    exact = stated["CVE-2020-10148|in|a:solarwinds:orion_platform"].props["versions"]
    # The record names updates of two of its versions: they are not the versions themselves.
    assert exact == [
        {"exact": "2019.4", "update": "hotfix5"},
        {"exact": "2020.2"},
        {"exact": "2020.2.1", "update": "hotfix1"},
    ]
    odd = stated["CVE-2022-27518|in|o:citrix:application_delivery_controller_firmware"]
    assert {"from": "13.0", "to_excluding": "13.0-58.32"} in odd.props["versions"]


def _record(cve: str, *matches: dict[str, Any]) -> dict[str, Any]:
    return {"cve": {"id": cve, "configurations": [{"nodes": [{"cpeMatch": list(matches)}]}]}}


def _answer(*records: dict[str, Any], total: int = 0) -> bytes:
    doc = {"timestamp": "2026-12-31T10:00:00.000", "totalResults": total or len(records)}
    return json.dumps({**doc, "vulnerabilities": list(records)}).encode()


def test_every_version_a_product_that_is_not_vulnerable_and_too_many_ranges() -> None:
    every = {"vulnerable": True, "criteria": "cpe:2.3:a:acme:gate:*:*:*:*:*:*:*:*"}
    beside = {"vulnerable": False, "criteria": "cpe:2.3:o:acme:os:*:*:*:*:*:*:*:*"}
    many = [
        {"vulnerable": True, "criteria": f"cpe:2.3:a:acme:tool:1.{n}:*:*:*:*:*:*:*"}
        for n in range(sk.MAX_RANGES + 5)
    ]
    got = sk.read_nvd(
        _answer(_record("CVE-2026-0001", every, beside), _record("CVE-2026-0002", *many))
    )
    stated = {r.key: r.props for r in got.relationships}
    assert stated["CVE-2026-0001|in|a:acme:gate"] == {"versions": [{"any": True}]}
    assert "o:acme:os" not in {e.key for e in got.entities}
    assert len(stated["CVE-2026-0002|in|a:acme:tool"]["versions"]) == sk.MAX_RANGES
    # A statement that was cut says so, for whoever holds a version against it.
    assert stated["CVE-2026-0002|in|a:acme:tool"]["truncated"] is True
    assert "truncated" not in stated["CVE-2026-0001|in|a:acme:gate"]
    assert got.skipped[f"version ranges beyond {sk.MAX_RANGES} for one product"] == 5
    # A record that names no product is still a vulnerability, and is counted.
    bare = sk.read_nvd(_answer({"cve": {"id": "CVE-2026-0003"}}))
    assert [e.key for e in bare.entities] == ["CVE-2026-0003"]
    assert bare.skipped["record that names no product"] == 1
    for raw in (b"<html>", b"{}", _answer()):
        with pytest.raises(UnreadableDataset):
            sk.read_nvd(raw)


def _together(cve: str, *nodes: list[dict[str, Any]]) -> dict[str, Any]:
    """A record whose products are affected only together: the NVD's "AND" of its nodes."""
    held = [{"operator": "OR", "cpeMatch": node} for node in nodes]
    return {"cve": {"id": cve, "configurations": [{"operator": "AND", "nodes": held}]}}


def test_a_version_that_is_not_stated_is_not_every_version_and_a_condition_is_kept() -> None:
    # The NVD's own record for CVE-2022-0543: Redis with "-" for its version (none stated),
    # together with the systems whose package has the fault.
    redis = {"vulnerable": True, "criteria": "cpe:2.3:a:redis:redis:-:*:*:*:*:*:*:*"}
    systems = [
        {"vulnerable": False, "criteria": f"cpe:2.3:o:{vendor}:{product}:{v}:*:*:*:*:*:*:*"}
        for vendor, product, v in (
            ("debian", "debian_linux", "10.0"),
            ("canonical", "ubuntu_linux", "20.04"),
            ("debian", "debian_linux", "11.0"),
        )
    ]
    got = sk.read_nvd(_answer(_together("CVE-2022-0543", [redis], systems)))
    (one,) = got.relationships
    # What it is named together with is kept once, and the range points at it.
    on_two = ["Canonical Ubuntu Linux", "Debian Linux"]
    assert one.props == {"versions": [{"unstated": True, "with": 0}], "only_with": [on_two]}
    # The systems are a condition of the statement, not products that have the fault.
    assert {e.key for e in got.entities} == {"CVE-2022-0543", "a:redis:redis"}

    # Stated once with a condition and once without: both are kept, each as it was stated.
    free = _record("CVE-2026-0001", redis)["cve"]["configurations"][0]
    both = _together("CVE-2026-0001", [redis], systems)
    both["cve"]["configurations"].append(free)
    (one,) = sk.read_nvd(_answer(both)).relationships
    assert one.props == {
        "versions": [{"unstated": True, "with": 0}, {"unstated": True}],
        "only_with": [on_two],
    }

    # "-" beside a stated range: the record states both, and both are kept.
    ranged = {"vulnerable": True, "criteria": "cpe:2.3:a:redis:redis:*:*:*:*:*:*:*:*"}
    ranged["versionEndExcluding"] = "6.2.7"
    (one,) = sk.read_nvd(_answer(_record("CVE-2026-0002", redis, ranged))).relationships
    assert one.props == {"versions": [{"unstated": True}, {"to_excluding": "6.2.7"}]}


def test_what_a_record_states_beside_the_version_stays_with_it() -> None:
    def match(rest: str, **bounds: str) -> dict[str, Any]:
        return {"vulnerable": True, "criteria": f"cpe:2.3:a:acme:{rest}", **bounds}

    windows = [{"vulnerable": False, "criteria": "cpe:2.3:o:microsoft:windows:*:*:*:*:*:*:*:*"}]
    # Every version on one system, and before 2.0 anywhere: the condition is not spread.
    mixed = _together("CVE-2026-0001", [match("gate:*:*:*:*:*:*:*:*")], windows)
    alone = [{"cpeMatch": [match("gate:*:*:*:*:*:*:*:*", versionEndExcluding="2.0")]}]
    mixed["cve"]["configurations"] += [{"nodes": alone}]
    got = sk.read_nvd(
        _answer(
            mixed,
            # An update of a version, an update that is none ("-"), and an edition.
            _record(
                "CVE-2026-0002",
                match("orion:2019.4:hotfix5:*:*:*:*:*:*"),
                match("orion:2020.2:-:*:*:*:*:*:*"),
                match("tool:*:*:*:*:enterprise:*:*:*", versionEndExcluding="9.0"),
                match("plug:*:*:*:*:*:wordpress:*:*", versionEndIncluding="1.4"),
                # A colon that is part of a name is not a field's end.
                match(r"a\:b:1.0:*:*:*:*:*:*:*"),
            ),
        )
    )
    stated = {r.key: r.props["versions"] for r in got.relationships}
    assert stated["CVE-2026-0001|in|a:acme:gate"] == [
        {"any": True, "with": 0},
        {"to_excluding": "2.0"},
    ]
    assert stated["CVE-2026-0002|in|a:acme:orion"] == [
        {"exact": "2019.4", "update": "hotfix5"},
        {"exact": "2020.2"},
    ]
    assert stated["CVE-2026-0002|in|a:acme:tool"] == [
        {"to_excluding": "9.0", "only_for": "enterprise"}
    ]
    assert stated["CVE-2026-0002|in|a:acme:plug"] == [{"to": "1.4", "only_for": "wordpress"}]
    assert stated[r"CVE-2026-0002|in|a:acme:a\:b"] == [{"exact": "1.0"}]


def test_a_statement_too_large_to_store_is_cut_and_says_so_and_is_never_dropped() -> None:
    # Long version texts: few enough ranges to pass the count, too many bytes to be stored.
    long = [
        {
            "vulnerable": True,
            "criteria": "cpe:2.3:o:acme:os:*:*:*:*:*:*:*:*",
            "versionStartIncluding": f"{n}.0-build-{'x' * 40}",
            "versionEndExcluding": f"{n}.9-build-{'x' * 40}",
        }
        for n in range(300)
    ]
    windows = [{"vulnerable": False, "criteria": "cpe:2.3:o:microsoft:windows:*:*:*:*:*:*:*:*"}]
    got = sk.read_nvd(_answer(_together("CVE-2026-0009", long, windows)))
    (one,) = got.relationships
    assert one.props["truncated"] is True and 0 < len(one.props["versions"]) < 300
    assert len(json.dumps(one.props)) <= sk.MAX_STATED_BYTES
    cut = 300 - len(one.props["versions"])
    assert got.skipped["version ranges cut to fit one statement"] == cut
    # The names it is stated together with are kept once, however many ranges point at them.
    assert one.props["only_with"] == [["Microsoft Windows"]]
    assert {r["with"] for r in one.props["versions"]} == {0}


def test_the_answer_is_asked_for_page_by_page_until_it_is_whole() -> None:
    asked: list[str] = []
    pages = {
        "": _answer(_record("CVE-2026-0001"), _record("CVE-2026-0002"), total=3),
        "&startIndex=2": _answer(_record("CVE-2026-0003"), total=3),
    }

    def ask(url: str) -> bytes:
        asked.append(url)
        return pages[url.removeprefix("https://nvd.test/cves?hasKev")]

    spec = DatasetSpec("nist", "nvd", "NVD", "https://nvd.test/cves?hasKev", "", "L", "", "C")
    whole = json.loads(sk.gather_nvd(ask, spec))
    assert [r["cve"]["id"] for r in whole["vulnerabilities"]] == [
        f"CVE-2026-000{n}" for n in (1, 2, 3)
    ]
    assert asked == ["https://nvd.test/cves?hasKev", "https://nvd.test/cves?hasKev&startIndex=2"]
    with pytest.raises(UnreadableDataset):
        sk.gather_nvd(lambda _url: b"<html>", spec)


def test_the_source_is_listed_with_the_notice_the_nvd_asks_for() -> None:
    (source,) = [s for s in ks.listed() if s.name == "nvd-exploited"]
    assert source.reader == "nvd" and source.authority == "curator"
    assert source.asserts == ["security.weakness_in"]
    assert (
        source.credit
        == "This product uses the NVD API but is not endorsed or certified by the NVD."
    )
    assert "hasKev" in source.url
