"""The reader of the NVD's records of exploited vulnerabilities, on a cut of the real records."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import knowledge_sources as ks
from podcast_scraper.knowledge_data import DatasetSpec, UnreadableDataset
from podcast_scraper.modules.security import readers as sk
from tests.unit.podcast_scraper._held_to_mapping import held_to_mapping  # noqa: F401

pytestmark = pytest.mark.unit

CUT = Path(__file__).resolve().parents[2] / "fixtures" / "knowledge" / "nvd_exploited_cut.json"


def test_each_vulnerability_names_its_products_by_identifier_with_the_affected_versions() -> None:
    got = sk.read_nvd(CUT.read_bytes())
    assert (got.version, dict(got.skipped)) == ("2026-12-31", {})
    by_key = {e.key: e for e in got.entities}
    assert sum(e.entity_type == "security.weakness" for e in got.entities) == 34
    assert {e.props["vendor"] for e in got.entities if e.entity_type == "product"} >= {
        "apache",
        "citrix",
        "redis",
        "jenkins",
    }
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


_FIELD_END = re.compile(r"(?<!\\):")
_BOUNDS = {
    "versionStartIncluding": "from",
    "versionStartExcluding": "from_excluding",
    "versionEndIncluding": "to",
    "versionEndExcluding": "to_excluding",
}


def _plain(text: str) -> str:
    return text.replace("\\", "").replace("_", " ")


def _name(vendor: str, product: str) -> str:
    made = " ".join(w.capitalize() for w in _plain(product).split())
    maker = " ".join(w.capitalize() for w in _plain(vendor).split())
    return made if maker.lower() in made.lower() else f"{maker} {made}"


def _stated_by_the_records(raw: bytes) -> dict[str, set[str]]:
    """What each record states of each product, read here a second time and another way: every
    vulnerable match with its own bounds or version, update, edition, language and the products
    it is named only together with. The reader's answer is held against this, whole."""
    out: dict[str, set[str]] = {}
    for row in json.loads(raw)["vulnerabilities"]:
        for conf in row["cve"]["configurations"]:
            nodes = [node["cpeMatch"] for node in conf["nodes"]]
            together = (conf.get("operator") or "") == "AND"
            for at, node in enumerate(nodes):
                # "AND": what is in one node, together with what is in the others.
                rest = [m for n, other in enumerate(nodes) if n != at for m in other]
                others = [_FIELD_END.split(m["criteria"]) for m in rest] if together else []
                beside = sorted({_name(f[3], f[4]) for f in others})
                for m in (m for m in node if m["vulnerable"]):
                    _one_match(out, row["cve"]["id"], m, beside)
    return out


def _one_match(out: dict[str, set[str]], cve: str, m: dict[str, Any], beside: list[str]) -> None:
    f = _FIELD_END.split(m["criteria"])
    # A bound is written with the same escapes as a name's fields.
    said: dict[str, Any] = {
        ours: m[theirs].replace("\\", "") for theirs, ours in _BOUNDS.items() if theirs in m
    }
    if not said:
        word = {"*": "any", "-": "unstated"}.get(f[5])
        said = {word: True} if word else {"exact": f[5].replace("\\", "")}
    if f[6] not in ("*", "-"):
        said["update"] = _plain(f[6])
    only_for = [_plain(f[i]) for i in (7, 8, 9, 10, 11, 12) if f[i] not in ("*", "-")]
    if only_for:
        said["only_for"] = ", ".join(only_for)
    if beside:
        said["only_with"] = beside
    out.setdefault(f"{cve}|in|{f[2]}:{f[3]}:{f[4]}", set()).add(json.dumps(said, sort_keys=True))


def test_every_vulnerable_match_of_a_record_is_one_range_of_the_reading_as_it_was_stated() -> None:
    """Nothing of a record is merged away, left out, or moved from one range to another."""
    raw = CUT.read_bytes()
    expected = _stated_by_the_records(raw)
    got = {}
    for stated in sk.read_nvd(raw).relationships:
        assert not stated.props.get("truncated")
        names = stated.props.get("only_with") or []
        got[stated.key] = {
            json.dumps(
                {
                    **{k: v for k, v in one.items() if k != "with"},
                    **({"only_with": names[one["with"]]} if "with" in one else {}),
                },
                sort_keys=True,
            )
            for one in stated.props["versions"]
        }
    assert got == expected
    # The six records kept for their form, each by what it must not lose.
    said = {k: [json.loads(one) for one in sorted(v)] for k, v in got.items()}
    on_two = ["Canonical Ubuntu Linux", "Debian Linux"]
    assert said["CVE-2022-0543|in|a:redis:redis"] == [{"only_with": on_two, "unstated": True}]
    mixed = said["CVE-2018-0172|in|o:cisco:ios"]
    assert {"unstated": True} in mixed and any("only_with" in one for one in mixed)
    assert {"unstated": True, "update": "sp2"} in said["CVE-2004-0210|in|o:microsoft:windows_2000"]
    # Two products that are both vulnerable, and only together: each names the other.
    (windows,) = said["CVE-2009-1537|in|o:microsoft:windows_2000"]
    assert (windows["any"], windows["update"], windows["only_with"]) == (
        True,
        "sp4",
        ["Microsoft Directx"],
    )
    assert all(
        "Microsoft Windows 2000" in one["only_with"]
        for one in said["CVE-2009-1537|in|a:microsoft:directx"]
    )
    assert "CVE-2019-1003030|in|a:jenkins:pipeline\\:_groovy" in said
    assert {"exact": "sp3", "only_for": "ja"} in said[
        "CVE-2014-4077|in|a:microsoft:office_2007_ime"
    ]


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


def _beside(count: int, tag: str = "") -> list[dict[str, Any]]:
    """``count`` other products a product is named together with, none of them vulnerable."""
    return [
        {"vulnerable": False, "criteria": f"cpe:2.3:h:acme:box{tag}_{n:02}:*:*:*:*:*:*:*:*"}
        for n in range(count)
    ]


def test_more_names_than_are_kept_are_counted_and_not_dropped_in_silence() -> None:
    gate = {"vulnerable": True, "criteria": "cpe:2.3:o:acme:gate_os:*:*:*:*:*:*:*:*"}
    got = sk.read_nvd(_answer(_together("CVE-2026-0001", [gate], _beside(20))))
    (names,) = got.relationships[0].props["only_with"]
    # Whoever runs the thirteenth must not read that the list is whole.
    assert len(names) == sk.MAX_ONLY_WITH + 1 and names[-1] == "and 8 more"
    assert got.skipped["names a product is stated together with, beyond 12"] == 8


def test_a_statement_whose_conditions_alone_are_too_large_is_still_there() -> None:
    # Sixty configurations, each naming the product together with twelve others: no range is
    # left to cut, and the statement must not be lost to the store's limit.
    gate = {"vulnerable": True, "criteria": "cpe:2.3:o:acme:gate_os:*:*:*:*:*:*:*:*"}
    record = _together("CVE-2026-0001", [gate], _beside(12, "a" * 30))
    for n in range(1, 60):
        more = _together("x", [gate], _beside(12, f"{n:02}" + "b" * 30))
        record["cve"]["configurations"] += more["cve"]["configurations"]
    got = sk.read_nvd(_answer(record))
    (one,) = got.relationships
    assert len(json.dumps(one.props)) <= sk.MAX_STATED_BYTES
    assert one.props["truncated"] is True
    # What is kept still points at names that are kept.
    names = one.props.get("only_with") or []
    assert all(r["with"] < len(names) for r in one.props["versions"] if "with" in r)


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
