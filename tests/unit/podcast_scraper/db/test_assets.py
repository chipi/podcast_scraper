"""The asset inventory held against catalogues: two example inventories with the findings that
follow from the publisher's own records, written down before the first run. On the test
database; the catalogue is a cut of the NVD's real records. Every test rolls back."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Connection

from podcast_scraper.assets import findings as af, store
from podcast_scraper.assets.tables import statuses
from podcast_scraper.db import rw_engine
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.modules.security import readers as sk
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_knowledge import _load, _show, SPEC

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[4]
CUT = ROOT / "tests" / "fixtures" / "knowledge" / "nvd_exploited_cut.json"
SMALL = ROOT / "config" / "examples" / "asset-inventory" / "small-company.csv"
BIG = ROOT / "config" / "examples" / "asset-inventory" / "big-company.cdx.json"
NVD = replace(SPEC, provider="nist", dataset_id="nvd-exploited", title="NVD")
WINRAR = "object:cpe:a:rarlab:winrar"


@pytest.fixture(autouse=True)
def _database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    monkeypatch.setenv("PODCAST_DATABASE_URL", found)


@pytest.fixture
def corpus(url: str) -> Iterator[Connection]:  # noqa: F811
    """The cut of the NVD's records, loaded and shown."""
    engine = create_engine(normalize_url(url))
    with engine.connect() as conn:
        _load(conn, sk.read_nvd(CUT.read_bytes()), spec=NVD)
        _show(conn, spec=NVD)
        yield conn
        conn.rollback()
    engine.dispose()


@pytest.fixture
def app() -> Iterator[Connection]:
    with rw_engine().connect() as conn:
        yield conn
        conn.rollback()


def _held(found: dict[str, Any], name: str, version: str = "") -> dict[str, list[str]]:
    """The findings of one asset: what each is about, with the fixed versions it names."""
    return {
        f["subject"]["number"]: f["fixed_in"]
        for f in found["findings"]
        if (f["asset"]["name"], f["asset"]["version"]) == (name, version)
    }


def test_the_small_company_gets_the_findings_its_versions_call_for(
    app: Connection, corpus: Connection
) -> None:
    rows = store.read_file(SMALL.read_text(encoding="utf-8"))
    assert store.add_all(app, rows, by="ann") == {"read": 12, "added": 12, "there_already": 0}
    assert store.add_all(app, rows, by="ann") == {"read": 12, "added": 0, "there_already": 12}
    found = af.findings(app, corpus)
    assert Counter(f["level"] for f in found["findings"]) == {
        "affected_by_version": 8,
        "version_unknown": 11,
        "check_by_hand": 6,
    }
    assert (found["open"], found["not_affected_by_version"]) == (25, 5)
    # Inside a stated range, with the first version that is not.
    assert _held(found, "Apache ActiveMQ", "5.15.3") == {
        "CVE-2026-34197": ["5.19.4"],
        "CVE-2023-46604": ["5.15.16"],
    }
    assert _held(found, "Apache Log4j", "2.14.1") == {
        "CVE-2021-44228": ["2.15.0"],
        "CVE-2021-45046": ["2.16.0"],
    }
    assert _held(found, "WinRAR", "6.22") == {
        "CVE-2025-6218": ["7.12"],
        "CVE-2025-8088": ["7.13"],
        "CVE-2023-38831": ["6.23"],
    }
    # The same product in a fixed version, and the fixed version itself: nothing.
    assert _held(found, "Apache Log4j", "2.17.1") == {} and _held(found, "7-Zip", "24.09") == {}
    # A range that ends with an included version names no fixed one.
    assert _held(found, "nginx", "1.24.0") == {"CVE-2023-44487": []}
    # The record names "2020.2.1 hotfix1": the version alone does not say which update is run.
    (orion,) = [f for f in found["findings"] if f["asset"]["name"] == "SolarWinds Orion Platform"]
    assert (orion["level"], orion["subject"]["number"]) == ("check_by_hand", "CVE-2020-10148")
    assert orion["stated_versions"][0] == {"exact": "2020.2.1", "update": "hotfix1"}
    # No version written down: every vulnerability of the product, marked as such.
    unknown = [f for f in found["findings"] if f["asset"]["name"] == "Roundcube Webmail"]
    assert len(unknown) == 11 and {f["level"] for f in unknown} == {"version_unknown"}
    # A version in a form of its own is not ordered by a guess.
    by_hand = [f for f in found["findings"] if f["asset"]["name"] == "Citrix ADC"]
    assert len(by_hand) == 5 and {f["level"] for f in by_hand} == {"check_by_hand"}
    assert {a["name"]: a["not_watched"] for a in found["assets"] if a["not_watched"]} == {
        "PostgreSQL": af._NOT_LISTED,
        "Ledger (written in-house)": af._NO_IDENTIFIER,
        "WinRAR": af._NO_IDENTIFIER,
    }


def test_a_finding_says_what_it_rests_on_step_by_step(app: Connection, corpus: Connection) -> None:
    store.add(
        app, {"name": "Broker", "version": "5.15.3", "cpe": "cpe:2.3:a:apache:activemq"}, by="ann"
    )
    found = af.findings(app, corpus)
    (one,) = [f for f in found["findings"] if f["subject"]["number"] == "CVE-2023-46604"]
    assert one["matched"] == {
        "id": "object:cpe:a:apache:activemq",
        "label": "Apache Activemq",
        "how": "identifier",
    }
    assert (one["subject"]["known_on"], one["subject"]["known_as"]) == ("2023-11-02", "listed on")
    assert one["subject"]["action"] and one["level"] == "affected_by_version"
    mine, stated = one["path"]
    assert (mine["from"], mine["relationship"], mine["to"]) == (
        "Broker 5.15.3",
        "is matched to",
        "Apache Activemq",
    )
    assert mine["sources"] == [
        {
            "dataset": "Your inventory",
            "version": "by its identifier, cpe:2.3:a:apache:activemq",
            "released_at": None,
        }
    ]
    assert (stated["relationship"], stated["to"]) == ("is a weakness in", "Apache Activemq")
    assert [(s["dataset"], s["version"]) for s in stated["sources"]] == [("NVD", "2026-12-31")]
    assert one["stated_versions"][0] == {"to_excluding": "5.15.16"} and one["more_versions"] == 0


def test_a_person_picks_the_entry_for_an_asset_that_carries_no_identifier(
    app: Connection, corpus: Connection
) -> None:
    asset = store.add(app, {"name": "WinRAR", "version": "5.50"}, by="ann")
    assert af.findings(app, corpus)["findings"] == []
    assert store.match(app, asset, WINRAR, by="bob") is True
    found = af.findings(app, corpus)
    assert _held(found, "WinRAR", "5.50") == {
        "CVE-2025-6218": ["7.12"],
        "CVE-2025-8088": ["7.13"],
        "CVE-2023-38831": ["6.23"],
        # Its range ends with an included version: inside, and no fixed version is named.
        "CVE-2018-20250": [],
    }
    first = found["findings"][0]
    assert first["matched"]["how"] == "picked"
    assert first["path"][0]["sources"][0]["version"] == "picked by bob"
    # Withdrawn, it is not watched again; an asset that is not there cannot be matched.
    assert store.match(app, asset, None, by="bob") is True
    assert af.findings(app, corpus)["assets"][0]["not_watched"] == af._NO_IDENTIFIER
    assert store.match(app, asset + 999, WINRAR, by="bob") is False


def test_a_persons_answer_stays_with_the_finding_until_it_is_taken_back(
    app: Connection, corpus: Connection
) -> None:
    asset = store.add(
        app, {"name": "nginx", "version": "1.24.0", "cpe": "cpe:2.3:a:f5:nginx"}, by="ann"
    )
    (one,) = af.findings(app, corpus)["findings"]
    subject = one["subject"]["id"]
    assert one["status"] is None and af.findings(app, corpus)["open"] == 1
    with pytest.raises(store.Refused, match="says why"):
        store.answer(app, asset, subject, "not_affected", by="ann")
    with pytest.raises(store.Refused, match="a status is one of"):
        store.answer(app, asset, subject, "ignored", by="ann")
    why = "vulnerable_code_not_in_execute_path: HTTP/2 is switched off"
    assert store.answer(app, asset, subject, "not_affected", justification=why, by="ann") is True
    found = af.findings(app, corpus)
    said = found["findings"][0]["status"]
    assert (said["status"], said["justification"], said["by"]) == ("not_affected", why, "ann")
    assert found["open"] == 0
    # Another answer takes its place; "under investigation" leaves it open.
    store.answer(app, asset, subject, "under_investigation", by="bob")
    assert af.findings(app, corpus)["open"] == 1
    store.answer(app, asset, subject, None, by="bob")
    assert af.findings(app, corpus)["findings"][0]["status"] is None
    # An asset that is taken out takes its answers with it.
    store.answer(app, asset, subject, "fixed", by="ann")
    assert store.remove(app, asset) is True and store.remove(app, asset) is False
    assert app.execute(select(statuses.c.subject_id)).all() == []
    assert store.answer(app, asset, subject, "fixed", by="ann") is False


def test_an_event_can_be_asked_which_assets_it_concerns_and_which_it_does_not_reach(
    app: Connection, corpus: Connection
) -> None:
    """Read from the event's side: every finding names its event, and an asset whose version is
    outside what the event's source states is named too, so "you run it, and are not reached"
    can be said of one event."""
    old = {"name": "Broker", "version": "5.15.3", "cpe": "cpe:2.3:a:apache:activemq"}
    new = {"name": "Broker", "version": "6.2.3", "cpe": "cpe:2.3:a:apache:activemq"}
    first, second = store.add(app, old, by="ann"), store.add(app, new, by="ann")
    found = af.findings(app, corpus)
    event = "object:cve:CVE-2026-34197"
    assert [f["asset"]["id"] for f in found["findings"] if f["subject"]["id"] == event] == [first]
    assert [o for o in found["outside"] if o["subject_id"] == event] == [
        {"asset": {"id": second, "name": "Broker", "version": "6.2.3"}, "subject_id": event}
    ]
    # Three vulnerabilities of the product are in the cut. The new version is outside all three;
    # the old one is outside CVE-2016-3088, whose range ends before 5.14.0.
    assert sorted(
        (o["asset"]["id"], o["subject_id"].rpartition(":")[2]) for o in found["outside"]
    ) == sorted(
        [
            (first, "CVE-2016-3088"),
            (second, "CVE-2016-3088"),
            (second, "CVE-2023-46604"),
            (second, "CVE-2026-34197"),
        ]
    )
    assert found["not_affected_by_version"] == 4


def test_an_event_that_reaches_an_asset_through_a_vulnerability_is_named_with_it(
    app: Connection, corpus: Connection
) -> None:
    """A campaign that another catalogue says goes through a vulnerability: the finding is about
    the vulnerability, and the campaign is named as what reaches the asset through it, so a list
    of the events that concern my assets can hold the campaign too."""
    from datetime import datetime, timezone

    from podcast_scraper.knowledge_data import Entity, Relationship, Release

    campaign = Entity("storm", "test", "security.campaign", "Storm", {"last_seen": "2024-03-05"})
    through = Relationship("storm|cve", "security.targets", "storm", "id:object:cve:CVE-2023-46604")
    # A way of doing things is not an event: it is not something that reaches an asset.
    way = Entity("phish", "test", "security.technique", "Phishing")
    also = Relationship("phish|cve", "security.targets", "phish", "id:object:cve:CVE-2023-46604")
    actors = replace(NVD, provider="test", dataset_id="actors", title="Actors")
    stated = Release(
        "1", datetime(2026, 1, 1, tzinfo=timezone.utc), (campaign, way), (through, also)
    )
    report = _load(corpus, stated, spec=actors)
    assert not report.skipped, report.skipped
    _show(corpus, spec=actors)
    asset = store.add(
        app, {"name": "Broker", "version": "5.15.3", "cpe": "cpe:2.3:a:apache:activemq"}, by="ann"
    )
    found = af.findings(app, corpus)
    assert [f["subject"]["number"] for f in found["findings"]] == [
        "CVE-2026-34197",
        "CVE-2023-46604",
    ]
    assert found["reached_by"] == [
        {
            "id": "object:test:storm",
            "label": "Storm",
            "entity_type": "security.campaign",
            "number": None,
            "known_on": "2024-03-05",
            "through": "object:cve:CVE-2023-46604",
            # In the catalogue's own word for it, with who states it: not "affects".
            "relationship": "targets",
            "sources": [{"dataset": "Actors", "version": "1", "released_at": "2026-01-01"}],
        }
    ]
    # An asset the vulnerability does not reach by version is still an asset of that product:
    # the campaign is named through it too, so its page can say "not reached", not "not matched".
    store.remove(app, asset)
    store.add(
        app, {"name": "Broker", "version": "6.2.3", "cpe": "cpe:2.3:a:apache:activemq"}, by="ann"
    )
    found = af.findings(app, corpus)
    assert found["findings"] == []
    assert [(r["label"], r["through"]) for r in found["reached_by"]] == [
        ("Storm", "object:cve:CVE-2023-46604")
    ]
    # Nothing is named when no asset is of the product at all.
    store.add(app, {"name": "Other", "version": "1"}, by="ann")
    for held in store.listed(app):
        if held["name"] == "Broker":
            store.remove(app, held["id"])
    assert af.findings(app, corpus)["reached_by"] == []


def test_an_expected_answer_can_say_where_a_version_stands(corpus: Connection) -> None:
    """The check on real data can ask it of the loaded platform: of this vulnerability and this
    product, where does this version stand."""
    from podcast_scraper import knowledge_expect as kx

    def row(version: str, expect: str, product: str = "a:apache:activemq") -> dict[str, Any]:
        return {
            "ask": "stands",
            "number": "CVE-2023-46604",
            "product": product,
            "version": version,
            "expect": expect,
        }

    got = kx.check(
        corpus,
        [
            row("5.15.3", "inside"),
            row("5.15.16", "outside"),
            row("5.15.3", "outside"),
            row("5.15.3", "inside", product="a:apache:nothing"),
        ],
    )
    assert [(r["holds"], r["found"]) for r in got["rows"]] == [
        (True, "inside"),
        (True, "outside"),
        (False, "inside"),
        (False, "no shown catalogue states it of this product"),
    ]
    with pytest.raises(kx.BadExpectation, match="has no 'version'"):
        kx.check(corpus, [{"ask": "stands", "number": "CVE-1", "product": "a:b:c"}])


def test_a_finding_claims_no_more_than_its_source_states(
    app: Connection, corpus: Connection
) -> None:
    """The NVD's record for CVE-2022-0543 states no version of Redis, and states the fault only
    together with two systems. The finding says both, and does not say "affected by version"."""
    redis = {"vulnerable": True, "criteria": "cpe:2.3:a:redis:redis:-:*:*:*:*:*:*:*"}
    systems = [
        {"vulnerable": False, "criteria": f"cpe:2.3:o:{name}:20.04:*:*:*:*:*:*:*"}
        for name in ("canonical:ubuntu_linux", "debian:debian_linux")
    ]
    nodes = [{"operator": "OR", "cpeMatch": [redis]}, {"operator": "OR", "cpeMatch": systems}]
    record = {"id": "CVE-2022-0543", "configurations": [{"operator": "AND", "nodes": nodes}]}
    doc = {"timestamp": "2027-01-01T10:00:00.000", "vulnerabilities": [{"cve": record}]}

    # Three more of the same shape, each a way to say too much or too little.
    def match(rest: str, **bounds: str) -> dict[str, Any]:
        return {"vulnerable": True, "criteria": f"cpe:2.3:a:acme:{rest}", **bounds}

    def record(cve: str, *matches: dict[str, Any]) -> dict[str, Any]:
        return {"cve": {"id": cve, "configurations": [{"nodes": [{"cpeMatch": list(matches)}]}]}}

    doc["vulnerabilities"] += [
        # A range, and beside it the product with no version: 3.0 is not "not reached".
        record(
            "CVE-2026-0001",
            match("gate:*:*:*:*:*:*:*:*", versionEndExcluding="2.0"),
            match("gate:-:*:*:*:*:*:*:*"),
        ),
        # One update of a version: the version alone does not say which update is run.
        record("CVE-2026-0002", match("gate:3.0:hotfix5:*:*:*:*:*:*")),
        # More ranges than are kept: what was cut may hold the version.
        record(
            "CVE-2026-0003",
            *(match(f"gate:9.{n}:*:*:*:*:*:*:*") for n in range(sk.MAX_RANGES + 3)),
        ),
        # Stated for one edition only.
        record("CVE-2026-0004", match("gate:*:*:*:*:enterprise:*:*:*", versionEndExcluding="4.0")),
    ]
    alone = replace(NVD, dataset_id="nvd-one", title="NVD, one record")
    _load(corpus, sk.read_nvd(json.dumps(doc).encode()), spec=alone)
    _show(corpus, spec=alone)
    store.add(app, {"name": "Redis", "version": "7.2.4", "cpe": "cpe:2.3:a:redis:redis"}, by="ann")
    store.add(app, {"name": "Gate", "version": "3.0", "cpe": "cpe:2.3:a:acme:gate"}, by="ann")
    found = af.findings(app, corpus)
    by = {f["subject"]["number"]: f for f in found["findings"]}
    one = by["CVE-2022-0543"]
    assert (one["level"], one["every_version"]) == ("versions_not_stated", False)
    on_two = "Canonical Ubuntu Linux, Debian Linux"
    assert one["stated_versions"] == [{"unstated": "yes", "only_with": on_two}]
    # The reader keeps a statement below what the store takes: a larger one would be dropped.
    from podcast_scraper.db import knowledge_store

    assert sk.MAX_STATED_BYTES < knowledge_store.MAX_PROPS_BYTES
    assert one["only_with"] == ["Canonical Ubuntu Linux", "Debian Linux"]
    assert one["fixed_in"] == []
    assert by["CVE-2026-0001"]["level"] == "versions_not_stated"
    assert by["CVE-2026-0001"]["stated_versions"] == [{"unstated": "yes"}, {"to_excluding": "2.0"}]
    assert by["CVE-2026-0002"]["level"] == "check_by_hand"
    assert by["CVE-2026-0002"]["stated_versions"] == [{"exact": "3.0", "update": "hotfix5"}]
    assert (by["CVE-2026-0003"]["level"], by["CVE-2026-0003"]["truncated"]) == (
        "check_by_hand",
        True,
    )
    paid = by["CVE-2026-0004"]
    assert paid["conditions_vary"] is False
    assert (paid["level"], paid["only_for"], paid["fixed_in"]) == (
        "affected_by_version",
        ["enterprise"],
        ["4.0"],
    )
    # Nothing of the five is counted as not reached.
    assert found["outside"] == []


def test_two_catalogues_that_state_one_thing_keep_each_its_own_conditions(
    app: Connection, corpus: Connection
) -> None:
    """The same vulnerability in the same product, stated by two catalogues under different
    conditions: read as one statement, and each range keeps the names its own catalogue gave."""

    def stated(system: str, *bounds: str) -> bytes:
        gate = [
            {
                "vulnerable": True,
                "criteria": "cpe:2.3:a:acme:gate:*:*:*:*:*:*:*:*",
                "versionEndExcluding": b,
            }
            for b in bounds
        ]
        on = [{"vulnerable": False, "criteria": f"cpe:2.3:o:acme:{system}:*:*:*:*:*:*:*:*"}]
        nodes = [{"operator": "OR", "cpeMatch": gate}, {"operator": "OR", "cpeMatch": on}]
        record = {"id": "CVE-2026-0007", "configurations": [{"operator": "AND", "nodes": nodes}]}
        doc = {"timestamp": "2027-01-01T10:00:00.000", "vulnerabilities": [{"cve": record}]}
        return json.dumps(doc).encode()

    for name, raw in (("one", stated("windows", "2.0")), ("two", stated("linux", "2.0", "5.0"))):
        spec = replace(NVD, dataset_id=f"nvd-{name}", title=f"NVD {name}")
        _load(corpus, sk.read_nvd(raw), spec=spec)
        _show(corpus, spec=spec)
    store.add(app, {"name": "Gate", "version": "4.0", "cpe": "cpe:2.3:a:acme:gate"}, by="ann")
    (one,) = af.findings(app, corpus)["findings"]
    assert one["level"] == "affected_by_version"
    # 4.0 is inside "before 5.0", which only the second catalogue states, and for its system.
    assert one["only_with"] == ["Acme Linux"]
    assert {"to_excluding": "2.0", "only_with": "Acme Windows"} in one["stated_versions"]
    assert {"to_excluding": "2.0", "only_with": "Acme Linux"} in one["stated_versions"]


def test_an_assets_own_identifier_keeps_what_it_says_of_the_version(app: Connection) -> None:
    # A release candidate is not the release: the update is part of what is run.
    store.add(app, {"name": "Gate", "cpe": "cpe:2.3:a:acme:gate:1.0:rc1:*:*:*:*:*:*"}, by="ann")
    store.add(
        app, {"name": "Door", "version": "1.0", "cpe": "cpe:2.3:a:acme:door:1.0:rc1"}, by="ann"
    )
    store.add(
        app, {"name": "Wall", "version": "1.0 RC1", "cpe": "cpe:2.3:a:acme:wall:1.0:rc1"}, by="ann"
    )
    # A colon that is part of a name is not the end of a field.
    store.add(app, {"name": "Pipe", "cpe": r"cpe:2.3:a:jenkins:pipeline\:_groovy:2.6:*"}, by="ann")
    held = {a["name"]: a for a in store.listed(app)}
    assert [held[n]["version"] for n in ("Gate", "Door", "Wall", "Pipe")] == [
        "1.0 rc1",
        "1.0 rc1",
        "1.0 RC1",
        "2.6",
    ]
    assert store.product_identifier(held["Pipe"]["cpe"]) == r"cpe:2.3:a:jenkins:pipeline\:_groovy"
    from podcast_scraper import version_ranges as vr

    # Held against "before 1.0", it is not said to be outside.
    assert vr.stand(held["Gate"]["version"], [{"to_excluding": "1.0"}])[0] == vr.CANNOT_COMPARE
    # Two of the same software on two hosts are two assets: the note tells them apart.
    for host in ("web-1", "web-2"):
        store.add(app, {"name": "nginx", "version": "1.24.0", "note": host}, by="ann")
    with pytest.raises(store.Refused, match="there already"):
        store.add(app, {"name": "nginx", "version": "1.24.0", "note": "web-2"}, by="ann")


OSV_CUT = ROOT / "tests" / "fixtures" / "knowledge" / "osv_exploited_cut.json"
OSV = replace(SPEC, provider="osv", dataset_id="osv-exploited", title="OSV")


def test_a_package_is_watched_by_its_package_identifier(
    app: Connection, corpus: Connection
) -> None:
    """A component of an SBOM that carries a PURL and no CPE: held against the records of its
    ecosystem, from the real records of four packages."""
    _load(corpus, sk.read_osv(OSV_CUT.read_bytes()), spec=OSV)
    _show(corpus, spec=OSV)

    def package(purl: str, name: str = "") -> dict[str, Any]:
        return {"name": name or purl.rpartition("/")[2].partition("@")[0], "purl": purl}

    for row in (
        # Inside "from 2.13.0, before 2.15.0", and listed by the record itself.
        package("pkg:maven/org.apache.logging.log4j/log4j-core@2.14.1"),
        # The fixed version: outside.
        package("pkg:maven/org.apache.logging.log4j/log4j-core@2.15.0", "log4j-core (new)"),
        # A version in a form of its own, which the record lists one by one: affected.
        package("pkg:maven/org.springframework/spring-beans@5.2.19.RELEASE"),
        # The same form, not listed and not to be put in order by a guess: by hand.
        package("pkg:maven/org.springframework/spring-beans@5.2.21.RELEASE", "spring-beans (new)"),
        # "Before 2.5.10.1": the version that fixed it is outside.
        package("pkg:maven/org.apache.struts/struts2-core@2.5.10.1"),
        # A name written another way than its ecosystem's catalogue writes it.
        package("pkg:pypi/LangFlow@1.0.0"),
        # Brought in and never fixed: every version.
        package("pkg:golang/github.com/argoproj/argo-cd@v1.8.7"),
        # A package no record is about, and text that is no package identifier.
        package("pkg:pypi/requests@2.31.0"),
    ):
        store.add(app, row, by="ann")
    with pytest.raises(store.Refused, match="not a package identifier"):
        store.add(app, {"name": "x", "purl": "maven:org/x"}, by="ann")
    found = af.findings(app, corpus)
    got = {
        (f["asset"]["name"], f["subject"]["number"]): (f["level"], f["fixed_in"])
        for f in found["findings"]
    }
    assert got == {
        ("log4j-core", "CVE-2021-44228"): ("affected_by_version", ["2.15.0"]),
        ("spring-beans", "CVE-2022-22965"): ("affected_by_version", []),
        ("spring-beans (new)", "CVE-2022-22965"): ("check_by_hand", ["5.2.20.RELEASE", "5.3.18"]),
        ("LangFlow", "CVE-2025-34291"): ("affected_by_version", ["1.7.0"]),
        ("argo-cd", "CVE-2024-37152"): ("affected_by_version", []),
    }
    assert sorted(o["asset"]["name"] for o in found["outside"]) == [
        "log4j-core (new)",
        "struts2-core",
    ]
    by_name = {a["name"]: a for a in found["assets"]}
    assert by_name["requests"]["not_watched"] == af._NOT_LISTED
    assert by_name["log4j-core"]["matched"] == {
        "id": "object:purl:maven/org.apache.logging.log4j/log4j-core",
        "label": "org.apache.logging.log4j:log4j-core (Maven)",
        "how": "identifier",
    }
    # The version came from the identifier, a Go module's without its "v".
    assert (by_name["log4j-core"]["version"], by_name["argo-cd"]["version"]) == ("2.14.1", "1.8.7")
    (listed,) = [f for f in found["findings"] if f["asset"]["name"] == "spring-beans"]
    assert listed["stated_versions"][0] == {"exact": "5.2.19.RELEASE", "listed": "yes"}
    assert listed["path"][0]["sources"][0]["version"] == (
        "by its identifier, pkg:maven/org.springframework/spring-beans"
    )
    # An asset that names both a product and a package is held against both catalogues: what
    # only one of them states is not missed, and what both state is one finding.
    both = {"name": "Broker", "version": "5.18.2", "cpe": "cpe:2.3:a:apache:struts"}
    store.add(app, {**both, "purl": "pkg:maven/org.apache.activemq/activemq-client"}, by="ann")
    again = af.findings(app, corpus)
    of_broker = [f for f in again["findings"] if f["asset"]["name"] == "Broker"]
    assert [f["subject"]["number"] for f in of_broker] == ["CVE-2023-46604"]
    twice = {"name": "Log4j", "version": "2.14.1", "cpe": "cpe:2.3:a:apache:log4j"}
    store.add(app, {**twice, "purl": "pkg:maven/org.apache.logging.log4j/log4j-core"}, by="ann")
    again = af.findings(app, corpus)
    of_log4j = [f for f in again["findings"] if f["asset"]["name"] == "Log4j"]
    # CVE-2021-44228 by both catalogues, once; CVE-2021-45046 by the NVD alone.
    assert sorted(f["subject"]["number"] for f in of_log4j) == ["CVE-2021-44228", "CVE-2021-45046"]
    (asset,) = [a for a in again["assets"] if a["name"] == "Log4j"]
    assert asset["not_watched"] is None and asset["matched"]["label"] == "Apache Log4j"
    assert asset["also_matched"] == ["org.apache.logging.log4j:log4j-core (Maven)"]
    # An SBOM's component gives its package identifier, and the table a column for it.
    sbom = {
        "bomFormat": "CycloneDX",
        "components": [{"name": "struts2-core", "purl": "pkg:maven/a/b@1"}],
    }
    assert store.read_file(json.dumps(sbom))[0]["purl"] == "pkg:maven/a/b@1"
    assert store.read_file("name,purl\nx,pkg:pypi/x@1\n")[0]["purl"] == "pkg:pypi/x@1"
    # One box for either identifier: a package's begins with "pkg:".
    assert store._clean({"name": "x", "cpe": "pkg:pypi/X_y@2"})["purl"] == "pkg:pypi/X_y@2"


def test_a_catalogue_that_is_not_shown_says_nothing(app: Connection, corpus: Connection) -> None:
    listed = store.add(
        app, {"name": "nginx", "version": "1.24.0", "cpe": "cpe:2.3:a:f5:nginx"}, by="ann"
    )
    picked = store.add(app, {"name": "WinRAR", "version": "5.50"}, by="ann")
    store.match(app, picked, WINRAR, by="ann")
    assert len(af.findings(app, corpus)["findings"]) == 5
    _show(corpus, "no", spec=NVD)
    found = af.findings(app, corpus)
    assert found["findings"] == [] and found["not_affected_by_version"] == 0
    assert {a["id"]: a["not_watched"] for a in found["assets"]} == {
        listed: af._NOT_LISTED,
        picked: af._GONE,
    }


def test_the_big_company_comes_from_one_file_and_most_of_it_is_not_watched(
    app: Connection, corpus: Connection
) -> None:
    rows = store.read_file(BIG.read_text(encoding="utf-8"))
    assert len(rows) == 170
    assert store.add_all(app, rows, by="ann")["added"] == 170
    found = af.findings(app, corpus)
    assert Counter(f["level"] for f in found["findings"]) == {
        "affected_by_version": 11,
        "check_by_hand": 4,
        # Redis, whose one record states no version, and states it only on two systems.
        "versions_not_stated": 1,
    }
    assert found["not_affected_by_version"] == 18
    # Every component carries an identifier, as a real SBOM does: 154 are packages by their
    # PURL, and no catalogue of packages is loaded here, so none of those is listed.
    assert Counter(a["not_watched"] for a in found["assets"]) == {
        None: 11,
        af._NOT_LISTED: 159,
    }
    # With the records of package ecosystems loaded, the packages they are about are watched,
    # each by the range its own ecosystem's record states.
    _load(corpus, sk.read_osv(OSV_CUT.read_bytes()), spec=OSV)
    _show(corpus, spec=OSV)
    with_packages = af.findings(app, corpus)
    assert Counter(a["not_watched"] for a in with_packages["assets"]) == {
        None: 15,
        af._NOT_LISTED: 155,
    }
    by_package = {
        f["asset"]["name"]: (f["subject"]["number"], f["level"], f["fixed_in"])
        for f in with_packages["findings"]
        if f["matched"]["id"].startswith("object:purl:")
    }
    assert by_package == {
        "spring-beans": ("CVE-2022-22965", "affected_by_version", []),
        "struts2-core": ("CVE-2017-5638", "affected_by_version", ["2.5.10.1"]),
        "activemq-client": ("CVE-2023-46604", "affected_by_version", ["5.18.3"]),
        "langflow": ("CVE-2025-34291", "affected_by_version", ["1.7.0"]),
    }
    (redis,) = [f for f in found["findings"] if f["asset"]["name"] == "Redis"]
    assert (redis["subject"]["number"], redis["only_with"]) == (
        "CVE-2022-0543",
        ["Canonical Ubuntu Linux", "Debian Linux"],
    )
    # The version came with the identifier: the file gave it in both places.
    assert _held(found, "Apache ActiveMQ", "5.18.2") == {
        "CVE-2026-34197": ["5.19.4"],
        "CVE-2023-46604": ["5.18.3"],
    }
    assert _held(found, "Apache ActiveMQ", "6.2.3") == {}
    assert _held(found, "Apache Log4j", "2.12.1") == {
        "CVE-2021-44228": ["2.12.2"],
        "CVE-2021-45046": ["2.12.2"],
    }
    assert sorted(_held(found, "Roundcube Webmail", "1.6.3")) == [
        "CVE-2023-5631",
        "CVE-2024-37383",
        "CVE-2024-42009",
        "CVE-2025-49113",
        "CVE-2025-68461",
    ]
    assert _held(found, "7-Zip", "23.01") == {"CVE-2025-0411": ["24.09"]}
    citrix = Counter(f["level"] for f in found["findings"] if f["asset"]["name"] == "Citrix ADC")
    assert citrix == {"affected_by_version": 1, "check_by_hand": 4}


@pytest.mark.parametrize(
    "text, why",
    [
        ("", "the file is empty"),
        ("{not json", "not JSON"),
        ('{"bomFormat": "SPDX", "components": []}', "not a CycloneDX document"),
        ("version,cpe\n1.0,x", "one of them is 'name'"),
    ],
)
def test_a_file_that_is_not_an_inventory_is_refused_in_words(text: str, why: str) -> None:
    with pytest.raises(store.Refused, match=why):
        store.read_file(text)


def test_an_asset_is_stored_as_given_or_refused(app: Connection) -> None:
    with pytest.raises(store.Refused, match="has a name"):
        store.add(app, {"name": "  "}, by="ann")
    with pytest.raises(store.Refused, match="not a product identifier"):
        store.add(app, {"name": "Gate", "cpe": "cpe:2.3:a:*:gate"}, by="ann")
    with pytest.raises(store.Refused, match="not a product identifier"):
        store.add(app, {"name": "Gate", "cpe": "Acme Gate 3"}, by="ann")
    store.add(
        app, {"name": " Acme   Gate ", "cpe": "cpe:2.3:a:acme:gate:3.1:*:*:*:*:*:*:*"}, by="ann"
    )
    (held,) = store.listed(app)
    # The version is taken from the identifier when the asset gives none.
    assert (held["name"], held["version"], held["created_by"]) == ("Acme Gate", "3.1", "ann")
    assert store.product_identifier(held["cpe"]) == "cpe:2.3:a:acme:gate"
    # A component that holds components: each of them is an asset too.
    inner = {"name": "log4j-core", "version": "2.14.1", "cpe": "cpe:2.3:a:apache:log4j"}
    nested = {"bomFormat": "CycloneDX", "components": [{"name": "shop", "components": [inner]}]}
    assert [r["name"] for r in store.read_file(json.dumps(nested))] == ["shop", "log4j-core"]
    with pytest.raises(store.Refused, match="cannot be read"):
        store.read_file("name,note\nX," + "y" * 200_000)
    table = "name;version\nX;1"
    (row,) = store.read_file("name,version,note\n Acme Gate ,3.1,front door\n,,\n")
    assert {k: v for k, v in row.items() if v} == {
        "kind": "software",
        "name": "Acme Gate",
        "version": "3.1",
        "note": "front door",
    }
    with pytest.raises(store.Refused):
        store.read_file(table)


def test_the_routes_take_an_inventory_from_a_file_to_an_answered_finding(
    url: str, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Over HTTP, with typed answers: add from a file, see findings, pick an entry, answer, take
    an asset out. The catalogue is committed for the route's own connection, and removed after."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from podcast_scraper.assets import routes
    from podcast_scraper.assets.tables import assets as assets_table

    monkeypatch.setenv("PODCAST_DATABASE_CORPUS_RO_URL", url)
    engine = create_engine(normalize_url(url))
    web = FastAPI()
    web.include_router(routes.router, prefix="/api")
    client = TestClient(web)
    try:
        with engine.begin() as conn:
            _load(conn, sk.read_nvd(CUT.read_bytes()), spec=NVD)
            _show(conn, spec=NVD)
        small = SMALL.read_text(encoding="utf-8")
        seen = client.post("/api/assets/import", json={"text": small}).json()
        assert seen == {"read": 12, "added": 12, "there_already": 0, "applied": False}
        assert client.get("/api/assets").json() == {"assets": []}
        done = client.post("/api/assets/import", json={"text": small, "apply": True}).json()
        assert (done["added"], done["applied"]) == (12, True)
        held = client.get("/api/assets").json()["assets"]
        outside = client.get("/api/assets/findings").json()["outside"]
        assert len(outside) == 5 and set(outside[0]) == {"asset", "subject_id"}
        assert len(held) == 12 and {a["created_by"] for a in held} == {"operator"}
        found = client.get("/api/assets/findings").json()
        assert (len(found["findings"]), found["open"], found["not_affected_by_version"]) == (
            25,
            25,
            5,
        )
        # A person picks the entry for the one asset that gave no identifier.
        (unnamed,) = [
            a for a in found["assets"] if a["name"] == "WinRAR" and a["version"] == "5.50"
        ]
        match = f"/api/assets/{unnamed['id']}/match"
        assert client.put(match, json={"entity_id": "object:cpe:a:none:such"}).status_code == 400
        assert client.put("/api/assets/not-a-number/match", json={}).status_code == 404
        # An asset means a product: a vulnerability is not something one runs.
        flaw = {"entity_id": "object:cve:CVE-2023-38831"}
        assert client.put(match, json=flaw).json() == {"detail": "an asset is matched to a product"}
        assert client.put(match, json={"entity_id": WINRAR}).json() == {"matched": True}
        # A digit that is not a number of ours names no asset.
        assert client.put("/api/assets/²/match", json={}).status_code == 404
        found = client.get("/api/assets/findings").json()
        assert len(found["findings"]) == 29
        # An answer, a refused one, and one for an asset that is not there.
        one = found["findings"][0]
        said = {"asset_id": one["asset"]["id"], "subject_id": one["subject"]["id"]}
        status = "/api/assets/findings/status"
        # Read, and not acceptable as given: 400. Not readable at all: 422.
        assert client.put(status, json={**said, "status": "not_affected"}).status_code == 400
        assert client.put(status, json={**said, "status": "whatever"}).status_code == 422
        assert client.put(status, json={**said, "status": "fixed"}).json() == {"status": "fixed"}
        assert (
            client.put(status, json={**said, "asset_id": 0, "status": "fixed"}).status_code == 404
        )
        after = client.get("/api/assets/findings").json()
        assert after["open"] == 28 and after["findings"][0]["status"]["status"] == "fixed"
        # A place goes the same way, and comes back with its country as a code.
        home = {"kind": "site", "name": "Home", "country": "Germany", "lat": 52.52, "lon": 13.405}
        assert client.post("/api/assets", json=home).status_code == 200
        assert (
            client.post("/api/assets", json={**home, "name": "Else", "lon": None}).status_code
            == 400
        )
        (place,) = [
            a for a in client.get("/api/assets/findings").json()["assets"] if a["kind"] == "site"
        ]
        assert (place["country"], place["lat"], place["matched"]["label"]) == (
            "DEU",
            52.52,
            "Germany",
        )
        assert place["not_watched"] == af._NO_PLACES
        assert client.get("/api/assets/findings").json()["over"] == 0
        # What the map is drawn from: the events that give a point, and the outlines shipped here.
        drawn = client.get("/api/assets/map").json()
        assert drawn == {"events": [], "watch_km": af.watch_km()}
        asked = client.get("/api/assets/outlines")
        shapes = asked.json()
        assert "Natural Earth" in shapes["about"] and len(shapes["outlines"]) == 240
        # The list can change by a load: a browser keeps its copy and asks whether it holds.
        tag = asked.headers["etag"]
        assert asked.headers["cache-control"] == "private, no-cache"
        again = client.get("/api/assets/outlines", headers={"If-None-Match": tag})
        assert (again.status_code, again.content) == (304, b"")
        assert (
            client.get("/api/assets/outlines", headers={"If-None-Match": '"old"'}).status_code
            == 200
        )
        # An area, and a package by its identifier, go the same way.
        area = {"kind": "area", "name": "The Netherlands", "country": "Netherlands"}
        assert client.post("/api/assets", json=area).status_code == 200
        package = {"name": "x", "purl": "pkg:pypi/X_y@2"}
        assert client.post("/api/assets", json=package).status_code == 200
        rows = {a["name"]: a for a in client.get("/api/assets/findings").json()["assets"]}
        assert (rows["The Netherlands"]["kind"], rows["The Netherlands"]["outline"]) == (
            "area",
            True,
        )
        assert (rows["x"]["purl"], rows["x"]["version"]) == ("pkg:pypi/X_y@2", "2")
        added = client.post("/api/assets", json={"name": "Gate", "version": "1"}).json()["id"]
        assert (
            client.post("/api/assets", json={"name": "Gate", "cpe": "nonsense"}).status_code == 400
        )
        assert client.delete(f"/api/assets/{added}").status_code == 204
        assert client.delete(f"/api/assets/{added}").status_code == 404
        assert client.post("/api/assets/import", json={"text": "{broken"}).status_code == 400
    finally:
        with rw_engine().begin() as conn:
            conn.execute(assets_table.delete())
        with engine.begin() as conn:
            for table in ("dataset_entities", "dataset_releases", "datasets", "entity_same"):
                conn.execute(text(f"TRUNCATE corpus.{table} CASCADE"))  # nosec B608
            conn.execute(text("DELETE FROM corpus.claims"))
            conn.execute(text("DELETE FROM corpus.entities WHERE natural_id LIKE 'object:c%'"))
        engine.dispose()


def test_the_inventory_tables_go_with_their_revision_and_come_back(
    url: str,  # noqa: F811
) -> None:
    """The step down of the module's one revision, and up again, in the plane the tests run in."""
    from alembic import command
    from sqlalchemy import text

    from podcast_scraper import assets as module
    from podcast_scraper.db import migrate

    history = migrate.module_history(module.EXTENSION.database)
    there = text(
        "SELECT (to_regclass('player.assets_asset') IS NOT NULL)::int"
        " + (to_regclass('player.assets_status') IS NOT NULL)::int"
    )
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as c:
            assert c.execute(there).scalar_one() == 2
            try:
                command.downgrade(migrate._config("player", c, history), "base")
                c.commit()
                assert c.execute(there).scalar_one() == 0
            finally:
                c.rollback()
                command.upgrade(migrate._config("player", c, history), "head")
                c.commit()
            assert c.execute(there).scalar_one() == 2
            assert migrate.current_revision(c, "player", history) == "assets_0001_inventory"
            # The tables hold each kind of asset, and refuse what is none of them.
            c.execute(
                text(
                    "INSERT INTO player.assets_asset (kind, name, country, purl, created_by) VALUES"
                    " ('area', 'Netherlands', 'NLD', '', 'ann'),"
                    " ('site', 'Home', 'DEU', '', 'ann'),"
                    " ('software', 'log4j-core', '', 'pkg:maven/a/b@1', 'ann')"
                )
            )
            c.rollback()
            for wrong in (
                "'site', 'Nowhere', '', NULL, NULL",
                "'software', 'nginx', 'DEU', NULL, NULL",
                "'area', 'A point', 'NLD', 52.0, 5.0",
                "'site', 'Half', 'DEU', 52.0, NULL",
            ):
                refused = text(
                    "INSERT INTO player.assets_asset (kind, name, country, lat, lon, created_by)"
                    f" VALUES ({wrong}, 'ann')"  # nosec B608 - the four rows above, no input
                )
                with pytest.raises(Exception, match="assets_asset_place_check"):
                    c.execute(refused)
                c.rollback()
    finally:
        engine.dispose()


def test_two_people_at_once_do_not_double_the_inventory_or_break_an_answer() -> None:
    """One person's change is still open when another's arrives: the second waits for the first.
    Committed for real, since two connections must see each other, and removed after."""
    import threading

    from podcast_scraper.assets.tables import assets as assets_table

    rows = store.read_file(SMALL.read_text(encoding="utf-8"))
    failed: list[BaseException] = []

    def meanwhile(work: Any) -> threading.Thread:
        def run() -> None:
            try:
                with rw_engine().begin() as other:
                    work(other)
            except BaseException as exc:  # noqa: B036 - handed to the test's own thread
                failed.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        # Long enough for the other to finish if nothing holds it back.
        thread.join(timeout=1.0)
        return thread

    try:
        with rw_engine().connect() as first:
            store.add_all(first, rows, by="ann")
            second = meanwhile(lambda other: store.add_all(other, rows, by="bob"))
            first.commit()
            second.join(timeout=20)
            assert not failed, failed
            held = store.listed(first)
            assert len(held) == 12 and {a["created_by"] for a in held} == {"ann"}
            # The same asset typed in twice is there once.
            with pytest.raises(store.Refused, match="there already"):
                store.add(first, dict(rows[0]), by="bob")
            first.rollback()
            # Two answers to one finding: the later one stands, and neither fails.
            asset, subject = held[0]["id"], "object:cve:CVE-2023-46604"
            store.answer(first, asset, subject, "fixed", by="ann")
            second = meanwhile(
                lambda other: store.answer(other, asset, subject, "affected", by="bob")
            )
            first.commit()
            second.join(timeout=20)
            assert not failed, failed
            said = first.execute(select(statuses.c.status, statuses.c.decided_by)).all()
            assert [tuple(row) for row in said] == [("affected", "bob")]
    finally:
        with rw_engine().begin() as conn:
            conn.execute(assets_table.delete())
