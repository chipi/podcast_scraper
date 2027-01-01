"""The readers of published security data that are not STIX: MISP's actors, CISA's industrial
advisories and the attack flows, each from a few rows in the publisher's form."""

from __future__ import annotations

import gzip
import json
from typing import Any

import pytest

from podcast_scraper.knowledge_data import BAD_ROW, DatasetSpec, UnreadableDataset
from podcast_scraper.modules.security import readers as sk
from tests.unit.podcast_scraper._held_to_mapping import held_to_mapping  # noqa: F401

pytestmark = pytest.mark.unit

SPEC = DatasetSpec("x", "d", "D", "https://x.test/tree", "", "L", "", "C")


def test_an_actor_has_its_other_names_and_its_likeness_to_a_group_of_attack() -> None:
    related = [{"dest-uuid": "u-2", "type": "similar"}, {"dest-uuid": "u-3", "type": "uses"}]
    meta = {
        "synonyms": ["Two", "One", "G0006"],
        "refs": ["not a link", "https://a.test"],
        "country": "CN",
    }
    rows = [
        {"uuid": "u-1", "value": "One", "description": "d", "meta": meta, "related": related},
        {"uuid": "u-9", "value": " "},
    ]
    got = sk.read_misp_actors(json.dumps({"version": 7, "values": rows}).encode())
    (actor,) = got.entities
    assert actor.identifiers == (("mitre-attack", "G0006"),)
    assert actor.props["aliases"] == ["G0006", "Two"] and actor.props["url"] == "https://a.test"
    (link,) = got.relationships
    assert (link.type, link.to_key) == (
        "security.related_to",
        "id:object:stix:intrusion-set--u-2",
    )
    assert dict(got.skipped) == {"actor without a name": 1} and got.version == "7"


def _advisory(number: str, cve: str, day: str = "2026-12-17") -> dict[str, Any]:
    version = {"category": "product_version", "name": "<3", "product": {"product_id": "P1"}}
    product = {"category": "product_name", "name": "PLC One", "branches": [version]}
    return {
        "document": {
            "title": "Acme PLC One",
            "tracking": {
                "id": number,
                "initial_release_date": f"{day}T00:00:00Z",
                "current_release_date": f"{day}T00:00:00Z",
            },
        },
        "product_tree": {
            "branches": [{"category": "vendor", "name": "Acme", "branches": [product]}]
        },
        "vulnerabilities": [
            {
                "cve": cve,
                "cwe": {"name": "Missing Authentication"},
                "notes": [{"text": "It is open."}],
                "product_status": {"known_affected": ["P1", "P9"]},
                "remediations": [{"details": "Update it."}],
            },
            {"cve": None, "product_status": {"known_affected": ["P1"]}},
        ],
    }


def test_the_newest_advisories_are_read_with_how_likely_an_attack_is() -> None:
    where = "csaf_files/OT/white/20"
    files = {
        f"{where}18/icsma-18-001-01.json": _advisory("ICSMA-18-001-01", "CVE-2018-0001"),
        f"{where}26/icsa-26-351-09.json": _advisory("ICSA-26-351-09", "CVE-2026-1000"),
    }
    paths = [*files, "csaf_files/IT/white/2026/va-26-1.json", f"{where}26/icsa-26-351-09.json.asc"]
    scores = "#v\ncve,epss,percentile\nCVE-2026-1000,0.12,0.9\nCVE-1-1,0.9,0.9\n"

    def fetch(url: str) -> bytes:
        if url == SPEC.url:
            return json.dumps({"tree": [{"path": p} for p in paths], "truncated": False}).encode()
        if url == sk._EPSS:
            return gzip.compress(scores.encode())
        return json.dumps(files[url.removeprefix(sk._ICS_RAW)]).encode()

    got = sk.read_ics(sk.gather_ics(fetch, SPEC))
    fault = next(t for t in got.entities if t.key == "CVE-2026-1000")
    assert fault.label == "Acme PLC One: Missing Authentication (CVE-2026-1000)"
    assert fault.props["likely_to_be_attacked"] == "raised"
    assert fault.props["action"] == "Update it." and fault.identifiers == (("cve", fault.key),)
    product = next(t for t in got.entities if t.entity_type == "product")
    assert (product.label, product.props["vendor"]) == ("Acme PLC One", "Acme")
    assert len(got.relationships) == 2 and dict(got.skipped) == {
        "weakness with no number or product": 2
    }


def test_a_list_that_is_cut_off_is_refused() -> None:
    cut = json.dumps({"tree": [], "truncated": True}).encode()
    with pytest.raises(UnreadableDataset, match="not whole"):
        sk.gather_ics(lambda _url: cut, SPEC)


@pytest.mark.parametrize("made", ["2026-01-02T03:04:05Z", {"time": "2026-01-02T03:04:05Z"}])
def test_a_flow_is_an_attack_with_its_steps_and_techniques(made: Any) -> None:
    about = [["name", "Big Heist"], ["created", made], ["external_references", []]]
    step = [["name", "Send mail"], ["ttp", [["tactic", "TA0001"], ["technique", "T1566.001"]]]]
    flow = [
        {"id": "flow", "properties": about},
        {"id": "action", "properties": step},
        {"id": "action", "properties": step},
    ]
    tree = [{"id": "flow", "properties": [["name", "How to"], ["scope", "attack-tree"]]}]
    raw = json.dumps({"corpus/Big Heist.afb": flow, "corpus/Tree.afb": tree}).encode()
    got = sk.read_flows(raw)
    (attack,) = got.entities
    assert attack.label == "Big Heist (flow)" and attack.props["steps"] == ["Send mail"] * 2
    assert [k.to_key for k in got.relationships] == ["number:mitre-attack:T1566.001"]
    assert got.version == "2026-01-02" and sum(got.skipped.values()) == 1


_MATRIX = "\n".join(
    [
        "## Remote Tools",
        "- Software for reaching a machine from afar",
        "",
        "### `Acme`",
        "| Product | CVE(s) | Ransomware Group(s) | Source(s) |",
        "|---|---|---|---|",
        '| Reach | CVE-2024-0001 & CVE-2024\u20130002 ("ReachBleed") '
        "| Bears, *Broker Spider, Kitten+, Helper "
        "| [a.test](https://a.test/one) / [b.test](https://b.test/two) |",
        "| Acme Gate | cve-2024-0001 | Bears, Ghost/Cring, Storm-1 (Warlock) "
        "| [c.test](https://c.test/three) |",
        "| Old | no number yet | Bears | [d.test](https://d.test/four) |",
        "| Gone | CVE-2024-0003 |  | [e.test](https://e.test/five) |",
        "| Short | CVE-2024-0004 | Bears |",
        "",
        "### `Other`",
        "| Product | CVE(s) | Ransomware Group(s) | Source(s) |",
        "|---|---|---|---|",
        " | Thing | CVE-2023-9999 | bears, Broker  spider, Helper* "
        "| [a.test](https://a.test/one) |",
        "",
    ]
)


def _matrix(*texts: str) -> bytes:
    tables = {f"Vulnerabilities/T{n}.md": text for n, text in enumerate(texts)}
    return json.dumps(tables).encode()


def test_the_matrix_says_which_group_was_reported_to_exploit_which_vulnerability() -> None:
    got = sk.read_matrix(_matrix(_MATRIX))
    groups = {e.key: e for e in got.entities if e.entity_type == "security.group"}
    faults = {e.key: e for e in got.entities if e.entity_type == "security.weakness"}
    # One group out of several rows and two spellings; the mark is what it says, not its name.
    assert sorted(groups) == ["bears", "brokerspider", "ghost", "helper", "kitten", "storm-1"]
    assert groups["bears"].label == "Bears" and groups["bears"].props == {}
    assert groups["bears"].natural_id == "object:bushidouk:bears"
    # Written with and without a space, it is one group, under the spelling that came first.
    assert groups["brokerspider"].label == "Broker Spider"
    assert groups["brokerspider"].props == {"role": "initial access broker"}
    # The mark stands at the name in a later row only: one row that has it is enough.
    assert groups["helper"].props == {"role": "ransomware affiliate"}
    assert groups["kitten"].props == {"role": "suspected state-sponsored"}
    # One group under two names is one group, with the other name kept.
    assert groups["ghost"].props == {"aliases": ["Cring"]}
    assert groups["storm-1"].props == {"aliases": ["Warlock"]}
    # A vulnerability is the one its number names, whichever list states it: a long dash and
    # small letters are the writer's hand.
    assert sorted(faults) == ["CVE-2023-9999", "CVE-2024-0001", "CVE-2024-0002"]
    assert faults["CVE-2024-0002"].natural_id == "object:cve:CVE-2024-0002"
    assert faults["CVE-2024-0002"].identifiers == (("cve", "CVE-2024-0002"),)
    said = {r.key: r for r in got.relationships}
    assert {r.type for r in got.relationships} == {"security.exploits"}
    assert len(said) == 4 * 2 + 2 + 3
    # The name a vulnerability goes by is kept with it.
    assert faults["CVE-2024-0001"].props["aliases"] == ["ReachBleed"]
    assert faults["CVE-2024-0002"].props["aliases"] == ["ReachBleed"]
    assert "aliases" not in faults["CVE-2023-9999"].props
    both = said["bears|exploits|CVE-2024-0001"]
    assert (both.from_key, both.to_key) == ("bears", "CVE-2024-0001")
    # The product is the matrix's own words; the heading it stands under is kept apart, because
    # a heading is a maker in one table and a kind of software in another.
    assert both.props == {
        "products": ["Reach", "Acme Gate"],
        "listed_under": ["Acme"],
        "technology": "Remote Tools",
        "references": ["https://a.test/one", "https://b.test/two", "https://c.test/three"],
    }
    # A row that is moved in by a space is a row all the same.
    assert said["bears|exploits|CVE-2023-9999"].props["products"] == ["Thing"]
    assert said["bears|exploits|CVE-2023-9999"].props["listed_under"] == ["Other"]
    # What is left out is counted: no number, no group, a row that is not whole.
    assert got.skipped == {
        "row with no number or no group": 2,
        "row with other cells than its table's head": 1,
    }
    assert got.version == "undated" and sk.read_matrix(_matrix(_MATRIX)) == got


def test_what_the_matrix_writes_another_way_is_counted_and_not_guessed_at() -> None:
    """The tables are written by hand. A number in a short form, two groups joined by a sign, a
    name with a footnote or in bold: what is sure is stated, and the rest is said to be left out."""
    rows = "\n".join(
        [
            "### `Acme`",
            "| Product | CVE(s) | Ransomware Group(s) | Source(s) |",
            "|---|---|---|---|",
            "| Reach | CVE-2024-0001/0002 | Bears | [a.test](https://a.test/one) |",
            "| Gate | CVE-2024-0003 | Bears & Wolves, Lynx[^1], **Owls**, `Fog`, Foxes | |",
        ]
    )
    got = sk.read_matrix(_matrix(rows))
    assert sorted(r.key for r in got.relationships) == [
        "bears|exploits|CVE-2024-0001",
        "foxes|exploits|CVE-2024-0003",
    ]
    assert got.skipped == {
        "row with more among its numbers than CVE numbers": 1,
        "group whose name is empty or has other signs": 4,
    }


def _table(*rows: str, head: str = "### `Acme`") -> str:
    lines = [head, "| Product | CVE(s) | Ransomware Group(s) | Source(s) |", "|---|---|---|---|"]
    return "\n".join([*lines, *rows, ""])


def test_a_second_table_says_its_own_columns() -> None:
    """A table says its columns in the row above its ruled line. One that follows under the
    same heading with another layout is refused, and not read by position."""
    second = _MATRIX + "\n| Who | Number |\n|---|---|\n| Bears | CVE-2024-0009 |\n"
    with pytest.raises(UnreadableDataset, match="a table with other columns"):
        sk.read_matrix(_matrix(second))


def test_an_empty_line_or_a_note_between_two_rows_does_not_end_the_table() -> None:
    """One stray line in a file written by hand must not stop every update."""
    rows = _table(
        "| Reach | CVE-2024-0001 | Bears | |",
        "",
        "<!-- checked in March -->",
        "| Gate | CVE-2024-0002 | Bears | |",
    )
    got = sk.read_matrix(_matrix(rows))
    assert sorted(r.to_key for r in got.relationships) == ["CVE-2024-0001", "CVE-2024-0002"]
    assert got.skipped == {}


def test_a_row_without_its_first_bar_is_a_row_and_one_under_no_columns_is_counted() -> None:
    rows = _table("| Reach | CVE-2024-0001 | Bears | |", "Gate | CVE-2024-0002 | Wolves | x")
    orphan = "## Notes\n\nSee also | the list.\n| Loose | CVE-2024-0003 | Lynx | |\n"
    got = sk.read_matrix(_matrix(rows, orphan))
    assert [r.key for r in got.relationships] == [
        "bears|exploits|CVE-2024-0001",
        "wolves|exploits|CVE-2024-0002",
    ]
    assert got.skipped == {"row of a table that does not say its columns": 1}


def test_a_ruled_line_between_two_rows_is_a_stray_one() -> None:
    rows = _table(
        "| Reach | CVE-2024-0001 | Bears | |",
        "|---|---|---|---|",
        "| Gate | CVE-2024-0002 | Bears | |",
    )
    got = sk.read_matrix(_matrix(rows))
    assert sorted(r.to_key for r in got.relationships) == ["CVE-2024-0001", "CVE-2024-0002"]
    assert got.skipped == {}


@pytest.mark.parametrize(
    "second",
    [
        # Its ruled line has no bars at its ends, as GitHub also takes it.
        "| Ransomware Group(s) | CVE(s) | Product | Source(s) |\n---|---|---|---\n",
        ":--- | ---: | --- | ---\n".join(
            ["Ransomware Group(s) | CVE(s) | Product | Source(s)\n", ""]
        ),
        # It has no ruled line at all: its columns are known by their names.
        "| Ransomware Group(s) | CVE(s) | Product | Source(s) |\n",
    ],
)
def test_other_columns_are_refused_however_the_table_is_ruled(second: str) -> None:
    """Read by position, "Bears" would be the product and "Wolves" the group: a wrong fact."""
    text = _table("| Reach | CVE-2024-0001 | Bears | |") + "\n" + second
    text += "| Bears | CVE-2024-0002 | Wolves | |\n"
    with pytest.raises(UnreadableDataset, match="a table with other columns"):
        sk.read_matrix(_matrix(text))


def test_the_same_columns_without_bars_are_read() -> None:
    text = "### `Acme`\nProduct | CVE(s) | Ransomware Group(s) | Source(s)\n--- | --- | --- | ---\n"
    text += "Reach | CVE-2024-0001 | Bears | [a.test](https://a.test/one)\n"
    got = sk.read_matrix(_matrix(text))
    (said,) = got.relationships
    assert said.key == "bears|exploits|CVE-2024-0001" and said.props["products"] == ["Reach"]


def test_none_is_no_group_wherever_it_stands_and_open_brackets_state_nothing() -> None:
    rows = _table(
        "| Reach | CVE-2024-0001 | Fog (N/A), Hive / N/A, n / a, Lynx (unknown) | |",
        "| Gate | CVE-2024-0002 | Ghost (Cring, Phobos | |",
    )
    got = sk.read_matrix(_matrix(rows))
    groups = {e.key: e.props for e in got.entities if e.entity_type == "security.group"}
    assert groups == {"fog": {}, "hive": {}, "lynx": {}}
    assert sorted(r.key for r in got.relationships) == [
        "fog|exploits|CVE-2024-0001",
        "hive|exploits|CVE-2024-0001",
        "lynx|exploits|CVE-2024-0001",
    ]
    assert got.skipped == {
        "group whose name is empty or has other signs": 1,
        "row whose groups are in brackets that do not close": 1,
    }


def test_what_stands_in_brackets_is_read_as_written_or_counted() -> None:
    """Other names stand in one pair of brackets, a comma between them. A number inside a quoted
    name is a number. What is no group is not made one."""
    rows = _table(
        '| Reach | CVE-2024-0001 ("also CVE-2024-0002") | Ghost (Cring, Phobos), Bears | |',
        "| Gate | CVE-2024-0003 | N/A, Fog (1), Owls (a) (b), unknown, Wolves | |",
    )
    got = sk.read_matrix(_matrix(rows))
    groups = {e.key: e for e in got.entities if e.entity_type == "security.group"}
    assert sorted(groups) == ["bears", "ghost", "wolves"]
    assert groups["ghost"].props == {"aliases": ["Cring", "Phobos"]}
    assert sorted(r.key for r in got.relationships) == [
        "bears|exploits|CVE-2024-0001",
        "bears|exploits|CVE-2024-0002",
        "ghost|exploits|CVE-2024-0001",
        "ghost|exploits|CVE-2024-0002",
        "wolves|exploits|CVE-2024-0003",
    ]
    faults = {e.key: e for e in got.entities if e.entity_type == "security.weakness"}
    assert all("aliases" not in f.props for f in faults.values())
    assert got.skipped == {
        "row with more among its numbers than CVE numbers": 1,
        "group whose name is empty or has other signs": 4,
    }


def test_a_heading_belongs_to_its_own_part_and_a_mark_is_not_silently_changed() -> None:
    first = "## Edge\n" + _table("| Reach | CVE-2024-0001 | *Bears | |")
    second = "\ufeff## Drivers\n" + _table("| Sys | CVE-2024-0002 | Bears+ | |", head="")
    both = sk.read_matrix(_matrix(first + "\n" + second.lstrip("\ufeff")))
    said = {r.to_key: r.props for r in both.relationships}
    # A part with no heading of its own has none: the one before is not carried over.
    assert said["CVE-2024-0001"] == {
        "products": ["Reach"],
        "listed_under": ["Acme"],
        "technology": "Edge",
    }
    assert said["CVE-2024-0002"] == {"products": ["Sys"], "technology": "Drivers"}
    (bears,) = [e for e in both.entities if e.entity_type == "security.group"]
    assert bears.props == {"role": "initial access broker"}
    assert both.skipped == {"group that is marked two ways": 1}


def test_a_matrix_that_is_not_whole_is_refused() -> None:
    other = (
        "### `Acme`\n| Product | Number | Who |\n|---|---|---|\n| Reach | CVE-2024-0001 | Bears |\n"
    )
    with pytest.raises(UnreadableDataset, match="a table with other columns"):
        sk.read_matrix(_matrix(_MATRIX, other))
    with pytest.raises(UnreadableDataset, match="holds no group with a vulnerability"):
        sk.read_matrix(_matrix("## Remote Tools\nNothing yet.\n"))


def test_the_matrix_is_gathered_from_its_files_of_vulnerabilities() -> None:
    tree = {
        "tree": [
            {"path": "README.md"},
            {"path": "GroupProfiles/Bears.md"},
            {"path": "Vulnerabilities/Remote Tools.md"},
            {"path": "Vulnerabilities/Edge.md"},
            {"path": "Vulnerabilities/picture.png"},
        ]
    }
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        return json.dumps(tree).encode() if "api.github.com" in url else _MATRIX.encode()

    spec = DatasetSpec("bushidouk", "matrix", "Matrix", "https://api.github.com/x", "", "", "", "")
    got = json.loads(sk.gather_matrix(fetch, spec))
    assert sorted(got) == ["Vulnerabilities/Edge.md", "Vulnerabilities/Remote Tools.md"]
    assert sorted(asked)[-1].endswith("/main/Vulnerabilities/Remote%20Tools.md")
    assert len(sk.read_matrix(json.dumps(got).encode()).relationships) == 13
    with pytest.raises(UnreadableDataset, match="not the list of the matrix's files"):
        sk.gather_matrix(lambda url: b"{}", spec)
    # A file that begins with a byte-order mark is read as the others are.
    marked = "\ufeff" + _MATRIX

    def fetch_marked(url: str) -> bytes:
        return json.dumps(tree).encode() if "api.github.com" in url else marked.encode()

    assert json.loads(sk.gather_matrix(fetch_marked, spec)) == got
    with pytest.raises(UnreadableDataset, match="a table of the matrix is not text"):
        sk.gather_matrix(
            lambda url: json.dumps(tree).encode() if "api.github.com" in url else b"\xff\xfe", spec
        )


@pytest.mark.parametrize(
    "reader", [sk.read_misp_actors, sk.read_ics, sk.read_flows, sk.read_matrix]
)
def test_what_is_something_else_is_refused(reader: Any) -> None:
    for raw in (b"<html>", b"[]", b"{}"):
        with pytest.raises(UnreadableDataset):
            reader(raw)


def test_a_fingerprint_is_known_by_its_values_and_keeps_its_dates() -> None:
    pattern = "[file:hashes.MD5 = 'AB' OR file:hashes.'SHA-1' = 'CD' OR file:name = 'it\\'s']"
    row = {
        "type": "indicator",
        "id": "indicator--00000000-0000-4000-8000-000000000001",
        "pattern": pattern,
        "valid_from": "2026-01-02T00:00:00Z",
    }
    raw = json.dumps({"type": "bundle", "objects": [row]}).encode()
    (one,) = sk.read_stix(raw).entities
    assert (one.label, one.props["aliases"]) == ("AB", ["CD", "it\\'s"])
    assert one.props["valid_from"].startswith("2026-01-02") and "valid_until" not in one.props
    named = json.dumps({"type": "bundle", "objects": [{**row, "name": "Loader"}]}).encode()
    (one,) = sk.read_stix(named).entities
    assert (one.label, one.props["aliases"]) == ("Loader", ["AB", "CD", "it\\'s"])


def test_one_advisory_that_is_not_in_the_files_form_is_left_out_and_counted() -> None:
    """One such file among 150 must not stop the other 149, each day until it ages out."""
    good = [
        _advisory("ICSA-26-001-01", "CVE-2026-1001"),
        _advisory("ICSA-26-002-01", "CVE-2026-1002"),
    ]
    bad = {
        k: v for k, v in _advisory("ICSA-26-003-01", "CVE-2026-1003").items() if k != "product_tree"
    }
    got = sk.read_ics(json.dumps({"advisories": [good[0], bad, good[1]], "likely": {}}).encode())
    assert {t.key for t in got.entities if t.entity_type == "security.weakness"} == {
        "CVE-2026-1001",
        "CVE-2026-1002",
    }
    assert got.skipped[BAD_ROW] == 1
    # When most are not, the form has changed: that is an error, not a short list.
    with pytest.raises(UnreadableDataset, match="2 of 3 rows could not be read"):
        sk.read_ics(json.dumps({"advisories": [bad, good[0], bad], "likely": {}}).encode())


def test_one_object_of_a_bundle_that_cannot_be_read_is_left_out_and_counted() -> None:
    def malware(n: int, **more: Any) -> dict[str, Any]:
        return {
            "type": "malware",
            "spec_version": "2.1",
            "id": f"malware--00000000-0000-4000-8000-00000000000{n}",
            "created": "2026-01-01T00:00:00.000Z",
            "modified": "2026-01-01T00:00:00.000Z",
            "name": f"M{n}",
            **more,
        }

    odd = malware(3, aliases=5)
    bundle = {"type": "bundle", "objects": [malware(1), malware(2), odd]}
    got = sk.read_stix(json.dumps(bundle).encode())
    assert {t.label for t in got.entities} == {"M1", "M2"} and got.skipped[BAD_ROW] == 1


def test_a_vulnerability_is_one_entity_whichever_of_cisas_lists_states_it() -> None:
    kev = {
        "catalogVersion": "1",
        "vulnerabilities": [
            {"cveID": "CVE-2026-1001", "vendorProject": "Acme", "product": "PLC One"},
        ],
    }
    listed = next(
        t for t in sk.read_kev(json.dumps(kev).encode()).entities if t.key == "CVE-2026-1001"
    )
    advisory = {"advisories": [_advisory("ICSA-26-001-01", "CVE-2026-1001")], "likely": {}}
    advised = next(
        t for t in sk.read_ics(json.dumps(advisory).encode()).entities if t.key == "CVE-2026-1001"
    )
    assert listed.natural_id == advised.natural_id == "object:cve:CVE-2026-1001"
