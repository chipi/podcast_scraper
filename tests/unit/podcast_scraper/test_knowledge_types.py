"""The registry of kinds and link types, and the readers of the security vocabulary."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from podcast_scraper import knowledge_types as kt, security_knowledge as security
from podcast_scraper.db import schema
from podcast_scraper.knowledge_data import UnreadableDataset

pytestmark = pytest.mark.unit

GADGET = replace(kt.PRODUCT, name="shop.gadget")
SELLS = replace(kt.REPLACED_BY, name="shop.sells", to_kinds=frozenset({"shop.gadget"}))


def _module(name: str = "shop", things: Any = (GADGET,), links: Any = (SELLS,)) -> Any:
    return SimpleNamespace(name=name, thing_types=lambda: things, link_types=lambda: links)


def test_a_modules_types_are_in_the_registry() -> None:
    found = kt.build([_module()])
    assert found.things["shop.gadget"] is GADGET
    assert found.accepts("shop.sells", "product", "shop.gadget")
    assert not found.accepts("shop.sells", "product", "product")


@pytest.mark.parametrize(
    ("module", "says"),
    [
        (_module(things=(replace(GADGET, name="gadget"),), links=()), "must start with 'shop.'"),
        (_module(things=(replace(GADGET, name="Shop.Gadget"),), links=()), "does not match"),
        (_module(things=(replace(GADGET, definition=" "),), links=()), "has no definition"),
        (_module(things=(replace(GADGET, examples=("one",)),), links=()), "two examples"),
        (_module(things=(replace(GADGET, counter_examples=()),), links=()), "counter-example"),
        (_module(things=(replace(GADGET, origins=frozenset({"rumour"})),), links=()), "origin"),
        (_module(things=(GADGET, GADGET), links=()), "declared twice"),
        (_module(things=()), "unknown kinds \\['shop.gadget'\\]"),
        (_module(links=(replace(SELLS, edge_class="odd"),)), "unknown edge class"),
    ],
)
def test_a_types_declaration_is_complete_or_refused(module: Any, says: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=says):
        kt.build([module])


def test_a_name_ends_where_it_ends() -> None:
    with pytest.raises(kt.TypeRegistryError, match="does not match"):
        kt.build([_module(things=(replace(GADGET, name="shop.gadget\n"),), links=())])


def test_two_extensions_cannot_clash() -> None:
    other = _module(name="market", things=(GADGET,), links=())
    with pytest.raises(kt.TypeRegistryError, match="must start with 'market.'"):
        kt.build([_module(), other])


def test_the_shipped_vocabulary_is_accepted_and_the_tables_hold_the_same_pattern() -> None:
    found = kt.registry()
    assert {"product", "security.technique", "security.weakness"} <= set(found.things)
    assert set(security.STIX_KINDS.values()) <= set(found.things)
    assert {*security.STIX_LINKS.values(), *security.STIX_REFS.values()} <= set(found.links)
    assert schema._TYPE_NAME == kt.NAME_PATTERN


def _bundle(*objects: dict[str, Any]) -> bytes:
    return json.dumps({"type": "bundle", "id": "bundle--1", "objects": list(objects)}).encode()


def _object(kind: str, n: int, **fields: Any) -> dict[str, Any]:
    return {"type": kind, "id": f"{kind}--{n}", "modified": f"2026-01-0{n}T00:00:00Z", **fields}


def _numbered(source: str, value: str) -> list[dict[str, str]]:
    return [{"source_name": source, "external_id": value, "url": "https://example.org/x"}]


TECHNIQUE = _object(
    "attack-pattern",
    1,
    name="Phishing",
    description="By [mail](https://example.org).(Citation: A)",
    external_references=_numbered("mitre-attack", "T1566"),
)
MALWARE = _object("malware", 2, name="Wormy", x_mitre_aliases=["Wormy", "Crawly"])


def _uses(**fields: Any) -> dict[str, Any]:
    said = {
        "relationship_type": "uses",
        "source_ref": MALWARE["id"],
        "target_ref": TECHNIQUE["id"],
    }
    return _object("relationship", 3, **{**said, **fields})


def test_a_bundle_becomes_things_and_links() -> None:
    release = security.read_stix(_bundle(TECHNIQUE, MALWARE, _uses()))
    technique, malware = release.things
    assert technique.natural_id == "object:stix:attack-pattern--1"
    assert (technique.kind, technique.label) == ("security.technique", "Phishing")
    assert technique.identifiers == (("mitre-attack", "T1566"),)
    assert technique.props["description"] == "By mail."
    assert malware.props["aliases"] == ["Crawly"]
    (link,) = release.links
    assert (link.type, link.from_key, link.to_key) == (
        "security.uses",
        MALWARE["id"],
        TECHNIQUE["id"],
    )
    assert release.version == "2026-01-03"
    assert not release.skipped


def test_a_retired_object_gives_up_its_number() -> None:
    release = security.read_stix(_bundle({**TECHNIQUE, "revoked": True}))
    assert release.things[0].retired and release.things[0].identifiers == ()


def test_a_number_written_in_a_name_is_read() -> None:
    named = _object("attack-pattern", 1, name="Impact / Encrypted [T1486] (ENT)")
    weak = _object("vulnerability", 2, name="CVE-2021-22205")
    release = security.read_stix(_bundle(named, weak))
    assert [t.identifiers for t in release.things] == [
        (("mitre-attack", "T1486"),),
        (("cve", "CVE-2021-22205"),),
    ]


def test_what_is_left_out_is_counted_and_an_unknown_word_is_kept() -> None:
    release = security.read_stix(
        _bundle(
            TECHNIQUE,
            MALWARE,
            _object("marking-definition", 4),
            _uses(target_ref="tool--9"),
            {**_uses(relationship_type="beats"), "id": "relationship--8"},
            _object("report", 5, name="R", object_refs=[MALWARE["id"], "relationship--3"]),
        )
    )
    assert release.skipped["object marking-definition"] == 1
    assert release.skipped["link to an object the bundle does not hold as a thing"] == 1
    assert sum(release.skipped.values()) == 3
    assert {(k.type, k.props.get("word")) for k in release.links} == {
        ("security.related_to", "beats"),
        ("security.covers", None),
    }


@pytest.mark.parametrize("raw", [b"<stix:STIX_Package/>", b"{}", b'{"type":"bundle","objects":[]}'])
def test_a_file_that_is_no_bundle_is_refused(raw: bytes) -> None:
    with pytest.raises(UnreadableDataset):
        security.read_stix(raw)


def test_the_exploited_list_ties_a_weakness_to_its_product() -> None:
    row = {
        "cveID": "CVE-2023-34362",
        "vendorProject": "Progress",
        "product": "MOVEit Transfer",
        "vulnerabilityName": "Progress MOVEit Transfer SQL Injection Vulnerability",
    }
    raw = json.dumps(
        {"catalogVersion": "2026.12.29", "vulnerabilities": [row, {"cveID": "CVE-2020-1"}]}
    )
    release = security.read_kev(raw.encode())
    product, weakness = release.things
    assert (product.kind, product.label) == ("product", "Progress MOVEit Transfer")
    assert weakness.identifiers == (("cve", "CVE-2023-34362"),)
    assert [(k.from_key, k.type, k.to_key) for k in release.links] == [
        ("CVE-2023-34362", "security.weakness_in", "progress|moveit transfer")
    ]
    assert sum(release.skipped.values()) == 1


def test_every_known_dataset_names_its_licence_and_credit() -> None:
    from podcast_scraper.knowledge_cli import known

    for name, (_, spec) in known().items():
        assert spec.licence and spec.credit_text and spec.url.startswith("https://"), name


def test_the_registry_is_built_again_when_the_modules_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Held by the modules themselves: a freed module's address is given to the next one."""
    from podcast_scraper import knowledge_types as kt

    built: list[int] = []
    real = kt.build
    monkeypatch.setattr(kt, "build", lambda found: built.append(len(found)) or real(found))
    first = kt.modules()
    monkeypatch.setattr(kt, "modules", lambda: list(first))
    monkeypatch.setattr(kt, "_built", None)
    assert kt.registry() is kt.registry() and built == [len(first)]
    monkeypatch.setattr(kt, "modules", lambda: list(first[:-1]))
    assert kt.registry() is kt.registry() and built == [len(first), len(first) - 1]
    swapped = [*first[:-2], first[-1]]
    monkeypatch.setattr(kt, "modules", lambda: list(swapped))
    kt.registry()
    assert built == [len(first), len(first) - 1, len(first) - 1]
