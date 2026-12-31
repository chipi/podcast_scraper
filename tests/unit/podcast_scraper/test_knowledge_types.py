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
SELLS = replace(kt.REPLACED_BY, name="shop.sells", to_types=frozenset({"shop.gadget"}))


def _module(name: str = "shop", entities: Any = (GADGET,), relationships: Any = (SELLS,)) -> Any:
    return SimpleNamespace(
        name=name, entity_types=lambda: entities, relationship_types=lambda: relationships
    )


def test_a_modules_types_are_in_the_registry() -> None:
    found = kt.build([_module()])
    assert found.entity_types["shop.gadget"] is GADGET
    assert found.accepts("shop.sells", "product", "shop.gadget")
    assert not found.accepts("shop.sells", "product", "product")


@pytest.mark.parametrize(
    ("module", "says"),
    [
        (
            _module(entities=(replace(GADGET, name="gadget"),), relationships=()),
            "must start with 'shop.'",
        ),
        (
            _module(entities=(replace(GADGET, name="Shop.Gadget"),), relationships=()),
            "does not match",
        ),
        (
            _module(entities=(replace(GADGET, definition=" "),), relationships=()),
            "has no definition",
        ),
        (_module(entities=(replace(GADGET, examples=("one",)),), relationships=()), "two examples"),
        (
            _module(entities=(replace(GADGET, counter_examples=()),), relationships=()),
            "counter-example",
        ),
        (
            _module(entities=(replace(GADGET, origins=frozenset({"rumour"})),), relationships=()),
            "origin",
        ),
        (_module(entities=(GADGET, GADGET), relationships=()), "declared twice"),
        (_module(entities=()), "unknown kinds \\['shop.gadget'\\]"),
        (_module(relationships=(replace(SELLS, edge_class="odd"),)), "unknown edge class"),
        (_module(entities=(replace(GADGET, core=""),), relationships=()), "names no core type"),
        (
            _module(entities=(replace(GADGET, core="asset"),), relationships=()),
            "names no core type",
        ),
        (_module(relationships=(replace(SELLS, core="sells"),)), "unknown core 'sells'"),
        # A gadget is an offering: nothing is provided by one.
        (
            _module(
                relationships=(
                    replace(SELLS, core="provides", from_types=frozenset({"shop.gadget"})),
                )
            ),
            "provides does not run between these core types",
        ),
        (
            _module(
                relationships=(
                    replace(
                        SELLS,
                        core="kind_of",
                        from_types=frozenset({"company"}),
                        to_types=frozenset({"shop.gadget"}),
                    ),
                )
            ),
            "kind_of holds between two of one core type",
        ),
    ],
)
def test_a_types_declaration_is_complete_or_refused(module: Any, says: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=says):
        kt.build([module])


def test_every_shipped_type_extends_the_core_and_the_rules_read_the_core() -> None:
    found = kt.registry()
    assert all(t.core in kt.CORE_TYPES for t in found.entity_types.values())
    # What can harm: events, and conditions such as a vulnerability or a shortage.
    assert {n for n, t in found.entity_types.items() if t.harmful} == {
        "event.disaster",
        "event.rule",
        "event.shortage",
        "security.campaign",
        "security.weakness",
    }
    assert found.entity_types["security.weakness"].core == "condition"
    assert found.entity_types["security.malware"].core == "offering"
    assert found.entity_types["security.technique"].is_kind
    assert not found.entity_types["security.group"].is_kind
    # From what can harm to what it bears on, whichever way round the vertical declares it.
    assert {n for n, t in found.relationship_types.items() if t.bears_on} == {
        "event.hit",
        "event.limits",
        "event.short_of",
        "security.weakness_in",
        "security.went_through",
    }
    assert found.of_core("depends_on") == ("needs",)
    assert found.of_core("provides") == ("makes",) and found.of_core("uses") == ("security.uses",)
    # An inverse declaration is not read in the core's direction.
    assert found.of_core("has_condition") == ()
    assert found.relationship_types["kind_of"].keeps_apart
    # A relationship with ends refuses others: a product does not make a product.
    assert found.accepts("makes", "company", "product")
    assert not found.accepts("makes", "product", "product")
    assert found.accepts("security.uses", "security.group", "security.malware")
    assert not found.accepts("security.uses", "security.report", "security.malware")


def test_a_name_ends_where_it_ends() -> None:
    with pytest.raises(kt.TypeRegistryError, match="does not match"):
        kt.build([_module(entities=(replace(GADGET, name="shop.gadget\n"),), relationships=())])


def test_two_extensions_cannot_clash() -> None:
    other = _module(name="market", entities=(GADGET,), relationships=())
    with pytest.raises(kt.TypeRegistryError, match="must start with 'market.'"):
        kt.build([_module(), other])


def test_the_shipped_vocabulary_is_accepted_and_the_tables_hold_the_same_pattern() -> None:
    found = kt.registry()
    assert {"product", "security.technique", "security.weakness"} <= set(found.entity_types)
    assert set(security.STIX_KINDS.values()) <= set(found.entity_types)
    assert {*security.STIX_LINKS.values(), *security.STIX_REFS.values()} <= set(
        found.relationship_types
    )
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
    technique, malware = release.entities
    assert technique.natural_id == "object:stix:attack-pattern--1"
    assert (technique.entity_type, technique.label) == ("security.technique", "Phishing")
    assert technique.identifiers == (("mitre-attack", "T1566"),)
    assert technique.props["description"] == "By mail."
    assert malware.props["aliases"] == ["Crawly"]
    (link,) = release.relationships
    assert (link.type, link.from_key, link.to_key) == (
        "security.uses",
        MALWARE["id"],
        TECHNIQUE["id"],
    )
    assert release.version == "2026-01-03"
    assert not release.skipped


def test_a_retired_object_gives_up_its_number() -> None:
    release = security.read_stix(_bundle({**TECHNIQUE, "revoked": True}))
    assert release.entities[0].retired and release.entities[0].identifiers == ()


def test_a_number_written_in_a_name_is_read() -> None:
    named = _object("attack-pattern", 1, name="Impact / Encrypted [T1486] (ENT)")
    weak = _object("vulnerability", 2, name="CVE-2021-22205")
    release = security.read_stix(_bundle(named, weak))
    assert [t.identifiers for t in release.entities] == [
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
    assert {(k.type, k.props.get("word")) for k in release.relationships} == {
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
    product, weakness = release.entities
    assert (product.entity_type, product.label) == ("product", "Progress MOVEit Transfer")
    assert weakness.identifiers == (("cve", "CVE-2023-34362"),)
    assert [(k.from_key, k.type, k.to_key) for k in release.relationships] == [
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


def test_the_core_is_asked_for_every_relationship_and_not_only_where_ends_are_declared() -> None:
    """A type that declares no ends says nothing of them: the core still does."""
    types = kt.registry()
    # "kind of": two kinds of one core type.
    assert types.accepts("kind_of", "security.technique", "security.technique")
    assert types.accepts("kind_of", "product", "product")
    assert not types.accepts("kind_of", "security.technique", "product")
    assert not types.accepts("kind_of", "company", "company")
    # A dependence runs from an agent, an offering or a site, and never from an event.
    assert types.accepts("needs", "company", "product")
    assert types.accepts("needs", "product", "country")
    assert not types.accepts("needs", "security.campaign", "product")
    assert not types.accepts("needs", "company", "security.weakness")
    # One with no core parent is read by no core rule, and asked nothing.
    assert types.accepts("connected_to", "security.campaign", "country")


def test_the_shipped_vocabularies_are_extensions_of_this_tree() -> None:
    """They register through the extension interface, as an installed one does: nothing loads
    them by a module's name."""
    from podcast_scraper import extensions

    shipped = {e.name: e for e in extensions.load_extensions()}
    vocabularies = ("security", "event", "report")
    assert set(vocabularies) <= set(shipped)
    assert all(f"podcast_scraper.{n}_knowledge" in extensions._IN_TREE for n in vocabularies)
    # The asset inventory is one too, and declares no types of its own.
    assert not shipped["assets"].entity_types() and shipped["assets"].database is not None
    assert shipped["security"].vocabulary_version == "1"
    assert len(shipped["security"].competency_questions) == 6
    assert "cisa-kev" in shipped["security"].dataset_readers
    assert "security.technique" in kt.registry().entity_types
    assert kt.registry().version == "core/1 event/1 security/1"
    # With none installed, only the platform's own types are there.
    with extensions.use_extensions([]):
        bare = kt.registry()
        assert set(bare.entity_types) == {"product", "company", "country"}
        assert bare.version == "core/1" and kt.competency_questions() == {}
    assert "security.technique" in kt.registry().entity_types
