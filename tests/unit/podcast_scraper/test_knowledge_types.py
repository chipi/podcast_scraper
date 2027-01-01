"""The registry of kinds and link types, and the readers of the security vocabulary."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from podcast_scraper import knowledge_mappings, knowledge_types as kt, ontology
from podcast_scraper.db import schema
from podcast_scraper.knowledge_data import UnreadableDataset
from podcast_scraper.modules.security import readers as security
from tests.unit.podcast_scraper._held_to_mapping import held_to_mapping  # noqa: F401

pytestmark = pytest.mark.unit

#: The core and the platform's own types, which every other module stands on.
BASE = [m for m in ontology.seed() if m.name in (kt.CORE, kt.PLATFORM)]
_SHIPPED = kt.build(ontology.seed())
GADGET = replace(_SHIPPED.entity_types["product"], name="shop.gadget")
SELLS = replace(
    _SHIPPED.relationship_types["replaced_by"],
    name="shop.sells",
    to_types=frozenset({"shop.gadget"}),
)


def _module(name: str = "shop", entities: Any = (GADGET,), relationships: Any = (SELLS,)) -> Any:
    return kt.Module(
        name=name, version="1", entity_types=tuple(entities), relationship_types=relationships
    )


def _built(*modules: Any) -> kt.Registry:
    return kt.build([*BASE, *modules])


def test_a_modules_types_are_in_the_registry() -> None:
    found = _built(_module())
    assert found.entity_types["shop.gadget"] == GADGET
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
        _built(module)


def test_every_shipped_type_extends_the_core_and_the_rules_read_the_core() -> None:
    found = kt.registry()
    assert all(t.core in found.core_types for t in found.entity_types.values())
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
    assert not found.accepts("security.uses", "security.analysis", "security.malware")


def test_a_name_ends_where_it_ends() -> None:
    with pytest.raises(kt.TypeRegistryError, match="does not match"):
        _built(_module(entities=(replace(GADGET, name="shop.gadget\n"),), relationships=()))


def test_two_extensions_cannot_clash() -> None:
    other = _module(name="market", entities=(GADGET,), relationships=())
    with pytest.raises(kt.TypeRegistryError, match="must start with 'market.'"):
        _built(_module(), other)


def test_the_shipped_vocabulary_is_accepted_and_the_tables_hold_the_same_pattern() -> None:
    found = kt.registry()
    assert {"product", "security.technique", "security.weakness"} <= set(found.entity_types)
    # What each reader's mapping maps to is a type the ontology holds.
    for mapping in knowledge_mappings.seed():
        assert mapping.entity_types_stated <= set(found.entity_types), mapping.name
        assert mapping.relationship_types_stated <= set(found.relationship_types), mapping.name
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


def test_the_shipped_verticals_are_modules_that_bring_their_readers_and_their_data() -> None:
    """A vertical is a module: it registers through the extension interface, as an installed one
    does, and brings its readers as code and its ontology, mappings and sources as data files of
    its own package. No module declares a type in code."""
    from podcast_scraper import extensions

    shipped = {e.name: e for e in extensions.load_extensions()}
    vocabularies = ("security", "event")
    assert set(vocabularies) <= set(shipped)
    assert all(f"podcast_scraper.modules.{n}" in extensions._IN_TREE for n in vocabularies)
    # Each brings its data as files of its own package: the platform ships none for it.
    for n in vocabularies:
        module = shipped[n]
        assert len(module.ontology) == 1 and len(module.mappings) == 1 and len(module.sources) == 1
    assert [m.name for m in ontology.shipped()] == ["core", "platform"]
    assert shipped["assets"].database is not None
    assert "cisa-kev" in shipped["security"].dataset_readers
    assert not any(hasattr(e, "entity_types") for e in shipped.values())
    ontology.forget()
    before = kt.registry()
    assert "security.technique" in before.entity_types
    assert before.version == "core/1 platform/1 event/1 security/1"
    # A vertical's types come with the vertical, as data: with no module installed, an
    # installation that was never filled knows the core and the platform's own types only. (One
    # that was filled keeps what its database holds.)
    with extensions.use_extensions([]):
        ontology.forget()
        bare = kt.registry()
        assert set(bare.entity_types) == {"product", "company", "country"}
        assert bare.version == "core/1 platform/1" and "exposure" in bare.rules
    ontology.forget()


def test_the_routes_of_reference_knowledge_ask_for_an_admin() -> None:
    """The ontology, the datasets and what they state are an admin's, reads included, as the
    events and the inventory are."""
    from podcast_scraper.server import app_operator_guard as guard

    for path in (
        "/api/knowledge/types",
        "/api/knowledge/facts",
        "/api/attacks",
        "/api/assets/map",
        # The same entities, read through the graph engine.
        "/api/graph/presets/slice.reference",
        "/api/graph/reference/catalogue",
    ):
        assert guard.is_operator_path(path), path
    assert not guard.is_operator_path("/api/knowledgeable")
    # The rest of the graph API stays every signed-in person's.
    assert not guard.is_operator_path("/api/graph/presets/slice.recent")
    assert not guard.is_operator_path("/api/graph/presets/slice.references")
    assert not guard.is_operator_path("/api/graph/catalogue")


def test_the_types_route_says_which_properties_each_type_carries() -> None:
    """Studio shows an entity's and a relationship's properties by what this route says of
    their type: it keeps no list of a module's properties."""
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.server.routes.knowledge import knowledge_types

    ontology.forget()
    got = knowledge_types(_viewer=Viewer.ADMIN)
    group = next(t for t in got["entity_types"] if t["name"] == "security.group")
    role = next(p for p in group["properties"] if p["name"] == "role")
    assert role == {
        "name": "role",
        "label": "Role",
        "kind": "text",
        "definition": "What its source says it is among attackers, such as an access broker.",
    }
    assert {"number", "url", "description", "aliases"} <= {p["name"] for p in group["properties"]}
    exploits = next(t for t in got["relationship_types"] if t["name"] == "security.exploits")
    assert {p["name"]: p["kind"] for p in exploits["properties"]}["references"] == "links"
    # The hints and the derived statement are no types of the ontology: they declare nothing.
    assert "properties" not in next(
        t for t in got["relationship_types"] if t["name"] == "potentially_affects"
    )


def test_the_types_route_says_how_each_type_is_drawn_and_gives_its_icon() -> None:
    """Studio keeps no table of looks and no folder of icons: the route says each type's look as
    its module declares it. A drawing comes with the look, for the viewer to colour; a picture
    that is complete in itself is asked for by the hash of its content, and kept for good."""
    import hashlib

    from fastapi import HTTPException

    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.server.routes.knowledge import knowledge_icon, knowledge_types

    ontology.forget()
    got = knowledge_types(_viewer=Viewer.ADMIN)
    looks = {t["name"]: t["look"] for t in got["entity_types"]}
    assert all(looks.values())
    group = looks["security.group"]
    assert {k: group[k] for k in ("colour", "border", "shape", "size")} == {
        "colour": "#8c2f5b",
        "border": "#591a38",
        "shape": "ellipse",
        "size": 38,
    }
    assert group["icon"]["form"] == "whole" and group["icon"]["media"] == "image/png"
    assert "svg" not in group["icon"]
    answer = knowledge_icon(group["icon"]["sha"], _viewer=Viewer.ADMIN)
    assert answer.media_type == "image/png" and answer.body[:4] == b"\x89PNG"
    assert hashlib.sha256(answer.body).hexdigest() == group["icon"]["sha"]
    assert answer.headers["cache-control"] == "private, max-age=31536000, immutable"
    policy = answer.headers["content-security-policy"]
    assert policy.startswith("default-src 'none'") and "sandbox" in policy
    assert "form-action 'none'" in policy
    # Whose picture it is goes with the look: the licence of the STIX icons asks for it.
    assert group["icon"]["credit"].startswith("STIX icons by Bret Jordan")
    assert "CC BY-SA 4.0" in group["icon"]["credit"]
    assert all(look["icon"]["credit"] for look in looks.values())
    assert all(b["icon"]["credit"] for b in got["looks_by_id"])
    # Lines are given as the drawing itself.
    disaster = looks["event.disaster"]["icon"]
    assert disaster["form"] == "lines" and disaster["svg"].lstrip().startswith("<")
    assert looks["security.detection"]["icon"] == {
        **looks["security.detection"]["icon"],
        "form": "on_disc",
        "disc": "42.5",
    }
    by_id = got["looks_by_id"]
    assert by_id[-1]["id_prefix"] == "object:stix:" and len(by_id) == 28
    tactic = next(b for b in by_id if b["id_prefix"] == "object:stix:x-mitre-tactic--")
    assert tactic["shape"] == "round-rectangle" and tactic["icon"]["form"] == "whole"
    with pytest.raises(HTTPException) as refused:
        knowledge_icon("0" * 64, _viewer=Viewer.ADMIN)
    assert refused.value.status_code == 404
