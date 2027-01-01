"""The ontology as data: what a module's file may say, and what is built from the shipped ones."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import knowledge_types as kt, ontology

pytestmark = pytest.mark.unit

SHOP = """
module: shop
version: '1'
title: A shop
entity_types:
- name: shop.gadget
  core: offering
  label: Gadget
  plural: Gadgets
  definition: A thing a shop sells.
  is_not: The shop.
  same_when: The shop gives both one number.
  examples: [a kettle, a lamp]
  counter_examples: [the shop itself]
  origins: [reference]
relationship_types:
- name: shop.sells
  core: provides
  label: sells
  inverse_label: is sold by
  edge_class: structural
  definition: The company offers the gadget for sale.
  is_not: That it makes it.
  from_types: [company]
  to_types: [shop.gadget]
  origins: [reference]
questions:
- number: 1
  question: Who sells this gadget?
  closed: false
  gap: No source is read yet.
"""


def test_the_shipped_modules_are_the_core_the_platforms_own_and_one_for_each_vertical() -> None:
    """The platform ships the core and its own types. Each vertical's module comes with the
    vertical, from a file in its own package."""
    assert [m.name for m in ontology.shipped()] == ["core", "platform"]
    shipped = ontology.seed()
    assert [m.name for m in shipped] == ["core", "platform", "event", "security"]
    core = shipped[0]
    assert len(core.core_types) == 9 and len(core.core_relationships) == 16
    assert not core.entity_types and not core.relationship_types
    assert {c.name for c in core.core_types if c.harmful} == {"event", "condition"}
    assert {c.name: c.harm_at for c in core.core_relationships if c.harm_at} == {
        "affects": "from",
        "has_condition": "to",
    }
    assert {c.name for c in core.core_relationships if c.same_core_type} >= {"kind_of", "part_of"}
    found = kt.build(shipped)
    assert len(found.entity_types) == 21 and len(found.relationship_types) == 23
    assert found.version == "core/1 platform/1 event/1 security/1"
    assert sorted(found.questions) == ["event", "security"]
    assert found.modules == {"core": "1", "platform": "1", "event": "1", "security": "1"}


def test_a_module_is_read_from_its_text_and_builds_on_the_core() -> None:
    shop = ontology.parse(SHOP, "shop.yaml")
    assert (shop.name, shop.version, shop.title) == ("shop", "1", "A shop")
    assert shop.entity_types[0].origins == frozenset({"reference"})
    assert shop.entity_types[0].examples == ("a kettle", "a lamp")
    assert shop.questions[0].gap == "No source is read yet."
    assert shop.sha256 and shop.sha256 == ontology.parse(SHOP).sha256
    found = kt.build([*ontology.seed(), shop])
    assert found.accepts("shop.sells", "company", "shop.gadget")
    assert not found.accepts("shop.sells", "product", "shop.gadget")
    assert found.version == "core/1 platform/1 event/1 security/1 shop/1"
    assert found.of_core("provides") == ("makes", "shop.sells")


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("version: '1'", "names no module or no version"),
        ("module: shop", "names no module or no version"),
        ("- one\n- two", "names no module or no version"),
        ("module: [", "is not YAML"),
        ("module: shop\nversion: 1\ntypes: []", "unknown types"),
        ("module: shop\nversion: 1\nentity_types: one", "entity_types is a list of entries"),
        (SHOP.replace("  core: offering\n", "  core: offering\n  colour: red\n"), "unknown colour"),
        # What follows from the core is worked out, and a module may not say it.
        (
            SHOP.replace("  core: offering\n", "  core: offering\n  harmful: true\n"),
            "unknown harmful",
        ),
        (
            SHOP.replace("  core: provides\n", "  core: provides\n  bears_on: true\n"),
            "unknown bears_on",
        ),
        (SHOP.replace("  label: Gadget\n", ""), "label"),
    ],
)
def test_a_module_that_says_what_it_may_not_is_refused_by_name(text: str, says: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=says):
        ontology.parse(text, "shop.yaml")


def test_what_can_harm_and_what_it_bears_on_follow_from_the_core() -> None:
    """Change the core's word and the registry follows: nothing in code names the types."""
    shipped = ontology.seed()
    text = (Path(ontology.__file__).parent / "core.yaml").read_text("utf-8")
    assert text.count("harm_at: to") == 1
    calm = ontology.parse(text.replace("harm_at: to", "harm_at: ''"))
    found = kt.build([calm, *shipped[1:]])
    assert "security.weakness_in" not in {
        n for n, t in found.relationship_types.items() if t.bears_on
    }
    assert "event.hit" in {n for n, t in found.relationship_types.items() if t.bears_on}
    with pytest.raises(kt.TypeRegistryError, match="not well declared"):
        kt.build([ontology.parse(text.replace("harm_at: to", "harm_at: sideways")), *shipped[1:]])


def test_a_module_is_given_once_and_stands_on_the_core() -> None:
    shipped = ontology.seed()
    with pytest.raises(kt.TypeRegistryError, match="given twice"):
        kt.build([*shipped, shipped[-1]])
    with pytest.raises(kt.TypeRegistryError, match="names no core type"):
        kt.build(shipped[1:])


def test_a_process_with_no_database_reads_what_an_installation_is_filled_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ontology.forget()
    asked: list[int] = []
    monkeypatch.setattr(ontology, "_from_database", lambda: asked.append(1))
    first = ontology.current()
    assert first == kt.build(ontology.seed()) and ontology.current() is first and asked == [1]
    # What the database holds is what is read, once it holds something.
    shop = kt.build([*ontology.seed(), ontology.parse(SHOP)])
    monkeypatch.setattr(ontology, "_from_database", lambda: shop)
    assert ontology.current() is first
    ontology.forget()
    assert ontology.current() is shop and kt.registry() is shop
    ontology.forget()


# --- What an independent review found (2027-01-01), each held by a test. ---


@pytest.mark.parametrize(
    ("text", "says"),
    [
        # YAML reads 1.10 as the number 1.1: a version is written in quotes, or is a whole number.
        (SHOP.replace("version: '1'", "version: 1.10"), "version"),
        (SHOP.replace("version: '1'", "version: 2-acme"), "version"),
        (SHOP.replace("version: '1'", "version: 'one'"), "version"),
        (SHOP.replace("examples: [a kettle, a lamp]", "examples: abc"), "examples"),
        (SHOP.replace("  label: Gadget\n", "  label:\n"), "label"),
        (SHOP.replace("  core: offering\n", "  core: [offering]\n"), "core"),
        (SHOP.replace("  closed: false\n", "  closed: perhaps\n"), "closed"),
        (SHOP.replace("- number: 1\n", "- number: one\n"), "number"),
    ],
)
def test_a_value_of_the_wrong_form_is_refused_by_name(text: str, says: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=says):
        ontology.parse(text, "shop.yaml")


def test_a_whole_number_is_a_version_and_versions_are_ordered_as_numbers() -> None:
    assert ontology.parse(SHOP.replace("version: '1'", "version: 3")).version == "3"
    assert ontology.parse(SHOP.replace("version: '1'", "version: '1.10'")).version == "1.10"
    assert ontology._number("1.10") > ontology._number("1.9") > ontology._number("1")


def test_no_second_module_redeclares_the_core_and_a_question_has_one_number() -> None:
    shipped = ontology.seed()
    again = "module: shop\nversion: 1\ncore_types:\n- name: event\n  definition: Ours.\n"
    with pytest.raises(kt.TypeRegistryError, match="core type 'event' is declared twice"):
        kt.build([*shipped, ontology.parse(again)])
    again = "module: shop\nversion: 1\ncore_relationships:\n- name: affects\n"
    with pytest.raises(kt.TypeRegistryError, match="core relationship 'affects' is declared twice"):
        kt.build([*shipped, ontology.parse(again)])
    twice = SHOP + "- number: 1\n  question: And who buys it?\n  closed: false\n  gap: Nobody.\n"
    with pytest.raises(kt.TypeRegistryError, match="question 1 of 'shop' is given twice"):
        kt.build([*shipped, ontology.parse(twice)])


def test_a_release_can_say_which_version_of_every_module_it_was_read_under() -> None:
    """The platform's own types are a module with a version of its own, and so are named."""
    shipped = ontology.seed()
    assert kt.build(shipped).version == "core/1 platform/1 event/1 security/1"
    later = [replace(m, version="2") if m.name == kt.PLATFORM else m for m in shipped]
    assert kt.build(later).version == "core/1 platform/2 event/1 security/1"


#: The text of each shipped module, by its version. A changed file with the old version would be
#: refused by every installation that holds the old one: raise the version, then this.
SHIPPED = {
    ("core", "1"): "2277395f851ed5d0a3a92e36ca41f6aa9a8cb5cff3a37544b2b03e602c937a59",
    ("platform", "1"): "49a389f9059a1a6196ba667c6731c7d56c71bf655252f733693f88dbc82e08b5",
    ("event", "1"): "dd3785b9acaa2b1ca423f29ab1fc564f852095504354c59cc1059ebdec5e685f",
    ("security", "1"): "5b6141f3f80194396cf02da3bc0dabc26e2453e2bda32c18950483e0dc59d544",
}


def test_a_shipped_module_that_changes_carries_a_new_version() -> None:
    assert {(m.name, m.version): m.sha256 for m in ontology.seed()} == SHIPPED


#: The first sixteen characters of what each shipped mapping says, by its version.
MAPPINGS = {
    ("fda-shortages", "1"): "45997bcf74b37024",
    ("usgs-earthquakes", "1"): "a7a64b588b4e168a",
    ("gdacs", "1"): "81d666c2992291dc",
    ("nhc-storms", "1"): "923a144570b5d93e",
    ("us-export-rules", "1"): "442c1815ce733b2f",
    ("stix", "1"): "0167e3209c595769",
    ("cisa-kev", "1"): "92553eacaf038421",
    ("nvd", "1"): "a92f70ac0ccd63c9",
    ("osv", "1"): "94593b6ed9f94ab2",
    ("cisa-ics", "1"): "927ff62925e087d5",
    ("misp-actors", "1"): "29d39bdf52c4ca00",
    ("ransomware-matrix", "1"): "3c0aa7c3bb08d7d7",
    ("attack-flow", "1"): "7c5bef30be521272",
    ("malpedia", "1"): "cda04a8474db26f6",
    ("orkl", "1"): "cc2e57ec2257f4d2",
}


def test_a_shipped_mapping_that_changes_carries_a_new_version() -> None:
    """As for the modules: an installation that holds the old text under the same version is
    refused the new one."""
    from podcast_scraper import knowledge_mappings as km

    assert {(m.name, m.version): m.sha256[:16] for m in km.seed()} == MAPPINGS


def test_no_python_file_of_the_package_declares_a_type() -> None:
    root = Path(kt.__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text("utf-8")
        for word in ("EntityType(", "RelationshipType(", "CompetencyQuestion(", "CoreType("):
            if word in text and path.name != "knowledge_types.py":
                found.append(f"{path.relative_to(root)}: {word}")
    assert found == []


def test_an_extension_brings_its_module_as_a_file(tmp_path: Path) -> None:
    from podcast_scraper import extensions

    file = tmp_path / "shop.yaml"
    file.write_text(SHOP, "utf-8")
    with extensions.use_extensions([extensions.Extension(name="shop", ontology=(file,))]):
        names = [m.name for m in ontology.seed()]
        assert names == ["core", "platform", "shop"]
        assert "shop.gadget" in kt.build(ontology.seed()).entity_types


def test_a_database_that_cannot_be_read_keeps_the_ontology_it_gave_last(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A fault is no reason to swap an installation's ontology for the shipped one."""
    from podcast_scraper.db import engines

    shop = kt.build([*ontology.seed(), ontology.parse(SHOP)])

    class Broken:
        def connect(self) -> None:
            raise RuntimeError("the database went away")

    ontology.forget()
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: Broken())
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: Broken())
    # Nothing read yet: the shipped modules, and it is said aloud.
    with caplog.at_level("WARNING"):
        assert "shop.gadget" not in ontology.current().entity_types
    assert "ontology" in caplog.text and "went away" in caplog.text
    # Read once, then the fault: what was read stays.
    ontology.forget()
    monkeypatch.setattr(ontology, "_from_database", lambda: shop)
    assert ontology.current() is shop
    monkeypatch.undo()
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: Broken())
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: Broken())
    # Set, not patched: a patch would put the kept ontology back when the test ends.
    ontology._kept = (0.0, shop, True)
    try:
        assert ontology.current() is shop
    finally:
        ontology.forget()


def test_a_write_reads_the_ontology_it_is_checked_against() -> None:
    """Inside a transaction that has just changed the ontology, another connection sees the old
    one: whoever writes names the registry, and everything it calls reads that one."""
    shop = kt.build([*ontology.seed(), ontology.parse(SHOP)])
    before = kt.registry()
    with ontology.within(shop):
        assert kt.registry() is shop and ontology.current() is shop
        with ontology.within(before):
            assert kt.registry() is before
        assert kt.registry() is shop
    assert kt.registry() is before


def test_the_rule_exposure_is_declared_in_the_core_and_the_code_reads_it() -> None:
    """Its levels and the core relationship each follows are data: the code names none."""
    from podcast_scraper.db import exposure

    shipped = ontology.seed()
    rule = kt.build(shipped).rules["exposure"]
    assert (rule.says, rule.steps) == ("potentially affects", 1)
    assert [(lv.name, lv.core) for lv in rule.levels] == [
        ("dependent", "depends_on"),
        ("provider", "provides"),
        ("kind", "kind_of"),
    ]
    assert rule.core_of("provider") == "provides"
    with pytest.raises(kt.TypeRegistryError, match="has no level 'cousin'"):
        rule.core_of("cousin")
    text = (Path(exposure.__file__)).read_text("utf-8")
    for named in ('of_core("depends_on")', 'of_core("provides")', 'of_core("kind_of")', "LEVELS ="):
        assert named not in text
    # Another order of the levels, or another relationship to follow, is a change of the module.
    core = shipped[0]
    turned = replace(core, rules=(replace(rule, levels=tuple(reversed(rule.levels))),))
    with ontology.within(kt.build([turned, *shipped[1:]])):
        assert exposure.levels() == ("kind", "provider", "dependent")
        # Whoever is reached at two levels is told at the one the rule lists first.
        said_by: Any = None
        need = exposure.Need("Acme", "org:acme", "Widget", 7, (), said_by, "")
        index = exposure.Index()
        index.add(need)
        through: Any = {7: None}
        struck = exposure.Struck(7, "Widget", {}, through)
        assert [level for _n, level, _t in index.at_risk(struck)] == ["kind"]
    index = exposure.Index()
    index.add(need)
    assert [level for _n, level, _t in index.at_risk(struck)] == ["dependent"]
    said = "the code names a level in the wrong place"
    assert '"dependent"' not in text.split("def at_risk")[1].split("reached")[0], said
    assert 'level != "dependent"' not in text
    assert exposure.levels() == ("dependent", "provider", "kind")
    # The code knows the rule, its three levels and its one step by name: a module says in which
    # order they come, which relationship each follows, and in which words it is told.
    renamed = (replace(rule.levels[0], name="user"), *rule.levels[1:])
    for bad, why in (
        (replace(rule, levels=()), "not well declared"),
        (replace(rule, steps=0), "not well declared"),
        (replace(rule, levels=(replace(rule.levels[0], core="befriends"),)), "befriends"),
        (replace(rule, levels=(rule.levels[0], rule.levels[0])), "declared twice"),
        (replace(rule, levels=renamed), "has the levels dependent, provider, kind"),
        (replace(rule, levels=rule.levels[:2]), "has the levels dependent, provider, kind"),
        (replace(rule, steps=2), "and 1 step"),
        (replace(rule, says=" "), "says in which words"),
        (replace(rule, name="contagion"), "no code works out a rule 'contagion'"),
    ):
        with pytest.raises(kt.TypeRegistryError, match=why):
            kt.build([replace(core, rules=(bad,)), *shipped[1:]])
    with pytest.raises(kt.TypeRegistryError, match="a rule has a name, a definition and levels"):
        ontology.parse("module: shop\nversion: 1\nrules:\n- name: odd\n")
    with ontology.within(kt.build([replace(core, rules=()), *shipped[1:]])):
        with pytest.raises(RuntimeError, match="declares no rule 'exposure'"):
            exposure.levels()


PROPS = """
properties:
- {type: shop.gadget, name: colour, label: Colour, kind: text, definition: What it looks like.}
- {type: shop.sells, name: price, label: Price, kind: number}
- {type: shop.*, name: shelf, label: Shelf, kind: text}
"""


def _with(module: str) -> kt.Registry:
    return kt.build([*ontology.shipped(), ontology.parse(module, "shop.yaml")])


def test_a_module_declares_the_properties_of_its_types() -> None:
    """What a source may say of an entity or of a relationship is declared with its type: the
    words for it and the kind of its value. A surface shows it by that, with no list of its own.
    A type carries what it declares, then what its module declares for all its types, then what
    the core declares for any type."""
    found = _with(SHOP + PROPS)
    gadget = found.properties_of("shop.gadget")
    assert [p.name for p in gadget][:2] == ["colour", "shelf"]
    assert {"number", "url", "description", "aliases"} <= {p.name for p in gadget}
    assert gadget[0] == kt.Property(
        "colour", "Colour", "shop.gadget", "text", "What it looks like."
    )
    assert [p.name for p in found.properties_of("shop.sells")][:2] == ["price", "shelf"]
    # Every property of the core says what the platform uses it for.
    core = found.properties[""]
    assert len(core) == 18 and all(p.used_for for p in core)
    assert {p.kind for p in core} <= set(kt.PROPERTY_KINDS)
    # Which property dates an event is declared too: the core's first, then the type's own.
    dated = _with(
        SHOP
        + PROPS
        + "- {type: shop.gadget, name: sold_on, label: Sold on, kind: day, role: event_day}\n"
    )
    assert [p.name for p in dated.event_days("shop.gadget")] == ["known_on", "sold_on"]
    assert [p.name for p in kt.registry().event_days("security.weakness")] == [
        "known_on",
        "listed_on",
        "last_seen",
    ]
    # A type of another module, or none, carries the core's only.
    assert {p.name for p in found.properties_of("country")} == {p.name for p in core}
    # A name that stands nearer is read as the nearer one says.
    nearer = _with(SHOP + PROPS + "- {type: shop.gadget, name: number, label: Article number}\n")
    assert next(p for p in nearer.properties_of("shop.gadget") if p.name == "number").label == (
        "Article number"
    )
    assert sum(p.name == "number" for p in nearer.properties_of("shop.gadget")) == 1


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("- {type: shop.gadget, name: Colour, label: Colour}", "a name of small letters"),
        ("- {type: shop.gadget, name: colour, label: ' '}", "a name of small letters and a label"),
        ("- {type: shop.gadget, name: colour, label: Colour, kind: shade}", "its kind is one of"),
        ("- {type: shop.nothing, name: colour, label: Colour}", "no such entity type"),
        ("- {type: product, name: colour, label: Colour}", "those of its own types"),
        ("- {type: security.*, name: colour, label: Colour}", "those of its own types"),
        ("- {name: colour, label: Colour}", "only the core declares one for any type"),
        (
            "- {type: shop.gadget, name: colour, label: Colour}\n"
            "- {type: shop.gadget, name: colour, label: Shade}",
            "is declared twice",
        ),
        ("- {type: shop.gadget, name: colour, label: Colour, shown: true}", "unknown shown"),
        ("- {type: shop.gadget, name: colour, label: Colour, role: title}", "its role is one of"),
        ("- {type: shop.gadget, name: made, label: Made, role: event_day}", "of the kind day"),
        ("- {type: platform.*, name: colour, label: Colour}", "those of its own types"),
    ],
)
def test_a_property_that_does_not_hold_together_is_refused(line: str, why: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=why):
        _with(SHOP + "properties:\n" + line + "\n")


def test_every_property_the_shipped_types_carry_is_one_a_surface_can_show() -> None:
    found = kt.registry()
    for of, declared in found.properties.items():
        assert (
            of == ""
            or of.endswith(".*")
            or of in found.entity_types
            or (of in found.relationship_types)
        ), of
        assert all(p.label and p.kind in kt.PROPERTY_KINDS for p in declared), of
    # The matrix's own: a group's role and what an "exploits" statement says.
    assert "role" in {p.name for p in found.properties_of("security.group")}
    assert {"products", "listed_under", "technology", "references"} <= {
        p.name for p in found.properties_of("security.exploits")
    }


@pytest.mark.parametrize(
    ("kind", "good", "bad"),
    [
        ("text", ["a word"], [1, ["a"], {"a": 1}]),
        (
            "day",
            ["2024", "2024-02", "2024-02-22", "2024-02-22T10:00:00Z", "2024-02-22 10:00"],
            ["last spring", 2024, "2026-99-99", "2026-02-31x", "2026-01-01 not a time"],
        ),
        ("number", [3, 2.5], [True, "3", float("nan"), float("inf")]),
        ("yes_no", [True, False], ["yes", 1]),
        ("list", [["a", 1]], ["a", [["a"]], [{"a": 1}]]),
        ("link", ["https://a.test/x"], ["a.test", "javascript:alert(1)", ["https://a.test"]]),
        ("links", [["https://a.test/x", "http://b.test"]], ["https://a.test", ["a.test"]]),
        ("point", [[4.9, 52.3]], [[4.9], ["4.9", "52.3"], [True, 1]]),
        ("proof", [[{"quote": "q"}]], [["q"], {"quote": "q"}]),
        ("ranges", [[{"from": "1.0"}]], [["1.0"]]),
        ("groups", [[["a", "b"], ["c"]]], [["a"], [[["a"]]]]),
    ],
)
def test_a_value_is_of_its_propertys_kind_or_it_is_not(kind: str, good: list, bad: list) -> None:
    assert all(kt.fits(kind, v) for v in good), kind
    assert not any(kt.fits(kind, v) for v in bad), kind
    # Where a source says nothing, there is nothing that does not fit.
    assert kt.fits(kind, None) and kt.fits(kind, "") and kt.fits(kind, [])
    assert kind in kt.PROPERTY_KINDS


def test_the_core_declares_every_property_its_code_reads_by_name() -> None:
    """The platform's own code reads some properties by their names: the number, the other
    names, the versions a condition is stated for. Those are the core's properties, each with
    what it is used for, or the platform's own types'. The code names no property of a
    vertical: what a module brings is shown by its declaration and read by no name here."""
    import re

    import podcast_scraper

    root = Path(podcast_scraper.__file__).parent
    files = [
        root / "db" / "exposure.py",
        root / "db" / "graph.py",
        *sorted((root / "db").glob("knowledge*.py")),
        *sorted((root / "assets").glob("*.py")),
        root / "knowledge_joins.py",
        root / "server" / "routes" / "knowledge.py",
        root / "server" / "routes" / "attacks.py",
    ]
    read: dict[str, set[str]] = {}
    for path in files:
        # Of a catalogued entity or a statement: not the nodes of an item's own graph.
        reads = r"""(?<!nodes\.)props(?:\.get\(|\[)["']([a-z_]+)["']"""
        for found in re.finditer(reads, path.read_text("utf-8")):
            read.setdefault(found[1], set()).add(path.name)
    declared = kt.build(ontology.shipped()).properties
    core = {p.name for p in declared[""]}
    platform = {p.name for of, ps in declared.items() if of for p in ps}
    assert not {n: sorted(f) for n, f in read.items() if n not in core | platform}
    # And the core declares nothing that its code does not read.
    assert core <= set(read), sorted(core - set(read))


LOOKS = """
looks:
- type: shop.gadget
  colour: '#112233'
  border: '#000000'
  shape: ellipse
  size: 30
  icon: icons/gadget.svg
  icon_form: lines
- type: shop.*
  id_prefix: 'object:shop:lamp-'
  icon: icons/lamp.png
  icon_form: whole
  shape: round-rectangle
- type: shop.*
  id_prefix: 'object:shop:'
  icon: icons/any.svg
  icon_form: on_disc
  icon_disc: '12'
"""
_PNG = bytes.fromhex("89504e470d0a1a0a") + b"picture"


def _shop_with_looks(tmp_path: Path, looks: str = LOOKS) -> Path:
    (tmp_path / "icons").mkdir(exist_ok=True)
    (tmp_path / "icons" / "gadget.svg").write_text("<svg><path d='M0 0'/></svg>", "utf-8")
    (tmp_path / "icons" / "any.svg").write_text("<svg><path d='M1 1'/></svg>", "utf-8")
    (tmp_path / "icons" / "lamp.png").write_bytes(_PNG)
    file = tmp_path / "shop.yaml"
    file.write_text(SHOP + looks, "utf-8")
    return file


def test_a_module_declares_how_its_types_are_drawn_and_brings_the_icons(tmp_path: Path) -> None:
    """The look of a type is data of the module that brings the type: a colour, a shape, a size
    and an icon. The icon is a file beside the module's file, read into the module itself, so
    that the database holds it and no surface keeps a table of looks or a folder of icons."""
    import base64

    file = _shop_with_looks(tmp_path)
    shop = ontology.read(file)
    found = kt.build([*ontology.shipped(), shop])
    gadget = found.looks["shop.gadget"]
    assert (gadget.colour, gadget.shape, gadget.size, gadget.icon_form) == (
        "#112233",
        "ellipse",
        30,
        "lines",
    )
    assert gadget.icon_media == "image/svg+xml"
    assert base64.b64decode(gadget.icon_data) == b"<svg><path d='M0 0'/></svg>"
    # By what an id begins with, for a source's own types: the longest beginning first.
    assert [k.id_prefix for k in found.looks_by_id] == ["object:shop:lamp-", "object:shop:"]
    assert base64.b64decode(found.looks_by_id[0].icon_data) == _PNG
    # A changed picture is a changed module, though its text is the same.
    (tmp_path / "icons" / "lamp.png").write_bytes(_PNG + b"!")
    assert ontology.read(file).sha256 != shop.sha256
    assert ontology.parse(SHOP + LOOKS).sha256 == ontology.parse(SHOP + LOOKS).sha256
    # The platform's own types and the shipped modules declare theirs.
    shipped = kt.registry()
    assert {"product", "company", "country"} <= set(shipped.looks)
    assert all(k.colour and k.shape and k.size and k.icon_data for k in shipped.looks.values())
    assert shipped.looks_by_id[-1].id_prefix == "object:stix:"
    assert set(shipped.looks) == {n for n in shipped.entity_types if n in shipped.looks} and len(
        shipped.looks
    ) == len(shipped.entity_types)


@pytest.mark.parametrize(
    ("line", "why"),
    [
        (
            "- {type: shop.gadget, colour: red, border: '#000000', shape: ellipse, size: 3}",
            "#rrggbb",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: star, size: 3}",
            "its shape is one of",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse}",
            "needs a colour",
        ),
        (
            "- {type: product, colour: '#112233', border: '#000000', shape: ellipse, size: 3}",
            "the look of its own types",
        ),
        (
            "- {type: shop.nothing, colour: '#112233', border: '#000000', shape: ellipse, size: 3}",
            "the look of its own types",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 3,"
            " icon: icons/gadget.svg}",
            "an icon says its form",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 3,"
            " icon_form: lines}",
            "a form has an icon",
        ),
        ("- {type: shop.gadget, id_prefix: 'object:shop:'}", "of all the types of the vertical"),
        # It may not take the icon of any other node of the graph.
        (
            "- {type: shop.*, id_prefix: 'person:', icon: icons/a.svg, icon_form: whole}",
            "names a catalogue's own entities",
        ),
        (
            "- {type: shop.*, id_prefix: 't', icon: icons/a.svg, icon_form: whole}",
            "names a catalogue's own entities",
        ),
        (
            "- {type: shop.*, id_prefix: 'object:shop:', icon: icons/a.svg, icon_form: whole,"
            " colour: '#112233'}",
            "the colour and the size are the type's",
        ),
        ("- {type: shop.*, id_prefix: 'object:shop:', shape: ellipse}", "is an icon"),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse,"
            " size: 1000000000000}",
            "a size from 1 to 200",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 3,"
            " icon: icons/a.svg, icon_form: on_disc, icon_disc: abc}",
            "the middle of a drawing",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 3,"
            " icon: icons/a.svg, icon_form: whole, icon_disc: '12'}",
            "the middle of a drawing",
        ),
        # A picture is a file beside the module: it is not written into the module's text.
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 3,"
            " icon_form: whole, icon_media: text/html, icon_data: PGZvcm0+, icon_sha: x}",
            "writes its icon out",
        ),
        ("- {type: security.*, id_prefix: 'object:shop:'}", "of all the types of the vertical"),
        (
            "- {type: shop.*, id_prefix: 'object:shop:', icon: icons/a.svg, icon_form: whole}\n"
            "- {type: shop.*, id_prefix: 'object:shop:', icon: icons/a.svg, icon_form: whole}",
            "is declared twice",
        ),
        (
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 3}\n"
            "- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, size: 4}",
            "is declared twice",
        ),
    ],
)
def test_a_look_that_does_not_hold_together_is_refused(line: str, why: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=why):
        _with(SHOP + "looks:\n" + line + "\n")


@pytest.mark.parametrize(
    ("icon", "why"),
    [
        ("../outside.svg", "beside the module"),
        ("/etc/hosts", "beside the module"),
        ("icons/gadget.txt", "a .png or .svg file"),
        ("icons/missing.svg", "is no file, is empty or is over"),
        ("icons/empty.svg", "is no file, is empty or is over"),
        ("icons/huge.png", "is no file, is empty or is over"),
        ("icons/folder.png", "is no file, is empty or is over"),
    ],
)
def test_an_icon_is_a_small_picture_beside_its_module(tmp_path: Path, icon: str, why: str) -> None:
    (tmp_path.parent / "outside.svg").write_text("<svg/>", "utf-8")
    looks = (
        "\nlooks:\n- {type: shop.gadget, colour: '#112233', border: '#000000', shape: ellipse, "
        f"size: 3, icon: '{icon}', icon_form: whole}}\n"
    )
    file = _shop_with_looks(tmp_path, looks)
    (tmp_path / "icons" / "gadget.txt").write_text("not a picture", "utf-8")
    (tmp_path / "icons" / "empty.svg").write_bytes(b"")
    (tmp_path / "icons" / "huge.png").write_bytes(b"x" * (256 * 1024 + 1))
    (tmp_path / "icons" / "folder.png").mkdir()
    with pytest.raises(kt.TypeRegistryError, match=why):
        ontology.read(file)


def _stored_look(**over: Any) -> kt.Look:
    """A look as the database would give it back, with its picture."""
    raw = over.pop("raw", b"<svg><path d='M0 0'/></svg>")
    given = dict(
        type="shop.gadget",
        colour="#112233",
        border="#000000",
        shape="ellipse",
        size=30,
        icon="icons/gadget.svg",
        icon_form="whole",
        icon_media="image/svg+xml",
        icon_data=base64.b64encode(raw).decode("ascii"),
        icon_sha=hashlib.sha256(raw).hexdigest(),
    )
    return kt.Look(**{**given, **over})


@pytest.mark.parametrize(
    ("over", "why"),
    [
        # The platform gives an icon out under the media type and the name stored with it.
        ({"icon_media": "text/html"}, "a PNG or an SVG"),
        ({"icon_media": ""}, "a PNG or an SVG"),
        ({"icon_data": "abc"}, "not a file in base64"),
        ({"icon_sha": "../../../app/me"}, "not the file its hash names"),
        ({"icon_sha": "0" * 64}, "not the file its hash names"),
        ({"raw": b"x" * (256 * 1024 + 1)}, "a PNG or an SVG of at most"),
        ({"icon_media": "image/png", "icon_form": "lines"}, "only a drawing"),
        ({"icon_data": "", "icon_media": "image/png"}, "come with its file"),
    ],
)
def test_nothing_but_a_checked_picture_is_taken_as_an_icon(over: dict, why: str) -> None:
    """However a module reaches the registry, from a file or from the database: its icon is a
    PNG or an SVG of the allowed weight, named by the hash of its own content."""
    shop = replace(ontology.parse(SHOP), looks=(_stored_look(),))
    assert "shop.gadget" in kt.build([*ontology.shipped(), shop]).looks
    bad = replace(ontology.parse(SHOP), looks=(_stored_look(**over),))
    with pytest.raises(kt.TypeRegistryError, match=why):
        kt.build([*ontology.shipped(), bad])


def test_a_kind_says_what_makes_two_of_it_one_for_a_reader() -> None:
    """The rule a checker of proposed joins is given is the module's, with the kind. Kinds that
    are compared as one kind state one rule; a kind that states none is never put to a checker."""
    known = ontology.build(ontology.seed())
    software = known.same_by_reading("security.malware")
    assert "same program or code family" in software
    assert known.same_by_reading("security.tool") == software
    assert "same actor" in known.same_by_reading("security.group")
    assert known.same_by_reading("product") == "" and known.same_by_reading("no.such") == ""
    reads = "  same_by_reading: The same gadget, by what the shop says of it.\n"
    shop = SHOP.replace("  origins: [reference]\n", "  origins: [reference]\n" + reads, 1)
    assert _with(shop).same_by_reading("shop.gadget").startswith("The same gadget")
    second = """- name: shop.widget
  core: offering
  label: Widget
  plural: Widgets
  definition: Another thing a shop sells.
  is_not: The shop.
  same_when: The shop gives both one number.
  examples: [a plug, a fuse]
  counter_examples: [the shop itself]
  origins: [reference]
  family: goods
  same_by_reading: Another rule.
"""
    in_a_family = shop.replace(reads, reads + "  family: goods\n", 1)
    with pytest.raises(kt.TypeRegistryError, match="state different rules in same_by_reading"):
        _with(in_a_family.replace("relationship_types:\n", second + "relationship_types:\n", 1))


def test_a_module_declares_the_pairs_it_knows_to_be_one_or_two() -> None:
    """What reading the catalogues settled once is data of the module: the joining rules read it,
    and no checker has to find it again."""
    shipped = ontology.build(ontology.seed()).known_pairs
    assert [p.kind for p in shipped] == ["apart"] * 6
    assert all(p.a < p.b and p.why for p in shipped)
    assert (
        "object:malpedia:win.pandora",
        "object:stix:malware--a545456a-f9a7-47ad-9ea6-8b017def38d1",
    ) in {(p.a, p.b) for p in shipped}
    pairs = (
        "known_pairs:\n- {a: 'object:shop:z', b: 'object:shop:a', kind: same, why: One kettle.}\n"
    )
    # Kept with the smaller id first, whichever way the module wrote it.
    assert kt.KnownPair("object:shop:a", "object:shop:z", "same", "One kettle.") in (
        _with(SHOP + pairs).known_pairs
    )


@pytest.mark.parametrize(
    ("lines", "why"),
    [
        ("- {a: x, b: x, kind: same, why: w}", "two different ids"),
        ("- {a: x, b: '', kind: same, why: w}", "two different ids"),
        ("- {a: x, b: y, kind: maybe, why: w}", "it is same or apart, and says why"),
        ("- {a: x, b: y, kind: apart, why: ''}", "it is same or apart, and says why"),
        (
            "- {a: x, b: y, kind: apart, why: w}\n- {a: y, b: x, kind: same, why: w}",
            "is declared twice",
        ),
        ("- {a: x, b: y, kind: apart}", "why"),
        ("- {a: x, b: y, kind: apart, why: w, sure: yes}", "sure"),
    ],
)
def test_a_known_pair_that_does_not_hold_together_is_refused(lines: str, why: str) -> None:
    with pytest.raises(kt.TypeRegistryError, match=why):
        _with(SHOP + "known_pairs:\n" + lines + "\n")
