"""The ontology as data: what a module's file may say, and what is built from the shipped ones."""

from __future__ import annotations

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
    ("core", "1"): "01c57835d0946e3df78a51197a5c83fa7805afd0fe31e8a84035df3debf9ee1a",
    ("platform", "1"): "72c9accc6a8c1c6885d580a898f0daf68813d7f400afb75575c8a709153ed5df",
    ("event", "1"): "11a84547451b50745005abaf28d114c96dce7cab6962f69a61cca2f412d3614e",
    ("security", "1"): "77062f6a29efb5b4bf9d30ec9501efe3647a29423629eb23c61418752900bb0b",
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
