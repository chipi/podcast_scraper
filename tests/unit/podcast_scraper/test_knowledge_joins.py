"""The rules that say which things of different datasets are one (RFC-152)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from podcast_scraper import knowledge_joins as kj
from podcast_scraper.knowledge_joins import Member
from podcast_scraper.knowledge_types import registry

pytestmark = pytest.mark.unit

GROUP, MALWARE, TOOL = "security.group", "security.malware", "security.tool"
#: What the shipped kinds declare: groups and software join by name, phones set software apart.
KINDS = kj.Kinds.of(registry().entity_types.values())


def plan(members: Any, **more: Any) -> kj.Plan:
    return kj.plan(members, kinds=KINDS, **more)


def m(key: str, dataset: str, label: str, kind: str = GROUP, **more: Any) -> Member:
    numbers = tuple(("attack", n) for n in more.pop("numbers", ()))
    family = KINDS.families.get(kind, "")
    return Member(
        key, tuple(dataset.split("+")), kind, label, numbers=numbers, family=family, **more
    )


def test_what_a_name_may_join_is_what_the_kinds_declare_and_nothing_by_default() -> None:
    assert KINDS.named == {"security.group", "software"}
    assert KINDS.families == {MALWARE: "software", TOOL: "software"}
    assert KINDS.apart_where == {"software": {"android", "ios"}}
    things = [m("a", "x", "Turla"), m("b", "y", "Turla")]
    bare = kj.plan(things)
    assert (bare.joined, bare.proposed) == ([], []) and joined(plan(things)) == [("a", "b")]


def joined(found: kj.Plan) -> list[tuple[str, ...]]:
    return [j.ids for j in found.joined]


def test_one_number_joins_two_things_and_says_which() -> None:
    found = plan([m("a", "x", "One", numbers=["G1"]), m("b", "y", "Other", numbers=["G1"])])
    (one,) = found.joined
    assert one.ids == ("a", "b") and one.reasons == (kj.Reason("a", "b", "number", "attack:G1"),)
    # Not within one dataset, and not across kinds.
    same = plan([m("a", "x", "One", numbers=["G1"]), m("b", "x", "Two", numbers=["G1"])])
    assert (same.joined, same.held) == ([], [])
    other = m("b", "y", "One", MALWARE, numbers=["G1"])
    assert joined(plan([m("a", "x", "One", numbers=["G1"]), other])) == []


@pytest.mark.parametrize(
    "theirs", ["Mustang Panda", "MUSTANG PANDA", "mustang-panda", "MustangPanda"]
)
def test_one_main_name_once_in_each_dataset_joins(theirs: str) -> None:
    found = plan([m("a", "x", "Mustang Panda"), m("b", "y", theirs)])
    assert joined(found) == [("a", "b")] and found.joined[0].reasons[0].rule == "name"


def test_a_name_joins_groups_and_software_only_and_malware_with_tools() -> None:
    assert joined(plan([m("a", "x", "Sliver", MALWARE), m("b", "y", "Sliver", TOOL)])) == [
        ("a", "b")
    ]
    assert joined(plan([m("a", "x", "Sliver", MALWARE), m("b", "y", "Sliver", GROUP)])) == []
    for kind in ("security.report", "security.technique", "product", "company"):
        assert joined(plan([m("a", "x", "Phishing", kind), m("b", "y", "Phishing", kind)])) == []
    # A name too short to be one.
    assert joined(plan([m("a", "x", "Xy"), m("b", "y", "XY")])) == []


def test_a_dataset_with_two_things_of_a_name_joins_none_by_it() -> None:
    things = [m("a", "x", "Akira"), m("b", "x", "AKIRA"), m("c", "y", "Akira")]
    found = plan(things)
    assert joined(found) == []
    assert {(p.a, p.b, p.why) for p in found.proposed} == {
        ("a", "c", "a dataset has two things of this name"),
        ("b", "c", "a dataset has two things of this name"),
    }


def test_another_name_only_proposes() -> None:
    lazarus = m("a", "x", "Lazarus Group", names=("Moonstone Sleet",))
    found = plan([lazarus, m("b", "y", "Moonstone Sleet")])
    assert joined(found) == []
    assert found.proposed == [kj.Proposal("a", "b", "another name they both go by")]


def test_a_thing_that_two_datasets_state_counts_in_both() -> None:
    """One id in two datasets of a publisher, as a group of ATT&CK in its enterprise and its mobile
    data: it is beside every thing of either."""
    both = m("a", "x+x2", "Turla", numbers=["G1"])
    assert joined(plan([both, m("b", "y", "Turla")])) == [("a", "b")]
    assert joined(plan([both, m("b", "x2", "Turla", numbers=["G1"])])) == []
    twice = plan([both, m("b", "x2", "Turla"), m("c", "y", "Turla")])
    assert joined(twice) == [] and len(twice.proposed) == 2
    assert plan([both, m("b", "y", "Turla")], order=["y", "x2"]).joined[0].shown == "b"
    assert plan([both, m("b", "y", "Turla")], order=["x2", "y"]).joined[0].shown == "a"


def test_what_is_joined_is_not_proposed_as_well() -> None:
    things = [m("a", "x", "Turla", names=("Snake",)), m("b", "y", "Turla", names=("Snake",))]
    found = plan(things)
    assert joined(found) == [("a", "b")] and found.proposed == []


def test_what_a_person_keeps_apart_is_not_proposed_again() -> None:
    lazarus = m("a", "x", "Lazarus Group", names=("Moonstone Sleet",))
    assert plan([lazarus, m("b", "y", "Moonstone Sleet")], apart=[("b", "a")]).proposed == []


def test_malware_for_phones_is_not_malware_that_runs_on_none() -> None:
    android = m("a", "x", "LokiBot", MALWARE, platforms=("Android",))
    windows = m("b", "y", "LokiBot", MALWARE, platforms=("Windows",))
    found = plan([android, windows])
    assert joined(found) == [] and "android, ios only" in found.proposed[0].why
    # Where one of them runs on both, or says nothing, the name still joins.
    for where in (("Android", "Windows"), ()):
        assert joined(plan([android, m("b", "y", "LokiBot", MALWARE, platforms=where)])) == [
            ("a", "b")
        ]
    assert joined(plan([m("a", "x", "LokiBot", MALWARE, platforms=("iOS",)), android])) == []


def test_a_thing_with_two_numbers_joins_by_neither() -> None:
    """One entry of a catalogue bears the numbers of Lazarus Group and of APT38."""
    both = m("misp", "misp", "Lazarus Group", numbers=["G0032", "G0082"])
    lazarus = m("lazarus", "attack", "Lazarus Group", numbers=["G0032"])
    apt38 = m("apt38", "attack", "APT38", numbers=["G0082"])
    found = plan([both, lazarus, apt38])
    # Its name still joins it with the one of the same name; APT38 stays alone.
    assert joined(found) == [("lazarus", "misp")]
    assert kj.Proposal("apt38", "misp", "one of them has two numbers of attack") in found.proposed


def test_the_limits_hold_over_the_whole_set_in_any_order() -> None:
    """A-B by number and B-C by name would put A and C together, whose numbers differ."""
    a = m("a", "x", "Carbanak", numbers=["G0008"])
    b = m("b", "y", "FIN7", numbers=["G0008"])
    c = m("c", "z", "FIN7", numbers=["G0046"])
    for seed in range(6):
        things = [a, b, c]
        random.Random(seed).shuffle(things)
        found = plan(things)
        assert joined(found) == [("a", "b")], seed
        assert kj.Proposal(
            "b", "c", "the name alone, in a set with different numbers of attack"
        ) in (found.proposed)


def test_a_set_with_two_things_of_one_dataset_is_held_when_numbers_make_it() -> None:
    things = [
        m("a", "x", "One", numbers=["G1"]),
        m("b", "y", "Other", numbers=["G1", "G2"][:1]),
        m("c", "x", "Third", numbers=["G1"]),
    ]
    found = plan(things)
    assert joined(found) == []
    assert found.held == [kj.Held(("a", "b", "c"), "two things of the dataset x")]


def test_a_person_keeps_two_things_apart_whatever_joins_them() -> None:
    things = [m("a", "x", "Pandora", numbers=["G1"]), m("b", "y", "Pandora", numbers=["G1"])]
    assert joined(plan(things)) == [("a", "b")]
    for pair in (("a", "b"), ("b", "a")):
        found = plan(things, apart=[pair])
        assert joined(found) == [] and found.proposed == [] and found.held == []
    # A part and its whole are kept apart the same way, and an accept does not overrule either.
    assert joined(plan(things, parts=[("a", "b")], accept=[("a", "b")])) == []
    # Apart through a third: the set is held, not joined around the pair.
    c = m("c", "z", "Pandora", numbers=["G1"])
    held = plan([*things, c], apart=[("a", "b")])
    assert joined(held) == [] and held.held[0].why == "a and b are kept apart"


def test_a_person_joins_what_no_rule_does_even_against_a_limit() -> None:
    kimsuky = [m("a", "x", "Kimsuky", numbers=["G0094"]), m("b", "y", "Kimsuky", numbers=["G0086"])]
    assert joined(plan(kimsuky)) == []
    found = plan(kimsuky, accept=[("b", "a")])
    assert joined(found) == [("a", "b")]
    assert kj.Reason("a", "b", "person", "accepted") in found.joined[0].reasons
    # A decision on an id that is gone is passed over.
    assert joined(plan(kimsuky, accept=[("a", "gone")], apart=[("gone", "b")])) == []


def test_the_member_of_the_first_dataset_is_the_one_shown() -> None:
    things = [m("a", "x", "Turla"), m("b", "y", "Turla"), m("c", "z", "Turla")]
    assert plan(things, order=["z", "y", "x"]).joined[0].shown == "c"
    assert plan(things, order=["y"]).joined[0].shown == "b"
    assert plan(things).joined[0].shown == "a"


def test_the_same_things_give_the_same_plan_and_changes_are_named() -> None:
    things = [
        m("a", "x", "Turla", numbers=["G1"]),
        m("b", "y", "Turla", numbers=["G1"]),
        m("c", "z", "Akira"),
        m("d", "y", "Akira"),
    ]
    first = plan(things)
    assert plan(list(reversed(things))) == first and not kj.changes(first, first)
    # A dataset renames an entry, and another takes a number back.
    renamed = [things[0], m("b", "y", "Turla"), things[2], m("d", "y", "Akira Group")]
    found = kj.changes(first, plan(renamed))
    assert (found.new, found.gone, found.other_reasons) == ((), (("c", "d"),), (("a", "b"),))
    assert kj.changes(plan(renamed), first).new == (("c", "d"),)


def test_the_joins_are_evidence_one_entry_for_each_number_name_and_person() -> None:
    things = [
        m("a", "x+x2", "Turla", numbers=["G1"]),
        m("b", "y", "TURLA", numbers=["G1"]),
        m("c", "x", "Sliver", MALWARE),
        m("d", "y", "Sliver", TOOL),
        m("e", "x", "One"),
        m("f", "z", "Other"),
    ]
    found = plan(things, accept=[("f", "e")])
    releases = {"x": "3:v3", "x2": "1:v1", "y": "7:v7"}
    got = kj.evidence(found, things, releases)
    assert [(e["source"], e["ids"], e["entity_type"]) for e in got] == [
        ("alias", ["c", "d"], "software"),
        ("alias", ["a", "b"], GROUP),
        ("identifier", ["a", "b"], GROUP),
        ("reviewed", ["e", "f"], GROUP),
    ]
    _, by_name, by_number, by_person = got
    assert by_name["rule"] == kj.RULES and "identifier" not in by_name
    assert (
        by_number["identifier"] == {"scheme": "attack", "value": "G1"} and "rule" not in by_number
    )
    # Every dataset a thing is in, with its release; one that has none is left out, not invented.
    assert by_number["releases"] == {"x": "3:v3", "x2": "1:v1", "y": "7:v7"}
    assert by_person["releases"] == {"x": "3:v3"}
    assert all(e["scope"] == "object" and e["why"] for e in got)
    # What is held or only proposed is no evidence.
    apart = [m("a", "x", "FIN7", numbers=["G8"]), m("b", "y", "FIN7", numbers=["G46"])]
    assert kj.evidence(plan(apart), apart, {}) == []


def test_what_is_one_is_asked_by_id() -> None:
    found = plan([m("a", "x", "Turla"), m("b", "y", "Turla"), m("c", "z", "Alone")])
    assert found.of() == {"a": ("a", "b"), "b": ("a", "b")}
