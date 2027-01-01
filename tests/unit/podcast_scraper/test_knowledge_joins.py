"""The rules that say which things of different datasets are one."""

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
    for kind in ("security.analysis", "security.technique", "product", "company"):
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


def test_a_name_that_any_dataset_uses_twice_joins_nothing() -> None:
    """Two datasets each have one Medusa, a third has two: the name names more than one thing
    somewhere, so it does not say that the first two are one."""
    things = [
        m("a", "x", "Medusa", MALWARE),
        m("b", "y", "MEDUSA", MALWARE),
        m("c", "z", "Medusa", MALWARE),
        m("d", "z", "Medusa", MALWARE),
    ]
    found = plan(things)
    assert joined(found) == []
    assert ("a", "b", "a dataset has two things of this name") in {
        (p.a, p.b, p.why) for p in found.proposed
    }
    # With the third dataset's second entry gone, the name joins the three.
    assert joined(plan(things[:3])) == [("a", "b", "c")]


def test_what_a_checker_calls_the_same_joins_behind_the_limits() -> None:
    lazarus = m("a", "x", "Lazarus Group", names=("Moonstone Sleet",))
    things = [lazarus, m("b", "y", "Moonstone Sleet")]
    assert joined(plan(things)) == []
    found = plan(things, checked=[("b", "a")])
    assert joined(found) == [("a", "b")] and found.proposed == []
    assert found.joined[0].reasons == (kj.Reason("a", "b", kj.CHECKED, "read"),)


def test_a_checker_cannot_put_two_things_of_one_dataset_into_a_set() -> None:
    """MISP's FIN7 is ATT&CK's FIN7 by name, and lists Carbanak among its names. A checker that
    calls it the same as ATT&CK's Carbanak would make one thing of two ATT&CK groups: the pair
    is refused, and what the name joined stays joined."""
    things = [
        m("misp", "x", "FIN7", names=("Carbanak",)),
        m("fin7", "y", "FIN7"),
        m("carbanak", "y", "Carbanak"),
    ]
    found = plan(things, checked=[("misp", "carbanak")])
    assert joined(found) == [("fin7", "misp")]
    assert found.proposed == [
        kj.Proposal(
            "carbanak",
            "misp",
            "a checker calls them the same, in a set with two things of the dataset y",
        )
    ]
    assert kj.limit_between(plan(things), things, "misp", "carbanak") == (
        "two things of the dataset y"
    )
    assert kj.limit_between(plan(things), things, "misp", "fin7") is None


def test_two_answers_that_cannot_both_be_right_join_nothing() -> None:
    """A checker calls one entry the same as two entries of one catalogue. One answer is wrong,
    and nothing says which: neither is taken, whichever id or member comes first."""
    things = [
        m("a", "x", "Lazarus Group", names=("Andariel", "Bluenoroff")),
        m("b1", "y", "Andariel"),
        m("b2", "y", "Bluenoroff"),
    ]
    checked = [("a", "b2"), ("a", "b1")]
    for _ in range(20):
        random.shuffle(things)
        random.shuffle(checked)
        found = plan(things, checked=checked)
        assert joined(found) == []
        assert {(p.a, p.b) for p in found.proposed} == {("a", "b1"), ("a", "b2")}
        assert all("others called the same would make" in p.why for p in found.proposed)
    # One of the two alone joins.
    assert joined(plan(things, checked=[("a", "b1")])) == [("a", "b1")]


def test_a_checker_that_calls_two_apart_and_each_the_same_as_a_third_joins_none() -> None:
    things = [
        m("a", "x", "One", names=("Uno", "Eins")),
        m("b", "y", "Uno", names=("Eins",)),
        m("c", "z", "Eins"),
    ]
    both = [("a", "b"), ("b", "c")]
    assert joined(plan(things, checked=both)) == [("a", "b", "c")]
    found = plan(things, checked=both, checked_apart=[("c", "a")])
    assert joined(found) == []
    why = {(p.a, p.b): p.why for p in found.proposed}
    assert set(why) == {("a", "b"), ("a", "c"), ("b", "c")}
    assert all("a and c, which a checker calls two things" in why[pair] for pair in both)
    # It breaks no join of a name: what the rules joined by themselves stays.
    named = [m("a", "x", "One"), m("b", "y", "One")]
    assert joined(plan(named, checked_apart=[("a", "b")])) == [("a", "b")]


def test_a_checker_joins_nothing_into_a_set_that_is_held_back() -> None:
    held = [
        m("a", "x", "One", numbers=["G1"]),
        m("a2", "x", "Two", numbers=["G1"]),
        m("b", "y", "Three", numbers=["G1"]),
        m("e", "z", "Uno", names=("One",)),
    ]
    found = plan(held, checked=[("a", "e")])
    assert joined(found) == [] and [h.ids for h in found.held] == [("a", "a2", "b")]
    assert (
        "a",
        "e",
        "a checker calls them the same, and one of them is in a set that is held back",
    ) in {(p.a, p.b, p.why) for p in found.proposed}
    assert kj.limit_between(found, held, "a", "e") == "a set that is held back"


def test_the_limit_on_a_pair_knows_what_people_keep_apart_and_join() -> None:
    things = [
        m("a", "x", "One", names=("Uno",)),
        m("b", "y", "Uno"),
        m("c", "z", "Eins", names=("Uno",)),
    ]
    found = plan(things, checked=[("a", "b")], apart=[("b", "c")])
    assert joined(found) == [("a", "b")]
    # a and c could never join: b is one with a, and a person keeps b and c apart.
    assert kj.limit_between(found, things, "a", "c") is None
    assert kj.limit_between(found, things, "a", "c", apart=[("c", "b")]) == "b and c are kept apart"
    # Two entries of one dataset that a person joined are that person's: a third may still join.
    pair = [m("p", "x", "Sol"), m("q", "x", "Sun"), m("r", "y", "Sonne", names=("Sol",))]
    by_person = plan(pair, accept=[("p", "q")])
    assert kj.limit_between(by_person, pair, "p", "r") == "two things of the dataset x"
    assert kj.limit_between(by_person, pair, "p", "r", accepted=[("q", "p")]) is None


def test_a_checker_joins_no_different_kinds_and_not_against_a_person() -> None:
    things = [m("a", "x", "Sliver", names=("Slvr",)), m("b", "y", "Slvr", MALWARE)]
    found = plan(things, checked=[("a", "b")])
    assert joined(found) == []
    assert found.proposed[0].why == "a checker calls them the same, and they are of different kinds"
    groups = [m("a", "x", "One", names=("Uno",)), m("b", "y", "Uno")]
    assert joined(plan(groups, checked=[("a", "b")], apart=[("a", "b")])) == []
    # A pair naming an id that is not there is passed over.
    assert joined(plan(groups, checked=[("a", "gone")])) == []


def test_what_a_module_declares_the_same_joins_as_a_checked_pair_does() -> None:
    things = [m("a", "x", "PwndLocker"), m("b", "y", "ProLock"), m("c", "y", "PwndLocker")]
    found = plan(things, declared=[("a", "b")])
    # The name joined a and c first; b is of c's dataset, so the declared pair is refused.
    assert joined(found) == [("a", "c")]
    assert found.proposed == [
        kj.Proposal(
            "a", "b", "a module declares them the same, in a set with two things of the dataset y"
        )
    ]
    alone = plan(things[:2], declared=[("a", "b")])
    assert joined(alone) == [("a", "b")]
    assert alone.joined[0].reasons == (kj.Reason("a", "b", kj.DECLARED, "a module"),)


def test_without_declared_or_checked_pairs_the_plan_is_what_it_was() -> None:
    things = [
        m("b", "y", "Turla"),
        m("a", "x", "Turla"),
        m("d", "y", "Akira"),
        m("c", "x", "Akira"),
    ]
    assert plan(things) == plan(things, declared=[], checked=[])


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
    # What a module declares and what a checker read are entries of their own, one for each pair.
    more = [
        m("a", "x", "One", names=("Uno",)),
        m("b", "y", "Uno"),
        m("c", "x", "Two"),
        m("d", "y", "Dos"),
    ]
    later = kj.evidence(plan(more, checked=[("a", "b")], declared=[("c", "d")]), more, releases)
    assert [(e["source"], e["ids"]) for e in later] == [
        ("checked", ["a", "b"]),
        ("declared", ["c", "d"]),
    ]
    assert later[0]["rule"] == kj.RULES and "rule" not in later[1]


def test_what_is_one_is_asked_by_id() -> None:
    found = plan([m("a", "x", "Turla"), m("b", "y", "Turla"), m("c", "z", "Alone")])
    assert found.of() == {"a": ("a", "b"), "b": ("a", "b")}
