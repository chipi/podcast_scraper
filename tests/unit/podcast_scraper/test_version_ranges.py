"""Whether a version lies in the ranges a source states: compared only where it is safe to."""

from __future__ import annotations

import pytest

from podcast_scraper import version_ranges as vr

pytestmark = pytest.mark.unit

ACTIVEMQ = [
    {"to_excluding": "5.15.16"},
    {"from": "5.16.0", "to_excluding": "5.16.7"},
    {"from": "5.18.0", "to_excluding": "5.18.3"},
]


@pytest.mark.parametrize(
    "version, where, fixed",
    [
        ("5.15.3", vr.INSIDE, ["5.15.16"]),
        ("5.15.16", vr.OUTSIDE, []),
        ("5.16", vr.INSIDE, ["5.16.7"]),
        ("5.18.2", vr.INSIDE, ["5.18.3"]),
        ("5.18.3", vr.OUTSIDE, []),
        ("6.0.0", vr.OUTSIDE, []),
        ("", vr.UNKNOWN, []),
        ("   ", vr.UNKNOWN, []),
        # Not a plain dotted number: left for a person, never ordered by a guess.
        ("5.15.x", vr.CANNOT_COMPARE, []),
        ("5.15.3-beta", vr.CANNOT_COMPARE, []),
    ],
)
def test_a_version_is_held_against_stated_ranges(
    version: str, where: str, fixed: list[str]
) -> None:
    assert vr.compare(version, ACTIVEMQ) == where
    assert vr.fixed_in(version, ACTIVEMQ) == fixed


@pytest.mark.parametrize(
    "version, stated, where",
    [
        ("1.24.0", {"from": "1.9.5", "to": "1.25.2"}, vr.INSIDE),
        ("1.25.2", {"from": "1.9.5", "to": "1.25.2"}, vr.INSIDE),
        ("1.25.3", {"from": "1.9.5", "to": "1.25.2"}, vr.OUTSIDE),
        ("1.9.5", {"from_excluding": "1.9.5", "to": "1.25.2"}, vr.OUTSIDE),
        ("1.9.4", {"from": "1.9.5"}, vr.OUTSIDE),
        # Trailing zeros do not make another version; 10 is more than 9.
        ("5.15", {"exact": "5.15.0"}, vr.INSIDE),
        ("2.10.0", {"from": "2.9.0", "to_excluding": "2.10.1"}, vr.INSIDE),
        # An exact version that is the same text is the same version, whatever its form.
        ("12.2(15)zj3", {"exact": "12.2(15)ZJ3"}, vr.INSIDE),
        ("12.2(15)zj3", {"exact": "12.2(15)zj4"}, vr.CANNOT_COMPARE),
        ("2020.2.1", {"exact": "2020.2"}, vr.OUTSIDE),
        ("12.1", {"from": "12.1", "to_excluding": "12.1-57.18"}, vr.CANNOT_COMPARE),
    ],
)
def test_bounds_are_included_or_excluded_as_stated(
    version: str, stated: dict[str, str], where: str
) -> None:
    assert vr.compare(version, [stated]) == where


def test_every_version_and_no_range_at_all() -> None:
    assert vr.compare("3.1", [{"any": True}]) == vr.INSIDE
    assert vr.compare("", [{"any": True}]) == vr.INSIDE
    # A source that states no version leaves nothing to hold a version against.
    assert vr.compare("3.1", []) == vr.NOT_STATED
    # Inside one range is inside, whatever another range could not say.
    mixed = [{"exact": "r1.2"}, {"to_excluding": "4.0"}]
    assert vr.compare("3.1", mixed) == vr.INSIDE
    assert vr.compare("4.1", mixed) == vr.CANNOT_COMPARE
    assert vr.plain("5.15.0") == (5, 15) and vr.plain("r1.2") is None and vr.plain("0") == (0,)


# What a record states beside the bounds of a range is part of the range: a condition it holds
# under, an update of an exact version, every version, or no version at all.
WINDOWS = {"any": True, "only_with": ["Microsoft Windows"]}
BEFORE_2 = {"to_excluding": "2.0"}


def test_a_condition_stays_with_the_range_it_was_stated_for() -> None:
    # Stated for every version on one system, and before 2.0 anywhere.
    where, deciding = vr.stand("5.0", [BEFORE_2, WINDOWS])
    assert (where, deciding) == (vr.INSIDE, [WINDOWS])
    assert vr.conditions(deciding) == (["Microsoft Windows"], [])
    # Below 2.0 it holds anywhere, and no fixed version is named: on that system none is.
    where, deciding = vr.stand("1.5", [BEFORE_2, WINDOWS])
    assert where == vr.INSIDE and vr.conditions(deciding) == ([], [])
    assert vr.fixed_in("1.5", [BEFORE_2, WINDOWS]) == []
    assert vr.fixed_in("1.5", [BEFORE_2]) == ["2.0"]
    # An edition is a condition too.
    paid = {"to_excluding": "9.0", "only_for": "enterprise"}
    assert vr.conditions(vr.stand("8.1", [paid])[1]) == ([], ["enterprise"])
    # Each kind of condition is said only when every deciding range carries it: one range for
    # an edition and one for every edition, both on the same hardware, is "on that hardware".
    box = ["Acme Box"]
    both = [{**paid, "only_with": box}, {"to_excluding": "9.5", "only_with": box}]
    assert vr.conditions(both) == (box, [])
    differing = [paid, {"to_excluding": "9.5", "only_with": box}]
    assert vr.conditions(differing) == ([], [])
    # Then no one condition can be said, and yet none of the ranges holds without one.
    assert vr.conditions_vary(differing) is True
    assert vr.conditions_vary(both) is False and vr.conditions_vary([paid, BEFORE_2]) is False
    assert vr.conditions_vary([]) is False


def test_no_version_stated_beside_a_range_is_not_outside() -> None:
    unstated = {"unstated": True}
    assert vr.stand("3.0", [BEFORE_2, unstated]) == (vr.NOT_STATED, [unstated])
    assert vr.stand("1.0", [BEFORE_2, unstated]) == (vr.INSIDE, [BEFORE_2])
    assert vr.stand("3.0", [BEFORE_2])[0] == vr.OUTSIDE
    # No version recorded: a range could have told; a record that states none could not.
    assert vr.stand("", [BEFORE_2, unstated])[0] == vr.UNKNOWN
    assert vr.stand("", [unstated])[0] == vr.NOT_STATED
    assert vr.stand("", [])[0] == vr.NOT_STATED and vr.stand("3.1", [])[0] == vr.NOT_STATED
    assert vr.stand("", [{"any": True}])[0] == vr.INSIDE


def test_an_update_of_a_version_is_not_the_version() -> None:
    patched = {"exact": "2019.4", "update": "hotfix5"}
    # The record names one update of 2019.4: which update is installed is not in a version.
    assert vr.stand("2019.4", [patched]) == (vr.CANNOT_COMPARE, [patched])
    assert vr.stand("2020.1", [patched])[0] == vr.OUTSIDE
    assert vr.stand("2019.4", [{"exact": "2019.4"}])[0] == vr.INSIDE


def test_a_statement_that_was_cut_short_is_never_read_as_outside() -> None:
    assert vr.stand("430.0", [{"exact": "1.0"}], truncated=True)[0] == vr.CANNOT_COMPARE
    assert vr.stand("1.0", [{"exact": "1.0"}], truncated=True)[0] == vr.INSIDE


def test_a_fixed_version_that_another_range_states_as_affected_is_not_named() -> None:
    assert vr.fixed_in("1.0", [BEFORE_2, {"to": "3.0"}]) == []
    assert vr.fixed_in("1.0", [BEFORE_2, {"from": "2.5", "to": "3.0"}]) == ["2.0"]


def test_an_update_limits_whatever_it_is_stated_with() -> None:
    # "Every version, service pack 2" is not every version, and a range with an update is not
    # the range: a version does not say which update is run.
    for stated in ({"any": True, "update": "sp2"}, {"to_excluding": "9.0", "update": "sp2"}):
        assert vr.stand("5.0", [stated]) == (vr.CANNOT_COMPARE, [stated])
    assert vr.stand("9.5", [{"to_excluding": "9.0", "update": "sp2"}])[0] == vr.OUTSIDE
    assert vr.stand("", [{"any": True, "update": "sp2"}])[0] == vr.UNKNOWN
    assert vr.stand("5.0", [{"unstated": True, "update": "sp2"}])[0] == vr.NOT_STATED


def test_a_fixed_version_is_named_only_when_every_range_leaves_it_outside() -> None:
    # Another range that cannot be compared, or names an update of it, may still hold it.
    assert vr.fixed_in("1.0", [BEFORE_2, {"from": "2.0", "to_excluding": "3.0a"}]) == []
    assert vr.fixed_in("1.0", [BEFORE_2, {"exact": "2.0", "update": "sp1"}]) == []
    assert vr.fixed_in("1.0", [BEFORE_2, {"unstated": True}]) == []
    # A statement that was cut may hold it in the part that is not kept.
    assert vr.fixed_in("1.0", [BEFORE_2], truncated=True) == []
    assert vr.fixed_in("1.0", [BEFORE_2, {"from": "3.0", "to": "4.0"}]) == ["2.0"]


def test_a_version_the_source_lists_is_inside_whatever_its_form() -> None:
    ranges = [{"to_excluding": "5.2.20.RELEASE"}, {"from": "5.3.0", "to_excluding": "5.3.18"}]
    listed = ["5.2.18.RELEASE", "5.2.19.RELEASE", "5.3.17"]
    where, deciding = vr.stand("5.2.19.RELEASE", ranges, listed=listed)
    assert (where, deciding) == (vr.INSIDE, [{"exact": "5.2.19.RELEASE", "listed": True}])
    assert vr.stand(" 5.2.19.release ", ranges, listed=listed)[0] == vr.INSIDE
    # Not among the listed: the ranges decide, and what they cannot compare stays open.
    assert vr.stand("5.2.21.RELEASE", ranges, listed=listed)[0] == vr.CANNOT_COMPARE
    assert vr.stand("5.3.18", ranges, listed=listed)[0] == vr.CANNOT_COMPARE
    assert vr.stand("5.3.18", ranges[1:], listed=listed)[0] == vr.OUTSIDE
    # A list and no range at all: a version that is not listed is not said to be outside.
    assert vr.stand("9.9", [], listed=["1.0"])[0] == vr.CANNOT_COMPARE
    assert vr.stand("", [], listed=["1.0"])[0] == vr.UNKNOWN
    assert vr.stand("1.0", [], listed=["1.0"])[0] == vr.INSIDE


def test_a_bound_that_can_be_compared_decides_when_it_leaves_the_version_out() -> None:
    # "From 2.0-beta9, before 2.3.1": 2.14.1 is not before 2.3.1, whatever beta9 means.
    odd = {"from": "2.0-beta9", "to_excluding": "2.3.1"}
    assert vr.stand("2.14.1", [odd])[0] == vr.OUTSIDE
    # 2.1 is before 2.3.1, and whether it is from beta9 on is not ours to order.
    assert vr.stand("2.1", [odd]) == (vr.CANNOT_COMPARE, [odd])
    assert vr.stand("1.0", [{"from": "2.0", "to_excluding": "3.0-rc1"}])[0] == vr.OUTSIDE
    # So the fix of one range is named when the others leave it out by a bound that compares.
    ranges = [
        {"from": "2.13.0", "to_excluding": "2.15.0"},
        odd,
        {"from": "2.4", "to_excluding": "2.12.2"},
    ]
    assert vr.fixed_in("2.14.1", ranges) == ["2.15.0"]


def test_a_version_the_source_lists_is_never_named_as_the_fix() -> None:
    # Two records of one vulnerability, read as one: one says "before 2.0", the other lists 2.0.
    ranges = [{"from": "1.0", "to_excluding": "2.0"}]
    assert vr.fixed_in("1.5", ranges, listed=["1.5", "2.0"]) == []
    assert vr.fixed_in("1.5", ranges, listed=["1.5"]) == ["2.0"]
    assert vr.fixed_in("1.5", ranges) == ["2.0"]
