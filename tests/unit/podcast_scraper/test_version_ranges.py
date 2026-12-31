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
    assert vr.compare("3.1", [], every_version=True) == vr.INSIDE
    assert vr.compare("", [], every_version=True) == vr.INSIDE
    # A source that states no version leaves nothing to hold a version against.
    assert vr.compare("3.1", []) == vr.UNKNOWN
    # Inside one range is inside, whatever another range could not say.
    mixed = [{"exact": "r1.2"}, {"to_excluding": "4.0"}]
    assert vr.compare("3.1", mixed) == vr.INSIDE
    assert vr.compare("4.1", mixed) == vr.CANNOT_COMPARE
    assert vr.plain("5.15.0") == (5, 15) and vr.plain("r1.2") is None and vr.plain("0") == (0,)
