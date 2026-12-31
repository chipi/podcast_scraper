"""Whether a version lies in the ranges a source states as affected.

Only what can be compared safely is compared: two versions that are plain dotted numbers
(``5.15.16``), or two that are the same text. Anything else is said to be not comparable, and is
left for a person: a wrong order would hide a real finding or raise a false one. Measured on the
vulnerabilities CISA lists as exploited (2026-12-31), 70% state plain dotted numbers only.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

INSIDE, OUTSIDE, UNKNOWN, CANNOT_COMPARE = "inside", "outside", "unknown", "cannot_compare"

_PLAIN = re.compile(r"\d+(\.\d+)*")


def plain(version: str) -> Optional[tuple[int, ...]]:
    """The numbers of a plain dotted version, or None for any other form. Trailing zeros do not
    count: 5.15 and 5.15.0 are the same version."""
    text = version.strip()
    if not _PLAIN.fullmatch(text):
        return None
    numbers = [int(part) for part in text.split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


def _in_one(mine: str, stated: Mapping[str, Any]) -> str:
    """Whether ``mine`` lies in one stated range: an exact version, or bounds each of which is
    included or excluded."""
    exact = str(stated.get("exact") or "")
    if exact:
        if mine.strip().lower() == exact.strip().lower():
            return INSIDE
        a, b = plain(mine), plain(exact)
        return CANNOT_COMPARE if a is None or b is None else (INSIDE if a == b else OUTSIDE)
    at = plain(mine)
    bounds = {
        k: str(stated[k]) for k in ("from", "from_excluding", "to", "to_excluding") if stated.get(k)
    }
    if not bounds:
        return INSIDE
    read = {k: plain(v) for k, v in bounds.items()}
    if at is None or any(v is None for v in read.values()):
        return CANNOT_COMPARE
    checks = (
        ("from", lambda bound: at >= bound),
        ("from_excluding", lambda bound: at > bound),
        ("to", lambda bound: at <= bound),
        ("to_excluding", lambda bound: at < bound),
    )
    return INSIDE if all(test(read[k]) for k, test in checks if k in read) else OUTSIDE


def compare(
    version: str, ranges: Sequence[Mapping[str, Any]], *, every_version: bool = False
) -> str:
    """Where ``version`` stands against what a source states as affected: ``inside`` one of the
    ranges, ``outside`` all of them, ``unknown`` when there is no version to hold against them, or
    ``cannot_compare`` when it is outside every range that could be compared and at least one
    could not be. A source that states every version leaves nothing to compare."""
    if every_version:
        return INSIDE
    if not version.strip():
        return UNKNOWN
    found = {_in_one(version, stated) for stated in ranges}
    if INSIDE in found:
        return INSIDE
    if CANNOT_COMPARE in found:
        return CANNOT_COMPARE
    return OUTSIDE if found else UNKNOWN


def fixed_in(version: str, ranges: Sequence[Mapping[str, Any]]) -> list[str]:
    """The first fixed versions that the ranges holding ``version`` name: the end of a range that
    is stated as excluded is the first version that is not affected."""
    return sorted(
        {
            str(stated["to_excluding"])
            for stated in ranges
            if stated.get("to_excluding") and _in_one(version, stated) == INSIDE
        }
    )
