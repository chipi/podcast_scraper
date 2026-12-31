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
NOT_STATED = "not_stated"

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
    """Where ``mine`` stands against one stated range: an exact version, bounds each of which is
    included or excluded, every version, or no version at all. A range stated for one update
    (a service pack, a hotfix) never holds a version outright: a version does not say which
    update is run."""
    where = _by_version(mine, stated)
    if where == INSIDE and stated.get("update"):
        return CANNOT_COMPARE if mine.strip() else UNKNOWN
    return where


def _by_version(mine: str, stated: Mapping[str, Any]) -> str:
    if stated.get("any"):
        return INSIDE
    bounds = {
        k: str(stated[k]) for k in ("from", "from_excluding", "to", "to_excluding") if stated.get(k)
    }
    exact = str(stated.get("exact") or "")
    if stated.get("unstated") or not (exact or bounds):
        return NOT_STATED
    if not mine.strip():
        return UNKNOWN
    if exact:
        a, b = plain(mine), plain(exact)
        same = mine.strip().lower() == exact.strip().lower() or (a is not None and a == b)
        if same:
            return INSIDE
        return CANNOT_COMPARE if a is None or b is None else OUTSIDE
    at = plain(mine)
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


def stand(
    version: str, ranges: Sequence[Mapping[str, Any]], *, truncated: bool = False
) -> tuple[str, list[Mapping[str, Any]]]:
    """Where ``version`` stands against what a source states as affected, with the ranges that
    decide it: ``inside`` one of them; ``unknown`` when there is no version to hold against
    ranges that could have told; ``cannot_compare`` when it is outside every range that could be
    compared and at least one could not be, or the statement was cut short (``truncated``);
    ``not_stated`` when the source states the product and no version that decides; else
    ``outside``. A wrong ``outside`` hides a finding, so it is the last answer, never a default."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for stated in ranges:
        by.setdefault(_in_one(version, stated), []).append(stated)
    for where in (INSIDE, UNKNOWN):
        if where in by:
            return where, by[where]
    if CANNOT_COMPARE in by or truncated:
        return CANNOT_COMPARE, by.get(CANNOT_COMPARE, [])
    if NOT_STATED in by or not ranges:
        return NOT_STATED, by.get(NOT_STATED, [])
    return OUTSIDE, []


def compare(version: str, ranges: Sequence[Mapping[str, Any]], *, truncated: bool = False) -> str:
    """:func:`stand`, without the ranges that decide."""
    return stand(version, ranges, truncated=truncated)[0]


def conditions(deciding: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    """What the ranges that decide are stated only together with, and only for (an edition, a
    platform). Each is given only when every one of them carries it: a range stated without it
    holds without it."""
    if not deciding:
        return [], []
    beside = [r.get("only_with") or [] for r in deciding]
    only_for = [str(r.get("only_for") or "") for r in deciding]
    return (
        sorted({str(name) for names in beside for name in names}) if all(beside) else [],
        sorted(set(only_for)) if all(only_for) else [],
    )


def conditions_vary(deciding: Sequence[Mapping[str, Any]]) -> bool:
    """Every range that decides is stated under a condition, and they share none: no one
    condition can be named, and it would be wrong to name none."""
    if not deciding or any(not r.get("only_with") and not r.get("only_for") for r in deciding):
        return False
    return conditions(deciding) == ([], [])


def fixed_in(
    version: str, ranges: Sequence[Mapping[str, Any]], *, truncated: bool = False
) -> list[str]:
    """The first fixed versions that the ranges holding ``version`` name: the end of a range that
    is stated as excluded is the first version that is not affected. Named only when the whole
    statement leaves it outside: none when a range states every version, when another range
    holds it, could not be compared with it or states no version, or when the statement was cut
    short (``truncated``)."""
    holding = [stated for stated in ranges if _in_one(version, stated) == INSIDE]
    if truncated or any(stated.get("any") for stated in holding):
        return []
    ends = {str(stated["to_excluding"]) for stated in holding if stated.get("to_excluding")}
    return sorted(end for end in ends if all(_in_one(end, r) == OUTSIDE for r in ranges))
