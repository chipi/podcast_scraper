"""Whether an insight's year is contradicted by what its speaker said (batch 4 item A6).

An insight that names a year is served with ``date_unverified`` when a relative-year phrase in the
quotes a reader is shown ("last year", "two years ago", "next year", "in 3 years", "this year")
resolves, against its item's publication year, only to years the insight does not name, and one
of the insight's years appears in none of those quotes. This is Eval's rule (eval-data
``projects/item67/rule_5g_year_absent.py``, the year part), unchanged: on the snapshot it was
measured on, 98 of its 155 hits were wrongly dated and 41 were not, so the flag says the date is
unverified, never that it is wrong. Read-time only: nothing stored changes.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Callable, Iterable, List, Match, Optional, Tuple, Union

#: What a surface shows beside a flagged insight, and its help text.
LABEL = "Date unverified"
HELP = "The year in this insight could not be matched to what the speaker said."

_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_NUM = {
    "a": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_NUMRX = r"(\d{1,2}|a|one|two|three|four|five|six|seven|eight|nine|ten)"


def _count(m: Match[str]) -> int:
    word = m.group(1).lower()
    return _NUM.get(word, int(word) if word.isdigit() else 0)


_RELATIVE: List[Tuple["re.Pattern[str]", Callable[[Match[str], int], int]]] = [
    (re.compile(r"\bthis\s+(?:past\s+|coming\s+)?year\b", re.I), lambda m, y: y),
    (re.compile(r"\b(?:last|previous)\s+year\b", re.I), lambda m, y: y - 1),
    (re.compile(r"\bnext\s+year\b", re.I), lambda m, y: y + 1),
    (re.compile(rf"\b{_NUMRX}\s+years?\s+ago\b", re.I), lambda m, y: y - _count(m)),
    (re.compile(rf"\bin\s+{_NUMRX}\s+years?\b", re.I), lambda m, y: y + _count(m)),
]


def _year_of(published_at: Union[datetime, date, str, None]) -> Optional[int]:
    """The publication year, in UTC for a timezone-aware time; a ``YYYY...`` string's year."""
    if isinstance(published_at, datetime):
        if published_at.tzinfo is not None:
            published_at = published_at.astimezone(timezone.utc)
        return published_at.year
    if isinstance(published_at, date):
        return published_at.year
    if isinstance(published_at, str) and re.match(r"\d{4}", published_at):
        return int(published_at[:4])
    return None


def date_unverified(
    text: Optional[str],
    quotes: Iterable[Optional[str]],
    published_at: Union[datetime, date, str, None],
) -> bool:
    """True when the insight ``text`` names a year that its ``quotes`` (the texts a reader is
    shown, in order) put in another year, against ``published_at``. False with no year in the
    text, no publication date, or no relative-year phrase that resolves."""
    named = {int(y) for y in _YEAR.findall(text or "")}
    year = _year_of(published_at)
    if not named or year is None:
        return False
    said = " ".join(q or "" for q in quotes)
    resolved = {f(m, year) for rx, f in _RELATIVE for m in rx.finditer(said)}
    absent = {y for y in named if str(y) not in said}
    return bool(resolved) and not (resolved & named) and bool(absent)
