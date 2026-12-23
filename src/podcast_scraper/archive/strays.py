"""Leftover upload objects in the cold archive, listed and removed on request (#216).

An upload that rclone could not finish leaves a ``.partial`` (prod, 2026-12-11, batch 3 item 37),
and a process killed mid-attempt can leave an attempt's ``.upload`` temporary. Each upload now
removes its own, but strays written before that, or by a process that died, stay until someone
removes them. ``archive strays`` lists them; with ``--apply`` it deletes exactly the objects it
listed in the same run, and nothing it did not list.

Only objects older than ``min_age_s`` are listed, so an upload still in flight is never touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional, Tuple

#: An upload in flight takes minutes; a day leaves every live one alone.
DEFAULT_MIN_AGE_S = 24 * 3600


@dataclass
class Stray:
    """One leftover object: its key under the base path, its size and its modification time."""

    rel_key: str
    size: int
    modtime: str


@dataclass
class StrayReport:
    """What a run listed, removed, and failed to remove."""

    listed: List[Stray] = field(default_factory=list)
    removed: List[Stray] = field(default_factory=list)
    failed: List[Stray] = field(default_factory=list)
    too_new: int = 0

    def summary(self, *, applied: bool) -> str:
        """One line: counts and bytes."""
        listed = sum(s.size for s in self.listed)
        line = (
            f"{len(self.listed)} stray object(s), {listed} bytes, older than the minimum age; "
            f"{self.too_new} newer kept"
        )
        if applied:
            line += f"; removed {len(self.removed)}, failed {len(self.failed)}"
        return line


def _parse(modtime: str) -> Optional[datetime]:
    text = modtime.strip()
    if not text:
        return None
    # rclone prints RFC 3339 with up to nanoseconds; fromisoformat takes microseconds.
    head, dot, frac = text.partition(".")
    if dot:
        digits = "".join(c for c in frac if c.isdigit())
        zone = frac[len(digits) :]
        text = f"{head}.{digits[:6]}{zone}"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def find_strays(
    entries: List[Tuple[str, int, str]], *, now: datetime, min_age_s: int = DEFAULT_MIN_AGE_S
) -> StrayReport:
    """The entries older than ``min_age_s``. An entry whose time cannot be read is kept out of
    the list, counted as too new: an object is removed only when it is known to be old."""
    report = StrayReport()
    for key, size, modtime in sorted(entries):
        when = _parse(modtime)
        if when is None or (now - when).total_seconds() < min_age_s:
            report.too_new += 1
            continue
        report.listed.append(Stray(key, size, modtime))
    return report


def remove_strays(backend: Any, report: StrayReport) -> StrayReport:
    """Delete exactly the listed objects, one ``deletefile`` each."""
    for stray in report.listed:
        (report.removed if backend.delete_key(stray.rel_key) else report.failed).append(stray)
    return report
