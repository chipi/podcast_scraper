"""0080 Revision 2's one alignment of cleaned turns to raw turns, imported by every 0080 script
written after the second step-5 read (database's rulings, 2026-12-14, conditions 2 and 7). The
migration's writer and its verify each keep their own implementation (condition 1); this one is the
prediction's.

A turn is ``[label, voice, seq, k, text]``: a ``Name:`` prefix in a segment's text (``k``, its index
among that segment's prefixes), the text running to the next prefix. Each side's turn is compared by
its normalised first 80 characters. difflib's opcodes over the two sequences propose pairs inside
``equal`` and ``replace`` blocks, position by position. A proposed pair is kept when:

- both normalised texts hold at least ``MIN_CHARS`` characters (condition 2a: "okay" against "okay
  so" scores 0.73, and two empty texts score 1.0);
- its ratio is at least ``RATIO``.

Each kept pair carries its ratio and its margin: its ratio less the best ratio of the cleaned turn
against any other raw turn within ``WINDOW`` turns either side (negative when another raw turn
matches better). ``swap_guard_ok`` is condition 2b, applied by the caller to a prefix on a swap
label before it rewrites it."""

import difflib
import re
from typing import Dict, List, NamedTuple

TURN = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
MIN_CHARS = 20
RATIO = 0.6
SWAP_RATIO = 0.8
SWAP_MARGIN = 0.15
WINDOW = 3


class Pair(NamedTuple):
    raw: int
    ratio: float
    margin: float


def turns(rows) -> List[list]:
    """``rows``: ``(seq, voice, text)`` in seq order."""
    out: list = []
    for seq, voice, t in rows:
        t = t or ""
        ms = list(TURN.finditer(t))
        if not ms:
            if out:
                out[-1][4] += t
            continue
        if ms[0].start() > 0 and out:
            out[-1][4] += t[: ms[0].start()]
        for k, m in enumerate(ms):
            end = ms[k + 1].start() if k + 1 < len(ms) else len(t)
            out.append([m.group(1), voice, seq, k, t[m.end() : end]])
    return out


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()


def _ratio(x: str, y: str) -> float:
    return difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()


def align(rt: List[list], ct: List[list], min_chars: int = MIN_CHARS) -> Dict[int, Pair]:
    """``{cleaned turn index: Pair}`` for the kept pairs. ``min_chars=0`` is the unguarded
    alignment, for diagnostics only (what the floor removed)."""
    a = [norm(x[4])[:80] for x in rt]
    b = [norm(x[4])[:80] for x in ct]
    out: Dict[int, Pair] = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag not in ("equal", "replace"):
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            if len(a[i]) < min_chars or len(b[j]) < min_chars or not a[i] or not b[j]:
                continue
            r = _ratio(a[i], b[j])
            if r < RATIO:
                continue
            others = [
                _ratio(a[x], b[j])
                for x in range(max(0, i - WINDOW), min(len(a), i + WINDOW + 1))
                if x != i
            ]
            out[j] = Pair(i, r, r - max(others, default=0.0))
    return out


def swap_guard_ok(p: Pair) -> bool:
    return p.ratio >= SWAP_RATIO and p.margin >= SWAP_MARGIN
