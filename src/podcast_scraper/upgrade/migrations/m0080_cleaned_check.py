"""Independent check of a cleaned-text rename: buckets recomputed from the BEFORE state.

Pure functions, no database. Given the raw and cleaned turns before a write and the cleaned
text after it, :func:`cleaned_check` decides for every cleaned turn prefix whether it should have
been rewritten to a voice's new label or left, and reports each place where the after text
disagrees. It shares no code with the writer it checks.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

_PREFIX = re.compile(r"^([^\n:]{1,60}):", re.MULTILINE)
_PLACEHOLDER = "\x00LABEL\x00:"

_FLOOR = 20
_MIN_RATIO = 0.6
_SWAP_RATIO = 0.8
_SWAP_MARGIN = 0.15
_WINDOW = 3
_KEEP = 80


class _Turn(NamedTuple):
    label: str
    voice: Optional[str]
    seq: int
    k: int
    text: str


class _Pair(NamedTuple):
    idx: int
    ratio: float
    margin: float


def _turns(segments: Sequence[Tuple[int, Optional[str], str]]) -> List[_Turn]:
    """Turns of one variant from ``(seq, voice_id, text)`` segments in order."""
    out: List[_Turn] = []
    for seq, voice, text in segments:
        matches = list(_PREFIX.finditer(text))
        if not matches:
            if out:
                out[-1] = out[-1]._replace(text=out[-1].text + text)
            continue
        head = text[: matches[0].start()]
        if head and out:
            out[-1] = out[-1]._replace(text=out[-1].text + head)
        for k, m in enumerate(matches):
            end = matches[k + 1].start() if k + 1 < len(matches) else len(text)
            out.append(_Turn(m.group(1), voice, seq, k, text[m.end() : end]))
    return out


def _norm(text: str) -> str:
    kept = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", kept).strip()[:_KEEP]


def _ratio(x: str, y: str) -> float:
    return difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()


def _align(a: List[str], b: List[str], floor: int) -> Dict[int, _Pair]:
    """Cleaned index -> (raw index, ratio, margin over the runner-up within 3 raw turns)."""
    pairs: Dict[int, _Pair] = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag not in ("equal", "replace"):
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            x, y = a[i], b[j]
            if not x or not y or len(x) < floor or len(y) < floor:
                continue
            r = _ratio(x, y)
            if r < _MIN_RATIO:
                continue
            rivals = [
                _ratio(a[n], y)
                for n in range(max(0, i - _WINDOW), min(len(a), i + _WINDOW + 1))
                if n != i
            ]
            pairs[j] = _Pair(i, r, r - max(rivals, default=0.0))
    return pairs


def _sig(text: str) -> str:
    return _PREFIX.sub(_PLACEHOLDER, text)


def labels_only_changed(before: str, after: str) -> bool:
    """Whether ``after`` is ``before`` with only its turn-prefix labels substituted."""
    return _sig(before) == _sig(after)


def cleaned_check(
    raw_before: Sequence[Tuple[int, Optional[str], Optional[str], str]],
    cleaned_before: Sequence[Tuple[int, str]],
    cleaned_after: Sequence[Tuple[int, str]],
    voices: Mapping[str, Tuple[Optional[str], Optional[str]]],
) -> Tuple[Counter, List[str]]:
    """Bucket every cleaned prefix from the before state, check the after text against it.

    ``voices`` maps each listed voice id to ``(old, new)``; None means the voice id itself.
    Returns the bucket counts and the problems found, each naming the cleaned seq.
    """
    holders: Dict[str, Set[str]] = {}
    for _seq, vid, label, _text in raw_before:
        if vid:
            for held in (label or vid, vid):
                holders.setdefault(held, set()).add(vid)

    def old(v: str) -> str:
        return voices[v][0] or v

    def target(v: str) -> str:
        return voices[v][1] or v

    label_map: Dict[str, str] = {}
    for label, vs in holders.items():
        targets = {target(v) if v in voices else label for v in vs}
        if len(targets) == 1:
            label_map[label] = next(iter(targets))
    swap = {old(v) for v in voices} & {target(v) for v in voices}

    raw_turns = _turns([(s, v, t) for s, v, _l, t in raw_before])
    before = _turns([(s, None, t) for s, t in cleaned_before])
    after = _turns([(s, None, t) for s, t in cleaned_after])

    raw_norm = [_norm(t.text) for t in raw_turns]
    clean_norm = [_norm(t.text) for t in before]
    guarded = _align(raw_norm, clean_norm, _FLOOR)
    unguarded: Optional[Dict[int, _Pair]] = None

    buckets: Counter = Counter()
    decision: Dict[int, str] = {}
    for j, turn in enumerate(before):
        label = turn.label
        if label not in holders:
            continue
        p = guarded.get(j)
        weak = p is not None and not (p.ratio >= _SWAP_RATIO and p.margin >= _SWAP_MARGIN)
        if p is not None and label in swap and weak:
            bucket = "left_swap_below_guard"
        elif p is not None:
            v = raw_turns[p.idx].voice
            if v is None or v not in voices:
                bucket = "left_unlisted"
            elif label == target(v):
                bucket = "left_already_target"
            elif label != old(v):
                bucket = "left_names_another"
            else:
                bucket = "rewritten_aligned"
                decision[j] = target(v)
        elif label in swap:
            bucket = "left_unaligned_swap"
        elif label in label_map and label_map[label] != label:
            if unguarded is None:
                unguarded = _align(raw_norm, clean_norm, 0)
            q = unguarded.get(j)
            qv = raw_turns[q.idx].voice if q is not None else None
            if q is not None and not (qv is not None and qv in voices and label == old(qv)):
                bucket = "left_unguarded_disagrees"
            else:
                bucket = "rewritten_by_label"
                decision[j] = label_map[label]
        else:
            bucket = "left_unaligned_unchanged"
        buckets[bucket] += 1

    problems: List[str] = []
    if [(t.seq, t.k) for t in before] != [(t.seq, t.k) for t in after]:
        problems.append(
            f"cleaned prefixes differ in count or position: {len(before)} before, "
            f"{len(after)} after"
        )
    else:
        for j, (b, a) in enumerate(zip(before, after)):
            want = decision.get(j, b.label)
            if a.label != want:
                kind = "rewritten" if j in decision else "left"
                problems.append(
                    f"cleaned seq {b.seq} k {b.k}: {kind} prefix says {a.label!r}, "
                    f"expected {want!r} (before {b.label!r})"
                )

    seg_before = dict(cleaned_before)
    seg_after = dict(cleaned_after)
    for seq in sorted(set(seg_before) | set(seg_after)):
        if seq not in seg_before or seq not in seg_after:
            problems.append(f"cleaned seq {seq}: segment present on one side only")
        elif _sig(seg_before[seq]) != _sig(seg_after[seq]):
            problems.append(f"cleaned seq {seq}: text changed outside a prefix label")
    return buckets, problems
