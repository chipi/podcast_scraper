"""A document body cut into the rows of ``corpus.segments`` (CRFC-005 §3.5).

Every character of the body lands in exactly one cut, so joining the cuts in ``seq`` order gives
the body back byte for byte; an evidence range (seq, offset) then resolves against the same text
the file holds. The pipeline's writer and the importer both cut with ``cut_body``, so a document
written either way has the same segments.

A cut ends where its segment's text ends: the characters between two segments (a newline, a
speaker label) belong to the turn after them, text before the first segment to cut 0 and text
after the last to the last cut. A segment's span is its ``char_start``/``char_end`` when every
segment has a usable pair (the ad-free base), else where its text is found in the body searching
forward from the previous one, and again past the turn's speaker label (its ``speaker_label``,
or a diarization ``SPEAKER_<n>``) when the match lies inside that label; a segment whose text is
not found has no cut of its own, and its text joins the next. With no segments, or none found,
the body is cut one line per segment with no times.
"""

from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class Cut:
    """One ``segments`` row: its position, its text and its times in milliseconds."""

    seq: int
    text: str
    start_ms: Optional[int]
    end_ms: Optional[int]


class DocumentCutError(ValueError):
    """The cuts do not join back to the body."""


def seconds_to_ms(value: Any) -> Optional[int]:
    """``floor(s * 1000 + 0.5)``; None for a missing or non-numeric time."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds):
        return None
    return math.floor(seconds * 1000 + 0.5)


def _times(segment: Mapping[str, Any]) -> tuple[Optional[int], Optional[int]]:
    start = seconds_to_ms(segment.get("start"))
    end = seconds_to_ms(segment.get("end"))
    if start is not None and end is not None and end < start:
        return None, None
    return start, end


def _offset(value: Any) -> Optional[int]:
    return None if isinstance(value, bool) or not isinstance(value, int) else value


def _explicit_ends(body: str, segments: Sequence[Mapping[str, Any]]) -> Optional[list[int]]:
    ends: list[int] = []
    previous = 0
    for segment in segments:
        start = _offset(segment.get("char_start"))
        end = _offset(segment.get("char_end"))
        if start is None or end is None or not previous <= start <= end <= len(body):
            return None
        ends.append(end)
        previous = end
    return ends


_SPACE = re.compile(r"\s*")
_DIARIZED_LABEL = re.compile(r"SPEAKER(?:_\d+)?: ")


def _past_label(body: str, pos: int, label: str) -> int:
    """``pos`` moved past a turn's ``<label>: `` when the body has one there, else ``pos``.

    A short entry ("on", "A") searched from ``pos`` was found inside the next line's label
    ("Llion Jones:", "SPEAKER_03:"), and a speaker saying their own name was found in their
    label: 73 boundaries of snapshot-prod-20261129 (141 cuts) split a label. So a match lying
    wholly inside the label is searched for again past it; a match that starts at the label (an
    entry whose own text starts with one) stands. The diarization label is skipped whatever the
    entry's stored label is: a body may number a voice ``SPEAKER: `` where the entry says
    SPEAKER_03."""
    at = _SPACE.match(body, pos).end()  # type: ignore[union-attr]
    if label and body.startswith(label + ": ", at):
        return at + len(label) + 2
    diarized = _DIARIZED_LABEL.match(body, at)
    return diarized.end() if diarized else pos


def _found_ends(body: str, segments: Sequence[Mapping[str, Any]]) -> list[Optional[int]]:
    ends: list[Optional[int]] = []
    pos = 0
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        label = str(segment.get("speaker_label") or "").strip()
        at = body.find(text, pos) if text else -1
        if at >= 0:
            past = _past_label(body, pos, label)
            if at + len(text) <= past:
                # Found inside the turn's label ("on" in "Llion Jones: "): its own words follow.
                at = body.find(text, past)
        if at < 0:
            ends.append(None)
            continue
        pos = at + len(text)
        ends.append(pos)
    return ends


def _line_cuts(body: str) -> list[Cut]:
    return [Cut(seq, line, None, None) for seq, line in enumerate(body.splitlines(keepends=True))]


def cut_body(body: str, segments: Optional[Sequence[Mapping[str, Any]]]) -> list[Cut]:
    """``body`` cut at its segments (``.segments.json`` entries), or one line per cut without.

    Raises ``DocumentCutError`` if the cuts would not join back to ``body``.
    """
    dict_segments = [s for s in (segments or []) if isinstance(s, Mapping)]
    explicit = _explicit_ends(body, dict_segments) if dict_segments else None
    found = explicit if explicit is not None else _found_ends(body, dict_segments)
    anchors = [(end, seg) for end, seg in zip(found, dict_segments) if end is not None]
    if not anchors:
        cuts = _line_cuts(body)
    else:
        anchors[-1] = (len(body), anchors[-1][1])
        cuts = []
        start = 0
        for end, segment in anchors:
            text = body[start:end]
            if text:
                start_ms, end_ms = _times(segment)
                cuts.append(Cut(len(cuts), text, start_ms, end_ms))
            start = end
    if "".join(cut.text for cut in cuts) != body:
        raise DocumentCutError("the cuts do not join back to the body")
    return cuts


def paragraph_cuts(body: str) -> list[Cut]:
    """An article body cut one paragraph per segment, the blank lines after a paragraph kept on
    it, no times."""
    cuts: list[Cut] = []
    current = ""
    for line in body.splitlines(keepends=True):
        if current and line.strip() and not current.splitlines()[-1].strip():
            cuts.append(Cut(len(cuts), current, None, None))
            current = ""
        current += line
    if current:
        cuts.append(Cut(len(cuts), current, None, None))
    if "".join(cut.text for cut in cuts) != body:
        raise DocumentCutError("the cuts do not join back to the body")
    return cuts


@dataclass(frozen=True)
class CutRange:
    """A character span of a body as positions in its cuts: the span starts at ``start_offset``
    in cut ``start_seq`` and ends, exclusive, at ``end_offset`` in cut ``end_seq``."""

    start_seq: int
    start_offset: int
    end_seq: int
    end_offset: int


def cut_range(cuts: Sequence[Cut], char_start: int, char_end: int) -> CutRange:
    """The body span ``[char_start, char_end)`` as a range over ``cuts`` (a search chunk's or a
    quote's range in ``search_chunks`` and ``evidence``). A span ending on a cut boundary ends in
    the cut before it, not at offset 0 of the next.

    Raises ``ValueError`` for a span outside the body or reversed.
    """
    starts: list[int] = []
    pos = 0
    for cut in cuts:
        starts.append(pos)
        pos += len(cut.text)
    if not cuts or not 0 <= char_start <= char_end <= pos:
        raise ValueError(f"span [{char_start}, {char_end}) is outside the body of {pos} chars")
    first = min(bisect.bisect_right(starts, char_start) - 1, len(cuts) - 1)
    if char_end == char_start:
        last = first
    else:
        last = bisect.bisect_left(starts, char_end) - 1
    return CutRange(
        start_seq=cuts[first].seq,
        start_offset=char_start - starts[first],
        end_seq=cuts[last].seq,
        end_offset=char_end - starts[last],
    )
