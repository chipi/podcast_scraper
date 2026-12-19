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

A cut carries what Player shows per segment from the entry that ends it (its anchor): the
``speaker_label``, ``voice_type`` and ``speaker_role`` the entry states, ``voice_id`` (its
diarization ``speaker``, ``SPEAKER_NN``), and ``source_segment_id``,
the entry's 0-based position in the file (word timings are ``podcast_word_timings.words`` at that
position). A cut that absorbed entries carries its anchor's fields and counts the entries in
``absorbed``.
"""

from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

_VOICE_TYPES = frozenset({"person", "cameo", "commercial", "unknown", "unidentified"})


@dataclass(frozen=True)
class Cut:
    """One ``segments`` row: its position, its text, its times in milliseconds and its anchor's
    speaker fields; ``absorbed`` counts the entries without a cut of their own that joined it."""

    seq: int
    text: str
    start_ms: Optional[int]
    end_ms: Optional[int]
    speaker_label: Optional[str] = None
    voice_type: Optional[str] = None
    speaker_role: Optional[str] = None
    source_segment_id: Optional[str] = None
    absorbed: int = 0
    voice_id: Optional[str] = None

    def columns(self) -> dict[str, Any]:
        """The ``segments`` columns this cut fills (the writer adds the item and document)."""
        return {
            "seq": self.seq,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "speaker_label": self.speaker_label,
            "voice_type": self.voice_type,
            "speaker_role": self.speaker_role,
            "voice_id": self.voice_id,
            "source_segment_id": self.source_segment_id,
        }


class DocumentCutError(ValueError):
    """The cuts do not join back to the body."""


def _finite(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def seconds_to_ms(value: Any) -> Optional[int]:
    """``floor(s * 1000 + 0.5)``; None for a missing or non-numeric time."""
    seconds = _finite(value)
    return None if seconds is None else math.floor(seconds * 1000 + 0.5)


def ms_half_up(value: Any) -> Optional[int]:
    """A time already in milliseconds, ``floor(ms + 0.5)``: through seconds, ``2003.5`` came back
    as 2003.4999… and rounded down. None for a missing or non-numeric time."""
    ms = _finite(value)
    return None if ms is None else math.floor(ms + 0.5)


def _times(segment: Mapping[str, Any]) -> tuple[Optional[int], Optional[int]]:
    start = seconds_to_ms(segment.get("start"))
    end = seconds_to_ms(segment.get("end"))
    if start is not None and end is not None and end < start:
        return None, None
    return start, end


def _stated(segment: Mapping[str, Any], key: str) -> Optional[str]:
    value = segment.get(key)
    return value if isinstance(value, str) and value else None


def _anchor_fields(position: int, segment: Mapping[str, Any]) -> dict[str, Optional[str]]:
    """The entry's speaker fields as stored; a voice type the table does not allow is not."""
    voice_type = _stated(segment, "voice_type")
    return {
        "speaker_label": _stated(segment, "speaker_label"),
        "voice_type": voice_type if voice_type in _VOICE_TYPES else None,
        "speaker_role": _stated(segment, "speaker_role"),
        "voice_id": _stated(segment, "speaker"),
        "source_segment_id": str(position),
    }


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


_DIARIZED_ID = re.compile(r"SPEAKER(?:_\d+)?")


def turn_text(text: str, speaker_label: Optional[str]) -> str:
    """What the speaker said in a cut: its text without the turn's leading ``<label>: ``.

    The label is the cut's ``speaker_label``. When it has none, a leading diarization label
    (``SPEAKER: ``, ``SPEAKER_01: ``) is the turn's; when it is itself a diarization id
    (``SPEAKER_03``), a leading bare ``SPEAKER: `` is (3 cuts of snapshot-prod-20261129), but a
    numbered one is not: an entry's own text may start with one (``SPEAKER_01: Um, …`` under
    SPEAKER_00). Whitespace is stripped on both sides (database's rule b-iii, 2026-11-30)."""
    spoken = text.lstrip()
    if speaker_label and spoken.startswith(speaker_label + ": "):
        return spoken[len(speaker_label) + 2 :].strip()
    if not speaker_label:
        diarized = _DIARIZED_LABEL.match(spoken)
        if diarized:
            spoken = spoken[diarized.end() :]
    elif _DIARIZED_ID.fullmatch(speaker_label) and spoken.startswith("SPEAKER: "):
        spoken = spoken[len("SPEAKER: ") :]
    return spoken.strip()


def show_turn_label(
    text: str, label: Optional[str], shown: Optional[str], *, at_line_start: bool = True
) -> str:
    """``text`` with each line-start ``<label>:`` written ``<shown>:``: a read-time respelling of
    one segment's own turn label to the name every surface shows for its speaker. Text elsewhere
    in a line, and any other speaker's label, is left as it is. ``at_line_start`` is false when
    the text begins mid-line (a slice, or a cut that follows an unfinished line): its first line
    is then not a turn start."""
    if not label or not shown or shown == label:
        return text
    pattern = re.compile("^" + re.escape(label) + ":", re.MULTILINE)

    def respell(piece: str) -> str:
        return pattern.sub(lambda _: shown + ":", piece)

    if at_line_start:
        return respell(text)
    head, newline, rest = text.partition("\n")
    return head + newline + respell(rest)


def show_turns(
    parts: Sequence[tuple[str, Optional[str], Optional[str]]], *, at_line_start: bool = True
) -> list[str]:
    """Each ``(text, label, shown)`` of consecutive segments as a reader of their joined text sees
    its speaker: :func:`show_turn_label`, and where a segment's speaker (``shown``, else its
    ``label``) is not the name last printed above it, a turn prefix ``<name>: `` before it (a
    segment that opens mid-line begins a new line first). Split into segments, then substituted:
    the stored text is never searched for a name. A segment's own ``<label>:`` at a line start, or a
    diarization ``SPEAKER_nn:``, is a printed name; an empty or unlabelled segment is no change; the
    first labelled one has nothing printed above it to be mistaken for, so it adds none. A segment
    of the same shown name as the last printed is the same speaker."""
    out: list[str] = []
    printed: Optional[str] = None
    line_start = at_line_start
    for text, label, shown in parts:
        if not text:
            out.append(text)
            continue
        rendered = show_turn_label(text, label, shown, at_line_start=line_start)
        name = shown or label
        if name:
            own = False
            if label:
                scan = text if line_start else text.partition("\n")[2]
                own = re.search("^" + re.escape(label) + ":", scan, re.MULTILINE) is not None
            diarized = _DIARIZED_LABEL.match(text) if line_start else None
            if own:
                printed = name
            elif diarized:
                printed = diarized.group(0)[:-2]
            elif printed is None:
                printed = name
            elif name != printed:
                rendered = (
                    f"{name}: {rendered}"
                    if line_start
                    else "\n" + f"{name}: " + rendered.lstrip(" \t")
                )
                printed = name
        out.append(rendered)
        line_start = text.endswith("\n")
    return out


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
    # An entry's position is its place in the file, a malformed entry counted: word timings are
    # indexed that way (``podcast_word_timings.words``), as ``segments_view`` numbers the contract.
    file_positions = [i for i, s in enumerate(segments or []) if isinstance(s, Mapping)]
    dict_segments = [s for s in (segments or []) if isinstance(s, Mapping)]
    explicit = _explicit_ends(body, dict_segments) if dict_segments else None
    found = explicit if explicit is not None else _found_ends(body, dict_segments)
    if all(end is None for end in found):
        cuts = _line_cuts(body)
    else:
        last = max(i for i, end in enumerate(found) if end is not None)
        cuts = []
        start = 0
        waiting = 0
        for position, (end, segment) in enumerate(zip(found, dict_segments)):
            if end is None or position > last:
                waiting += 1
                continue
            end = len(body) if position == last else end
            text = body[start:end]
            if text:
                start_ms, end_ms = _times(segment)
                cuts.append(
                    Cut(
                        len(cuts),
                        text,
                        start_ms,
                        end_ms,
                        **_anchor_fields(file_positions[position], segment),
                        absorbed=waiting,
                    )
                )
                waiting = 0
            start = end
        if waiting and cuts:
            cuts[-1] = replace(cuts[-1], absorbed=cuts[-1].absorbed + waiting)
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
