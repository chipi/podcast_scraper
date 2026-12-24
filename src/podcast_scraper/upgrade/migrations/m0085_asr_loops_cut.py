"""0085 — ASR transcript loops cut from the served rows, from stored evidence (batch 4, rows).

The recogniser sometimes loops, writing one short passage over and over, and the loop is served as
transcript. ``transcription/asr_loops.py`` holds Eval's rule and the cut (``cut_until_clear``: the
loop's words after its first unit, again while the rule still flags the transcript, four rounds
at most); this migration applies that cut to the served rows of the listed items and moves every
surface built on them. Record: ``docs/wip/changes/0085_asr_loops_cut.md``.

Per listed item (``upgrade/lists/0085_asr_loops_cut.json``, item ids), the planner runs on the raw
document's rows. Its edits (a segment dropped, or trimmed to a new text that keeps its label) are
applied to the raw rows and, matched by ``(start_ms, end_ms, text)``, to the served ad-free rows;
an edit with no ad-free segment of the same times and text (an ad the ad cut already removed) is
raw only, and an item with no such match leaves its ad-free document alone. Segments are
renumbered 0..n-1 and each document's ``body_sha256`` is corrected in place; a document that ended
in a newline keeps it on its new last segment, as 0082 does. Then, in one transaction:

- the ad-free evidence and search chunks move with the text (an offset inside a trimmed segment
  follows the characters kept; a chunk over a dropped segment is rebounded or, when nothing of it is
  left, deleted); the evidence rows the record ruled to be loop text are deleted with the support
  rows on them, and so are the insights left with no support (their dependents first);
- ``podcast_word_timings``: a dropped segment's list goes, a trimmed segment's wholly cut timing
  words with it (an empty one only when its worded neighbours are all cut);
- ``podcast_ad_maps``: ranges and cut points shift, ``source_length`` becomes the new raw length,
  and a range holding the cut shrinks with its text; the two maps stale since 0072 and 0080
  (``REBUILT_MAPS``) are first rebuilt from the current raw and ad-free documents, and any other
  stale map refuses the run;
- the ``asr`` sidecar gains one ``untranscribed_speech`` entry for each round in the middle of the
  episode (the speech under the loop was never transcribed);
- the ``turns`` sidecar, when the item holds one, is derived again from the cut rows through the
  stage hook that owns the builder (``stage_hooks.turns_document_from_rows``).

An item with a translation sidecar or a language other than English is refused: a cut renumbers
turns, and a translation's units are keyed by them. Every write goes through ``ctx.rows`` (the
corpus writer would clear the ad map and the timings with a body replace), so the receipts hold the
old rows and the undo restores them. The embeddings of the deleted insights, quotes and chunks are
left for the targeted index step.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import accumulate
from os.path import commonprefix
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ... import stage_hooks
from ...db.schema import (
    content_items,
    corpus_migrations,
    evidence,
    insights,
    migration_receipts,
    segments,
)
from ...transcription import asr_loops
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0085_asr_loops_cut"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: The sha256 of the shipped list file's bytes, built from Eval's ``final_ids.json`` (sha256
#: ``7cab0725…``) by ``docs/wip/changes/0085_asr_loops_cut/build_list.py``.
LIST_SHA256: Optional[str] = "814ad2c30203c33801dc79272be1832519eb7036185537e367421885950866ee"
EXPECTED_ITEMS = 134

#: The evidence rows the record ruled to be loop text, by item id, and the insights left with no
#: support, which go with them (record §2, database 2026-12-23).
RULED_EVIDENCE: Dict[int, List[int]] = {
    787: [130326],
    1013: [288188],
    2958: [240689],
    3181: [152009],
    3407: [221456, 221458, 221483],
}
RULED_INSIGHTS: Dict[int, List[int]] = {1013: [147669], 3407: [113090]}

#: The two ad maps stale since 0080 (273) and 0072 (2974) renamed raw speaker labels after they
#: were built, rebuilt here from the current documents before the cut moves them (database D1,
#: 2026-12-23; record §4, ``admap_273.py`` and ``admap_rebuild.py``): 273's ad-free body is its
#: raw body without the first 94 characters and no other prefix, 2974's is its raw body whole.
#: Any other stale map refuses the run.
REBUILT_MAPS: Dict[int, Dict[str, Any]] = {
    273: {"excised_ranges": [[0, 94]], "preroll_cut_end": 94, "postroll_cut_start": None},
    2974: {"excised_ranges": [], "preroll_cut_end": None, "postroll_cut_start": None},
}
#: Items whose ad-free document the cut does not reach (the loop lies inside an ad the ad cut
#: removed). Verify checks it against this run's receipts.
UNTOUCHED_ADFREE: Tuple[int, ...] = (503, 2601)
#: The items whose ad map shrinks one range with the cut (record §4: the loop lies inside an ad
#: the ad cut already removed, "range 2" of each; the record does not say whether that is the
#: second or the third range, so verify counts the ranges that shrank per item, not which).
SHRUNK_RANGE_ITEMS: Tuple[int, ...] = (503, 2601)
#: The items the rule still flags after the cut: none (item 687 clears in its fourth round,
#: database D2, 2026-12-23).
EXPECTED_FLAGGED: Tuple[int, ...] = ()

#: The integers of the record's §4 prediction, by the names of ``counts`` below. Any one off
#: refuses the run, writing nothing (record §4b bar 2).
EXPECTED_COUNTS: Dict[str, int] = {
    "items_cut": 134,
    "later_rounds": 10,
    "stretch_words": 6890,
    "words_removed": 6891,
    "raw_documents": 134,
    "raw_segments_dropped": 881,
    "raw_segments_trimmed": 56,
    "raw_segments_renumbered": 3189,
    "adfree_documents": 132,
    "adfree_segments_dropped": 875,
    "adfree_segments_trimmed": 54,
    "adfree_segments_renumbered": 3164,
    "evidence_over_cut": 8,
    "evidence_after_cut": 908,
    "chunks_over_cut": 156,
    "chunks_after_cut": 360,
    "evidence_deleted": 7,
    "insights_deleted": 2,
    "insight_support": 7,
    "insight_attribution": 1,
    "insight_mentions": 20,
    "untranscribed_entries": 30,
    "admaps_written": 134,
    "admaps_rebuilt": 2,
    "admap_ranges_shrunk": 2,
    "timing_words_removed": 2913,
    "items_left_at_cap": 0,
}

_COUNTS = (
    "items_cut",
    "items_clear",
    "items_left_at_cap",
    "items_left_across_join",
    "items_left_unplaced",
    "rounds",
    "later_rounds",
    "stretch_words",
    "words_removed",
    "raw_documents",
    "raw_segments_dropped",
    "raw_segments_trimmed",
    "raw_segments_renumbered",
    "adfree_documents",
    "adfree_segments_dropped",
    "adfree_segments_trimmed",
    "adfree_segments_renumbered",
    "last_segment_cut",
    "segments_deleted",
    "segments_reinserted",
    "segments_text_updated",
    "documents_corrected",
    "evidence_over_cut",
    "evidence_after_cut",
    "evidence_moved",
    "evidence_deleted",
    "chunks_over_cut",
    "chunks_after_cut",
    "chunks_moved",
    "chunks_rebounded",
    "chunks_deleted",
    "insights_deleted",
    "insight_support",
    "insight_attribution",
    "insight_mentions",
    "cluster_members",
    "clusters_lowered",
    "timing_lists_dropped",
    "timing_lists_trimmed",
    "timing_words_removed",
    "admaps_written",
    "admaps_rebuilt",
    "admaps_absent",
    "admap_ranges_shrunk",
    "untranscribed_entries",
    "turns_written",
    "turns_unchanged",
    "turns_absent",
)

_LEFT_COUNT = {
    asr_loops.LEFT_AT_CAP: "items_left_at_cap",
    asr_loops.LEFT_ACROSS_JOIN: "items_left_across_join",
    asr_loops.LEFT_UNPLACED: "items_left_unplaced",
}

#: ``(item id, natural id or None)``: a natural id, when listed, is checked against the row.
Listed = Tuple[int, Optional[str]]


def parse_list(raw: bytes) -> List[Listed]:
    """The list's items, in item-id order."""
    items: Dict[int, Optional[str]] = {}
    for entry in json.loads(raw.decode("utf-8"))["items"]:
        item = int(entry["item_id"])
        if item in items:
            raise RowsRefused(f"{MIGRATION_ID}: item {item} is listed twice")
        natural = entry.get("natural_id")
        items[item] = None if natural is None else str(natural)
    return sorted(items.items())


def body_sha256(texts: Sequence[str]) -> str:
    """A document's ``body_sha256``: the sha256 of its joined segment text."""
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


def _rebuilt_points(
    item: int, body: Mapping[str, Any], spec: Mapping[str, Any], ranges: Sequence[Sequence[int]]
) -> List[str]:
    """A rebuilt map's pre- and post-roll points after the cut: each is the edge of the range the
    record named it on, as that range now stands, or None where the record has none."""
    out = []
    for key, side in (("preroll_cut_end", 1), ("postroll_cut_start", 0)):
        named = spec[key]
        edges = [r[side] for r in spec["excised_ranges"]]
        want = (
            None if named is None or len(ranges) != len(edges) else ranges[edges.index(named)][side]
        )
        if body.get(key) != want:
            out.append(f"ad map of item {item}: {key} is {body.get(key)}, the record's is {want}")
    return out


def rebuilt_map(
    body: Mapping[str, Any], spec: Mapping[str, Any], raw: str, adfree: str
) -> Dict[str, Any]:
    """A stale ad map rebuilt from the current documents: the record's ranges, their text in the
    current raw body, and its pre- and post-roll points; every other key as stored. Raises
    ``ValueError`` unless the map is stale, the ranges are in order inside the raw body, each
    point is a range's edge, and the ad-free body is the raw body without exactly those ranges."""
    if body.get("source_length") == len(raw):
        raise ValueError("its ad map is not stale, so the record's rebuild does not apply")
    ranges = [[int(a), int(b)] for a, b in spec["excised_ranges"]]
    edge = 0
    for a, b in ranges:
        if not edge <= a < b <= len(raw):
            raise ValueError(f"the record's ranges {ranges} are not in order inside the raw body")
        edge = b
    pre, post = spec["preroll_cut_end"], spec["postroll_cut_start"]
    if pre is not None and pre not in [b for _a, b in ranges]:
        raise ValueError(f"preroll_cut_end {pre} is not the end of a range")
    if post is not None and post not in [a for a, _b in ranges]:
        raise ValueError(f"postroll_cut_start {post} is not the start of a range")
    kept, at = [], 0
    for a, b in ranges:
        kept.append(raw[at:a])
        at = b
    if "".join(kept) + raw[at:] != adfree:
        raise ValueError("the ad-free document is not the raw document without the record's ranges")
    new = copy.deepcopy(dict(body))
    new.update(
        source_length=len(raw),
        excised_ranges=ranges,
        excised_texts=[raw[a:b] for a, b in ranges],
        chars_removed=sum(b - a for a, b in ranges),
        preroll_cut_end=pre,
        postroll_cut_start=post,
    )
    return new


#: A run of characters a trimmed segment keeps: ``(old offset, new offset, length)``.
Block = Tuple[int, int, int]


def _kept_blocks(old: str, new: str, start: int, end: int) -> List[Block]:
    """The characters ``plan_cut`` kept of ``old``, given the span ``[start, end)`` of the words it
    removed: what is left of the text before the span and after it, whitespace at the join
    dropped, and one space put between them or none. Raises ValueError when ``new`` is not that."""
    lead = old[:start]
    before = start if not lead.strip() else len(lead.rstrip())
    after = len(old) - len(old[end:].lstrip())
    for sep in ("", " "):
        if new == old[:before] + sep + old[after:]:
            blocks = [(0, 0, before), (after, before + len(sep), len(old) - after)]
            return [b for b in blocks if b[2]]
    raise ValueError("the trimmed text is not the old text less the removed words' span")


def trim_blocks(
    current: Sequence[asr_loops.Segment], words: Sequence[asr_loops.Word], rnd: asr_loops.CutRound
) -> Dict[int, List[Block]]:
    """For each segment the round trims: the characters it kept, from the words the planner
    removed (``rnd.removed``, placed by ``words``, the segments' ``segment_words``) rather than
    from comparing the texts, which cannot tell which of two equal runs was kept."""
    text = {s.seq: s.text or "" for s in current}
    cut: Dict[int, List[int]] = {}
    for k in rnd.removed:
        cut.setdefault(words[k].seq, []).append(k)
    out: Dict[int, List[Block]] = {}
    for seq, new in rnd.plan.items():
        if new is None:
            continue
        mine = cut.get(seq)
        if not mine:
            raise ValueError(f"segment {seq} is trimmed with no word removed from it")
        old = text[seq]
        end = words[mine[-1]].end if mine[-1] == rnd.last else len(old)
        out[seq] = _kept_blocks(old, new, words[mine[0]].start, end)
    return out


def _compose(first: Sequence[Block], then: Sequence[Block]) -> List[Block]:
    """The blocks of two trims in a row: what ``first`` kept of the original that ``then`` kept
    of the result."""
    out: List[Block] = []
    for a1, b1, n1 in first:
        for a2, b2, n2 in then:
            lo, hi = max(b1, a2), min(b1 + n1, a2 + n2)
            if lo < hi:
                out.append((a1 + lo - b1, b2 + lo - a2, hi - lo))
    return sorted(out)


class _Edit:
    """One document's cut: which segments are dropped, which trimmed, where each kept one goes
    (new seq, new character start), and how a position in the old text moves in the new.

    A trimmed segment's kept characters are the blocks the planner's removed words give
    (``trim_blocks``), and a position inside a removed stretch moves to the nearest kept
    character: the first at or after a start, the last before an end."""

    def __init__(
        self,
        who: str,
        texts: Sequence[str],
        edits: Mapping[int, Optional[str]],
        kept: Mapping[int, Sequence[Block]],
    ) -> None:
        self.old = list(texts)
        self.dropped = {q for q, t in edits.items() if t is None}
        self.trimmed = {q for q, t in edits.items() if t is not None}
        self.old_start: List[int] = []
        pos = 0
        for t in texts:
            self.old_start.append(pos)
            pos += len(t)
        self.old_len = pos
        self.new_seq: Dict[int, int] = {}
        self.new_start: Dict[int, int] = {}
        self.new_text: List[str] = []
        self._kept_old: List[int] = []
        self._blocks: Dict[int, List[Block]] = {}
        pos = 0
        for old, t in enumerate(texts):
            if old in self.dropped:
                continue
            new = edits[old] if old in self.trimmed else t
            assert new is not None
            if old in self.trimmed:
                blocks = sorted(kept.get(old, ()))
                if not blocks or any(t[a : a + n] != new[b : b + n] for a, b, n in blocks):
                    raise RowsRefused(
                        f"{who}: segment {old}: the kept characters are not its new text's"
                    )
                self._blocks[old] = blocks
            self.new_seq[old] = len(self.new_text)
            self.new_start[old] = pos
            self._kept_old.append(old)
            self.new_text.append(new)
            pos += len(new)
        if not self.new_text:
            raise RowsRefused(f"{who}: the cut leaves no segment")
        # The final newline rides on the last segment, as in m0082. Appended, so offsets inside
        # that segment do not move, and outside every removed range: ``body_end`` of the old end
        # stops before it.
        if texts[-1].endswith("\n") and not self.new_text[-1].endswith("\n"):
            self.new_text[-1] += "\n"
        self.joined = "".join(self.new_text)
        self._kept_starts = [self.new_start[q] for q in self._kept_old]

    def text_of(self, old: int) -> str:
        return self.new_text[self.new_seq[old]]

    def touched(self, first: int, last: int) -> bool:
        return any(x in self.dropped or x in self.trimmed for x in range(first, last + 1))

    def local_start(self, seq: int, off: int) -> Optional[int]:
        """The new offset in the segment of the first kept character at or after ``off``; None when
        the cut left none."""
        if seq not in self.trimmed:
            return off
        for a, b, n in self._blocks[seq]:
            if off < a + n:
                return b + max(off - a, 0)
        return None

    def local_end(self, seq: int, off: int) -> Optional[int]:
        """The new offset just past the last kept character before ``off``; None when none."""
        if seq not in self.trimmed:
            return off
        for a, b, n in reversed(self._blocks[seq]):
            if a < off:
                return b + min(off, a + n) - a
        return None

    def kept(self, i: int) -> bool:
        """Whether the character at old body index ``i`` stays."""
        q = bisect_right(self.old_start, i) - 1
        if q in self.dropped:
            return False
        if q not in self.trimmed:
            return True
        off = i - self.old_start[q]
        return any(a <= off < a + n for a, _b, n in self._blocks[q])

    def inside_removed(self, p: int) -> bool:
        """Whether a position between two characters has a removed one on both sides."""
        return 0 < p < self.old_len and not self.kept(p - 1) and not self.kept(p)

    def body_start(self, p: int) -> int:
        """The new body index of the first kept character at or after old body index ``p``."""
        if p >= self.old_len:
            return len(self.joined)
        q = max(bisect_right(self.old_start, p) - 1, 0)
        off = p - self.old_start[q]
        while q < len(self.old):
            if q not in self.dropped:
                loc = self.local_start(q, off) if q in self.trimmed else off
                if loc is not None and loc < len(self.text_of(q)):
                    return self.new_start[q] + loc
            q += 1
            off = 0
        return len(self.joined)

    def body_end(self, p: int) -> int:
        """The new body index just past the last kept character before old body index ``p``."""
        if p <= 0:
            return 0
        p = min(p, self.old_len)
        q = bisect_right(self.old_start, p - 1) - 1
        end = p - self.old_start[q]
        while q >= 0:
            if q not in self.dropped:
                loc = self.local_end(q, end) if q in self.trimmed else end
                if loc:
                    return self.new_start[q] + loc
            q -= 1
            end = len(self.old[q]) if q >= 0 else 0
        return 0

    def seq_at(self, new_pos: int) -> int:
        """The old seq of the kept segment holding new body index ``new_pos``."""
        return self._kept_old[bisect_right(self._kept_starts, new_pos) - 1]


#: A stretch the cut removed from a raw document: ``(old start, old end, new start, new end)``.
Stretch = Tuple[int, int, int, int]


def removed_stretches(old: Sequence[str], new: Sequence[str]) -> List[Stretch]:
    """Where the cut changed a document, from its segment texts before and after: for each run of
    segments that differ, the characters between the text they still share at the front and the
    text they share at the back. Segments are aligned whole, so a loop of equal segments cannot
    pull the match across the document."""
    out: List[Stretch] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        was, now = "".join(old[i1:i2]), "".join(new[j1:j2])
        o0, n0 = len("".join(old[:i1])), len("".join(new[:j1]))
        lead = len(commonprefix([was, now]))
        tail = len(commonprefix([was[::-1], now[::-1]]))
        tail = min(tail, len(was) - lead, len(now) - lead)
        out.append((o0 + lead, o0 + len(was) - tail, n0 + lead, n0 + len(now) - tail))
    return out


def _spells(body: Optional[str], label: Optional[str], words: Sequence[Any]) -> bool:
    """Whether a segment's timing words spell its spoken text (the text after its label)."""
    body = body or ""
    spoken = body[asr_loops.Segment(0, body, None, None, label).label_end :]
    got = [x for w in words for x in asr_loops.norm_words(str(w[2]))]
    return got == asr_loops.norm_words(spoken)


def _range_after_cut(cut: "_Edit", a: int, b: int) -> Tuple[int, int]:
    """An ad map range ``[a, b)`` of the old raw body in the new one. A range to the old body's end
    ends at the new one's: when the cut drops the segment that held the final newline, the newline
    rides on to the new last segment, outside the characters ``body_end`` maps (item 503)."""
    return cut.body_start(a), len(cut.joined) if b >= cut.old_len else cut.body_end(b)


def _shift(stretches: Sequence[Stretch], p: int) -> int:
    """How far an old position left of every removed stretch that ends at or before it moves."""
    return sum((oe - os) - (ne - ns) for os, oe, ns, ne in stretches if oe <= p)


def _renumbered(seqs: Sequence[int], dropped: Set[int]) -> int:
    """Kept segments after the first dropped one: those whose seq changes."""
    if not dropped:
        return 0
    first = min(dropped)
    return sum(1 for q in seqs if q > first and q not in dropped)


def _subsequence(small: Sequence[Any], big: Sequence[Any]) -> bool:
    it = iter(big)
    return all(any(x == y for y in it) for x in small)


def _timings_follow(before: Sequence[Any], after: Sequence[Any]) -> bool:
    """Whether each list of ``after`` is one of ``before``'s with words removed, in order: a list
    goes whole or loses words, and no word is changed or moved."""
    j = 0
    for lst in after:
        while j < len(before) and not _subsequence(lst, before[j]):
            j += 1
        if j == len(before):
            return False
        j += 1
    return True


def _span_words(texts: Sequence[str], at: Mapping[str, Any]) -> List[str]:
    """The plain words (lowercase letters, digits, apostrophes) of the text from ``at``'s start
    seq and offset to its end seq and offset."""
    start = sum(len(t) for t in texts[: at["start_seq"]]) + at["start_offset"]
    end = sum(len(t) for t in texts[: at["end_seq"]]) + at["end_offset"]
    return re.findall(r"[a-z0-9']+", "".join(texts)[start:end].lower())


def _has_words(segment_text: str, label: Optional[str]) -> bool:
    body = segment_text[asr_loops.Segment(0, segment_text, None, None, label).label_end :]
    return bool(re.search(r"\w", body))


_SERVED = text("""
    SELECT d.document_id FROM corpus.documents d
    WHERE d.item_id = :item AND d.kind = 'transcript' AND d.variant = :variant
      AND NOT EXISTS (SELECT 1 FROM corpus.documents s WHERE s.supersedes_id = d.document_id)
    """)


class AsrLoopsCutMigration(RowMigration):
    """0085: the ASR loops of the listed items cut from their served raw and ad-free rows."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0084.
    to_version = "2.8.35"
    description = "Cut the recogniser's loops from the served raw and ad-free rows of listed items"

    list_file: Path = LIST_FILE
    list_sha256: Optional[str] = LIST_SHA256
    expected_items: int = EXPECTED_ITEMS
    #: Receipts per table; None until the clone's dry run gives them (record §4: "given by the
    #: dry run").
    expected_receipts: Optional[Dict[str, int]] = None
    expected_counts: Optional[Dict[str, int]] = EXPECTED_COUNTS
    ruled_evidence: Dict[int, List[int]] = RULED_EVIDENCE
    ruled_insights: Dict[int, List[int]] = RULED_INSIGHTS
    rebuilt_maps: Mapping[int, Mapping[str, Any]] = REBUILT_MAPS
    untouched_adfree: Sequence[int] = UNTOUCHED_ADFREE
    shrunk_range_items: Sequence[int] = SHRUNK_RANGE_ITEMS
    expected_flagged: Sequence[int] = EXPECTED_FLAGGED

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Cut every listed item; refused, writing nothing, on the first item whose rows are not
        the record's, and when the counts are not its integers."""
        if self.list_sha256 is None:
            raise RowsRefused(f"{self.id}: the list's sha256 is not pinned (record §4b)")
        try:
            raw = self.list_file.read_bytes()
        except OSError as exc:
            raise RowsRefused(f"{self.id}: the list file {self.list_file.name}: {exc}") from exc
        items = parse_list(raw)
        if not stage_hooks.provides_turns_document_from_rows():
            raise RowsRefused(
                f"{self.id}: no loaded stage owns the turns_document_from_rows hook, so the "
                "turns of the cut items cannot be derived again"
            )
        if not stage_hooks.provides_turns_shape_problems():
            raise RowsRefused(
                f"{self.id}: no loaded stage owns the turns_shape_problems hook, so verify cannot "
                "check the shape of the cut items' turns (record §4b bar 6)"
            )
        listed = {i for i, _n in items}
        stray = {i for i in (*self.ruled_evidence, *self.ruled_insights) if i not in listed}
        if stray:
            raise RowsRefused(
                f"{self.id}: ruled rows name items {sorted(stray)} that are not listed"
            )
        counts = dict.fromkeys(_COUNTS, 0)
        done: Set[int] = set()
        left: List[str] = []
        for item, natural in items:
            cut = _ItemCut(self, ctx, item, natural, counts)
            if cut.run():
                done.add(item)
            if cut.left:
                left.append(f"{item}: {cut.left}")
        self._check_counts(counts)
        return RowResult(
            item_ids=done,
            message=(
                f"{len(done)} item(s) cut, as listed in {self.list_file.name} "
                f"sha256 {hashlib.sha256(raw).hexdigest()}; left as the rule still flags them: "
                f"{left or 'none'}"
            ),
            counts=counts,
        )

    def _check_counts(self, counts: Mapping[str, int]) -> None:
        if self.expected_counts is None:
            return
        off = [
            f"{k} {counts.get(k)} (expected {want})"
            for k, want in sorted(self.expected_counts.items())
            if counts.get(k) != want
        ]
        if off:
            raise RowsRefused(f"{self.id}: counts differ from the record's: {'; '.join(off)}")

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from this run's receipts, the current rows and the constants
        above: the list read is the pinned one, the cut items are the expected number, each
        document's segments are seq 0..n-1 whose joined text is its ``body_sha256`` with its
        evidence, chunks and timings inside it, the ad maps and turns follow their rules, the
        ruled rows are gone, the rule flags the expected items only, and nothing outside the cut
        items was written."""
        if self.list_sha256 is None:
            return False, "the list's sha256 is not pinned"
        raw = self.list_file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.list_sha256:
            return False, f"the list file read is not the measured one ({self.list_sha256})"
        listed = [i for i, _natural in parse_list(raw)]
        mid = conn.execute(
            select(corpus_migrations.c.migration_id).where(
                corpus_migrations.c.natural_id == MIGRATION_ID
            )
        ).scalar_one_or_none()
        run = conn.execute(
            select(func.max(migration_receipts.c.run_id)).where(
                migration_receipts.c.migration_id == mid
            )
        ).scalar_one_or_none()
        here = (migration_receipts.c.migration_id == mid, migration_receipts.c.run_id == run)
        by_table = {
            str(r[0]): int(r[1])
            for r in conn.execute(
                select(migration_receipts.c.target_table, func.count())
                .where(*here)
                .group_by(migration_receipts.c.target_table)
            )
        }
        if self.expected_receipts is not None and by_table != self.expected_receipts:
            return False, f"receipts per table {by_table}, expected {self.expected_receipts}"
        stamped = sorted(
            int(b["item_id"])
            for b in conn.execute(
                select(migration_receipts.c.before).where(
                    *here, migration_receipts.c.target_table == "content_items"
                )
            ).scalars()
        )
        if len(stamped) != self.expected_items:
            return False, f"{len(stamped)} item(s) stamped, expected {self.expected_items}"
        if stamped != listed:
            missing, extra = sorted(set(listed) - set(stamped)), sorted(set(stamped) - set(listed))
            return False, f"the stamped items are not the list's: missing {missing}, extra {extra}"
        if mid is None or run is None:
            return False, "this migration has no run"
        check = _Verify(conn, (int(mid), int(run)), stamped, self)
        bad = check.problems()
        if bad:
            return False, f"{len(bad)} problem(s), e.g. {bad[:3]}"
        before = check.unspelled_before
        return True, (
            f"{len(stamped)} item(s): their documents hold their segments' text, evidence, chunks "
            "and timings inside, and the rule flags the expected items only; "
            f"{len(before)} segment(s) on {len({i for i, _s in before})} item(s) whose timing "
            "words did not spell their text before the cut either"
        )


class _Verify:
    """The checks of ``verify_rows``, each reading current rows against this run's receipts."""

    def __init__(
        self,
        conn: Connection,
        run: Tuple[int, int],
        items: List[int],
        migration: AsrLoopsCutMigration,
    ) -> None:
        self.conn, self.run, self.items, self.cfg = conn, run, items, migration
        self._old: Dict[int, Dict[int, str]] = {}
        #: ``(item, seq)`` of the segments whose timing words did not spell their text before the
        #: cut either (:meth:`timing_words`).
        self.unspelled_before: List[Tuple[int, int]] = []
        self.here = (
            migration_receipts.c.migration_id == run[0],
            migration_receipts.c.run_id == run[1],
        )

    def receipts(
        self, table: str
    ) -> List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]]:
        return [
            (r[0], r[1])
            for r in self.conn.execute(
                select(migration_receipts.c.before, migration_receipts.c.after)
                .where(*self.here, migration_receipts.c.target_table == table)
                .order_by(migration_receipts.c.seq)
            )
        ]

    def served(self, item: int, variant: str) -> Optional[int]:
        got = self.conn.execute(_SERVED, {"item": item, "variant": variant}).scalar_one_or_none()
        return None if got is None else int(got)

    def texts(self, doc: int) -> List[str]:
        return [
            r[0]
            for r in self.conn.execute(
                text("SELECT text FROM corpus.segments WHERE document_id = :d ORDER BY seq"),
                {"d": doc},
            )
        ]

    def old_texts(self, doc: int) -> Dict[int, str]:
        """A cut document's segment texts as they stood before the apply, by old seq: the old rows
        in the receipts, and the rows no receipt touches (a seq with a receipt, before or after,
        is not an untouched one)."""
        if doc in self._old:
            return self._old[doc]
        old: Dict[int, str] = {}
        touched: Set[int] = set()
        for before, after in self.receipts("segments"):
            for state in (before, after):
                if state and int(state["document_id"]) == doc:
                    touched.add(int(state["seq"]))
            if before and int(before["document_id"]) == doc:
                old[int(before["seq"])] = before["text"]
        for r in self.conn.execute(
            text("SELECT seq, text FROM corpus.segments WHERE document_id = :d"), {"d": doc}
        ):
            if r.seq not in touched:
                old[int(r.seq)] = r.text
        self._old[doc] = old
        return old

    def problems(self) -> List[str]:
        bad: List[str] = []
        bad += self.outside()
        for before, _after in self.receipts("documents"):
            assert before is not None
            if before.get("kind") != "transcript" or before.get("variant") not in ("raw", "adfree"):
                bad.append(f"document {before.get('document_id')}: not a raw or ad-free transcript")
                continue
            bad += self.document(int(before["document_id"]), int(before["item_id"]))
        bad += self.trims()
        bad += self.timings()
        bad += self.timing_words()
        bad += self.chunk_words()
        bad += self.ad_maps()
        bad += self.flags()
        bad += self.renders()
        bad += self.turns()
        bad += self.asr()
        bad += self.untouched()
        bad += self.deleted()
        bad += self.clusters()
        bad += self.flagged()
        return bad

    def outside(self) -> List[str]:
        n = self.conn.execute(
            text(
                "SELECT count(*) FROM corpus.migration_receipts r WHERE r.migration_id ="
                " :m AND r.run_id = :r AND coalesce(r.before->>'item_id', r.after->>'item_id')"
                " IS NOT NULL AND coalesce(r.before->>'item_id', r.after->>'item_id')::bigint"
                " <> ALL(:items)"
            ),
            {"m": self.run[0], "r": self.run[1], "items": self.items},
        ).scalar_one()
        return [f"{n} receipt(s) name an item the cut did not reach"] if n else []

    def document(self, doc: int, item: int) -> List[str]:
        segs = self.conn.execute(
            text("SELECT seq, text FROM corpus.segments WHERE document_id = :d ORDER BY seq"),
            {"d": doc},
        ).all()
        if [s.seq for s in segs] != list(range(len(segs))):
            return [f"document {doc}: segment seqs are not 0..{len(segs) - 1}"]
        body = "".join(s.text for s in segs)
        out: List[str] = []
        stored = self.conn.execute(
            text("SELECT body_sha256 FROM corpus.documents WHERE document_id = :d"), {"d": doc}
        ).scalar_one()
        if stored != hashlib.sha256(body.encode("utf-8")).hexdigest():
            out.append(f"document {doc}: body_sha256 is not its segments'")
        old = self.old_texts(doc)
        if old and old[max(old)].endswith("\n") != body.endswith("\n"):
            had = old[max(old)].endswith("\n")
            out.append(f"document {doc}: the final newline is {'lost' if had else 'gained'}")
        last = len(segs) - 1
        lens = [len(s.text) for s in segs]
        starts = [0, *accumulate(lens)]
        for e in self.conn.execute(
            text(
                "SELECT evidence_id, start_seq, start_offset, end_seq, end_offset, char_start,"
                " char_end, text FROM corpus.evidence WHERE document_id = :d"
            ),
            {"d": doc},
        ):
            if not 0 <= e.start_seq <= e.end_seq <= last:
                out.append(f"evidence {e.evidence_id}: its seqs leave 0..{last}")
            elif e.char_start is None or body[e.char_start : e.char_end] != e.text:
                out.append(f"evidence {e.evidence_id}: not its char slice")
            elif (e.char_start, e.char_end) != (
                starts[e.start_seq] + e.start_offset,
                starts[e.end_seq] + e.end_offset,
            ):
                out.append(f"evidence {e.evidence_id}: its seq and offsets are not its char span")
        for k in self.conn.execute(
            text(
                "SELECT chunk_id, start_seq, start_offset, end_seq, end_offset"
                " FROM corpus.search_chunks WHERE document_id = :d"
            ),
            {"d": doc},
        ):
            if not 0 <= k.start_seq <= k.end_seq <= last:
                out.append(f"chunk {k.chunk_id}: its seqs leave 0..{last}")
            elif (
                not 0 <= k.start_offset <= lens[k.start_seq]
                or not 0 <= k.end_offset <= lens[k.end_seq]
                or (k.start_seq == k.end_seq and k.start_offset >= k.end_offset)
            ):
                out.append(f"chunk {k.chunk_id}: its offsets leave its segments' text")
        words = self.conn.execute(
            text(
                "SELECT words FROM corpus.podcast_word_timings WHERE item_id = :i"
                " AND document_id = :d"
            ),
            {"i": item, "d": doc},
        ).scalar_one_or_none()
        if words is not None and len(words) != len(segs):
            out.append(
                f"word timings of document {doc}: {len(words)} list(s), {len(segs)} segments"
            )
        return out

    def trims(self) -> List[str]:
        """No segment the cut changed is left empty or with only its label."""
        gone: Dict[Tuple[Any, Any, Any], str] = {}
        written: List[Tuple[Optional[str], Dict[str, Any]]] = []
        for before, aft in self.receipts("segments"):
            if aft is None:
                assert before is not None
                gone[(before["document_id"], before["start_ms"], before["end_ms"])] = before["text"]
            else:
                written.append((None if before is None else before["text"], aft))
        out = []
        for old, seg in written:
            if old is None:  # a renumbered segment: its old row is the deleted one with its times
                old = gone.get((seg["document_id"], seg["start_ms"], seg["end_ms"]))
            if (
                old is not None
                and old != seg["text"]
                and not _has_words(seg["text"], seg.get("speaker_label"))
            ):
                out.append(
                    f"segment {seg['document_id']}/{seg['seq']}: no word left after its label"
                )
        return out

    def timings(self) -> List[str]:
        out = []
        for before, _after in self.receipts("podcast_word_timings"):
            assert before is not None
            now = self.conn.execute(
                text(
                    "SELECT words FROM corpus.podcast_word_timings WHERE item_id = :i"
                    " AND document_id = :d"
                ),
                {"i": before["item_id"], "d": before["document_id"]},
            ).scalar_one_or_none()
            if now is None or not _timings_follow(before["words"], now):
                out.append(f"timing words of item {before['item_id']} are not the old ones cut")
        return out

    def timing_words(self) -> List[str]:
        """No cut item's raw document spells its text worse than before the cut: a segment whose
        timing words spelled its text (their normalised words are its spoken words; an empty one,
        a punctuation token, adds none) still does, and a segment the cut trimmed does, so a list
        kept for the wrong segment, or cut by the wrong words, shows. A segment that did not spell
        before the cut and is not trimmed is not the cut's (eval, 2026-12-24: 24 items on the
        clone); it is counted in :attr:`unspelled_before`. Old and new segments pair by their times,
        which the cut does not change, so a renumbered one follows its seq."""
        out: List[str] = []
        old_lists = {
            (int(b["item_id"]), int(b["document_id"])): b["words"]
            for b, _a in self.receipts("podcast_word_timings")
            if b is not None
        }
        old_rows: Dict[int, Dict[int, Tuple[Optional[str], Any, Any]]] = {}
        for before, _after in self.receipts("segments"):
            if before:
                old_rows.setdefault(int(before["document_id"]), {})[int(before["seq"])] = (
                    before.get("speaker_label"),
                    before["start_ms"],
                    before["end_ms"],
                )
        for item in self.items:
            doc = self.served(item, "raw")
            lists = (
                None
                if doc is None
                else self.conn.execute(
                    text(
                        "SELECT words FROM corpus.podcast_word_timings WHERE item_id = :i"
                        " AND document_id = :d"
                    ),
                    {"i": item, "d": doc},
                ).scalar_one_or_none()
            )
            if lists is None or doc is None:
                continue
            rows = self.conn.execute(
                text(
                    "SELECT seq, text, speaker_label, start_ms, end_ms FROM corpus.segments"
                    " WHERE document_id = :d ORDER BY seq"
                ),
                {"d": doc},
            ).all()
            if len(rows) != len(lists):  # reported by ``document``
                continue
            before_lists = old_lists.get((item, doc), lists)
            old_text = self.old_texts(doc)
            touched = old_rows.get(doc, {})
            old_at: Dict[Tuple[Any, Any], Tuple[int, Optional[str]]] = {}
            for r in rows:
                if int(r.seq) not in touched:
                    old_at[(r.start_ms, r.end_ms)] = (int(r.seq), r.speaker_label)
            for seq, (label, start, end) in touched.items():
                old_at[(start, end)] = (seq, label)
            wrong = []
            for row, lst in zip(rows, lists):
                now = _spells(row.text, row.speaker_label, lst)
                old = old_at.get((row.start_ms, row.end_ms))
                if old is None or old[0] >= len(before_lists) or old[0] not in old_text:
                    if not now:
                        wrong.append(int(row.seq))
                    continue
                trimmed = old_text[old[0]] != row.text
                spelled = _spells(old_text[old[0]], old[1], before_lists[old[0]])
                if not now and (trimmed or spelled):
                    wrong.append(int(row.seq))
                elif not now:
                    self.unspelled_before.append((item, int(row.seq)))
            if wrong:
                out.append(
                    f"timing words of item {item} do not spell their segments' text, e.g. raw "
                    f"seq {wrong[:3]} ({len(wrong)})"
                )
        return out

    def chunk_words(self) -> List[str]:
        """A chunk moved by the cut names words it named before: its new text's words are a
        subsequence of its old text's (equal for one that only moved)."""
        out: List[str] = []
        for before, after in self.receipts("search_chunks"):
            if before is None or after is None:
                continue
            now = self.conn.execute(
                text(
                    "SELECT start_seq, start_offset, end_seq, end_offset FROM corpus.search_chunks"
                    " WHERE chunk_id = :c"
                ),
                {"c": before["chunk_id"]},
            ).one_or_none()
            if now is None:
                continue
            doc = int(before["document_id"])
            old = self.old_texts(doc)
            then = _span_words([old.get(q, "") for q in range(max(old) + 1)], before)
            new = _span_words(self.texts(doc), dict(now._mapping))
            if not _subsequence(new, then):
                out.append(f"chunk {before['chunk_id']}: it names words it did not name before")
        return out

    def flags(self) -> List[str]:
        """Bar 4: an item's ``served`` and ``unusable`` are what they were (the cut writes
        neither; the receipts hold each item's row before)."""
        out: List[str] = []
        for before, _after in self.receipts("content_items"):
            assert before is not None
            now = self.conn.execute(
                text("SELECT served, unusable FROM corpus.content_items WHERE item_id = :i"),
                {"i": before["item_id"]},
            ).one()
            for column in ("served", "unusable"):
                if before[column] != getattr(now, column):
                    out.append(f"item {before['item_id']}: {column} is not what it was")
        return out

    def renders(self) -> List[str]:
        """None of the cut items holds a translation or a rendered transcript (the apply refuses
        both: a cut renumbers the turns their units are keyed by)."""
        out: List[str] = []
        translated = self.conn.execute(
            text(
                "SELECT DISTINCT item_id FROM corpus.item_sidecars WHERE kind = 'translation'"
                " AND item_id = ANY(:i)"
            ),
            {"i": self.items},
        ).scalars()
        out += [f"item {i}: it has a translation sidecar" for i in sorted(translated)]
        rendered = self.conn.execute(
            text(
                "SELECT DISTINCT item_id FROM corpus.documents WHERE kind = 'transcript'"
                " AND variant NOT IN ('raw', 'adfree', 'cleaned') AND item_id = ANY(:i)"
            ),
            {"i": self.items},
        ).scalars()
        out += [f"item {i}: it has a rendered transcript" for i in sorted(rendered)]
        return out

    def ad_maps(self) -> List[str]:
        out: List[str] = []
        seen: Set[int] = set()
        for before, _after in self.receipts("podcast_ad_maps"):
            assert before is not None
            item = int(before["item_id"])
            body = self.conn.execute(
                text(
                    "SELECT body FROM corpus.podcast_ad_maps"
                    " WHERE item_id = :i AND document_id = :d"
                ),
                {"i": item, "d": before["document_id"]},
            ).scalar_one()
            raw_doc = self.served(item, "raw")
            raw = "".join(self.texts(raw_doc)) if raw_doc is not None else ""
            ranges = body.get("excised_ranges") or []
            texts = body.get("excised_texts") or []
            if body.get("source_length") != len(raw):
                out.append(f"ad map of item {item}: source_length is not the raw length {len(raw)}")
            if body.get("chars_removed") != sum(b - a for a, b, *_r in ranges):
                out.append(f"ad map of item {item}: chars_removed is not the sum of its ranges")
            if len(texts) != len(ranges) or any(
                raw[a:b] != t for (a, b, *_r), t in zip(ranges, texts)
            ):
                out.append(
                    f"ad map of item {item}: an excised text is not the raw text at its range"
                )
            old_ranges = before["body"].get("excised_ranges") or []
            old_texts = before["body"].get("excised_texts") or []
            spec = self.cfg.rebuilt_maps.get(item)
            if spec is not None and raw_doc is not None:
                old_raw = "".join(t for _q, t in sorted(self.old_texts(raw_doc).items()))
                old_ranges = [list(r) for r in spec["excised_ranges"]]
                old_texts = [old_raw[a:b] for a, b in old_ranges]
                out += self._adfree_is_raw_less(item, raw, ranges, int(before["document_id"]))
                out += _rebuilt_points(item, body, spec, ranges)
            if raw_doc is None or not len(ranges) == len(texts) == len(old_ranges) == len(
                old_texts
            ):
                out.append(f"ad map of item {item}: its ranges and texts are not the ones it had")
                continue
            seen.add(item)
            old_segs = self.old_texts(raw_doc)
            cut = removed_stretches([old_segs[q] for q in sorted(old_segs)], self.texts(raw_doc))
            out += self._ranges_follow_cut(item, cut, raw, old_ranges, old_texts, ranges, texts)
        for item in sorted(set(self.cfg.shrunk_range_items) - seen):
            out.append(f"ad map of item {item}: 0 range(s) shrank, the record's rule is 1")
        for item in sorted(set(self.cfg.rebuilt_maps) - seen):
            out.append(f"ad map of item {item}: the record rebuilds it, and it was not written")
        return out

    def _adfree_is_raw_less(
        self, item: int, raw: str, ranges: Sequence[Sequence[int]], doc: int
    ) -> List[str]:
        """A rebuilt map's ad-free document is its raw body without the map's ranges."""
        kept, at = [], 0
        for a, b, *_r in ranges:
            kept.append(raw[at:a])
            at = b
        if "".join(kept) + raw[at:] != "".join(self.texts(doc)):
            return [f"ad map of item {item}: the ad-free body is not the raw body less its ranges"]
        return []

    def _ranges_follow_cut(
        self,
        item: int,
        cut: Sequence[Stretch],
        raw: str,
        old_ranges: Sequence[Sequence[int]],
        old_texts: Sequence[str],
        ranges: Sequence[Sequence[int]],
        texts: Sequence[str],
    ) -> List[str]:
        """Each range of an item's ad map against the stretches the cut removed from its raw
        document: a range that overlaps none is as it was (its text and length, its offsets
        moved by the characters removed before it), and the one range that holds the cut shrinks,
        on the items the record names, and no other does."""
        out: List[str] = []
        pre = f"ad map of item {item}"
        shrank = []
        for k, ((a, b, *_o), (na, nb, *_n)) in enumerate(zip(old_ranges, ranges)):
            hit = [s for s in cut if a < s[1] and s[0] < b]
            if nb - na < b - a:
                shrank.append(k)
                lost = [s for s in hit if not a <= s[0] <= s[1] <= b] or [
                    s for s in cut if not a <= s[0] <= s[1] <= b
                ]
                if lost:
                    out.append(f"{pre}: range {k} shrank but does not hold the cut {lost[0][:2]}")
                inside = [s for s in cut if a <= s[0] and s[1] <= b]
                kept_in = sum(ne - ns for _os, _oe, ns, ne in inside)
                top = b - _shift(cut, b)
                if na != a - _shift(cut, a) or not top - kept_in <= nb <= top:
                    out.append(f"{pre}: range {k} is not where the cut puts it")
                if raw[na:nb] != texts[k]:
                    out.append(
                        f"{pre}: range {k}: its text is not the new raw text at [{na}, {nb})"
                    )
            elif hit:
                out.append(f"{pre}: range {k} overlaps the cut but did not shrink")
            elif (na, nb) != (a - _shift(cut, a), b - _shift(cut, b)) or (
                texts[k] != old_texts[k] or nb - na != b - a
            ):
                out.append(f"{pre}: range {k} is not unchanged by the cut")
        want = 1 if item in self.cfg.shrunk_range_items else 0
        if len(shrank) != want:
            out.append(f"{pre}: {len(shrank)} range(s) shrank, the record's rule is {want}")
        return out

    def turns(self) -> List[str]:
        out: List[str] = []
        for before, after in self.receipts("item_sidecars"):
            state = after or before
            if not state or state.get("kind") != "turns":
                continue
            item = int(state["item_id"])
            raw_doc = self.served(item, "raw")
            if raw_doc is None:
                out.append(f"turns of item {item}: no raw document")
                continue
            lens = [len(t) for t in self.texts(raw_doc)]
            starts = [sum(lens[:k]) for k in range(len(lens))]
            body = self.conn.execute(
                text("SELECT body FROM corpus.item_sidecars WHERE item_id = :i AND kind = 'turns'"),
                {"i": item},
            ).scalar_one()
            for k, turn in enumerate(body.get("turns") or []):
                idx = turn.get("segment_idx") or []
                idx = idx if isinstance(idx, list) else [idx]
                if not idx or turn.get("char_start") is None:
                    continue
                if any(not isinstance(i, int) or not 0 <= i < len(lens) for i in idx):
                    out.append(f"turns of item {item}: turn {k} names a segment that is not there")
                    continue
                lo, hi = starts[idx[0]], starts[idx[-1]] + lens[idx[-1]]
                if not lo <= turn["char_start"] <= turn["char_end"] <= hi:
                    out.append(f"turns of item {item}: turn {k} leaves its segments' raw range")
            rows = self.conn.execute(
                text(
                    "SELECT s.item_id, s.seq, s.start_ms, s.end_ms, s.speaker_label, s.text,"
                    " s.voice_id, s.speaker_role, s.voice_type FROM corpus.segments s"
                    " WHERE s.item_id = :i AND s.document_id = :d ORDER BY s.seq"
                ),
                {"i": item, "d": raw_doc},
            ).all()
            broken = stage_hooks.turns_shape_problems(body, rows)
            if broken is None:
                out.append(f"turns of item {item}: no stage owns turns_shape_problems")
            elif broken:
                out.append(f"turns of item {item}: breaks the shape rules {sorted(broken)}")
        return out

    def asr(self) -> List[str]:
        out: List[str] = []
        for before, after in self.receipts("item_sidecars"):
            if not before or not after or after.get("kind") != "asr":
                continue
            old = dict(before["body"])
            new = dict(after["body"])
            old_list = old.pop("untranscribed_speech", None) or []
            new_list = new.pop("untranscribed_speech", None) or []
            if old != new or new_list[: len(old_list)] != old_list:
                out.append(f"asr sidecar of item {after['item_id']}: more than entries was added")
            if any(
                not {"start", "end", "speaker", "duration_s"} <= set(e) or e["end"] < e["start"]
                for e in new_list[len(old_list) :]
            ):
                out.append(f"asr sidecar of item {after['item_id']}: a malformed entry")
        return out

    def untouched(self) -> List[str]:
        out = []
        written = {
            (int(s["item_id"]), int(s["document_id"]))
            for table in ("documents", "segments")
            for b, a in self.receipts(table)
            if (s := b or a)
        }
        for item in self.cfg.untouched_adfree:
            doc = self.served(item, "adfree")
            if doc is not None and (item, doc) in written:
                out.append(f"the ad-free document of item {item} was written, the record leaves it")
        return out

    def deleted(self) -> List[str]:
        out = []
        for table, key in ((insights, insights.c.insight_id), (evidence, evidence.c.evidence_id)):
            gone = [int(b[key.name]) for b, a in self.receipts(table.name) if b and a is None]
            if (
                gone
                and self.conn.execute(
                    select(func.count()).select_from(table).where(key.in_(gone))
                ).scalar_one()
            ):
                out.append(f"a deleted {table.name} row is back")
        return out

    def clusters(self) -> List[str]:
        out = []
        for before, _after in self.receipts("clusters"):
            assert before is not None
            count, members = self.conn.execute(
                text(
                    "SELECT c.member_count, (SELECT count(*) FROM corpus.cluster_members m"
                    " WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id)"
                    " FROM corpus.clusters c WHERE c.build_id = :b AND c.cluster_id = :c"
                ),
                {"b": before["build_id"], "c": before["cluster_id"]},
            ).one()
            if count != members:
                out.append(f"cluster {before['build_id']}/{before['cluster_id']}: count {count}")
        return out

    def flagged(self) -> List[str]:
        """The rule, run on each cut item's rows as they stand, flags the expected items and no
        other: the others are the ones it cleared."""
        flagged: List[int] = []
        for item in self.items:
            doc = self.served(item, "raw")
            if doc is None:
                continue
            rows = self.conn.execute(
                text(
                    "SELECT seq, text, start_ms, end_ms, speaker_label FROM corpus.segments"
                    " WHERE item_id = :i AND document_id = :d ORDER BY seq"
                ),
                {"i": item, "d": doc},
            ).all()
            duration = self.conn.execute(
                select(content_items.c.duration_s).where(content_items.c.item_id == item)
            ).scalar_one()
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
                for r in rows
            ]
            if asr_loops.find_loop(segs, duration or 0) is not None:
                flagged.append(item)
        if sorted(flagged) != sorted(self.cfg.expected_flagged):
            return [
                f"still flagged by the rule: items {sorted(flagged)}, "
                f"expected {sorted(self.cfg.expected_flagged)}"
            ]
        return []


@dataclass
class _RuledPlan:
    """What deleting an item's ruled evidence writes, in the order it is written."""

    gone: List[int]
    evidence: List[int]
    supports: List[Dict[str, Any]] = field(default_factory=list)
    members: List[int] = field(default_factory=list)
    lowered: Dict[Tuple[int, int], int] = field(default_factory=dict)
    old_count: Dict[Tuple[int, int], int] = field(default_factory=dict)
    mentions: List[Dict[str, Any]] = field(default_factory=list)
    attribution: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class _Window:
    """A mid-episode round's audio: where the loop's stretch starts and ends, and whose voice."""

    start: float
    end: float
    speaker: Optional[str]

    def entry(self) -> Dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "duration_s": round(self.end - self.start, 3),
        }


class _ItemCut:
    """One item's cut: everything is read and checked first (a refusal writes nothing), then
    written in dependency order: raw segments, document, timings, ad map, ad-free segments,
    document, evidence, chunks, the ruled evidence and what hangs on it, the asr sidecar, turns,
    stamp."""

    def __init__(
        self,
        cfg: AsrLoopsCutMigration,
        ctx: RowContext,
        item: int,
        natural: Optional[str],
        counts: Dict[str, int],
    ) -> None:
        self.cfg, self.ctx, self.conn, self.rows = cfg, ctx, ctx.conn, ctx.rows
        self.item, self.listed_natural, self.counts = item, natural, counts
        self.natural = natural or str(item)
        self.left: Optional[str] = None

    def _refuse(self, why: str) -> RowsRefused:
        return RowsRefused(f"{self.cfg.id}: {self.natural}: {why}")

    def _served(self, variant: str, required: bool) -> Optional[int]:
        found = self.conn.execute(_SERVED, {"item": self.item, "variant": variant}).all()
        if len(found) > 1 or (required and not found):
            raise self._refuse(f"{len(found)} served {variant} transcript document(s), not 1")
        return int(found[0][0]) if found else None

    def _segment_rows(self, doc: int) -> List[Dict[str, Any]]:
        out = [
            dict(r)
            for r in self.conn.execute(
                select(segments)
                .where(segments.c.item_id == self.item, segments.c.document_id == doc)
                .order_by(segments.c.seq)
            ).mappings()
        ]
        if [s["seq"] for s in out] != list(range(len(out))):
            raise self._refuse(f"the segments of document {doc} are not seq 0..n-1")
        return out

    def run(self) -> bool:
        """Cut the item; False when the rule no longer flags it."""
        row = self.conn.execute(
            select(
                content_items.c.natural_id, content_items.c.language, content_items.c.duration_s
            ).where(content_items.c.item_id == self.item)
        ).one_or_none()
        if row is None:
            raise self._refuse("names no item (no content_items row)")
        self.natural = str(row.natural_id)
        if self.listed_natural is not None and self.listed_natural != self.natural:
            raise self._refuse(f"its natural id is not the list's {self.listed_natural}")
        self._check_translation(row.language)
        self.raw_doc = int(self._served("raw", True) or 0)
        self.raw_segs = self._segment_rows(self.raw_doc)
        asr_body = self.rows.get("item_sidecars", item_id=self.item, kind="asr")
        segs = [
            asr_loops.Segment(r["seq"], r["text"], r["start_ms"], r["end_ms"], r["speaker_label"])
            for r in self.raw_segs
        ]
        duration = asr_loops.duration_of(row.duration_s, asr_body["body"] if asr_body else None)
        try:
            result = asr_loops.cut_until_clear(segs, duration)
        except ValueError as exc:
            raise self._refuse(f"its words cannot be placed: {exc}") from exc
        self.left = result.left
        if result.left:
            self.counts[_LEFT_COUNT[result.left]] += 1
        if not result.rounds:
            self.counts["items_clear"] += 1
            return False
        final = {s.seq: s.text for s in result.segments}
        raw_edits: Dict[int, Optional[str]] = {
            r["seq"]: final.get(r["seq"])
            for r in self.raw_segs
            if r["seq"] not in final or final[r["seq"]] != r["text"]
        }
        self._count_rounds(result.rounds)
        windows, gone, words, kept = self._rounds(segs, result.rounds)
        raw_cut = _Edit(
            f"{self.cfg.id}: {self.natural}", [r["text"] for r in self.raw_segs], raw_edits, kept
        )
        self.raw_cut = raw_cut
        self._count_doc("raw", self.raw_segs, raw_cut)
        timings_plan = self._plan_timings(segs, words, gone)
        ad_map_plan = self._plan_ad_map()
        asr_plan = self._plan_asr(asr_body, windows)

        self.adfree_doc = self._served("adfree", False)
        self.ad_cut: Optional[_Edit] = None
        evidence_plan: List[Tuple[int, Dict[str, Any]]] = []
        ruled_plan: Optional[_RuledPlan] = None
        chunk_plan: List[Tuple[str, int, Dict[str, Any]]] = []
        if self.adfree_doc is not None:
            self.ad_segs = self._segment_rows(self.adfree_doc)
            ad_edits, ad_kept = self._match_adfree(raw_edits, kept)
            if ad_edits:
                self.ad_cut = _Edit(
                    f"{self.cfg.id}: {self.natural}",
                    [r["text"] for r in self.ad_segs],
                    ad_edits,
                    ad_kept,
                )
                self._count_doc("adfree", self.ad_segs, self.ad_cut)
                evidence_plan, deleted = self._plan_evidence(self.ad_cut)
                ruled_plan = self._plan_ruled(deleted)
                chunk_plan = self._plan_chunks(self.ad_cut)
        if self.ad_cut is None and (
            self.cfg.ruled_evidence.get(self.item) or self.cfg.ruled_insights.get(self.item)
        ):
            raise self._refuse("it has ruled evidence but no ad-free cut to delete it with")

        self._write_document_rows(self.raw_doc, self.raw_segs, raw_cut)
        if timings_plan is not None:
            self._write_timings(timings_plan)
        if ad_map_plan is not None:
            self._write_ad_map(ad_map_plan)
        if self.ad_cut is not None and self.adfree_doc is not None:
            self._write_document_rows(self.adfree_doc, self.ad_segs, self.ad_cut)
            for evidence_id, values in evidence_plan:
                if self.rows.update("evidence", {"evidence_id": evidence_id}, values):
                    self.counts["evidence_moved"] += 1
            self._write_chunks(chunk_plan)
            if ruled_plan is not None:
                self._write_ruled(ruled_plan)
        if asr_plan is not None:
            self._write_asr(asr_plan)
        self._turns()
        self.rows.update("content_items", {"item_id": self.item}, {"updated_at": func.now()})
        self.counts["items_cut"] += 1
        return True

    # -- reads that decide what is written

    def _check_translation(self, language: Optional[str]) -> None:
        """A cut renumbers turns, and a translation's units are keyed by their ids."""
        if not language or language.lower().split("-")[0].split("_")[0] != "en":
            raise self._refuse(
                f"language {language!r} is not English: a cut renumbers the turns its translation "
                "units are keyed by"
            )
        if self.conn.execute(
            text("SELECT 1 FROM corpus.item_sidecars WHERE item_id = :i AND kind = 'translation'"),
            {"i": self.item},
        ).first():
            raise self._refuse(
                "it has a translation sidecar: a cut renumbers the turns its units are keyed by"
            )
        if self.conn.execute(
            text(
                "SELECT 1 FROM corpus.documents WHERE item_id = :i AND kind = 'transcript'"
                " AND variant NOT IN ('raw', 'adfree', 'cleaned')"
            ),
            {"i": self.item},
        ).first():
            raise self._refuse(
                "it has a rendered transcript (an English render of a translation): a cut "
                "renumbers the turns its units are keyed by"
            )

    def _count_rounds(self, rounds: Sequence[asr_loops.CutRound]) -> None:
        self.counts["rounds"] += len(rounds)
        self.counts["later_rounds"] += len(rounds) - 1
        for rnd in rounds:
            self.counts["stretch_words"] += rnd.words
            self.counts["words_removed"] += len(rnd.removed)

    def _count_doc(self, variant: str, rows: Sequence[Mapping[str, Any]], cut: _Edit) -> None:
        self.counts[f"{variant}_documents"] += 1
        # Reported, not one of the record's integers (the clone's dry run measures it): the
        # documents whose last segment is cut, where the final newline has to be carried over.
        self.counts["last_segment_cut"] += (len(rows) - 1) in (cut.dropped | cut.trimmed)
        self.counts[f"{variant}_segments_dropped"] += len(cut.dropped)
        self.counts[f"{variant}_segments_trimmed"] += len(cut.trimmed)
        self.counts[f"{variant}_segments_renumbered"] += _renumbered(
            [r["seq"] for r in rows], cut.dropped
        )

    def _rounds(
        self, segs: List[asr_loops.Segment], rounds: Sequence[asr_loops.CutRound]
    ) -> Tuple[List[_Window], Set[int], List[asr_loops.Word], Dict[int, List[Block]]]:
        """Each mid-episode round's audio window, which of the original segments' words (by index
        in ``segment_words``) the rounds remove together, and the characters each trimmed segment
        keeps of its original text, by seq."""
        try:
            first_words = asr_loops.segment_words(segs)
        except ValueError as exc:
            raise self._refuse(f"its words cannot be placed: {exc}") from exc
        by_seq = {r["seq"]: r for r in self.raw_segs}
        alive = list(range(len(first_words)))
        gone: Set[int] = set()
        windows: List[_Window] = []
        kept: Dict[int, List[Block]] = {}
        current = list(segs)
        for rnd in rounds:
            words = asr_loops.segment_words(current)
            try:
                trimmed = trim_blocks(current, words, rnd)
            except ValueError as exc:
                raise self._refuse(f"a trim cannot be placed on its characters: {exc}") from exc
            for seq, blocks in trimmed.items():
                whole = [(0, 0, len(by_seq[seq]["text"]))]
                kept[seq] = _compose(kept.get(seq, whole), blocks)
            if not rnd.loop.at_end:
                a, b = by_seq[words[rnd.first].seq], by_seq[words[rnd.last].seq]
                start = round((a["start_ms"] or 0) / 1000, 3)
                end = max(start, round((b["end_ms"] or 0) / 1000, 3))
                windows.append(_Window(start, end, a["voice_id"]))
            drop = set(rnd.removed)
            gone |= {alive[k] for k in drop}
            alive = [x for k, x in enumerate(alive) if k not in drop]
            current = asr_loops.apply_plan(current, rnd.plan)
        return windows, gone, first_words, kept

    def _plan_timings(
        self, segs: List[asr_loops.Segment], words: List[asr_loops.Word], gone: Set[int]
    ) -> Optional[List[Any]]:
        """The new timing lists, or None when the item has none."""
        row = self.rows.get("podcast_word_timings", item_id=self.item, document_id=self.raw_doc)
        if row is None:
            return None
        lists = row["words"]
        if not isinstance(lists, list) or len(lists) != len(segs):
            raise self._refuse(
                f"its word timings are not one list per raw segment ({len(lists)} for {len(segs)})"
            )
        by_seq: Dict[int, List[int]] = {}
        for k, w in enumerate(words):
            by_seq.setdefault(w.seq, []).append(k)
        out: List[Any] = []
        for seg, lst in zip(segs, lists):
            q = seg.seq
            if q in self.raw_cut.dropped:
                self.counts["timing_lists_dropped"] += 1
                continue
            if q not in self.raw_cut.trimmed:
                out.append(lst)
                continue
            kept = self._trim_timings(seg, lst, by_seq.get(q, []), gone, words)
            self.counts["timing_lists_trimmed"] += 1
            self.counts["timing_words_removed"] += len(lst) - len(kept)
            out.append(kept)
        return out

    def _trim_timings(
        self,
        seg: asr_loops.Segment,
        lst: List[Any],
        mine: List[int],
        cut: Set[int],
        words: List[asr_loops.Word],
    ) -> List[Any]:
        """A trimmed segment's timing words without those wholly cut. An empty one (a punctuation
        token that normalises to no word) goes only when its nearest worded neighbours (one at an
        end of the list, else two) are all wholly cut."""
        body = seg.text or ""
        spoken = [k for k in mine if words[k].start >= seg.label_end]
        tw = [asr_loops.norm_words(str(w[2])) for w in lst]
        flat = [x for ws in tw for x in ws]
        if flat != asr_loops.norm_words(body[seg.label_end :]) or flat != [
            words[k].word for k in spoken
        ]:
            raise self._refuse(f"the timing words of raw seq {seg.seq} do not align with its text")
        pos = 0
        states: List[Optional[bool]] = []
        for ws in tw:
            span = spoken[pos : pos + len(ws)]
            pos += len(ws)
            if not span:
                states.append(None)
            elif all(k in cut for k in span):
                states.append(True)
            elif not any(k in cut for k in span):
                states.append(False)
            else:
                raise self._refuse(f"a timing word of raw seq {seg.seq} is split by the cut")
        out = []
        for k, (w, state) in enumerate(zip(lst, states)):
            if state is None:
                left = next((x for x in reversed(states[:k]) if x is not None), None)
                right = next((x for x in states[k + 1 :] if x is not None), None)
                state = {x for x in (left, right) if x is not None} == {True}
            if not state:
                out.append(w)
        return out

    def _plan_ad_map(self) -> Optional[Dict[str, Any]]:
        """The ad map after the cut (a stale one rebuilt first), or None when there is none."""
        keys = self.conn.execute(
            text("SELECT document_id FROM corpus.podcast_ad_maps WHERE item_id = :i"),
            {"i": self.item},
        ).all()
        if not keys:
            self.counts["admaps_absent"] += 1
            return None
        if len(keys) > 1:
            raise self._refuse("it has more than one ad map")
        self.map_key = {"item_id": self.item, "document_id": int(keys[0][0])}
        row = self.rows.get("podcast_ad_maps", **self.map_key)
        assert row is not None
        body: Dict[str, Any] = row["body"]
        old_raw = "".join(self.raw_cut.old)
        spec = self.cfg.rebuilt_maps.get(self.item)
        if spec is not None:
            doc = int(self.map_key["document_id"])
            if doc != self._served("adfree", False):
                raise self._refuse("its ad map is not on the served ad-free document")
            adfree = "".join(r["text"] for r in self._segment_rows(doc))
            try:
                body = rebuilt_map(body, spec, old_raw, adfree)
            except ValueError as exc:
                raise self._refuse(str(exc)) from exc
            self.counts["admaps_rebuilt"] += 1
        elif body.get("source_length") != len(old_raw):
            raise self._refuse(
                "its ad map is stale (source_length is not the raw length) and the record names"
                " no rebuild for it"
            )
        ranges = body.get("excised_ranges") or []
        texts = body.get("excised_texts") or []
        if (
            len(texts) != len(ranges)
            or body.get("chars_removed") != sum(b - a for a, b, *_r in ranges)
            or any(old_raw[a:b] != t for (a, b, *_r), t in zip(ranges, texts))
        ):
            raise self._refuse("its ad map is not what the record measured (ranges, texts, length)")
        cut = self.raw_cut
        new = copy.deepcopy(body)
        new_ranges = []
        for a, b, *rest in ranges:
            na, nb = _range_after_cut(cut, a, b)
            if nb <= na:
                raise self._refuse(f"the cut removes all of its ad map's range [{a}, {b})")
            if nb - na != b - a:
                self.counts["admap_ranges_shrunk"] += 1
            new_ranges.append([na, nb, *rest])
        for key, mapped in (
            ("preroll_cut_end", cut.body_end),
            ("postroll_cut_start", cut.body_start),
        ):
            point = body.get(key)
            if isinstance(point, int):
                if cut.inside_removed(point):
                    raise self._refuse(f"the cut removes the characters round its ad map's {key}")
                new[key] = mapped(point)
        new["excised_ranges"] = new_ranges
        new["excised_texts"] = [cut.joined[a:b] for a, b, *_r in new_ranges]
        new["chars_removed"] = sum(b - a for a, b, *_r in new_ranges)
        new["source_length"] = len(cut.joined)
        return new

    def _plan_asr(
        self, asr_body: Optional[Dict[str, Any]], windows: List[_Window]
    ) -> Optional[Dict[str, Any]]:
        """The asr sidecar's new body: an ``untranscribed_speech`` entry per mid-episode round."""
        if not windows:
            return None
        if asr_body is None:
            raise self._refuse(
                "it has no asr sidecar to hold the untranscribed_speech entries of its "
                "mid-episode loops"
            )
        new: Dict[str, Any] = copy.deepcopy(asr_body["body"])
        entries = list(new.get("untranscribed_speech") or [])
        added = 0
        for window in windows:
            entry = window.entry()
            if not any(
                e.get("start") == entry["start"] and e.get("end") == entry["end"] for e in entries
            ):
                entries.append(entry)
                added += 1
        if not added:
            return None
        new["untranscribed_speech"] = entries
        self.counts["untranscribed_entries"] += added
        return new

    def _match_adfree(
        self, raw_edits: Mapping[int, Optional[str]], kept: Mapping[int, Sequence[Block]]
    ) -> Tuple[Dict[int, Optional[str]], Dict[int, Sequence[Block]]]:
        """The raw edits on the ad-free rows, and the characters each trimmed one keeps (a matched
        segment has the raw one's text, so the raw blocks hold): each raw segment is found there by
        ``(start_ms, end_ms, text)``; one the ad cut removed is not there, and one found twice is
        refused."""
        by_key: Dict[Tuple[Any, Any, str], List[int]] = {}
        for r in self.ad_segs:
            by_key.setdefault((r["start_ms"], r["end_ms"], r["text"]), []).append(r["seq"])
        out: Dict[int, Optional[str]] = {}
        out_kept: Dict[int, Sequence[Block]] = {}
        for q, new in raw_edits.items():
            r = self.raw_segs[q]
            hits = by_key.get((r["start_ms"], r["end_ms"], r["text"]), [])
            if len(hits) > 1:
                raise self._refuse(
                    f"raw seq {q} matches more than one ad-free segment by its times and text"
                )
            if hits:
                if hits[0] in out:
                    raise self._refuse(f"ad-free seq {hits[0]} matches more than one raw edit")
                out[hits[0]] = new
                if new is not None:
                    out_kept[hits[0]] = kept[q]
        return out, out_kept

    def _plan_evidence(self, cut: _Edit) -> Tuple[List[Tuple[int, Dict[str, Any]]], List[int]]:
        """``(moves, deletions)``: the evidence to move onto the new text, and the ruled rows over
        a cut segment, to delete. One over a dropped segment that is not ruled refuses, and so does
        a ruled one that is not over a cut."""
        ruled = set(self.cfg.ruled_evidence.get(self.item, ()))
        first_touch = min(cut.dropped | cut.trimmed)
        plan: List[Tuple[int, Dict[str, Any]]] = []
        deleted: List[int] = []
        for e in self.conn.execute(
            text(
                "SELECT evidence_id, start_seq, start_offset, end_seq, end_offset, char_start,"
                " char_end, text FROM corpus.evidence"
                " WHERE item_id = :i AND document_id = :d ORDER BY evidence_id"
            ),
            {"i": self.item, "d": self.adfree_doc},
        ):
            over = cut.touched(e.start_seq, e.end_seq)
            if over:
                self.counts["evidence_over_cut"] += 1
            elif e.start_seq > first_touch:
                self.counts["evidence_after_cut"] += 1
            if e.evidence_id in ruled:
                if not over:
                    raise self._refuse(f"ruled evidence {e.evidence_id} is not over a cut segment")
                deleted.append(int(e.evidence_id))
                continue
            if any(x in cut.dropped for x in range(e.start_seq, e.end_seq + 1)):
                raise self._refuse(f"evidence {e.evidence_id} includes a dropped segment")
            so = cut.local_start(e.start_seq, e.start_offset)
            eo = cut.local_end(e.end_seq, e.end_offset)
            if so is None or eo is None:
                raise self._refuse(f"evidence {e.evidence_id} does not slice to its text after")
            cs = cut.new_start[e.start_seq] + so
            ce = cut.new_start[e.end_seq] + eo
            if cut.joined[cs:ce] != e.text:
                raise self._refuse(f"evidence {e.evidence_id} does not slice to its text after")
            now = {
                "start_seq": cut.new_seq[e.start_seq],
                "end_seq": cut.new_seq[e.end_seq],
                "start_offset": so,
                "end_offset": eo,
                "char_start": cs,
                "char_end": ce,
            }
            values = {k: v for k, v in now.items() if v != getattr(e, k)}
            if values:
                plan.append((int(e.evidence_id), values))
        if len(deleted) != len(ruled):
            raise self._refuse("a ruled evidence row is not over a cut segment of this item")
        return plan, deleted

    def _plan_ruled(self, deleted: List[int]) -> Optional[_RuledPlan]:
        """What deleting the ruled evidence takes with it, read and checked before any write: the
        support rows on it, and the insights left with no support at all, with their rows. An
        insight that keeps a support stays. The insights that lose everything must be the ruled
        ones; a canonical representative or member is refused, and so is a cluster whose count is
        not its members or would be left empty (as 0082)."""
        ruled_insights = set(self.cfg.ruled_insights.get(self.item, ()))
        if not deleted:
            if ruled_insights:
                raise self._refuse("a ruled insight has no ruled evidence to go with")
            return None
        doomed = set(deleted)
        supports: Dict[int, Set[int]] = {}
        for insight_id, evidence_id in self.conn.execute(
            text(
                "SELECT insight_id, evidence_id FROM corpus.insight_support WHERE insight_id IN"
                " (SELECT insight_id FROM corpus.insight_support WHERE evidence_id = ANY(:e))"
            ),
            {"e": deleted},
        ):
            supports.setdefault(int(insight_id), set()).add(int(evidence_id))
        gone = sorted(i for i, held in supports.items() if held <= doomed)
        if set(gone) != ruled_insights:
            raise self._refuse(f"the insights that lose all support {gone} are not the ruled ones")
        foreign = self.conn.execute(
            text(
                "SELECT count(*) FROM corpus.insights WHERE insight_id = ANY(:i) AND item_id <> :it"
            ),
            {"i": gone, "it": self.item},
        ).scalar_one()
        if foreign:
            raise self._refuse("a ruled insight belongs to another item")
        for table, query in (
            (
                "canonical_insight_members",
                "SELECT count(*) FROM corpus.canonical_insight_members WHERE insight_id = ANY(:i)",
            ),
            (
                "canonical_insights",
                "SELECT count(*) FROM corpus.canonical_insights"
                " WHERE representative_insight_id = ANY(:i)",
            ),
        ):
            n = self.conn.execute(text(query), {"i": gone}).scalar_one()
            if n:
                raise self._refuse(f"{n} {table} row(s) name a ruled insight")
        plan = _RuledPlan(gone=gone, evidence=list(deleted))
        plan.supports = [
            {"insight_id": i, "evidence_id": e}
            for i in sorted(supports)
            for e in sorted(supports[i] & doomed)
        ]
        for r in self.conn.execute(
            text(
                "SELECT member_id, build_id, cluster_id FROM corpus.cluster_members"
                " WHERE insight_id = ANY(:i) ORDER BY member_id"
            ),
            {"i": gone},
        ):
            plan.members.append(int(r.member_id))
            key = (int(r.build_id), int(r.cluster_id))
            plan.lowered[key] = plan.lowered.get(key, 0) + 1
        for build, cluster in sorted(plan.lowered):
            count, members = self.conn.execute(
                text(
                    "SELECT c.member_count, (SELECT count(*) FROM corpus.cluster_members m"
                    " WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id)"
                    " FROM corpus.clusters c WHERE c.build_id = :b AND c.cluster_id = :c"
                ),
                {"b": build, "c": cluster},
            ).one()
            if count != members or members - plan.lowered[(build, cluster)] < 1:
                raise self._refuse(
                    f"cluster {build}/{cluster} has member_count {count} for {members} member(s), "
                    f"and loses {plan.lowered[(build, cluster)]}"
                )
            plan.old_count[(build, cluster)] = int(count)
        plan.mentions = [
            {"insight_id": r.insight_id, "kind": r.kind, "entity_id": r.entity_id}
            for r in self.conn.execute(
                text(
                    "SELECT insight_id, kind, entity_id FROM corpus.insight_mentions"
                    " WHERE insight_id = ANY(:i) ORDER BY insight_id, kind, entity_id"
                ),
                {"i": gone},
            )
        ]
        plan.attribution = [
            {"insight_id": r.insight_id, "person_id": r.person_id}
            for r in self.conn.execute(
                text(
                    "SELECT insight_id, person_id FROM corpus.insight_attribution"
                    " WHERE insight_id = ANY(:i) ORDER BY insight_id, person_id"
                ),
                {"i": gone},
            )
        ]
        return plan

    def _plan_chunks(self, cut: _Edit) -> List[Tuple[str, int, Dict[str, Any]]]:
        """``(what, chunk_id, values)``: what is ``moved``, ``rebounded`` or ``deleted``. A chunk
        with no dropped segment moves by its segments' offsets; one over a dropped segment takes
        the first and last kept character of its old span, and is deleted when none is left."""
        first_touch = min(cut.dropped | cut.trimmed)
        speaker = {s["seq"]: s["speaker_id"] for s in self.ad_segs}
        plan: List[Tuple[str, int, Dict[str, Any]]] = []
        for k in self.conn.execute(
            text(
                "SELECT chunk_id, start_seq, start_offset, end_seq, end_offset FROM"
                " corpus.search_chunks WHERE item_id = :i AND document_id = :d ORDER BY chunk_id"
            ),
            {"i": self.item, "d": self.adfree_doc},
        ):
            if cut.touched(k.start_seq, k.end_seq):
                self.counts["chunks_over_cut"] += 1
            elif k.start_seq > first_touch:
                self.counts["chunks_after_cut"] += 1
            if not any(x in cut.dropped for x in range(k.start_seq, k.end_seq + 1)):
                so = cut.local_start(k.start_seq, k.start_offset)
                eo = cut.local_end(k.end_seq, k.end_offset)
                if so is not None and eo is not None and (k.start_seq != k.end_seq or so < eo):
                    plan.append(
                        (
                            "moved",
                            int(k.chunk_id),
                            {
                                "start_seq": cut.new_seq[k.start_seq],
                                "end_seq": cut.new_seq[k.end_seq],
                                "start_offset": so,
                                "end_offset": eo,
                            },
                        )
                    )
                    continue
            ns = cut.body_start(cut.old_start[k.start_seq] + k.start_offset)
            ne = cut.body_end(cut.old_start[k.end_seq] + k.end_offset)
            if ne <= ns:
                plan.append(("deleted", int(k.chunk_id), {}))
                continue
            first, last = cut.seq_at(ns), cut.seq_at(ne - 1)
            kept = [x for x in range(first, last + 1) if x not in cut.dropped]
            plan.append(
                (
                    "rebounded",
                    int(k.chunk_id),
                    {
                        "start_seq": cut.new_seq[first],
                        "end_seq": cut.new_seq[last],
                        "start_offset": ns - cut.new_start[first],
                        "end_offset": ne - cut.new_start[last],
                        "speakers": sorted({speaker[x] for x in kept if speaker[x] is not None}),
                    },
                )
            )
        return plan

    # -- writes

    def _write_document_rows(self, doc: int, rows: Sequence[Mapping[str, Any]], cut: _Edit) -> None:
        """The segments (dropped deleted, kept ones renumbered or their text updated) and the
        document's version, hash and change kind."""
        key = {"item_id": self.item, "document_id": doc}
        for seq in sorted(cut.dropped):
            self.rows.delete("segments", {**key, "seq": seq})
            self.counts["segments_deleted"] += 1
        # Ascending: a kept segment's new seq is its rank among the kept, never above its old seq,
        # so the key it moves to is free (a lower one was a cut segment or moved already).
        for old in (r["seq"] for r in rows if r["seq"] not in cut.dropped):
            row, new_text = rows[old], cut.text_of(old)
            if cut.new_seq[old] != old:
                self.rows.delete("segments", {**key, "seq": old})
                self.rows.insert("segments", {**row, "seq": cut.new_seq[old], "text": new_text})
                self.counts["segments_reinserted"] += 1
            elif new_text != row["text"]:
                self.rows.update("segments", {**key, "seq": old}, {"text": new_text})
                self.counts["segments_text_updated"] += 1
        version = self.conn.execute(
            text("SELECT version FROM corpus.documents WHERE document_id = :d"), {"d": doc}
        ).scalar_one()
        self.rows.update(
            "documents",
            {"document_id": doc},
            {
                "version": version + 1,
                "change_kind": "corrected",
                "body_sha256": body_sha256(cut.new_text),
                "updated_at": func.now(),
            },
        )
        self.counts["documents_corrected"] += 1

    def _write_timings(self, lists: List[Any]) -> None:
        self.rows.update(
            "podcast_word_timings",
            {"item_id": self.item, "document_id": self.raw_doc},
            {"words": lists},
        )

    def _write_ad_map(self, body: Dict[str, Any]) -> None:
        if self.rows.update("podcast_ad_maps", self.map_key, {"body": body}):
            self.counts["admaps_written"] += 1

    def _write_chunks(self, plan: List[Tuple[str, int, Dict[str, Any]]]) -> None:
        for what, chunk_id, values in plan:
            key = {"chunk_id": chunk_id}
            if what == "deleted":
                self.rows.delete("search_chunks", key)
                self.counts["chunks_deleted"] += 1
            elif self.rows.update("search_chunks", key, values):
                self.counts[f"chunks_{what}"] += 1

    def _write_ruled(self, plan: _RuledPlan) -> None:
        """Cascade-safe: the foreign keys to ``insights`` and ``evidence`` cascade, and the
        framework refuses a delete that would carry rows away, so each dependent goes first. A
        table with no ``item_id`` is written with ``item=``."""
        rows, item = self.rows, self.item
        for member in plan.members:
            if rows.delete("cluster_members", {"member_id": member}, item=item):
                self.counts["cluster_members"] += 1
        for (build, cluster), lowered in sorted(plan.lowered.items()):
            key = {"build_id": build, "cluster_id": cluster}
            if rows.update(
                "clusters",
                key,
                {"member_count": plan.old_count[(build, cluster)] - lowered},
                item=item,
            ):
                self.counts["clusters_lowered"] += 1
        for key in plan.mentions:
            if rows.delete("insight_mentions", key):
                self.counts["insight_mentions"] += 1
        for key in plan.attribution:
            if rows.delete("insight_attribution", key):
                self.counts["insight_attribution"] += 1
        for key in plan.supports:
            if rows.delete("insight_support", key, item=item):
                self.counts["insight_support"] += 1
        for insight_id in plan.gone:
            if rows.delete("insights", {"insight_id": insight_id}):
                self.counts["insights_deleted"] += 1
        for evidence_id in plan.evidence:
            if rows.delete("evidence", {"evidence_id": evidence_id}):
                self.counts["evidence_deleted"] += 1

    def _write_asr(self, body: Dict[str, Any]) -> None:
        self.rows.update(
            "item_sidecars",
            {"item_id": self.item, "kind": "asr"},
            {"body": body, "updated_at": func.now()},
        )

    def _turns(self) -> None:
        """The item's turns document derived again from the cut raw rows, through the hook that
        owns the builder. An item with no turns document stays without one; one whose hook answers
        None while it holds one is refused (a sidecar is never deleted)."""
        stored = self.rows.get("item_sidecars", item_id=self.item, kind="turns")
        if stored is None:
            self.counts["turns_absent"] += 1
            return
        meta = self.conn.execute(
            text(
                "SELECT ci.language, (SELECT f.transcript_path FROM corpus.audio_fingerprints f"
                " WHERE f.item_id = ci.item_id AND f.transcript_path IS NOT NULL"
                " ORDER BY f.recorded_at DESC NULLS LAST, f.digest LIMIT 1) AS transcript_path"
                " FROM corpus.content_items ci WHERE ci.item_id = :i"
            ),
            {"i": self.item},
        ).one()
        rows = self.conn.execute(
            text(
                "SELECT s.item_id, s.seq, s.start_ms, s.end_ms, s.speaker_label, s.text,"
                " s.voice_id, s.speaker_role, s.voice_type FROM corpus.segments s"
                " WHERE s.item_id = :i AND s.document_id = :d ORDER BY s.seq"
            ),
            {"i": self.item, "d": self.raw_doc},
        ).all()
        doc, how = stage_hooks.turns_document_from_rows(rows, meta.language, meta.transcript_path)
        if doc is None:
            raise self._refuse(f"its turns document cannot be derived again ({how})")
        if json.dumps(doc, sort_keys=True) == json.dumps(stored["body"], sort_keys=True):
            self.counts["turns_unchanged"] += 1
            return
        self.rows.update(
            "item_sidecars",
            {"item_id": self.item, "kind": "turns"},
            {"body": doc, "updated_at": func.now()},
        )
        self.counts["turns_written"] += 1
