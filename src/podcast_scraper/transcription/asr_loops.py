"""Find a speech recogniser's loop in a stored transcript: one passage written over and over.

Whisper and its derivatives sometimes stop transcribing and repeat a short passage instead ("we'll
see you next time and we'll see you next time…", "the the the" for 29 s), most often at the end
of an episode, past the end of the audio, and sometimes mid-episode over speech that was never
transcribed. Nothing at ingest looks for this on the main transcript.

The rule is Eval's (its ASR hallucination study, 2026-12-20, precision 0.96 and recall 0.99 on
176 cases two independent LLM labellers agreed on). This module is a port of Eval's reference
scripts, kept equal to them byte for byte on a corpus clone (change record 0085). Where the
reference does something a fresh design would not, the port does it too, and says so:

- the loop is found over the segments' texts joined with spaces, so a speaker label is stripped
  only at the start of the text or after a newline, while it is placed over each segment's own
  words, labels stripped per segment;
- its place is carried between the two as a fraction of the word count rounded to 3 places;
- the rule compares the rounded words per second, unit match and repeats.

A loop, by the rule: at least ``MIN_LOOP_WORDS`` words in which every ``GRAM``-gram already
occurred within the previous ``NEAR`` words (an ad read twice, or a cold open replayed, repeats
farther apart), and either more than ``MAX_WORDS_PER_S`` over the stretch's audio, or a repeating
unit of at most ``MAX_PERIOD`` words that matches at least ``MIN_PERIOD_MATCH`` of positions and
repeats at least ``MIN_REPEATS`` times. Each transcript has at most one: its longest stretch.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

GRAM = 8
NEAR = 300
MIN_LOOP_WORDS = 15
MAX_WORDS_PER_S = 5
MAX_PERIOD = 10
MIN_PERIOD_MATCH = 0.6
MIN_REPEATS = 5
#: How far the search for a repeating unit goes, and how much a longer unit must beat a shorter.
PERIOD_SEARCH = 150
PERIOD_GAIN = 0.05
#: Below this a stretch's audio time is not trusted: words timed to one instant.
MIN_SECONDS = 0.5
#: Where an episode's end starts, as a fraction of its words, and how far past the audio a loop
#: must run to count as past it.
END_FRACTION = 0.95
PAST_END_S = 1

_NORM = re.compile(r"[^a-z0-9']+")
_LABEL = re.compile(r"^[A-Z][A-Za-z .'-]{0,40}:", re.M)
_TS = re.compile(r"\b\d{1,2}:\d{2}(:\d{2})?\b")


def norm_words(text: str) -> List[str]:
    """Transcript text to words: speaker labels at a line's start and timestamps dropped, then
    lowercased runs of ASCII letters, digits and apostrophes (Eval's ``ascii-v1``)."""
    text = _LABEL.sub(" ", text)
    text = _TS.sub(" ", text)
    return [w for w in _NORM.sub(" ", text.lower()).split() if w]


def longest_stretch(words: Sequence[str]) -> Tuple[int, int]:
    """The longest run of words in which every gram already occurred within ``NEAR`` words:
    ``(first word, word count)``, or ``(0, 0)``. Its first gram is the first one seen before, so
    the run starts one repeating unit into the passage: cutting exactly these words keeps the
    passage's first unit."""
    grams = zip(*[words[i:] for i in range(GRAM)])
    last: Dict[Tuple[str, ...], int] = {}
    cur = loop_len = loop_at = loop_start = 0
    for i, g in enumerate(grams):
        j = last.get(g)
        if j is not None and i - j <= NEAR:
            if cur == 0:
                loop_start = i
            cur += 1
            if cur > loop_len:
                loop_len, loop_at = cur, loop_start
        else:
            cur = 0
        last[g] = i
    return loop_at, (loop_len + GRAM - 1 if loop_len else 0)


def signals(text: str, minutes: float) -> Dict[str, Any]:
    """Repetition and rate signals of one transcript text; ``loop_words`` is the longest stretch
    where every gram recurred within ``NEAR`` words, ``loop_at_frac`` where it starts."""
    t = norm_words(text)
    n = len(t)
    grams = list(zip(*[t[i:] for i in range(GRAM)]))
    counts = Counter(grams)
    excess = sum(v - 1 for v in counts.values() if v > 1)
    top = max(counts.values()) if counts else 0
    seen: set = set()
    run = best = 0
    for g in grams:
        run = run + 1 if g in seen else 0
        best = max(best, run)
        seen.add(g)
    loop_at, loop_words = longest_stretch(t)
    return {
        "loop_words": loop_words,
        "loop_at_frac": round(loop_at / n, 3) if n else None,
        "words": n,
        "wpm": n / minutes if minutes else None,
        "rep8_pct": 100 * excess / n if n else 0.0,
        "top8": top,
        "longest_repeat_run": best,
    }


@dataclass(frozen=True)
class Segment:
    """One stored transcript segment: its seq, text and times, and its row's speaker label."""

    seq: int
    text: Optional[str]
    start_ms: Optional[int]
    end_ms: Optional[int]
    label: Optional[str] = None

    @property
    def label_end(self) -> int:
        """Where the turn's ``<label>: `` prefix ends in the text, 0 for none. ``norm_words``
        keeps some labels as words (``SPEAKER_06`` is ``speaker``, ``06``); the cut never
        removes them."""
        body = self.text or ""
        for prefix in (f"\n{self.label}:", f"{self.label}:"):
            if self.label and body.startswith(prefix):
                return len(prefix)
        return 0


@dataclass(frozen=True)
class Loop:
    """A transcript's longest repeating stretch, placed on its segments, with the rule's
    measures (rounded as the reference rounds them)."""

    loop_words: int
    at_frac: float
    first_word: int
    last_word: int
    first_seq: int
    last_seq: int
    secs: float
    wps: float
    period: int
    period_match: float
    repeats: float
    past_end_s: float

    @property
    def is_loop(self) -> bool:
        """The rule: long enough, and too fast for speech or one short unit repeated."""
        return self.loop_words >= MIN_LOOP_WORDS and (
            self.wps > MAX_WORDS_PER_S
            or (
                0 < self.period <= MAX_PERIOD
                and self.period_match >= MIN_PERIOD_MATCH
                and self.repeats >= MIN_REPEATS
            )
        )

    @property
    def at_end(self) -> bool:
        """In the last ``END_FRACTION`` of the episode's words."""
        return self.at_frac >= END_FRACTION

    @property
    def past_end(self) -> bool:
        """Running more than ``PAST_END_S`` past the audio's end."""
        return self.past_end_s > PAST_END_S


def duration_of(duration_s: Optional[float], asr: Optional[Dict[str, Any]]) -> float:
    """The episode's length: the item's own, else the recogniser's audio length, else 0."""
    return duration_s or (asr or {}).get("source_audio_duration_s") or 0


def locate(
    segments: Sequence[Segment], scan: Dict[str, Any], duration_s: float
) -> Tuple[Loop, List[str]]:
    """Place ``signals``' stretch on the segments and measure it; also the per-segment words."""
    words: List[str] = []
    at: List[Tuple[int, int]] = []
    seqs: List[int] = []
    for s in segments:
        w = norm_words(s.text or "")
        words += w
        at += [(s.start_ms or 0, s.end_ms or 0)] * len(w)
        seqs += [s.seq] * len(w)
    a = int(scan["loop_at_frac"] * len(words))
    b = min(len(words) - 1, a + scan["loop_words"])
    secs = max(MIN_SECONDS, (at[b][1] - at[a][0]) / 1000)
    stretch = words[a : b + 1]
    best_p, best_m = 0, 0.0
    for p in range(1, min(PERIOD_SEARCH, len(stretch) // 2) + 1):
        hits = sum(stretch[i] == stretch[i - p] for i in range(p, len(stretch)))
        m = hits / max(1, len(stretch) - p)
        if m > best_m + PERIOD_GAIN and m >= MIN_PERIOD_MATCH:
            best_p, best_m = p, m
    loop = Loop(
        loop_words=scan["loop_words"],
        at_frac=scan["loop_at_frac"],
        first_word=a,
        last_word=b,
        first_seq=seqs[a],
        last_seq=seqs[b],
        secs=round(secs, 1),
        wps=round(scan["loop_words"] / secs, 1),
        period=best_p,
        period_match=round(best_m, 2),
        repeats=round(len(stretch) / best_p, 1) if best_p else 0,
        past_end_s=round(at[b][1] / 1000 - (duration_s or 0), 1),
    )
    return loop, words


_WORD = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class Word:
    """One word of a segment, with its place in the segment's text."""

    word: str
    seq: int
    start: int
    end: int


def segment_words(segments: Sequence[Segment]) -> List[Word]:
    """Each segment's ``norm_words``, in order, with the characters each word came from.

    Labels and timestamps are blanked to spaces of the same length, so positions hold. A
    character can lowercase to two (``İ``), so each lowercased character keeps the index of the
    one it came from. A segment whose words then differ from ``norm_words`` raises ValueError
    rather than placing a cut on the wrong characters.
    """
    out: List[Word] = []
    for s in segments:
        body = s.text or ""
        blank = _LABEL.sub(lambda m: " " * len(m.group(0)), body)
        blank = _TS.sub(lambda m: " " * len(m.group(0)), blank)
        low, src = [], []
        for k, ch in enumerate(blank):
            for lc in ch.lower():
                low.append(lc)
                src.append(k)
        lowered = "".join(low)
        found = [
            Word(m.group(0), s.seq, src[m.start()], src[m.end() - 1] + 1)
            for m in _WORD.finditer(lowered)
        ]
        if [w.word for w in found] != norm_words(body):
            raise ValueError(f"segment {s.seq}: word positions do not reproduce norm_words")
        out += found
    return out


def exact_stretch(segments: Sequence[Segment]) -> Tuple[List[Word], int, int]:
    """``longest_stretch`` over the segments' own words (labels stripped per segment, no rounded
    fraction): the words, and the stretch's first and last word index (``-1, -1`` for none)."""
    words = segment_words(segments)
    start, count = longest_stretch([w.word for w in words])
    if not count:
        return words, -1, -1
    return words, start, start + count - 1


def _join(left: str, right: str) -> str:
    """The text either side of a cut, joined: one space between words, none before punctuation."""
    left, right = left.rstrip(), right.lstrip()
    if left and right and (right[0].isalnum() or right[0] in "'\"("):
        return f"{left} {right}"
    return left + right


def _cut_by_segment(
    segments: Sequence[Segment], first: int, last: int
) -> Tuple[List[Word], Dict[int, Tuple[List[int], List[int]]]]:
    """For each segment the cut reaches: its words, and those of them the cut removes. A label's
    words are never removed on their own; they go only with a segment dropped whole."""
    words = segment_words(segments)
    label_end = {s.seq: s.label_end for s in segments}
    by_seq: Dict[int, List[int]] = {}
    for k, w in enumerate(words):
        by_seq.setdefault(w.seq, []).append(k)
    out: Dict[int, Tuple[List[int], List[int]]] = {}
    for seq in sorted({words[k].seq for k in range(first, last + 1)}):
        mine = by_seq[seq]
        spoken = [k for k in mine if words[k].start >= label_end[seq]]
        cut = [k for k in spoken if first <= k <= last]
        if cut == spoken and (spoken or all(first <= k <= last for k in mine)):
            out[seq] = (mine, mine)
        elif cut:
            out[seq] = (mine, cut)
    return words, out


def removed_words(segments: Sequence[Segment], first: int, last: int) -> List[int]:
    """The indices of the words ``plan_cut`` removes: the stretch less any label it keeps, plus
    the label of a segment it drops."""
    _, by_seq = _cut_by_segment(segments, first, last)
    return sorted(k for _, cut in by_seq.values() for k in cut)


def plan_cut(segments: Sequence[Segment], first: int, last: int) -> Dict[int, Optional[str]]:
    """The cut of words ``first`` to ``last`` (``exact_stretch``'s indices) as per-segment edits:
    ``{seq: None}`` drops a segment all of whose spoken words are cut, ``{seq: text}`` is a
    trimmed segment's new text. A trimmed segment loses the characters from its first cut word's
    start to its last cut word's end (to the text's end when the cut runs into the next segment,
    from the first word's start when it runs in from the previous one); its label and every word
    outside the cut stay as they are. Segments the cut does not reach, or reaches only in their
    label, are not in the result."""
    words, by_seq = _cut_by_segment(segments, first, last)
    texts = {s.seq: s.text or "" for s in segments}
    plan: Dict[int, Optional[str]] = {}
    for seq, (mine, cut) in by_seq.items():
        if cut == mine:
            plan[seq] = None
            continue
        body = texts[seq]
        # The cut's words are contiguous past the label, so in a segment it runs into they are
        # its first spoken words.
        start = words[cut[0]].start
        end = words[cut[-1]].end if cut[-1] == last else len(body)
        lead = body[:start]
        # A continuation row is stored as " body"; a cut from its first word keeps that space.
        plan[seq] = lead + body[end:].lstrip() if not lead.strip() else _join(lead, body[end:])
    return plan


#: How many times one transcript is cut. The rule reports one stretch at a time, so a transcript
#: with a second loop is flagged again after the first cut. Eval's condition for the later rounds
#: (eval-data a4492e79) was two after the first, because a later round's stretch is outside the
#: validated set; on prod's 2026-12-18 dump one transcript (item 687) wants a fourth, so the cap is
#: four (database D2, 2026-12-23; change record 0085): every later round still goes to the operator
#: as a junk-or-real question, and caps of six and ten cut exactly what four does on the 134.
#: A transcript still flagged after this many is reported and left as it is.
MAX_CUT_ROUNDS = 4

#: Why a transcript the rule still flags was left: the cap, or a stretch across an earlier cut.
LEFT_AT_CAP = "still flagged after the round cap"
LEFT_ACROSS_JOIN = "the next stretch holds a gram only an earlier cut's join made"
LEFT_UNPLACED = "flagged, but no stretch on the segments' own words"


@dataclass(frozen=True)
class CutRound:
    """One round of the cut: the stretch (its first and last index in the per-segment words as
    they stood that round), the rule's reading of it, the per-segment edits (``plan_cut``) and the
    indices of the words they remove (``removed_words``)."""

    first: int
    last: int
    loop: Loop
    plan: Dict[int, Optional[str]]
    removed: Tuple[int, ...]

    @property
    def words(self) -> int:
        """How many words the round's stretch holds, as the rule counts them."""
        return self.last - self.first + 1

    @property
    def fired(self) -> str:
        """Which of the rule's two tests flagged it: ``speed``, ``unit`` or ``both``."""
        speed = self.loop.wps > MAX_WORDS_PER_S
        unit = (
            0 < self.loop.period <= MAX_PERIOD
            and self.loop.period_match >= MIN_PERIOD_MATCH
            and self.loop.repeats >= MIN_REPEATS
        )
        return "both" if speed and unit else "speed" if speed else "unit"


@dataclass(frozen=True)
class CutResult:
    """The segments after the cut, each round's cut, and why a still-flagged one was left."""

    segments: List[Segment]
    rounds: List[CutRound]
    left: Optional[str] = None
    left_stretch: Optional[Tuple[int, int]] = None


def apply_plan(segments: Sequence[Segment], plan: Dict[int, Optional[str]]) -> List[Segment]:
    """The segments after ``plan``: dropped ones gone, trimmed ones with their new text."""
    return [
        Segment(s.seq, plan[s.seq], s.start_ms, s.end_ms, s.label) if s.seq in plan else s
        for s in segments
        if not (s.seq in plan and plan[s.seq] is None)
    ]


def cut_until_clear(segments: Sequence[Segment], duration_s: float) -> CutResult:
    """Cut the rule's loop, then again while the rule still flags the transcript.

    Stops, leaving the transcript as the rounds so far made it, when ``MAX_CUT_ROUNDS`` are cut,
    or when the next stretch spans a join (the point where an earlier round removed words) and
    holds a gram that only the join made: words side by side that never were (Eval's C11 rule 1,
    record 0085). The result says which, and where the stretch it did not cut lies. A stretch
    ending on a partial repetition with speech after it keeps that partial one
    (:func:`whole_units_end`); the cap, the join test and ``left_stretch`` all see the stretch so
    shortened, as that is what would be cut.
    """
    current: List[Segment] = list(segments)
    rounds: List[CutRound] = []
    uncut = [w.word for w in segment_words(current)]
    grams = set(zip(*[uncut[i:] for i in range(GRAM)]))
    joins: List[int] = []  # each join's index: the first word after a cut, in current words
    while True:
        loop = find_loop(current, duration_s)
        if loop is None:
            return CutResult(current, rounds)
        words, first, last = exact_stretch(current)
        if first < 0:
            return CutResult(current, rounds, LEFT_UNPLACED)
        last = whole_units_end(words, first, last, loop.period)
        if len(rounds) == MAX_CUT_ROUNDS:
            return CutResult(current, rounds, LEFT_AT_CAP, (first, last))
        if any(first < j <= last for j in joins) and not _grams_in(words, first, last, grams):
            return CutResult(current, rounds, LEFT_ACROSS_JOIN, (first, last))
        plan = plan_cut(current, first, last)
        removed = removed_words(current, first, last)
        rounds.append(CutRound(first, last, loop, plan, tuple(removed)))
        current = apply_plan(current, plan)
        # Every word moves left by the removed words before it. Each run of removed words is a
        # join: a kept label inside the stretch splits the cut in two.
        gone = set(removed)
        starts = [k for k in removed if k - 1 not in gone]
        joins = sorted({j - bisect_left(removed, j) for j in joins + starts})


def _grams_in(words: Sequence[Word], first: int, last: int, grams: Set[Tuple[str, ...]]) -> bool:
    """Whether every ``GRAM``-gram of the stretch occurs, contiguous, in the uncut transcript: a
    stretch across a join is then a genuine loop and is cut; one gram that only the join made is
    an artifact (Eval's C11 rule 1, record 0085)."""
    stretch = [w.word for w in words[first : last + 1]]
    # Shorter than a gram, nothing shows it genuine: it is left.
    return len(stretch) >= GRAM and all(
        g in grams for g in zip(*[stretch[i:] for i in range(GRAM)])
    )


def whole_units_end(words: Sequence[Word], first: int, last: int, period: int) -> int:
    """The stretch's last word, moved back to the end of its last whole repetition when it ends
    on a partial one (its last ``n mod period`` words are the unit's first ones) and speech
    follows it: those words are kept (Eval's C11 rule 2; the operator's call 2026-12-23, change
    record 0085). A stretch that ends the transcript is cut whole."""
    n = last - first + 1
    tail = n % period if period > 0 else 0
    # Shorter than one unit, the tail is the whole stretch and trivially its own start.
    if not tail or tail == n or last + 1 >= len(words):
        return last
    end = [w.word for w in words[last - tail + 1 : last + 1]]
    return last - tail if end == [w.word for w in words[first : first + tail]] else last


def find_loop(segments: Sequence[Segment], duration_s: float) -> Optional[Loop]:
    """The transcript's loop by the rule, or None (no stretch, too short, or not a loop)."""
    scan = signals(" ".join(s.text or "" for s in segments), duration_s / 60 if duration_s else 0)
    if scan["loop_words"] < MIN_LOOP_WORDS:
        return None
    loop, _ = locate(segments, scan, duration_s)
    return loop if loop.is_loop else None
