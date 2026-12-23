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
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    return {
        "loop_words": loop_len + GRAM - 1 if loop_len else 0,
        "loop_at_frac": round(loop_at / n, 3) if n else None,
        "words": n,
        "wpm": n / minutes if minutes else None,
        "rep8_pct": 100 * excess / n if n else 0.0,
        "top8": top,
        "longest_repeat_run": best,
    }


@dataclass(frozen=True)
class Segment:
    """One stored transcript segment: its seq, text and times."""

    seq: int
    text: Optional[str]
    start_ms: Optional[int]
    end_ms: Optional[int]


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


def find_loop(segments: Sequence[Segment], duration_s: float) -> Optional[Loop]:
    """The transcript's loop by the rule, or None (no stretch, too short, or not a loop)."""
    scan = signals(" ".join(s.text or "" for s in segments), duration_s / 60 if duration_s else 0)
    if scan["loop_words"] < MIN_LOOP_WORDS:
        return None
    loop, _ = locate(segments, scan, duration_s)
    return loop if loop.is_loop else None
