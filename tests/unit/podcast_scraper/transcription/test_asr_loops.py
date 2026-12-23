"""The ASR loop rule's port stays equal to Eval's reference (change record 0085).

The full check is ``docs/wip/changes/0085_asr_loops_cut/equiv.py`` on a corpus clone. This keeps
the port honest without one: ``signals`` on a small fixture must give exactly what the reference's
``detect.signals`` gave on it (eval-data 28d40492, run 2026-12-23), and the rule must flag the
loop and leave the replayed speech and the clean transcript alone.
"""

from __future__ import annotations

from podcast_scraper.transcription import asr_loops
from podcast_scraper.transcription.asr_loops import Segment

SPEECH = [
    "Host: Welcome back to the programme, today we talk about rivers and how cities grew on them.",
    "Guest: Thanks for having me, it is a subject I have studied for twenty years"
    " at 10:30 each day.",
    "Host: Where should we start, with the Thames or with the Danube?",
    "Guest: The Danube, because it crosses ten countries and every one of them"
    " used it differently.",
]
AD = "This episode is brought to you by Acme, the maker of fine boots for every kind of weather."
LOOP = "and we'll see you next time"
END_LOOP = SPEECH + [f"Host: {LOOP} {LOOP} {LOOP}", f"{LOOP} {LOOP} {LOOP} {LOOP}"]
AD_TWICE = [AD] + SPEECH * 3 + [AD]

#: ``detect.signals(" ".join(texts), 2.0)`` from the reference, verbatim.
REFERENCE = {
    "end_loop": {
        "loop_words": 36,
        "loop_at_frac": 0.657,
        "words": 105,
        "wpm": 52.5,
        "rep8_pct": 27.61904761904762,
        "top8": 6,
        "longest_repeat_run": 29,
    },
    "ad_twice": {
        "loop_words": 126,
        "loop_at_frac": 0.36,
        "words": 225,
        "wpm": 112.5,
        "rep8_pct": 57.77777777777778,
        "top8": 3,
        "longest_repeat_run": 119,
    },
    "clean": {
        "loop_words": 0,
        "loop_at_frac": 0.0,
        "words": 62,
        "wpm": 31.0,
        "rep8_pct": 0.0,
        "top8": 1,
        "longest_repeat_run": 0,
    },
}


def _segments(texts):
    return [Segment(i, t, i * 6000, i * 6000 + 5500) for i, t in enumerate(texts)]


def test_signals_equal_the_reference_on_the_fixture():
    for name, texts in (("end_loop", END_LOOP), ("ad_twice", AD_TWICE), ("clean", SPEECH)):
        assert asr_loops.signals(" ".join(texts), 2.0) == REFERENCE[name], name


def test_a_label_is_dropped_only_at_a_line_start_and_timestamps_always():
    assert asr_loops.norm_words("Host: it's 10:30 now Guest: yes") == [
        "it's",
        "now",
        "guest",
        "yes",
    ]
    assert asr_loops.norm_words("Host: hi\nGuest: yes") == ["hi", "yes"]


def test_the_end_loop_is_flagged_and_placed_on_its_segments():
    loop = asr_loops.find_loop(_segments(END_LOOP), 40.0)
    assert loop is not None
    assert (loop.first_seq, loop.last_seq) == (4, 5)
    assert (loop.period, loop.period_match) == (6, 1.0)
    assert loop.repeats >= asr_loops.MIN_REPEATS
    assert not loop.at_end and not loop.past_end


def test_speech_replayed_within_the_window_is_a_stretch_but_not_a_loop():
    segments = _segments(AD_TWICE)
    scan = asr_loops.signals(" ".join(s.text for s in segments), 1.0)
    assert scan["loop_words"] >= asr_loops.MIN_LOOP_WORDS
    loop, _ = asr_loops.locate(segments, scan, 90.0)
    assert not loop.is_loop
    assert asr_loops.find_loop(segments, 90.0) is None


def test_a_clean_transcript_has_no_loop():
    assert asr_loops.find_loop(_segments(SPEECH), 30.0) is None


def test_a_loop_past_the_audio_is_marked_so():
    loop = asr_loops.find_loop(_segments(END_LOOP), 20.0)
    assert loop is not None and loop.past_end


def test_word_positions_point_at_the_characters_they_came_from():
    seg = Segment(0, "Host: İstanbul at 10:30, and we'll see", 0, 1000)
    words = asr_loops.segment_words([seg])
    # İ lowercases to "i" and a combining dot, which norm_words splits on: "i", "stanbul".
    assert [w.word for w in words] == ["i", "stanbul", "at", "and", "we'll", "see"]
    assert [w.word for w in words] == asr_loops.norm_words(seg.text)
    assert [seg.text[w.start : w.end] for w in words] == [
        "İ",
        "stanbul",
        "at",
        "and",
        "we'll",
        "see",
    ]


def test_the_exact_stretch_keeps_the_first_unit():
    segments = _segments(END_LOOP)
    words, first, last = asr_loops.exact_stretch(segments)
    unit = asr_loops.norm_words(LOOP)
    loop_start = len(asr_loops.segment_words(_segments(SPEECH)))
    assert [w.word for w in words[loop_start:first]] == unit
    assert last == len(words) - 1
    assert last - first + 1 == asr_loops.signals(" ".join(END_LOOP), 2.0)["loop_words"]


def test_no_stretch_is_minus_one():
    _, first, last = asr_loops.exact_stretch(_segments(SPEECH))
    assert (first, last) == (-1, -1)


def test_the_cut_drops_whole_loop_segments_and_trims_a_mixed_one():
    segments = _segments(END_LOOP)
    words, first, last = asr_loops.exact_stretch(segments)
    plan = asr_loops.plan_cut(segments, first, last)
    # Segment 4 holds the first unit and two repeats: trimmed to its label and the first unit.
    assert plan == {4: f"Host: {LOOP}", 5: None}
    kept = [
        Segment(s.seq, plan.get(s.seq, s.text), s.start_ms, s.end_ms)
        for s in segments
        if plan.get(s.seq, "") is not None
    ]
    before = [w.word for w in words]
    assert [w.word for w in asr_loops.segment_words(kept)] == before[:first] + before[last + 1 :]
    assert asr_loops.find_loop(kept, 40.0) is None


def test_a_trim_keeps_the_punctuation_after_the_cut_and_one_space_between_words():
    assert asr_loops._join("we said, ", " . and then") == "we said,. and then"
    assert asr_loops._join("we said ", "  next") == "we said next"
    assert asr_loops._join("", "next") == "next"
