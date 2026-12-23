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


#: Turns whose label ``norm_words`` keeps as words (``speaker``, ``06``), as stored on the corpus.
LABELLED = [
    Segment(0, " we said go on go on", 0, 1000),
    Segment(1, "\nSPEAKER_06: Go on.", 1000, 2000, "SPEAKER_06"),
    Segment(2, " go on go on", 2000, 3000),
]


def test_a_cut_ending_inside_a_label_leaves_the_labelled_turn_whole():
    # Words 0-5 are segment 0's, 6-7 the label, 8-9 its body.
    assert asr_loops.plan_cut(LABELLED, 2, 7) == {0: " we said"}
    assert asr_loops.removed_words(LABELLED, 2, 7) == [2, 3, 4, 5]


def test_a_cut_starting_inside_a_label_drops_the_turn_when_its_body_is_cut():
    assert asr_loops.plan_cut(LABELLED, 7, 13) == {1: None, 2: None}
    assert asr_loops.removed_words(LABELLED, 7, 13) == list(range(6, 14))


def test_a_trim_of_a_labelled_turn_keeps_its_label():
    assert asr_loops.plan_cut(LABELLED, 7, 8) == {1: "\nSPEAKER_06: on."}
    assert asr_loops.removed_words(LABELLED, 7, 8) == [8]
    assert asr_loops.plan_cut(LABELLED, 4, 8) == {0: " we said go on", 1: "\nSPEAKER_06: on."}
    assert asr_loops.removed_words(LABELLED, 4, 8) == [4, 5, 8]


def test_a_trim_at_a_continuation_s_start_keeps_its_leading_space():
    # Words 10-13 are segment 2's; cutting 10-11 trims it from its first word.
    assert asr_loops.plan_cut(LABELLED, 10, 11) == {2: " go on"}


def test_cut_until_clear_cuts_once_for_one_loop():
    result = asr_loops.cut_until_clear(_segments(END_LOOP), 40.0)
    assert [r.words for r in result.rounds] == [36]
    assert result.rounds[0].fired == "unit"
    assert result.left is None
    assert asr_loops.find_loop(result.segments, 40.0) is None
    clean = asr_loops.cut_until_clear(_segments(SPEECH), 30.0)
    assert (clean.segments, clean.rounds, clean.left) == (_segments(SPEECH), [], None)


#: A loop of "go on" whose last repetition stops after "go", then speech the loop did not say.
TRUNCATED = SPEECH + ["Guest: " + "go on " * 12 + "go and then the river flooded the old town."]


def test_a_cut_ends_at_the_last_whole_repetition_and_keeps_a_truncated_one():
    # Eval's C11 rule 2, the operator's call 2026-12-23 (record 0085): the words of a partial
    # last unit, with speech after them, are kept.
    words, first, last = asr_loops.exact_stretch(_segments(TRUNCATED))
    loop = asr_loops.find_loop(_segments(TRUNCATED), 30.0)
    assert loop is not None and loop.period == 2
    assert (last - first + 1) % 2 == 1 and words[last].word == "go"
    result = asr_loops.cut_until_clear(_segments(TRUNCATED), 30.0)
    cut = result.rounds[0]
    assert (cut.first, cut.last) == (first, last - 1)
    assert result.segments[-1].text.endswith("go on go and then the river flooded the old town.")


def test_a_stretch_shorter_than_its_unit_is_cut_whole():
    words = asr_loops.segment_words(_segments(SPEECH))
    assert asr_loops.whole_units_end(words, 10, 14, 7) == 14


def test_a_partial_last_unit_that_ends_the_transcript_is_cut():
    # The step-5 review: END_LOOP ends on a whole unit, so it never reached this guard.
    words = asr_loops.segment_words(_segments(SPEECH + ["Guest: " + "go on " * 11 + "go"]))
    first, last = len(words) - 23, len(words) - 1
    assert (last - first + 1) % 2 == 1 and words[last].word == words[first].word == "go"
    assert asr_loops.whole_units_end(words, first, last, 2) == last


def test_a_tail_that_is_not_the_units_start_is_cut():
    words = asr_loops.segment_words(_segments(SPEECH))
    assert words[6].word != words[0].word
    assert asr_loops.whole_units_end(words, 0, 6, 3) == 6


def test_a_stretch_ending_the_transcript_is_cut_whole():
    words, first, last = asr_loops.exact_stretch(_segments(END_LOOP))
    result = asr_loops.cut_until_clear(_segments(END_LOOP), 40.0)
    assert last == len(words) - 1 and (result.rounds[0].first, result.rounds[0].last) == (
        first,
        last,
    )


def test_cut_until_clear_leaves_a_transcript_still_flagged_at_the_cap(monkeypatch):
    monkeypatch.setattr(asr_loops, "MAX_CUT_ROUNDS", 0)
    result = asr_loops.cut_until_clear(_segments(END_LOOP), 40.0)
    assert result.rounds == [] and result.segments == _segments(END_LOOP)
    assert result.left == asr_loops.LEFT_AT_CAP
    assert result.left_stretch is not None


def _scripted(monkeypatch, stretches):
    """Drive cut_until_clear with stretches chosen by the test: the rule flags every round."""
    loop = asr_loops.find_loop(_segments(END_LOOP), 40.0)
    script = iter(stretches)
    real = asr_loops.exact_stretch

    def stretch(segments):
        words, _, _ = real(segments)
        first, last = next(script)
        return words, first, last

    monkeypatch.setattr(asr_loops, "find_loop", lambda segments, d: loop)
    monkeypatch.setattr(asr_loops, "exact_stretch", stretch)


def test_a_later_stretch_across_an_earlier_join_is_left(monkeypatch):
    # Round 1 cuts words 10-19, so word 20 becomes word 10: the join. Words 5-12 span it.
    _scripted(monkeypatch, [(10, 19), (5, 12)])
    result = asr_loops.cut_until_clear(_segments(SPEECH), 30.0)
    assert [(r.first, r.last) for r in result.rounds] == [(10, 19)]
    assert (result.left, result.left_stretch) == (asr_loops.LEFT_ACROSS_JOIN, (5, 12))


def test_a_later_stretch_across_a_join_is_cut_when_each_gram_was_in_the_uncut_transcript(
    monkeypatch,
):
    # Eval's C11 rule 1 (record 0085): round 1 cuts one whole unit (6 words) from the end loop,
    # so the words either side of its join were side by side in the transcript already, and the
    # stretch across it is a genuine loop.
    _scripted(monkeypatch, [(70, 75), (63, 90), (0, 0)])
    monkeypatch.setattr(asr_loops, "MAX_CUT_ROUNDS", 2)
    result = asr_loops.cut_until_clear(_segments(END_LOOP), 40.0)
    assert [r.first for r in result.rounds] == [70, 63]
    assert result.left == asr_loops.LEFT_AT_CAP


def test_joins_move_left_with_later_cuts(monkeypatch):
    # Join at 30 after round 1; round 2 cuts 0-9 before it, so it moves to 20 (round 2 adds its
    # own at 0). 25-32 would span a join left at 30, so it is cut only if the join moved; then
    # a cap of three stops the item.
    monkeypatch.setattr(asr_loops, "MAX_CUT_ROUNDS", 3)
    _scripted(monkeypatch, [(30, 34), (0, 9), (25, 32), (15, 25)])
    result = asr_loops.cut_until_clear(_segments(SPEECH), 30.0)
    assert [(r.first, r.last) for r in result.rounds] == [(30, 34), (0, 9), (25, 32)]
    assert result.left == asr_loops.LEFT_AT_CAP


def test_the_cut_takes_four_rounds_and_leaves_a_fifth(monkeypatch):
    # 0085's item 687 needs a fourth round to clear (record §4, database D2 2026-12-23); a cap of
    # four leaves no item flagged, and caps of six and ten cut exactly what four does.
    assert asr_loops.MAX_CUT_ROUNDS == 4
    _scripted(monkeypatch, [(40, 44), (30, 34), (20, 24), (10, 14), (0, 4)])
    result = asr_loops.cut_until_clear(_segments(SPEECH), 30.0)
    assert [(r.first, r.last) for r in result.rounds] == [(40, 44), (30, 34), (20, 24), (10, 14)]
    assert (result.left, result.left_stretch) == (asr_loops.LEFT_AT_CAP, (0, 4))


def test_a_kept_label_inside_a_cut_leaves_a_join_either_side_of_it(monkeypatch):
    # Round 1 removes 4-5 and 8 and keeps the label (6-7): joins at 4 and at 6 (old 8).
    loop = asr_loops.Loop(30, 0.5, 0, 0, 0, 0, 1.0, 30.0, 0, 0.0, 0, 0.0)
    plans = iter([(4, 8), (5, 6)])
    monkeypatch.setattr(asr_loops, "find_loop", lambda segments, d: loop)
    monkeypatch.setattr(
        asr_loops,
        "exact_stretch",
        lambda segments: (asr_loops.segment_words(segments), *next(plans)),
    )
    result = asr_loops.cut_until_clear(LABELLED, 30.0)
    assert [(r.first, r.last) for r in result.rounds] == [(4, 8)]
    assert result.rounds[0].removed == (4, 5, 8)
    assert (result.left, result.left_stretch) == (asr_loops.LEFT_ACROSS_JOIN, (5, 6))


def test_a_stretch_across_a_moved_join_is_left(monkeypatch):
    # As above, the join moves from 30 to 20: 15-25 spans it.
    _scripted(monkeypatch, [(30, 34), (0, 9), (15, 25)])
    result = asr_loops.cut_until_clear(_segments(SPEECH), 30.0)
    assert (result.left, result.left_stretch) == (asr_loops.LEFT_ACROSS_JOIN, (15, 25))
