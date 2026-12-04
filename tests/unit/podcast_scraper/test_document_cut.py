"""A body cut into segment rows: every character in exactly one cut (CRFC-005 §3.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.document_cut import (
    Cut,
    cut_body,
    cut_range,
    CutRange,
    DocumentCutError,
    paragraph_cuts,
    seconds_to_ms,
    turn_text,
)

_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures/app-validation-corpus/public/feeds/p01/run_20260101-000000/transcripts"
)


def _join(cuts: list[Cut]) -> str:
    return "".join(c.text for c in cuts)


def test_a_fixture_transcript_joins_back_and_keeps_every_segments_times() -> None:
    body = (_FIXTURE / "p01_e01.txt").read_text(encoding="utf-8")
    segments = json.loads((_FIXTURE / "p01_e01.segments.json").read_text(encoding="utf-8"))
    cuts = cut_body(body, segments)
    assert _join(cuts) == body
    assert [c.seq for c in cuts] == list(range(len(cuts)))
    assert len(cuts) == len(segments)
    assert (cuts[1].start_ms, cuts[1].end_ms) == (12225, 19256)


def test_a_speaker_label_between_turns_goes_to_the_turn_after_it() -> None:
    body = "Intro.\nMAYA: Hello there.\nLIAM: Hi."
    segments = [
        {"text": "Hello there.", "start": 0.0, "end": 1.5},
        {"text": "Hi.", "start": 1.5, "end": 2.0},
    ]
    cuts = cut_body(body, segments)
    assert [c.text for c in cuts] == ["Intro.\nMAYA: Hello there.", "\nLIAM: Hi."]
    assert (cuts[0].start_ms, cuts[1].start_ms) == (0, 1500)


@pytest.mark.parametrize(
    ("body", "segments", "cut_texts"),
    [
        # snapshot-prod-20261129, "He Co-Invented the Transformer", entries 5967-5969: "on" was
        # found inside "Llion" and "in" after it, so two cuts split the speaker's name.
        (
            "Sakana: trust\nLlion Jones: on\nLlion Jones: in it.",
            [
                {"text": "trust", "speaker_label": "Sakana"},
                {"text": " on", "speaker_label": "Llion Jones"},
                {"text": " in it.", "speaker_label": "Llion Jones"},
            ],
            ["Sakana: trust", "\nLlion Jones: on", "\nLlion Jones: in it."],
        ),
        # "Building Reddit's iOS and Android", entry 463: "A" was found inside "SPEAKER_03".
        (
            "SPEAKER_01: So.\nSPEAKER_03: A lot of us.",
            [
                {"text": "So.", "speaker_label": "SPEAKER_01"},
                {"text": " A", "speaker_label": "SPEAKER_03"},
                {"text": " lot of us.", "speaker_label": "SPEAKER_03"},
            ],
            ["SPEAKER_01: So.", "\nSPEAKER_03: A", " lot of us."],
        ),
        # A diarized body whose entries carry no label (21,567 cuts on that snapshot).
        (
            "SPEAKER_00: Yes.\nSPEAKER_01: A deal.",
            [{"text": "Yes."}, {"text": " A"}, {"text": " deal."}],
            ["SPEAKER_00: Yes.", "\nSPEAKER_01: A", " deal."],
        ),
        # "The History of Bad Ideas", entry 24: a speaker saying their own name was found inside
        # their label, and the next cut began ": David Runciman".
        (
            "Intro.\nDavid Runciman: David Runciman\nHelen: Hi.",
            [
                {"text": "Intro."},
                {"text": " David Runciman", "speaker_label": "David Runciman"},
                {"text": " Hi.", "speaker_label": "Helen"},
            ],
            ["Intro.", "\nDavid Runciman: David Runciman", "\nHelen: Hi."],
        ),
    ],
)
def test_a_short_entry_is_found_after_its_speaker_label_not_inside_it(
    body: str, segments: list[dict[str, str]], cut_texts: list[str]
) -> None:
    cuts = cut_body(body, segments)
    assert [c.text for c in cuts] == cut_texts
    assert _join(cuts) == body


def test_an_entry_that_starts_with_a_label_is_found_at_pos_not_at_a_later_repeat() -> None:
    """The fable advisor's review of #2711: searching past the label first skipped an entry whose
    own text starts with one, found its repeat later on, and swallowed the cuts between (the join
    still held). The search runs from the previous match; it moves past the label only when the
    match lies inside it."""
    body = "S0: ok. SPEAKER_01: Thank you. S0: more. S0: SPEAKER_01: Thank you."
    texts = ["ok.", "SPEAKER_01: Thank you.", "more.", "SPEAKER_01: Thank you."]
    cuts = cut_body(body, [{"text": t, "speaker_label": "S0"} for t in texts])
    assert [c.text for c in cuts] == [
        "S0: ok.",
        " SPEAKER_01: Thank you.",
        " S0: more.",
        " S0: SPEAKER_01: Thank you.",
    ]


def test_an_entry_found_only_inside_its_label_has_no_cut_of_its_own() -> None:
    """Advisor's N1: "n" occurs in "Ann:" and nowhere after it, so it joins the next cut rather
    than split the label."""
    cuts = cut_body(
        "Ann: a\nAnn: m",
        [
            {"text": "a", "speaker_label": "Ann"},
            {"text": "n", "speaker_label": "Ann"},
            {"text": "m", "speaker_label": "Ann"},
        ],
    )
    assert [c.text for c in cuts] == ["Ann: a", "\nAnn: m"]


def test_an_entry_whose_own_text_starts_with_a_label_is_found_at_that_label() -> None:
    """ "In Moscow's Shadows" bonus minipod, entry 295: the entry's text holds the body's label
    (``SPEAKER_01: Um, …``, stored label SPEAKER_00). Past the label it is not found, so it is
    searched for from the previous cut's end, as before the label skip."""
    body = "SPEAKER_00: So. SPEAKER_01: Um, what struck me about Navalny and his movement"
    segments = [
        {"text": "So.", "speaker_label": "SPEAKER_00"},
        {"text": "SPEAKER_01: Um, what struck me about", "speaker_label": "SPEAKER_00"},
        {"text": "Navalny and his movement", "speaker_label": "SPEAKER_00"},
    ]
    cuts = cut_body(body, segments)
    assert [c.text for c in cuts] == [
        "SPEAKER_00: So.",
        " SPEAKER_01: Um, what struck me about",
        " Navalny and his movement",
    ]


def test_explicit_char_spans_are_used_when_every_segment_has_a_pair() -> None:
    body = "[AD] Hello. World. [AD]"
    segments = [
        {"text": "Hello.", "char_start": 5, "char_end": 11, "start": 1.0, "end": 2.0},
        {"text": "World.", "char_start": 12, "char_end": 18, "start": 2.0, "end": 3.0},
    ]
    cuts = cut_body(body, segments)
    assert [c.text for c in cuts] == ["[AD] Hello.", " World. [AD]"]


def test_unusable_char_spans_fall_back_to_finding_the_text() -> None:
    body = "One. Two."
    segments = [{"text": "One.", "char_start": 0}, {"text": "Two.", "char_start": 5}]
    assert [c.text for c in cut_body(body, segments)] == ["One.", " Two."]
    backwards = [
        {"text": "One.", "char_start": 5, "char_end": 9},
        {"text": "Two.", "char_start": 0, "char_end": 4},
    ]
    assert [c.text for c in cut_body(body, backwards)] == ["One.", " Two."]


def test_a_segment_not_found_in_the_body_joins_the_cut_after_it() -> None:
    body = "Alpha. Beta. Gamma."
    segments = [{"text": "Alpha."}, {"text": "missing"}, {"text": "Gamma."}]
    assert [c.text for c in cut_body(body, segments)] == ["Alpha.", " Beta. Gamma."]


def test_a_cut_carries_its_anchors_speaker_fields_and_position() -> None:
    body = "Maya: Hello there.\nLiam: Hi."
    segments = [
        {
            "text": "Hello there.",
            "speaker_label": "Maya",
            "voice_type": "unknown",
            "speaker_role": "host",
        },
        {"text": "Hi.", "speaker_label": "Liam", "speaker_role": "guest", "speaker": "SPEAKER_01"},
    ]
    cuts = cut_body(body, segments)
    assert [
        (c.speaker_label, c.voice_type, c.speaker_role, c.voice_id, c.source_segment_id, c.absorbed)
        for c in cuts
    ] == [("Maya", "unknown", "host", None, "0", 0), ("Liam", None, "guest", "SPEAKER_01", "1", 0)]
    assert cuts[1].columns() == {
        "seq": 1,
        "start_ms": None,
        "end_ms": None,
        "text": "\nLiam: Hi.",
        "speaker_label": "Liam",
        "voice_type": None,
        "speaker_role": "guest",
        "voice_id": "SPEAKER_01",
        "source_segment_id": "1",
    }


def test_a_cut_that_absorbed_entries_counts_them_and_keeps_its_anchors_fields() -> None:
    """Entries not found join the next found one, and those after the last found one join the
    last cut; the cut keeps its anchor's position (where its word timings are)."""
    body = "Alpha. Beta. Gamma. Delta."
    segments = [
        {"text": "Alpha.", "speaker_label": "A"},
        {"text": "missing", "speaker_label": "B"},
        {"text": "also missing", "speaker_label": "B"},
        {"text": "Gamma.", "speaker_label": "C"},
        {"text": "gone", "speaker_label": "D"},
    ]
    cuts = cut_body(body, segments)
    assert [(c.text, c.speaker_label, c.source_segment_id, c.absorbed) for c in cuts] == [
        ("Alpha.", "A", "0", 0),
        (" Beta. Gamma. Delta.", "C", "3", 3),
    ]


def test_a_voice_type_the_segments_table_refuses_is_not_stored() -> None:
    cuts = cut_body("Hi.", [{"text": "Hi.", "voice_type": "robot", "speaker_label": ""}])
    assert (cuts[0].voice_type, cuts[0].speaker_label) == (None, None)


def test_cuts_without_a_found_segment_carry_no_speaker_fields() -> None:
    cuts = cut_body("one\ntwo\n", [{"text": "absent", "speaker_label": "A"}])
    assert [(c.text, c.speaker_label, c.source_segment_id, c.absorbed) for c in cuts] == [
        ("one\n", None, None, 0),
        ("two\n", None, None, 0),
    ]


def test_zero_length_cuts_are_dropped_and_seq_renumbered() -> None:
    body = "Same. Same."
    segments = [
        {"text": "Same.", "char_start": 0, "char_end": 5},
        {"text": "", "char_start": 5, "char_end": 5},
        {"text": "Same.", "char_start": 6, "char_end": 11},
    ]
    cuts = cut_body(body, segments)
    assert [(c.seq, c.text) for c in cuts] == [(0, "Same."), (1, " Same.")]


def test_no_segments_or_none_found_cut_one_line_each_without_times() -> None:
    body = "line one\r\nline two\nlast"
    for segments in (None, [], [{"text": "nowhere"}]):
        cuts = cut_body(body, segments)
        assert [c.text for c in cuts] == ["line one\r\n", "line two\n", "last"]
        assert all(c.start_ms is None and c.end_ms is None for c in cuts)


def test_an_empty_body_has_no_cuts() -> None:
    assert cut_body("", [{"text": "x"}]) == []


def test_unicode_survives_the_cut() -> None:
    body = "Café — crème.\nNaïve façade."
    segments = [{"text": "Café — crème."}, {"text": "Naïve façade."}]
    assert _join(cut_body(body, segments)) == body


@pytest.mark.parametrize(
    "seconds,ms",
    [(0.0, 0), (12.225, 12225), (1.0005, 1001), (1.0004, 1000), ("2.5", 2500), (None, None)],
)
def test_seconds_round_half_up_to_milliseconds(seconds: object, ms: int | None) -> None:
    assert seconds_to_ms(seconds) == ms


def test_an_end_before_its_start_nulls_both_times() -> None:
    cuts = cut_body("A. B.", [{"text": "A.", "start": 2.0, "end": 1.0}, {"text": "B."}])
    assert (cuts[0].start_ms, cuts[0].end_ms) == (None, None)


def test_article_paragraphs_keep_their_blank_lines() -> None:
    body = "First para\nstill first.\n\nSecond.\n\n\nThird."
    cuts = paragraph_cuts(body)
    assert [c.text for c in cuts] == ["First para\nstill first.\n\n", "Second.\n\n\n", "Third."]
    assert _join(cuts) == body


def test_a_cut_that_does_not_join_back_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper import document_cut

    monkeypatch.setattr(document_cut, "_line_cuts", lambda body: [Cut(0, "other", None, None)])
    with pytest.raises(DocumentCutError):
        cut_body("body", None)


def _three() -> list[Cut]:
    return [Cut(0, "Hello", None, None), Cut(1, " there", None, None), Cut(2, " you.", None, None)]


@pytest.mark.parametrize(
    "span,expected",
    [
        ((0, 5), CutRange(0, 0, 0, 5)),
        ((2, 8), CutRange(0, 2, 1, 3)),
        ((5, 11), CutRange(1, 0, 1, 6)),
        ((5, 12), CutRange(1, 0, 2, 1)),
        ((0, 16), CutRange(0, 0, 2, 5)),
        ((5, 5), CutRange(1, 0, 1, 0)),
        ((16, 16), CutRange(2, 5, 2, 5)),
    ],
)
def test_a_span_maps_to_its_cut_range(span: tuple[int, int], expected: CutRange) -> None:
    assert cut_range(_three(), *span) == expected


@pytest.mark.parametrize("span", [(-1, 3), (3, 2), (0, 17)])
def test_a_span_outside_the_body_or_reversed_is_refused(span: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        cut_range(_three(), *span)


def test_every_fixture_chunk_span_round_trips_through_its_range() -> None:
    from podcast_scraper.search.chunker import chunk_transcript

    body = (_FIXTURE / "p01_e01.txt").read_text(encoding="utf-8")
    segments = json.loads((_FIXTURE / "p01_e01.segments.json").read_text(encoding="utf-8"))
    cuts = cut_body(body, segments)
    for chunk in chunk_transcript(body, target_tokens=120, overlap_tokens=20):
        r = cut_range(cuts, chunk.char_start, chunk.char_end)
        text = "".join(
            c.text[
                r.start_offset if c.seq == r.start_seq else 0 : (
                    r.end_offset if c.seq == r.end_seq else None
                )
            ]
            for c in cuts[r.start_seq : r.end_seq + 1]
        )
        assert text == body[chunk.char_start : chunk.char_end]


def test_a_cuts_position_counts_every_entry_of_the_file_a_malformed_one_included() -> None:
    """``podcast_word_timings.words`` is indexed by the file position, a non-dict entry included
    (database's word-timings importer, as ``segments_view`` numbers), so the cut's must be too."""
    entries: list[Any] = [{"text": "Alpha."}, None, {"text": "Beta."}]
    cuts = cut_body("Alpha. Beta.", entries)
    assert [(c.text, c.source_segment_id) for c in cuts] == [("Alpha.", "0"), (" Beta.", "2")]


def test_the_voice_types_a_cut_keeps_are_the_ones_the_segments_table_allows() -> None:
    from podcast_scraper.db import schema
    from podcast_scraper.db.migrations_corpus.versions import corpus_0020_no_files
    from podcast_scraper.document_cut import _VOICE_TYPES

    def allowed(sql_list: str) -> frozenset[str]:
        return frozenset(v.strip().strip("'") for v in sql_list.split(","))

    assert allowed(schema._VOICE_TYPES) == _VOICE_TYPES
    assert allowed(corpus_0020_no_files._VOICE_TYPES) == _VOICE_TYPES


@pytest.mark.parametrize(
    ("text", "label", "spoken"),
    [
        ("\nMaya: Hello there. ", "Maya", "Hello there."),
        (" Hello there.", "Maya", "Hello there."),
        # An unlabelled entry under a diarized body (21,567 cuts of snapshot-prod-20261129).
        ("\nSPEAKER_01: A deal.", None, "A deal."),
        ("\nSPEAKER: A deal.", None, "A deal."),
        # The body's bare SPEAKER against a stored diarized id ("Brazil: The Emperor's Anthem",
        # entries 629 and 1159; "The Netherlands", entry 329): database 2026-11-30.
        (
            "\nSPEAKER: Which I think is not very admirable.",
            "SPEAKER_03",
            "Which I think is not very admirable.",
        ),
        # A numbered label under another diarized id is the entry's own text ("In Moscow's
        # Shadows" bonus minipod, entry 295).
        ("\nSPEAKER_01: Um, and", "SPEAKER_00", "SPEAKER_01: Um, and"),
        # A named speaker's turn keeps a diarized-looking start: it is what they said.
        ("\nMaya: SPEAKER: is a word.", "Maya", "SPEAKER: is a word."),
        ("SPEAKER_01: x", "Maya", "SPEAKER_01: x"),
    ],
)
def test_a_turns_spoken_text_is_its_cut_without_the_speaker_label(
    text: str, label: str | None, spoken: str
) -> None:
    assert turn_text(text, label) == spoken
