"""Unit tests for the independent cleaned-text check of 0080 (no database)."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import pytest

from podcast_scraper.upgrade.migrations.m0080_cleaned_check import _norm, _turns, cleaned_check

T0 = "the harbour authority published its annual report on shipping volumes this week"
T1 = "a retired pilot described how fog once closed the northern channel for nine days"
T2 = "volunteers repainted the old lighthouse after the council finally released funds"
T3 = "the museum curator explained why the brass sextant was moved into storage early"
T4 = "engineers tested the new floodgate twice before opening the canal to barges"
T7 = "the committee reviewed the budget proposal and approved the final amendments yesterday"
T7_EDIT = "the committee reviewed the budget plan and signed off on all the changes yesterday"
T8 = "a ferry operator argued that winter timetables should keep the early morning crossing"

VOICES = {
    "SPEAKER_00": ("Alice Ng", "Bea Okoro"),
    "SPEAKER_01": ("Bea Okoro", "Alice Ng"),
    "SPEAKER_02": ("Carl Dube", "Dana Pell"),
    "SPEAKER_04": ("Gus Hale", "Fay Lund"),
}

RAW = [
    (0, "SPEAKER_00", "Alice Ng", f"Alice Ng: {T0}"),
    (1, "SPEAKER_01", "Bea Okoro", f"Bea Okoro: {T1}"),
    (2, "SPEAKER_02", "Carl Dube", f"Carl Dube: {T2}"),
    (3, "SPEAKER_03", "Eve Fox", f"Eve Fox: {T3}"),
    (4, "SPEAKER_04", "Fay Lund", f"Fay Lund: {T4}"),
    (5, "SPEAKER_02", "Carl Dube", "Carl Dube: Hello there."),
    (6, "SPEAKER_03", "Eve Fox", "Eve Fox: Okay thanks."),
    (7, "SPEAKER_00", "Alice Ng", f"Alice Ng: {T7}"),
    (8, "SPEAKER_02", "Carl Dube", f"Carl Dube: {T8}"),
]

# cleaned segments as (label, body) turns; (seq, k) of a turn is its segment and its position
CLEANED: List[List[Tuple[str, str]]] = [
    [("Alice Ng", T0)],  # swap label, aligned, passes the guard: rewritten_aligned
    [("Carl Dube", T2)],  # rewritten_aligned
    [("Eve Fox", T3)],  # aligned to an unlisted voice: left_unlisted
    [("Fay Lund", T4)],  # already the target: left_already_target
    [("Carl Dube", "Hello there.")],  # short, unguarded pair is Carl's old name: by label
    [("Carl Dube", "Okay thanks.")],  # short, unguarded pair is an unlisted voice
    [("Alice Ng", T7_EDIT)],  # swap label, edited text: left_swap_below_guard
    [("SPEAKER_02", T8)],  # aligned to SPEAKER_02, names another: left_names_another
    [
        ("Alice Ng", "zebra quokka vortex nothing alike"),  # unaligned swap
        ("Eve Fox", "plinth ember saxophone granite"),  # unaligned, label unchanged
    ],
    [("Nobody Known", "not a held label")],  # uncounted
]

EXPECTED = Counter(
    {
        "rewritten_aligned": 2,
        "left_unlisted": 1,
        "left_already_target": 1,
        "rewritten_by_label": 1,
        "left_unguarded_disagrees": 1,
        "left_swap_below_guard": 1,
        "left_names_another": 1,
        "left_unaligned_swap": 1,
        "left_unaligned_unchanged": 1,
    }
)

REWRITES = {(0, 0): "Bea Okoro", (1, 0): "Dana Pell", (4, 0): "Dana Pell"}


def _text(turns: List[Tuple[str, str]]) -> str:
    return "\n".join(f"{label}: {body}" for label, body in turns)


def _before() -> List[Tuple[int, str]]:
    return [(seq, _text(turns)) for seq, turns in enumerate(CLEANED)]


def _after(
    relabel: Optional[Dict[Tuple[int, int], str]] = None,
    body: Optional[Dict[Tuple[int, int], str]] = None,
) -> List[Tuple[int, str]]:
    relabel = REWRITES if relabel is None else relabel
    body = body or {}
    out = []
    for seq, turns in enumerate(CLEANED):
        out.append(
            (
                seq,
                _text(
                    [
                        (relabel.get((seq, k), label), body.get((seq, k), text))
                        for k, (label, text) in enumerate(turns)
                    ]
                ),
            )
        )
    return out


def _run(after: List[Tuple[int, str]]) -> Tuple[Counter, List[str]]:
    return cleaned_check(RAW, _before(), after, VOICES)


def test_every_bucket_is_counted_once_and_the_uncounted_prefix_is_ignored() -> None:
    buckets, problems = _run(_after())
    assert buckets == EXPECTED
    assert problems == []


def test_rewritten_prefix_left_as_before_is_a_problem() -> None:
    _, problems = _run(_after(relabel={**REWRITES, (0, 0): "Alice Ng"}))
    assert len(problems) == 1
    assert "seq 0 k 0" in problems[0] and "'Bea Okoro'" in problems[0]


def test_left_prefix_rewritten_is_a_problem() -> None:
    _, problems = _run(_after(relabel={**REWRITES, (2, 0): "Dana Pell", (9, 0): "Zed"}))
    assert len(problems) == 2
    assert any("seq 2 k 0" in p for p in problems)
    assert any("seq 9 k 0" in p for p in problems)


def test_left_swap_prefix_below_guard_must_not_be_rewritten() -> None:
    _, problems = _run(_after(relabel={**REWRITES, (6, 0): "Bea Okoro"}))
    assert len(problems) == 1 and "seq 6 k 0" in problems[0]


def test_body_change_outside_a_label_is_a_problem() -> None:
    _, problems = _run(_after(body={(1, 0): T2 + " extra"}))
    assert problems == ["cleaned seq 1: text changed outside a prefix label"]


def test_second_prefix_in_a_segment_is_tracked_by_position() -> None:
    _, problems = _run(_after(relabel={**REWRITES, (8, 1): "Zed"}))
    assert len(problems) == 1 and "seq 8 k 1" in problems[0]


def test_lost_prefix_is_a_problem() -> None:
    after = _after()
    after[2] = (2, T3)
    _, problems = _run(after)
    assert any("count or position" in p for p in problems)
    assert any(p.startswith("cleaned seq 2") for p in problems)


def test_unlisted_voice_label_map_conflict_leaves_prefix_unaligned() -> None:
    # "Eve Fox" held by an unlisted voice and by a listed one: two targets, no map entry
    raw = [
        (0, "A", "Eve Fox", "Eve Fox: first spoken line of this episode goes right here"),
        (1, "B", "Eve Fox", "Eve Fox: and another one that is quite different from it"),
    ]
    cleaned = [(0, "Eve Fox: nothing that matches the raw text at all, truly")]
    buckets, problems = cleaned_check(raw, cleaned, cleaned, {"A": ("Eve Fox", "Ann Roe")})
    assert buckets == Counter({"left_unaligned_unchanged": 1})
    assert problems == []


def test_appended_text_joins_the_previous_turn_with_no_separator() -> None:
    segs = [
        (0, None, "Ann Roe: I am so glad."),
        (1, None, "So we begin"),  # no prefix: appended whole
        (2, None, "Ben Poe: Hi\nstray tail"),  # no prefix on 2nd line: part of Ben's turn
        (3, None, "tail before\nCy Lee: Yo"),  # text before the first prefix: appended to Ben
    ]
    turns = _turns(segs)
    assert [t.text for t in turns] == [
        " I am so glad.So we begin",
        " Hi\nstray tailtail before\n",
        " Yo",
    ]
    assert _norm(turns[0].text) == "i am so gladso we begin"


@pytest.mark.parametrize("text", ["plain text no prefix", "x" * 70 + ": too long a label"])
def test_text_without_a_valid_prefix_has_no_buckets(text: str) -> None:
    buckets, problems = cleaned_check(RAW, [(0, text)], [(0, text)], VOICES)
    assert buckets == Counter()
    assert problems == []
