"""Search times a transcript hit by its words in the episode's timed transcript, which it read
through ``to_contract_segments``: one pydantic segment, its speaker label and its id per entry,
only to keep ``(start, end, text)``. That was 2.2 of the 2.6 s a cold search spent timing hits
(py-spy, 2026-12-25). The timed transcript is read straight from the entries now, and is what the
contract segments gave: the same entries dropped, the same order, the same milliseconds."""

from __future__ import annotations

from typing import Any

import pytest

from podcast_scraper.server import app_episode_search as search
from podcast_scraper.server.segments_view import to_contract_segments

pytestmark = [pytest.mark.unit]

MIXED: list[Any] = [
    {"start": 5.0, "end": 6.0, "text": "later", "speaker_label": "SPEAKER_01", "position": 4},
    "not an entry",
    {"start": 1.0, "end": 2.0, "text": "first"},
    {"end": 3.0, "text": "no start"},
    {"start": "2.5", "end": "3.25", "text": "numbers as text"},
    {"start": float("nan"), "end": 4.0, "text": "nan"},
    {"start": 4.0, "end": float("inf"), "text": "inf"},
    {"start": 4.0, "end": 4.5, "text": None},
    {"start": 1.0, "end": 1.5, "text": "same start, after first", "voice_type": "cameo"},
    {"start": 1.9485, "end": 2.0005, "text": "rounding half up"},
    {"start": None, "end": 1.0, "text": "none"},
    {"start": 0, "end": 0, "text": ""},
]


def _before(raw: Any) -> list[tuple[int, int, str]]:
    return search._segments_from(to_contract_segments(raw))


@pytest.mark.parametrize(
    "raw",
    [MIXED, [], None, {"segments": MIXED}, "x", [{"start": 2, "end": 1, "text": "ends first"}]],
)
def test_the_timed_transcript_is_what_the_contract_segments_gave(raw: Any) -> None:
    assert search._segments_of(raw) == _before(raw)


def test_the_timed_transcript_builds_no_contract_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(raw: Any) -> list[Any]:
        raise AssertionError("built contract segments only to read their times and text")

    monkeypatch.setattr(search, "to_contract_segments", refused)
    assert search._segments_of(MIXED) == [
        (0, 0, ""),
        (1000, 2000, "first"),
        (1000, 1500, "same start, after first"),
        (1949, 2001, "rounding half up"),
        (2500, 3250, "numbers as text"),
        (5000, 6000, "later"),
    ]


def test_a_negative_time_is_refused_as_the_contract_refuses_it() -> None:
    raw = [{"start": -1.0, "end": 2.0, "text": "before the start"}]
    with pytest.raises(Exception) as before:
        _before(raw)
    with pytest.raises(type(before.value)):
        search._segments_of(raw)
