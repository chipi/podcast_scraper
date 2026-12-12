"""0073's two rules, without a database: a voice's state from its segments, and the diagnostics
voice that follows it."""

from __future__ import annotations

from typing import Any, Dict

from podcast_scraper.upgrade.migrations.m0073_voice_records_agree import (
    diagnostics_agreed,
    voice_state,
)

V = "SPEAKER_01"


def test_a_name_is_a_person_and_its_type_is_not_read() -> None:
    assert voice_state({"Ana Lee"}, {"unidentified"}, V) == ("Ana Lee", "person")


def test_a_voice_id_or_no_label_is_no_name_with_the_segments_type() -> None:
    assert voice_state({V, None}, {"commercial"}, V) == (None, "commercial")
    assert voice_state({None}, {None}, V) == (None, "unknown")


def test_segments_that_disagree_among_themselves_state_nothing() -> None:
    assert voice_state({"Ana Lee", "Bo Chen"}, {None}, V) is None
    assert voice_state({"Ana Lee", V}, {None}, V) is None
    assert voice_state({V}, {"cameo", "commercial"}, V) is None


def test_the_diagnostics_voice_follows_its_segments_and_keeps_the_rest() -> None:
    body: Dict[str, Any] = {
        "trace": ["kept"],
        "voices": [
            {"voice": "SPEAKER_00", "resolved_name": "Ana Lee", "named": True,
             "voice_type": "unknown", "source": "self_intro", "role": "host"},
            {"voice": V, "resolved_name": V, "named": False, "voice_type": "person",
             "source": "raw", "role": "guest"},
            {"voice": "SPEAKER_02", "resolved_name": "Bo Chen", "named": True,
             "voice_type": "person", "source": "llm", "role": "guest"},
        ],
    }  # fmt: skip
    states = {"SPEAKER_00": ("Ana Lee", "person"), V: (None, "unknown")}
    after, changed = diagnostics_agreed(body, states)
    assert changed == 2
    assert after["trace"] == ["kept"]
    a, b, c = after["voices"]
    assert (a["voice_type"], a["source"], a["role"]) == ("person", "self_intro", "host")
    assert (b["voice_type"], b["named"], b["source"]) == ("unknown", False, "raw")
    assert c == body["voices"][2]
    assert body["voices"][0]["voice_type"] == "unknown", "the input is not changed"


def test_a_renamed_voice_is_marked_as_the_roster_rewrote_it() -> None:
    body = {"voices": [{"voice": V, "resolved_name": "Zed Old)", "named": True,
                        "voice_type": "person", "source": "self_intro"}]}  # fmt: skip
    after, changed = diagnostics_agreed(body, {V: ("Zed New", "person")})
    assert changed == 1
    assert (after["voices"][0]["resolved_name"], after["voices"][0]["source"]) == (
        "Zed New",
        "roster",
    )
