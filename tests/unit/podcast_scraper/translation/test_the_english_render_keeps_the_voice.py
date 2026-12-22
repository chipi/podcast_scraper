"""The English render keeps each source turn's voice (record translated_segments_voice_fields).

Batch 3 item 12: a Spanish show's English view showed its ad as "Unidentified speaker 1" (the
original: "Advertisement") and renumbered the next unidentified voice. The English pseudo-segments
carried only the turn's ``speaker_label``; the turn's ``speaker``, ``speaker_role`` and
``voice_type`` never reached them, so every reader of the English segments (the served labels, the
rows import, GI's quote attribution, the ad-free base) saw an unnamed voice with no type.

These tests read the pseudo-segments ``render_target_text`` hands to the screenplay formatter,
which writes the text from ``speaker_label`` alone and passes the three fields through.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper import stage_hooks
from podcast_scraper.translation.artifacts import render_target_text, TranslationDocument
from podcast_scraper.translation.units import TranslationUnit, UnitSentence

pytestmark = pytest.mark.unit


def _turn(turn_id: str, label: str, sents: List[str], **voice: Optional[str]) -> Dict[str, Any]:
    return {
        "turn_id": turn_id,
        "speaker_label": label,
        "sentences": [
            {"sent_id": f"{turn_id}.s{i:02d}", "start_ms": 1000 * i, "end_ms": 1000 * i + 900}
            for i, _ in enumerate(sents, start=1)
        ],
        **voice,
    }


def _unit(turn: Dict[str, Any], sents: List[str]) -> TranslationUnit:
    return TranslationUnit(
        unit_id=f"{turn['turn_id']}.u01",
        turn_id=turn["turn_id"],
        speaker_label=turn["speaker_label"],
        sentences=[
            UnitSentence(sent_id=s["sent_id"], text=t, char_start=0, char_end=len(t))
            for s, t in zip(turn["sentences"], sents)
        ],
    )


def _record(unit: TranslationUnit, english: List[str], alignment: str = "sentence") -> Dict:
    if alignment == "unit":
        sentences = [{"sent_id": unit.sentences[0].sent_id, "en_text": " ".join(english)}]
    else:
        sentences = [{"sent_id": s.sent_id, "en_text": e} for s, e in zip(unit.sentences, english)]
    return {
        "unit_id": unit.unit_id,
        "turn_id": unit.turn_id,
        "status": "ok",
        "alignment": alignment,
        "sentences": sentences,
    }


def _render(
    monkeypatch: pytest.MonkeyPatch, cases: List[tuple], alignment: str = "sentence"
) -> List[Dict[str, Any]]:
    """``cases``: (turn, source sentences, English sentences). The pseudo-segments rendered."""
    seen: List[Dict[str, Any]] = []

    def screenplay(segments: List[Dict[str, Any]]) -> tuple:
        seen.extend(segments)
        text = "\n".join(f"{s['speaker_label']}: {s['text']}" for s in segments) + "\n"
        return text, segments

    monkeypatch.setattr(stage_hooks, "screenplay", screenplay)
    turns = [c[0] for c in cases]
    units = [_unit(c[0], c[1]) for c in cases]
    doc = TranslationDocument.from_dict(
        {"units": [_record(u, c[2], alignment) for u, c in zip(units, cases)]}
    )
    render_target_text(turns, units, doc)
    return seen


AD = _turn(
    "t0000",
    "SPEAKER_00",
    ["Een nieuw jaar.", "Start op shopify.com."],
    speaker="SPEAKER_00",
    voice_type="commercial",
    speaker_role=None,
)
HOST = _turn(
    "t0001",
    "Elías Arbuda",
    ["Antes de empezar."],
    speaker="SPEAKER_05",
    speaker_role="host",
    voice_type=None,
)
VOICE = _turn(
    "t0002",
    "SPEAKER_08",
    ["Yo sé que no es fácil."],
    speaker="SPEAKER_08",
    voice_type="unidentified",
)
SPANISH_SHOW = [
    (AD, ["Een nieuw jaar.", "Start op shopify.com."], ["A new year.", "Start at shopify.com."]),
    (HOST, ["Antes de empezar."], ["Before we start."]),
    (VOICE, ["Yo sé que no es fácil."], ["I know it's not easy."]),
]


def test_a_commercial_turn_renders_english_segments_typed_commercial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    segs = _render(monkeypatch, SPANISH_SHOW)
    ad = [s for s in segs if s["unit_id"] == "t0000.u01"]
    assert [s["text"] for s in ad] == ["A new year.", "Start at shopify.com."]
    assert all(s["voice_type"] == "commercial" and s["speaker"] == "SPEAKER_00" for s in ad)


def test_each_turn_keeps_its_own_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three turns, three different voices: none takes another turn's fields."""
    by_unit = {s["unit_id"]: s for s in _render(monkeypatch, SPANISH_SHOW)}
    host, voice = by_unit["t0001.u01"], by_unit["t0002.u01"]
    assert (host["speaker"], host["speaker_role"]) == ("SPEAKER_05", "host")
    assert "voice_type" not in host
    assert (voice["speaker"], voice["voice_type"]) == ("SPEAKER_08", "unidentified")
    assert "speaker_role" not in voice


def test_the_label_is_still_the_turns_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """The text is written from ``speaker_label``; the raw id must not replace the name."""
    labels = {s["unit_id"]: s["speaker_label"] for s in _render(monkeypatch, SPANISH_SHOW)}
    assert labels == {
        "t0000.u01": "SPEAKER_00",
        "t0001.u01": "Elías Arbuda",
        "t0002.u01": "SPEAKER_08",
    }


def test_the_whole_unit_fallback_keeps_the_voice_too(monkeypatch: pytest.MonkeyPatch) -> None:
    segs = _render(monkeypatch, SPANISH_SHOW, alignment="unit")
    by_unit = {s["unit_id"]: s for s in segs}
    assert len(segs) == 3
    assert by_unit["t0000.u01"]["voice_type"] == "commercial"
    assert by_unit["t0001.u01"]["speaker_role"] == "host"
    assert by_unit["t0002.u01"]["speaker"] == "SPEAKER_08"


def test_a_turn_without_voice_fields_gives_segments_without_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absent, ``None`` or empty: nothing is written, so a reader never sees an empty type."""
    bare = _turn("t0000", "Ana", ["Hola."], speaker="", speaker_role=None)
    (seg,) = _render(monkeypatch, [(bare, ["Hola."], ["Hello."])])
    assert not {"speaker", "speaker_role", "voice_type"} & set(seg)


@pytest.mark.parametrize("field", ["speaker", "speaker_role", "voice_type"])
def test_an_empty_voice_field_alone_is_not_written(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Each field on its own: the step-8 reader's mutant copying "" for one field only."""
    bare = _turn("t0000", "Ana", ["Hola."], **{field: ""})
    (seg,) = _render(monkeypatch, [(bare, ["Hola."], ["Hello."])])
    assert field not in seg
