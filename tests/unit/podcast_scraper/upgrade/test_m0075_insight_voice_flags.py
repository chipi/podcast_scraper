"""0075's rule without a database: an insight's voice flags from its first quote's segment, as
Common's GI writer stamps them (``_voice_type_for_char_range``, ``_voice_flags_for_insight``)."""

from __future__ import annotations

from types import SimpleNamespace

from podcast_scraper.upgrade.migrations.m0075_insight_voice_flags import differs, flags, target


def test_a_typed_segment_gives_its_type_whatever_the_label() -> None:
    assert flags(True, "Ana Lee", "cameo") == ("cameo", None)
    assert flags(True, "SPEAKER_01", "commercial") == ("commercial", False)


def test_a_named_untyped_voice_has_no_type_and_is_shown() -> None:
    assert flags(True, "Ana Lee", None) == (None, None)
    assert flags(True, "Host", None) == (None, None)


def test_a_raw_label_untyped_is_unknown_and_hidden() -> None:
    for label in ("SPEAKER_07", "Speaker 3", "unknown_guest_1"):
        assert flags(True, label, None) == ("unknown", False), label


def test_each_not_surfaceable_type_hides() -> None:
    for kind in ("commercial", "unknown", "unidentified"):
        assert flags(True, "SPEAKER_00", kind) == (kind, False)


def test_an_insight_with_no_quote_keeps_its_stored_flags() -> None:
    row = _row(quoted=False, speaker_label=None, speaker_voice_type="commercial")
    assert target(row) == {}
    assert not differs(row, target(row))


def _row(**over: object) -> SimpleNamespace:
    base = dict(
        quoted=True,
        speaker_label="SPEAKER_02",
        voice_type=None,
        speaker_voice_type="unknown",
        surfaceable=False,
        routing_tag="connect",
        salience=0.8667,
        tier=3,
        grounded=True,
    )
    return SimpleNamespace(**{**base, **over})


def test_routing_and_salience_follow_the_flags() -> None:
    assert target(_row()) == {
        "speaker_voice_type": "unknown",
        "surfaceable": False,
        "routing_tag": "connect",
        "salience": 0.9,
    }
    shown = target(_row(speaker_label="Ana Lee"))
    assert shown["surfaceable"] is None and shown["routing_tag"] == "surface"


def test_salience_is_compared_to_four_places() -> None:
    row = _row(salience=0.89999998)
    assert not differs(row, {**target(row), "salience": 0.9})
    assert differs(_row(salience=0.8), target(_row()))
