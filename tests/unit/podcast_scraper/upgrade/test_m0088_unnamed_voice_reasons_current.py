"""0088's rule without a database: each stored voice reason is the one Common's writer gives it,
and a named voice carries neither ``reason`` nor ``expected`` (Common de1ef4e1,
``build_speaker_diagnostics``)."""

from __future__ import annotations

import copy
from typing import Any, Dict

from podcast_scraper.upgrade.migrations.m0088_unnamed_voice_reasons_current import (
    action_for,
    reasons_current,
    SHOW_CENTRIC,
)

AD = "an ad voice (typed commercial): ad voices are not named"
FLOOR = "named, then removed by the talk floor (too little talk to name)"
RAW_REASON = "no self-introduction in own turns and no guests were detected for this episode"


def _voice(**over: Any) -> Dict[str, Any]:
    base = {
        "voice": "SPEAKER_01",
        "named": False,
        "voice_type": "unknown",
        "source": "raw",
        "role": "guest",
        "expected": False,
        "reason": RAW_REASON,
    }
    return {**base, **over}


def test_an_ad_voice_with_a_raw_voice_s_reason_is_rewritten() -> None:
    assert action_for(_voice(voice_type="commercial"), False) == ("rewrite", AD)


def test_a_talk_floor_voice_gets_the_talk_floor_reason() -> None:
    assert action_for(_voice(source="talk_floor"), False) == ("rewrite", FLOOR)


def test_another_non_raw_source_is_named_in_its_reason() -> None:
    got = action_for(_voice(source="llm_third_person"), False)
    assert got == ("rewrite", "named, then removed by llm_third_person")


def test_an_ad_voice_with_no_reason_gains_the_ad_reason() -> None:
    entry = _voice(voice_type="commercial")
    del entry["reason"]
    assert action_for(entry, False) == ("add", AD)


def test_a_named_voice_loses_reason_and_expected() -> None:
    assert action_for(_voice(named=True, source="detector"), False) == ("remove", None)


def test_a_named_voice_with_only_expected_is_removed_too() -> None:
    entry = _voice(named=True)
    del entry["reason"]
    assert action_for(entry, False) == ("remove", None)


def test_a_named_voice_with_neither_key_is_left() -> None:
    entry = _voice(named=True)
    del entry["reason"], entry["expected"]
    assert action_for(entry, False) is None


def test_a_raw_unnamed_voice_is_left_with_or_without_a_reason() -> None:
    assert action_for(_voice(), False) is None
    bare = _voice()
    del bare["reason"]
    assert action_for(bare, False) is None


def test_a_reason_already_current_is_left() -> None:
    assert action_for(_voice(voice_type="commercial", reason=AD), False) is None


def test_a_show_centric_host_gets_the_show_centric_reason_whatever_its_type() -> None:
    host = _voice(role="host", voice_type="commercial")
    assert action_for(host, True) == ("rewrite", SHOW_CENTRIC)
    assert action_for(_voice(role="host", reason=SHOW_CENTRIC), True) is None


def test_a_show_centric_text_outside_a_show_centric_feed_is_rewritten() -> None:
    entry = _voice(role="host", voice_type="commercial", reason=SHOW_CENTRIC)
    assert action_for(entry, False) == ("rewrite", AD)


def test_the_body_changes_only_where_the_rule_says_and_keeps_the_order() -> None:
    named = _voice(voice="SPEAKER_00", named=True, source="detector", resolved_name="Ann Host")
    ad = _voice(voice="SPEAKER_02", voice_type="commercial")
    bare_ad = _voice(voice="SPEAKER_03", voice_type="commercial")
    del bare_ad["reason"]
    raw = _voice(voice="SPEAKER_04")
    body = {"summary": {"show_centric": False, "named": 1}, "voices": [named, ad, bare_ad, raw]}
    stored = copy.deepcopy(body)
    after, done = reasons_current(body)
    assert body == stored
    assert done == {"rewrite": 1, "add": 1, "remove": 1}
    order = ["SPEAKER_00", "SPEAKER_02", "SPEAKER_03", "SPEAKER_04"]
    assert [v["voice"] for v in after["voices"]] == order
    assert after["summary"] == stored["summary"]
    named_after = {k: v for k, v in named.items() if k not in ("reason", "expected")}
    assert after["voices"][0] == named_after
    assert after["voices"][1] == {**ad, "reason": AD}
    assert after["voices"][2] == {**bare_ad, "reason": AD}
    assert after["voices"][3] == raw


def test_a_body_the_rule_does_not_change_is_returned_as_it_is() -> None:
    body = {"voices": [_voice()]}
    after, done = reasons_current(body)
    assert after is body and not any(done.values())


def test_the_show_centric_flag_is_read_from_the_summary() -> None:
    body = {"summary": {"show_centric": True}, "voices": [_voice(role="host")]}
    after, done = reasons_current(body)
    assert done["rewrite"] == 1 and after["voices"][0]["reason"] == SHOW_CENTRIC
