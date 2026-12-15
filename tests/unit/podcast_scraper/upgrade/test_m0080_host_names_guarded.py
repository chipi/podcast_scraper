"""0080's rules without a database: the list, the same-person rule, the known hosts, the cleaned
labels by voice, and the duplicate names."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, FrozenSet, Optional, Tuple

import pytest

from podcast_scraper.upgrade.migrations.m0072_published_names_completed import _Voice
from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import (
    cleaned_targets,
    duplicates_after,
    known_hosts,
    load_list,
    load_overrides,
    same_person,
)
from podcast_scraper.upgrade.rows import RowsRefused


def _list(tmp_path: Path, voices: list, dups: list | None = None) -> Path:
    path = tmp_path / "list.json"
    path.write_text(json.dumps({"voices": voices, "remaining_duplicates": dups or []}))
    return path


def test_the_list_reads_entries_and_expected_duplicates(tmp_path: Path) -> None:
    listed, dups = load_list(
        _list(
            tmp_path,
            [["ep", "SPEAKER_00", "Kim Host", "Lee Host", "host", "why"],
             ["ep", "SPEAKER_01", "Lee Host", "", "", "why"]],  # fmt: skip
            [["ep", "Lee Host", ["SPEAKER_00", "SPEAKER_02"]]],
        )
    )
    assert listed[("ep", "SPEAKER_00")] == ("Kim Host", "Lee Host", "host", "why")
    assert listed[("ep", "SPEAKER_01")] == ("Lee Host", None, None, "why")
    assert dups == {("ep", "Lee Host"): frozenset({"SPEAKER_00", "SPEAKER_02"})}


@pytest.mark.parametrize(
    "row, match",
    [
        (["ep", "SPEAKER_00", "Kim Host", "Lee Host", "host", " "], "names no authority"),
        (["ep", "SPEAKER_00", "Kim Host", "Kim Host", "host", "why"], "changes nothing"),
        (["ep", "SPEAKER_00", "", "Lee Host", "", "why"], "without a role"),
    ],
)
def test_an_entry_the_list_cannot_apply_is_refused(tmp_path: Path, row: list, match: str) -> None:
    with pytest.raises(RowsRefused, match=match):
        load_list(_list(tmp_path, [row]))


def test_role_overrides_read_as_listed_and_refuse_without_a_role_or_authority(
    tmp_path: Path,
) -> None:
    path = tmp_path / "list.json"
    path.write_text(json.dumps({"voices": [], "role_overrides": [["ep", "Ann", "guest", "why"]]}))
    assert load_overrides(path) == [("ep", "Ann", "guest", "why")]
    for row, match in ((["ep", "Ann", "mentioned", "why"], "role 'mentioned'"),
                       (["ep", "Ann", "guest", " "], "names no authority")):  # fmt: skip
        path.write_text(json.dumps({"voices": [], "role_overrides": [row]}))
        with pytest.raises(RowsRefused, match=match):
            load_overrides(path)


@pytest.mark.parametrize(
    "raw",
    [
        b"\xef\xbb\xbf" + json.dumps({"voices": [], "role_overrides": []}).encode(),
        b'{"voices": [], "role_overrides": [["ep", "\xed\xa0\x80", "guest", "why"]]}',
    ],
    ids=["utf-8 BOM", "surrogate bytes"],
)
def test_a_list_that_is_not_strict_utf8_json_is_refused(tmp_path: Path, raw: bytes) -> None:
    """``json.loads`` on bytes would accept both (it strips a BOM, decodes surrogatepass); the
    list is read as strict UTF-8, so neither loads."""
    path = tmp_path / "list.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_list(path)
    with pytest.raises(ValueError):
        load_overrides(path)


def test_a_voice_listed_twice_is_refused(tmp_path: Path) -> None:
    row = ["ep", "SPEAKER_00", "Kim Host", "Lee Host", "host", "why"]
    with pytest.raises(RowsRefused, match="listed twice"):
        load_list(_list(tmp_path, [row, row]))


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("Kevin Roose", "Kevin Roose", True),
        ("Kevin Roose", "Roose", True),  # a subset of the other's words
        ("Dr. Ann Lee", "Ann Lee", True),  # titles are not words of the name
        ("Kevin Roose", "Kevin Roost", True),  # a surname heard another way
        ("Kevin Roose", "Casey Newton", False),
        ("Dana Sands", "Dana Zane", False),  # a shared first name is not enough
        ("Robert Pape", "Karen Pape", True),  # same surname: the rule's own reading
    ],
)
def test_same_person_is_commons_rule(a: str, b: str, same: bool) -> None:
    assert same_person(a, b) is same


def test_known_hosts_come_from_every_stored_list() -> None:
    diag = {
        "tried": {"known_hosts": ["A One"]},
        "decision_trace": {
            "inputs": {
                "detection": {"hosts": ["B Two"]},
                "known_hosts": ["C Three"],
                "host_pool": [["D Four", "known_hosts"]],
            }
        },
    }
    assert known_hosts(diag, {"basic": {"hosts": ["E Five"]}}) == {
        "A One",
        "B Two",
        "C Three",
        "D Four",
        "E Five",
    }
    assert known_hosts({}, {}) == set()


def _seg(voice: str, label: str | None) -> SimpleNamespace:
    return SimpleNamespace(voice_id=voice, speaker_label=label)


def test_a_swap_maps_each_label_to_its_voice_s_new_name() -> None:
    rsegs = [_seg("S0", "Kim"), _seg("S1", "Lee"), _seg("S2", "S2"), _seg("S3", "Ori")]
    voices = {
        "S0": _Voice("S0", "Kim", "Lee", "host"),
        "S1": _Voice("S1", "Lee", "Kim", "host"),
        "S2": _Voice("S2", None, "Pat", "guest"),
    }
    targets, split = cleaned_targets(rsegs, voices)
    assert split == []
    assert targets["Kim"] == "Lee" and targets["Lee"] == "Kim"
    assert targets["S2"] == "Pat"
    assert targets["Ori"] == "Ori" and targets["S3"] == "S3"


def test_a_label_two_voices_hold_with_two_names_after_cannot_be_mapped() -> None:
    rsegs = [_seg("S0", "Kim"), _seg("S4", "Kim")]
    targets, split = cleaned_targets(rsegs, {"S0": _Voice("S0", "Kim", "Lee", "host")})
    assert split == ["Kim"]
    assert "Kim" not in targets


def test_a_label_two_voices_hold_with_one_name_after_maps() -> None:
    rsegs = [_seg("S0", "Kim"), _seg("S4", "Kim")]
    voices = {"S0": _Voice("S0", "Kim", "Lee", "host"), "S4": _Voice("S4", "Kim", "Lee", "host")}
    assert cleaned_targets(rsegs, voices) == ({"Kim": "Lee", "S0": "Lee", "S4": "Lee"}, [])


# Revision 2 (record §4 "Revision 2 after the second step-5 read"): each cleaned prefix decided by
# its aligned raw turn, under the guard. One raw turn and one cleaned turn per segment, in step, so
# difflib pairs them position by position; the texts differ enough that no neighbour scores near.
P0 = "The first long passage is about the weather high in the northern mountains."
P1 = "A second passage describes trains that keep running late across the city."
P2 = "Thirdly we hear the full history of the old town hall and its clock tower."
P3 = "The fourth part lists gardening tools, their prices and where to buy them."
P4 = "Our committee met on Tuesday to discuss the new public library budget plan."
P4_CLOSE = "Our committee gathered on Friday to argue about the library budget plan."
P5 = "Fifth comes a recipe for bread with seeds, honey and a long slow rise."
P5_ELSEWHERE = "Nothing like this was ever said by anyone in the raw transcript at all."
RAW_R2 = [
    (0, "S0", "Kim", P0),
    (1, "S1", "Lee", P1),
    (2, "S2", "Ann", P2),
    (3, "S4", "Ori", P3),
    (4, "S0", "Kim", P4),
    (5, "S1", "Lee", P5),
    (6, "S2", "Ann", "Yes."),
    (7, "S4", "Ori", "Yes."),
    (8, "S4", "Ori", "Ok."),
]
CLEANED_R2 = [
    (0, "Kim", P0),  # aligned to S0, its old name: rewritten to Lee
    (1, "Kim", P1),  # aligned to S1, already its target: left
    (2, "Kim", P2),  # aligned to S2, whose old name is Ann: names another, left
    (3, "Ann", P3),  # aligned to S4, an unlisted voice: left
    (4, "Lee", P4_CLOSE),  # a swap label on a pair under 0.8: left
    (5, "Lee", P5_ELSEWHERE),  # a swap label, no pair: left
    (6, "Ann", "Yes."),  # too short to pair; unguarded, S2 saying its old name: by label
    (7, "Ann", "Yes."),  # too short; unguarded, S4 (unlisted): left
    (8, "Ori", "Ok."),  # too short; its label maps to itself: left
]
VOICES_R2 = {
    "S0": _Voice("S0", "Kim", "Lee", "host"),
    "S1": _Voice("S1", "Lee", "Kim", "host"),
    "S2": _Voice("S2", "Ann", None, None),
}


def _raw_r2() -> list:
    return [
        SimpleNamespace(
            seq=s, voice_id=v, speaker_label=lab, text=("\n" if s else "") + f"{lab}: {t}"
        )
        for s, v, lab, t in RAW_R2
    ]


def _cleaned_r2() -> list:
    return [
        SimpleNamespace(seq=s, text=("\n" if s else "") + f"{lab}: {t}") for s, lab, t in CLEANED_R2
    ]


def test_each_cleaned_prefix_is_decided_by_its_aligned_turn_under_the_guard() -> None:
    from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import cleaned_decisions

    decided, counts = cleaned_decisions(_raw_r2(), _cleaned_r2(), VOICES_R2)
    assert decided == {(0, 0): "Lee", (6, 0): "S2"}
    assert dict(counts) == {
        "rewritten_aligned": 1,
        "left_already_target": 1,
        "left_names_another": 1,
        "left_unlisted": 1,
        "left_swap_below_guard": 1,
        "left_unaligned_swap": 1,
        "rewritten_by_label": 1,
        "left_unguarded_disagrees": 1,
        "left_unaligned_unchanged": 1,
    }


def test_the_writer_and_the_verify_decide_the_same_buckets() -> None:
    """The verify's own implementation (``m0080_cleaned_check``, written apart) agrees with the
    writer on this fixture; on c_mv_b they agree on all 4,836 prefixes
    (``check_buckets_c_mv_b.out``)."""
    from podcast_scraper.upgrade.migrations.m0080_cleaned_check import cleaned_check
    from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import cleaned_decisions

    _decided, counts = cleaned_decisions(_raw_r2(), _cleaned_r2(), VOICES_R2)
    raw = [(r.seq, r.voice_id, r.speaker_label, r.text) for r in _raw_r2()]
    cleaned = [(c.seq, c.text) for c in _cleaned_r2()]
    voices = {k: (v.old, v.new) for k, v in VOICES_R2.items()}
    buckets, _problems = cleaned_check(raw, cleaned, cleaned, voices)
    assert dict(buckets) == dict(counts)


def test_the_guard_s_pair_ratios_are_as_the_fixture_needs() -> None:
    """The fixture's own premise, checked apart from both implementations: P4_CLOSE pairs with P4
    between 0.6 and 0.8, and P5_ELSEWHERE does not reach 0.6 with P5."""
    import difflib
    import re

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()[:80]

    def ratio(a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, norm(a), norm(b), autojunk=False).ratio()

    assert 0.6 <= ratio(P4, P4_CLOSE) < 0.8
    assert ratio(P5, P5_ELSEWHERE) < 0.6


def test_duplicates_are_names_on_more_than_one_voice_of_an_item() -> None:
    held: Dict[Tuple[int, str], Dict[str, FrozenSet[Tuple[Optional[str], Optional[str]]]]] = {
        (1, "S0"): {"raw": frozenset({("Ann", None)})},
        (1, "S1"): {"raw": frozenset({("Ann", None)})},
        (1, "S2"): {"raw": frozenset({("S2", "unknown")})},
        (2, "S0"): {"raw": frozenset({("Ann", None)})},
    }
    assert duplicates_after(held, {1: "ep1", 2: "ep2"}) == {("ep1", "Ann"): frozenset({"S0", "S1"})}
