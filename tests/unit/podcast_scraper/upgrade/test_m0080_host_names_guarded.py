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


def test_duplicates_are_names_on_more_than_one_voice_of_an_item() -> None:
    held: Dict[Tuple[int, str], Dict[str, FrozenSet[Tuple[Optional[str], Optional[str]]]]] = {
        (1, "S0"): {"raw": frozenset({("Ann", None)})},
        (1, "S1"): {"raw": frozenset({("Ann", None)})},
        (1, "S2"): {"raw": frozenset({("S2", "unknown")})},
        (2, "S0"): {"raw": frozenset({("Ann", None)})},
    }
    assert duplicates_after(held, {1: "ep1", 2: "ep2"}) == {("ep1", "Ann"): frozenset({"S0", "S1"})}
