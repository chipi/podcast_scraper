"""0072: the pure rules of the published-names migration (no database)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pytest

from podcast_scraper.upgrade import reviewer_verdicts as rv
from podcast_scraper.upgrade.migrations import m0072_published_names_completed as m
from podcast_scraper.upgrade.rows import RowsRefused

pytestmark = [pytest.mark.unit]

EP = "ep1"
Entry = Tuple[Optional[str], Optional[str], Optional[str], Optional[str], str]
Key = Tuple[str, str]


def _rename(old: str, new: str) -> Entry:
    return (old, "guest", new, "guest", "why")


def _unname(old: str) -> Entry:
    return (old, "guest", None, None, "why")


def _name(new: str) -> Entry:
    return (None, None, new, "guest", "why")


def _verdicts(spec: Dict[Key, Tuple[str, str, str]]) -> rv.Verdicts:
    """``{key: (verdict, basis, name)}`` as a validated verdicts file would hold it."""
    out = rv.Verdicts(migration_id=m.MIGRATION_ID, header={})
    for key, (verdict, basis, name) in spec.items():
        out.rows[key] = rv.Verdict(
            name=name, verdict=verdict, evidence="", meta="", basis=basis, segment_idx=1
        )
    return out


# --- applied_entries ----------------------------------------------------------------------


def test_a_rename_applies_on_correct_and_not_on_wrong_person() -> None:
    ok, bad = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {ok: _rename("Old A", "New A"), bad: _rename("Old B", "New B")}
    verdicts = _verdicts(
        {
            ok: ("CORRECT", "self_intro", "New A"),
            bad: ("WRONG_PERSON", "another_person", "New B"),
        }
    )
    assert m.applied_entries(listed, verdicts) == {ok: listed[ok]}


def test_a_rename_applies_on_correct_misspelled() -> None:
    key = (EP, "SPEAKER_00")
    listed = {key: _rename("Old A", "New A")}
    verdicts = _verdicts({key: ("CORRECT_MISSPELLED", "self_intro", "New A")})
    assert m.applied_entries(listed, verdicts) == listed


def test_an_unnaming_applies_on_wrong_person_and_not_on_correct() -> None:
    gone, kept = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {gone: _unname("Old A"), kept: _unname("Old B")}
    verdicts = _verdicts(
        {
            gone: ("WRONG_PERSON", "another_person", "Old A"),
            kept: ("CORRECT", "self_intro", "Old B"),
        }
    )
    assert m.applied_entries(listed, verdicts) == {gone: listed[gone]}


def test_a_listed_voice_without_a_verdict_is_refused() -> None:
    a, b = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {a: _rename("Old A", "New A"), b: _rename("Old B", "New B")}
    verdicts = _verdicts({a: ("CORRECT", "self_intro", "New A")})
    with pytest.raises(RowsRefused, match="without a verdict"):
        m.applied_entries(listed, verdicts)


def test_an_applying_verdict_on_undecidable_is_refused() -> None:
    key = (EP, "SPEAKER_00")
    listed = {key: _rename("Old A", "New A")}
    verdicts = _verdicts({key: ("CORRECT", rv.UNDECIDABLE, "New A")})
    with pytest.raises(RowsRefused, match="undecidable"):
        m.applied_entries(listed, verdicts)


def test_a_swap_group_with_a_member_not_applied_is_dropped_whole() -> None:
    a, b = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {a: _rename("Xavier", "Yara"), b: _rename("Yara", "Xavier")}
    verdicts = _verdicts(
        {
            a: ("CORRECT", "self_intro", "Yara"),
            b: ("WRONG_PERSON", "another_person", "Xavier"),
        }
    )
    assert m.swap_groups(listed) == [{a, b}]
    assert m.applied_entries(listed, verdicts) == {}


def test_a_swap_group_with_every_member_applied_stays() -> None:
    a, b = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {a: _rename("Xavier", "Yara"), b: _rename("Yara", "Xavier")}
    verdicts = _verdicts(
        {a: ("CORRECT", "self_intro", "Yara"), b: ("CORRECT", "addressed", "Xavier")}
    )
    assert m.applied_entries(listed, verdicts) == listed


def test_the_m0047_split_person_swap_applies_though_its_unnaming_is_correct() -> None:
    off, on = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {off: _unname("Pat Quill"), on: _name("Pat Quill")}
    verdicts = _verdicts(
        {
            off: ("CORRECT", "self_intro", "Pat Quill"),
            on: ("CORRECT", "self_intro", "Pat Quill"),
        }
    )
    assert m.moves_a_name_within_one_person({off, on}, listed, verdicts)
    assert m.applied_entries(listed, verdicts) == listed


def test_a_split_person_swap_with_a_wrong_person_verdict_is_not_moved() -> None:
    off, on = (EP, "SPEAKER_00"), (EP, "SPEAKER_01")
    listed = {off: _unname("Pat Quill"), on: _name("Pat Quill")}
    verdicts = _verdicts(
        {
            off: ("CORRECT", "self_intro", "Pat Quill"),
            on: ("WRONG_PERSON", "another_person", "Pat Quill"),
        }
    )
    assert not m.moves_a_name_within_one_person({off, on}, listed, verdicts)
    assert m.applied_entries(listed, verdicts) == {}


# --- rewrite_prefix -----------------------------------------------------------------------


def test_rewrite_prefix_at_the_start() -> None:
    assert m.rewrite_prefix("Old: hi there", "Old", "Newer") == ("Newer: hi there", (0, 4, 2))


def test_rewrite_prefix_after_a_newline() -> None:
    got = m.rewrite_prefix("tail\nOld: hi there", "Old", "Newer")
    assert got == ("tail\nNewer: hi there", (4, 5, 2))


def test_rewrite_prefix_to_a_shorter_name_has_a_negative_delta() -> None:
    assert m.rewrite_prefix("\nAlice Old: hi", "Alice Old", "Bob") == ("\nBob: hi", (0, 11, -6))


def test_rewrite_prefix_with_two_prefixes_is_refused() -> None:
    with pytest.raises(RowsRefused, match="2 turn prefixes"):
        m.rewrite_prefix("Old: a\nOld: b", "Old", "New")


def test_rewrite_prefix_with_no_prefix_returns_none() -> None:
    assert m.rewrite_prefix("hello Old: mid line", "Old", "New") == ("hello Old: mid line", None)
    assert m.rewrite_prefix("Older: hi", "Old", "New") == ("Older: hi", None)


def test_rewrite_prefix_to_the_same_name_returns_none() -> None:
    assert m.rewrite_prefix("Old: hi", "Old", "Old") == ("Old: hi", None)


# --- shifted ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("offset", "expected"), [(0, 0), (4, 4), (5, 7), (9, 11)], ids=["a", "before", "at", "after"]
)
def test_shifted_by_a_prefix_at_the_segment_start(offset: int, expected: int) -> None:
    assert m.shifted({3: (0, 5, 2)}, 3, offset) == expected


@pytest.mark.parametrize(("offset", "expected"), [(8, 8), (9, 11), (12, 14)])
def test_shifted_by_a_prefix_inside_the_segment(offset: int, expected: int) -> None:
    assert m.shifted({1: (4, 5, 2)}, 1, offset) == expected


def test_shifted_leaves_a_segment_that_was_not_rewritten() -> None:
    assert m.shifted({1: (0, 5, 2)}, 2, 50) == 50


# --- route_and_tag ------------------------------------------------------------------------


def test_tier_zero_is_dropped() -> None:
    tag, salience = m.route_and_tag(0, True, True)
    assert tag == "drop"
    assert salience == pytest.approx(0.3)


def test_a_null_surfaceable_reads_as_shown_and_routes_surface() -> None:
    tag, salience = m.route_and_tag(2, True, None)
    assert tag == "surface"
    assert salience == pytest.approx(0.7667)


def test_a_hidden_tier_two_routes_connect() -> None:
    tag, salience = m.route_and_tag(2, True, False)
    assert tag == "connect"
    assert salience == pytest.approx(0.6667)


def test_a_low_tier_shown_quote_routes_connect() -> None:
    tag, salience = m.route_and_tag(1, False, True)
    assert tag == "connect"
    assert salience == pytest.approx(0.3333)


def test_salience_is_capped_at_one() -> None:
    tag, salience = m.route_and_tag(3, True, True)
    assert (tag, salience) == ("surface", 1.0)


# --- diagnostics_after --------------------------------------------------------------------


def _diag() -> Dict[str, object]:
    return {
        "keep": 1,
        "voices": [
            {
                "voice": "SPEAKER_00",
                "resolved_name": "Alice Old",
                "named": True,
                "role": "host",
                "source": "detector",
            },
            {
                "voice": "SPEAKER_01",
                "resolved_name": "Carol Wrong",
                "named": True,
                "role": "guest",
                "source": "detector",
            },
            {
                "voice": "SPEAKER_02",
                "resolved_name": "Dave Keep",
                "named": True,
                "role": "guest",
                "source": "detector",
            },
        ],
    }


def test_diagnostics_name_a_voice_and_mark_a_renamed_source() -> None:
    body = _diag()
    out = m.diagnostics_after(body, {"SPEAKER_00": "Bob New"}, {"SPEAKER_00": "host"})
    assert out["voices"][0] == {  # type: ignore[index]
        "voice": "SPEAKER_00",
        "resolved_name": "Bob New",
        "named": True,
        "role": "host",
        "source": "roster",
    }
    assert out["keep"] == 1
    assert body == _diag()


def test_diagnostics_keep_the_source_when_the_name_differs_only_by_case() -> None:
    body = _diag()
    out = m.diagnostics_after(body, {"SPEAKER_00": "ALICE OLD"}, {"SPEAKER_00": "host"})
    voice = out["voices"][0]  # type: ignore[index]
    assert voice["resolved_name"] == "ALICE OLD"
    assert voice["source"] == "detector"


def test_diagnostics_unname_a_voice_to_its_id_and_keep_its_role() -> None:
    out = m.diagnostics_after(_diag(), {"SPEAKER_01": None}, {})
    assert out["voices"][1] == {  # type: ignore[index]
        "voice": "SPEAKER_01",
        "resolved_name": "SPEAKER_01",
        "named": False,
        "role": "guest",
        "source": "raw",
    }


def test_diagnostics_leave_other_voices_untouched() -> None:
    out = m.diagnostics_after(
        _diag(), {"SPEAKER_00": "Bob New", "SPEAKER_01": None}, {"SPEAKER_00": "host"}
    )
    assert out["voices"][2] == _diag()["voices"][2]  # type: ignore[index]


# --- roster_after -------------------------------------------------------------------------


def _entry(name: str, voices: list[str], **kw: object) -> Dict[str, object]:
    return {"id": "", "name": name, "role": "guest", "placed": True, "voices": voices, **kw}


def test_roster_drops_an_entry_whose_voices_are_all_unnamed() -> None:
    roster = [_entry("Carol Wrong", ["SPEAKER_01"]), _entry("Dave Keep", ["SPEAKER_02"])]
    assert m.roster_after(roster, {"SPEAKER_01": None}, {}) == [roster[1]]


def test_roster_removes_an_unnamed_voice_from_a_shared_entry() -> None:
    roster = [_entry("Carol Wrong", ["SPEAKER_01", "SPEAKER_03"])]
    out = m.roster_after(roster, {"SPEAKER_01": None}, {})
    assert out == [_entry("Carol Wrong", ["SPEAKER_03"])]


def test_roster_renames_the_entry_of_a_voice_that_has_it_alone() -> None:
    roster = [_entry("Alice Old", ["SPEAKER_00"], role="host", source="detector")]
    out = m.roster_after(roster, {"SPEAKER_00": "Bob New"}, {"SPEAKER_00": "host"})
    assert out == [_entry("Bob New", ["SPEAKER_00"], role="host", source="roster")]


def test_roster_moves_a_renamed_voice_off_a_shared_entry_onto_an_unplaced_one() -> None:
    roster = [
        _entry("Old Pat", ["SPEAKER_00", "SPEAKER_01"], role="host", source="detector"),
        {"id": "", "name": "New Pat", "role": "guest", "placed": False, "voices": []},
    ]
    out = m.roster_after(roster, {"SPEAKER_00": "New Pat"}, {"SPEAKER_00": "host"})
    assert out == [
        _entry("Old Pat", ["SPEAKER_01"], role="host", source="detector"),
        {
            "id": "",
            "name": "New Pat",
            "role": "host",
            "placed": True,
            "voices": ["SPEAKER_00"],
            "source": "roster",
        },
    ]


def test_roster_gives_a_renamed_voice_a_new_entry_when_no_unplaced_one_exists() -> None:
    roster = [_entry("Old Pat", ["SPEAKER_00", "SPEAKER_01"], role="host", source="detector")]
    out = m.roster_after(roster, {"SPEAKER_00": "New Pat"}, {"SPEAKER_00": "host"})
    assert out == [
        _entry("Old Pat", ["SPEAKER_01"], role="host", source="detector"),
        {
            "id": "",
            "name": "New Pat",
            "role": "host",
            "placed": True,
            "voices": ["SPEAKER_00"],
            "source": "roster",
        },
    ]


def test_roster_of_an_older_format_gets_a_name_entry_without_voices() -> None:
    roster: list[object] = [{"id": "", "name": "Dave Keep", "role": "guest"}]
    out = m.roster_after(roster, {"SPEAKER_00": "New Pat"}, {"SPEAKER_00": "host"})
    assert out == [
        {"id": "", "name": "Dave Keep", "role": "guest"},
        {"id": "", "name": "New Pat", "role": "host"},
    ]


def test_roster_of_an_older_format_reuses_the_name_entry_it_has() -> None:
    roster: list[object] = [{"id": "", "name": "new pat", "role": "guest"}]
    out = m.roster_after(roster, {"SPEAKER_00": "New Pat"}, {"SPEAKER_00": "host"})
    assert out == [{"id": "", "name": "New Pat", "role": "host"}]


def test_roster_does_not_mutate_its_input() -> None:
    roster = [_entry("Alice Old", ["SPEAKER_00"], role="host")]
    before = [dict(e) for e in roster]
    m.roster_after(roster, {"SPEAKER_00": "Bob New"}, {"SPEAKER_00": "host"})
    assert roster == before


def test_body_sha256_is_the_hash_of_the_joined_text() -> None:
    import hashlib

    assert m.body_sha256(["ab", "c"]) == hashlib.sha256(b"abc").hexdigest()


# --- the shipped list ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def shipped() -> Dict[Key, Entry]:
    loaded: Dict[Key, Entry] = m.load_list()
    return loaded


def test_the_shipped_list_has_610_entries(shipped: Dict[Key, Entry]) -> None:
    assert len(shipped) == 610


def test_review_names_names_a_rename_by_its_new_name_and_an_unnaming_by_its_old() -> None:
    listed = {
        (EP, "SPEAKER_00"): _rename("Old A", "New A"),
        (EP, "SPEAKER_01"): _unname("Old B"),
        (EP, "SPEAKER_02"): _name("New C"),
    }
    assert m.review_names(listed) == {
        (EP, "SPEAKER_00"): "New A",
        (EP, "SPEAKER_01"): "Old B",
        (EP, "SPEAKER_02"): "New C",
    }


def test_the_shipped_verdicts_load_against_the_shipped_list_and_all_610_apply(
    shipped: Dict[Key, Entry],
) -> None:
    verdicts: Optional[rv.Verdicts] = rv.load(
        m.MIGRATION_ID, m.review_names(shipped), m.VERDICTS_DIR, listed=shipped, require_basis=True
    )
    assert verdicts is not None
    assert len(m.applied_entries(shipped, verdicts)) == 610
