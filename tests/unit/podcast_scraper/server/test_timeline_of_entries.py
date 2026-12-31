"""A reel clip's timeline (segments, ad spans, turn starts) was built through
``to_contract_segments``: a pydantic segment per entry, then a second pass for the segments and a
third for the turns. That was 1.14 s of a cold reel-topics build, 0.45 s of it the speaker hook
(py-spy, 2026-12-25). It is read from the entries in one pass now, with the same hook called per
entry, and is what the contract path gave: the same entries dropped, the same order, the same
milliseconds, the same speaker changes, and the same refusal of a negative time."""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import pytest

from podcast_scraper import read_hooks
from podcast_scraper.server import app_episode_search as search
from podcast_scraper.server.segments_view import (
    KIND_HOST,
    KIND_PERSON,
    KIND_UNIDENTIFIED,
    to_contract_segments,
)

pytestmark = [pytest.mark.unit]

Hook = Callable[[dict[str, Any]], Tuple[Optional[str], Optional[str]]]

ENTRIES: list[Any] = [
    {
        "start": 9.0,
        "end": 10.0,
        "text": "a later host line",
        "speaker_label": "Host",
        "position": 9,
    },
    "not an entry",
    {"start": 1.0, "end": 2.0, "text": "Ada opens", "speaker_label": "Ada"},
    {"start": 2.0, "end": 3.0, "text": "Ada again", "speaker_label": "Ada"},
    {"start": 3.0, "end": 4.0, "text": "a raw voice", "speaker_label": "SPEAKER_01"},
    {"start": 4.0, "end": 5.0, "text": "another raw voice", "speaker_label": "SPEAKER_02"},
    {"start": 5.0, "end": 6.0, "text": "the first raw voice back", "speaker_label": "SPEAKER_01"},
    {"start": 6.0, "end": 7.0, "text": "nobody", "speaker_label": ""},
    {"start": 7.0, "end": 8.0, "text": "sponsor", "voice_type": "commercial"},
    {"start": 7.5, "end": 8.5, "text": "same voice as before nobody"},
    {"end": 3.0, "text": "no start"},
    {"start": "2.5", "end": "3.25", "text": "numbers as text", "speaker_label": "Ada"},
    {"start": float("nan"), "end": 4.0, "text": "nan"},
    {"start": 4.0, "end": float("inf"), "text": "inf"},
    {"start": 4.0, "end": 4.5, "text": None},
    {"start": 1.0, "end": 1.5, "text": "same start, after Ada", "speaker_label": "Bo"},
    {"start": 1.9485, "end": 2.0005, "text": "rounding half up", "speaker_label": "Bo"},
    {"start": None, "end": 1.0, "text": "none"},
    {"start": 0, "end": 0, "text": "", "speaker_label": "Bo"},
]


def _identity(raw: dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    label = raw.get("speaker_label")
    return (KIND_PERSON, label) if isinstance(label, str) and label else (None, None)


def _mapped(raw: dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Not the identity: raw labels are unidentified voices numbered by first appearance, a host
    label is renamed, an empty one is unidentified too."""
    label = raw.get("speaker_label")
    if raw.get("voice_type") == "commercial":
        return "advertisement", "Advertisement"
    if not isinstance(label, str) or not label or label.startswith("SPEAKER_"):
        return KIND_UNIDENTIFIED, None
    if label == "Host":
        return KIND_HOST, "Host"
    return KIND_PERSON, label.upper()


HOOKS: dict[str, Optional[Hook]] = {"none": None, "identity": _identity, "mapped": _mapped}


def _install(monkeypatch: pytest.MonkeyPatch, hook: Optional[Hook]) -> list[str]:
    """``hook`` as the speaker stage's owner, found through the dispatch; the fields asked of it."""
    owner = read_hooks._owner
    asked: list[str] = []

    def installed(field: str) -> Any:
        asked.append(field)
        return hook if field == "segment_speaker" else owner(field)

    monkeypatch.setattr(read_hooks, "_owner", installed)
    return asked


def _before(raw: Any) -> search.Timeline:
    contract = to_contract_segments(raw)
    return search._segments_from(contract), [], search._turn_starts_from(contract)


def _after(raw: Any) -> search.Timeline:
    segments, turns = search._timeline_of_entries(raw)
    return segments, [], turns


CASES = [ENTRIES, [], None, {"segments": ENTRIES}, "x", [{"start": 2, "end": 1, "text": "ends"}]]


@pytest.mark.parametrize("hook", sorted(HOOKS))
@pytest.mark.parametrize("raw", CASES)
def test_the_timeline_from_entries_is_the_contract_timeline(
    monkeypatch: pytest.MonkeyPatch, hook: str, raw: Any
) -> None:
    _install(monkeypatch, HOOKS[hook])
    assert _after(raw) == _before(raw)


def test_the_mapped_hook_makes_turns_the_raw_labels_would_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The case is not vacuous: under the mapped hook the turn starts differ from the identity's
    (an empty label and an unlabelled voice are one unidentified voice there, and two raw labels
    are two), so a path that skipped the hook would fail the equivalence above."""
    _install(monkeypatch, _identity)
    identity = _before(ENTRIES)[2]
    _install(monkeypatch, _mapped)
    mapped = _before(ENTRIES)[2]
    assert identity != mapped


def test_a_negative_time_is_refused_as_the_contract_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _identity)
    raw = [{"start": 1.0, "end": 2.0, "text": "ok"}, {"start": -1.0, "end": 0.5, "text": "bad"}]
    with pytest.raises(Exception) as before:
        _before(raw)
    with pytest.raises(Exception) as after:
        _after(raw)
    assert type(after.value) is type(before.value)


def test_the_rows_timeline_is_unchanged_with_its_ad_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_timeline_of_rows`` end to end: segments, ad spans (from the ad-free cut and the
    commercial voice) and turns, against the contract path it took."""
    _install(monkeypatch, _mapped)
    entries = [e for e in ENTRIES if isinstance(e, dict)]  # rows hold dicts only
    adfree = [e for e in entries if e.get("start") not in (7.0, 7.5)]
    for read in (
        search._RowsTimeline(entries, False, adfree),
        search._RowsTimeline(entries, False, None),
        search._RowsTimeline(adfree, True, adfree),
        search._RowsTimeline(None, True, None),
    ):
        got = search._timeline_of_rows(read)
        if read.entries is None:
            assert got == (None, [], frozenset())
            continue
        contract = to_contract_segments(read.entries)
        ads = [] if read.adfree_only else search.ad_spans_from_segments(read.entries, read.adfree)
        assert got == (search._segments_from(contract), ads, search._turn_starts_from(contract))
        if not read.adfree_only:
            assert got[1], "these entries have ad spans; the case would be vacuous without them"


@pytest.mark.parametrize("read", [to_contract_segments, search._timeline_of_entries])
def test_the_speaker_owner_is_resolved_once_a_call_not_once_a_segment(
    monkeypatch: pytest.MonkeyPatch, read: Callable[[Any], Any]
) -> None:
    """Resolved per entry, the dispatch (two imports and the extensions, read_hooks._all) was 64%
    of the speaker mapping: 17.8 ms against 6.5 ms over the fixtures' 6,402 segments
    (player-api sha-f35390f, 2026-12-27, batch 5 item 4)."""
    asked = _install(monkeypatch, _mapped)
    read(ENTRIES)
    assert asked.count("segment_speaker") == 1
