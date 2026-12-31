"""A clip only needs the turn starts inside its own window, so the windowed read (batch 5 row 4)
reads the window's segments and the last voiced one before it, not the whole transcript.
``turn_starts_in_window`` must then give, for every start inside the window, what the whole-list
pass gives (``_timeline_of_entries``, itself pinned to the contract path): over every fixture
transcript, under hooks that show speakers differently, for windows of several sizes at every
entry, in any order when the entries carry their transcript position (rows' entries do), and with
the starts rounded to whole seconds, so equal starts with different voices are common: the whole
list orders those as the transcript does, and so must the window."""

from __future__ import annotations

import bisect
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from podcast_scraper import read_hooks
from podcast_scraper.server import app_episode_search as search
from podcast_scraper.server.segments_view import KIND_HOST, KIND_PERSON, KIND_UNIDENTIFIED

pytestmark = [pytest.mark.unit]

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"
SIZES = (1, 2, 3, 8)

Hook = Callable[[Dict[str, Any]], Tuple[Optional[str], Optional[str]]]


def _identity(raw: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    label = raw.get("speaker_label")
    return (KIND_PERSON, label) if isinstance(label, str) and label else (None, None)


def _mapped(raw: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Raw labels are unidentified voices (numbered by the whole list, compared by voice here), a
    host label is renamed, an empty one is unidentified too."""
    label = raw.get("speaker_label")
    if raw.get("voice_type") == "commercial":
        return "advertisement", "Advertisement"
    if not isinstance(label, str) or not label or label.startswith("SPEAKER_"):
        return KIND_UNIDENTIFIED, None
    if label == "Host":
        return KIND_HOST, "Host"
    return KIND_PERSON, label.upper()


def _sparse(raw: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """One voice is never shown, so the speaker before a window is often not the entry before it."""
    if raw.get("speaker_label") == "SPEAKER_00":
        return None, None
    return _identity(raw)


HOOKS: Dict[str, Hook] = {"identity": _identity, "mapped": _mapped, "sparse": _sparse}


def _transcripts() -> List[Tuple[str, List[Dict[str, Any]]]]:
    out = []
    for path in sorted(FIXTURES.rglob("*.segments.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("segments")
        if isinstance(raw, list):
            out.append((str(path.relative_to(FIXTURES)), raw))
    return out


TRANSCRIPTS = _transcripts()


def _kept(entry: Any) -> bool:
    """What ``_timeline_of_entries`` keeps: a dict with finite numeric times and a text."""
    if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
        return False
    try:
        times = (float(entry["start"]), float(entry["end"]))
    except (KeyError, TypeError, ValueError):
        return False
    return all(t == t and abs(t) != float("inf") for t in times)


def _positioned(raw: List[Any], tied: bool) -> List[Any]:
    """Each entry with its transcript ``position``, as rows' entries carry it; with ``tied``, its
    start rounded to a whole second."""
    out: List[Any] = []
    for i, e in enumerate(raw):
        if _kept(e):
            e = dict(e, position=i)
            if tied:
                e["start"] = float(round(float(e["start"])))
        out.append(e)
    return out


def _windows_agree(raw: List[Any], tied: bool = False) -> Tuple[int, int, int, int]:
    """Every window of every size at every entry; returns (windows, starts inside them, windows
    wrong without the speaker before them, windows wrong when their tied entries are not put in
    transcript order)."""
    raw = _positioned(raw, tied)
    rng = random.Random(len(raw))
    _, whole = search._timeline_of_entries(raw)
    rows = sorted(
        (e for e in raw if _kept(e)),
        key=lambda e: float(e["start"]),
    )
    ms = [search._ms(float(e["start"])) for e in rows]
    windows = starts = by_before = by_order = 0
    for i in range(len(rows)):
        for size in SIZES:
            lo = ms[i]
            hi = ms[i + size] if i + size < len(rows) else ms[-1] + 1
            first, last = bisect.bisect_left(ms, lo), bisect.bisect_left(ms, hi)
            inside = rows[first:last]
            before = next((e for e in reversed(rows[:first]) if search.voiced(e)), None)
            expected = frozenset(s for s in whole if lo <= s < hi)
            assert search.turn_starts_in_window(inside, before) == expected, (lo, hi)
            assert search.turn_starts_in_window(inside[::-1], before) == expected, (lo, hi)
            shuffled = inside[:]
            rng.shuffle(shuffled)
            assert search.turn_starts_in_window(shuffled, before) == expected, (lo, hi)
            windows += 1
            starts += len(expected)
            if search.turn_starts_in_window(inside, None) != expected:
                by_before += 1
            unpositioned = [{k: v for k, v in e.items() if k != "position"} for e in inside]
            if search.turn_starts_in_window(unpositioned[::-1], before) != expected:
                by_order += 1
    return windows, starts, by_before, by_order


def _install(mp: Any, hook: Any) -> None:
    """``hook`` as the speaker stage's owner, found through the dispatch (``read_hooks._owner``)."""
    owner = read_hooks._owner
    mp.setattr(read_hooks, "_owner", lambda f: hook if f == "segment_speaker" else owner(f))


@pytest.mark.parametrize("hook", sorted(HOOKS))
def test_a_windows_turn_starts_are_the_whole_lists(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    _install(monkeypatch, HOOKS[hook])
    assert len(TRANSCRIPTS) >= 100, "the fixture transcripts moved; the case would be thin"
    windows = starts = by_before = 0
    for _name, raw in TRANSCRIPTS:
        w, s, b, _o = _windows_agree(raw)
        windows, starts, by_before = windows + w, starts + s, by_before + b
    assert windows > 10_000
    assert starts > 1_000, "no turn starts: the hook shows no speakers, the case is vacuous"
    assert by_before > 100, "no window needed the speaker before it: that part is untested"


@pytest.mark.parametrize("hook", sorted(HOOKS))
def test_equal_starts_in_a_window_resolve_as_the_transcript_orders_them(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    _install(monkeypatch, HOOKS[hook])
    windows = by_order = 0
    for _name, raw in TRANSCRIPTS:
        w, _s, _b, o = _windows_agree(raw, tied=True)
        windows, by_order = windows + w, by_order + o
    assert windows > 10_000
    assert by_order > 100, "no tie of two voices mattered: the order of ties is untested"


def test_the_reported_tie_is_the_whole_lists() -> None:
    """Eval's case (2026-12-28): B and C start together, Bob then Ann in the transcript."""
    a = {"start": 1.0, "end": 2.0, "text": "a", "speaker_label": "Ann", "position": 0}
    b = {"start": 2.0, "end": 2.5, "text": "b", "speaker_label": "Bob", "position": 1}
    c = {"start": 2.0, "end": 3.0, "text": "c", "speaker_label": "Ann", "position": 2}
    d = {"start": 3.0, "end": 4.0, "text": "d", "speaker_label": "Ann", "position": 3}
    with pytest.MonkeyPatch.context() as mp:
        _install(mp, _identity)
        _, whole = search._timeline_of_entries([a, b, c, d])
        assert whole == frozenset({2000})
        for window in ([b, c, d], [c, b, d], [d, c, b]):
            assert search.turn_starts_in_window(window, a) == whole, window
        bare = [{k: v for k, v in e.items() if k != "position"} for e in (b, c, d)]
        assert search.turn_starts_in_window(bare, a) == whole, "without positions: as passed"
        mixed = [b, bare[1], d]
        assert search.turn_starts_in_window(mixed, a) == whole, "one without: all as passed"


def test_entries_the_whole_list_drops_are_dropped_in_a_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _identity)
    raw: List[Any] = [
        {"start": 1.0, "end": 2.0, "text": "Ada", "speaker_label": "Ada"},
        "not an entry",
        {"start": 2.0, "end": 3.0, "text": None, "speaker_label": "Ada"},
        {"start": float("nan"), "end": 3.0, "text": "nan", "speaker_label": "Bo"},
        {"start": 2.5, "end": float("inf"), "text": "inf", "speaker_label": "Bo"},
        {"end": 3.0, "text": "no start", "speaker_label": "Bo"},
        {"start": "3.0", "end": "3.5", "text": "times as text", "speaker_label": "Bo"},
        {"start": 4.0, "end": 5.0, "text": "", "speaker_label": ""},
        {"start": 5.0, "end": 6.0, "text": "Ada back", "speaker_label": "Ada"},
    ]
    _, whole = search._timeline_of_entries(raw)
    assert whole == frozenset({3000, 5000})
    assert search.turn_starts_in_window(raw[1:], raw[0]) == whole
    assert not search.voiced(raw[2]) and not search.voiced(raw[7]) and search.voiced(raw[6])
    # A speaker before the window that the whole list drops (no text) is no speaker before it:
    # read as Ada, it would make Bo's 3000 a turn start.
    assert search.turn_starts_in_window(raw[6:], raw[2]) == frozenset({5000})
    assert search.turn_starts_in_window(raw[6:], None) == frozenset({5000})


def test_a_negative_time_is_refused_as_the_whole_list_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _identity)
    raw = [
        {"start": 1.0, "end": 2.0, "text": "ok", "speaker_label": "Ada"},
        {"start": -1.0, "end": 0.5, "text": "bad", "speaker_label": "Bo"},
    ]
    with pytest.raises(Exception):
        search._timeline_of_entries(raw)
    with pytest.raises(ValueError):
        search.turn_starts_in_window(raw, None)
