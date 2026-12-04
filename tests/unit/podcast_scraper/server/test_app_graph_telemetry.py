"""Unit tests for graph-analytics telemetry (``app_graph_telemetry``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.server import app_graph_telemetry as tel
from tests._database import register_user


def test_records_and_reads_events(tmp_path: Path) -> None:
    n = tel.record_events(
        tmp_path,
        "u1",
        [
            {"action": "node_tap", "id": "topic:a", "ts": 1},
            {"action": "redraw", "nodes": 42, "edges": 60, "ts": 2},
        ],
    )
    assert n == 2
    events = tel.read_events(tmp_path, "u1")
    assert [e["action"] for e in events] == ["node_tap", "redraw"]
    assert events[1]["nodes"] == 42


def test_skips_events_without_action(tmp_path: Path) -> None:
    n = tel.record_events(
        tmp_path,
        "u1",
        [
            {"action": "node_tap"},
            {"no_action": True},  # dropped
            "not a dict",  # dropped
            {"action": ""},  # empty action dropped
        ],
    )
    assert n == 1
    assert len(tel.read_events(tmp_path, "u1")) == 1


def test_record_empty_is_noop(tmp_path: Path) -> None:
    assert tel.record_events(tmp_path, "u1", []) == 0
    assert tel.read_events(tmp_path, "u1") == []


def test_read_absent_is_empty(tmp_path: Path) -> None:
    assert tel.read_events(tmp_path, "nobody") == []


def test_a_corrupt_log_line_is_skipped_as_the_file_store_did() -> None:
    # The importer reads the old files line by line through this.
    assert [tel.parse_line(x) for x in ("not json", "", '{"x": 1}', '{"action": "a"}')] == [
        None,
        None,
        None,
        {"action": "a"},
    ]


def test_signed_out_events_are_kept_and_are_not_an_account(tmp_path: Path) -> None:
    tel.record_events(tmp_path, tel.ANON, [{"action": "a"}])
    tel.record_events(tmp_path, "u1", [{"action": "b"}])
    assert [e["action"] for e in tel.read_events(tmp_path, tel.ANON)] == ["a"]
    assert [e["action"] for e in tel.read_all_events(tmp_path)] == ["a", "b"]
    assert tel.users_with_events(tmp_path) == 1


def test_aggregate_empty() -> None:
    a = tel.aggregate([])
    assert a["total_events"] == 0
    assert a["by_action"] == {}
    assert a["size"]["samples"] == 0
    assert a["breakage"]["count"] == 0


def test_aggregate_usage_size_breakage() -> None:
    events = [
        {"action": "graph_node_tap", "kind": "topic"},
        {"action": "graph_node_tap", "kind": "topic"},
        {"action": "graph_node_tap", "kind": "person"},
        {"action": "graph_rail_nav", "trail_size": 3},
        {"action": "graph_redraw", "nodes": 10, "edges": 12, "trail_size": 2},
        {"action": "graph_redraw", "nodes": 30, "edges": 40, "trail_size": 5},
        {"action": "graph_broke", "reason": "stuck-timeout"},
        {"action": "graph_broke", "reason": "stuck-timeout"},
        {"no_action": 1},  # ignored (no action)
    ]
    a = tel.aggregate(events)
    assert a["total_events"] == 8
    assert a["by_action"]["graph_node_tap"] == 3
    assert a["node_taps_by_kind"] == {"topic": 2, "person": 1}
    assert a["size"]["samples"] == 2
    assert a["size"]["nodes"]["min"] == 10 and a["size"]["nodes"]["max"] == 30
    assert a["size"]["nodes"]["avg"] == 20.0
    assert a["size"]["edges"]["max"] == 40
    assert a["breakage"]["count"] == 2
    assert a["breakage"]["by_reason"] == {"stuck-timeout": 2}


def test_read_all_events_across_users(tmp_path: Path) -> None:
    tel.record_events(tmp_path, "u1", [{"action": "graph_node_tap"}])
    tel.record_events(tmp_path, "u2", [{"action": "graph_redraw", "nodes": 5}])
    tel.record_events(tmp_path, "anon", [{"action": "graph_broke", "reason": "x"}])
    allev = tel.read_all_events(tmp_path)
    assert len(allev) == 3
    assert set(tel.aggregate(allev)["by_action"]) == {
        "graph_node_tap",
        "graph_redraw",
        "graph_broke",
    }


def test_sessions_summaries_and_timeline() -> None:
    events = [
        {
            "session_id": "s1",
            "action": "graph_node_tap",
            "ts": 10,
            "user_id": "u1",
            "kind": "topic",
        },
        {"session_id": "s1", "action": "graph_redraw", "ts": 11, "user_id": "u1", "nodes": 20},
        {"session_id": "s1", "action": "graph_redraw", "ts": 12, "user_id": "u1", "nodes": 40},
        {"session_id": "s2", "action": "graph_node_tap", "ts": 100, "user_id": "anon"},
    ]
    sess = tel.sessions(events)
    assert [s["session_id"] for s in sess] == ["s2", "s1"]  # most-recent start first
    s1 = next(s for s in sess if s["session_id"] == "s1")
    assert s1["user_id"] == "u1" and s1["count"] == 3
    assert s1["size_min"] == 20 and s1["size_max"] == 40
    assert s1["started"] == 10 and s1["ended"] == 12

    timeline = tel.session_events(events, "s1")
    assert [e["ts"] for e in timeline] == [10, 11, 12]  # ordered
    assert tel.session_events(events, "nope") == []


@pytest.fixture(autouse=True)
def _accounts() -> None:
    """These tests name their users; cross-user work lists accounts from the users table."""
    for uid in ("u1", "u2", "anon"):
        register_user(uid)


def test_a_replayed_events_node_ids_read_as_their_canonicals_and_the_stored_row_is_untouched() -> (
    None
):
    """CADR-003 decision 6: graph_events keep the ids they were written with (history is not
    rewritten); the replay names each node by its canonical, so an id 0066 moved still loads."""
    stored: list[dict[str, Any]] = [
        {"action": "graph_recenter", "target_id": "topic:ai-in-education", "ts": 1},
        {"action": "graph_rail_nav", "to_id": "topic:ai-in-education", "to_kind": "topic"},
        {"action": "graph_node_tap", "id": "topic:ai-in-education", "kind": "topic"},
        {"action": "graph_node_tap", "id": "person:ann", "kind": "person"},
        {"action": "graph_redraw", "nodes": 3, "id": 7},
    ]
    canonical = {"topic:ai-in-education": "topic:ai-education"}
    assert tel.replayed_ids(stored) == {"topic:ai-in-education", "person:ann"}
    got = tel.with_canonical_ids(stored, canonical)
    assert [e.get("target_id") or e.get("to_id") or e.get("id") for e in got] == [
        "topic:ai-education",
        "topic:ai-education",
        "topic:ai-education",
        "person:ann",
        7,
    ]
    assert got[1]["to_kind"] == "topic" and got[0]["ts"] == 1
    assert stored[0]["target_id"] == "topic:ai-in-education"
