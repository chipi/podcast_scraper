"""CADR-003 decision 5: public rewrites the topic ids in ``user_preferences`` through 0066's
old-to-new map (``db.preference_rekey``), with a dry run and an undo from the receipts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db import preference_rekey
from podcast_scraper.server import app_user_preferences
from tests._database import register_user

MAP = {"topic:ai-in-education": "topic:ai-education", "topic:old-trails": "topic:trails"}


def _prefs() -> dict[str, Any]:
    return {
        "theme": "dark",
        "ui.recentSubjects": [
            {"kind": "topic", "id": "topic:ai-education", "label": "AI education"},
            {"kind": "person", "id": "person:ann", "label": "Ann"},
            {"kind": "topic", "id": "topic:ai-in-education", "label": "AI in education"},
            {"kind": "topic", "id": "topic:old-trails"},
        ],
        "ui.recentHandoffs": [
            {"trail": "digest", "target": "topic:old-trails", "label": "Trails", "ts": 2},
            {"trail": "digest", "target": "topic:trails", "ts": 1},
            {"trail": "search", "target": "feeds/a/metadata/x.metadata.json"},
        ],
        "lp.recent.viewed": [
            {"kind": "episode", "id": "topic:old-trails", "label": "an episode id, never mapped"},
            {"kind": "topic", "id": "topic:old-trails", "label": "Trails"},
            {"kind": "topic", "id": "topic:trails", "label": "Trails, newer"},
        ],
    }


def test_each_topic_id_is_mapped_and_a_later_repeat_dropped_keeping_the_first_and_its_label() -> (
    None
):
    after = preference_rekey.rekey_payload(_prefs(), MAP)
    assert after is not None
    assert after["theme"] == "dark"
    assert after["ui.recentSubjects"] == [
        {"kind": "topic", "id": "topic:ai-education", "label": "AI education"},
        {"kind": "person", "id": "person:ann", "label": "Ann"},
        {"kind": "topic", "id": "topic:trails"},
    ]
    assert after["ui.recentHandoffs"] == [
        {"trail": "digest", "target": "topic:trails", "label": "Trails", "ts": 2},
        {"trail": "search", "target": "feeds/a/metadata/x.metadata.json"},
    ]
    assert after["lp.recent.viewed"] == [
        {"kind": "episode", "id": "topic:old-trails", "label": "an episode id, never mapped"},
        {"kind": "topic", "id": "topic:trails", "label": "Trails"},
    ]


def test_a_payload_with_no_mapped_id_is_left_alone_even_with_repeats() -> None:
    payload = {
        "ui.recentSubjects": [
            {"kind": "topic", "id": "topic:trails"},
            {"kind": "topic", "id": "topic:trails"},
        ],
        "lp.recent.viewed": "not a list",
        "ui.recentHandoffs": [None, "x"],
    }
    assert preference_rekey.rekey_payload(payload, MAP) is None


def test_the_rewrite_is_idempotent() -> None:
    once = preference_rekey.rekey_payload(_prefs(), MAP)
    assert once is not None
    assert preference_rekey.rekey_payload(once, MAP) is None


def test_the_map_file_is_read_as_a_plain_one_to_one_map(tmp_path: Path) -> None:
    path = tmp_path / "0066_topic_ids_one_per_label.topic_map.json"
    path.write_text(json.dumps(MAP), encoding="utf-8")
    assert preference_rekey.read_topic_map(path) == MAP
    path.write_text(json.dumps({"topic:a": 3}), encoding="utf-8")
    with pytest.raises(ValueError):
        preference_rekey.read_topic_map(path)


@pytest.fixture
def _accounts() -> None:
    for uid in ("alice", "bob", "carol"):
        register_user(uid)


def _store(uid: str, payload: dict[str, Any]) -> None:
    app_user_preferences.replace_preferences(Path("."), uid, payload)


def _get(uid: str) -> dict[str, Any]:
    return app_user_preferences.get_preferences(Path("."), uid)


def test_a_dry_run_reports_the_changes_and_writes_nothing(_accounts: None) -> None:
    _store("alice", _prefs())
    _store("bob", {"theme": "light"})
    from podcast_scraper.db import rw_engine

    with rw_engine().begin() as conn:
        changes = preference_rekey.plan(conn, MAP)
    assert [c.user_id for c in changes] == ["alice"]
    assert changes[0].before == _prefs()
    assert _get("alice") == _prefs()


def test_apply_writes_each_change_with_a_receipt_and_undo_restores_it(
    _accounts: None, tmp_path: Path
) -> None:
    _store("alice", _prefs())
    _store("bob", {"theme": "light"})
    receipts = tmp_path / "receipts.json"
    changed = preference_rekey.apply(MAP, receipts)
    assert changed == 1
    assert _get("alice") == preference_rekey.rekey_payload(_prefs(), MAP)
    assert _get("bob") == {"theme": "light"}
    assert [r["user_id"] for r in json.loads(receipts.read_text(encoding="utf-8"))] == ["alice"]

    restored, refused = preference_rekey.undo(receipts)
    assert (restored, refused) == (["alice"], [])
    assert _get("alice") == _prefs()


def test_undo_refuses_a_payload_changed_since_the_rewrite(_accounts: None, tmp_path: Path) -> None:
    """Restoring over a later write would lose it: that user's row is refused and reported."""
    _store("alice", _prefs())
    _store("carol", _prefs())
    receipts = tmp_path / "receipts.json"
    assert preference_rekey.apply(MAP, receipts) == 2
    _store("carol", {"theme": "changed since"})

    restored, refused = preference_rekey.undo(receipts)
    assert (restored, refused) == (["alice"], ["carol"])
    assert _get("carol") == {"theme": "changed since"}


def _script() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[4] / "scripts" / "ops" / "rekey_user_preferences.py"
    spec = importlib.util.spec_from_file_location("rekey_user_preferences", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_ops_script_dry_runs_then_applies_then_undoes(
    _accounts: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store("alice", _prefs())
    map_file, receipts = tmp_path / "map.json", tmp_path / "receipts.json"
    map_file.write_text(json.dumps(MAP), encoding="utf-8")
    script = _script()

    assert script.main(["--map", str(map_file)]) == 0
    out = capsys.readouterr().out
    assert "ui.recentSubjects: 1 user(s) change, 1 repeated" in out
    assert "dry run: 1 user(s) would change; nothing written" in out
    assert _get("alice") == _prefs()

    assert script.main(["--map", str(map_file), "--apply", "--receipts", str(receipts)]) == 0
    assert _get("alice") == preference_rekey.rekey_payload(_prefs(), MAP)
    assert script.main(["--map", str(map_file), "--apply", "--receipts", str(receipts)]) == 2

    assert script.main(["--undo", str(receipts)]) == 0
    assert _get("alice") == _prefs()
