"""The discovery ranking config on the operator API (batch 3): who may change it, where it is
stored, and that it is audited.

Studio's Admin ranking panel edits it; it moved from Player's database to the corpus root,
``<corpus>/ranking_config.json`` beside ``overrides.json``, written by the control plane only and
read by Player from its read-only corpus mount. The rules under test:

* the operator guard: an admin session or the operator key; anyone else 403, reads included;
* not mounted without the feeds API (the public planes mount none);
* the stored file is the corpus root's, the one Player reads (``ranking_config.load_ranking_config``);
* every change is audited with WHO and the value before and after;
* a cookie write from a foreign origin is refused (``app_csrf``).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper import ranking_config as rc
from podcast_scraper.server import app_sessions
from podcast_scraper.server.app import create_app
from podcast_scraper.server.app_user_store import create_user

pytestmark = [pytest.mark.integration]

KEY = "op-key-for-tests"
BASE = "/api/ranking-config"
BODY = {
    "signals": [
        {"name": "trend_velocity", "enabled": True, "weight": 2.5, "params": {"cap": 7}},
        {"name": "recency", "enabled": False, "weight": 0.5, "params": {}},
    ]
}


def _app(tmp_path: Path, *, feeds_api: bool = True):
    app = create_app(tmp_path, static_dir=False, enable_feeds_api=feeds_api)
    app.state.operator_api_key = KEY
    app.state.audit_path = tmp_path / "appdata" / "audit.jsonl"
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = tmp_path / "appdata"
    return app


def _as(app, role: str) -> TestClient:
    user = create_user(
        app.state.app_data_dir,
        provider="mock",
        subject=role,
        email=f"{role}@x.io",
        name=role,
        role=role,
    )
    client = TestClient(app)
    cookie = app_sessions.sign(
        {"user_id": user.user_id, "iat": int(time.time())}, app.state.session_secret
    )
    client.cookies.set(app_sessions.SESSION_COOKIE, cookie)
    return client


def _keyed(app) -> TestClient:
    return TestClient(app, headers={"X-Operator-Key": KEY})


def _audit(tmp_path: Path) -> List[Dict[str, Any]]:
    from podcast_scraper.server.app_audit import read_audit

    rows = read_audit(tmp_path / "appdata" / "audit.jsonl")
    return [r for r in rows if r.get("action") == "ranking_config_set"]


@pytest.mark.parametrize("method", ["get", "put"])
def test_only_an_admin_or_the_operator_key_may_use_it(tmp_path: Path, method: str) -> None:
    app = _app(tmp_path)
    kwargs: Dict[str, Any] = {"json": BODY} if method == "put" else {}
    assert getattr(TestClient(app), method)(BASE, **kwargs).status_code == 403
    for role in ("listener", "creator"):
        assert getattr(_as(app, role), method)(BASE, **kwargs).status_code == 403, role
    assert not rc.ranking_config_path(tmp_path).exists(), "a refused write must change nothing"
    assert getattr(_as(app, "admin"), method)(BASE, **kwargs).status_code == 200
    assert getattr(_keyed(app), method)(BASE, **kwargs).status_code == 200


def test_it_is_not_mounted_without_the_feeds_api(tmp_path: Path) -> None:
    assert _keyed(_app(tmp_path, feeds_api=False)).get(BASE).status_code == 404


def test_with_no_file_it_serves_the_defaults(tmp_path: Path) -> None:
    r = _keyed(_app(tmp_path)).get(BASE)
    assert r.status_code == 200
    assert r.json() == rc.ranking_config_to_dict(rc.DEFAULT_RANKING_CONFIG)


def test_what_studio_saves_is_what_player_reads(tmp_path: Path) -> None:
    """The split-brain guard: the control plane writes the corpus root's file, and Player's
    reader (``load_ranking_config`` on the same root) returns exactly what the PUT answered."""
    admin = _as(_app(tmp_path), "admin")
    r = admin.put(BASE, json=BODY)
    assert r.status_code == 200, r.text
    assert (tmp_path / rc.RANKING_CONFIG_BASENAME).is_file()
    assert rc.ranking_config_to_dict(rc.load_ranking_config(tmp_path)) == r.json()
    assert admin.get(BASE).json() == r.json()
    tv = rc.load_ranking_config(tmp_path).get("trend_velocity")
    assert tv is not None and tv.enabled and tv.weight == 2.5 and tv.params == {"cap": 7}


def test_a_change_is_audited_with_who_and_the_value_before_and_after(tmp_path: Path) -> None:
    app = _app(tmp_path)
    _as(app, "admin").put(BASE, json=BODY)
    (row,) = _audit(tmp_path)
    assert row["via"] == "admin_session" and row["by"]
    assert row["before"] == rc.ranking_config_to_dict(rc.DEFAULT_RANKING_CONFIG)
    assert row["after"] == rc.ranking_config_to_dict(rc.load_ranking_config(tmp_path))


def test_a_refused_write_is_not_audited(tmp_path: Path) -> None:
    _as(_app(tmp_path), "creator").put(BASE, json=BODY)
    assert _audit(tmp_path) == []


def test_a_body_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    r = _keyed(_app(tmp_path)).put(BASE, json=["not", "an", "object"])
    assert r.status_code == 422
    assert not rc.ranking_config_path(tmp_path).exists()


def test_a_cookie_write_from_a_foreign_origin_is_refused(tmp_path: Path) -> None:
    r = _as(_app(tmp_path), "admin").put(
        BASE, json=BODY, headers={"Origin": "https://evil.example"}
    )
    assert r.status_code == 403
    assert not rc.ranking_config_path(tmp_path).exists()
