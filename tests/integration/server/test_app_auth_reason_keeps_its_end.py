"""The OAuth failure reasons keep the words after a long endpoint path (audit D24): the exchange
event's reason and the account deletion's Apple revoke reason, each capped at 300 characters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.server import app_account_deletion
from podcast_scraper.server.app_oauth import OAuthError
from podcast_scraper.server.routes import app_auth

pytestmark = [pytest.mark.integration]

ENDPOINT = "https://appleid.apple.com/" + "/".join(f"step-{i:02d}" for i in range(40))
TAIL = "answered 401: invalid_client"


def test_a_failed_exchange_event_keeps_why_it_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.integration.server.test_app_auth import _app, _login_state, _StubProvider

    class _Failing(_StubProvider):
        def exchange_code(self, *, code: str, redirect_uri: str) -> Any:
            raise OAuthError(f"token endpoint {ENDPOINT} {TAIL}")

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(app_auth, "_oauth_event", lambda kind, **f: events.append(f))
    app = _app(tmp_path)
    app.state.oauth_provider = _Failing()
    client = TestClient(app)
    state = _login_state(client)
    resp = client.get(
        "/api/app/auth/callback", params={"code": "x", "state": state}, follow_redirects=False
    )
    assert resp.status_code == 502
    (failed,) = [e for e in events if e.get("outcome") == "exchange_failed"]
    assert len(failed["reason"]) <= 300
    assert failed["reason"].endswith(TAIL)


def test_a_failed_apple_revoke_keeps_why_it_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Apple:
        def revoke(self, token: str) -> None:
            raise OAuthError(f"revoke endpoint {ENDPOINT} {TAIL}")

    monkeypatch.setattr(app_auth, "_data_dir", lambda request: tmp_path)
    monkeypatch.setattr(app_auth, "_providers", lambda request: {"apple": _Apple()})
    monkeypatch.setattr(app_account_deletion, "apple_refresh_token", lambda d, u: "rt")
    monkeypatch.setattr(
        app_account_deletion,
        "delete_account",
        lambda d, u: app_account_deletion.DeletionReport(
            outbox_envelopes=0, throttle_markers=0, user_dir=False
        ),
    )
    user = SimpleNamespace(provider="apple", user_id="u1")
    out = app_auth.delete_user_account(SimpleNamespace(), user)  # type: ignore[arg-type]
    reason = out["apple_reason"]
    assert out["apple_revoked"] is False
    assert isinstance(reason, str)
    assert len(reason) <= 300
    assert reason.endswith(TAIL)
