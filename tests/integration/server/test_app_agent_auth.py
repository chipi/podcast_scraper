"""An agent's bearer token through ``get_current_user`` (RFC-143 §4.1): the verifier's grant
signs the user in, and a write passes only where the app's rule allows it and the grant's scope
covers it, with one audit line per allowed write."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Optional

import pytest

pytest.importorskip("fastapi")

from fastapi import Depends, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server import app_sessions  # noqa: E402
from podcast_scraper.server.agent_auth import (  # noqa: E402
    AgentGrant,
    READ_SCOPE,
    WRITE_SCOPE,
)
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.app_access import AccessPolicy  # noqa: E402
from podcast_scraper.server.app_audit import read_audit  # noqa: E402
from podcast_scraper.server.app_user_store import (  # noqa: E402
    get_or_create_user,
    set_disabled,
    set_mcp_access,
    set_role,
    User,
)
from podcast_scraper.server.routes.app_auth import (  # noqa: E402
    get_admin_user,
    get_current_user,
    get_optional_user,
    require_viewer_access,
)

pytestmark = [pytest.mark.integration]

SECRET = "test-secret"
READ_TOKEN, WRITE_TOKEN = "agent-read", "agent-write"
EXPIRED_TOKEN, NO_EXPIRY_TOKEN = "agent-expired", "agent-forever"
ALLOWED = ("POST", "/t/items/{item_id}")
ADMIN_WRITE = ("POST", "/t/admin")


def _grant(user_id: str, scope: frozenset[str], expires_at: Optional[int]) -> AgentGrant:
    return AgentGrant(
        user_id=user_id,
        kind="pat",
        credential_id="tok-1",
        scope=scope,
        expires_at=expires_at,
        audience=None,
    )


class _Verifier:
    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        self.calls: List[str] = []

    def __call__(self, bearer: str) -> Optional[AgentGrant]:
        self.calls.append(bearer)
        soon = int(time.time()) + 3600
        return {
            READ_TOKEN: _grant(self.user_id, frozenset({READ_SCOPE}), soon),
            WRITE_TOKEN: _grant(self.user_id, frozenset({READ_SCOPE, WRITE_SCOPE}), soon),
            EXPIRED_TOKEN: _grant(self.user_id, frozenset({READ_SCOPE, WRITE_SCOPE}), 1),
            NO_EXPIRY_TOKEN: _grant(self.user_id, frozenset({READ_SCOPE, WRITE_SCOPE}), None),
        }.get(bearer)


def _rule(method: str, path: str) -> Optional[str]:
    if (method, path) in (ALLOWED, ADMIN_WRITE, ("PUT", "/t/admin")):
        return "allow"
    if path == "/t/denied":
        return "deny"
    return None


@pytest.fixture
def app(tmp_path: Path) -> Any:
    app = create_app(tmp_path, static_dir=False)
    app.state.session_secret = SECRET
    app.state.app_data_dir = tmp_path / "appdata"
    app.state.audit_path = tmp_path / "appdata" / "audit.jsonl"
    app.state.oauth_provider = None
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    user = get_or_create_user(
        app.state.app_data_dir, provider="stub", subject="s", email="u@x.com", name="U"
    )
    app.state.test_user = user
    app.state.agent_bearer_verifier = _Verifier(user.user_id)
    app.state.agent_write_rules = _rule

    def whoami(request: Request, user: User = Depends(get_current_user)) -> dict[str, Any]:
        grant = getattr(request.state, "agent_principal", None)
        return {"user_id": user.user_id, "agent": grant.credential_id if grant else None}

    def maybe(user: Optional[User] = Depends(get_optional_user)) -> dict[str, Any]:
        return {"user_id": user.user_id if user else None}

    def admin(request: Request) -> dict[str, Any]:
        # A handler that authenticates in its body, as get_admin_user's callers do.
        return {"user_id": get_admin_user(request).user_id}

    def both(request: Request, user: User = Depends(get_current_user)) -> dict[str, Any]:
        # Reached by Depends and again in the body: one write, so one verification and audit.
        return {"user_id": get_admin_user(request).user_id}

    def viewer(user: User = Depends(require_viewer_access)) -> dict[str, Any]:
        return {"user_id": user.user_id}

    app.add_api_route("/t/read", whoami, methods=["GET"])
    app.add_api_route("/t/items/{item_id}", whoami, methods=["POST", "DELETE"])
    app.add_api_route("/t/denied", whoami, methods=["POST"])
    app.add_api_route("/t/unlisted", whoami, methods=["POST"])
    app.add_api_route("/t/optional", maybe, methods=["POST"])
    app.add_api_route("/t/admin", admin, methods=["POST"])
    app.add_api_route("/t/admin", both, methods=["PUT"])
    app.add_api_route("/t/operator", viewer, methods=["GET", "POST"])
    return app


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _agent_writes(app: Any) -> List[dict[str, Any]]:
    return [r for r in read_audit(app.state.audit_path) if r.get("event") == "agent_write"]


def test_a_read_token_signs_its_user_in_to_a_read(app: Any) -> None:
    resp = TestClient(app).get("/t/read", headers=_bearer(READ_TOKEN))
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"user_id": app.state.test_user.user_id, "agent": "tok-1"}


def test_a_session_still_signs_in_first_and_the_verifier_is_not_asked(app: Any) -> None:
    token = app_sessions.sign(
        {"user_id": app.state.test_user.user_id, "iat": int(time.time())}, SECRET
    )
    resp = TestClient(app).post("/t/unlisted", headers=_bearer(token))
    assert resp.status_code == 200, resp.text
    assert resp.json()["agent"] is None
    assert app.state.agent_bearer_verifier.calls == []


@pytest.mark.parametrize("token", ["not-a-token", EXPIRED_TOKEN], ids=["unknown", "expired"])
def test_a_token_the_verifier_does_not_grant_or_that_expired_is_401(app: Any, token: str) -> None:
    assert TestClient(app).get("/t/read", headers=_bearer(token)).status_code == 401


def test_a_token_with_no_expiry_signs_in(app: Any) -> None:
    assert TestClient(app).get("/t/read", headers=_bearer(NO_EXPIRY_TOKEN)).status_code == 200


def test_no_verifier_registered_leaves_a_bearer_401(app: Any) -> None:
    del app.state.agent_bearer_verifier
    assert TestClient(app).get("/t/read", headers=_bearer(WRITE_TOKEN)).status_code == 401


@pytest.mark.parametrize("change", ["disabled", "mcp_access_off"])
def test_a_disabled_user_or_one_without_mcp_access_is_401(app: Any, change: str) -> None:
    data_dir, user_id = app.state.app_data_dir, app.state.test_user.user_id
    if change == "disabled":
        set_disabled(data_dir, user_id, True)
    else:
        set_mcp_access(data_dir, user_id, False)
    assert TestClient(app).get("/t/read", headers=_bearer(WRITE_TOKEN)).status_code == 401


def test_an_allowed_write_with_the_write_scope_passes_and_is_audited_once(app: Any) -> None:
    resp = TestClient(app).post("/t/items/ep-1", headers=_bearer(WRITE_TOKEN))
    assert resp.status_code == 200, resp.text
    (record,) = _agent_writes(app)
    assert {k: v for k, v in record.items() if k != "ts"} == {
        "event": "agent_write",
        "user_id": app.state.test_user.user_id,
        "kind": "pat",
        "credential_id": "tok-1",
        "method": "POST",
        "route": "/t/items/{item_id}",
        "path": "/t/items/ep-1",
    }


def test_an_allowed_write_without_the_write_scope_is_refused(app: Any) -> None:
    resp = TestClient(app).post("/t/items/ep-1", headers=_bearer(READ_TOKEN))
    assert (resp.status_code, resp.json()) == (403, {"detail": "write_scope_required"})
    assert _agent_writes(app) == []


@pytest.mark.parametrize(
    "method, path",
    [("POST", "/t/denied"), ("POST", "/t/unlisted"), ("DELETE", "/t/items/ep-1")],
    ids=["denied", "no-row", "other-method-same-template"],
)
def test_a_write_the_rule_does_not_allow_is_refused(app: Any, method: str, path: str) -> None:
    resp = TestClient(app).request(method, path, headers=_bearer(WRITE_TOKEN))
    assert (resp.status_code, resp.json()) == (403, {"detail": "agent_write_refused"})
    assert _agent_writes(app) == []


def test_no_rule_table_refuses_every_agent_write_and_keeps_reads(app: Any) -> None:
    del app.state.agent_write_rules
    client = TestClient(app)
    refused = client.post("/t/items/ep-1", headers=_bearer(WRITE_TOKEN))
    assert (refused.status_code, refused.json()) == (403, {"detail": "agent_write_refused"})
    assert client.get("/t/read", headers=_bearer(WRITE_TOKEN)).status_code == 200


def test_an_optional_user_route_raises_the_refusal_rather_than_serving_anonymously(
    app: Any,
) -> None:
    resp = TestClient(app).post("/t/optional", headers=_bearer(WRITE_TOKEN))
    assert (resp.status_code, resp.json()) == (403, {"detail": "agent_write_refused"})
    # A bearer nothing verifies is still anonymous there, as before.
    anon = TestClient(app).post("/t/optional", headers=_bearer("not-a-token"))
    assert anon.json() == {"user_id": None}


def test_a_write_that_authenticates_in_its_handler_is_gated_there(app: Any) -> None:
    set_role(app.state.app_data_dir, app.state.test_user.user_id, "admin")
    client = TestClient(app)
    assert client.post("/t/admin", headers=_bearer(READ_TOKEN)).json() == {
        "detail": "write_scope_required"
    }
    assert client.post("/t/admin", headers=_bearer(WRITE_TOKEN)).status_code == 200
    assert len(_agent_writes(app)) == 1


def test_a_write_that_authenticates_twice_is_verified_and_audited_once(app: Any) -> None:
    set_role(app.state.app_data_dir, app.state.test_user.user_id, "admin")
    verifier = app.state.agent_bearer_verifier
    assert TestClient(app).put("/t/admin", headers=_bearer(WRITE_TOKEN)).status_code == 200
    assert verifier.calls == [WRITE_TOKEN]
    assert len(_agent_writes(app)) == 1


def test_the_operator_surface_takes_the_agent_and_refuses_its_writes_without_a_table(
    app: Any,
) -> None:
    del app.state.agent_write_rules
    set_role(app.state.app_data_dir, app.state.test_user.user_id, "creator")
    client = TestClient(app)
    assert client.get("/t/operator", headers=_bearer(READ_TOKEN)).status_code == 200
    refused = client.post("/t/operator", headers=_bearer(WRITE_TOKEN))
    assert (refused.status_code, refused.json()) == (403, {"detail": "agent_write_refused"})
