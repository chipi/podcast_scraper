"""An OAuth agent token signs in only for a resource the platform serves (RFC-143 §11, question 1).

The authorization server stamps each OAuth access token with the resource it was issued for (RFC
8707). Until this check, ``/api/app`` carried that audience on the grant and never compared it, so a
token with an empty audience, or one issued for a resource since removed from the allowlist, signed
its user in. A PAT has no audience and is checked as before.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import pytest

pytest.importorskip("fastapi")

from fastapi import Depends  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server.agent_auth import AgentGrant, READ_SCOPE  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.app_access import AccessPolicy  # noqa: E402
from podcast_scraper.server.app_user_store import (  # noqa: E402
    get_or_create_user,
    set_mcp_access,
    User,
)
from podcast_scraper.server.routes.app_auth import get_current_user  # noqa: E402

pytestmark = [pytest.mark.integration]

SERVED = "https://mcp.example.com/listener"
REMOVED = "https://mcp.example.com/retired"
TOKENS = {
    "pat": ("pat", None),
    "served": ("oauth", SERVED),
    "served-slash": ("oauth", SERVED + "/"),
    "empty": ("oauth", ""),
    "none": ("oauth", None),
    "removed": ("oauth", REMOVED),
}


def _verifier(user_id: str) -> Any:
    def verify(bearer: str) -> Optional[AgentGrant]:
        if bearer not in TOKENS:
            return None
        kind, aud = TOKENS[bearer]
        return AgentGrant(
            user_id=user_id,
            kind=kind,  # type: ignore[arg-type]
            credential_id=f"cred-{bearer}",
            scope=frozenset({READ_SCOPE}),
            expires_at=int(time.time()) + 3600,
            audience=aud,
        )

    return verify


def _app(tmp_path: Path, *, register_audiences: bool) -> Any:
    app = create_app(tmp_path, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = tmp_path / "appdata"
    app.state.audit_path = tmp_path / "appdata" / "audit.jsonl"
    app.state.oauth_provider = None
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    user = get_or_create_user(
        app.state.app_data_dir, provider="stub", subject="s", email="u@x.com", name="U"
    )
    set_mcp_access(app.state.app_data_dir, user.user_id, True)
    app.state.agent_bearer_verifier = _verifier(user.user_id)
    app.state.agent_write_rules = lambda method, path: None
    if register_audiences:
        app.state.agent_allowed_audiences = lambda: [SERVED + "/", "https://mcp.example.com/studio"]

    def whoami(user: User = Depends(get_current_user)) -> dict[str, Any]:
        return {"user_id": user.user_id}

    app.add_api_route("/t/read", whoami, methods=["GET"])
    return app


def _status(app: Any, token: str) -> int:
    resp = TestClient(app).get("/t/read", headers={"Authorization": f"Bearer {token}"})
    return int(resp.status_code)


@pytest.mark.parametrize(
    "token,want",
    [
        ("pat", 200),
        ("served", 200),
        ("served-slash", 200),
        ("empty", 401),
        ("none", 401),
        ("removed", 401),
    ],
)
def test_an_oauth_token_signs_in_only_for_a_served_resource(
    tmp_path: Path, token: str, want: int
) -> None:
    assert _status(_app(tmp_path, register_audiences=True), token) == want


@pytest.mark.parametrize("token,want", [("pat", 200), ("served", 401)])
def test_with_no_registered_audiences_an_oauth_token_is_refused_and_a_pat_is_not(
    tmp_path: Path, token: str, want: int
) -> None:
    assert _status(_app(tmp_path, register_audiences=False), token) == want
