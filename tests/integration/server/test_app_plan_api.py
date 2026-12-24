"""Plans over the API (RFC-142): what ``/me`` says, and that no sign-in path writes a plan."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app
from podcast_scraper.server.app_access import AccessPolicy
from podcast_scraper.server.app_oauth import MockOAuthProvider
from podcast_scraper.server.app_plan_store import save_policy
from podcast_scraper.server.app_review_signin import ReviewSignin
from podcast_scraper.server.app_user_store import get_user, set_plan, set_role

pytestmark = [pytest.mark.integration]


def _mock_app(tmp_path: Path) -> FastAPI:
    app = create_app(tmp_path, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = tmp_path / "appdata"
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    app.state.oauth_provider = MockOAuthProvider()
    app.state.admin_emails = frozenset()
    return app


def _login(app: FastAPI, who: str, *, grant: str | None = None) -> TestClient:
    client = TestClient(app)
    params = {"as": who}
    if grant is not None:
        params["grant"] = grant
    client.get("/api/app/auth/login", params=params, follow_redirects=True)
    assert client.get("/api/app/me").status_code == 200
    return client


@pytest.mark.parametrize(
    "role,stored,effective",
    [
        ("listener", "free", "free"),
        ("listener", "premium", "premium"),
        ("creator", "free", "free"),
        ("creator", "premium", "premium"),
        ("admin", "free", "premium"),
        ("admin", "premium", "premium"),
    ],
)
def test_me_and_auth_status_carry_the_effective_plan(
    tmp_path: Path, role: str, stored: str, effective: str
) -> None:
    app = _mock_app(tmp_path)
    client = _login(app, "who")
    uid = client.get("/api/app/me").json()["user_id"]
    set_role(app.state.app_data_dir, uid, role)
    set_plan(app.state.app_data_dir, uid, stored)

    assert client.get("/api/app/me").json()["plan"] == effective
    assert client.get("/api/app/auth/status").json()["user"]["plan"] == effective


def test_the_creator_grant_changes_the_role_and_leaves_a_free_account_free(
    tmp_path: Path,
) -> None:
    app = _mock_app(tmp_path)
    uid = _login(app, "maker").get("/api/app/me").json()["user_id"]
    set_plan(app.state.app_data_dir, uid, "free")

    me = _login(app, "maker", grant="creator").get("/api/app/me").json()

    assert (me["user_id"], me["role"], me["plan"]) == (uid, "creator", "free")
    stored = get_user(app.state.app_data_dir, uid)
    assert stored is not None and stored.plan == "free"


def _by_oauth(app: FastAPI) -> str:
    return str(_login(app, "fresh").get("/api/app/me").json()["plan"])


def _by_email(app: FastAPI) -> str:
    code = "correct-horse-battery-staple-42"
    app.state.review_signin = ReviewSignin(
        "review@example.test", hashlib.sha256(code.encode()).hexdigest()
    )
    client = TestClient(app)
    signed_in = client.post(
        "/api/app/auth/email/code", json={"email": "review@example.test", "code": code}
    )
    assert signed_in.status_code == 200, signed_in.text
    return str(client.get("/api/app/me").json()["plan"])


def _by_admin(app: FastAPI) -> str:
    app.state.admin_emails = frozenset({"boss@e2e.local"})
    created = _login(app, "boss").post(
        "/api/app/admin/users", json={"email": "made@x.test", "role": "listener"}
    )
    assert created.status_code == 201, created.text
    return str(created.json()["plan"])


@pytest.mark.parametrize("sign_up", [_by_oauth, _by_email, _by_admin])
@pytest.mark.parametrize("default_plan,expected", [(None, "premium"), ("free", "free")])
def test_every_way_in_gives_a_new_account_the_default_plan(
    tmp_path: Path, sign_up, default_plan: str | None, expected: str
) -> None:
    app = _mock_app(tmp_path)
    if default_plan is not None:
        save_policy([], default_plan)
    assert sign_up(app) == expected
