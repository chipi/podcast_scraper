"""The admin routes for the free plan's policy (RFC-142 §4)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from podcast_scraper.extensions import Extension, PlanFeature, use_extensions
from podcast_scraper.server.app import create_app
from podcast_scraper.server.app_access import AccessPolicy
from podcast_scraper.server.app_audit import read_audit
from podcast_scraper.server.app_oauth import MockOAuthProvider

pytestmark = [pytest.mark.integration]

POLICY = "/api/app/admin/plan-policy"
_CATALOGUE = (
    PlanFeature("insights", "Insights"),
    PlanFeature("moments", "Moments", requires=("insights",)),
)
_FEATURES = [
    {"id": "insights", "label": "Insights", "requires": []},
    {"id": "moments", "label": "Moments", "requires": ["insights"]},
]


@pytest.fixture(autouse=True)
def _catalogue() -> Iterator[None]:
    with use_extensions([Extension(name="fake", plan_features=lambda: _CATALOGUE)]):
        yield


def _app(tmp_path: Path) -> FastAPI:
    app = create_app(tmp_path, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = tmp_path / "appdata"
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    app.state.oauth_provider = MockOAuthProvider()
    app.state.admin_emails = frozenset({"boss@e2e.local"})
    app.state.audit_path = tmp_path / "audit.jsonl"
    return app


def _login(app: FastAPI, who: str) -> TestClient:
    client = TestClient(app)
    client.get("/api/app/auth/login", params={"as": who}, follow_redirects=True)
    assert client.get("/api/app/me").status_code == 200
    return client


def test_only_an_admin_reads_or_writes_the_policy(tmp_path: Path) -> None:
    app = _app(tmp_path)
    listener = _login(app, "plain")
    body = {"free_features": [], "default_plan": "free"}
    assert listener.get(POLICY).status_code == 403
    assert listener.put(POLICY, json=body).status_code == 403
    assert TestClient(app).put(POLICY, json=body).status_code == 401
    assert TestClient(app).get(POLICY).status_code == 401


def test_get_reports_the_defaults_and_the_catalogue(tmp_path: Path) -> None:
    response = _login(_app(tmp_path), "boss").get(POLICY)
    assert response.status_code == 200
    assert response.json() == {
        "free_features": [],
        "default_plan": "premium",
        "persisted": False,
        "features": _FEATURES,
    }


def test_put_replaces_the_policy_and_audits_ids_only(tmp_path: Path) -> None:
    app = _app(tmp_path)
    admin = _login(app, "boss")

    put = admin.put(
        POLICY,
        json={"free_features": ["unknown", "insights", "unknown"], "default_plan": "free"},
    )

    expected = {
        "free_features": ["insights", "unknown"],
        "default_plan": "free",
        "persisted": True,
        "features": _FEATURES,
    }
    assert put.status_code == 200, put.text
    assert put.json() == expected == admin.get(POLICY).json()
    admin_id = admin.get("/api/app/me").json()["user_id"]
    (record,) = [
        r
        for r in read_audit(tmp_path / "audit.jsonl")
        if r.get("action") == "admin.plan_policy.replace"
    ]
    assert (record["by"], record["free_features"], record["default_plan"]) == (
        admin_id,
        ["insights", "unknown"],
        "free",
    )
    assert "boss@e2e.local" not in str(record)


@pytest.mark.parametrize(
    "body",
    [
        {"free_features": ["a b"], "default_plan": "free"},
        {"free_features": [f"f{i}" for i in range(101)], "default_plan": "free"},
        {"free_features": [], "default_plan": "gold"},
        {"free_features": []},
        {"default_plan": "free"},
    ],
)
def test_put_refuses_a_bad_body_and_writes_nothing(tmp_path: Path, body: dict) -> None:
    admin = _login(_app(tmp_path), "boss")
    assert admin.put(POLICY, json=body).status_code == 422
    assert admin.get(POLICY).json()["persisted"] is False


def test_the_audit_keeps_what_the_policy_was(tmp_path: Path) -> None:
    app = _app(tmp_path)
    admin = _login(app, "boss")
    for features, default_plan in ((["insights"], "free"), (["moments"], "premium")):
        body = {"free_features": features, "default_plan": default_plan}
        assert admin.put(POLICY, json=body).status_code == 200

    assert [
        (r["previous_free_features"], r["previous_default_plan"])
        for r in read_audit(tmp_path / "audit.jsonl")
        if r.get("action") == "admin.plan_policy.replace"
    ] == [([], "premium"), (["insights"], "free")]


def test_creating_a_user_audits_the_plan_it_got(tmp_path: Path) -> None:
    app = _app(tmp_path)
    admin = _login(app, "boss")
    body = {"free_features": [], "default_plan": "free"}
    assert admin.put(POLICY, json=body).status_code == 200

    created = admin.post("/api/app/admin/users", json={"email": "made@x.test", "role": "listener"})

    assert created.status_code == 201, created.text
    (record,) = [
        r for r in read_audit(tmp_path / "audit.jsonl") if r.get("action") == "admin.user.create"
    ]
    assert record["plan"] == "free"


def test_put_refuses_an_oversized_list_before_it_reaches_the_store(tmp_path: Path) -> None:
    admin = _login(_app(tmp_path), "boss")
    body = {"free_features": ["insights"] * 201, "default_plan": "free"}

    assert admin.put(POLICY, json=body).status_code == 422
    assert admin.get(POLICY).json()["persisted"] is False

    body["free_features"] = ["insights"] * 200
    assert admin.put(POLICY, json=body).status_code == 200
