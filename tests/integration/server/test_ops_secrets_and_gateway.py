"""GET /api/ops/secrets/status and /api/ops/gateway/auth: the operator surface's health reads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server.routes import ops  # noqa: E402

# critical_path: operator-surface coverage must land on PRs (same rule as test_ops.py).
pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


class TestSecretsStatus:
    """#1690: the endpoint that would have ended the 2026-08-18 outage in one request."""

    def _client_with_dir(self, monkeypatch, secrets_dir: Path) -> TestClient:
        monkeypatch.setenv("PODCAST_SECRETS_STATUS_DIR", str(secrets_dir))
        app = FastAPI()
        app.include_router(ops.router, prefix="/api")
        return TestClient(app)

    def test_missing_empty_unreadable_are_three_distinct_states(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        (tmp_path / "openai_api_key").write_text("sk-test-value-1234567890")
        (tmp_path / "anthropic_api_key").write_text("")  # staged but EMPTY
        unreadable = tmp_path / "gemini_api_key"
        unreadable.write_text("cannot-see-me")
        unreadable.chmod(0o000)
        try:
            body = (
                self._client_with_dir(monkeypatch, tmp_path).get("/api/ops/secrets/status").json()
            )
        finally:
            unreadable.chmod(0o600)
        by_name = {row["name"]: row for row in body["secrets"]}
        assert by_name["openai_api_key"] == {
            "name": "openai_api_key",
            "present": True,
            "readable": True,
            "bytes": 24,
            "sha256_prefix": by_name["openai_api_key"]["sha256_prefix"],
        }
        assert len(by_name["openai_api_key"]["sha256_prefix"]) == 12
        assert by_name["anthropic_api_key"]["present"] is True
        assert by_name["anthropic_api_key"]["bytes"] == 0
        assert by_name["gemini_api_key"]["present"] is True
        assert by_name["gemini_api_key"]["readable"] is False
        assert by_name["deepgram_api_key"]["present"] is False  # missing — never staged
        assert len(body["secrets"]) == 11

    def test_no_secret_value_ever_crosses_the_boundary(self, tmp_path: Path, monkeypatch) -> None:
        secret_value = "sk-live-EXTREMELY-SECRET-VALUE-42"
        (tmp_path / "litellm_api_key").write_text(secret_value)
        r = self._client_with_dir(monkeypatch, tmp_path).get("/api/ops/secrets/status")
        assert secret_value not in r.text
        assert "EXTREMELY" not in r.text


class TestGatewayAuth:
    """#1689: the auth probe tests the credential THIS process actually holds."""

    def _fresh_client(self, monkeypatch) -> TestClient:
        monkeypatch.setattr(ops, "_gateway_probe_last", [])
        app = FastAPI()
        app.include_router(ops.router, prefix="/api")
        return TestClient(app)

    def test_ok_and_401_both_reported_faithfully(self, monkeypatch) -> None:
        import httpx

        monkeypatch.setenv("LITELLM_API_BASE", "http://gw:4001/v1")
        monkeypatch.setenv("LITELLM_API_KEY", "sk-litellm-test-key")
        for status, ok in ((200, True), (401, False)):
            monkeypatch.setattr(
                httpx,
                "get",
                lambda *a, _s=status, **k: type("R", (), {"status_code": _s})(),
            )
            body = self._fresh_client(monkeypatch).get("/api/ops/gateway/auth").json()
            assert body["http_status"] == status and body["ok"] is ok
            assert "sk-litellm-test-key" not in json.dumps(body), "key crossed the boundary"

    def test_missing_key_is_the_2026_08_18_shape_not_a_500(self, monkeypatch) -> None:
        monkeypatch.setenv("LITELLM_API_BASE", "http://gw:4001/v1")
        monkeypatch.delenv("LITELLM_API_KEY", raising=False)
        body = self._fresh_client(monkeypatch).get("/api/ops/gateway/auth").json()
        assert body["key_present"] is False and body["ok"] is False

    def test_rate_limited_second_call(self, monkeypatch) -> None:
        import httpx

        monkeypatch.setenv("LITELLM_API_BASE", "http://gw:4001/v1")
        monkeypatch.setenv("LITELLM_API_KEY", "sk-litellm-test-key")
        monkeypatch.setattr(httpx, "get", lambda *a, **k: type("R", (), {"status_code": 200})())
        client = self._fresh_client(monkeypatch)
        assert client.get("/api/ops/gateway/auth").status_code == 200
        assert client.get("/api/ops/gateway/auth").status_code == 429
