"""The app's sign-in value on the link back to the app (Common #221, batch 4 A34).

The app sends ``app_state`` when it starts a sign-in, on either door, and the server returns it
on the ``closelistening://auth`` link, so the app can tell a link it asked for from one another
app or page opened. The value rides inside what the server signs (the OAuth ``state``, the email
link's token), never in a parameter a later request could change. A value that is not URL-safe or
too long is ignored, and a sign-in without one gets today's link, byte for byte."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server import app_magic_link, app_sessions  # noqa: E402
from tests.integration.server.test_app_auth import _app  # noqa: E402
from tests.integration.server.test_app_auth_magic_link import (  # noqa: E402
    _ALLOWED,
    _client,
    _link_token,
    _SECRET,
)

pytestmark = [pytest.mark.integration]

VALUE = "Zq3_x-9" + "a" * 36
REFUSED = ["a" * 129, "has space", "a&b=c", "x#y", "ü", "a/b", ""]


def _signed(payload: dict[str, Any] | None) -> dict[str, Any]:
    """A payload the server accepted: ``None`` would mean the token itself was refused."""
    assert payload is not None
    return payload


def _resigned_with(token: str, secret: str, **changed: str) -> str:
    """``token``'s payload with ``changed`` fields, under the token's own signature."""
    body, _, sig = token.partition(".")
    payload = json.loads(app_sessions._b64d(body))
    payload.update(changed)
    forged = app_sessions._b64e(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    return f"{forged}.{sig}"


def _native_state(client: TestClient, **params: str) -> str:
    resp = client.get(
        "/api/app/auth/login", params={"platform": "native", **params}, follow_redirects=False
    )
    assert resp.status_code == 307, resp.text
    return str(parse_qs(urlparse(resp.headers["location"]).query)["state"][0])


def _oauth_link(client: TestClient, state: str, **params: str) -> str:
    cb = client.get(
        "/api/app/auth/callback",
        params={"code": "good", "state": state, **params},
        follow_redirects=False,
    )
    assert cb.status_code == 307, cb.text
    return str(cb.headers["location"])


# --- OAuth ---------------------------------------------------------------------------------


def test_oauth_returns_the_apps_value_on_the_link(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path))
    link = _oauth_link(client, _native_state(client, app_state=VALUE))
    assert re.fullmatch(r"closelistening://auth#token=[^&#]+&app_state=" + VALUE, link), link


def test_oauth_without_a_value_gets_todays_link(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path))
    link = _oauth_link(client, _native_state(client))
    assert re.fullmatch(r"closelistening://auth#token=[^&#]+", link), link


@pytest.mark.parametrize("bad", REFUSED)
def test_oauth_ignores_a_value_that_is_not_url_safe_or_too_long(tmp_path: Path, bad: str) -> None:
    client = TestClient(_app(tmp_path))
    link = _oauth_link(client, _native_state(client, app_state=bad))
    assert re.fullmatch(r"closelistening://auth#token=[^&#]+", link), link


def test_oauth_takes_the_value_from_the_signed_state_only(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path))
    link = _oauth_link(client, _native_state(client, app_state=VALUE), app_state="other")
    assert link.endswith("&app_state=" + VALUE), link


def test_oauth_state_with_a_changed_value_is_refused(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path))
    state = _native_state(client, app_state=VALUE)
    client.cookies.clear()
    forged = _resigned_with(state, "test-secret", app_state="b" * 43)
    cb = client.get(
        "/api/app/auth/callback", params={"code": "good", "state": forged}, follow_redirects=False
    )
    assert "app_state" not in cb.headers.get("location", "")
    assert not cb.headers.get("location", "").startswith("closelistening://")


def test_the_value_bound_is_exactly_128_url_safe_characters(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path))
    longest = "-_" * 64
    link = _oauth_link(client, _native_state(client, app_state=longest))
    assert link.endswith("&app_state=" + longest), link


# --- email ---------------------------------------------------------------------------------


def _email_link(tmp_path: Path, **body: str) -> tuple[TestClient, str]:
    client, data_dir = _client(tmp_path)
    resp = client.post(
        "/api/app/auth/email/request", json={"email": _ALLOWED, "platform": "native", **body}
    )
    assert resp.status_code == 202
    return client, _link_token(data_dir, _ALLOWED)


def _verified_link(client: TestClient, token: str, extra: str = "") -> str:
    resp = client.get(f"/api/app/auth/email/verify?token={token}&platform=native{extra}")
    assert resp.status_code == 307, resp.text
    return str(resp.headers["location"])


def test_email_carries_the_value_inside_the_signed_token_and_returns_it(tmp_path: Path) -> None:
    client, token = _email_link(tmp_path, app_state=VALUE)
    assert _signed(app_magic_link.parse(token, _SECRET))["app_state"] == VALUE
    link = _verified_link(client, token)
    assert re.fullmatch(r"closelistening://auth#token=[^&#]+&new=1&app_state=" + VALUE, link), link


def test_the_emailed_link_has_no_plain_value(tmp_path: Path) -> None:
    from podcast_scraper.server import app_outbox_store

    client, data_dir = _client(tmp_path)
    client.post(
        "/api/app/auth/email/request",
        json={"email": _ALLOWED, "platform": "native", "app_state": VALUE},
    )
    (envelope,) = app_outbox_store.list_pending(data_dir, channel="email")
    assert "app_state" not in envelope["payload"]["link"]
    assert VALUE not in envelope["payload"]["link"]


def test_email_without_a_value_gets_todays_link(tmp_path: Path) -> None:
    client, token = _email_link(tmp_path)
    assert "app_state" not in _signed(app_magic_link.parse(token, _SECRET))
    link = _verified_link(client, token)
    assert re.fullmatch(r"closelistening://auth#token=[^&#]+&new=1", link), link


@pytest.mark.parametrize("bad", REFUSED)
def test_email_ignores_a_value_that_is_not_url_safe_or_too_long(tmp_path: Path, bad: str) -> None:
    client, token = _email_link(tmp_path, app_state=bad)
    assert "app_state" not in _signed(app_magic_link.parse(token, _SECRET))
    assert "app_state" not in _verified_link(client, token)


def test_email_takes_the_value_from_the_token_only(tmp_path: Path) -> None:
    client, token = _email_link(tmp_path, app_state=VALUE)
    link = _verified_link(client, token, extra="&app_state=other")
    assert link.endswith("&app_state=" + VALUE), link


def test_email_without_a_value_ignores_one_on_the_verify_url(tmp_path: Path) -> None:
    client, token = _email_link(tmp_path)
    assert "app_state" not in _verified_link(client, token, extra="&app_state=other")


def test_an_email_token_with_a_changed_value_is_refused(tmp_path: Path) -> None:
    client, token = _email_link(tmp_path, app_state=VALUE)
    forged = _resigned_with(token, _SECRET, app_state="b" * 43)
    resp = client.get(f"/api/app/auth/email/verify?token={forged}&platform=native")
    assert resp.status_code == 400
    assert _verified_link(client, token).endswith("&app_state=" + VALUE)


# --- each check on its own -----------------------------------------------------------------


@pytest.mark.parametrize("bad", REFUSED)
def test_a_refused_value_is_not_signed_into_the_state(tmp_path: Path, bad: str) -> None:
    client = TestClient(_app(tmp_path))
    state = _native_state(client, app_state=bad)
    assert "app_state" not in _signed(app_sessions.verify(state, "test-secret"))


@pytest.mark.parametrize("bad", REFUSED)
def test_a_signed_token_with_a_refused_value_puts_none_on_the_link(
    tmp_path: Path, bad: str
) -> None:
    """The link is built from the signed payload, and checked again there: a token minted before
    the bound, or by another writer, cannot put a value on the link that the bound refuses."""
    client, _ = _client(tmp_path)
    token, _ = app_magic_link.issue(_ALLOWED, _SECRET, app_state=bad)
    assert "app_state" not in _verified_link(client, token)
