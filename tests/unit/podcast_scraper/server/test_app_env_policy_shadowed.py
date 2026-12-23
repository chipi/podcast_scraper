"""The env sign-in list is refused at boot once a saved policy row decides sign-in.

With an ``access_policy`` row present, ``APP_SIGNUP_MODE`` / ``APP_ALLOWED_*`` decide nothing, yet
they stay in ``.env.player`` where they read as the list. On 2026-12-22 reading that copy told the
operator two beta users had been removed when they never were (prod audit fix #24). Without a row
the env list is still the policy (dev, e2e, a process with no database), so it is left alone there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.server import app as app_module
from podcast_scraper.server.app import _guard_env_policy_shadowed
from podcast_scraper.server.app_access import AccessPolicy

_ROW = AccessPolicy("allowlist", frozenset({"a@x.com"}), frozenset())
_VARS = ("APP_SIGNUP_MODE", "APP_ALLOWED_EMAILS", "APP_ALLOWED_DOMAINS")


@pytest.fixture(autouse=True)
def _no_env_list(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize("var,value", [(v, "x") for v in _VARS])
def test_a_saved_row_and_an_env_list_refuse_to_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    monkeypatch.setattr(app_module.app_access_store, "load_policy", lambda _d: _ROW)
    monkeypatch.setenv(var, value)
    with pytest.raises(RuntimeError, match=var):
        _guard_env_policy_shadowed(tmp_path)


def test_a_blank_variable_is_not_a_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Compose writes `APP_ALLOWED_EMAILS: ${APP_ALLOWED_EMAILS:-}`: set, and empty.
    monkeypatch.setattr(app_module.app_access_store, "load_policy", lambda _d: _ROW)
    for var in _VARS:
        monkeypatch.setenv(var, " ")
    _guard_env_policy_shadowed(tmp_path)


def test_without_a_row_the_env_list_is_the_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module.app_access_store, "load_policy", lambda _d: None)
    monkeypatch.setenv("APP_ALLOWED_EMAILS", "a@x.com")
    _guard_env_policy_shadowed(tmp_path)


def test_create_app_wires_the_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PODCAST_SERVE_OPERATOR_PUBLIC", raising=False)
    monkeypatch.setattr(app_module.app_access_store, "load_policy", lambda _d: _ROW)
    monkeypatch.setenv("APP_ALLOWED_EMAILS", "a@x.com")
    with pytest.raises(RuntimeError, match="APP_ALLOWED_EMAILS"):
        app_module.create_app(output_dir=tmp_path)
