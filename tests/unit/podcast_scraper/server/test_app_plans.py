"""Unit tests for the plan vocabulary and the effective plan (RFC-142 §3)."""

from __future__ import annotations

import pytest

from podcast_scraper.server import app_plans
from podcast_scraper.server.app_user_store import User


def _user(role: str, plan: str) -> User:
    return User(user_id="u_x", email="", name="", provider="p", subject="s", role=role, plan=plan)


def test_the_plans_are_free_and_premium() -> None:
    assert app_plans.PLANS == ("free", "premium")


@pytest.mark.parametrize(
    "value,expected",
    [("free", "free"), (" Premium ", "premium"), (None, "premium"), ("gold", "premium")],
)
def test_normalize_plan(value: str | None, expected: str) -> None:
    assert app_plans.normalize_plan(value) == expected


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
def test_an_admin_is_premium_and_everyone_else_has_the_stored_plan(
    role: str, stored: str, effective: str
) -> None:
    assert app_plans.effective_plan(_user(role, stored)) == effective
