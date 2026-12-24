"""Unit tests for the plan vocabulary and the effective plan (RFC-142 §3)."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from podcast_scraper.extensions import Extension, PlanFeature, use_extensions
from podcast_scraper.server import app_plan_store, app_plans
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


_CATALOGUE = (
    PlanFeature("transcript", "Transcript"),
    PlanFeature("highlights", "Highlights", requires=("transcript",)),
    PlanFeature("revisit", "Revisit", requires=("highlights",)),
    PlanFeature("boards", "Boards"),
)


@pytest.fixture
def catalogue() -> Iterator[None]:
    with use_extensions([Extension(name="fake", plan_features=lambda: _CATALOGUE)]):
        yield


def test_premium_and_admin_are_allowed_everything_without_a_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never() -> None:
        raise AssertionError("the policy was read")

    monkeypatch.setattr(app_plan_store, "load_policy", never)
    for user in (_user("listener", "premium"), _user("admin", "free")):
        assert app_plans.plan_allows(user, "anything") is True
        assert app_plans.plan_off(user, ["a", "b"]) == []


def test_free_with_no_policy_row_has_nothing(catalogue: None) -> None:
    free = _user("listener", "free")
    assert app_plans.plan_allows(free, "boards") is False
    assert app_plans.plan_off(free, ["boards", "unknown"]) == ["boards", "unknown"]


def test_free_has_what_the_policy_lists_and_a_save_applies_to_the_next_call(
    catalogue: None,
) -> None:
    free = _user("creator", "free")
    app_plan_store.save_policy(["boards", "not.in.catalogue"], "premium")
    assert app_plans.plan_allows(free, "boards") is True
    assert app_plans.plan_allows(free, "not.in.catalogue") is False
    assert app_plans.plan_off(free, ["transcript", "boards", "other"]) == ["transcript", "other"]

    app_plan_store.save_policy([], "premium")
    assert app_plans.plan_allows(free, "boards") is False


def test_a_feature_needs_everything_it_requires(catalogue: None) -> None:
    free = _user("listener", "free")
    ids = ["revisit", "highlights", "transcript"]

    app_plan_store.save_policy(["revisit", "highlights"], "premium")
    assert app_plans.plan_off(free, ids) == ids

    app_plan_store.save_policy(["revisit", "transcript"], "premium")
    assert app_plans.plan_off(free, ids) == ["revisit", "highlights"]

    app_plan_store.save_policy(ids, "premium")
    assert app_plans.plan_off(free, ids) == []


def test_features_that_require_each_other_do_not_recurse_forever() -> None:
    loop = (PlanFeature("a", "A", ("b",)), PlanFeature("b", "B", ("a",)))
    app_plan_store.save_policy(["a", "b"], "premium")
    with use_extensions([Extension(name="loop", plan_features=lambda: loop)]):
        assert app_plans.plan_off(_user("listener", "free"), ["a", "b"]) == []


def test_plan_off_reads_the_policy_once(catalogue: None, monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[int] = []

    def read() -> app_plan_store.PlanPolicy:
        reads.append(1)
        return app_plan_store.PlanPolicy(free_features=("boards",))

    monkeypatch.setattr(app_plan_store, "load_policy", read)
    assert app_plans.plan_off(_user("listener", "free"), ["c", "boards", "b"]) == ["c", "b"]
    assert len(reads) == 1


def test_a_failed_read_leaves_free_with_nothing_and_logs_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def down() -> None:
        raise RuntimeError("database down")

    monkeypatch.setattr(app_plan_store, "load_policy", down)
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.server.app_plans"):
        assert app_plans.plan_off(_user("listener", "free"), ["a", "b"]) == ["a", "b"]
    assert len([r for r in caplog.records if "plan policy" in r.getMessage()]) == 1


def test_an_id_outside_the_catalogue_is_refused_and_logged_once(
    catalogue: None, caplog: pytest.LogCaptureFixture
) -> None:
    app_plan_store.save_policy(["boards", "ghost"], "premium")
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.server.app_plans"):
        off = app_plans.plan_off(_user("listener", "free"), ["ghost", "boards", "typo"])
    assert off == ["ghost", "typo"]
    (record,) = [r for r in caplog.records if "catalogue" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert "ghost, typo" in record.getMessage()


def test_with_an_empty_catalogue_a_free_account_has_nothing() -> None:
    app_plan_store.save_policy(["boards", "transcript"], "premium")
    with use_extensions([]):
        free = _user("listener", "free")
        assert app_plans.plan_off(free, ["boards", "transcript"]) == ["boards", "transcript"]
        assert app_plans.plan_allows(_user("listener", "premium"), "boards") is True


def test_a_catalogue_that_cannot_be_loaded_leaves_free_with_nothing() -> None:
    def broken() -> tuple[PlanFeature, ...]:
        raise RuntimeError("catalogue down")

    app_plan_store.save_policy(["boards"], "premium")
    with use_extensions([Extension(name="broken", plan_features=broken)]):
        assert app_plans.plan_off(_user("listener", "free"), ["boards"]) == ["boards"]
