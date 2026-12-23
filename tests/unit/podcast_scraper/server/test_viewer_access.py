"""Who a request reads as (RFC-138 §3): an admin with "Show items in review" on sees the shows in
review; anyone else, signed in or not, and an admin with it off (the default, batch 4), reads as the
public; the tailnet operator serve is the operator alone."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import viewer_access


def _request(posture: Optional[str]) -> Any:
    state = SimpleNamespace() if posture is None else SimpleNamespace(serve_posture=posture)
    return SimpleNamespace(app=SimpleNamespace(state=state))


def _signed_in(monkeypatch: pytest.MonkeyPatch, role: Optional[str]) -> None:
    user = None if role is None else SimpleNamespace(role=role, shows_review=True)
    monkeypatch.setattr(viewer_access, "get_optional_user", lambda _request: user)


@pytest.mark.parametrize(
    ("role", "shows_review", "viewer"),
    [
        ("admin", True, Viewer.ADMIN),
        ("admin", False, Viewer.PUBLIC),
        ("creator", True, Viewer.PUBLIC),
        ("listener", True, Viewer.PUBLIC),
        ("listener", False, Viewer.PUBLIC),
    ],
)
def test_the_admin_role_and_show_items_in_review_decide_the_class(
    role: str, shows_review: bool, viewer: Viewer
) -> None:
    user = SimpleNamespace(role=role, shows_review=shows_review)
    assert viewer_access.viewer_of(user) is viewer  # type: ignore[arg-type]


def test_show_items_in_review_is_off_for_a_new_user() -> None:
    from podcast_scraper.server.app_user_store import User

    admin = User(user_id="u", email="e", name="n", provider="p", subject="s", role="admin")
    assert viewer_access.viewer_of(admin) is Viewer.PUBLIC


def test_no_user_reads_as_the_public() -> None:
    assert viewer_access.viewer_of(None) is Viewer.PUBLIC


def test_the_tailnet_operator_serve_reads_as_the_admin(monkeypatch: pytest.MonkeyPatch) -> None:
    _signed_in(monkeypatch, None)
    assert viewer_access.operator_viewer(_request("full")) is Viewer.ADMIN


@pytest.mark.parametrize("posture", ["operator_public", "app_only", None])
def test_any_other_posture_reads_as_the_signed_in_user(
    monkeypatch: pytest.MonkeyPatch, posture: Optional[str]
) -> None:
    """An app whose posture is not stated never defaults to the admin."""
    _signed_in(monkeypatch, None)
    assert viewer_access.operator_viewer(_request(posture)) is Viewer.PUBLIC
    _signed_in(monkeypatch, "creator")
    assert viewer_access.operator_viewer(_request(posture)) is Viewer.PUBLIC
    _signed_in(monkeypatch, "admin")
    assert viewer_access.operator_viewer(_request(posture)) is Viewer.ADMIN


def test_create_app_states_its_posture(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from podcast_scraper.server.app import create_app

    for env, posture in (
        ({}, "full"),
        ({"PODCAST_SERVE_APP_ONLY": "1"}, "app_only"),
    ):
        for name in ("PODCAST_SERVE_APP_ONLY", "PODCAST_SERVE_OPERATOR_PUBLIC"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        assert create_app(tmp_path).state.serve_posture == posture
