"""Which viewer class a request reads as (RFC-138 §3).

An admin who turned on "Show items in review" sees the shows in review; everyone else, signed in
or not, and an admin with it off (the default), reads as ``Viewer.PUBLIC`` (batch 4).
The tailnet operator serve (``serve_posture`` ``full``) is the operator alone, gated by tailnet
privacy as every operator route there is (ADR-116), so it reads as the admin; any other posture,
or an app whose posture is not stated, takes the signed-in user's role.
"""

from __future__ import annotations

from typing import Optional

from fastapi import Request

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import app_roles
from podcast_scraper.server.app_user_store import User
from podcast_scraper.server.routes.app_auth import get_optional_user


def viewer_of(user: Optional[User]) -> Viewer:
    """An admin with "Show items in review" on reads as the admin; any other user, an admin with
    it off (the default), and no user, as the public."""
    if user is not None and app_roles.is_admin(user.role) and user.shows_review:
        return Viewer.ADMIN
    return Viewer.PUBLIC


def app_viewer(request: Request) -> Viewer:
    """A listener-facing route's viewer: the signed-in user's class, or public."""
    return viewer_of(get_optional_user(request))


def operator_viewer(request: Request) -> Viewer:
    """An operator-plane route's viewer: the admin on the tailnet operator serve, else the
    signed-in user's class (a creator on the public operator surface reads as the public)."""
    if getattr(request.app.state, "serve_posture", None) == "full":
        return Viewer.ADMIN
    return app_viewer(request)
