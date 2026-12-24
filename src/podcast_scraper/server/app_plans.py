"""Plan vocabulary (RFC-142): each account is on the ``free`` or the ``premium`` plan.

The plan is separate from the role (``app_roles``): a role is access to the viewer and the admin
tools, and no sign-in path writes a plan.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from podcast_scraper.server import app_roles

if TYPE_CHECKING:  # the store imports this module
    from podcast_scraper.server.app_user_store import User

FREE = "free"
PREMIUM = "premium"

PLANS: tuple[str, ...] = (FREE, PREMIUM)


def normalize_plan(value: str | None, *, default: str = PREMIUM) -> str:
    """Coerce an arbitrary string to a known plan; a missing or unknown one reads ``default``."""
    candidate = (value or "").strip().lower()
    return candidate if candidate in PLANS else default


def effective_plan(user: User) -> str:
    """The plan that applies to ``user``: premium for an admin, else the stored one."""
    return PREMIUM if app_roles.is_admin(user.role) else normalize_plan(user.plan)
