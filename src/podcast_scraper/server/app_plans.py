"""Plan vocabulary (RFC-142): each account is on the ``free`` or the ``premium`` plan.

The plan is separate from the role (``app_roles``): a role is access to the viewer and the admin
tools, and no sign-in path changes the plan of an existing account. A new account takes the policy's
default (``app_plan_store``).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from podcast_scraper.server import app_roles

logger = logging.getLogger(__name__)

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


def unmet_needs(
    feature_id: str, granted: Collection[str], requires: Mapping[str, Sequence[str]]
) -> list[str]:
    """What ``feature_id`` requires, directly or through another requirement, and lacks: an id
    that is not granted, or not in the catalogue (the keys of ``requires``). Sorted."""
    seen = {feature_id}
    needed = list(requires.get(feature_id, ()))
    unmet: list[str] = []
    while needed:
        current = needed.pop()
        if current in seen:
            continue
        seen.add(current)
        if current not in granted or current not in requires:
            unmet.append(current)
        needed.extend(requires.get(current, ()))
    return sorted(unmet)


def plan_off(user: User, ids: Sequence[str]) -> list[str]:
    """The ids ``user``'s plan forbids, in the given order, from one policy read.

    Premium (an admin included) is allowed everything, without a read. Free is allowed an id that
    is in this process's catalogue, that the policy lists, and whose requirements are too. An id
    outside the catalogue is refused even when granted: a process without the extension would
    otherwise not know what the id requires. A failed read allows a free account nothing.
    """
    if effective_plan(user) == PREMIUM or not ids:
        return []
    # Imported here: the store imports this module.
    from podcast_scraper.extensions import plan_feature_catalogue
    from podcast_scraper.server import app_plan_store

    try:
        granted = set(app_plan_store.load_policy().free_features)
        requires = {feature.id: feature.requires for feature in plan_feature_catalogue()}
    except Exception:  # noqa: BLE001 — unknown is not allowed
        logger.warning(
            "the plan policy or the feature catalogue could not be read; "
            "a free account has nothing",
            exc_info=True,
        )
        return list(ids)

    unknown = [feature_id for feature_id in ids if feature_id not in requires]
    if unknown:
        logger.warning(
            "not in the feature catalogue, so off for a free account: %s", ", ".join(unknown)
        )
    return [
        feature_id
        for feature_id in ids
        if feature_id not in requires
        or feature_id not in granted
        or unmet_needs(feature_id, granted, requires)
    ]


def plan_allows(user: User, feature_id: str) -> bool:
    """Whether ``user``'s plan has ``feature_id`` (see :func:`plan_off`)."""
    return not plan_off(user, [feature_id])
