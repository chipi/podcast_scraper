"""Filtering by audience (RFC-138 §6.1): one parameter on the routes that list shows and
episodes and on search, and each item's audience for the operator.

``audience`` is ``all`` (the default), ``review`` or ``public``. It narrows, never widens: for a
viewer who may not see review shows it changes nothing, since what they read holds no review
show to narrow. An invalid value is a 422 for everyone (the route's ``Literal``). An item carries
its audience for an admin only, so the operator's screens mark one in review without a second
request and a listener's answer says nothing about review.
"""

from __future__ import annotations

from typing import Iterable, Literal, Optional, Protocol, TypeVar

from podcast_scraper.db.viewer import Viewer

AudienceFilter = Literal["all", "review", "public"]
Audience = Literal["public", "review"]

AUDIENCE_QUERY_DESCRIPTION = (
    "RFC-138 §6.1: 'review' or 'public' narrows to the shows in review or the published ones; "
    "'all' (default) lists both. For an admin only; ignored for anyone else."
)
AUDIENCE_FIELD_DESCRIPTION = (
    "RFC-138 §6.1: 'public' or 'review', for an admin only; null for anyone else."
)


class _HasAudience(Protocol):
    @property
    def audience(self) -> Optional[str]: ...


_R = TypeVar("_R", bound=_HasAudience)


def keeps(value: Optional[str], audience: AudienceFilter, viewer: Viewer) -> bool:
    """Whether an item of audience ``value`` stays under ``audience`` for ``viewer``."""
    if audience == "all" or not viewer.sees_review:
        return True
    return (value == "public") == (audience == "public")


def narrowed(rows: Iterable[_R], audience: AudienceFilter, viewer: Viewer) -> list[_R]:
    """``rows`` narrowed to ``audience`` for an admin; all of them for anyone else, or for
    ``all``."""
    return [r for r in rows if keeps(r.audience, audience, viewer)]


def audience_for(viewer: Viewer, audience: Optional[str]) -> Optional[Audience]:
    """An item's audience as its answer carries it: the stored value for an admin, else None."""
    if not viewer.sees_review or audience is None:
        return None
    return "public" if audience == "public" else "review"
