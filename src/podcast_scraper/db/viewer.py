"""Who is reading, for the visibility rule (RFC-138 §3).

An item is visible to a viewer when it is served and its audience is ``public``, or the viewer is
an admin. Every reader of served items names its viewer; there is no default, so a new reader
cannot leak a show in review by forgetting one. Jobs, emails, pushes, OG cards, share pages and
cache warmers read as :attr:`Viewer.PUBLIC`.
"""

from __future__ import annotations

from enum import Enum


class Viewer(str, Enum):
    """The two viewer classes: the public (every listener, signed in or not) and the admin."""

    PUBLIC = "public"
    ADMIN = "admin"

    @property
    def sees_review(self) -> bool:
        return self is Viewer.ADMIN
