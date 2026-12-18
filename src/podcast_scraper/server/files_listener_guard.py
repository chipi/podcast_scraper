"""A listener-facing deployment does not serve the corpus from files (RFC-138 §3; database's
ruling, 2026-12-18).

Files carry no show audience. The readers that walk them corpus-wide (topic perspectives, the
corpus graph, the artifact listing, the news readers, Common's CIL file branches) answer a
listener with a show in review's speakers and insights: Player's e2e saw 21 speakers on files
against 19 on rows, the two extra from its review show. Only the rows know an audience, so on the
two postures a listener reaches (``app_only``, the public player; ``operator_public``, the public
operator surface) a non-admin request for corpus content is refused with a 503 that names the
setting. A visible misconfiguration beats an answer that leaks or hides it.

Admins pass: they see every show, so a files branch serving them is neither a leak nor dead code.
The ``full`` posture (the tailnet operator serve) is unchanged; tailnet privacy is its gate and it
reads everyone as the admin (``viewer_access.operator_viewer``). Sign-in, health, the version and
the account routes serve no corpus content and stay open, so an admin can still sign in.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware

from podcast_scraper.db.settings import corpus_served_from_rows, ENV_SERVED_FROM_ROWS
from podcast_scraper.server import app_roles

LISTENER_POSTURES = frozenset({"app_only", "operator_public"})

REASON = (
    "This deployment serves the corpus from files, which hold no show audience, so it cannot "
    f"serve a listener. Set {ENV_SERVED_FROM_ROWS}=1."
)

_GUARDED = ("/api/", "/og/")
_OPEN = (
    "/api/health",
    "/api/version",
    "/api/app/version",
    "/api/app/auth/",
    "/api/app/me",
    "/api/app/preferences",
    "/api/app/profile/",
)


def refuses_listeners(app: Any) -> bool:
    """True when this app faces listeners and serves the corpus from files."""
    posture = getattr(getattr(app, "state", None), "serve_posture", None)
    return posture in LISTENER_POSTURES and not corpus_served_from_rows()


def _guarded(path: str) -> bool:
    if not path.startswith(_GUARDED):
        return False
    return not any(path == p.rstrip("/") or path.startswith(p) for p in _OPEN)


def _is_admin(request: Request) -> bool:
    from podcast_scraper.server.routes.app_auth import get_optional_user

    user = get_optional_user(request)
    return user is not None and app_roles.is_admin(user.role)


class FilesListenerGuard(BaseHTTPMiddleware):
    """503 for a non-admin's corpus request on a listener posture served from files."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Pass unless the app refuses listeners, the path serves corpus content and the caller
        is not an admin."""
        if not refuses_listeners(request.app) or not _guarded(request.url.path):
            return await call_next(request)
        if await run_in_threadpool(_is_admin, request):
            return await call_next(request)
        return JSONResponse(status_code=503, content={"detail": REASON})
