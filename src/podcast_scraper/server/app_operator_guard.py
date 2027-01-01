"""Authz + audit for the operator API (#1071 epic #911; admin gating #1128).

The operator API — ``/api/feeds``, ``/api/operator-config``, ``/api/ops``, ``/api/jobs*``,
``/api/scheduled-jobs``, ``/api/enrichment/config``, ``/api/index/rebuild`` — backs the viewer's
**admin-only** surfaces (Dashboard, Ops, Configuration). These are network-gated (Tailscale,
RFC-082 (not in this repository)) and this middleware adds an application-layer gate on top:

- **Access rule (read *and* write):** allow when the request carries a valid **admin session**
  (the shared ``lp_session`` cookie → ``role == admin``) **OR** a valid operator **key**
  (``X-Operator-Key`` matching ``APP_OPERATOR_API_KEY``). Otherwise 403. Either credential grants
  access, so browser admins use their session and headless automation can use the key.
- **Enforced only when it can be:** the gate activates when platform auth is configured (a session
  secret + per-user data dir) **or** a key is set. On a bare deployment with neither (the legacy
  Tailscale-only posture), the API keeps its prior network-only behavior — no lockout on upgrade.
- Every *mutating* operator request is appended to the audit log (best-effort).

Consumer routes (``/api/app/*``) have their own auth and are never gated here.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Awaitable, Callable
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from podcast_scraper.server import app_roles, app_sessions
from podcast_scraper.server.app_audit import append_audit
from podcast_scraper.server.app_user_store import get_user

_WRITE_METHODS = {"POST", "PUT", "DELETE", "PATCH"}

#: Operator API base paths — gated for *all* methods (reads included). A request matches when its
#: path equals a base or is a sub-path of it (``/api/jobs`` → ``/api/jobs/enrichment`` too).
_OPERATOR_BASES = (
    "/api/feeds",
    "/api/operator-config",
    "/api/index/rebuild",
    "/api/ops",
    "/api/jobs",
    "/api/scheduled-jobs",
    # Cover the WHOLE /api/enrichment namespace, not just /config — the
    # status/health/metrics/events GETs + the health re-enable POST are operator
    # surface too, and were unguarded (gated only on the internal
    # jobs_api_enabled flag). Whole-codebase review 2026-07-17 (H5).
    "/api/enrichment",
    # A compute job like its sibling /api/index/rebuild, and documented as operator-gated in
    # HTTP_API.md — but it sat outside every base, so only the route's own
    # `require_viewer_access` applied and a CREATOR could start it. Not a write-only base: it
    # rebuilds a derived file, so it keeps the legacy network-only posture on a bare deploy.
    "/api/corpus/topic-clusters/rebuild",
    # The health contract (plan row 37) names components, lease holders and revisions; it is for
    # the fleet's monitor (the read key), never the public edge (H8). /api/health stays open.
    "/api/health/ready",
    # The discovery ranking config (batch 3): Studio's Admin panel writes it on the control
    # plane, the only plane that mounts it (with the feeds API).
    "/api/ranking-config",
    # Who may be affected by an event: an admin's, reads included.
    "/api/attacks",
    # What an installation records as its own, and what concerns it: an admin's, reads included.
    "/api/assets",
    # The ontology, the loaded datasets and what they state: an admin's, as the two above are
    # (operator, 2027-01-01). Search's "known things" is then an admin's too.
    "/api/knowledge",
    # The same entities as the graph's reference layer: one preset of an API that is otherwise
    # every signed-in person's.
    "/api/graph/presets/slice.reference",
    # What that layer serves is the ontology: its types and the modules that declare them.
    "/api/graph/reference",
)


#: Bases gated for WRITE methods ONLY — their GETs are consumer surface that must stay open.
#: ``/api/corpus/episodes`` is the Library list (consumer GET); ``DELETE .../episodes/{id}`` and
#: ``DELETE /api/corpus/runs/{id}`` are the operator rollback endpoints (corpus_rollback.py). A
#: blanket prefix gate would lock the consumer Library out, so gate these on write only.
_OPERATOR_WRITE_BASES = (
    "/api/corpus/runs",
    "/api/corpus/episodes",
)


def _matches_base(path: str, bases: tuple[str, ...]) -> bool:
    return any(path == base or path.startswith(base + "/") for base in bases)


def is_operator_path(path: str) -> bool:
    """True for any request (read or write) to an operator API endpoint."""
    return _matches_base(path, _OPERATOR_BASES)


def is_operator_write(method: str, path: str) -> bool:
    """True for mutating requests to operator endpoints (drives audit + back-compat callers)."""
    method_up = method.upper()
    if method_up not in _WRITE_METHODS:
        return False
    return is_operator_path(path) or _matches_base(path, _OPERATOR_WRITE_BASES)


#: HMAC label of the GET-only operator key. MUST equal the label deploy-player.yml stages the key
#: with (``operator-read-v1``), or the derived key and the staged one disagree.
READ_KEY_LABEL = b"operator-read-v1"


def derived_read_key(operator_key: str) -> str:
    """The GET-only key derived from the operator key: ``HMAC-SHA256(key, READ_KEY_LABEL)``.

    An api that holds the WRITE key can compute the read key itself, so no second secret has to be
    staged for it. The operator api (compose-api) holds the write key and no read key; obs holds
    only the read key, staged by deploy-player.yml from the same write key — so obs's read probes
    (/api/jobs, /api/enrichment/*, /api/ops/cache-stats) were 403 there (prod, 2026-10-03).
    """
    return hmac.new(operator_key.encode(), READ_KEY_LABEL, hashlib.sha256).hexdigest()


def _valid_key(request: Request, key: str) -> bool:
    """True when a configured operator key matches the request's ``X-Operator-Key`` header."""
    return bool(key) and hmac.compare_digest(request.headers.get("x-operator-key", ""), key)


def _admin_session_user_id(request: Request, secret: str, data_dir: object) -> str | None:
    """The user id when the session cookie resolves to an enabled ``admin`` user, else ``None``.

    Returns the id, not a bool, so the audit can record WHO made an operator change.
    """
    if not secret or data_dir is None:
        return None
    payload = app_sessions.verify(request.cookies.get(app_sessions.SESSION_COOKIE), secret)
    user_id = payload.get("user_id") if payload else None
    if not user_id:
        return None
    user = get_user(Path(str(data_dir)), str(user_id))
    if user is not None and not user.disabled and app_roles.is_admin(user.role):
        return str(user_id)
    return None


def _is_admin_session(request: Request, secret: str, data_dir: object) -> bool:
    """True when the request's session cookie resolves to an enabled ``admin`` user."""
    return _admin_session_user_id(request, secret, data_dir) is not None


class OperatorWriteGuard(BaseHTTPMiddleware):
    """Admin-session-or-key gate + audit for the operator API (RFC-082 (not in this
    repository); #1128)."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Gate operator reads+writes on admin-session-or-key (when enforceable); audit writes."""
        path = request.url.path
        is_write = request.method.upper() in _WRITE_METHODS
        # Write-only bases (corpus rollback DELETEs) are operator surface for writes only — their
        # sibling GETs (e.g. /api/corpus/episodes Library list) must stay open to consumers.
        destructive_write = is_write and _matches_base(path, _OPERATOR_WRITE_BASES)
        if not (is_operator_path(path) or destructive_write):
            return await call_next(request)

        state = request.app.state
        key = getattr(state, "operator_api_key", "") or ""
        read_key = getattr(state, "operator_read_key", "") or (derived_read_key(key) if key else "")
        secret = getattr(state, "session_secret", "") or ""
        data_dir = getattr(state, "app_data_dir", None)
        audit_path = getattr(state, "audit_path", None)
        base = {"method": request.method, "path": path, "actor": "operator"}

        # Enforce only when a credential could exist: platform auth configured, or a key set.
        enforce = bool(secret and data_dir is not None) or bool(key) or bool(read_key)
        # A brand-new DESTRUCTIVE corpus write (rollback DELETE) must FAIL CLOSED even on a bare
        # deploy with no credential configured — unlike the legacy read/operator plane which keeps
        # its network-only posture. Refusing here means a misconfigured box can't be corpus-wiped by
        # anyone who merely reaches the tailnet. (Fable-5 review finding #1.)
        if destructive_write and not enforce:
            append_audit(audit_path, {**base, "outcome": "denied", "reason": "no_credential"})
            return JSONResponse(
                status_code=403,
                content={"detail": "Operator credential required for corpus mutation."},
            )
        # The read key (APP_OPERATOR_READ_KEY) opens operator READS only: a monitor can list jobs
        # but can never start, cancel or delete anything with it.
        read_ok = not is_write and _valid_key(request, read_key)
        # WHO, not just whether. The audit used to record `actor: "operator"` for every write, so
        # a feeds.spec rewrite or a rollback could not be traced to a person or a key.
        key_ok = _valid_key(request, key)
        admin_id = None if key_ok else _admin_session_user_id(request, secret, data_dir)
        if key_ok:
            who: dict[str, object] = {"via": "operator_key"}
        elif read_ok:
            who = {"via": "operator_read_key"}
        elif admin_id is not None:
            who = {"via": "admin_session", "by": admin_id}
        else:
            who = {"via": "none"}
        if enforce and not (key_ok or read_ok or admin_id is not None):
            if is_write:
                append_audit(audit_path, {**base, **who, "outcome": "denied"})
            return JSONResponse(status_code=403, content={"detail": "Admin access required."})

        if is_write:
            append_audit(audit_path, {**base, **who, "outcome": "allowed", "enforced": enforce})
        # Handed to the route, so a route that audits its own before/after (operator overrides)
        # records the same WHO without re-deriving it.
        request.state.operator_who = who
        return await call_next(request)
