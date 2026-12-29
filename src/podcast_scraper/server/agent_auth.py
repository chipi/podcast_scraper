"""The agent principal (RFC-143 §4.1): a user's own token, presented by an agent, verified here.

The identity extension registers the verifier (``app.state.agent_bearer_verifier``) and the app
that serves the writes registers their rule (``app.state.agent_write_rules``). Public owns the
types both build against, and the gate in ``get_current_user`` that uses them.

A write is refused unless the rule allows it: a missing rule table, or a route it does not name,
refuses. A write it allows needs the ``mcp:write`` scope and leaves an ``agent_write`` audit line.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Collection, FrozenSet, Literal, Optional

from fastapi import HTTPException, Request

from podcast_scraper.server.app_audit import append_audit

READ_SCOPE = "mcp:read"
WRITE_SCOPE = "mcp:write"
SCOPES: FrozenSet[str] = frozenset({READ_SCOPE, WRITE_SCOPE})

#: Methods that read: an agent principal needs no rule for them.
READ_METHODS: FrozenSet[str] = frozenset({"GET", "HEAD", "OPTIONS"})

WRITE_REFUSED = "agent_write_refused"
WRITE_SCOPE_REQUIRED = "write_scope_required"
#: The details of the refusals this module raises; ``get_optional_user`` lets them through.
REFUSALS: FrozenSet[str] = frozenset({WRITE_REFUSED, WRITE_SCOPE_REQUIRED})


@dataclass(frozen=True)
class AgentGrant:
    """What a verified agent token grants: whose it is, what it is, and what it may do."""

    user_id: str
    kind: Literal["pat", "oauth"]
    #: The PAT's id, or the OAuth client_id.
    credential_id: str
    #: A subset of :data:`SCOPES`.
    scope: FrozenSet[str]
    #: Unix seconds; ``None`` for a token that does not expire.
    expires_at: Optional[int]
    #: An OAuth token's resource; ``None`` for a PAT.
    audience: Optional[str]


#: A raw bearer token to its grant, or ``None`` when it is no live agent token.
AgentVerifier = Callable[[str], Optional[AgentGrant]]
#: The resources an OAuth grant's audience may name (RFC 8707): the platform's MCP resources.
AgentAudiences = Callable[[], Collection[str]]
#: ``(method, route path template)`` to ``"allow"``, ``"deny"``, or ``None`` for a route it does
#: not name.
AgentWriteRule = Callable[[str, str], Optional[Literal["allow", "deny"]]]


def verifier_of(request: Request) -> Optional[AgentVerifier]:
    """The registered verifier, or ``None`` when no extension registered one."""
    return getattr(request.app.state, "agent_bearer_verifier", None)


def agent_principal(request: Request) -> Optional[AgentGrant]:
    """The grant this request was authenticated by, or ``None`` for a session or no user."""
    return getattr(request.state, "agent_principal", None)


def expired(grant: AgentGrant, now: Optional[float] = None) -> bool:
    """Whether the grant's expiry has passed. The verifier refuses an expired token already; this
    holds the line when a verifier does not."""
    return grant.expires_at is not None and grant.expires_at <= (now or time.time())


def _resource(value: Optional[str]) -> str:
    return (value or "").strip().rstrip("/")


def audience_allowed(request: Request, grant: AgentGrant) -> bool:
    """Whether the grant may sign in here: a PAT always (it has no audience); an OAuth grant only
    when its audience is one of the resources the identity extension registered
    (``app.state.agent_allowed_audiences``). An empty audience, a resource no longer registered,
    or no registration at all refuses it."""
    if grant.kind == "pat":
        return True
    allowed_of: Optional[AgentAudiences] = getattr(
        request.app.state, "agent_allowed_audiences", None
    )
    audience = _resource(grant.audience)
    if allowed_of is None or not audience:
        return False
    return audience in {_resource(a) for a in allowed_of()}


def route_template(request: Request) -> str:
    """The matched route's path template (``/api/app/me/history/{episode_id}``), not the URL.

    A request with no matched route has no template, and its URL path names no rule's row, so its
    write is refused."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else request.url.path


def check_agent_write(request: Request, grant: AgentGrant) -> None:
    """Refuse an agent's write that the rule does not allow, or that its scope does not cover;
    audit the rest. A read passes untouched."""
    method = request.method.upper()
    if method in READ_METHODS:
        return
    rule: Optional[AgentWriteRule] = getattr(request.app.state, "agent_write_rules", None)
    route = route_template(request)
    if rule is None or rule(method, route) != "allow":
        raise HTTPException(status_code=403, detail=WRITE_REFUSED)
    if WRITE_SCOPE not in grant.scope:
        raise HTTPException(status_code=403, detail=WRITE_SCOPE_REQUIRED)
    append_audit(
        getattr(request.app.state, "audit_path", None),
        {
            "event": "agent_write",
            "user_id": grant.user_id,
            "kind": grant.kind,
            "credential_id": grant.credential_id,
            "method": method,
            "route": route,
            "path": request.url.path,
        },
    )
