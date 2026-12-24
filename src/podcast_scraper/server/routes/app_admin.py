"""Admin user-management routes for the platform (#1128).

Admin-only CRUD over the shared identity store (``app_user_store``) — the surface the viewer's
Admin → Users view drives. Every route depends on :func:`get_admin_user` (403 for non-admins) and
every mutation is appended to the audit log. A **self-lockout guard** prevents an admin from
demoting, deactivating, or deleting their own account (so the platform can't be locked out of
administration).

Auth/session is the *same* mechanism the Learning Player uses; the viewer reuses it via
the shared ``lp_session`` cookie. Mounted at the ``/api/app`` prefix alongside ``app_auth``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from podcast_scraper.extensions import plan_feature_catalogue
from podcast_scraper.server import (
    app_access_store,
    app_plan_store,
    app_plans,
    app_release_store,
    app_roles,
)
from podcast_scraper.server.app_access import AccessPolicy
from podcast_scraper.server.app_audit import append_audit
from podcast_scraper.server.app_user_store import (
    create_user,
    get_user,
    list_users,
    set_disabled,
    set_mcp_access,
    set_plan,
    set_role,
    User,
    user_id_for,
)
from podcast_scraper.server.routes.app_auth import (
    _oauth_event,
    delete_user_account,
    get_admin_user,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["app-admin"])


class UserOut(BaseModel):
    """A user as seen by the admin surface."""

    user_id: str
    email: str
    name: str
    role: str
    disabled: bool
    provider: str
    mcp_access: bool = False
    #: The STORED plan (RFC-142); an admin's effective plan is premium whatever this says.
    plan: str = app_plans.PREMIUM


class CreateUserBody(BaseModel):
    """Pre-provision a user with a chosen role (local-first; mock identity)."""

    email: str = Field(..., min_length=1)
    name: str = Field(default="")
    role: str = Field(default=app_roles.CREATOR)


class PatchUserBody(BaseModel):
    """Partial update: role, active state, MCP entitlement, plan. Omitted fields untouched."""

    role: str | None = None
    disabled: bool | None = None
    mcp_access: bool | None = None
    plan: Literal["free", "premium"] | None = None


def _data_dir(request: Request) -> Path:
    raw = getattr(request.app.state, "app_data_dir", None)
    if raw is None:
        raise HTTPException(status_code=503, detail="User store is not configured.")
    return Path(raw)


def _audit(request: Request, **record: object) -> None:
    append_audit(getattr(request.app.state, "audit_path", None), record)


def _out(user: User) -> UserOut:
    return UserOut(
        user_id=user.user_id,
        email=user.email,
        name=user.name,
        role=user.role,
        disabled=user.disabled,
        provider=user.provider,
        mcp_access=user.mcp_access,
        plan=user.plan,
    )


@router.get("/admin/users", response_model=list[UserOut])
def admin_list_users(request: Request, admin: User = Depends(get_admin_user)) -> list[UserOut]:
    """List every platform user (admin-only)."""
    return [_out(u) for u in list_users(_data_dir(request))]


@router.post("/admin/users", response_model=UserOut, status_code=201)
def admin_create_user(
    body: CreateUserBody, request: Request, admin: User = Depends(get_admin_user)
) -> UserOut:
    """Pre-provision a user with a role. 409 if that identity already exists, 422 on a bad role."""
    if not app_roles.is_role(body.role):
        raise HTTPException(status_code=422, detail=f"Unknown role: {body.role!r}.")
    data_dir = _data_dir(request)
    provider, subject = "mock", f"admin-created:{body.email.strip().lower()}"
    uid = user_id_for(provider, subject)
    if get_user(data_dir, uid) is not None:
        raise HTTPException(status_code=409, detail="A user with that email already exists.")
    user = create_user(
        data_dir,
        provider=provider,
        subject=subject,
        email=body.email.strip(),
        name=body.name.strip() or body.email.strip(),
        role=body.role,
    )
    _audit(
        request,
        action="admin.user.create",
        by=admin.user_id,
        user=uid,
        role=user.role,
        plan=user.plan,
    )
    return _out(user)


@router.patch("/admin/users/{user_id}", response_model=UserOut)
def admin_patch_user(
    user_id: str,
    body: PatchUserBody,
    request: Request,
    admin: User = Depends(get_admin_user),
) -> UserOut:
    """Change a user's role, active state, MCP entitlement or plan (admin-only,
    self-lockout-guarded; a plan locks nobody out, so it may be set on oneself)."""
    data_dir = _data_dir(request)
    user = get_user(data_dir, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="No such user.")
    is_self = user_id == admin.user_id

    if body.role is not None:
        if not app_roles.is_role(body.role):
            raise HTTPException(status_code=422, detail=f"Unknown role: {body.role!r}.")
        if is_self and not app_roles.is_admin(body.role):
            raise HTTPException(status_code=400, detail="You cannot remove your own admin role.")
        if app_roles.normalize_role(body.role) != user.role:
            set_role(data_dir, user_id, body.role)
            _audit(
                request,
                action="admin.user.role",
                by=admin.user_id,
                user=user_id,
                role=app_roles.normalize_role(body.role),
            )

    if body.disabled is not None:
        if is_self and body.disabled:
            raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")
        if bool(body.disabled) != user.disabled:
            set_disabled(data_dir, user_id, body.disabled)
            _audit(
                request,
                action="admin.user.disabled",
                by=admin.user_id,
                user=user_id,
                disabled=bool(body.disabled),
            )

    if body.mcp_access is not None and bool(body.mcp_access) != user.mcp_access:
        set_mcp_access(data_dir, user_id, body.mcp_access)
        _audit(
            request,
            action="admin.user.mcp_access",
            by=admin.user_id,
            user=user_id,
            mcp_access=bool(body.mcp_access),
        )

    if body.plan is not None and body.plan != user.plan:
        set_plan(data_dir, user_id, body.plan)
        _audit(request, action="admin.user.plan", by=admin.user_id, user=user_id, plan=body.plan)

    updated = get_user(data_dir, user_id)
    assert updated is not None  # we hold no lock, but the user was just present
    return _out(updated)


@router.delete("/admin/users/{user_id}", status_code=204)
def admin_delete_user(
    user_id: str, request: Request, admin: User = Depends(get_admin_user)
) -> None:
    """Hard-delete a user (admin-only). An admin cannot delete their own account."""
    if user_id == admin.user_id:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    data_dir = _data_dir(request)
    target = get_user(data_dir, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="No such user.")
    # The SAME purge as self-service deletion (#2273): it used to remove only `users/<id>/`, leaving
    # the person's address in every outbox envelope and their MCP grants live.
    result = delete_user_account(request, target)
    _audit(request, action="admin.user.delete", by=admin.user_id, user=user_id)
    _oauth_event("account_deleted", initiated_by="admin", **result)


class AccessPolicyOut(BaseModel):
    """The sign-in access policy as the admin surface sees it."""

    mode: str
    allowed_emails: list[str]
    allowed_domains: list[str]
    #: False when no policy file exists yet and the env policy is in force. Worth surfacing: it is
    #: the difference between "nobody has set this" and "someone set exactly this".
    persisted: bool


class AccessPolicyBody(BaseModel):
    """A replacement access policy. Absent lists are treated as empty, not as "leave unchanged"."""

    #: Literal, so a typo 422s instead of being silently coerced. A misspelled mode used to
    #: return 200 with mode `allowlist` — fail-closed, but the caller was told nothing and would
    #: reasonably believe they had opened signup.
    mode: Literal["allowlist", "open"] = "allowlist"
    allowed_emails: list[str] = Field(default_factory=list)
    allowed_domains: list[str] = Field(default_factory=list)


def _policy_out(policy: AccessPolicy | None, *, persisted: bool) -> AccessPolicyOut:
    if policy is None:  # no env policy configured either
        return AccessPolicyOut(
            mode="allowlist", allowed_emails=[], allowed_domains=[], persisted=persisted
        )
    return AccessPolicyOut(
        mode=policy.mode,
        allowed_emails=sorted(policy.allowed_emails),
        allowed_domains=sorted(policy.allowed_domains),
        persisted=persisted,
    )


@router.get("/admin/access-policy", response_model=AccessPolicyOut)
def admin_get_access_policy(
    request: Request, admin: User = Depends(get_admin_user)
) -> AccessPolicyOut:
    """Who may sign in — the persisted policy when there is one, else the startup env policy."""
    data_dir = getattr(request.app.state, "app_data_dir", None)
    persisted = app_access_store.load_policy(data_dir)
    if persisted is not None:
        return _policy_out(persisted, persisted=True)
    return _policy_out(getattr(request.app.state, "access_policy", None), persisted=False)


@router.put("/admin/access-policy", response_model=AccessPolicyOut)
def admin_put_access_policy(
    body: AccessPolicyBody, request: Request, admin: User = Depends(get_admin_user)
) -> AccessPolicyOut:
    """Replace the sign-in access policy. Takes effect on the NEXT sign-in — no redeploy.

    This is a full replacement, not a merge, so it can revoke as well as grant. That makes it
    possible to lock everyone out with one bad call, which is why the guard below exists — the same
    self-lockout protection the user routes have, for the same reason: the platform must not be
    able to lock itself out of its own administration.
    """
    policy = app_access_store.policy_from_dict(body.model_dump())
    # RFC-108 (not in this repository): on the operator-public deployment the allowlist is the ONLY
    # authZ boundary — any signed-in account self-grants `creator` over the operator-read corpus via
    # `?grant=creator` (`app_roles.resolve_login_role`). `app.py` refuses to BOOT that surface under
    # open signup for exactly this reason; without this check the same surface could be opened at
    # runtime through an endpoint, and would then boot again clean because the guard used to read
    # only env.
    if policy.mode == "open" and getattr(request.app.state, "operator_public", False):
        raise HTTPException(
            status_code=400,
            detail=(
                "Open signup is refused on the operator-public surface: it would expose the "
                "operator-read corpus to any authenticated Google account. Use an allowlist."
            ),
        )
    if not policy.is_allowed(admin.email):
        raise HTTPException(
            status_code=400,
            detail=(
                "That policy would lock you out: "
                f"{admin.email} is not permitted by it. Add your own address, or use mode 'open'."
            ),
        )
    # The guard above only protects the CALLER. Another bootstrap admin can still be excluded, and
    # being on APP_ADMIN_EMAILS does not get you past the sign-in gate — the policy is checked
    # first. Refusing would make one admin unable to manage the list without the others, so this
    # warns rather than blocks, and the audit entry below names who was dropped.
    shut_out = sorted(
        e
        for e in getattr(request.app.state, "admin_emails", frozenset())
        if not policy.is_allowed(e)
    )
    if shut_out:
        logger.warning(
            "access policy written by %s excludes bootstrap admin(s) %s — they will not be able "
            "to sign in again once their current session expires",
            admin.email,
            ", ".join(shut_out),
        )
    data_dir = _data_dir(request)
    before = app_access_store.effective_policy(
        data_dir, getattr(request.app.state, "access_policy", None)
    )
    saved = app_access_store.save_policy(data_dir, policy)
    # The ADDRESSES, not counts. "3 emails -> 2 emails" cannot answer "who did we just cut off",
    # which is the only question anyone asks this log after an access incident.
    _audit(
        request,
        action="admin.access_policy.replace",
        by=admin.user_id,
        mode=saved.mode,
        was_mode=before.mode if before is not None else None,
        allowed_emails=sorted(saved.allowed_emails),
        allowed_domains=sorted(saved.allowed_domains),
        removed_emails=sorted(before.allowed_emails - saved.allowed_emails) if before else [],
        added_emails=sorted(saved.allowed_emails - before.allowed_emails) if before else [],
    )
    return _policy_out(saved, persisted=True)


# --- The free plan's policy (RFC-142) -----------------------------------------------------------


class PlanFeatureOut(BaseModel):
    """One feature an installed extension lets the free plan be given."""

    id: str
    label: str
    requires: list[str]


class PlanPolicyOut(BaseModel):
    """What the free plan has, the plan of a new account, and the features there are."""

    free_features: list[str]
    default_plan: str
    #: False while no row exists: the defaults apply.
    persisted: bool
    features: list[PlanFeatureOut]


class PlanPolicyBody(BaseModel):
    """A replacement policy. Both fields are required: an omitted one must not read as empty."""

    #: Raw entries, refused at parsing; the store caps the distinct ids at 100.
    free_features: list[str] = Field(..., max_length=200)
    default_plan: Literal["free", "premium"]


def _plan_policy_out(policy: app_plan_store.PlanPolicy) -> PlanPolicyOut:
    return PlanPolicyOut(
        free_features=list(policy.free_features),
        default_plan=policy.default_plan,
        persisted=policy.persisted,
        features=[
            PlanFeatureOut(id=f.id, label=f.label, requires=list(f.requires))
            for f in plan_feature_catalogue()
        ],
    )


@router.get("/admin/plan-policy", response_model=PlanPolicyOut)
def admin_get_plan_policy(admin: User = Depends(get_admin_user)) -> PlanPolicyOut:
    """What the free plan has and the plan a new account takes (admin only)."""
    return _plan_policy_out(app_plan_store.load_policy())


@router.put("/admin/plan-policy", response_model=PlanPolicyOut)
def admin_put_plan_policy(
    body: PlanPolicyBody, request: Request, admin: User = Depends(get_admin_user)
) -> PlanPolicyOut:
    """Replace the free plan's policy. Applies on the next request; existing accounts keep their
    plan."""
    try:
        previous, saved = app_plan_store.replace_policy(body.free_features, body.default_plan)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _audit(
        request,
        action="admin.plan_policy.replace",
        by=admin.user_id,
        free_features=list(saved.free_features),
        default_plan=saved.default_plan,
        previous_free_features=list(previous.free_features),
        previous_default_plan=previous.default_plan,
    )
    return _plan_policy_out(saved)


# --- Released app version (runtime, no restart) ----------------------------------------------


class ReleaseOut(BaseModel):
    """One app's released version (what its update prompt compares against), and its source."""

    app: str = Field(description="The app id (``player``, later ``news``).")
    version: str | None = Field(
        description="What the server serves now: the override when set, else the deploy default."
    )
    player_version: str | None = Field(
        description="Legacy name for ``version``, kept for clients written before ``app`` existed."
    )
    override: str | None = Field(description="The runtime override (null = none set).")
    deploy_default: str | None = Field(
        description="The deployment's default (``APP_PLAYER_VERSION`` for the player)."
    )


class ReleaseBody(BaseModel):
    """The version to set for *app*, or ``null`` to clear its override.

    ``version`` is the field; ``player_version`` is accepted as its legacy name.
    """

    app: str = "player"
    version: str | None = None
    player_version: str | None = None


def _app_id(app: str) -> str:
    if not app_release_store.valid_app_id(app):
        raise HTTPException(status_code=422, detail=f"not an app id: {app!r}")
    return app


def _release_out(request: Request, app: str) -> ReleaseOut:
    override = app_release_store.load_released_version(
        app_release_store.release_dir(request.app.state), app
    )
    st = request.app.state
    if app == app_release_store.PLAYER:
        deploy_default = getattr(st, "player_version", None)
    else:
        deploy_default = (getattr(st, "app_version_defaults", None) or {}).get(app)
    served = override or deploy_default
    return ReleaseOut(
        app=app,
        version=served,
        player_version=served,
        override=override,
        deploy_default=deploy_default,
    )


@router.get("/admin/release", response_model=ReleaseOut)
def admin_get_release(
    request: Request, app: str = "player", admin: User = Depends(get_admin_user)
) -> ReleaseOut:
    """One app's released version, served to its native update prompt (admin only)."""
    return _release_out(request, _app_id(app))


@router.put("/admin/release", response_model=ReleaseOut)
def admin_put_release(
    body: ReleaseBody, request: Request, admin: User = Depends(get_admin_user)
) -> ReleaseOut:
    """Set an app's released version at RUNTIME — no deploy, no restart (operator 2026-10-07).

    For a native-only release: once a build is installable in TestFlight / Play, set its version
    here and every install below it is prompted to update on its next check. ``null`` clears the
    override and the deploy default applies again. Audited, like every admin write.
    """
    app = _app_id(body.app)
    target = app_release_store.release_dir(request.app.state)
    if target is None:
        raise HTTPException(status_code=503, detail="No app data dir configured.")
    # Before ``version`` existed, ``player_version`` was required, so ``{}`` was a 422. Keep it one:
    # a body naming neither field must not silently clear the override.
    if not {"version", "player_version"} & body.model_fields_set:
        raise HTTPException(status_code=422, detail="Body needs `version` (null clears).")
    raw = body.version if "version" in body.model_fields_set else body.player_version
    version = raw.strip() if raw else None
    if version is not None and not app_release_store.valid_player_version(version):
        raise HTTPException(status_code=422, detail="version must be a dotted number, e.g. 1.0.2.")
    before = _release_out(request, app)
    app_release_store.save_released_version(target, version, app)
    after = _release_out(request, app)
    _audit(
        request,
        action="player_release_set" if app == app_release_store.PLAYER else "app_release_set",
        by=admin.user_id,
        app=app,
        before=before.override,
        after=after.override,
    )
    return after
