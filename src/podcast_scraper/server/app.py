"""FastAPI application factory for the Workbench API."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Callable, cast

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

from podcast_scraper import __version__, read_hooks
from podcast_scraper.db.intents import ScopeTooBroad
from podcast_scraper.extensions import load_extensions, run_app_configured, run_server_started
from podcast_scraper.server import app_access_store, app_review_signin, app_roles, catalog_cache
from podcast_scraper.server.app_access import policy_from_env
from podcast_scraper.server.app_csrf import CrossSiteWriteGuard
from podcast_scraper.server.app_oauth import providers_from_env
from podcast_scraper.server.app_operator_guard import OperatorWriteGuard
from podcast_scraper.server.app_user_seed import seed_from_env
from podcast_scraper.server.build_wait import BuildWaitMiddleware
from podcast_scraper.server.files_listener_guard import FilesListenerGuard
from podcast_scraper.server.pathutil import CorpusPathRequestError
from podcast_scraper.server.pipeline_job_registry import JobRegistryBusy, JobStoreNotConfigured
from podcast_scraper.server.routes import (
    app_admin,
    app_auth,
    app_graph_events,
    app_og,
    app_profile,
    app_user_preferences,
    artifacts,
    attacks,
    canonical_insights,
    corpus_binary,
    corpus_coverage,
    corpus_digest,
    corpus_enrichments,
    corpus_item_document,
    corpus_library,
    corpus_media,
    corpus_metrics,
    corpus_news,
    corpus_rollback,
    corpus_text_file,
    enrichment as enrichment_route,
    enrichment_config as enrichment_config_route,
    facts,
    feed_audience,
    feed_overrides,
    feeds,
    graph as graph_routes,
    health,
    index_rebuild,
    index_stats,
    internal_jobs,
    internal_outbox,
    jobs,
    knowledge,
    llm_gateway,
    operator_config,
    ops,
    query_activity,
    ranking_config as ranking_config_route,
    relational,
    resilience as resilience_routes,
    scheduled_jobs as scheduled_jobs_route,
    search,
    usage as usage_routes,
    version,
)
from podcast_scraper.server.spa import SpaStaticFiles
from podcast_scraper.utils.access_log import AccessLogMiddleware

logger = logging.getLogger(__name__)

#: Per-route request latency buckets (seconds), up to the slowest routes prod has shown.
ROUTE_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


def _env_truthy(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")


#: Compress responses in this process, for a server with no proxy in front. Off by default: a
#: proxy that encodes (Caddy, nginx) does it outside the Python process, which is CPU-bound.
ENV_GZIP = "PODCAST_SERVE_GZIP"


def _install_compression(app: FastAPI) -> None:
    """gzip a client that accepts it, when :data:`ENV_GZIP` is set. Starlette leaves audio,
    images, fonts, event streams, ranged (206) and already-encoded responses as they are."""
    if _env_truthy(ENV_GZIP):
        app.add_middleware(GZipMiddleware, minimum_size=1024)


def serve_feature_kwargs_from_environ() -> dict[str, bool | str | None]:
    """Flags for ``create_app`` derived from ``PODCAST_SERVE_*`` (used by uvicorn --reload)."""
    raw_cfg = os.environ.get("PODCAST_SERVE_CONFIG_FILE", "").strip()
    return {
        "enable_feeds_api": _env_truthy("PODCAST_SERVE_ENABLE_FEEDS_API"),
        "enable_operator_config_api": _env_truthy("PODCAST_SERVE_ENABLE_OPERATOR_CONFIG_API"),
        "enable_jobs_api": _env_truthy("PODCAST_SERVE_ENABLE_JOBS_API"),
        "operator_config_file": raw_cfg or None,
    }


def _configure_platform_auth(app: FastAPI, resolved_output: Path | None) -> None:
    """Set consumer-platform auth/session state from env (#1063).

    Auth stays inert until a session secret + OAuth creds are configured — the routes
    return 401/503 otherwise. Per-user data lives under ``APP_DATA_DIR`` (or
    ``<corpus>/.app``), kept outside the shared corpus tree.
    """
    app.state.session_secret = os.environ.get("APP_SESSION_SECRET", "")
    app.state.session_cookie_secure = _env_truthy("APP_SESSION_COOKIE_SECURE")
    raw = os.environ.get("APP_DATA_DIR", "").strip()
    if raw:
        app.state.app_data_dir = Path(raw).expanduser().resolve()
    elif resolved_output is not None:
        app.state.app_data_dir = resolved_output / ".app"
    else:
        app.state.app_data_dir = None
    # The released-version file may live in a dir shared with the other stack (#2296).
    raw_release = os.environ.get("APP_RELEASE_DIR", "").strip()
    app.state.app_release_dir = Path(raw_release).expanduser().resolve() if raw_release else None
    # Every configured provider (#2275); the primary is the first and stays `oauth_provider`, which
    # everything that predates multi-provider sign-in (health, tests) reads.
    app.state.oauth_providers = providers_from_env()
    app.state.oauth_provider = next(iter(app.state.oauth_providers.values()), None)
    app.state.access_policy = policy_from_env()
    app.state.admin_emails = app_roles.admin_emails_from_env()
    # The store reviewer's code sign-in; None (the route answers 404) unless both values are set.
    app.state.review_signin = app_review_signin.review_signin_from_env()
    # Seed a fixed dev roster (1 admin / 2 creators / 2 listeners, mock identities) when
    # APP_SEED_USERS_FILE is set — so a fresh local platform has known users in the admin surface.
    seed_from_env(app.state.app_data_dir)
    # Personalized discovery ranking (#1098) — OFF by default; the discovery feed
    # falls back to recency until this toggle is flipped (gated until the score is tuned).
    app.state.personalized_ranking = _env_truthy("APP_PERSONALIZED_RANKING")
    # Derived interests (#1139) — when ON (and personalization is on), discovery also ranks by
    # interests inferred from what the user has heard/captured, not just explicit follows. OFF by
    # default so explicit-only stays the baseline until the derived signal is tuned.
    app.state.derived_interests = _env_truthy("APP_DERIVED_INTERESTS")
    # Momentum knobs (config block; see MomentumConfig.from_dict). Only the trend
    # inclusion floor is env-exposed today: a tiny corpus (e.g. the e2e validation fixture) can't
    # clear a "3 mentions in the recent window" floor, so trending rails would render empty — set
    # APP_MOMENTUM_MIN_TOTAL=1 there. Unset → the packaged default (3), correct for a real corpus.
    _mom_min = os.environ.get("APP_MOMENTUM_MIN_TOTAL", "").strip()
    # Moments (operator 2026-10-10): which moments play and how many. Every knob is overridable
    # with APP_MOMENTS_CONFIG (JSON), so tuning after feedback needs no app release.
    from podcast_scraper.server.app_moments import MomentsConfig

    app.state.moments_config = MomentsConfig.from_env()
    app.state.momentum_config = (
        {"trend": {"min_total": int(_mom_min)}} if _mom_min.isdigit() else None
    )
    app.state.operator_api_key = os.environ.get("APP_OPERATOR_API_KEY", "")
    # GET-only operator credential (obs read probes); never accepted for a write.
    app.state.operator_read_key = os.environ.get("APP_OPERATOR_READ_KEY", "")
    # Shared token for the internal outbox seam (#1415, RFC-110 §2) — the infra delivery worker
    # authenticates with it over the tailnet. Empty → the /internal/outbox endpoints 503 (disabled).
    app.state.internal_outbox_token = os.environ.get("INTERNAL_OUTBOX_TOKEN", "")
    # Public VAPID key for Web Push (RFC-110 §6). The private half lives with the infra worker; the
    # browser needs this public half to subscribe. Empty → GET /api/app/push/vapid-key 503s.
    app.state.vapid_public_key = os.environ.get("APP_VAPID_PUBLIC_KEY", "")
    # The CURRENT released player-app version, set by the player deploy to match the SPA build's
    # `__APP_VERSION__` (learning-player package). Distinct from the backend `code_version` — the
    # two are versioned independently, so the native update check compares this like-to-like. Empty
    # → /api/health reports null and the client skips the check (wave-I.6).
    app.state.player_version = os.environ.get("APP_PLAYER_VERSION", "") or None
    app.state.audit_path = (
        (app.state.app_data_dir / "audit.jsonl") if app.state.app_data_dir is not None else None
    )


def _open_app_database(app: FastAPI) -> None:
    """Open the process's database engines at start, but only when a database URL is configured.

    A server without one (the control-plane api, which never touches the users store) keeps
    starting; engines otherwise open lazily on first use, and a store call with no URL raises the
    named configuration error. With a URL, an unreachable or un-migrated database fails the start
    (ADR-169). Prod migrates in its own step, never here. The ``corpus_ro`` engine opens the same
    way from its own URL, so a server with only that URL (the control-plane api) starts on it alone.
    """
    from podcast_scraper.db.settings import corpus_is_configured, is_configured

    if is_configured():
        from podcast_scraper.db import init_engines

        init_engines()
    if corpus_is_configured():
        from podcast_scraper.db import init_corpus_engine

        init_corpus_engine()


def _default_static_dir() -> Path | None:
    """Built SPA assets under ``web/workbench/dist`` (repo root relative to this file)."""
    repo_root = Path(__file__).resolve().parents[3]
    dist = repo_root / "web" / "workbench" / "dist"
    return dist if dist.is_dir() else None


# Operator/read ``/api/*`` routers — mounted only when NOT app-only (#1163).
_OPERATOR_READ_ROUTES = (
    resilience_routes,
    usage_routes,
    artifacts,
    index_stats,
    index_rebuild,
    search,
    relational,
    graph_routes,
    query_activity,
    corpus_library,
    canonical_insights,
    corpus_news,
    corpus_binary,
    corpus_media,
    corpus_text_file,
    corpus_item_document,
    corpus_metrics,
    corpus_coverage,
    corpus_digest,
    corpus_enrichments,
    # What datasets state. Not in the public operator set until its reads are classified there.
    knowledge,
    # Facts read from texts, who is at risk by an attack, and an admin's word on both: writes, so
    # never in the public set.
    facts,
    attacks,
    ops,
    llm_gateway,
    # Destructive operator rollback (DELETE runs/episodes) — tailnet operator plane only, gated by
    # the OperatorWriteGuard middleware (X-Operator-Key / admin session) + a typed confirm token.
    # Deliberately NOT in _OPERATOR_PUBLIC_READ_ROUTES (mutates) and NOT mounted on the player.
    corpus_rollback,
)
# RFC-108 (not in this repository): the CURATED subset of operator-read routers safe for the PUBLIC
# operator surface (the operator host). This is ``_OPERATOR_READ_ROUTES`` MINUS the ones
# that mutate / control:
#   - ``index_rebuild`` (rebuilds the index — compute/write)
#   - ``ops`` (operational controls)
#   - ``resilience_routes`` (carries POST ``/api/ops/resilience/reset`` — a reset)
#   - ``facts``, ``attacks`` (an admin's decisions are writes)
#   - ``knowledge`` (reads only, but a dataset's licence is judged for one deployment: it joins
#     the public set by a decision, not by default)
# Those stay on the tailnet-only operator serve. Everything kept here is read-only (the
# remaining POST routes are POST-for-query: search/compare, corpus resolve, topics/timeline
# — they compute + return, they do not mutate). Mounted with a router-level ≥creator gate.
# A new operator-read router MUST be consciously classified here (audit its non-GET routes).
_OPERATOR_PUBLIC_READ_ROUTES = (
    usage_routes,
    artifacts,
    index_stats,
    search,
    relational,
    graph_routes,
    query_activity,
    corpus_library,
    canonical_insights,
    corpus_news,
    corpus_binary,
    corpus_media,
    corpus_text_file,
    corpus_item_document,
    corpus_metrics,
    corpus_coverage,
    corpus_digest,
    corpus_enrichments,
)
# Consumer Learning Platform API: slug-addressed routes under their own
# ``/api/app`` namespace, auth-gated (#1063/#1066). Always mounted. These are the platform's own:
# sign-in, accounts, preferences, profile and the graph-event log the operator viewer also uses.
# The player's routes come from its extension (ADR-168).
_APP_ROUTES = (
    app_auth,
    app_admin,
    app_graph_events,
    app_user_preferences,
    app_profile,
)


def _mount_api_routers(app: FastAPI, *, app_only: bool, operator_public: bool = False) -> None:
    """Mount HTTP routers. ``health`` + the consumer ``/api/app/*`` plane always mount.

    Three serve postures for the operator/read ``/api/*`` plane:

    - **full** (tailnet operator, default): all ``_OPERATOR_READ_ROUTES``, **ungated** —
      tailnet privacy is the gate.
    - **app_only** (public player, #1163 / ADR-116): none of them — low-privilege backend.
    - **operator_public** (RFC-108 (not in this repository), public operator surface): only the
      CURATED ``_OPERATOR_PUBLIC_READ_ROUTES`` subset, each mounted with a **router-level ≥creator
      gate** (``require_viewer_access``). ``index_rebuild`` / ``ops`` are NOT mounted here.
    """
    app.include_router(health.router, prefix="/api")
    app.include_router(version.router, prefix="/api")
    # The player's public edge proxies only /api/app/*, so the same route is reachable there.
    app.include_router(version.router, prefix="/api/app", include_in_schema=False)
    if operator_public:
        gate = [Depends(app_auth.require_viewer_access)]
        for module in _OPERATOR_PUBLIC_READ_ROUTES:
            app.include_router(module.router, prefix="/api", dependencies=gate)
    elif not app_only:
        for module in _OPERATOR_READ_ROUTES:
            app.include_router(module.router, prefix="/api")
    # /api/health's graph_api: the graph routes are in both operator sets, never the player's.
    app.state.graph_api_enabled = operator_public or not app_only
    for module in _APP_ROUTES:
        app.include_router(module.router, prefix="/api/app")
    # Public OG-card images (#2036): served at /og/{kind}/{id}.png, UNAUTHENTICATED (unfurl bots
    # carry no session) and OUTSIDE /api/app. Registered before the static mount so it wins.
    app.include_router(app_og.router)
    # The internal delivery-outbox seam (#1415) — service-to-service, token-gated, tailnet-only.
    app.include_router(internal_outbox.router, prefix="/internal")
    _mount_extension_routers(app, app_only=app_only, operator_public=operator_public)


def _mount_extension_routers(app: FastAPI, *, app_only: bool, operator_public: bool) -> None:
    """Stage routers (the in-tree ones first, ``read_hooks.builtin_routers``), then those of
    installed extensions (ADR-168), under the same serve postures as the core.

    Operator-plane routers follow ``_OPERATOR_READ_ROUTES``: none on the player, the gated curated
    set on the public operator surface (only those marked ``operator_public``), all of them on the
    tailnet operator serve.
    """
    mounts = [*read_hooks.builtin_routers()]
    mounts += [mount for ext in load_extensions() for mount in ext.routers()]
    advertised: set[str] = set()
    for mount in mounts:
        if mount.plane != "operator":
            app.include_router(mount.router, prefix=mount.prefix)
        elif operator_public:
            if not mount.operator_public:
                continue
            gate = [Depends(app_auth.require_viewer_access)]
            app.include_router(mount.router, prefix=mount.prefix, dependencies=gate)
        elif not app_only:
            app.include_router(mount.router, prefix=mount.prefix)
        else:
            continue
        advertised.update(mount.advertises)
    # /api/health reports a stage router's flags from this set (true only when mounted here).
    app.state.stage_routes_advertised = frozenset(advertised)


# Shared with the MCP server (podcast_scraper.utils.access_log); the old name stays for callers.
_AccessLogMiddleware = AccessLogMiddleware


#: Query parameters whose VALUE must never reach a log line. `token` is the magic-link credential
#: (#2272): single-use, but its payload is base64 for the recipient's address, and a token refused
#: at verify (allowlist) is NOT consumed, so a logged one stays live.
_SECRET_QUERY = re.compile(r"(?i)\b(token)=([^&\s]+)")


class _RedactSecretQuery(logging.Filter):
    """Redact credential values from uvicorn's access log (`"GET /path?token=… HTTP/1.1" 307`).

    Our own `_AccessLogMiddleware` logs the path WITHOUT the query, but uvicorn's access logger logs
    the full request target, and prod shipped those lines off the box (5,850 from player-api-1 in
    one day, measured 2026-10-03). Without this every magic-link verify would put a usable sign-in
    token — and, base64-encoded inside it, the address the flow is built never to log — into
    VictoriaLogs. ``serve`` runs uvicorn with ``access_log=False`` since 2026-10-15; the filter
    stays as the backstop for a uvicorn started any other way.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple):
            record.args = tuple(
                _SECRET_QUERY.sub(r"\1=<redacted>", a) if isinstance(a, str) else a for a in args
            )
        elif isinstance(record.msg, str):
            record.msg = _SECRET_QUERY.sub(r"\1=<redacted>", record.msg)
        return True


_REDACT_FILTER = _RedactSecretQuery()


def _install_access_logging(app: FastAPI) -> None:
    """Attach the trace-correlated request access log (ADR-119, G1). See _AccessLogMiddleware."""
    app.add_middleware(_AccessLogMiddleware)
    # Idempotent: several apps can be created in one process (tests, reload).
    uv_access = logging.getLogger("uvicorn.access")
    if _REDACT_FILTER not in uv_access.filters:
        uv_access.addFilter(_REDACT_FILTER)


def _start_dev_metrics_pusher() -> None:
    """Start the dev-only metrics push (no-op unless PODCAST_METRICS_PUSH_URL is set)."""
    try:
        from ..obs.dev_push import start_metrics_pusher

        start_metrics_pusher()
    except Exception:  # noqa: BLE001 — telemetry must never break the app
        logger.debug("dev metrics pusher not started", exc_info=True)


#: The env sign-in list (app_access.policy_from_env): the policy only while no row is saved.
_ENV_POLICY_VARS = ("APP_SIGNUP_MODE", "APP_ALLOWED_EMAILS", "APP_ALLOWED_DOMAINS")


def _guard_env_policy_shadowed(data_dir: Path | None) -> None:
    """Refuse to boot with an env sign-in list that a saved ``access_policy`` row overrides.

    The row decides sign-in once it exists (``app_access_store.effective_policy``); the env list
    then decides nothing, yet it stays in ``.env.player`` where it reads as the list. Reading that
    copy on 2026-12-22 told the operator two beta users had been removed when they never were
    (prod audit fix #24). Without a row the env list is still the policy, so it is left alone.
    """
    set_vars = [v for v in _ENV_POLICY_VARS if os.environ.get(v, "").strip()]
    if not set_vars or app_access_store.load_policy(data_dir) is None:
        return
    raise RuntimeError(
        f"{', '.join(set_vars)} set, but the saved access policy (the plane's access_policy row) "
        "decides sign-in, so the env list is ignored and would be read as the list. Remove "
        f"{', '.join(set_vars)} from the environment; GET /api/app/admin/access-policy shows the "
        "list in force."
    )


def _guard_operator_public_open_signup(operator_public: bool, data_dir: Path | None = None) -> None:
    """RFC-108 (not in this repository) hardening: the operator-public viewer self-grants
    ``creator`` via its ``?grant=creator`` login hint, so the email allowlist is the ONLY authZ
    boundary on the operator-read corpus. ``APP_SIGNUP_MODE=open`` drops that boundary and
    would expose the corpus to any authenticated Google account — refuse to boot rather than
    silently serve it wide open (one env flip should not open the whole surface).

    Checks the EFFECTIVE policy, not just env (#2190). The runtime policy file overrides env at
    sign-in, so a persisted ``mode: open`` opens this surface exactly as the env flag would — and
    would survive a restart unnoticed if this guard only ever read the environment.
    """
    if not operator_public:
        return
    persisted = app_access_store.load_policy(data_dir)
    policy = persisted if persisted is not None else policy_from_env()
    if policy is None or policy.mode != "open":
        return
    # Name the SOURCE. The two have different fixes, and "set APP_SIGNUP_MODE=allowlist" sends
    # someone on a long detour when the env var already says allowlist and a persisted policy
    # file is overriding it.
    if persisted is not None:
        source = "the persisted access policy (the plane's access_policy row)"
        fix = "PUT an allowlist policy to /api/app/admin/access-policy, or delete that row."
    else:
        source = "APP_SIGNUP_MODE=open"
        fix = "Set APP_SIGNUP_MODE=allowlist with APP_ALLOWED_EMAILS."
    raise RuntimeError(
        f"PODCAST_SERVE_OPERATOR_PUBLIC=1 with open signup, from {source}, would expose the "
        f"operator-read corpus to any authenticated Google account. {fix}"
    )


def _init_api_otel() -> None:
    """o11y P2: give the API surface a TracerProvider (the pipeline CLI already does this).

    Without it, API-originated errors/events carry no ``trace_id``, so Sentry↔trace and event↔trace
    correlation were permanently ``"-"`` for the server. True no-op unless ``OTEL_TRACES_EXPORTER``
    asks for it; never blocks API startup.
    """
    try:
        from podcast_scraper.utils.otel_init import init_otel

        init_otel(default_service_name="podcast-api")
    except Exception:  # pragma: no cover - never block API startup on tracing
        pass


def _start_background_services(app: FastAPI) -> list[Callable[[], None]]:
    """Start the extensions' server hooks and the memory watchdog; return their stop callbacks.

    Module-level, like the queue sweeper, so its branches don't count against ``create_app``'s
    complexity budget.
    """
    from podcast_scraper import health_contract
    from podcast_scraper.db.health_probe import install_database_component

    install_database_component()
    stops = run_server_started(app)
    # After the extensions' hooks, so a component a surface registers there is probed too.
    stops.append(health_contract.start_probes())
    if _env_truthy("PODCAST_METRICS_ENABLED"):
        health_contract.install_metrics()
    from podcast_scraper.server.mem_watchdog import start_mem_watchdog

    mem_watchdog_stop = start_mem_watchdog()
    if mem_watchdog_stop is not None:
        stops.append(mem_watchdog_stop.set)
    return stops


def _start_scheduler_on_leader(app: FastAPI) -> Callable[[], None]:
    """Start the cron scheduler in one worker of the host (``server/leader.py``): with
    ``serve --workers N`` every worker would otherwise fire each scheduled job. One worker (the
    default) always leads. Returns the stop callback, which also hands the lock back."""
    from podcast_scraper.server import leader

    def start() -> None:
        scheduler = getattr(app.state, "scheduler", None)
        if scheduler is not None:
            scheduler.start()

    if leader.worker_count() == 1:
        try:
            start()
        except Exception as exc:
            logger.warning("scheduler startup failed: %s", exc)
        return lambda: None
    lock = Path(os.environ.get(leader.ENV_LOCK_FILE) or leader.default_lock_file(0))
    leadership = leader.Leadership(lock, start)
    leadership.start()
    return leadership.stop


def _stop_background_services(stops: list[Callable[[], None]]) -> None:
    """Call every stop callback; one that raises does not keep the others from running."""
    for stop in stops:
        with contextlib.suppress(Exception):
            stop()


async def _start_queue_sweeper_guarded(app: FastAPI) -> "asyncio.Task | None":
    """Start job-queue housekeeping (#1653); never let its failure block API startup.

    Deliberately NOT hung off the feed-sweep scheduler: that one only registers when
    ``scheduled_jobs:`` is present in the operator YAML, and the queue must keep moving on
    every deployment, configured or not. Without it, promotion is edge-triggered on another
    job finishing, so a row left ``running`` by a killed container holds a concurrency slot
    forever and everything behind it waits on an event that can no longer happen.

    Lives at module level rather than inside ``create_app``'s lifespan so the guard branches
    do not count against that function's complexity budget.
    """
    try:
        from podcast_scraper.server.queue_sweeper import start_queue_sweeper

        return await start_queue_sweeper(app)
    except Exception as exc:
        logger.warning("job queue: sweeper failed to start (%s); queue is edge-driven", exc)
        return None


async def _stop_queue_sweeper_guarded(task: "asyncio.Task | None") -> None:
    """Cancel the sweeper on shutdown; a failure here must not mask the real shutdown path."""
    if task is None:
        return
    try:
        from podcast_scraper.server.queue_sweeper import stop_queue_sweeper

        await stop_queue_sweeper(task)
    except Exception as exc:  # pragma: no cover - shutdown must not raise
        logger.warning("job queue: sweeper shutdown failed (%s)", exc)


def _json_safe(value: Any) -> Any:
    """Recursively coerce a validation-error payload into something that can be serialised.

    ``inf`` / ``-inf`` / ``nan`` are Python floats with no JSON spelling (RFC 8259 has no literal
    for them), and Starlette renders with ``allow_nan=False``. Anywhere one reaches a response body
    it does not produce a wrong number — it produces a ``ValueError`` and a 500. Used on the
    validation-error path, where the offending value is echoed back to the caller by design.

    Non-JSON OBJECTS get the same treatment, and for the same reason. Pydantic puts the raised
    exception itself into an error's ``ctx`` (``{'error': ValueError(...)}``) whenever a
    ``model_validator`` rejects a body, so the moment this codebase gained its first cross-field
    validator (#34.8) the 422 handler started raising while REPORTING a 422 — rejecting the input
    correctly, then 500ing on the way out. Exactly the failure this function was written for, one
    type further along: the previous version only knew about floats and passed everything else
    through untouched.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)  # 'inf' / '-inf' / 'nan' — legible, and a string always serialises
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, bool, type(None))):
        return value
    if isinstance(value, float):
        return value
    return str(value)  # exceptions, enums, dataclasses — legible beats unserialisable


def _install_cors(app: FastAPI) -> None:
    """CORS allowlist: env-pinned web origins plus the fixed native-shell origins.

    Extracted from ``create_app``, which was over the complexity ceiling at 30. Self-contained
    configuration with its own branching and no coupling to the rest of the factory.
    """
    # The cross-site write check (app_csrf) trusts the WEB origins only. The native shell's origins
    # are CORS-allowed so the app can call the API, but native auth rides a Bearer token, never the
    # cookie, so they never need to make a cookie write — and `http(s)://localhost` is any local web
    # server on the user's machine.
    app.state.trusted_origins = web_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_allowed_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


#: The local Vue dev servers. Trusted only on a dev box (``PODCAST_ENV`` unset or ``dev``).
_DEV_WEB_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:5174",
    "http://localhost:5174",
)

#: The Capacitor native shell's WebView serves the app from a FIXED local origin (not a network
#: host), so its cross-origin calls to this API need explicit CORS allowance (#1310).
_NATIVE_ORIGINS = (
    "capacitor://localhost",  # iOS default
    "https://localhost",  # Android (androidScheme: https, our default)
    "http://localhost",  # Android (http scheme) / fallback
)


def web_origins() -> list[str]:
    """The web pages trusted to call this API with the session cookie.

    ``PODCAST_SERVE_CORS_ORIGINS`` (comma-separated) when set — production pins its real domains
    there. Otherwise the local dev servers, but ONLY on a dev box: a deployed api (``PODCAST_ENV``
    prod/preprod) that forgot the pin trusts no other page rather than localhost (operator,
    2026-10-05: "production should trust only its real domains"). Its own host is always trusted
    by the cross-site check, so the same-origin SPA behind nginx needs no entry.
    """
    pinned = os.environ.get("PODCAST_SERVE_CORS_ORIGINS", "").strip()
    if pinned:
        return [o.strip() for o in pinned.split(",") if o.strip()]
    env = os.environ.get("PODCAST_ENV", "").strip().lower()
    return list(_DEV_WEB_ORIGINS) if env in ("", "dev") else []


def cors_allowed_origins() -> list[str]:
    """The credentialed CORS origins: :func:`web_origins` plus the native-shell origins."""
    return [*web_origins(), *_NATIVE_ORIGINS]


def _install_metrics(app: FastAPI) -> None:
    """Optional Prometheus instrumentation; a no-op unless ``PODCAST_METRICS_ENABLED``.

    Extracted from ``create_app`` for the same reason as :func:`_install_cors`.
    """
    # Prometheus /metrics endpoint, gated on ``PODCAST_METRICS_ENABLED``
    # so the default behaviour (no Grafana account, no agent running)
    # stays a no-op. Wired for the Grafana Cloud free-tier sink in
    # pre-prod (RFC-081 (not in this repository), Phase 1B). The instrumentator emits the
    # standard FastAPI metrics: http_requests_total{method,route,status}
    # + http_request_duration_seconds histogram.
    if _env_truthy("PODCAST_METRICS_ENABLED"):
        try:
            from prometheus_fastapi_instrumentator import Instrumentator

            # ``should_group_status_codes=False`` keeps 2xx/4xx/5xx
            # distinguishable in dashboards. ``excluded_handlers`` keeps
            # the /metrics endpoint itself out of the request counter
            # (otherwise a Prometheus scrape inflates the count).
            # The per-route histogram's default buckets end at 1 s, so every route slower
            # than that read as p95 = 1 s on prod (2026-11-06, routes at 2-12 s mean).
            instrumented = Instrumentator(
                should_group_status_codes=False,
                excluded_handlers=["/metrics"],
            ).instrument(app, latency_lowr_buckets=ROUTE_LATENCY_BUCKETS)
            if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
                # serve --workers N: every worker's samples, scrape-time collectors kept.
                from podcast_scraper.server import metrics_multiprocess

                metrics_multiprocess.install(app)
            else:
                instrumented.expose(app, endpoint="/metrics", include_in_schema=False)
        except Exception:  # noqa: BLE001 — telemetry must never break the app
            # ``prometheus-fastapi-instrumentator`` is listed under ``[dev]``.
            # A missing package (or any instrument/expose failure) must NOT down
            # the app — log LOUDLY (an error surfaces in Sentry now) and run
            # WITHOUT metrics. Telemetry never breaks the app (ADR-120); an
            # app-up-without-metrics beats app-down. Was a fail-loud RuntimeError.
            logger.exception(
                "PODCAST_METRICS_ENABLED is set but metrics instrumentation failed "
                "— continuing WITHOUT metrics. If the package is missing, install "
                "via ``pip install -e '.[dev]'`` (or add it to the image)."
            )

        # Dev-only: push the metrics registry straight to VictoriaMetrics when
        # PODCAST_METRICS_PUSH_URL is set (no daemon/scraper on the dev box). True no-op
        # otherwise — the packaged image leaves it unset and Alloy scrapes /metrics instead.
        _start_dev_metrics_pusher()


def _install_version_metrics(app: FastAPI) -> None:
    """``podcast_build_info`` and ``podcast_db_schema_info`` (see ``routes.version``)."""
    if _env_truthy("PODCAST_METRICS_ENABLED"):
        version.install_version_metrics(app)


def _install_job_age_metrics(app: FastAPI) -> None:
    """Register ``podcast_pipeline_last_success_age_seconds`` from the job registry (#2119).

    Reads ``app.state.output_dir`` (the corpus anchor), so it must be called AFTER that is
    set — the same ordering trap that made the digest gauges export nothing on their first
    deploy. ``tests/integration/server/test_job_age_metrics_wiring.py`` builds a real app and
    pins it.
    """
    if not _env_truthy("PODCAST_METRICS_ENABLED"):
        return
    corpus_root = getattr(app.state, "output_dir", None)
    if corpus_root is None:
        return
    try:
        from podcast_scraper.server import pipeline_run_prometheus

        pipeline_run_prometheus.install_job_age_metrics(Path(corpus_root))
        pipeline_run_prometheus.install_job_metrics()
        from podcast_scraper.server import enrichment_run_prometheus

        enrichment_run_prometheus.install_enrichment_metrics(Path(corpus_root))
    except Exception:  # noqa: BLE001 — telemetry never breaks the app (ADR-120)
        logger.exception("job age gauge failed to install — continuing without")
    # Which search-index rows a vector query would scan whole: rows no ANN index covers.
    try:
        from podcast_scraper.search import index_metrics

        index_metrics.install_metrics(Path(corpus_root))
    except Exception:  # noqa: BLE001 — telemetry never breaks the app (ADR-120)
        logger.exception("search index gauges failed to install — continuing without")


def _install_exception_handlers(app: FastAPI) -> None:
    """App-wide error handlers: corpus-path failures, and a 422 body that can be serialised.

    Extracted from ``create_app`` alongside :func:`_install_cors` to bring the factory back
    under the complexity ceiling.
    """

    @app.exception_handler(CorpusPathRequestError)
    async def _corpus_path_errors(
        _request: Request,
        exc: CorpusPathRequestError,
    ) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(RequestValidationError)
    async def _validation_errors(_request: Request, exc: RequestValidationError) -> JSONResponse:
        """FastAPI's default 422, but with a body that can actually be serialised.

        The default handler echoes the offending value back as ``input``. Starlette renders with
        ``allow_nan=False``, so a request carrying ``Infinity`` or ``NaN`` — non-standard tokens
        Python's ``json.loads`` accepts and RFC 8259 does not — made the 422 itself unrenderable:
        rejecting the value correctly, then 500ing while saying so. The rejection is the point, so
        the report has to survive being written.
        """
        return JSONResponse(status_code=422, content={"detail": _json_safe(exc.errors())})

    @app.exception_handler(PermissionError)
    async def _permission_errors(request: Request, exc: PermissionError) -> JSONResponse:
        """A ``PermissionError`` reaching a request handler means the server can't read/write a
        data file it needs — almost always an appdata file-lock whose file/dir is owned by another
        uid. The API runs as uid 1000; a root write into the bind-mounted appdata (a ``docker
        exec``, a backup restore, operator seeding) leaves files the app can neither lock nor
        ``chown`` back, so the ``filelock``/``open`` call raises ``PermissionError``. That is an
        environmental storage condition, not a client error and not an app-logic bug — so return a
        controlled 503 instead of an uncaught 500 that spams telemetry with a stack trace (GlitchTip
        #1483/#1485/#1859). Logged as a warning WITH the offending path so the cause stays visible.
        """
        # exc_info so a SURPRISING PermissionError (a new code path, not the known appdata-lock
        # case) keeps its stack — the one-liner alone is too thin to diagnose an unexpected source.
        logger.warning(
            "storage permission error on %s %s (file=%s): %s",
            request.method,
            request.url.path,
            getattr(exc, "filename", None),
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=503,
            content={"detail": "Storage temporarily unavailable (permission denied)."},
        )

    @app.exception_handler(JobStoreNotConfigured)
    async def _job_store_not_configured(
        request: Request, exc: JobStoreNotConfigured
    ) -> JSONResponse:
        """The job registry is the ``corpus.jobs`` table and this process has no ``pipeline_rw``
        URL: a deployment state the client cannot fix, so a 503, not a 500. The setting's name
        goes to the log, not to the client."""
        logger.warning(
            "job store not configured on %s %s: %s", request.method, request.url.path, exc
        )
        return JSONResponse(
            status_code=503, content={"detail": "The job store is not configured on this server."}
        )

    @app.exception_handler(JobRegistryBusy)
    async def _job_registry_busy(request: Request, exc: JobRegistryBusy) -> JSONResponse:
        """Another caller held the registry past ``LOCK_TIMEOUT_S``: worth retrying shortly."""
        logger.warning("job registry busy on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "5"}
        )

    @app.exception_handler(ScopeTooBroad)
    async def _scope_too_broad(_request: Request, exc: ScopeTooBroad) -> JSONResponse:
        """A search filter matched more canonicals than a search can scope by: the client's to
        narrow, where the read it would take passes the statement timeout (plan row 38)."""
        return JSONResponse(status_code=400, content={"detail": str(exc)})


def create_app(
    output_dir: Path | None = None,
    *,
    static_dir: Path | None | bool = None,
    enable_platform: bool = False,
    enable_feeds_api: bool = False,
    enable_operator_config_api: bool = False,
    enable_jobs_api: bool = False,
    operator_config_file: str | os.PathLike[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app with viewer routes and optional static viewer assets.

    Args:
        output_dir: Default corpus directory (stored on ``app.state`` for future routes).
        static_dir: Directory of built Vue assets. ``True`` uses the default ``dist`` path
            when present; ``False`` skips static mounting; ``None`` auto-detects.
        enable_platform: Reserved legacy no-op (#50/#347). The consumer platform API
            (``/api/app/*``) now mounts **unconditionally** and is NOT gated by this flag;
            it is kept only for backward compatibility.
        enable_feeds_api: When ``True``, mount GET/PUT ``/api/feeds`` (requires ``output_dir``).
        enable_operator_config_api: When ``True``, mount GET/PUT ``/api/operator-config``
            (requires ``output_dir``). YAML defaults to ``<corpus>/viewer_operator.yaml``
            unless ``operator_config_file`` pins a single shared file.
        enable_jobs_api: When ``True``, mount ``/api/jobs`` pipeline job routes (requires
            ``output_dir``; uses the same operator path rules as operator-config).
        operator_config_file: Optional explicit operator YAML path when **either**
            ``enable_operator_config_api`` or ``enable_jobs_api`` is ``True``. When set,
            all corpora use this one file; otherwise each corpus has its own
            ``viewer_operator.yaml`` next to ``feeds.spec.yaml``.
    """
    # Sentry init runs first so any failure during app construction below
    # surfaces in Sentry. No-op when ``PODCAST_SENTRY_DSN_API`` is unset
    # (default — keeps dev / CI / offline boots silent).
    from podcast_scraper.utils.sentry_init import init_sentry

    init_sentry("api")
    _init_api_otel()

    def _warm_search(root: object) -> None:
        """Pay the search cold-start ONCE, at boot, off the request path.

        The embedding model loads lazily on the first query, and the LanceDB tables open with
        it — measured at ~39 s for that first request on a cold container (a warm one is ~4 s).
        Whoever searched first wore all of it: an e2e run's opening query blew a 30 s budget,
        and in production it is the first real user after every deploy or restart.

        Runs ONE genuine `hybrid_candidates` call rather than reaching for the loader directly.
        The model id is the one recorded in the index meta, and the singleton is keyed on the
        resolved id + device + cache folder — reconstructing that here would be a second copy of
        the resolution rules, free to drift and warm a model the query path never asks for. A
        real search cannot mis-key, because it IS the query path.

        Best-effort by construction: no index, no `[search]` extras, or no cached model all raise
        and are swallowed. It never downloads (`allow_download=False` lives in the search path)
        and it never blocks startup — the caller runs it on a daemon thread. Set
        ``PODCAST_SERVE_WARM_SEARCH=0`` to skip it.
        """
        try:
            from podcast_scraper.search.hybrid_search import hybrid_candidates

            hybrid_candidates(root, "warm", top_k=1)  # type: ignore[arg-type]
            logger.info("search warmup complete")
        except Exception as exc:  # noqa: BLE001 - warmup is advisory; the query path re-reports
            logger.debug("search warmup skipped: %s", exc)

    @contextlib.asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Pin the event loop so the cron scheduler (running on a daemon
        # thread) can hand spawn callbacks back to FastAPI via
        # ``asyncio.run_coroutine_threadsafe``.
        app.state.event_loop = asyncio.get_running_loop()
        _open_app_database(app)
        root = getattr(app.state, "output_dir", None)
        if root is not None and os.environ.get("PODCAST_SERVE_WARM_SEARCH", "1") != "0":
            threading.Thread(
                target=_warm_search, args=(root,), name="search-warmup", daemon=True
            ).start()
        background_stops = _start_background_services(app)
        background_stops.append(_start_scheduler_on_leader(app))
        # Every worker sweeps the queue: the sweep takes the job registry's cross-process lock.
        sweeper_task = await _start_queue_sweeper_guarded(app)
        try:
            yield
        finally:
            _stop_background_services(background_stops)
            await _stop_queue_sweeper_guarded(sweeper_task)
            scheduler = getattr(app.state, "scheduler", None)
            if scheduler is not None:
                with contextlib.suppress(Exception):
                    scheduler.shutdown()

    app = FastAPI(title="podcast_scraper", version=__version__, lifespan=_lifespan)

    _install_exception_handlers(app)

    _install_cors(app)

    # Added first so it runs last: a forged or unauthorised request is refused before this asks
    # who the caller is. See files_listener_guard for the rule.
    app.add_middleware(FilesListenerGuard)
    # Operator write-path authz (optional API key) + audit trail (#1071). Inert unless
    # APP_OPERATOR_API_KEY is set; consumer /api/app routes are never gated here.
    app.add_middleware(OperatorWriteGuard)
    # Cross-site write check (CSRF): added AFTER the guard so it runs FIRST — a forged request is
    # refused before any authorization or handler sees it. See app_csrf for the rule.
    app.add_middleware(CrossSiteWriteGuard)

    # Inside the access log, which then logs a request that waited on a build once, with its whole
    # time. See build_wait.
    app.add_middleware(BuildWaitMiddleware)

    _install_compression(app)

    # Request access log with trace correlation (ADR-119, G1). See _install_access_logging.
    _install_access_logging(app)

    _install_metrics(app)

    # Outermost, so every middleware and handler of a request shares its catalog token, and the
    # next request reads a new one (rights and audience get no window).
    app.add_middleware(catalog_cache.RequestScope)

    # #1163 / ADR-116: app-only public serve mode. When ``PODCAST_SERVE_APP_ONLY``
    # is set, mount ONLY health + the consumer ``/api/app/*`` plane — none of the
    # operator/read ``/api/*`` routes. This is the low-privilege backend the public
    # consumer player proxies to (deployed with no ``docker.sock`` and no provider
    # keys). Operator flag-gated routers (jobs/operator-config/feeds) are forced off
    # here too, belt-and-suspenders, so the privileged surface can never mount on a
    # public deployment even if a flag env leaks in.
    app_only = _env_truthy("PODCAST_SERVE_APP_ONLY")
    # RFC-108 (not in this repository): public operator surface — curated operator-read subset, each
    # ≥creator-gated. A separate least-privilege deployment (no docker.sock, no keys) like the
    # player.
    operator_public = _env_truthy("PODCAST_SERVE_OPERATOR_PUBLIC")
    if app_only or operator_public:
        # Public deployments never mount the privileged flag-gated routers
        # (jobs/operator-config/feeds) — belt-and-suspenders even if a flag env leaks in.
        enable_feeds_api = False
        enable_operator_config_api = False
        enable_jobs_api = False

    # Carried on state so the admin access-policy endpoint can refuse to open THIS deployment
    # at runtime — the boot guard below cannot help once the process is already up (#2190).
    app.state.operator_public = operator_public
    # Who an operator-plane read is for (RFC-138 §3, ``viewer_access.operator_viewer``): only the
    # tailnet operator serve, gated by tailnet privacy alone, reads as the admin.
    app.state.serve_posture = (
        "app_only" if app_only else "operator_public" if operator_public else "full"
    )

    _mount_api_routers(app, app_only=app_only, operator_public=operator_public)

    resolved_output = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    app.state.output_dir = resolved_output
    _configure_platform_auth(app, resolved_output)

    # RFC-108 (not in this repository) hardening — refuse operator-public boot under open signup
    # (see the helper). AFTER _configure_platform_auth because it now inspects the PERSISTED policy
    # too, which needs app_data_dir resolved; a persisted `mode: open` opens this surface exactly as
    # the env flag would, and used to boot clean because the guard read only the environment
    # (#2190).
    _guard_operator_public_open_signup(operator_public, app.state.app_data_dir)
    _guard_env_policy_shadowed(app.state.app_data_dir)

    # MUST stay below _configure_platform_auth: extensions read app.state.app_data_dir here. The
    # digest gauges once shipped reading None from a call placed above it, and exported nothing
    # (#2119); a test pins the order.
    run_app_configured(app)
    _install_job_age_metrics(app)
    _install_version_metrics(app)

    app.state.feeds_api_enabled = bool(enable_feeds_api)
    app.state.operator_config_api_enabled = bool(enable_operator_config_api)
    app.state.jobs_api_enabled = bool(enable_jobs_api)
    app.state.enable_platform = bool(enable_platform)
    app.state.operator_config_fixed_path = None

    if enable_feeds_api and resolved_output is None:
        raise ValueError("enable_feeds_api requires output_dir (corpus anchor).")
    if enable_operator_config_api and resolved_output is None:
        raise ValueError("enable_operator_config_api requires output_dir (corpus anchor).")
    if enable_jobs_api and resolved_output is None:
        raise ValueError("enable_jobs_api requires output_dir (corpus anchor).")

    if (enable_operator_config_api or enable_jobs_api) and resolved_output is not None:
        if operator_config_file:
            app.state.operator_config_fixed_path = Path(operator_config_file).expanduser().resolve()
        else:
            raw = os.environ.get("PODCAST_SERVE_CONFIG_FILE", "").strip()
            if raw:
                app.state.operator_config_fixed_path = Path(raw).expanduser().resolve()

    if enable_feeds_api:
        app.include_router(feeds.router, prefix="/api")
        # Operator overrides (#2283) live beside the feed list, on the plane that owns the corpus.
        app.include_router(feed_overrides.router, prefix="/api")
        # The discovery ranking config Studio edits and Player reads (batch 3), beside them.
        app.include_router(ranking_config_route.router, prefix="/api")
        # Publish / unpublish a show (RFC-138 §5): the spec entry, its rows and the revision.
        app.include_router(feed_audience.router, prefix="/api")
    if enable_operator_config_api:
        app.include_router(operator_config.router, prefix="/api")
    if enable_jobs_api:
        app.include_router(jobs.router, prefix="/api")
        app.include_router(scheduled_jobs_route.router, prefix="/api")
        # Enrichment HTTP surface — same jobs_api gate (RFC-088 / Epic
        # #1101 chunk 1 sub-6). All routes gracefully degrade to a
        # "no run yet" payload when the corpus has no enrichment files.
        app.include_router(enrichment_route.router, prefix="/api")
        # RFC-088 v2 enrichment config surface: GET/PUT the enrichment
        # block + JSON Schema for UI form generation + provider-type
        # catalogue. Same jobs_api gate as the rest of the enrichment
        # routes.
        app.include_router(enrichment_config_route.router, prefix="/api")
        # The MCP server's enqueue seam: only a server that runs jobs can queue one.
        app.state.internal_jobs_token = os.environ.get("INTERNAL_JOBS_TOKEN", "")
        app.include_router(internal_jobs.router, prefix="/internal")

    # #666 review item #8: resolve the pipeline exec mode ONCE at startup
    # and pin it on ``app.state``. Route handlers must read from
    # ``app.state.pipeline_exec_mode`` — never re-read ``PODCAST_PIPELINE_EXEC_MODE``
    # at request time. A rolling env-var change between startup and runtime
    # would otherwise silently bypass (or silently fall back from) the
    # Docker factory path.
    _pipe_mode = os.environ.get("PODCAST_PIPELINE_EXEC_MODE", "").strip().lower()
    app.state.pipeline_exec_mode = _pipe_mode
    if enable_jobs_api and _pipe_mode == "docker":
        from podcast_scraper.server.pipeline_docker_factory import attach_docker_jobs_factory

        attach_docker_jobs_factory(app)

    # In-process feed-sweep scheduler (#708). Only meaningful with jobs API
    # enabled (the scheduler reuses the same enqueue + post-submit path as
    # POST /api/jobs). Construction is cheap and pure — actual cron
    # registration happens in the lifespan hook above. No-op when
    # ``scheduled_jobs:`` is absent from the operator YAML.
    app.state.scheduler = None
    if enable_jobs_api and resolved_output is not None:
        from podcast_scraper.server.operator_paths import viewer_operator_yaml_path
        from podcast_scraper.server.scheduler import (
            make_app_spawn_callback,
            SchedulerService,
        )

        operator_yaml = viewer_operator_yaml_path(app, resolved_output)
        app.state.scheduler = SchedulerService(
            corpus_root=resolved_output,
            operator_yaml=operator_yaml,
            spawn=make_app_spawn_callback(app),
        )

    if static_dir is False:
        resolved_static = None
    elif static_dir is True or static_dir is None:
        resolved_static = _default_static_dir()
    else:
        resolved_static = static_dir if static_dir.is_dir() else None

    if resolved_static is not None:
        # SpaStaticFiles (not bare StaticFiles): serves real files as before, falls back to
        # index.html for client-routed documents (the history-mode fallback the bare mount lacked),
        # and injects per-entity OG tags for shareable entity paths so a shared link unfurls as the
        # card (#2036). Real-asset 404s are preserved. On the operator's own server (neither public
        # mode) the shell also carries the --output-dir corpus path, as nginx injects it deployed.
        app.mount(
            "/",
            SpaStaticFiles(
                directory=str(resolved_static),
                html=True,
                inject_corpus_path=not (app_only or operator_public),
            ),
            name="viewer",
        )

    return app


def create_app_for_uvicorn() -> FastAPI:
    """Factory entry point for ``uvicorn --factory`` (reload mode, and ``serve --workers N``)."""
    raw = os.environ.get("PODCAST_SERVE_OUTPUT_DIR")
    if not raw:
        raise RuntimeError("PODCAST_SERVE_OUTPUT_DIR is not set")
    # Each worker is its own process: the logging serve set up in the parent is not inherited.
    from podcast_scraper.server.cli_handlers import _ensure_app_logging

    _ensure_app_logging()
    kw = serve_feature_kwargs_from_environ()
    return create_app(
        Path(raw),
        static_dir=False if _env_truthy("PODCAST_SERVE_NO_STATIC") else None,
        enable_feeds_api=bool(kw["enable_feeds_api"]),
        enable_operator_config_api=bool(kw["enable_operator_config_api"]),
        enable_jobs_api=bool(kw["enable_jobs_api"]),
        operator_config_file=cast(str | os.PathLike[str] | None, kw["operator_config_file"]),
    )
