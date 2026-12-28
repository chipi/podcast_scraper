"""GET /api/version — what is running, without a sign-in; more for an admin.

Public: the deploy's release, the API build, whether the schema is at head, the corpus format.
Admin session: also every installed module, the database plane, revisions and server version.
Fast by design (no corpus walk): the snapshot is cached on the app for a few seconds.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from sqlalchemy import create_engine, Engine

from podcast_scraper import build_info
from podcast_scraper.corpus_version import assess_corpus_version_compat, corpus_code_version
from podcast_scraper.extensions import extension_versions
from podcast_scraper.server import app_roles, app_sessions
from podcast_scraper.server.pathutil import read_manifest_produced_by_under_anchor
from podcast_scraper.server.routes.app_auth import _bearer_token, get_optional_user
from podcast_scraper.server.schemas import (
    CorpusProducedBy,
    VersionApi,
    VersionCorpus,
    VersionDatabase,
    VersionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["version"])

CACHE_SECONDS = 5.0


def _database_snapshot() -> dict[str, Any]:
    """Everything admins see about the database; the public block is a subset of it.

    The revision block is the ``database`` health probe's last read (``db.health_probe``, every
    10 s), so a ``/metrics`` scrape reads nothing; before its first read, or in a process that runs
    no probe, it is read here with plain SELECTs. Alembic's ``MigrationContext`` is not used: it
    logged two INFO lines per call, and a scrape a minute made one call.
    """
    from podcast_scraper.db import engines
    from podcast_scraper.db.health_probe import latest_schema_state, schema_state
    from podcast_scraper.db.settings import DatabaseSettings, is_configured

    if not (engines.engines_open() or is_configured()):
        return {"configured": False}
    out: dict[str, Any] = {"configured": True, "schema_at_head": None}
    scratch: Engine | None = None
    try:
        settings = engines.current_settings() or DatabaseSettings.from_env()
        out["plane"] = settings.plane
        held = latest_schema_state()
        if held is not None and held.get("plane") == settings.plane:
            out.update({k: v for k, v in held.items() if k != "plane"})
            return out
        if engines.engines_open():
            engine = engines.ro_engine()
        else:
            scratch = engine = create_engine(
                settings.ro_url, connect_args=engines.app_connect_args(settings, read_only=True)
            )
        with engines.read_connection(engine) as conn:
            out.update(schema_state(conn, settings.plane))
    except Exception as exc:  # noqa: BLE001 — an unreachable database is a null, not a 500
        logger.warning("version: database probe failed: %s", exc)
    finally:
        if scratch is not None:
            scratch.dispose()
    return out


def _corpus_snapshot(st: Any) -> dict[str, Any]:
    """The corpus stamp ``/api/health`` computes for the default output dir."""
    anchor = getattr(st, "output_dir", None)
    if not isinstance(anchor, Path) or not anchor.is_dir():
        return {"code_version": None, "produced_by": None}
    raw = read_manifest_produced_by_under_anchor(anchor, anchor)
    corpus_ver, _warning = assess_corpus_version_compat(raw)
    produced_by = None
    if raw and corpus_code_version(raw) is not None:
        try:
            produced_by = CorpusProducedBy.model_validate(raw)
        except Exception:  # noqa: BLE001 — same leniency as /api/health
            produced_by = None
    return {"code_version": corpus_ver, "produced_by": produced_by}


def snapshot(app: Any) -> dict[str, Any]:
    """The full (admin) view, cached on the app for :data:`CACHE_SECONDS`."""
    st = app.state
    cached = getattr(st, "_version_snapshot", None)
    now = time.monotonic()
    if cached is not None and now - cached[0] < CACHE_SECONDS:
        snap: dict[str, Any] = cached[1]
        return snap
    return _build(app)


def _build(app: Any) -> dict[str, Any]:
    st = app.state
    now = time.monotonic()
    api = build_info.build_info()
    data = {
        "release": build_info.deploy_release(),
        "image_release": build_info.image_release(),
        "api": api,
        "database": _database_snapshot(),
        "corpus": _corpus_snapshot(st),
        "modules": extension_versions(),
    }
    st._version_snapshot = (now, data)
    return data


_HOLD_LOCK = threading.Lock()

#: Seconds an app's first read waits for its snapshot's build; past it the call answers without
#: the snapshot's extras and the next call starts a new build (Eval's review: a build that hangs on
#: a database connect hung the first call and every rebuild after it).
FIRST_BUILD_WAIT_S = 2.0


async def _held_snapshot(app: Any) -> dict[str, Any]:
    """:func:`snapshot` for the route, never built on the loop or on a worker thread: a stale one
    is answered while it is rebuilt on its own thread; only an app's first read waits, off the
    loop and for at most :data:`FIRST_BUILD_WAIT_S`, for its build (the load gate, lock b57b836:
    rebuilt every 5 s on a worker thread, with the corpus manifest, every module's metadata and
    the database, behind cold requests)."""
    cached = getattr(app.state, "_version_snapshot", None)
    if cached is not None and time.monotonic() - cached[0] < CACHE_SECONDS:
        return dict(cached[1])
    pending = _start_rebuild(app)
    if cached is not None:
        return dict(cached[1])
    try:
        built: dict[str, Any] = await asyncio.wait_for(
            asyncio.shield(asyncio.wrap_future(pending)), FIRST_BUILD_WAIT_S
        )
    except asyncio.TimeoutError:
        logger.warning(
            "version: the first snapshot took over %.1f s; answered without it", FIRST_BUILD_WAIT_S
        )
        with _HOLD_LOCK:
            if getattr(app.state, "_version_rebuild", None) is pending:
                app.state._version_rebuild = None
        return _without_snapshot()
    return dict(built)


def _held_now(app: Any) -> dict[str, Any] | None:
    """The held snapshot for a synchronous reader (the Prometheus collector): as
    :func:`_held_snapshot`, a stale one is returned while it is rebuilt, and only the first read
    waits for its build, for at most :data:`FIRST_BUILD_WAIT_S`; ``None`` past that."""
    cached = getattr(app.state, "_version_snapshot", None)
    if cached is not None and time.monotonic() - cached[0] < CACHE_SECONDS:
        return dict(cached[1])
    pending = _start_rebuild(app)
    if cached is not None:
        return dict(cached[1])
    try:
        return dict(pending.result(timeout=FIRST_BUILD_WAIT_S))
    except Exception:  # noqa: BLE001 — a scrape without the build lines, not a failed scrape
        return None


def _start_rebuild(app: Any) -> Future[dict[str, Any]]:
    """The app's rebuild in flight, started on its own thread when there is none."""
    st = app.state
    with _HOLD_LOCK:
        pending: Future[dict[str, Any]] | None = getattr(st, "_version_rebuild", None)
        if pending is None:
            pending = Future()
            st._version_rebuild = pending
            threading.Thread(
                target=_rebuild, args=(app, pending), name="version-snapshot", daemon=True
            ).start()
    return pending


def _rebuild(app: Any, pending: Future[dict[str, Any]]) -> None:
    try:
        data = _build(app)
    except Exception as exc:  # noqa: BLE001 — a first read raises it; the others keep the old one
        logger.warning("version: the snapshot could not be rebuilt", exc_info=True)
        pending.set_exception(exc)
        return
    finally:
        # Whatever ended the build, a BaseException included (Public's review), so a later call
        # can start another.
        _done(app, pending)
    pending.set_result(data)


def _done(app: Any, pending: Future[dict[str, Any]]) -> None:
    # Only its own: a first read that gave up on this build may have started another.
    with _HOLD_LOCK:
        if getattr(app.state, "_version_rebuild", None) is pending:
            app.state._version_rebuild = None


def _without_snapshot() -> dict[str, Any]:
    """What the route can say with no snapshot: the release, from the environment, and the
    package version; the build file, the database, the corpus and the modules are left unknown."""
    from podcast_scraper import __version__
    from podcast_scraper.db import engines
    from podcast_scraper.db.settings import is_configured

    return {
        "release": build_info.deploy_release(),
        "image_release": build_info.image_release(),
        "api": {"version": __version__, "git_sha": None, "built_at": None},
        "database": {
            "configured": bool(engines.engines_open() or is_configured()),
            "schema_at_head": None,
        },
        "corpus": {"code_version": None, "produced_by": None},
        "modules": [],
    }


#: Version's own threads for a signed-in caller's user read, so the route never waits for one of
#: AnyIO's worker threads, which cold requests fill.
_USER_READS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="version-user")


async def _is_admin(request: Request) -> bool:
    """Whether the caller is an admin: no read for a caller with no session token (the public
    answer), else ``get_optional_user`` (the user's row, whether they are disabled, their role) on
    :data:`_USER_READS`."""
    if not (request.cookies.get(app_sessions.SESSION_COOKIE) or _bearer_token(request)):
        return False
    user = await asyncio.wrap_future(_USER_READS.submit(get_optional_user, request))
    return user is not None and app_roles.is_admin(user.role)


def _probed_schema() -> dict[str, Any] | None:
    """The schema block from the ``database`` health probe's last read, held in memory, for the
    collector: a scrape follows the probe at once and reads nothing, where the held snapshot can
    be up to :data:`CACHE_SECONDS` and a rebuild behind it. ``None`` without a probe's read of this
    process's plane."""
    from podcast_scraper.db import engines
    from podcast_scraper.db.health_probe import latest_schema_state

    settings = engines.current_settings()
    held = latest_schema_state()
    if settings is None or held is None or held.get("plane") != settings.plane:
        return None
    return {"configured": True, **held}


_PUBLIC_DB_KEYS = ("configured", "schema_at_head")


async def version_response(request: Request) -> VersionResponse:
    """The ``/version`` body for this request: public fields, plus admin fields for an admin."""
    data = await _held_snapshot(request.app)
    admin = await _is_admin(request)
    db = data["database"]
    if not admin:
        db = {k: db[k] for k in _PUBLIC_DB_KEYS if k in db}
    # Admin-only fields stay unset for everyone else, so the route's exclude_unset drops them.
    extra: dict[str, Any] = {"modules": data["modules"]} if admin else {}
    return VersionResponse(
        release=data["release"],
        image_release=data["image_release"],
        api=VersionApi(**{k: data["api"][k] for k in ("version", "git_sha", "built_at")}),
        database=VersionDatabase(**db),
        corpus=VersionCorpus(**data["corpus"]),
        **extra,
    )


@router.get("/version", response_model=VersionResponse, response_model_exclude_unset=True)
async def get_version(request: Request) -> VersionResponse:
    """What is running. Signed-out callers get the public fields; admins get more. Async and
    blocking nothing on the loop (:func:`_held_snapshot`, :func:`_is_admin`)."""
    return await version_response(request)


# --- Prometheus info metrics ------------------------------------------------------------------

_metrics_app: "weakref.ref[Any] | None" = None


class _VersionCollector:
    """Reads the cached :func:`snapshot` of the latest app at scrape time."""

    def collect(self):  # noqa: ANN202 — prometheus_client's duck-typed collector protocol
        from prometheus_client.core import GaugeMetricFamily

        build = GaugeMetricFamily(
            "podcast_build_info",
            "Build of each running component (value is always 1).",
            labels=["component", "version", "git_sha", "release"],
        )
        schema = GaugeMetricFamily(
            "podcast_db_schema_info",
            "Database schema revision of this process's plane (value is always 1).",
            labels=["plane", "revision", "at_head"],
        )
        target = _metrics_app() if _metrics_app is not None else None
        data = None
        if target is not None:
            try:
                data = _held_now(target)
            except Exception:  # noqa: BLE001 — telemetry never breaks the scrape
                data = None
        if data is not None:
            release = data["release"] or data["image_release"] or ""
            api = data["api"]
            build.add_metric(
                [api["component"] or "api", api["version"], api["git_sha"] or "", release], 1
            )
            for mod in data["modules"]:
                build.add_metric(
                    [
                        mod["name"],
                        str(mod.get("version") or ""),
                        str(mod.get("git_sha") or ""),
                        release,
                    ],
                    1,
                )
        db = _probed_schema() or (data["database"] if data is not None else {})
        if db.get("configured"):
            at_head = {True: "true", False: "false", None: "unknown"}[db.get("schema_at_head")]
            schema.add_metric([db.get("plane") or "", db.get("current_revision") or "", at_head], 1)
        yield build
        yield schema


_collector = _VersionCollector()


def install_version_metrics(app: Any) -> bool:
    """Publish ``podcast_build_info`` and ``podcast_db_schema_info`` on ``/metrics``.

    One collector per process; the latest app wins, so rebuilding the app (tests) never
    double-registers. Never raises.
    """
    global _metrics_app
    try:
        from prometheus_client import REGISTRY
    except Exception:  # noqa: BLE001 — metrics extras absent; run without these gauges
        return False
    _metrics_app = weakref.ref(app)
    try:
        REGISTRY.register(_collector)  # type: ignore[arg-type]
    except ValueError:
        pass  # already registered: the duplicate-timeseries refusal
    except Exception:  # noqa: BLE001 — telemetry never breaks the app (ADR-120)
        return False
    return True


__all__ = ["install_version_metrics", "router", "snapshot", "version_response"]
