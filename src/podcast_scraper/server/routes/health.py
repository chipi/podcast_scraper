"""GET /api/health — always available."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query, Request

from podcast_scraper import __version__
from podcast_scraper.content_types import registry, type_label
from podcast_scraper.corpus_version import (
    assess_corpus_version_compat,
    corpus_code_version,
    MIN_SUPPORTED_CORPUS_CODE_VERSION,
    parse_produced_by_from_manifest_doc,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.corpus_scope import episode_artifact_kinds
from podcast_scraper.server.app_release_store import (
    cache_generation,
    load_released_versions,
    release_dir,
)
from podcast_scraper.server.pathutil import (
    CorpusPathRequestError,
    read_manifest_produced_by_under_anchor,
    resolve_corpus_path_param,
)
from podcast_scraper.server.schemas import ContentTypeInfo, CorpusProducedBy, HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])

#: Seconds a read corpus revision is served before health asks for a newer one.
REVISION_HOLD_S = 2.0


class _RevisionHold:
    """The corpus revision (ADR-183 decision 4) as health serves it: the last one read. Health
    stays IO-free on the event loop (``_KEEP_ASYNC``: it must answer when every worker thread is
    busy), so a value older than :data:`REVISION_HOLD_S` starts one background read and the call
    answers with what it holds; ``None`` until a read lands, with no corpus database, or when the
    database cannot be read."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: int | None = None
        self._read_at: float | None = None
        self._reading = False

    def __call__(self) -> int | None:
        with self._lock:
            stale = self._read_at is None or time.monotonic() - self._read_at >= REVISION_HOLD_S
            if stale and not self._reading:
                self._reading = True
                threading.Thread(target=self._refresh, name="health-revision", daemon=True).start()
            return self._value

    def _refresh(self) -> None:
        value = _read_corpus_revision()
        with self._lock:
            self._value, self._read_at, self._reading = value, time.monotonic(), False


def _read_corpus_revision() -> int | None:
    from podcast_scraper.db.settings import corpus_is_configured

    if not corpus_is_configured():
        return None
    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import corpus_revision

    try:
        with read_connection(corpus_ro_engine()) as conn:
            revision = conn.execute(
                select(corpus_revision.c.revision).where(corpus_revision.c.id == 1)
            ).scalar()
    except (SQLAlchemyError, RuntimeError):
        logger.warning("health: the corpus revision could not be read", exc_info=True)
        return None
    return int(revision) if revision is not None else None


_corpus_revision = _RevisionHold()

#: Seconds a call waits, off the loop, for a value its app has not read yet (or a write made stale),
#: so the first answer carries the value rather than a blank; a read slower than this is not waited
#: for again until one lands.
FIRST_READ_WAIT_S = 2.0


class _Held:
    """A value health serves as :class:`_RevisionHold` serves the revision: the last one read, with
    the read on a background thread. Unlike the revision, a value never read (or read before the
    ``key`` it was read under changed: a write through this process) is waited for, off the loop
    and for at most :data:`FIRST_READ_WAIT_S`, so the response fields are what a direct read gives.
    A read that raises is held as ``None``."""

    def __init__(self, name: str, read: Callable[[], Any], key: Callable[[], Any] = lambda: None):
        self._name = name
        self._read = read
        self._key = key
        self._lock = threading.Lock()
        self._value: Any = None
        self._read_at: float | None = None
        self._read_key: Any = None
        self._pending: Future[None] | None = None
        self._gave_up = False

    async def __call__(self) -> Any:
        for _attempt in range(2):
            with self._lock:
                key = self._key()
                read_at = self._read_at
                current = read_at is not None and self._read_key == key
                if read_at is not None and current and time.monotonic() - read_at < REVISION_HOLD_S:
                    return self._value
                pending = self._start(key)
                if current or self._gave_up:
                    return self._value if current else None
            done, _ = await asyncio.wait({asyncio.wrap_future(pending)}, timeout=FIRST_READ_WAIT_S)
            if not done:
                with self._lock:
                    self._gave_up = True
                return None
        with self._lock:
            return self._value if self._read_key == self._key() else None

    def _start(self, key: Any) -> Future[None]:
        # Called under ``_lock``, which ``_refresh`` takes before it clears ``_pending``. Held only
        # once the thread started: a thread that cannot start leaves no Future nothing resolves.
        if self._pending is None:
            pending: Future[None] = Future()
            threading.Thread(
                target=self._refresh,
                args=(pending, key),
                name=f"health-{self._name}",
                daemon=True,
            ).start()
            self._pending = pending
        return self._pending

    def _refresh(self, pending: Future[None], key: Any) -> None:
        try:
            value = self._read()
        except Exception:  # noqa: BLE001 — health answers; the value is unknown
            logger.warning("health: %s could not be read", self._name, exc_info=True)
            value = None
        with self._lock:
            self._value, self._read_at, self._read_key = value, time.monotonic(), key
            self._pending, self._gave_up = None, False
        pending.set_result(None)


def _holds(st: Any) -> dict[str, _Held]:
    """This app's held values (per app, so a test's app never serves another's)."""
    holds: dict[str, _Held] | None = getattr(st, "_health_holds", None)
    if holds is None:
        holds = {
            "produced_by": _Held("produced_by", lambda: _rows_produced_by()),
            "has_news": _Held("has_news", lambda: _rows_have_news()),
            "held_types": _Held("held_types", lambda: _rows_held_types()),
            "released": _Held(
                "released",
                lambda: load_released_versions(release_dir(st)),
                key=lambda: (cache_generation(), release_dir(st)),
            ),
        }
        st._health_holds = holds
    return holds


def _rows_produced_by() -> dict[str, Any] | None:
    """Served from rows, ``produced_by`` of the ``corpus_manifest`` row (the manifest as the import
    keeps it), read as the file is (``parse_produced_by_from_manifest_doc``); None when there is
    none or the rows cannot be read, as :func:`_read_corpus_revision` answers."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    try:
        with read_connection(corpus_ro_engine()) as conn:
            row = intents.corpus_meta_values(conn, ["corpus_manifest"]).get("corpus_manifest")
    except (SQLAlchemyError, RuntimeError):
        logger.warning("health: the corpus manifest row could not be read", exc_info=True)
        return None
    return parse_produced_by_from_manifest_doc(row["value"]) if row else None


def _rows_have_news() -> bool:
    """Served from rows, whether a served news row exists (the root only keys ``news_access``'s
    cache there); ``False`` when the rows cannot be read, as :func:`_content_types` answers."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper.server.news_access import corpus_has_news

    try:
        # Health is anonymous: whether a shown news item exists, for everyone (RFC-138 §4).
        return corpus_has_news(Path(), viewer=Viewer.PUBLIC)
    except (SQLAlchemyError, RuntimeError):
        logger.warning("health: the news rows could not be read", exc_info=True)
        return False


#: The content types this repository registers: a corpus is asked what else it holds only when an
#: extension registers one.
_BUILT_IN_TYPES = frozenset({"podcast_episode", "news_article"})


def _extension_types_registered() -> bool:
    return bool(set(registry()[0]) - _BUILT_IN_TYPES)


def _rows_held_types() -> frozenset[str]:
    """Served from rows, the types with a served public item; empty when the rows cannot be
    read."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    try:
        with read_connection(corpus_ro_engine()) as conn:
            return frozenset(intents.held_content_types(conn, viewer=Viewer.PUBLIC))
    except (SQLAlchemyError, RuntimeError):
        logger.warning("health: the held content types could not be read", exc_info=True)
        return frozenset()


def _type_info(held: frozenset[str]) -> list[ContentTypeInfo] | None:
    """The registered types of ``held``, podcasts and news first, or ``None`` when an extension
    registers none of them. A type nothing registers is not listed here: coverage says it is not
    counted."""
    types = registry()[0]
    mine = [n for n in types if n in held or n == "podcast_episode"]
    if not set(mine) - _BUILT_IN_TYPES:
        return None
    return [
        ContentTypeInfo(
            name=n,
            label=type_label(n),
            card_kind=types[n].card_kind,
            catalogued=types[n].catalogued or n == "podcast_episode",
            searchable=n in _BUILT_IN_TYPES
            or bool((spec := types[n].index_spec) and spec.searchable and spec.part),
        )
        for n in mine
    ]


def _graph_api(request: Request) -> bool:
    return bool(getattr(request.app.state, "graph_api_enabled", False))


def player_client_health(st: Any, overrides: dict[str, str] | None = None) -> dict[str, Any]:
    """The health facts the PLAYER app acts on — and nothing else.

    Served by ``/api/health`` and, because the public edge never lets a signed-out client reach that
    route (it answers the coming-soon page; the player nginx does not proxy it), ALSO by
    ``/api/app/auth/status``, which is public. One computation, two routes, so they cannot drift:

    * ``auth_ready`` — readiness, not just liveness (incident 2026-09-16): platform auth needs BOTH
      a signing secret and a user store. Scoped to deployments that actually authenticate (an OAuth
      provider is configured); tailnet / operator modes run without auth on purpose.
    * ``auth_epoch`` — non-secret fingerprint of the session key (see :func:`_auth_epoch`).
    * ``player_version`` — the released app version, for the native update prompt: the runtime
      override an admin set (``PUT /api/app/admin/release``) when there is one, else the deploy's
      ``APP_PLAYER_VERSION``. Read per request, so a native-only release needs no restart.
    * ``app_versions`` — the same fact for every client app the kernel serves (ADR-168), keyed by
      app id. ``player_version`` stays because installed builds read it.

    *overrides*: the runtime overrides already read (health holds them, so it reads none on the
    loop); ``None`` reads them here.
    """
    auth_configured = getattr(st, "oauth_provider", None) is not None
    auth_ready = not auth_configured or (
        bool(getattr(st, "session_secret", "")) and getattr(st, "app_data_dir", None) is not None
    )
    app_versions = released_app_versions(st, overrides)
    return {
        "auth_ready": auth_ready,
        "auth_epoch": _auth_epoch(getattr(st, "session_secret", "")),
        "player_version": app_versions.get("player"),
        "app_versions": app_versions,
    }


def released_app_versions(st: Any, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Each app's runtime override when set, else its deploy default; apps with neither are absent.

    Deploy defaults: ``player_version`` (``APP_PLAYER_VERSION``) for the player, plus any other
    app's in ``app_version_defaults``.
    """
    defaults: dict[str, str | None] = {
        "player": getattr(st, "player_version", None),
        **(getattr(st, "app_version_defaults", None) or {}),
    }
    served = {app: v for app, v in defaults.items() if v}
    served.update(load_released_versions(release_dir(st)) if overrides is None else overrides)
    return served


def released_player_version(st: Any) -> str | None:
    """The runtime override when set, else the environment default (``None`` = no prompt)."""
    return released_app_versions(st).get("player")


def _auth_epoch(secret: str) -> str | None:
    """Non-secret fingerprint of the session signing key, or ``None`` when auth is unconfigured.

    ``HMAC-SHA256(secret, "auth-epoch")``, truncated. Deliberately an HMAC **keyed by the secret**
    rather than a plain hash OF the secret: a bare digest of a low-entropy secret is brute-forceable
    offline, and this value is served on an unauthenticated endpoint.

    Its only job is to CHANGE when the key changes. That is the moment every previously-issued token
    becomes unverifiable simultaneously — for a server-side reason — and a client that remembers the
    epoch it last saw can then distinguish "my session expired" from "this server rotated its keys
    and invalidated everyone", instead of concluding the user signed out and discarding their cached
    library (incident 2026-09-16).
    """
    if not secret:
        return None
    return hmac.new(secret.encode("utf-8"), b"auth-epoch", hashlib.sha256).hexdigest()[:16]


def _corpus_dir_for_health(
    path: str | None,
    default_output_dir: Path | None,
) -> Path | None:
    """Resolve corpus root for version preflight (optional ``path`` query)."""
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, default_output_dir)
    if isinstance(default_output_dir, Path) and default_output_dir.is_dir():
        return default_output_dir
    return None


@router.get("/health", response_model=HealthResponse)
async def health(
    request: Request,
    path: str | None = Query(
        default=None,
        description=(
            "Optional corpus root for produced_by preflight. When omitted, uses the "
            "server default output_dir when configured."
        ),
    ),
) -> HealthResponse:
    """Server health check."""
    st = request.app.state
    produced_by_raw = None
    corpus_ver = None
    warning = None
    default_output_dir = getattr(st, "output_dir", None)
    anchor = default_output_dir if isinstance(default_output_dir, Path) else None
    corpus_dir: Path | None = None
    if path is not None and str(path).strip():
        try:
            corpus_dir = _corpus_dir_for_health(path, anchor)
        except CorpusPathRequestError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    else:
        corpus_dir = _corpus_dir_for_health(None, anchor)
    from podcast_scraper.db.settings import corpus_served_from_rows

    holds = _holds(st)
    from_rows = corpus_served_from_rows()
    if from_rows:
        produced_by_raw = await holds["produced_by"]()
        corpus_ver, warning = assess_corpus_version_compat(produced_by_raw)
    elif corpus_dir is not None and anchor is not None:
        produced_by_raw = read_manifest_produced_by_under_anchor(corpus_dir, anchor)
        corpus_ver, warning = assess_corpus_version_compat(produced_by_raw)
    corpus_produced_by = None
    if produced_by_raw:
        cv = corpus_code_version(produced_by_raw)
        if cv is not None:
            try:
                corpus_produced_by = CorpusProducedBy.model_validate(produced_by_raw)
            except Exception:
                corpus_produced_by = None
    # Readiness, not just liveness (incident 2026-09-16): platform auth needs BOTH a signing secret
    # and a user store, and without them every authed route fails while the process is perfectly
    # alive — a health check that only proves "the process answers" actively misleads the client.
    #
    # Scoped to deployments that ACTUALLY authenticate (an OAuth provider is configured). The
    # tailnet / operator modes deliberately run with no auth at all; reporting them "degraded"
    # would be crying wolf about a configuration that is working as intended.
    # `app_data_dir` is the same state `app_auth._data_dir` resolves against.
    client = player_client_health(st, await holds["released"]() or {})
    auth_ready = client["auth_ready"]
    if from_rows:
        has_news = await holds["has_news"]()
        content_types = ["podcast_episode"] + (["news_article"] if has_news else [])
    else:
        content_types = _content_types(corpus_dir)
    type_info = None
    if from_rows and _extension_types_registered():
        type_info = _type_info((await holds["held_types"]() or frozenset()) | set(content_types))
        content_types += [t.name for t in type_info or [] if t.name not in content_types]
    return HealthResponse().model_copy(
        update={
            "status": "ok" if auth_ready else "degraded",
            "auth_ready": auth_ready,
            "auth_providers": list((getattr(st, "oauth_providers", None) or {}).keys()),
            "auth_epoch": client["auth_epoch"],
            "code_version": __version__,
            "graph_api": _graph_api(request),
            "corpus_revision": _corpus_revision() if _graph_api(request) else None,
            "player_version": client["player_version"],
            "app_versions": client["app_versions"],
            "min_supported_corpus_code_version": MIN_SUPPORTED_CORPUS_CODE_VERSION,
            "corpus_produced_by": corpus_produced_by,
            "corpus_code_version": corpus_ver,
            "corpus_version_warning": warning,
            "feeds_api": bool(getattr(st, "feeds_api_enabled", False)),
            "operator_config_api": bool(getattr(st, "operator_config_api_enabled", False)),
            "jobs_api": bool(getattr(st, "jobs_api_enabled", False)),
            **_stage_route_flags(st),
            "artifact_kinds": [kind for kind, _suffix in episode_artifact_kinds()],
            "content_types": content_types,
            "content_type_info": type_info,
        }
    )


@router.get("/health/ready")
async def health_ready() -> dict[str, Any]:
    """The ``flotilla.health/1`` body (plan row 37): each component as its background probe last
    read it and each capability's readiness. Always 200 with the body (H7); no IO on the call."""
    from podcast_scraper import build_info
    from podcast_scraper.health_contract import health_body

    return health_body(build_info.image_release() or build_info.deploy_release() or __version__)


def _content_types(corpus_dir: Path | None) -> list[str]:
    """Served from files, ``podcast_episode``, plus ``news_article`` when the corpus dir holds a
    shown news item (served from rows, :func:`_rows_have_news` is held instead)."""
    types = ["podcast_episode"]
    if corpus_dir is not None:
        from podcast_scraper.server.news_access import corpus_has_news

        try:
            # Anonymous (RFC-138 §4); viewer_access is not imported here, app_auth imports health.
            if corpus_has_news(Path(corpus_dir), viewer=Viewer.PUBLIC):
                types.append("news_article")
        except OSError:
            pass
    return types


#: Health flags a stage router serves (``RouterMount.advertises``), reported from what is mounted.
_STAGE_ROUTE_FLAGS = ("explore_api", "cil_queries_api", "corpus_persons_api")


def _stage_route_flags(st: Any) -> dict[str, bool]:
    """Each stage flag: true exactly when a router advertising it is mounted in this app. An app
    built without ``_mount_extension_routers`` (a bare test app) keeps the schema defaults."""
    mounted = getattr(st, "stage_routes_advertised", None)
    if mounted is None:
        return {}
    return {flag: flag in mounted for flag in _STAGE_ROUTE_FLAGS}
