"""GET /api/ops/summary — prod observability control-plane glance (#803).

Returns the same cross-source summary the ``podcast_obs`` CLI/MCP produce, so the viewer's Ops
view shows a human exactly what an agent sees. Reads ``PODCAST_OBS_*`` from the server env;
defaults the observed target to *this* server so health/version/runs work with zero config,
and the external sources (deploys / cost / logs / errors / alerts) light up when their read-scoped
tokens are present. ``podcast_obs`` is light-dep and pulls no MCP SDK, so importing it is cheap.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["ops"])

# The api container serves /api on 8000 (GH-745); the fallback when a request has no server address.
_LOCAL_API_BASE = "http://127.0.0.1:8000"


def _local_api_base(request: Request) -> str:
    """This server, on the port it listens on (from the connection, so a proxy's Host header does
    not matter): a dev server on another port probed 8000 and reported itself unreachable."""
    server = request.scope.get("server")
    if server and len(server) >= 2 and isinstance(server[1], int):
        return f"http://127.0.0.1:{server[1]}"
    return _LOCAL_API_BASE


# Keep the endpoint responsive: a configured-but-unreachable source shouldn't hang the dashboard.
# summary() fans out to several backends sequentially, so keep the per-probe timeout tight.
_WEB_TIMEOUT = 4.0


# Deliberately a SYNC ``def`` (not ``async``): ``summary()`` makes blocking ``httpx`` calls, so
# Starlette runs this handler in a threadpool — it must not block the event loop.
@router.get("/ops/summary")
def ops_summary(request: Request) -> dict:
    """Cross-source prod-state summary (live / unconfigured / failed + per-source envelopes)."""
    from podcast_obs.aggregate import summary as obs_summary
    from podcast_obs.config import ObservabilityConfig

    target = ObservabilityConfig.load().target()
    overrides: dict = {"timeout": _WEB_TIMEOUT}
    if not target.api_base:
        overrides["api_base"] = _local_api_base(request)
        # Probing itself, it goes as the caller: an admin session passes the operator gate on
        # /api/jobs where an anonymous probe got 403 on a server without an operator key.
        overrides["cookie"] = request.headers.get("cookie")
    target = replace(target, **overrides)
    data: dict = obs_summary(target)["data"]
    return data


@router.get("/ops/cache-stats")
def ops_cache_stats() -> dict:
    """Per-namespace hit/miss/size + build-time-saved for the central in-process perf caches
    (``podcast_scraper.perf_cache``): the consumer read caches (``app_catalog_rows``,
    ``app_slug_index``, ``app_kg_entity_index``, ``app_corpus_artifact``, ``app_corpus_signals``)
    plus the operator ones (``index_stats``, ``digest_bands``, ``catalog_feeds``). Each carries
    ``hit_rate_pct``, ``avg_build_ms`` (miss cost) and ``est_saved_seconds`` (wall-clock saved on
    hits) — "are the caches earning their keep?" without a profiler. Surfaced to the obs MCP via
    ``prod_cache_stats``.
    """
    from podcast_scraper import perf_cache
    from podcast_scraper.extensions import extension_cache_stats

    # Caches extensions keep outside perf_cache, e.g. the player's `related` ("More like this").
    return {"namespaces": perf_cache.stats(), **extension_cache_stats()}


#: The 11 credentials deploy-prod stages into tmpfs (ADR-115, not in this repository) — mirrors
#: the deploy workflow's secret-staging action. On 2026-08-18 the ENTIRE staging dir was missing and
#: it took ~5 hours, two wrong diagnoses, a deleted live key and three deploys to establish that.
#: GET /api/ops/secrets/status answers it in one request (#1690).
_EXPECTED_SECRETS = (
    "openai_api_key",
    "anthropic_api_key",
    "gemini_api_key",
    "mistral_api_key",
    "deepseek_api_key",
    "grok_api_key",
    "deepgram_api_key",
    "litellm_api_key",
    "podcast_sentry_dsn_api",
    "podcast_sentry_dsn_pipeline",
    "app_operator_api_key",
)

#: Where staged secrets appear: docker-secrets mount inside a container, host tmpfs outside.
_SECRETS_DIRS = ("/run/secrets", "/dev/shm/podcast-secrets")


@router.get("/ops/secrets/status")
def ops_secrets_status() -> dict:
    """Presence/size/hash-prefix of every staged secret — VALUES NEVER CROSS THIS BOUNDARY.

    Three states, deliberately distinct (the first diagnostic written during the outage
    collapsed them into one 'ABSENT' by swallowing the read error — the same bug class it was
    hunting): ``present=false`` (missing), ``present=true, bytes=0`` (empty), and
    ``present=true, readable=false`` (exists but cannot be read). The 12-char sha256 prefix is
    what makes 'present' actionable: compare it against the gateway's token hash to tell
    'present' from 'present and correct' without ever seeing the value.
    """
    import hashlib

    override = os.environ.get("PODCAST_SECRETS_STATUS_DIR")
    candidates = (override,) if override else _SECRETS_DIRS
    base = next((Path(d) for d in candidates if d and Path(d).is_dir()), None)
    rows = []
    for name in _EXPECTED_SECRETS:
        path = base / name if base is not None else None
        if path is None or not path.exists():
            rows.append(
                {
                    "name": name,
                    "present": False,
                    "readable": None,
                    "bytes": None,
                    "sha256_prefix": None,
                }
            )
            continue
        try:
            value = path.read_bytes()
        except OSError:
            rows.append(
                {
                    "name": name,
                    "present": True,
                    "readable": False,
                    "bytes": None,
                    "sha256_prefix": None,
                }
            )
            continue
        rows.append(
            {
                "name": name,
                "present": True,
                "readable": True,
                "bytes": len(value),
                "sha256_prefix": hashlib.sha256(value).hexdigest()[:12] if value else None,
            }
        )
    return {"dir": str(base) if base is not None else None, "secrets": rows}


#: Minimum seconds between live gateway auth probes — the endpoint makes a real upstream call.
_GATEWAY_PROBE_MIN_INTERVAL_S = 10.0
_gateway_probe_last: list[float] = []


@router.get("/ops/gateway/auth")
def ops_gateway_auth() -> dict:
    """Does the credential THIS CONTAINER actually holds authenticate against the gateway?

    The probe deliberately uses ``LITELLM_API_KEY`` from the process env — the value the
    secrets shim exported from ``/run/secrets/`` — because that is what a container actually
    receives. The 2026-08-18 D5 probe reported 401 for an evening while the stack held a good
    key, through two bugs this design cannot reproduce: it ran without the secrets overlay
    (key never mounted) and with ``--entrypoint python`` (shim skipped, env never exported).
    Probing from inside the serving process tests the mounted+exported path end to end.

    Returns hash prefix only, never the key. The gateway KEYS listing stays workflow-side
    (mint-prod-gateway-key action=list): it needs the LiteLLM master key, which lives outside
    this container on purpose (#1689).
    """
    import hashlib
    import time as _time

    import httpx

    now = _time.monotonic()
    if _gateway_probe_last and now - _gateway_probe_last[-1] < _GATEWAY_PROBE_MIN_INTERVAL_S:
        raise HTTPException(status_code=429, detail="gateway auth probe rate-limited; retry soon.")
    _gateway_probe_last[:] = [now]

    base = (os.environ.get("LITELLM_API_BASE") or "").rstrip("/")
    key = os.environ.get("LITELLM_API_KEY") or ""
    if not base:
        return {
            "base": None,
            "key_present": bool(key),
            "http_status": None,
            "ok": False,
            "detail": "LITELLM_API_BASE not set in this container",
        }
    if not key:
        return {
            "base": base,
            "key_present": False,
            "http_status": None,
            "ok": False,
            "detail": "LITELLM_API_KEY not set — the shim exported nothing (the 2026-08-18 shape)",
        }
    try:
        resp = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=5.0)
        status = resp.status_code
    except httpx.HTTPError as exc:
        return {
            "base": base,
            "key_present": True,
            "http_status": None,
            "ok": False,
            "detail": f"gateway unreachable: {type(exc).__name__}",
        }
    return {
        "base": base,
        "key_present": True,
        "key_sha256_prefix": hashlib.sha256(key.encode()).hexdigest()[:12],
        "http_status": status,
        "ok": status == 200,
    }


# The corpus reads below replace inspect-prod-corpus.yml's measurements (#1688): reading prod
# state must not cost an approval click, a browser, and ~40s of runner start. All are
# side-effect-free GETs.


def _unavailable_from_rows(what: str) -> dict:
    """A files-only audit's answer: ``UNAVAILABLE`` with ``"source": "rows"`` (database,
    2026-11-30), rather than a verdict from a directory that is not the corpus."""
    return {
        "verdict": "UNAVAILABLE",
        "source": "rows",
        "reason": f"{what} audits the corpus files; the corpus is served from its rows",
    }


@router.get("/ops/corpus/integrity")
def ops_corpus_integrity(request: Request) -> dict:
    """GI integrity: ``UNAVAILABLE`` (:func:`_unavailable_from_rows`), the corpus has no files to
    audit."""
    return _unavailable_from_rows("GI integrity")


@router.get("/ops/corpus/preprocessing")
def ops_corpus_preprocessing(request: Request) -> dict:
    """Preprocessing damage assessment: ``UNAVAILABLE`` (:func:`_unavailable_from_rows`), the
    corpus has no files to audit."""
    return _unavailable_from_rows("The preprocessing assessment")


def _rows_usage() -> dict:
    """The corpus tables' footprint, each with its indexes and TOAST (a partitioned table with its
    partitions'), largest first."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import corpus_table_sizes

    with read_connection(corpus_ro_engine()) as conn:
        sizes = corpus_table_sizes(conn)
    by_table: list[dict[str, Any]] = [{"path": name, "bytes": size} for name, size in sizes]
    return {
        "total_bytes": sum(d["bytes"] for d in by_table),
        "by_directory": by_table,
        "source": "rows",
    }


@router.get("/ops/corpus/usage")
def ops_corpus_usage(request: Request) -> dict:
    """The corpus tables' footprint with ``"source": "rows"`` (database, 2026-11-30): the corpus
    directory may be absent."""
    return _rows_usage()
