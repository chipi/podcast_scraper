"""Enrichment-layer HTTP routes (RFC-088 / Epic #1101 chunk 1 sub-6).

Six routes total:

* ``POST /api/jobs/enrichment`` — enqueue a corpus_enrichment job
  (mirrors ``POST /api/jobs`` for pipeline jobs).
* ``GET  /api/enrichment/status`` — current live status (reads
  ``.viewer/enrichment_status.json``).
* ``GET  /api/enrichment/health`` — per-enricher health snapshot
  (reads ``.viewer/enrichment_health.json``); ``?enricher_id=…``
  filter narrows to one.
* ``POST /api/enrichment/health/{enricher_id}/re-enable`` — operator
  manual recovery; mirrors ``podcast enrich --re-enable``.
* ``GET  /api/enrichment/metrics`` — windowed metric snapshot
  (chunk-1 ships the route + empty payload; chunks 3–4 populate via
  ``<eval root>/enrichment/<id>/history.jsonl``; chunk 6 viewer panel
  consumes).
* ``GET  /api/enrichment/run-summary`` — most recent
  ``enrichments/run_summary.json`` (or ``{}`` when none yet).
* ``GET  /api/enrichment/events`` — JSONL event slice from
  ``enrichments/run.jsonl`` (filter by ``enricher_id`` / ``event_type``
  / ``limit``).

The ``podcast_obs/sources/enrichment.py`` MCP source (sub-7) reads
these routes via httpx; the viewer Operator-tab Enrichment panel
(chunk 6) consumes the same surface.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from podcast_scraper.enrichment.events import append_event, build_health_re_enabled
from podcast_scraper.enrichment.health import HealthRegistry
from podcast_scraper.enrichment.status import read_status
from podcast_scraper.server.jobs import (
    COMMAND_ENRICHMENT,
    enqueue_enrichment_job,
    list_jobs_snapshot,
    schedule_post_submit,
)
from podcast_scraper.server.operator_paths import (
    viewer_operator_extras_source,
    viewer_operator_yaml_path,
)
from podcast_scraper.server.pipeline_docker_factory import validate_operator_pipeline_extras
from podcast_scraper.server.profile_presets import validate_operator_profile_allowed
from podcast_scraper.server.routes.index_rebuild import _resolve_corpus_root

logger = logging.getLogger(__name__)


router = APIRouter(tags=["enrichment"])


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class EnrichmentJobRequest(BaseModel):
    """Body for ``POST /api/jobs/enrichment``."""

    only: list[str] | None = Field(default=None, description="Enricher ids to include.")
    skip: list[str] | None = Field(default=None, description="Enricher ids to skip.")
    corpus_only: bool = Field(default=False, description="Skip the episode-scope phase.")
    # RFC-118 §5: the first-class full-re-derive lever. Re-enriches everything,
    # ignoring staleness gates and incremental caches (the executor bypasses the
    # per-enricher delta cursors when the CLI gets --force).
    force: bool = Field(
        default=False,
        description="Explicit FULL re-derive: ignore staleness + incremental caches.",
    )


class EnricherFreshnessRowModel(BaseModel):
    """One enricher's freshness verdict (RFC-118 §5)."""

    enricher_id: str
    scope: str
    stale: bool
    reasons: list[str] = Field(default_factory=list)
    last_status: str | None = None
    last_computed_at: str | None = None
    current_version: str
    output_version: str | None = None
    # Switched off in the corpus operator YAML. Such a row is never ``stale`` and never
    # drives ``reenrich_recommended`` — a decision must not look like outstanding work.
    # Mirrors the ``enabled`` / ``disabled_by`` join this module's health endpoint already
    # does (#1921); the staleness surface simply never had it.
    disabled: bool = False


class EnrichmentStatsEnvelope(BaseModel):
    """Response for ``GET /api/enrichment/stats`` — mirror of ``IndexStatsEnvelope``."""

    reenrich_recommended: bool = False
    reenrich_reasons: list[str] = Field(default_factory=list)
    enrichers: list[EnricherFreshnessRowModel] = Field(default_factory=list)
    artifact_newest_mtime: str | None = None
    last_run_status: str | None = None
    last_run_finished_at: str | None = None
    corpus_path: str | None = None


class EnrichmentJobAccepted(BaseModel):
    """202 response shape for POST /api/jobs/enrichment."""

    job_id: str
    status: str
    corpus_path: str
    queue_position: int | None = None


class HealthReEnableRequest(BaseModel):
    """POST body for /api/enrichment/health/{id}/re-enable."""

    reason: str = Field(default="manual re_enable via API", min_length=1, max_length=500)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _corpus_and_operator(request: Request, path: str | None) -> tuple[Path, Path | None]:
    """Resolve corpus root + operator YAML path the same way as pipeline routes."""
    anchor = getattr(request.app.state, "output_dir", None)
    corpus = _resolve_corpus_root(path, anchor)
    if corpus is None:
        raise HTTPException(
            status_code=400,
            detail="Corpus path is required (query or server default).",
        )
    if not bool(getattr(request.app.state, "jobs_api_enabled", False)):
        raise HTTPException(status_code=500, detail="jobs_api is not enabled.")
    try:
        operator_yaml = viewer_operator_yaml_path(request.app, corpus)
    except Exception:  # pragma: no cover - same defensive pattern as pipeline route
        operator_yaml = None
    return corpus, operator_yaml


async def _kickoff_job(request: Request, corpus: Path, rec: dict[str, Any]) -> None:
    await schedule_post_submit(request.app, corpus, rec)


# ---------------------------------------------------------------------------
# POST /api/jobs/enrichment
# ---------------------------------------------------------------------------


async def _validate_docker_job_prereqs(
    request: Request, corpus: Path, operator_yaml: Path | None
) -> None:
    """Fail fast (400) on an invalid extras declaration / disallowed profile.

    Peer of the pipeline route (#1069): enrichment spawns through the same docker factory,
    so an invalid operator config must 400 here rather than 202-ing and crashing inside the
    container at spawn time. ``operator_yaml`` is None only when its path couldn't be
    resolved (defensive helper) — nothing to profile-validate in that case.
    """
    pipe_mode = getattr(request.app.state, "pipeline_exec_mode", "")
    try:
        await asyncio.to_thread(
            validate_operator_pipeline_extras,
            viewer_operator_extras_source(request.app, corpus),
            pipe_mode,
        )
        if operator_yaml is not None:
            await asyncio.to_thread(validate_operator_profile_allowed, operator_yaml)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/jobs/enrichment",
    response_model=EnrichmentJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_enrichment_job(
    request: Request,
    body: EnrichmentJobRequest | None = None,
    path: str | None = Query(default=None, description="Corpus output directory."),
) -> EnrichmentJobAccepted:
    """Enqueue a ``corpus_enrichment`` job (202 + optional queue position)."""
    corpus, operator_yaml = _corpus_and_operator(request, path)
    await _validate_docker_job_prereqs(request, corpus, operator_yaml)
    body = body or EnrichmentJobRequest()
    # Same profile-driven derivation as the pipeline auto-chain: without it, a
    # UI/API-triggered (force) pass warn-skips topic_similarity/topic_consensus —
    # the exact enrichers RFC-118's full-re-derive lever exists to re-derive.
    from podcast_scraper.enrichment.spawn_params import (
        derive_enrichment_job_params,
        enrichment_submit_refusal,
    )

    profile, with_ml = await asyncio.to_thread(derive_enrichment_job_params, operator_yaml)
    refusal = await asyncio.to_thread(enrichment_submit_refusal, profile, operator_yaml)
    if refusal is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=refusal)
    rec = await asyncio.to_thread(
        enqueue_enrichment_job,
        corpus,
        only=body.only,
        skip=body.skip,
        corpus_only=body.corpus_only,
        operator_yaml=operator_yaml,
        profile=profile,
        with_ml=with_ml,
        force=body.force,
    )
    # Kickoff in background (same idiom as pipeline route).
    asyncio.create_task(_kickoff_job(request, corpus, rec))
    qp = None
    if rec.get("status") == "queued":
        snap = await asyncio.to_thread(list_jobs_snapshot, corpus)
        for row in snap:
            if str(row.get("job_id")) == str(rec.get("job_id")):
                qp = row.get("queue_position")
                if isinstance(qp, int):
                    break
                qp = None
    return EnrichmentJobAccepted(
        job_id=str(rec["job_id"]),
        status=str(rec["status"]),
        corpus_path=os.path.normpath(str(corpus.resolve())),
        queue_position=qp,
    )


# ---------------------------------------------------------------------------
# GET /api/enrichment/status
# ---------------------------------------------------------------------------


@router.get("/enrichment/status")
async def get_enrichment_status(
    request: Request,
    path: str | None = Query(default=None, description="Corpus output directory."),
) -> dict[str, Any]:
    """Return the current live status (``{}`` when the file is absent / corrupt)."""
    corpus, _op = _corpus_and_operator(request, path)
    payload = await asyncio.to_thread(read_status, corpus)
    return payload or {"available": False, "reason": "no status yet"}


# ---------------------------------------------------------------------------
# GET /api/enrichment/health
# ---------------------------------------------------------------------------


@router.get("/enrichment/health")
async def get_enrichment_health(
    request: Request,
    path: str | None = Query(default=None, description="Corpus output directory."),
    enricher_id: str | None = Query(default=None, description="Narrow to a single enricher id."),
) -> dict[str, Any]:
    """Per-enricher health: failure/circuit state PLUS whether the enricher is switched on.

    ``enabled`` and ``disabled_by`` are joined in from the resolved enrichment config (#1921).
    Without them this endpoint could not distinguish "healthy and idle" from "switched off": an
    operator-disabled enricher reports ``auto_disabled: false``, ``circuit_state: "closed"``,
    ``consecutive_failures: 0`` — every field green — while never running. Five of prod's nine
    enrichers sat that way for 8-9 days and the payload said nothing was wrong, because
    ``auto_disabled`` only covers the failure-driven path and nothing covered the operator one.

    ``stale_days`` is the age of ``last_run_at``, for the same reason: a corpus can outgrow an
    enricher's last run by hundreds of episodes with no field saying so.
    """
    corpus, operator_yaml_path = _corpus_and_operator(request, path)
    registry = HealthRegistry(corpus)
    await asyncio.to_thread(registry.load)
    snap = registry.all()
    enabled_map = await asyncio.to_thread(_resolved_enabled_map, corpus)

    def _row(eid: str, h: Any) -> dict[str, Any]:
        row = _health_to_dict(h)
        row.update(_enablement_fields(eid, enabled_map, bool(row.get("auto_disabled"))))
        row["stale_days"] = _stale_days(row.get("last_run_at"))
        return row

    if enricher_id is not None:
        h = snap.get(enricher_id)
        if h is None:
            return {"available": False, "reason": f"no record for {enricher_id!r}"}
        return {"enricher_id": enricher_id, **_row(enricher_id, h)}
    return {
        "enrichers": {eid: _row(eid, h) for eid, h in snap.items()},
    }


# ---------------------------------------------------------------------------
# POST /api/enrichment/health/{enricher_id}/re-enable
# ---------------------------------------------------------------------------


@router.post("/enrichment/health/{enricher_id}/re-enable")
async def re_enable_enricher_route(
    enricher_id: str,
    request: Request,
    body: HealthReEnableRequest | None = None,
    path: str | None = Query(default=None, description="Corpus output directory."),
) -> dict[str, Any]:
    """Operator manual recovery — same effect as ``podcast enrich --re-enable``."""
    corpus, _op = _corpus_and_operator(request, path)
    body = body or HealthReEnableRequest()
    registry = HealthRegistry(corpus)
    await asyncio.to_thread(registry.load)
    record = registry.re_enable(enricher_id, reason=body.reason, clear_cooldown=True)
    await asyncio.to_thread(registry.save)
    # Audit-trail: append the manual-recovery event to the JSONL log so the
    # MCP enrichment_recent_events tool surfaces it alongside the executor's
    # own events. Best-effort — never break the response on log-write failure.
    jsonl_path = corpus / "enrichments" / "run.jsonl"
    try:
        await asyncio.to_thread(
            append_event,
            jsonl_path,
            build_health_re_enabled(
                enricher_id=enricher_id,
                operator_id=None,
                reset_counter=True,
                cleared_cooldown=True,
                reason=body.reason,
            ),
        )
    except OSError as exc:
        logger.warning("enrichment re_enable event append failed: %s", exc)
    return {"enricher_id": enricher_id, **_health_to_dict(record)}


# ---------------------------------------------------------------------------
# GET /api/enrichment/metrics
# ---------------------------------------------------------------------------


@router.get("/enrichment/metrics")
async def get_enrichment_metrics(
    request: Request,
    path: str | None = Query(default=None, description="Corpus output directory."),
    enricher_id: str | None = Query(default=None, description="Narrow to a single enricher id."),
    window: str = Query(default="24h", description="Time window (e.g. 1h / 24h / 7d)."),
) -> dict[str, Any]:
    """Per-enricher metrics: the last run's summary, and a rollup over ``window``.

    ``per_enricher`` is the last completed run's summary (``run_summary.json``), as before.
    ``window_rollup`` aggregates every ``enrichment.enricher.completed`` event in
    ``enrichments/run.jsonl`` newer than ``window`` (``90m`` / ``24h`` / ``7d``): runs, failed,
    mean and max duration, records written and retries per enricher. The window used to be
    echoed and ignored.
    """
    corpus, _op = _corpus_and_operator(request, path)
    summary_payload = await asyncio.to_thread(_read_run_summary, corpus)
    rollup = await asyncio.to_thread(_window_rollup, corpus, window, enricher_id)
    out: dict[str, Any] = {
        "window": window,
        "per_enricher": {},
        "window_rollup": rollup,
    }
    per_enricher = (summary_payload or {}).get("per_enricher") or {}
    if enricher_id is not None:
        per_enricher = (
            {enricher_id: per_enricher[enricher_id]} if enricher_id in per_enricher else {}
        )
    out["per_enricher"] = per_enricher
    return out


# ---------------------------------------------------------------------------
# GET /api/enrichment/run-summary
# ---------------------------------------------------------------------------


@router.get("/enrichment/run-summary")
async def get_enrichment_run_summary(
    request: Request,
    path: str | None = Query(default=None, description="Corpus output directory."),
) -> dict[str, Any]:
    """GET /api/enrichment/run-summary — last completed run summary."""
    corpus, _op = _corpus_and_operator(request, path)
    payload = await asyncio.to_thread(_read_run_summary, corpus)
    return payload or {"available": False, "reason": "no run yet"}


# ---------------------------------------------------------------------------
# GET /api/enrichment/stats (RFC-118 §5)
# ---------------------------------------------------------------------------


@router.get("/enrichment/stats", response_model=EnrichmentStatsEnvelope)
async def get_enrichment_stats(
    request: Request,
    path: str | None = Query(default=None, description="Corpus output directory."),
) -> EnrichmentStatsEnvelope:
    """Corpus enrichment freshness — the enrichment mirror of ``GET /api/index/stats``.

    Per-enricher freshness rows plus a rolled-up ``reenrich_recommended`` flag with
    typed reasons, computed from on-disk envelopes/run-summary/artifact mtimes only.
    The lever this recommends is ``POST /api/jobs/enrichment`` with ``force=true``.
    """
    from podcast_scraper.server.enrichment_staleness import compute_enrichment_staleness

    corpus, _op = _corpus_and_operator(request, path)
    fields = await asyncio.to_thread(compute_enrichment_staleness, corpus)
    return EnrichmentStatsEnvelope(
        reenrich_recommended=fields.reenrich_recommended,
        reenrich_reasons=fields.reenrich_reasons,
        enrichers=[
            EnricherFreshnessRowModel(
                enricher_id=r.enricher_id,
                scope=r.scope,
                stale=r.stale,
                reasons=r.reasons,
                last_status=r.last_status,
                last_computed_at=r.last_computed_at,
                current_version=r.current_version,
                output_version=r.output_version,
            )
            for r in fields.enrichers
        ],
        artifact_newest_mtime=fields.artifact_newest_mtime,
        last_run_status=fields.last_run_status,
        last_run_finished_at=fields.last_run_finished_at,
        corpus_path=os.path.normpath(str(corpus.resolve())),
    )


# ---------------------------------------------------------------------------
# GET /api/enrichment/events
# ---------------------------------------------------------------------------


@router.get("/enrichment/events")
async def get_enrichment_events(
    request: Request,
    path: str | None = Query(default=None, description="Corpus output directory."),
    enricher_id: str | None = Query(default=None, description="Filter by enricher_id."),
    event_type: str | None = Query(default=None, description="Filter by event_type."),
    limit: int = Query(default=50, ge=1, le=500, description="Max events to return."),
) -> dict[str, Any]:
    """Return a slice of the JSONL event stream (most recent first).

    Reads ``enrichments/run.jsonl`` directly. Missing file → empty list.
    """
    corpus, _op = _corpus_and_operator(request, path)
    events = await asyncio.to_thread(_read_events_tail, corpus, limit, enricher_id, event_type)
    return {"events": events, "count": len(events)}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


_WINDOW_UNITS = {"m": 60, "h": 3600, "d": 86400}


def _window_seconds(window: str) -> int:
    """``90m`` / ``24h`` / ``7d`` in seconds; 400 on anything else."""
    import re

    m = re.fullmatch(r"\s*(\d+)\s*([mhd])\s*", window or "")
    if not m:
        raise HTTPException(status_code=400, detail="window must look like 90m, 24h or 7d")
    return int(m.group(1)) * _WINDOW_UNITS[m.group(2)]


def _window_rollup(corpus: Path, window: str, enricher_id: str | None) -> dict[str, Any]:
    """Per-enricher totals of the ``enricher.completed`` events newer than ``window``."""
    from datetime import datetime, timedelta, timezone

    from podcast_scraper.db.settings import corpus_served_from_rows
    from podcast_scraper.enrichment.events import EVENT_ENRICHER_COMPLETED

    cutoff = datetime.now(timezone.utc) - timedelta(seconds=_window_seconds(window))
    acc: dict[str, dict[str, Any]] = {}

    def _add(eid: Any, completed: Mapping[str, Any]) -> None:
        if not isinstance(eid, str) or (enricher_id is not None and eid != enricher_id):
            return
        row = acc.setdefault(
            eid,
            {"runs": 0, "failed": 0, "duration_ms": [], "records_written": 0, "retries": 0},
        )
        row["runs"] += 1
        if completed.get("status") != "ok":
            row["failed"] += 1
        row["duration_ms"].append(int(completed.get("duration_ms") or 0))
        row["records_written"] += int(completed.get("records_written") or 0)
        row["retries"] += int(completed.get("retries") or 0)

    if corpus_served_from_rows():
        # Each run's per-enricher outcome, timed by the run's end rather than each enricher's.
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection
        from podcast_scraper.db.intents import enrichment_runs_since

        with read_connection(corpus_ro_engine()) as conn:
            runs = enrichment_runs_since(conn, cutoff)
        for run in runs:
            per = (run["summary"] or {}).get("per_enricher")
            for eid, completed in (per if isinstance(per, dict) else {}).items():
                if isinstance(completed, Mapping):
                    _add(eid, completed)
    else:
        path = corpus / "enrichments" / "run.jsonl"
        try:
            fh = path.open(encoding="utf-8")
        except OSError:
            return {}
        with fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict) or ev.get("event_type") != EVENT_ENRICHER_COMPLETED:
                    continue
                try:
                    ts = datetime.fromisoformat(str(ev.get("ts")).replace("Z", "+00:00"))
                except ValueError:
                    continue
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if ts >= cutoff:
                    _add(ev.get("enricher_id"), ev)
    out: dict[str, Any] = {}
    for eid, row in acc.items():
        durations = row.pop("duration_ms")
        row["mean_duration_ms"] = round(sum(durations) / len(durations)) if durations else 0
        row["max_duration_ms"] = max(durations) if durations else 0
        out[eid] = row
    return out


def _health_to_dict(h: Any) -> dict[str, Any]:
    """Convert an ``EnricherHealth`` dataclass to a serialisable dict."""
    from dataclasses import asdict

    return asdict(h)


def _resolved_enabled_map(corpus_root: Path) -> dict[str, bool]:
    """``{enricher_id: enabled}`` from the resolved (profile + operator) enrichment config.

    Same merge ``GET /api/enrichment/config`` reports, so health and config cannot disagree.
    Any failure to read config yields ``{}``, which makes the health rows report ``enabled: None``
    (unknown) rather than guessing ``true`` — a wrong "on" is exactly the failure this closes.
    """
    try:
        from podcast_scraper.server.routes.enrichment_config import (
            _deep_merge,
            _read_operator_yaml,
            _read_profile_block,
        )

        operator_yaml = _read_operator_yaml(corpus_root)
        raw_block = operator_yaml.get("enrichment")
        operator_block = raw_block if isinstance(raw_block, dict) else {}
        raw_profile = operator_yaml.get("profile")
        profile = raw_profile if isinstance(raw_profile, str) else None
        resolved = _deep_merge(_read_profile_block(profile), operator_block)
    except Exception:  # noqa: BLE001 — health must never 500 because config is unreadable
        return {}
    enrichers = resolved.get("enrichers")
    if not isinstance(enrichers, dict):
        return {}
    out: dict[str, bool] = {}
    for eid, spec in enrichers.items():
        out[str(eid)] = not (isinstance(spec, dict) and spec.get("enabled") is False)
    return out


def _enablement_fields(
    eid: str, enabled_map: dict[str, bool], auto_disabled: bool = False
) -> dict[str, Any]:
    """``enabled`` + ``disabled_by`` for one enricher.

    ``disabled_by`` names WHICH mechanism switched it off, because the two need different
    remedies: ``operator`` is a config edit, ``auto`` is the re-enable endpoint after the
    underlying failure is fixed. ``None`` when the enricher is running.

    ``auto`` was documented here from the start and never returned: this read only the resolved
    CONFIG map, which knows nothing about the circuit breaker. An auto-disabled enricher therefore
    reported ``enabled: true, disabled_by: null`` — the field claiming it was running, at the exact
    moment its own remedy was the one thing the operator needed to be told. The separate
    ``auto_disabled`` flag was the only tell, which defeats the point of a field whose whole job is
    to name the mechanism.

    Auto takes precedence over operator: if both apply, re-enabling is what unblocks it.
    """
    if auto_disabled:
        return {"enabled": False, "disabled_by": "auto"}
    if not enabled_map:
        return {"enabled": None, "disabled_by": None}
    enabled = enabled_map.get(eid)
    if enabled is None:
        return {"enabled": None, "disabled_by": None}
    return {"enabled": enabled, "disabled_by": None if enabled else "operator"}


def _stale_days(last_run_at: Any) -> int | None:
    """Whole days since ``last_run_at``; ``None`` when never run or unparsable."""
    if not isinstance(last_run_at, str) or not last_run_at:
        return None
    try:
        ts = datetime.fromisoformat(last_run_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max(0, (datetime.now(timezone.utc) - ts).days)


def _read_run_summary(corpus_root: Path) -> dict[str, Any] | None:
    """The last run's summary (None on missing/corrupt); served from rows, the newest
    ``enrichment_runs`` row's (``run_summary.read_run_summary``)."""
    from podcast_scraper.enrichment.run_summary import read_run_summary

    return read_run_summary(corpus_root)


def _read_events_tail(
    corpus_root: Path,
    limit: int,
    enricher_id: str | None,
    event_type: str | None,
) -> list[dict[str, Any]]:
    """Read the JSONL event stream tail, filter by ``enricher_id`` / ``event_type``."""
    path = corpus_root / "enrichments" / "run.jsonl"
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    out: list[dict[str, Any]] = []
    # Walk newest-first to populate up to ``limit`` matching events.
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if enricher_id is not None and event.get("enricher_id") != enricher_id:
            continue
        if event_type is not None and event.get("event_type") != event_type:
            continue
        out.append(event)
        if len(out) >= limit:
            break
    return out


__all__ = [
    "COMMAND_ENRICHMENT",
    "EnrichmentJobAccepted",
    "EnrichmentJobRequest",
    "HealthReEnableRequest",
    "router",
]
