"""Canonical observability event emitter — the vendor-neutral emit side (ADR-119).

The app produces structured JSONL events through ONE function; *shipping* them to a
backend is an external, pluggable concern (a collection agent — Alloy today — tails
process stdout and the corpus JSONL files and forwards to VictoriaLogs/Loki/anywhere).
Nothing here imports a Grafana/Loki/vendor SDK. The contract is just the canonical
envelope on two channels.

Envelope (every event)::

    {"ts": "<iso8601-utc>", "schema": 1, "event_type": "<name>", ...fields}

Two sinks (``sink=``):

- ``"log"`` — one JSON line to the ``podcast_scraper.events`` logger → process
  stdout. Use for events emitted where there is no persistent corpus to write to:
  the ephemeral pipeline-runner containers (``llm_cost``, ``pipeline_stage``,
  ``run_timing``). A collection agent captures the container stdout.
- ``"file"`` — append the line to a per-corpus JSONL file. Use for serve-side
  events tied to a corpus that must persist for volume roll-ups even with no agent
  attached (``search_query``, ``listen``, ``job``).

Telemetry MUST NEVER break the caller: every path is wrapped and swallows errors.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Bump when the envelope shape changes in a non-additive way (consumers key on it).
EVENT_SCHEMA = 1

# Dedicated logger so a shipping agent / handler can target the event stream
# distinctly from ordinary app logs if it wants. Propagates to the root by default
# (→ stdout), which is all the reference Alloy sink needs.
_event_logger = logging.getLogger("podcast_scraper.events")
_fallback_logger = logging.getLogger(__name__)

# Default corpus-relative path per file-sink event type. Callers may override with
# an explicit ``path=``. Unknown event types fall back to ``events/<type>.jsonl``.
#
# NEVER MAP AN EVENT TYPE INTO A FILE SOMETHING ELSE REWRITES. ``emit_event`` APPENDS; a mutable
# registry is read-all / serialise-all / rename. ``"job"`` used to point at
# ``.viewer/jobs.jsonl``, which ``server.pipeline_job_registry.write_jobs_atomic`` rewrote
# WHOLE on every status change (the registry has since moved to the ``corpus.jobs`` table; the
# rule holds for any mutable file), so the first ``emit_event("job", ...)`` would have both
# (a) appended a row the next registry write silently deletes, and (b) been parsed BY
# ``read_jobs`` as a job record — a well-formed envelope with no ``job_id`` lands in the
# ``no_id`` bucket of ``_dedupe_job_rows_by_id`` and is carried into the rewritten registry.
#
# It was dead config that looked like a supported feature, which is the dangerous kind: the next
# person wanting job events reaches for the entry already sitting there. REMOVED rather than
# repointed, because the fallback documented above already resolves ``"job"`` to the append-only
# ``events/job.jsonl`` — the better end state, reached with less code. The same
# append-only-vs-mutable confusion is what broke ``podcast-ingest-stalled`` for its whole life
# (12260e8d2 here, 9bc438f in homelab).
#
# ``tests/unit/podcast_scraper/obs/test_event_sink_paths.py`` enforces this as a CLASS, not as a
# fact about one entry.
_FILE_FOR: dict[str, str] = {
    "search_query": "search/query_log.jsonl",
    "listen": "listen.jsonl",  # usually combined with a per-user subdir via path=
    # #2266: both are written with an explicit per-user `path=`, like `listen`. The entries exist so
    # the mapping stays a complete inventory of file-sink event types rather than only the ones that
    # happen to rely on the default.
    "playback_progress": "playback_events.jsonl",
    "account_created": "account_events.jsonl",
}


def _trace_context() -> dict[str, str]:
    """Current OTEL trace/span ids (hex) if a span is active, else ``{}``.

    Guarded — opentelemetry is only present with the ``[otel]`` extra and there may
    be no active span. Stamping ``trace_id``/``span_id`` onto every event is the
    correlation key that joins a log/event to its trace in VictoriaTraces (ADR-119).
    """
    try:
        from opentelemetry import trace as _otel_trace

        ctx = _otel_trace.get_current_span().get_span_context()
        if getattr(ctx, "is_valid", False):
            return {
                "trace_id": format(ctx.trace_id, "032x"),
                "span_id": format(ctx.span_id, "016x"),
            }
    except Exception:  # noqa: BLE001 — no OTEL installed / no active span
        pass
    return {}


# --- run context (#1872 follow-up) --------------------------------------------------------
# WHICH profile produced this run, and what that profile actually resolved to per stage.
# Stamped onto EVERY event the way _trace_context stamps trace ids: a per-call-site opt-in
# would be stale the day someone adds an event and forgets, and "which profile ran this?"
# is the first question asked of any cost or quality anomaly. Answering it previously meant
# reading the run's argv out of the jobs registry and hoping the corpus config had not been
# edited since — with three override layers (corpus / feed / request) that inference is no
# longer even sound, which is exactly why the field has to be emitted, not reconstructed.
_RUN_CONTEXT: dict[str, Any] = {}


def set_run_context(**fields: Any) -> None:
    """Merge run-scoped fields stamped onto every subsequent event. ``None`` values drop."""
    _RUN_CONTEXT.update({k: v for k, v in fields.items() if v is not None})


def record_actual_asr_tier(provider_name: str) -> None:
    """Correct the run context to the ASR tier that ACTUALLY ran (a fallback won).

    Separate from ``set_run_context`` on purpose. Identity is ESTABLISHED once per run, in
    one place; this is a factual CORRECTION to one field of it, and giving it its own name
    keeps the "one stamping entry point" invariant true (and testable) instead of adding a
    second general-purpose writer.

    Why it exists: the context is stamped from the CONFIGURED provider, so a run whose DGX
    tier failed over to Deepgram kept reporting ``asr_provider=tailnet_dgx_whisper`` on every
    event, span, Sentry tag and manifest. That is the observability arc reporting intent
    rather than fact — the single distinction it was built to make.
    """
    set_run_context(asr_provider_actual=provider_name, asr_tier_advanced=True)


def clear_run_context() -> None:
    """Drop the run context (process reuse in tests; each CLI run is its own process)."""
    _RUN_CONTEXT.clear()


def get_run_context() -> dict[str, Any]:
    """Copy of the current run context."""
    return dict(_RUN_CONTEXT)


def run_context_from_config(cfg: Any) -> dict[str, Any]:
    """The routing an operator needs to read a run: profile + what it resolved to per stage.

    Deliberately records the RESOLVED providers rather than the profile name alone. The name
    is not enough: per-feed and per-request overrides, plus explicit config fields, all move
    routing underneath a profile, so 'profile=cloud_with_dgx_primary' does not by itself tell
    you the ASR was on the DGX that run.
    """
    if cfg is None:
        return {}
    keys = (
        ("profile", "profile"),
        ("asr_provider", "transcription_provider"),
        ("asr_fallback_provider", "transcription_fallback_provider"),
        ("diarization_provider", "diarization_provider"),
        ("summary_provider", "summary_provider"),
        ("summary_model", "summary_model"),
        ("speaker_detector_provider", "speaker_detector_provider"),
    )
    out: dict[str, Any] = {}
    for field, attr in keys:
        val = getattr(cfg, attr, None)
        if val is not None and str(val) != "":
            out[field] = str(val)
    return out


def emit_event(
    event_type: str,
    *,
    sink: str = "log",
    corpus_dir: Optional[Path | str] = None,
    path: Optional[Path | str] = None,
    logger: Optional[logging.Logger] = None,
    ts: Optional[str] = None,
    **fields: Any,
) -> Optional[str]:
    """Emit one canonical JSONL observability event. Best-effort — never raises.

    Args:
        event_type: the event discriminator (e.g. ``"llm_cost"``, ``"search_query"``).
        sink: ``"log"`` (→ stdout, for pipeline/ephemeral contexts) or ``"file"``
            (→ a persistent corpus JSONL, for serve-side events).
        corpus_dir: corpus root for ``sink="file"`` (path derived via ``_FILE_FOR``).
        path: explicit output file for ``sink="file"`` (wins over ``corpus_dir``);
            e.g. a per-user ``.../users/<uid>/listen.jsonl``.
        logger: override the log-sink logger (defaults to ``podcast_scraper.events``);
            lets a caller keep its own logger name for continuity / filtering. Every
            logger propagates to stdout, which is all the shipping agent needs.
        **fields: event payload; ``None`` values are dropped so the envelope stays lean.

    Returns:
        the serialized JSON line on success (handy for a caller that also echoes it),
        or ``None`` if emission failed.
    """
    try:
        record: dict[str, Any] = {
            "ts": ts or datetime.now(timezone.utc).isoformat(),
            "schema": EVENT_SCHEMA,
            "event_type": event_type,
        }
        # Run context first so an event's OWN fields win — a stage that knows it used a
        # different provider than the run default must be able to say so.
        record.update(_RUN_CONTEXT)
        # #1873: run/episode/feed from the shared correlation context, so an event whose caller
        # forgot to pass them is still attributable. Same precedence — explicit fields win.
        # run_id too (2026-11-08): `run_timing` passes none, and an event without the field was
        # findable by no run query once Alloy stopped keeping the `[run=…]` text in `_msg`.
        try:
            from podcast_scraper.utils import correlation as _corr

            for _k, _v in (
                ("run_id", _corr.get_run_id()),
                ("episode_id", _corr.get_episode_id()),
                ("feed_id", _corr.get_feed_id()),
            ):
                if _v:
                    record[_k] = _v
        except Exception:  # noqa: BLE001 - telemetry must never break the caller
            pass
        record.update({k: v for k, v in fields.items() if v is not None})
        record.update(_trace_context())  # trace↔event correlation (no-op without a span)
        line = json.dumps(record, default=str, ensure_ascii=False)

        # Dev-only: also push straight to VictoriaLogs when PODCAST_LOGS_PUSH_URL is set
        # (true no-op otherwise; the packaged image leaves it unset and Alloy ships logs).
        # Lazy import keeps the emit side vendor-neutral at module load (ADR-119).
        try:
            from .dev_push import push_event as _dev_push_event

            _dev_push_event(record)
        except Exception:  # noqa: BLE001 — telemetry must never break the caller
            pass

        if sink == "file":
            out = Path(path) if path is not None else _corpus_path(corpus_dir, event_type)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if path is not None:  # an app-data log; corpus-dir sinks are not ours to chown
                from ..utils.privileges import match_data_owner

                match_data_owner(out)
        else:  # "log" (default)
            (logger or _event_logger).info("%s", line)
        return line
    except Exception:  # noqa: BLE001 — telemetry must never break the caller
        _fallback_logger.debug("emit_event(%s) failed", event_type, exc_info=True)
        return None


def _corpus_path(corpus_dir: Optional[Path | str], event_type: str) -> Path:
    if corpus_dir is None:
        raise ValueError("sink='file' requires corpus_dir= or path=")
    rel = _FILE_FOR.get(event_type, f"events/{event_type}.jsonl")
    return Path(corpus_dir) / rel
