"""Enrichment executor — asyncio two-phase pass with the full resilience model.

Ties together every other module:

* ``protocol`` — Enricher / RunContext / EnricherResult.
* ``registry`` — which enrichers to run.
* ``resilience`` — retry, circuit, cost-cap, failure taxonomy.
* ``health`` — cross-run state + auto-disable gating.
* ``metrics`` — per-enricher counter recording.
* ``status`` — live ``.viewer/enrichment_status.json`` writer.
* ``events`` — JSONL event emission to ``enrichments/run.jsonl``.
* ``run_summary`` — final ``enrichments/run_summary.json``.
* ``envelope`` — wrap each result into the on-disk envelope.
* ``paths`` — multi-feed-aware output paths.
* ``observability`` — Sentry breadcrumbs + Langfuse helpers.

Phase 1 runs episode-scope enrichers concurrent up to the tier
concurrency cap. Phase 2 runs corpus-scope enrichers (typically
sequentially for ml-tier; concurrent for deterministic). Each enricher
call goes through a retry-with-backoff loop, classified by the
``resilience.classify_failure`` taxonomy. The executor enforces
per-enricher and run-wide cost caps (REPLAN-O7).

Failure outcomes never raise out of an enricher — every call returns
an ``EnricherResult``. The executor's own bugs are caught by the
safety net (``try/except Exception``) and turned into
``status="failed"`` results with ``error_class="<ExecutorBug>"`` so
the pipeline-attached path stays robust.

See ``docs/rfc/RFC-088-enrichment-layer-architecture.md``
§"Resilience model" and §"Async execution + concurrency caps".
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from podcast_scraper.corpus_delta import (
    build_delta,
    CorpusDelta,
    derivation_fingerprint_of,
    episode_derivation_fingerprint,
    fingerprint_bundles,
    FINGERPRINT_SCHEMA_VERSION,
)
from podcast_scraper.db.settings import corpus_served_from_rows, pipeline_is_configured
from podcast_scraper.enrichment.child import (  # noqa: F401 - the prefix is part of this API
    CHILD_APPLICATION_PREFIX,
    run_in_child,
)
from podcast_scraper.enrichment.config_schema import EnrichmentConfigurationError
from podcast_scraper.enrichment.envelope import build_envelope, utc_iso_now
from podcast_scraper.enrichment.events import (
    append_event,
    build_auto_disabled,
    build_cancelled,
    build_circuit_opened,
    build_enricher_completed,
    build_enricher_retry,
    build_enricher_started,
    build_run_completed,
    build_run_skipped,
    build_run_started,
    build_stall_warning,
)
from podcast_scraper.enrichment.health import HealthRegistry
from podcast_scraper.enrichment.metrics import EnrichmentMetrics, new_metrics_for
from podcast_scraper.enrichment.observability import (
    breadcrumb_circuit_opened,
    message_auto_disabled,
    stamp_sentry_correlation,
)
from podcast_scraper.enrichment.paths import (
    corpus_enrichment_path,
    ensure_directory,
    episode_enrichment_path,
)
from podcast_scraper.enrichment.protocol import (
    aggregate_inputs,
    Enricher,
    EnricherManifest,
    EnricherResult,
    EnricherScope,
    EnricherSet,
    EnricherTier,
    EpisodeArtifactBundle,
    RunContext,
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_PARTIAL,
    STATUS_QUARANTINED,
    STATUS_SKIPPED,
    STATUS_TIMEOUT,
)
from podcast_scraper.enrichment.registry import EnricherRegistry
from podcast_scraper.enrichment.resilience import (
    classify_failure,
    compute_backoff,
    CostCapState,
    EnricherCircuitState,
    HeartbeatWatchdog,
    policy_for,
    RetryClass,
    status_for_exception,
)
from podcast_scraper.enrichment.run_summary import build_run_summary, write_run_summary
from podcast_scraper.enrichment.staleness import (
    bundle_input_fingerprint,
    EnrichmentRunStats,
    envelope_is_current,
    item_input_fingerprint_of,
    load_envelope,
    StalenessDecision,
)
from podcast_scraper.enrichment.status import write_idle, write_status
from podcast_scraper.obs.events import emit_event
from podcast_scraper.utils.atomic_io import write_json_atomic
from podcast_scraper.utils.otel_init import enrichment_span

logger = logging.getLogger(__name__)


# Default timeouts per scope (per chunk-1 plan body).
DEFAULT_EPISODE_TIMEOUT_S = 60
DEFAULT_CORPUS_TIMEOUT_S = 600

#: The interpreter a child runs on (:mod:`podcast_scraper.enrichment.child`).
CHILD_PYTHON = sys.executable
#: How many corpus enrichers run as child processes at once; 0 runs them in-process.
ENV_CHILD_PROCESSES = "PODCAST_ENRICH_CHILD_PROCESSES"
#: Three children: the three largest measured on a rehearsal clone peak at 1,055 MB together
#: against pipeline-llm's 6 GB limit and its 4,492 MiB nightly peak, and add 3 corpus_ro
#: connections of 24 (docs/wip/ENRICHMENT-CORPUS-CHILD-PROCESSES.md).
DEFAULT_CHILD_PROCESSES = 3


def child_processes_from_env() -> int:
    """:data:`ENV_CHILD_PROCESSES`, else :data:`DEFAULT_CHILD_PROCESSES`."""
    raw = (os.environ.get(ENV_CHILD_PROCESSES) or "").strip()
    if not raw:
        return DEFAULT_CHILD_PROCESSES
    value = int(raw)
    if value < 0:
        raise ValueError(f"{ENV_CHILD_PROCESSES} must be 0 or more, not {value}")
    return value


def _dependencies(enrichers: list[Enricher]) -> dict[str, list[str]]:
    """Enricher id -> the ids in *enrichers* whose ``writes`` it ``reads``.

    An enricher in a cycle waits for nobody: a cycle would otherwise wait forever, and running
    such enrichers together is what the executor did before it ordered any.
    """
    by_output = {e.manifest.writes: e.manifest.id for e in enrichers if e.manifest.writes}
    deps = {
        e.manifest.id: sorted(
            {by_output[r] for r in e.manifest.reads if r in by_output} - {e.manifest.id}
        )
        for e in enrichers
    }

    def reaches(start: str, target: str) -> bool:
        seen, stack = set(), list(deps.get(start, ()))
        while stack:
            node = stack.pop()
            if node == target:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(deps.get(node, ()))
        return False

    in_cycle = {eid for eid in deps if reaches(eid, eid)}
    if in_cycle:
        logger.warning(
            "enrichment: read cycle among %s; they run without waiting", sorted(in_cycle)
        )
    return {eid: ([] if eid in in_cycle else d) for eid, d in deps.items()}


@dataclass
class ExecutorOptions:
    """Operator-facing knobs for one executor invocation."""

    only: list[str] | None = None  # ``--only id,id`` CLI filter
    skip: list[str] | None = None  # ``--skip id,id`` CLI filter
    corpus_only: bool = False  # Skip episode-scope enrichers
    # Cost-cap fields (O1).
    max_total_cost_usd_per_run: float | None = None
    fail_on_run_cost_cap: bool = True
    # Output paths (when None, defaults derived from corpus_root).
    jsonl_events_path: Path | None = None
    enricher_schema_version: str = "1.0"
    profile: str | None = None
    # Re-enrich every episode regardless of staleness (#1649).
    #
    # An OVERRIDE, never the mechanism. Correctness comes from the input fingerprint, which
    # invalidates downstream work automatically when GI/KG change — if correctness depended on
    # an operator remembering this flag, it would be wrong the first time someone forgot.
    # Legitimate uses: re-running at an unchanged enricher version, and the corpus repair.
    force: bool = False


@dataclass
class EnrichmentRunResult:
    """Summary returned by ``EnrichmentExecutor.run``."""

    run_id: str
    status: str  # "ok" | "partial" | "failed" | "cancelled" | "skipped"
    duration_ms: int
    per_enricher_metrics: dict[str, EnrichmentMetrics] = field(default_factory=dict)
    run_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class StaleCount:
    """One enricher's staleness as a run would decide it (``podcast enrich --dry-run``).

    ``stale`` is ``None`` for a corpus-scope enricher with no delta: a run redoes it whole every
    time, so no staleness decision is taken for it. ``reasons`` counts the stale items by the
    decision's reason; ``items`` is how many items the decisions covered.
    """

    enricher_id: str
    scope: str
    stale: int | None
    items: int
    reasons: dict[str, int] = field(default_factory=dict)
    stale_items: list[str] = field(default_factory=list)


class _StalenessScan:
    """The reads one run shares: each episode's two fingerprints, and each enricher's published
    build with its inputs map, read once rather than per item.

    Over rows a fingerprint rebuilds the item's GI and KG (43 ms an item on the rehearsal
    database). The staleness input fingerprint, the stamp on a re-run item's output, and each
    incremental enricher's delta or cursor all took them again: on rh6 (job 10, 2026-12-07)
    person_web's and org_web's delta walks, about 409 s each, ran beside the corpus four, three of
    which hit their 300 s cap. So the documents are built once per item, and both fingerprints
    taken from them: the stored definitions are unchanged. Threads share it, under one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fingerprints: dict[int, tuple[str, str]] = {}
        self._published: dict[str, Any] = {}

    def _both(self, item_id: int) -> tuple[str, str]:
        from podcast_scraper.enrichment import rows_inputs

        with self._lock:
            if item_id not in self._fingerprints:
                gi, kg = rows_inputs.gi_doc(item_id), rows_inputs.kg_doc(item_id)
                self._fingerprints[item_id] = (
                    item_input_fingerprint_of(gi, kg),
                    derivation_fingerprint_of(gi, kg),
                )
            return self._fingerprints[item_id]

    def prefetch(
        self, bundles: list[EpisodeArtifactBundle], cancel_event: asyncio.Event | None = None
    ) -> None:
        """The fingerprints of ``bundles``' items not yet taken, their documents built
        ``rows_inputs.WINDOW`` items at a time (the same documents as one at a time: 0 of 3,842
        differ on the rehearsal copy, docs/wip/item11/measure_reads.out), outside the lock. A
        batch that fails leaves the rest to :meth:`_both`, an item at a time."""
        from sqlalchemy.exc import OperationalError

        from podcast_scraper.enrichment import rows_inputs

        with self._lock:
            todo = sorted(
                {
                    int(b.item_id)
                    for b in bundles
                    if b.item_id is not None and int(b.item_id) not in self._fingerprints
                }
            )
        for start in range(0, len(todo), rows_inputs.WINDOW):
            if cancel_event is not None and cancel_event.is_set():
                return
            keys = todo[start : start + rows_inputs.WINDOW]
            try:
                docs = rows_inputs.full_docs(keys)
            except OperationalError as exc:
                logger.warning(
                    "enrichment: a fingerprint batch of %d failed (%s); the rest an item at a time",
                    len(keys),
                    exc,
                )
                return
            taken = {
                i: (item_input_fingerprint_of(gi, kg), derivation_fingerprint_of(gi, kg))
                for i, (gi, kg) in docs.items()
            }
            with self._lock:
                for i, fps in taken.items():
                    self._fingerprints.setdefault(i, fps)

    def fingerprint(self, bundle: EpisodeArtifactBundle) -> str | None:
        """:func:`bundle_input_fingerprint`, the staleness input fingerprint."""
        if bundle.item_id is None:
            return bundle_input_fingerprint(bundle)
        return self._both(bundle.item_id)[0]

    def derivation(self, bundle: EpisodeArtifactBundle) -> str:
        """:func:`episode_derivation_fingerprint`, what a delta and its cursor compare."""
        if bundle.item_id is None:
            return episode_derivation_fingerprint(bundle)
        return self._both(bundle.item_id)[1]

    def derivations(self, bundles: list[EpisodeArtifactBundle]) -> dict[str, str]:
        self.prefetch(bundles)
        return fingerprint_bundles(bundles, fingerprint=self.derivation)

    def published(self, enricher_id: str) -> Any:
        from podcast_scraper.enrichment import rows_inputs

        with self._lock:
            if enricher_id not in self._published:
                self._published[enricher_id] = rows_inputs.published(enricher_id)
            return self._published[enricher_id]


#: The run's shared reads, set by :meth:`EnrichmentExecutor.run` and its dry run. A context variable
#: so the worker threads a run starts (``asyncio.to_thread`` copies the context) see it too.
_RUN_SCAN: contextvars.ContextVar[_StalenessScan | None] = contextvars.ContextVar(
    "enrichment_run_scan", default=None
)


def _run_scan() -> _StalenessScan:
    """The run's shared reads; outside a run, fresh ones, so a direct call reads afresh."""
    return _RUN_SCAN.get() or _StalenessScan()


#: ``pipeline_rw`` checkouts a phase makes outside its publishes while they run.
OTHER_PIPELINE_CHECKOUTS = 0


def publish_concurrency() -> int:
    """How many of a run's publishes run at once: the ``pipeline_rw`` connections less
    :data:`OTHER_PIPELINE_CHECKOUTS`, at least one. Each publish holds one connection
    (``db.enrichment_rows._publish``), so none waits for the pool."""
    from podcast_scraper.db.engines import pipeline_pool_connections

    return max(1, pipeline_pool_connections() - OTHER_PIPELINE_CHECKOUTS)


class EnrichmentExecutor:
    """Runs an ``EnricherSet`` over a corpus — async, resilient, observed.

    Construction is cheap (no I/O). ``run(...)`` opens the JSONL file,
    loads health, schedules the two phases, writes the run-summary,
    and persists health at the end.

    The executor is **stateless** between runs — every ``run(...)``
    call creates fresh per-enricher metrics and circuit state.
    """

    def __init__(
        self,
        *,
        corpus_root: Path,
        registry: EnricherRegistry,
        enricher_set: EnricherSet,
        child_processes: int = 0,
    ) -> None:
        """``child_processes``: how many corpus enrichers of the deterministic tier run at once,
        each in a child process (:mod:`podcast_scraper.enrichment.child`); 0 runs them
        in-process. The CLI passes :func:`child_processes_from_env`."""
        self._corpus_root = corpus_root
        self._child_processes = child_processes
        self._child_slots: tuple[asyncio.AbstractEventLoop, asyncio.Semaphore] | None = None
        self._registry = registry
        self._enricher_set = enricher_set
        # Enrichers that wrote an envelope in this run, each with the metadata files (relative to
        # the corpus root) of the episodes it wrote: each publishes its rows once after its run
        # (:meth:`_publish_rows`), which checks those episodes made the build.
        self._wrote: dict[str, set[str]] = {}
        # The pending file was unreadable at the run's start: every enricher run publishes.
        self._publish_all = False
        # Over rows, a delta cursor waits for its enricher's build to be published: the next
        # delta reads its previous output from that build, so the cursor must not pass it.
        self._cursors: dict[str, dict[str, Any]] = {}
        # Over rows, each enricher's envelopes of this run, by their path under the corpus root.
        self._payloads: dict[str, dict[str, dict[str, Any]]] = {}
        # Over rows, the groupings an enricher's result handed over (``EnricherResult.groupings``).
        self._groupings: dict[str, Any] = {}
        # Over files, the enrichers marked pending before their first envelope write this run.
        self._marked_pending: set[str] = set()
        # The publishes' semaphore, made on the loop that runs them (:meth:`_publish_slot`).
        self._publish_slots: tuple[asyncio.AbstractEventLoop, asyncio.Semaphore] | None = None

    # ------------------------------------------------------------------ run

    async def run(
        self,
        *,
        run_id: str | None = None,
        parent_run_id: str | None = None,
        episode_bundles: list[EpisodeArtifactBundle] | None = None,
        options: ExecutorOptions | None = None,
    ) -> EnrichmentRunResult:
        """Execute the enrichment pass.

        ``run_id`` defaults to a fresh UUID if not provided (standalone
        run). ``parent_run_id`` is set by the pipeline-attached path.
        ``episode_bundles`` is the list of per-episode artifact bundles
        (or ``None`` when ``options.corpus_only=True`` / there are no
        episodes).
        """
        token = _RUN_SCAN.set(_StalenessScan())
        try:
            return await self._run(
                run_id=run_id,
                parent_run_id=parent_run_id,
                episode_bundles=episode_bundles,
                options=options,
            )
        finally:
            _RUN_SCAN.reset(token)

    async def _run(
        self,
        *,
        run_id: str | None,
        parent_run_id: str | None,
        episode_bundles: list[EpisodeArtifactBundle] | None,
        options: ExecutorOptions | None,
    ) -> EnrichmentRunResult:
        opts = options or ExecutorOptions()
        run_id = run_id or str(uuid.uuid4())
        from podcast_scraper.db.enrichment_rows import take_unreadable

        self._wrote = {}
        self._cursors = {}
        self._payloads = {}
        self._groupings = {}
        self._publish_all = take_unreadable(self._corpus_root)
        started_at_iso = utc_iso_now()
        started_at_s = time.monotonic()

        # Build the active-enricher list filtered by EnricherSet,
        # health (auto-disabled / cooldown), and CLI filters.
        health = HealthRegistry(self._corpus_root)
        health.load()
        active, unavailable = self._resolve_active(opts, health)
        active_ids = [e.manifest.id for e in active]

        # Everything was filtered out at RUNTIME (health auto-disable / cooldown, or an
        # --only/--skip that matched nothing). Distinct from the misconfiguration raised in
        # ``_resolve_active``: the circuit breaker disabling every enricher is a state the
        # system is designed to reach, so this is loud but not fatal (#1648).
        if not active:
            logger.warning(
                "enrichment: every enricher was filtered out before running "
                "(profile=%r, only=%r, skip=%r). The configured set was NOT empty, so this is "
                "health gating or an over-narrow filter, not a missing profile — but nothing "
                "will be computed by this run.",
                opts.profile,
                opts.only,
                opts.skip,
            )

        # Per-enricher metrics + circuit state for this run.
        metrics_by_id: dict[str, EnrichmentMetrics] = {
            e.manifest.id: new_metrics_for(
                enricher_id=e.manifest.id,
                enricher_version=e.manifest.version,
                scope=e.manifest.scope.value,
                tier=e.manifest.tier.value,
            )
            for e in active
        }
        circuit_by_id: dict[str, EnricherCircuitState] = {
            eid: EnricherCircuitState() for eid in active_ids
        }
        cost_state = CostCapState()
        cancel_event = asyncio.Event()
        # Incrementality counters (#1649), mirroring IndexRunStats. Their absence is why
        # nobody noticed enrichment had no skip path: there was no number that could look wrong.
        run_stats = EnrichmentRunStats(forced=bool(opts.force))

        jsonl_path = opts.jsonl_events_path or (self._corpus_root / "enrichments" / "run.jsonl")

        # JSONL: run started.
        self._safe_append_event(
            jsonl_path,
            build_run_started(
                run_id=run_id,
                parent_run_id=parent_run_id,
                profile=opts.profile,
                enricher_set=active_ids,
            ),
        )

        # Live status: starting.
        write_status(
            self._corpus_root,
            run_id=run_id,
            started_at=started_at_iso,
            profile=opts.profile,
            current_enricher=None,
            queue=active_ids,
            completed=[],
        )

        completed: list[dict[str, Any]] = []
        run_status = STATUS_OK
        try:
            # Phase 1 — episode-scope.
            if not opts.corpus_only and episode_bundles:
                episode_active = [e for e in active if e.manifest.scope is EnricherScope.EPISODE]
                await self._run_phase(
                    enrichers=episode_active,
                    bundles=episode_bundles,
                    metrics_by_id=metrics_by_id,
                    circuit_by_id=circuit_by_id,
                    cost_state=cost_state,
                    cancel_event=cancel_event,
                    parent_run_id=parent_run_id,
                    run_id=run_id,
                    jsonl_path=jsonl_path,
                    completed=completed,
                    schema_version=opts.enricher_schema_version,
                    cost_opts=opts,
                    run_stats=run_stats,
                )

            # Phase 2 — corpus-scope.
            if not cancel_event.is_set():
                # ENTITY rides this phase: like CORPUS it runs ONCE with every bundle
                # available (it needs the full set to discover entities), and like CORPUS its
                # output lives at the corpus root rather than beside an episode. Omitting it
                # here would mean entity enrichers never execute at all.
                corpus_active = [
                    e
                    for e in active
                    if e.manifest.scope in (EnricherScope.CORPUS, EnricherScope.ENTITY)
                ]
                await self._run_phase(
                    enrichers=corpus_active,
                    bundles=None,
                    metrics_by_id=metrics_by_id,
                    circuit_by_id=circuit_by_id,
                    cost_state=cost_state,
                    cancel_event=cancel_event,
                    parent_run_id=parent_run_id,
                    run_id=run_id,
                    jsonl_path=jsonl_path,
                    completed=completed,
                    schema_version=opts.enricher_schema_version,
                    cost_opts=opts,
                    all_bundles=aggregate_inputs(episode_bundles),
                )

        except asyncio.CancelledError:
            run_status = STATUS_CANCELLED
            # A cancelled task (Ctrl-C) reaches here without the event: set it, so a staleness
            # scan or sync body still running on a worker thread stops at its next check instead
            # of holding asyncio.run's exit until it finishes.
            cancel_event.set()
            raise
        except Exception as exc:  # pragma: no cover — defensive safety net
            logger.exception("enrichment executor crashed; marking run failed (%s)", exc)
            run_status = STATUS_FAILED

        # Aggregate run-level outcome from per-enricher results.
        if run_status == STATUS_OK:
            run_status = self._aggregate_run_status(metrics_by_id, cancel_event, unavailable)

        finished_at_iso = utc_iso_now()
        duration_ms = int((time.monotonic() - started_at_s) * 1000)

        # JSONL: run completed.
        per_enricher_totals = {
            eid: {
                "runs_total": m.runs_total,
                "runs_ok": m.runs_ok,
                "runs_failed": m.runs_failed,
                "runs_timeout": m.runs_timeout,
                "runs_quarantined": m.runs_quarantined,
                "runs_cancelled": m.runs_cancelled,
                "runs_skipped": m.runs_skipped,
                "retries": m.retries_total,
            }
            for eid, m in metrics_by_id.items()
        }
        self._safe_append_event(
            jsonl_path,
            build_run_completed(
                run_id=run_id,
                parent_run_id=parent_run_id,
                duration_ms=duration_ms,
                per_enricher_totals=per_enricher_totals,
            ),
        )

        # Update + persist health. Capture pre-transition state so we can
        # detect cross-run auto-disable transitions and emit the JSONL +
        # Sentry message via emit_auto_disable_event (chunk-1 wiring gap).
        for eid, m in metrics_by_id.items():
            enr = self._registry.get(eid)
            policy = policy_for(enr.manifest.tier)
            was_auto_disabled = health.get(eid).auto_disabled
            updated = health.update_after_run(
                eid,
                run_id=run_id,
                status=m.last_run_status or "skipped",
                policy=policy,
                circuit_state=circuit_by_id[eid].status.value,
            )
            if updated.auto_disabled and not was_auto_disabled:
                emit_auto_disable_event(
                    jsonl_path=jsonl_path,
                    ctx=RunContext(
                        run_id=run_id,
                        parent_run_id=parent_run_id,
                        enricher_id=eid,
                        enricher_version=enr.manifest.version,
                        tier=enr.manifest.tier.value,
                        attempt=1,
                        job_id=run_id,
                        cancel_event=cancel_event,
                    ),
                    consecutive_failed_runs=updated.consecutive_failures,
                    reason=updated.auto_disabled_reason or "auto_disable_threshold reached",
                )
        health.save()

        # Build + write run summary.
        run_summary = build_run_summary(
            run_id=run_id,
            parent_run_id=parent_run_id,
            profile=opts.profile,
            started_at=started_at_iso,
            finished_at=finished_at_iso,
            duration_ms=duration_ms,
            status=run_status,
            per_enricher=metrics_by_id,
            unavailable=unavailable,
        )
        try:
            write_run_summary(self._corpus_root, run_summary)
        except OSError as exc:
            logger.warning("enrichment run_summary write failed: %s", exc)
        from podcast_scraper.db.enrichment_runs import record_run

        record_run(run_summary)

        # Terminal completion line (#1811 E5). The run's final status previously lived ONLY in
        # enrichments/run_summary.json on disk — invisible to VictoriaLogs, so an 8-day-stale
        # enrichment (or a run that stopped completing) had no log signal to alert on. This line
        # is that signal: the staleness alert fires on its ABSENCE over a window. INFO so a healthy
        # run is quiet-but-present; the status word lets an alert distinguish ok/partial/failed.
        logger.info(
            "enrichment: run complete run_id=%s status=%s enrichers=%d duration_ms=%d",
            run_id,
            run_status,
            len(metrics_by_id),
            duration_ms,
        )

        # Final live status: idle.
        try:
            write_idle(self._corpus_root)
        except OSError as exc:
            logger.warning("enrichment status idle-write failed: %s", exc)

        return EnrichmentRunResult(
            run_id=run_id,
            status=run_status,
            duration_ms=duration_ms,
            per_enricher_metrics=metrics_by_id,
            run_summary=run_summary,
        )

    # ------------------------------------------------------------------ dry run

    def staleness(
        self,
        *,
        episode_bundles: list[EpisodeArtifactBundle] | None = None,
        options: ExecutorOptions | None = None,
    ) -> list[StaleCount]:
        """Each active enricher's staleness, decided as :meth:`run` decides it, with no enricher
        run and nothing written: no event, status, health, summary, cursor or pending file.

        Episode scope: :meth:`_staleness_for` per bundle. Corpus scope with
        ``supports_incremental``: the delta against its cursor (changed and removed items are
        stale; with no usable cursor a run does a full pass, so every bundle is stale). Any other
        corpus or entity enricher is redone whole by every run: ``stale`` is ``None``.
        """
        token = _RUN_SCAN.set(_StalenessScan())
        try:
            return self._staleness(episode_bundles=episode_bundles, options=options)
        finally:
            _RUN_SCAN.reset(token)

    def _staleness(
        self,
        *,
        episode_bundles: list[EpisodeArtifactBundle] | None,
        options: ExecutorOptions | None,
    ) -> list[StaleCount]:
        opts = options or ExecutorOptions()
        health = HealthRegistry(self._corpus_root)
        health.load()
        active, _unavailable = self._resolve_active(opts, health)
        bundles = episode_bundles or []
        scan = _run_scan()
        out: list[StaleCount] = []
        for enricher in active:
            manifest = enricher.manifest
            if manifest.scope is EnricherScope.EPISODE:
                if opts.corpus_only or not bundles:
                    continue
                count = StaleCount(manifest.id, manifest.scope.value, 0, len(bundles))
                for bundle, decision in zip(
                    bundles, self._decide_all(enricher, bundles, opts, scan)
                ):
                    if decision.should_run:
                        count.stale = (count.stale or 0) + 1
                        count.reasons[decision.reason] = count.reasons.get(decision.reason, 0) + 1
                        count.stale_items.append(str(bundle.episode_id))
                out.append(count)
                continue
            aggregate = aggregate_inputs(episode_bundles)
            public = aggregate or []
            if manifest.supports_incremental and not opts.force and aggregate is not None:
                incremental = self._incremental_delta_for(enricher, aggregate)
                if incremental is None:
                    out.append(
                        StaleCount(
                            manifest.id,
                            manifest.scope.value,
                            len(public),
                            len(public),
                            {"full_pass": len(public)} if public else {},
                        )
                    )
                    continue
                delta = incremental[0]
                changed, removed = sorted(delta.changed_ids), sorted(delta.removed_ids)
                reasons = {"changed": len(changed), "removed": len(removed)}
                out.append(
                    StaleCount(
                        manifest.id,
                        manifest.scope.value,
                        len(changed) + len(removed),
                        len(delta.all_bundles),
                        {k: n for k, n in reasons.items() if n},
                        [str(i) for i in changed + removed],
                    )
                )
                continue
            out.append(StaleCount(manifest.id, manifest.scope.value, None, len(public)))
        return out

    # ------------------------------------------------------------------ skip path

    async def run_skipped(
        self,
        *,
        run_id: str | None = None,
        reason: str,
    ) -> EnrichmentRunResult:
        """Emit a ``enrichment.run.skipped`` event (no work performed).

        Pipeline-attached path uses this when the core pipeline failed
        (per chunk-1 lock audit §B4); operator gets a deterministic
        JSONL marker without the executor scheduling any work.
        """
        run_id = run_id or str(uuid.uuid4())
        jsonl_path = self._corpus_root / "enrichments" / "run.jsonl"
        self._safe_append_event(jsonl_path, build_run_skipped(run_id=run_id, reason=reason))
        return EnrichmentRunResult(run_id=run_id, status=STATUS_SKIPPED, duration_ms=0)

    # ------------------------------------------------------------------ phase

    async def _run_phase(
        self,
        *,
        enrichers: list[Enricher],
        bundles: list[EpisodeArtifactBundle] | None,
        metrics_by_id: dict[str, EnrichmentMetrics],
        circuit_by_id: dict[str, EnricherCircuitState],
        cost_state: CostCapState,
        cancel_event: asyncio.Event,
        parent_run_id: str | None,
        run_id: str,
        jsonl_path: Path,
        completed: list[dict[str, Any]],
        schema_version: str,
        cost_opts: ExecutorOptions,
        all_bundles: list[EpisodeArtifactBundle] | None = None,
        run_stats: EnrichmentRunStats | None = None,
    ) -> None:
        """Run one phase (episode-scope OR corpus-scope).

        Concurrency is enforced via per-tier semaphores; each enricher
        in the phase reserves a slot of its tier's semaphore. Cost-cap
        violations abort the phase mid-flight.
        """
        if not enrichers:
            return

        # Per-tier semaphores.
        semaphores: dict[EnricherTier, asyncio.Semaphore] = {
            tier: asyncio.Semaphore(policy_for(tier).concurrency) for tier in EnricherTier
        }
        scan = _run_scan()

        async def _run_one_enricher(enricher: Enricher) -> None:
            # Run-wide cost cap check (REPLAN-O7).
            if cost_state.run_wide_cap_exceeded(cost_opts.max_total_cost_usd_per_run):
                self._mark_skipped(
                    metrics_by_id[enricher.manifest.id],
                    reason="run_cost_cap_exceeded",
                )
                return
            if cancel_event.is_set():
                return
            tier = enricher.manifest.tier
            # One span per enricher (#2071). Gives the WEB tier's outbound Wikipedia / Wikidata
            # calls a parent — auto-instrumented HTTP spans were otherwise parentless, so a slow
            # upstream showed up in traces attributed to nothing. No-op unless OTEL is enabled.
            with enrichment_span(
                run_id=run_id,
                enricher_id=enricher.manifest.id,
                tier=str(getattr(tier, "value", tier) or ""),
            ):
                await _run_one_enricher_inner(enricher, tier)

        async def _run_one_enricher_inner(enricher: Enricher, tier: Any) -> None:
            async with semaphores[tier]:
                # Episode-scope: run once per bundle. Corpus-scope: run once.
                if enricher.manifest.scope is EnricherScope.EPISODE:
                    assert bundles is not None
                    # Incrementality (#1649). Episode-scope work on an UNCHANGED episode
                    # cannot produce different output at the same enricher version, so it
                    # is pure waste — a 16-episode ingest was triggering a full-corpus
                    # pass. Corpus-scope enrichers are deliberately NOT gated here: they
                    # aggregate across everything and are correct to redo wholesale.
                    # The decisions on a worker thread: on the loop, a co-running enricher's
                    # run could not return until a scan of every episode was done, and timed
                    # out behind it (rh6 run 9ce83fef, 2026-12-07).
                    decisions = await asyncio.to_thread(
                        self._decide_all, enricher, bundles, cost_opts, scan, cancel_event
                    )
                    for bundle, decision in zip(bundles, decisions):
                        if cancel_event.is_set():
                            return
                        if run_stats is not None:
                            run_stats.record(decision)
                        if not decision.should_run:
                            continue
                        await self._execute_with_resilience(
                            enricher=enricher,
                            bundle=bundle,
                            all_bundles=all_bundles,
                            metrics=metrics_by_id[enricher.manifest.id],
                            circuit=circuit_by_id[enricher.manifest.id],
                            cost_state=cost_state,
                            cancel_event=cancel_event,
                            parent_run_id=parent_run_id,
                            run_id=run_id,
                            jsonl_path=jsonl_path,
                            completed=completed,
                            schema_version=schema_version,
                            cost_opts=cost_opts,
                        )
                else:
                    await self._execute_with_resilience(
                        enricher=enricher,
                        bundle=None,
                        all_bundles=all_bundles,
                        metrics=metrics_by_id[enricher.manifest.id],
                        circuit=circuit_by_id[enricher.manifest.id],
                        cost_state=cost_state,
                        cancel_event=cancel_event,
                        parent_run_id=parent_run_id,
                        run_id=run_id,
                        jsonl_path=jsonl_path,
                        completed=completed,
                        schema_version=schema_version,
                        cost_opts=cost_opts,
                    )

        # An enricher that reads another's output in this phase starts after it has finished
        # (news_connection measured the storyline file topic_theme_clusters was rewriting, 0.3 s
        # before the build ended: the previous build's 10 attached instead of 18, 2026-11-20).
        # Waiting happens before the tier slot is taken, so a waiting enricher blocks nothing.
        done = {e.manifest.id: asyncio.Event() for e in enrichers}
        waits_for = _dependencies(enrichers)

        async def _in_order(enricher: Enricher) -> None:
            try:
                for dep in waits_for.get(enricher.manifest.id, ()):
                    await done[dep].wait()
                await _run_one_enricher(enricher)
                await self._publish_rows(enricher.manifest.id)
            finally:
                done[enricher.manifest.id].set()

        await asyncio.gather(*(_in_order(e) for e in enrichers))

    def _metadata_relpath(self, metadata_path: Path) -> list[str]:
        """The episode's metadata file as the rows name it (``type_attrs``'
        ``metadata_relative_path``: relative to the corpus root, unresolved, as the importer and
        the row writer write it); the resolved form when only that is under the root. A file
        under neither is logged and not checked."""
        root = self._corpus_root
        for path, base in ((metadata_path, root), (metadata_path.resolve(), root.resolve())):
            try:
                return [path.relative_to(base).as_posix()]
            except ValueError:
                continue
        logger.warning(
            "enrichment rows: %s is not under the corpus root %s; its publish is not checked",
            metadata_path,
            root,
        )
        return []

    async def _publish_rows(self, enricher_id: str) -> None:
        """After one enricher's run: its outputs onto the corpus rows as its new build
        (``db.enrichment_rows``), when it wrote an envelope this run or an earlier publish did not
        land (``pending``). Before the enrichers that wait for it start, so they never read rows
        older than its files. Off the event loop: the publish reads every served item's
        envelopes."""
        from podcast_scraper.db.enrichment_rows import pending, publish_after_run, RunOutputs

        wrote = self._wrote.get(enricher_id)
        if corpus_served_from_rows():
            # Over rows a run's outputs live only in the run; one whose publish failed is re-run
            # by the next, as the published build's inputs map does not hold its fingerprints.
            payloads = self._payloads.pop(enricher_id, None)
            groupings = self._groupings.pop(enricher_id, None)
            if not payloads:
                return
            run = RunOutputs(
                writes=self._registry.get(enricher_id).manifest.writes,
                envelopes=payloads,
                groupings=groupings,
            )
            kwargs: dict[str, Any] = {"run": run}
        else:
            if (
                wrote is None
                and not self._publish_all
                and enricher_id not in pending(self._corpus_root)
            ):
                return
            kwargs = {"touched": wrote or set()}
        cursor = self._cursors.pop(enricher_id, None)

        def publish() -> None:
            outcome = publish_after_run(self._corpus_root, enricher_id, **kwargs)
            if cursor is None or outcome != "published":
                return
            from podcast_scraper.enrichment import rows_inputs

            try:
                rows_inputs.put_meta(self._cursor_key(enricher_id), cursor)
            except Exception as exc:  # noqa: BLE001 - a lost cursor only costs a full pass
                logger.warning(
                    "enrichment: could not write delta cursor of %s: %s", enricher_id, exc
                )

        # Queued here, where a wait costs nothing, rather than in the pipeline pool, where it
        # times out; the cursor on the same thread, so the loop never checks out a connection.
        async with self._publish_slot():
            await asyncio.to_thread(publish)

    def _runs_in_child(self, manifest: EnricherManifest) -> bool:
        """A corpus-scope run of the deterministic tier, with children enabled. The web, ML and
        LLM tiers wait on I/O or hold a model the parent loaded; they stay in-process."""
        return (
            self._child_processes > 0
            and manifest.scope is EnricherScope.CORPUS
            and manifest.tier is EnricherTier.DETERMINISTIC
        )

    def _child_slot(self) -> asyncio.Semaphore:
        """The run's child-process semaphore (``child_processes``), one per event loop."""
        loop = asyncio.get_running_loop()
        if self._child_slots is None or self._child_slots[0] is not loop:
            self._child_slots = (loop, asyncio.Semaphore(self._child_processes))
        return self._child_slots[1]

    def _publish_slot(self) -> asyncio.Semaphore:
        """The run's publish semaphore (:func:`publish_concurrency`), one per event loop."""
        loop = asyncio.get_running_loop()
        if self._publish_slots is None or self._publish_slots[0] is not loop:
            self._publish_slots = (loop, asyncio.Semaphore(publish_concurrency()))
        return self._publish_slots[1]

    @staticmethod
    async def _capped(
        awaitable: Any,
        timeout_s: float,
        run_cancel: asyncio.Event,
        attempt_cancel: asyncio.Event,
    ) -> Any:
        """``awaitable`` under its cap. ``wait_for`` cancels only the awaiting coroutine, and a
        body on a worker thread runs on, holding a core past its cap; so the attempt's event,
        the one the body polls as ``ctx.cancel_event``, is set when the cap fires, when this is
        cancelled, and when the run's event is set."""
        link = asyncio.ensure_future(run_cancel.wait())

        def _run_cancelled(f: asyncio.Future[Any]) -> None:
            if not f.cancelled():
                attempt_cancel.set()

        link.add_done_callback(_run_cancelled)
        try:
            return await asyncio.wait_for(awaitable, timeout=timeout_s)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            attempt_cancel.set()
            raise
        finally:
            link.cancel()

    # ------------------------------------------------------------------ single enricher

    async def _execute_with_resilience(
        self,
        *,
        enricher: Enricher,
        bundle: EpisodeArtifactBundle | None,
        all_bundles: list[EpisodeArtifactBundle] | None,
        metrics: EnrichmentMetrics,
        circuit: EnricherCircuitState,
        cost_state: CostCapState,
        cancel_event: asyncio.Event,
        parent_run_id: str | None,
        run_id: str,
        jsonl_path: Path,
        completed: list[dict[str, Any]],
        schema_version: str,
        cost_opts: ExecutorOptions,
    ) -> None:
        """Run one ``enricher.enrich(...)`` with the full resilience
        envelope: retry + backoff + circuit + heartbeat + cost-cap +
        observability.
        """
        manifest = enricher.manifest
        eid = manifest.id

        # Per-enricher quarantine check.
        if circuit.is_open:
            self._mark_quarantined(metrics, reason="circuit_open_at_run_start")
            return

        policy = policy_for(manifest.tier)
        max_retries = policy.max_retries
        attempt = 1
        last_status = STATUS_FAILED
        final_result: EnricherResult | None = None
        config = self._enricher_set.get_config(eid)

        # Timeout selection. ``expected_duration_s`` doubles as both the
        # heartbeat-stall threshold (soft) and the hard wait_for cap.
        # Operator override FIRST (2026-08-24 audit: prod viewer_operator.yaml had
        # carried per-enricher ``expected_duration_s`` knobs for weeks and they were
        # INERT — only the manifest constant was ever read, so raising a cap meant a
        # code change + image rebuild while the YAML lied that it was configurable).
        # Non-numeric / non-positive values fall through to the manifest default.
        timeout_s = (
            manifest.expected_duration_s
            if manifest.expected_duration_s is not None
            else (
                DEFAULT_CORPUS_TIMEOUT_S
                if manifest.scope in (EnricherScope.CORPUS, EnricherScope.ENTITY)
                else DEFAULT_EPISODE_TIMEOUT_S
            )
        )
        cfg_timeout = config.get("expected_duration_s") if isinstance(config, dict) else None
        if (
            isinstance(cfg_timeout, (int, float))
            and not isinstance(cfg_timeout, bool)
            and cfg_timeout > 0
        ):
            timeout_s = int(cfg_timeout)
            logger.info(
                "enrichment: %s timeout overridden by operator config: %ss "
                "(manifest default %ss)",
                eid,
                cfg_timeout,
                manifest.expected_duration_s,
            )
        # Heartbeat watchdog — soft stall detection at expected_duration_s.
        # Reset per attempt so retries get a fresh window.
        watchdog = HeartbeatWatchdog(enricher_id=eid, expected_interval_s=float(timeout_s))

        # RFC-118: corpus-scope enrichers that declare supports_incremental get a delta
        # against THEIR consumed-fingerprint cursor (one fingerprint definition, one
        # cursor per consumer — survives job coalescing and failed runs, because the
        # cursor only advances on this enricher's own success). ``None`` → full pass.
        incremental: tuple[CorpusDelta, dict[str, Any] | None] | None = None
        if (
            bundle is None
            and manifest.supports_incremental
            and not cost_opts.force
            and all_bundles is not None
        ):
            # A worker thread: the fingerprints walk every episode (rows: each item's GI and KG),
            # and on the loop thread they held back every co-running enricher's return past its
            # hard timeout (row 42 on r7c14, 2026-12-04: four corpus enrichers done in 90 s timed
            # out at 312 s behind person_web's and org_web's walks).
            incremental = await asyncio.to_thread(
                self._incremental_delta_for, enricher, all_bundles
            )
        if (
            incremental is None
            and bundle is None
            and manifest.scope is EnricherScope.ENTITY
            and manifest.supports_incremental
            and hasattr(enricher, "enrich_incremental")
            and all_bundles is not None
            and corpus_served_from_rows()
        ):
            incremental = await asyncio.to_thread(
                self._rows_entity_full_pass, manifest.id, all_bundles
            )

        # Bind before the loop so a cancel-before-first-attempt still yields a real
        # (near-zero) duration rather than the fragile ``locals()`` guard below
        # silently reporting 0 after any refactor (review low/executor-tstart).
        t_start = time.monotonic()
        while True:
            if cancel_event.is_set():
                final_result = EnricherResult(status=STATUS_CANCELLED, error="cancel_requested")
                break

            # The attempt's own event: its cap sets it without cancelling the run (_capped).
            attempt_cancel = asyncio.Event()
            ctx = RunContext(
                run_id=run_id,
                parent_run_id=parent_run_id,
                enricher_id=eid,
                enricher_version=manifest.version,
                tier=manifest.tier.value,
                attempt=attempt,
                job_id=run_id,
                cancel_event=attempt_cancel,
            )
            stamp_sentry_correlation(ctx)

            started_at = utc_iso_now()
            self._safe_append_event(
                jsonl_path,
                build_enricher_started(ctx, scope=manifest.scope.value),
            )
            t_start = time.monotonic()
            try:
                if incremental is not None:
                    _delta, _prior = incremental
                    method = "enrich_incremental"
                    kwargs: dict[str, Any] = {
                        "delta": _delta,
                        "prior_output": _prior,
                        "corpus_root": self._corpus_root,
                        "config": config,
                    }
                else:
                    method = "enrich"
                    kwargs = {
                        "bundle": bundle,
                        "corpus_root": self._corpus_root,
                        "all_bundles": all_bundles,
                        "config": config,
                    }
                if self._runs_in_child(manifest):
                    # The slot is taken before the cap starts: a wait for it is not the run's.
                    async with self._child_slot():
                        t_start = time.monotonic()
                        result = await self._capped(
                            run_in_child(CHILD_PYTHON, enricher, method, kwargs, ctx),
                            timeout_s,
                            cancel_event,
                            attempt_cancel,
                        )
                else:
                    coro = getattr(enricher, method)(**kwargs, ctx=ctx)
                    result = await self._capped(coro, timeout_s, cancel_event, attempt_cancel)
            except asyncio.TimeoutError:
                # Hard timeout — non-retryable.
                duration_ms = int((time.monotonic() - t_start) * 1000)
                final_result = EnricherResult(
                    status=STATUS_TIMEOUT,
                    error=f"hard timeout ({timeout_s}s)",
                    error_class="RunTimeoutError",
                    duration_ms=duration_ms,
                    retry_count=attempt - 1,
                )
                break
            except asyncio.CancelledError:
                # A cancel of the run task itself (Ctrl-C, a stopped job) stops the run here:
                # caught, the enricher went on to its next bundles and wrote them (item 61).
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                final_result = EnricherResult(status=STATUS_CANCELLED, error="cancel_requested")
                break
            except Exception as exc:  # pylint: disable=broad-except
                duration_ms = int((time.monotonic() - t_start) * 1000)
                cls = classify_failure(exc)
                error_class = type(exc).__name__
                if cls == RetryClass.NON_RETRYABLE or attempt > max_retries:
                    final_result = EnricherResult(
                        status=status_for_exception(exc),
                        error=str(exc),
                        error_class=error_class,
                        duration_ms=duration_ms,
                        retry_count=attempt - 1,
                    )
                    break
                if cls == RetryClass.RETRYABLE_ONCE and attempt >= 2:
                    final_result = EnricherResult(
                        status=STATUS_FAILED,
                        error=str(exc),
                        error_class=error_class,
                        duration_ms=duration_ms,
                        retry_count=attempt - 1,
                    )
                    break
                # Retry with backoff.
                backoff = compute_backoff(attempt, policy)
                self._safe_append_event(
                    jsonl_path,
                    build_enricher_retry(
                        ctx,
                        backoff_s=backoff,
                        reason="transient_error",
                        error_class=error_class,
                    ),
                )
                circuit.record_failure(policy)
                metrics.record_circuit_transition(
                    from_state="closed", to_state=circuit.status.value
                )
                if circuit.is_open:
                    self._emit_circuit_opened(ctx, circuit, jsonl_path, parent_run_id)
                    metrics.record_circuit_transition(from_state="closed", to_state="open")
                    final_result = EnricherResult(
                        status=STATUS_QUARANTINED,
                        error=f"circuit_open_after_attempt_{attempt}",
                        error_class="CircuitOpen",
                        duration_ms=duration_ms,
                        retry_count=attempt - 1,
                    )
                    break
                await asyncio.sleep(backoff)
                attempt += 1
                continue

            # Success path (or terminal result from enricher). Reset the circuit's
            # consecutive-failure counter — without this, spread-out transient
            # failures across bundles accumulate monotonically and falsely
            # quarantine a healthy enricher (review 2026-07-17 H9).
            circuit.record_success()
            final_result = result
            break

        assert final_result is not None
        finished_at = utc_iso_now()
        duration_ms = int((time.monotonic() - t_start) * 1000)
        # Soft stall detection: if the enricher ran longer than the
        # heartbeat watchdog's window without calling record_heartbeat,
        # emit stall_warning. (Hard timeout is already handled by
        # asyncio.wait_for upstream; this catches the slow-but-finishing
        # case operators want to know about.)
        #
        # factor=1.2 gives 20% slack so enrichers that finish *right* at
        # expected_duration_s don't trigger spurious warnings — the hard
        # timeout still fires at 1.0× (via asyncio.wait_for above).
        if watchdog.is_stalled(factor=1.2):
            ctx_stall = RunContext(
                run_id=run_id,
                parent_run_id=parent_run_id,
                enricher_id=eid,
                enricher_version=manifest.version,
                tier=manifest.tier.value,
                attempt=attempt,
                job_id=run_id,
                cancel_event=cancel_event,
            )
            self._safe_append_event(
                jsonl_path,
                build_stall_warning(
                    ctx_stall,
                    last_heartbeat_at=utc_iso_now(),
                    expected_interval_s=watchdog.expected_interval_s,
                ),
            )
        metrics.record_result(
            final_result,
            started_at=started_at,
            finished_at=finished_at,
            duration_s=duration_ms / 1000.0,
        )

        # Cost accounting (if the enricher set EnricherResult fields).
        # For sub-5 we honour any cost the enricher returned via the
        # result's records_written for record counting; future LLM-tier
        # enrichers will inject cost via the metrics record_cost API
        # (chunk 5 LLM enrichers). The cost_state is consulted between
        # enrichers in _run_one_enricher.

        # Per-enricher cost cap check — BEFORE writing the envelope, so a
        # quarantined enricher never leaves a valid-looking output file on disk
        # for consumers to read (review 2026-07-17 M30).
        #
        # NOTE: this cap is currently INERT — CostCapState.record_cost() is not
        # wired yet (deferred to the chunk-5 LLM enrichers), so it never fires.
        # It is kept here as the enforcement point but must NOT be mistaken for
        # active cost enforcement until record_cost() is called (review M13).
        if cost_state.per_enricher_cap_exceeded(eid, manifest):
            self._mark_quarantined(metrics, reason="per_enricher_cost_cap")
            self._safe_append_event(
                jsonl_path,
                build_enricher_completed(
                    RunContext(
                        run_id=run_id,
                        parent_run_id=parent_run_id,
                        enricher_id=eid,
                        enricher_version=manifest.version,
                        tier=manifest.tier.value,
                        attempt=attempt,
                        job_id=run_id,
                        cancel_event=cancel_event,
                    ),
                    status=STATUS_QUARANTINED,
                    duration_ms=duration_ms,
                    records_written=0,
                    retries=attempt - 1,
                ),
            )
            return

        # Write envelope to disk on success (only after the per-enricher cap
        # check passed — see M30 above).
        if final_result.status == STATUS_OK:
            await self._write_envelope(
                enricher=enricher,
                bundle=bundle,
                result=final_result,
                schema_version=schema_version,
            )
            # RFC-118: advance this enricher's consumed-fingerprint cursor — full pass
            # or delta pass alike (a full pass establishes the baseline the next delta
            # diffs against). Only on OK: a failed/timed-out run leaves the cursor
            # behind, so the next run re-derives what this one missed.
            if bundle is None and manifest.supports_incremental:
                fps = (
                    incremental[0].fingerprints
                    if incremental is not None
                    else await asyncio.to_thread(_run_scan().derivations, all_bundles or [])
                )
                self._write_incremental_cursor(eid, manifest.version, fps)

        # Run-wide cap check after this enricher's contribution.
        if cost_state.run_wide_cap_exceeded(cost_opts.max_total_cost_usd_per_run):
            if cost_opts.fail_on_run_cost_cap:
                cancel_event.set()
            self._mark_skipped(metrics, reason="run_cost_cap_exceeded")
            return

        # JSONL: enricher completed.
        ctx_done = RunContext(
            run_id=run_id,
            parent_run_id=parent_run_id,
            enricher_id=eid,
            enricher_version=manifest.version,
            tier=manifest.tier.value,
            attempt=attempt,
            job_id=run_id,
            cancel_event=cancel_event,
        )
        self._safe_append_event(
            jsonl_path,
            build_enricher_completed(
                ctx_done,
                status=final_result.status,
                duration_ms=duration_ms,
                records_written=final_result.records_written,
                retries=attempt - 1,
                error=final_result.error,
                error_class=final_result.error_class,
            ),
        )
        # Cancelled outcome: emit cancel event (in addition to completed).
        if final_result.status == STATUS_CANCELLED:
            self._safe_append_event(
                jsonl_path,
                build_cancelled(
                    ctx_done,
                    reason="cancel_requested",
                    partial_records_written=final_result.records_written,
                ),
            )
        last_status = final_result.status
        completed.append(
            {
                "enricher_id": eid,
                "status": last_status,
                "duration_ms": duration_ms,
            }
        )

    # ------------------------------------------------------------------ helpers

    def _decide_all(
        self,
        enricher: Enricher,
        bundles: list[EpisodeArtifactBundle],
        opts: ExecutorOptions,
        scan: _StalenessScan,
        cancel_event: asyncio.Event | None = None,
    ) -> list[StalenessDecision]:
        """:meth:`_staleness_for` of each bundle, in order, sharing ``scan``; fewer when
        ``cancel_event`` is set part way."""
        decisions: list[StalenessDecision] = []
        if not opts.force and getattr(enricher.manifest, "writes", None):
            scan.prefetch(bundles, cancel_event)
        for bundle in bundles:
            if cancel_event is not None and cancel_event.is_set():
                break
            decisions.append(self._staleness_for(enricher, bundle, opts, scan))
        return decisions

    def _staleness_for(
        self,
        enricher: Enricher,
        bundle: EpisodeArtifactBundle,
        opts: ExecutorOptions,
        scan: _StalenessScan | None = None,
    ) -> StalenessDecision:
        """Should this enricher run for this episode? (#1649)

        ``--force`` short-circuits with its own reason so the run stats can distinguish "we
        re-ran everything on purpose" from "the staleness key thought everything had changed",
        which look identical in a plain episode count. ``scan`` holds the reads a whole scan
        shares; without one the decision reads afresh.
        """
        if opts.force:
            return StalenessDecision(True, "forced")

        writes = getattr(enricher.manifest, "writes", None)
        if not writes:
            # Nothing declared on disk to compare against — always run rather than guess.
            return StalenessDecision(True, "no_declared_output")

        scan = scan or _run_scan()
        # GI and KG are the enrichment inputs; the metadata sidecar is not (it changes on every
        # re-run for unrelated reasons, which would make every episode permanently stale).
        fingerprint = scan.fingerprint(bundle)
        if bundle.item_id is None:
            return envelope_is_current(
                load_envelope(episode_enrichment_path(bundle, writes)),
                fingerprint=fingerprint,
                enricher_version=enricher.manifest.version,
                schema_version=opts.enricher_schema_version,
            )
        return self._staleness_over_rows(enricher, bundle, fingerprint, opts, scan)

    def _staleness_over_rows(
        self,
        enricher: Enricher,
        bundle: EpisodeArtifactBundle,
        fingerprint: str | None,
        opts: ExecutorOptions,
        scan: _StalenessScan,
    ) -> StalenessDecision:
        """The previous output is the published build's (plan row 24, item 7), and its input
        fingerprint is the one recorded beside that build for the item, never one recorded for
        another build. A skipped episode keeps its output: the publish takes it from that build.
        """
        assert bundle.item_id is not None
        published = scan.published(enricher.manifest.id)
        envelope = published.envelope(bundle.item_id)
        if published.build_id is None or envelope is None:
            return StalenessDecision(True, "no_previous_output", fingerprint)
        if published.inputs is None:
            return StalenessDecision(True, "inputs_not_for_published_build", fingerprint)
        recorded = published.recorded(bundle.item_id)
        if not isinstance(recorded, dict):
            return StalenessDecision(True, "no_recorded_fingerprint", fingerprint)
        return envelope_is_current(
            {**envelope, **recorded},
            fingerprint=fingerprint,
            enricher_version=enricher.manifest.version,
            schema_version=opts.enricher_schema_version,
        )

    # ------------------------------------------------------ RFC-118 incremental

    _CURSOR_SCHEMA_VERSION = 1

    @staticmethod
    def _cursor_key(enricher_id: str) -> str:
        """The cursor's ``corpus_meta`` key over rows; the value is the file's JSON."""
        return f"enrichment_cursor:{enricher_id}"

    def _incremental_cursor_path(self, enricher_id: str) -> Path:
        """Per-enricher consumed-fingerprint cursor, next to the enricher outputs."""
        return self._corpus_root / "enrichments" / f"{enricher_id}.delta_cursor.json"

    def _load_incremental_cursor(
        self, enricher_id: str, enricher_version: str
    ) -> dict[str, str] | None:
        """The fingerprint map this enricher last successfully consumed; ``None`` = full run.

        Invalid on absence, corruption, an enricher-version bump (the output recipe
        changed), or a fingerprint-schema bump (the backbone recipe changed).
        """
        if corpus_served_from_rows():
            from podcast_scraper.enrichment import rows_inputs

            raw = rows_inputs.meta_value(self._cursor_key(enricher_id))
        else:
            try:
                raw = json.loads(
                    self._incremental_cursor_path(enricher_id).read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                return None
        if (
            not isinstance(raw, dict)
            or raw.get("schema") != self._CURSOR_SCHEMA_VERSION
            or raw.get("fp_schema") != FINGERPRINT_SCHEMA_VERSION
            or raw.get("enricher_version") != enricher_version
        ):
            return None
        fps = raw.get("fingerprints")
        if not isinstance(fps, dict):
            return None
        return {str(k): str(v) for k, v in fps.items()}

    def _write_incremental_cursor(
        self, enricher_id: str, enricher_version: str, fingerprints: dict[str, str]
    ) -> None:
        """Atomically advance the cursor. Non-fatal: a lost cursor only costs a full pass. Over
        rows it is written as ``corpus_meta`` once the build is published (:meth:`_publish_rows`).
        """
        cursor = {
            "schema": self._CURSOR_SCHEMA_VERSION,
            "fp_schema": FINGERPRINT_SCHEMA_VERSION,
            "enricher_version": enricher_version,
            "fingerprints": fingerprints,
        }
        if corpus_served_from_rows():
            self._cursors[enricher_id] = cursor
            return
        p = self._incremental_cursor_path(enricher_id)
        try:
            ensure_directory(p.parent)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cursor, sort_keys=True), encoding="utf-8")
            tmp.replace(p)
        except OSError as exc:
            logger.warning("enrichment: could not write delta cursor %s: %s", p, exc)

    def _incremental_delta_for(
        self, enricher: Enricher, all_bundles: list[EpisodeArtifactBundle]
    ) -> tuple[CorpusDelta, dict[str, Any] | None] | None:
        """Build this enricher's delta against its consumed cursor; ``None`` → run full.

        The delta diffs the CURRENT corpus fingerprints against what this enricher
        last successfully consumed — not against the orchestrator's manifest, which
        advances at finalize regardless of whether this (async) enrichment ever ran.
        """
        manifest = enricher.manifest
        if not hasattr(enricher, "enrich_incremental"):
            logger.warning(
                "enrichment: %s declares supports_incremental but implements no "
                "enrich_incremental; running full",
                manifest.id,
            )
            return None
        cursor = self._load_incremental_cursor(manifest.id, manifest.version)
        if cursor is None:
            return None
        fresh = _run_scan().derivations(all_bundles)
        delta = build_delta(fresh, cursor, all_bundles)
        if corpus_served_from_rows():
            from podcast_scraper.enrichment import rows_inputs

            prior = rows_inputs.corpus_previous(manifest.id)
        else:
            prior = load_envelope(corpus_enrichment_path(self._corpus_root, manifest.writes))
        prior_output = prior.get("data") if isinstance(prior, dict) else None
        logger.info(
            "enrichment incremental: %s delta changed=%d removed=%d total=%d",
            manifest.id,
            len(delta.changed_ids),
            len(delta.removed_ids),
            len(delta.all_bundles),
        )
        return delta, prior_output

    @staticmethod
    def _rows_entity_full_pass(
        enricher_id: str, all_bundles: list[EpisodeArtifactBundle]
    ) -> tuple[CorpusDelta, dict[str, Any] | None]:
        """An entity enricher's full pass over rows, as a delta naming every episode with the
        published build as its previous output. ``enrich`` takes the rows it carries forward
        from its file in the corpus dir, which over rows holds none, so a full pass there would
        publish only the entities one run's budget derives (database, 2026-12-03: 200 of 2716
        persons). Not ``forced``: that is the enricher's ``refresh``, which re-fetches all."""
        from podcast_scraper.enrichment import rows_inputs

        delta = build_delta(_run_scan().derivations(all_bundles), {}, all_bundles)
        prior = rows_inputs.corpus_previous(enricher_id)
        logger.info(
            "enrichment rows: %s full pass over %d episodes from its published build (%s)",
            enricher_id,
            len(all_bundles),
            "present" if prior is not None else "absent",
        )
        return delta, prior.get("data") if isinstance(prior, dict) else None

    def _resolve_active(
        self, opts: ExecutorOptions, health: HealthRegistry
    ) -> tuple[list[Enricher], list[tuple[str, str]]]:
        """Filter the registry to enrichers active for this run.

        Returns ``(active, unavailable)`` where ``unavailable`` is the
        list of ``(enricher_id, reason)`` pairs from
        ``registry.list_enabled`` that were skipped due to config/wiring
        gaps (``"not_registered"`` or ``"requires_opt_in"``). Intentional
        runtime filters (``--only`` / ``--skip`` / health auto-disable)
        are NOT included in ``unavailable`` — those are expected.

        Raises :class:`EnrichmentConfigurationError` when the CONFIGURED set is empty before
        any filtering — see below for why that is fatal rather than a quiet success.
        """
        from_set, unavailable = self._registry.list_enabled(self._enricher_set)

        # An empty CONFIGURED set is a configuration failure, never a successful no-op (#1648).
        #
        # The most expensive silence in this project's history. Profile resolution dropped the
        # profile name (Config had no ``profile`` field), ``enricher_set_for_profile(None)``
        # correctly returned the empty set, and the executor ran zero enrichers and reported
        # ``status: ok`` in 3 ms. Every enrichment run the corpus ever had did exactly this,
        # for a month, while every dashboard read green.
        #
        # Checked HERE, on ``from_set``, and not on the post-filter list: everything being
        # disabled by the health registry is a state the circuit breaker is *designed* to
        # produce, and conflating the two would turn a working safety mechanism into a crash.
        if not from_set and not unavailable:
            raise EnrichmentConfigurationError(
                "Enrichment resolved ZERO enrichers from its configuration — nothing would be "
                "computed, so this run is misconfigured rather than complete. "
                f"enricher_set={sorted(getattr(self._enricher_set, 'ids', []) or [])!r}. "
                "Most likely the profile name never reached Config.profile (#1648): check "
                "that the caller passed --profile, or that the corpus YAML declares an "
                "enrichment.enrichers block."
            )
        result: list[Enricher] = []
        only = set(opts.only or [])
        skip = set(opts.skip or [])
        for enr in from_set:
            eid = enr.manifest.id
            if only and eid not in only:
                continue
            if eid in skip:
                continue
            if not health.is_active(eid):
                logger.info(
                    "enrichment: skipping %r (health inactive — auto_disabled or "
                    "cooldown_active)",
                    eid,
                )
                continue
            result.append(enr)
        return result, unavailable

    def _safe_append_event(self, path: Path, payload: dict[str, Any]) -> None:
        """Append the event to ``run.jsonl`` AND put it on the canonical telemetry stream.

        Both, deliberately. ``run.jsonl`` is what ``/api/enrichment/*`` and the run-summary read;
        ``emit_event(sink="log")`` is what Alloy ships to VictoriaLogs. Enrichment had only the
        first, so it was observable ON DEMAND but invisible to alerting: measured on prod
        2026-09-14, a 24h VictoriaLogs window held ZERO enrichment lines (vs 138 pipeline_stage
        series in VictoriaMetrics), and the only hits for /api/enrichment were HTTP access logs —
        the fact that someone asked, never what the run did. A failing enricher left no trail
        off-box at all: org_web's ``NameError: name 'qid' is not defined`` existed solely in this
        file while the central stack showed a 202 and nothing else. See #2071.

        This is the single chokepoint for all nine emission sites in the executor, which is why
        the fix lives here rather than at each call site. Additive: no consumer of run.jsonl sees
        any change, and the emit is guarded so telemetry can never fail a run.
        """
        try:
            append_event(path, payload)
        except OSError as exc:
            logger.warning(
                "enrichment event append failed: %s (event=%s)",
                exc,
                payload.get("event_type"),
            )
        # Mirror onto stdout for the shipping agent. Reuse the payload's own ts so the file row
        # and the shipped row carry the SAME timestamp and can be correlated; event_type is passed
        # positionally because emit_event sets it itself.
        fields = {k: v for k, v in payload.items() if k not in ("event_type", "ts")}
        try:
            emit_event(
                str(payload.get("event_type") or "enrichment.event"),
                sink="log",
                ts=payload.get("ts"),
                **fields,
            )
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a run
            # emit_event swallows its OWN errors, but this call site must not depend on that:
            # a bad payload or a future change there would otherwise turn an observability
            # detail into a failed enrichment. Observability is strictly additive to the run.
            logger.warning(
                "enrichment event emit failed: %s (event=%s)",
                exc,
                payload.get("event_type"),
            )

    def _emit_circuit_opened(
        self,
        ctx: RunContext,
        circuit: EnricherCircuitState,
        jsonl_path: Path,
        parent_run_id: str | None,
    ) -> None:
        """Fire JSONL + Sentry breadcrumb for circuit-opened."""
        self._safe_append_event(
            jsonl_path,
            build_circuit_opened(
                ctx,
                consecutive_failures=circuit.consecutive_failures,
                cooldown_until=None,
            ),
        )
        breadcrumb_circuit_opened(
            ctx,
            consecutive_failures=circuit.consecutive_failures,
            cooldown_until=None,
        )

    async def _write_envelope(
        self,
        *,
        enricher: Enricher,
        bundle: EpisodeArtifactBundle | None,
        result: EnricherResult,
        schema_version: str,
    ) -> None:
        """Build + write the on-disk envelope for a successful result; over rows, hold it for
        the publish instead (:meth:`_publish_rows`), as the corpus dir keeps no outputs.

        ``records_written`` accounting lives on ``EnrichmentMetrics``
        (the upstream ``record_result`` call already counted it from
        ``result.records_written``) — this method is purely the
        envelope's write.
        """
        manifest = enricher.manifest
        envelope = build_envelope(
            result=result,
            enricher_id=manifest.id,
            enricher_version=manifest.version,
            schema_version=schema_version,
        )
        payload = envelope.to_dict()
        rows = corpus_served_from_rows()
        if manifest.scope is EnricherScope.EPISODE:
            assert bundle is not None
            path = episode_enrichment_path(bundle, manifest.writes)
            # Stamp the INPUT fingerprint alongside the output (#1649) so the next run can tell
            # "this episode's GI/KG are unchanged" from "this enricher is at the same version".
            # Only the first of those justifies skipping; conflating them is what would make a
            # post-repair re-run silently do nothing.
            fingerprint = _run_scan().fingerprint(bundle)
            if fingerprint:
                payload["input_fingerprint"] = fingerprint
        else:
            path = corpus_enrichment_path(self._corpus_root, manifest.writes)
        if rows:
            # Over rows the corpus dir holds only operator files: the run's outputs go to the
            # publish (:meth:`_publish_rows`) and nowhere else.
            relpath = path.relative_to(self._corpus_root).as_posix()
            self._payloads.setdefault(manifest.id, {})[relpath] = payload
            if result.groupings is not None:
                self._groupings[manifest.id] = result.groupings
            self._wrote.setdefault(manifest.id, set())
            return
        try:
            # Atomic: a crash mid-write must leave the previous envelope, never a truncated one.
            # The next run reads its own previous output (the storyline registry lives
            # in it), and a half-written file would read as "no previous run". On a worker
            # thread: its fsync held the loop 4.5 s and 8.4 s on a btrfs CI host, and every
            # co-running enricher whose deadline fell inside was reported a timeout (Common CI
            # 2026-12-21, jobs 156727702200 and 156775153667).
            mark = manifest.id not in self._marked_pending and pipeline_is_configured()
            self._marked_pending.add(manifest.id)
            await asyncio.to_thread(self._write_envelope_file, manifest.id, path, payload, mark)
            touched = self._wrote.setdefault(manifest.id, set())
            if bundle is not None:
                touched.update(self._metadata_relpath(bundle.metadata_path))
        except OSError as exc:
            logger.warning(
                "enrichment envelope write failed: %s (enricher=%s, path=%s)",
                exc,
                manifest.id,
                path,
            )

    def _write_envelope_file(
        self, enricher_id: str, path: Path, payload: dict[str, Any], mark: bool
    ) -> None:
        """The envelope file, after marking its enricher pending when ``mark``: a cancel or crash
        once the file can land skips this run's publish, and the next run reads the file as
        current and skips the episode, so only the mark makes it publish (batch 4 item 53). The
        publish that lands clears it."""
        if mark:
            from podcast_scraper.db.enrichment_rows import keep_pending

            keep_pending(self._corpus_root, enricher_id)
        write_json_atomic(path, payload, indent=2)

    @staticmethod
    def _mark_quarantined(metrics: EnrichmentMetrics, *, reason: str) -> None:
        metrics.record_result(
            EnricherResult(status=STATUS_QUARANTINED, error=reason, error_class="Quarantine"),
            started_at=utc_iso_now(),
            finished_at=utc_iso_now(),
        )

    @staticmethod
    def _mark_skipped(metrics: EnrichmentMetrics, *, reason: str) -> None:
        metrics.record_result(
            EnricherResult(status=STATUS_SKIPPED, error=reason, error_class="Skip"),
            started_at=utc_iso_now(),
            finished_at=utc_iso_now(),
        )

    @staticmethod
    def _aggregate_run_status(
        metrics_by_id: dict[str, EnrichmentMetrics],
        cancel_event: asyncio.Event,
        unavailable: list[tuple[str, str]] | None = None,
    ) -> str:
        """Aggregate per-enricher outcomes into a run-level status.

        * Any cancelled marker → ``cancelled`` for the run.
        * Else any failed / timeout / quarantined → ``failed`` for the
          run.
        * Else any config/wiring gaps (``unavailable`` non-empty) →
          ``partial`` for the run.
        * Else ``ok``.
        """
        if cancel_event.is_set():
            return STATUS_CANCELLED
        any_fail = False
        for m in metrics_by_id.values():
            if m.runs_cancelled > 0:
                return STATUS_CANCELLED
            if m.runs_failed > 0 or m.runs_timeout > 0 or m.runs_quarantined > 0:
                any_fail = True
        if any_fail:
            return STATUS_FAILED
        if unavailable:
            return STATUS_PARTIAL
        return STATUS_OK


# Convenience to satisfy mypy on safety-net mark_quarantined for
# circuit-open at run start (``status`` requires non-OK + error).
_QUARANTINED_AT_START_REASON = "circuit_open_at_run_start"


# ---------------------------------------------------------------------------
# Auto-disable + Sentry message helpers (consumed by the JSON Schema CLI
# layer; surface here for testability).
# ---------------------------------------------------------------------------


def emit_auto_disable_event(
    *,
    jsonl_path: Path,
    ctx: RunContext,
    consecutive_failed_runs: int,
    reason: str,
) -> None:
    """Fire JSONL + Sentry message for an auto-disable event.

    Called by the health-update boundary at end of run when the
    threshold is reached (see ``HealthRegistry.update_after_run`` for
    the counter; this just fires the o11y surfaces).
    """
    try:
        append_event(
            jsonl_path,
            build_auto_disabled(
                ctx,
                consecutive_failed_runs=consecutive_failed_runs,
                reason=reason,
            ),
        )
    except OSError as exc:
        logger.warning("enrichment auto_disabled event append failed: %s", exc)
    message_auto_disabled(ctx, consecutive_failed_runs=consecutive_failed_runs, reason=reason)
