"""Enricher protocol — the canonical interface for the enrichment layer.

Amends RFC-088 §Enricher Protocol (was: sync ``def enrich(...) -> dict``):
the protocol is now ``async``, returns a typed ``EnricherResult``, and
receives a ``RunContext`` correlation envelope. Sync deterministic bodies
use the ``@sync_enricher`` decorator to run in the default thread executor.

See ``docs/rfc/RFC-088-enrichment-layer-architecture.md`` §Enricher Protocol
for the amended protocol shape. Audit cross-ref:
``docs/rfc/RFC-088-enrichment-layer-architecture.md`` §B1 (async amendment) + §B2
(EnricherResult definition).
"""

from __future__ import annotations

import asyncio
import functools
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Coroutine, Protocol, runtime_checkable


class EnricherScope(Enum):
    """What the enricher's output is a fact ABOUT — which decides how it is scheduled.

    Scope follows the nature of the OUTPUT, not the cost of the work:

    * ``EPISODE`` — a fact about ONE episode (insight density across its thirds, its
      sentiment). Written beside that episode as ``{stem}.{writes}`` and staleness-gated,
      so an unchanged episode is skipped (#1649).
    * ``CORPUS`` — a true AGGREGATION that only exists when you look across episodes
      (guest co-appearance pairs, theme clusters, topic velocity). Uncomputable per episode,
      correct to redo wholesale.
    * ``ENTITY`` — a fact about a PERSON or ORGANISATION, independent of any one episode:
      Aaron Burr's Wikipedia bio is the same fact whether he appears in one episode or fifty.

    ENTITY exists because person_web / org_web fit NEITHER of the first two, and forcing them
    into one broke something either way. As CORPUS they were treated as an aggregation, so every
    run walked every entity and a ``[:max]`` slice of that sorted list silently capped total
    coverage forever. As EPISODE they would have written the SAME bio into every episode a
    person appears in — duplicating an entity fact across episodes, which is exactly what an
    entity layer must not do.

    Scheduling-wise ENTITY runs like CORPUS (once per run, with every bundle available so it can
    discover the entity set). The difference is semantic and it is the enricher's job: the output
    is keyed by entity id and already-derived entities are carried forward, so a run only fetches
    entities it has never seen.
    """

    EPISODE = "episode"
    CORPUS = "corpus"
    ENTITY = "entity"


class EnricherTier(Enum):
    """Resilience tier — drives the retry/circuit/auto-disable policy."""

    DETERMINISTIC = "deterministic"
    EMBEDDING = "embedding"
    ML = "ml"
    LLM = "llm"
    # External-web fetch (wave-G): reaches out to a third-party source (Wikipedia, …) at
    # enrichment time. Like ML/LLM it is unreliable + rate-limited (retry/circuit), and like them
    # it is EXCLUDED from the airgapped CI profile — it lives only in non-airgapped profiles, and
    # tests fixture the fetch so CI never makes a live call.
    WEB = "web"


# Canonical status vocabulary for ``EnricherResult.status``.
# Kept as string constants (not an enum) so JSONL events and metrics
# record stable strings without enum serialization concerns.
STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_PARTIAL = "partial"  # some enabled enrichers could not run (config/wiring gap)
STATUS_TIMEOUT = "timeout"
STATUS_QUARANTINED = "quarantined"
STATUS_CANCELLED = "cancelled"
STATUS_SKIPPED = "skipped"

ALL_STATUSES: frozenset[str] = frozenset(
    {
        STATUS_OK,
        STATUS_FAILED,
        STATUS_PARTIAL,
        STATUS_TIMEOUT,
        STATUS_QUARANTINED,
        STATUS_CANCELLED,
        STATUS_SKIPPED,
    }
)


@dataclass(frozen=True)
class EpisodeArtifactBundle:
    """Resolved paths to core artifacts for one episode."""

    metadata_path: Path  # e.g. metadata/0001 - ep.metadata.json
    gi_path: Path | None  # e.g. metadata/0001 - ep.gi.json
    kg_path: Path | None  # e.g. metadata/0001 - ep.kg.json
    bridge_path: Path | None  # e.g. metadata/0001 - ep.bridge.json
    episode_id: str  # raw GUID or sha256:... (no "episode:" prefix)
    stem: str  # shared filename stem, e.g. "0001 - ep"
    # Set when the corpus is served from rows (enrichment.rows_inputs): the loaders read the
    # item's documents by it, and the three input paths are None.
    item_id: int | None = None
    # The item's audience (RFC-138 §4): a ``review`` episode is enriched like any other but feeds
    # no corpus-wide output. Files mode has no audience, so what it finds is ``public``.
    audience: str = "public"


def aggregate_inputs(
    bundles: list[EpisodeArtifactBundle] | None,
) -> list[EpisodeArtifactBundle] | None:
    """What a corpus-wide output is built from: the ``public`` bundles (RFC-138 §4). A show in
    review joins the themes, storylines and other aggregates when it is published."""
    if bundles is None:
        return None
    return [b for b in bundles if b.audience == "public"]


@dataclass(frozen=True)
class ProviderRequirement:
    """An enricher's required injectable provider/scorer.

    Drives the UI's "Provider" form section (which dropdown of types
    to show) and the workflow's ``--with-ml`` decision (whether the
    spawned CLI needs to wire a provider for this enricher).

    Deterministic enrichers omit this entirely. ML / embedding / NLI
    enrichers declare exactly one — the protocol name (a stable
    string like ``"EmbeddingProvider"`` or ``"NliScorer"``) and a
    short description for the form label.
    """

    protocol: str  # e.g. "EmbeddingProvider", "NliScorer"
    description: str  # human-facing label for the UI


@dataclass(frozen=True)
class AccuracyGateRule:
    """One accuracy threshold on an enricher's eval metric.

    The acceptance-gate analogue of a provider regression rule: where that
    fires on a *delta vs baseline*, this fires on an
    *absolute floor* — the enricher is promoted only when
    ``metrics[metric_name] >= min_value``. Declared on the manifest,
    checked by ``podcast_scraper.enrichment.eval.gate``.
    """

    metric_name: str  # e.g. "precision", "recall_at_k", "mae_within"
    min_value: float  # inclusive floor the metric must reach to promote
    severity: str = "error"  # "error" gates admission; "warning"/"info" advisory only


@dataclass(frozen=True)
class AccuracyGateSpec:
    """An enricher's declared accuracy bar for admission.

    Co-located with ``config_schema`` / ``provider_requirement`` on the
    manifest so an enricher fully self-describes: what it reads/writes, its
    knobs, its provider need, AND the accuracy it must prove to ship.
    ``enrichment.eval.gate`` reads the latest ``data/eval`` metrics and
    evaluates these rules; the result drives ``enrichment.eval.admission``
    → registry → profiles → UI config (mirrors how providers are gated).
    """

    rules: tuple[AccuracyGateRule, ...]
    # What to do when no eval metrics exist yet (nothing has measured this
    # enricher). "reject": excluded until a passing eval is recorded — the
    # safe default for a known-broken enricher (e.g. topic_consensus after
    # #1106). "admit": shipped provisionally until an eval proves otherwise.
    on_missing_data: str = "reject"


@dataclass(frozen=True)
class EnricherManifest:
    """Declares an enricher's inputs, outputs, tier, scope, and cost caps."""

    id: str  # e.g. "insight_density"
    version: str  # semver e.g. "1.0.0"
    scope: EnricherScope
    tier: EnricherTier
    reads: list[str]  # artifact suffixes consumed, e.g. [".kg.json", ".bridge.json"]
    writes: str  # output filename, e.g. "insight_density.json"
    description: str
    requires_opt_in: bool = False  # True forces double-opt-in for LLM tier
    # Cost-cap fields (O1 decision): per-enricher soft budget; exceeded
    # → quarantine that enricher only. ``None`` means unbounded.
    max_cost_usd_per_run: float | None = None
    # Expected wall-clock seconds (per episode for EPISODE scope, per
    # corpus for CORPUS scope). Used by the heartbeat watchdog to
    # detect stalls; ``None`` disables.
    expected_duration_s: int | None = None
    # JSON-Schema fragment describing this enricher's per-run knobs
    # (top_k, threshold, alpha, window_months, …). Used by both YAML
    # validation and the UI's form generation — adding a knob here +
    # reading it from ``config.get(name, default)`` in ``_compute``
    # makes it operator-tunable end-to-end with no UI code change.
    # ``None`` means "no tunable knobs"; ``{}`` is allowed if the
    # enricher accepts arbitrary keys but doesn't constrain them.
    config_schema: dict[str, Any] | None = None
    # Optional provider injection requirement. Drives ``--with-ml``
    # CLI flag wiring + the UI's per-row Provider form section.
    # Deterministic enrichers leave this ``None``.
    provider_requirement: ProviderRequirement | None = None
    # Optional accuracy gate. When set, ``enrichment.eval.admission`` promotes
    # this enricher into the registry (→ profiles → UI config) only if the
    # latest ``data/eval`` metrics clear every "error"-severity rule. ``None``
    # means "no accuracy bar declared" → always admitted (the six deterministic
    # enrichers today). This is the data-driven replacement for hand-editing
    # the shipping set in ``profile_sets``.
    accuracy_gate: AccuracyGateSpec | None = None
    # RFC-118: declared (not duck-typed) — the enricher implements
    # ``enrich_incremental`` and the executor may hand it a corpus delta instead
    # of paying the full cross-episode pass. The incremental path MUST be
    # output-identical to a full ``enrich()`` over the same corpus (the
    # reconciliation test is the merge gate, RFC-118 §7). Only worth declaring
    # when cost is superlinear in corpus size AND decomposable by episode pair.
    supports_incremental: bool = False


@dataclass(frozen=True)
class RunContext:
    """Correlation envelope passed into every ``enrich()`` call.

    Threads ``run_id`` / ``enricher_id`` / ``tier`` / ``attempt`` through
    every emit surface (Sentry tags, Langfuse metadata, Loki structured
    extras, JSONL events, run_summary, status, health) so
    ``prod_correlate(run_id)`` returns one consistent story across
    pipeline + enrichment + LLM calls.
    """

    run_id: str
    parent_run_id: str | None  # pipeline run_id if attached; None standalone
    enricher_id: str
    enricher_version: str
    tier: str  # serialized ``EnricherTier``
    attempt: int  # 1-indexed; bumps on retry
    job_id: str  # jobs-API record id (== run_id for standalone enrichment)
    # Cooperative cancel signal of this attempt: set when its hard cap fires and whenever the
    # run's own event is set (Ctrl-C, the run cost cap); setting it does not cancel the run.
    # Long-running enricher bodies check ``ctx.cancel_event.is_set()`` between batches and bail
    # with status == "cancelled" + partial-output preservation.
    cancel_event: asyncio.Event


@dataclass(frozen=True)
class EnricherResult:
    """Canonical return shape — ``enrich()`` never raises out of itself.

    The executor reads ``status`` to drive the state machine; the
    envelope writer reads ``data`` to populate the on-disk file when
    ``status == "ok"``.
    """

    status: str
    data: dict[str, Any] | None = None
    error: str | None = None
    error_class: str | None = None
    retry_count: int = 0
    circuit_state: str | None = None
    duration_ms: int = 0
    records_written: int = 0
    #: The files the run stored under the assets root, each ``{owner_kind, owner, role, path,
    #: attrs}`` (``owner`` the owner's natural key, ``path`` relative to the assets root): the
    #: publish registers them as ``corpus.assets`` rows (plan row 24, item 7).
    assets: list[dict[str, Any]] = field(default_factory=list)
    #: The clustering run's documents (``db.importers.corpus_groupings.Groupings``), from
    #: ``topic_theme_clusters``: over rows the publish takes the groupings only from here, never
    #: from the corpus dir; ``None`` publishes no cluster build (plan row 24, item 7).
    groupings: Any = None

    def __post_init__(self) -> None:
        if self.status not in ALL_STATUSES:
            raise ValueError(
                f"EnricherResult.status must be one of {sorted(ALL_STATUSES)}, "
                f"got {self.status!r}"
            )
        if self.status == STATUS_OK and self.data is None:
            raise ValueError("EnricherResult.status=='ok' requires non-None data")


@runtime_checkable
class Enricher(Protocol):
    """The canonical async enricher protocol.

    PEP 544 structural typing + ``@runtime_checkable``; consistent with
    the existing provider protocols (ADR-020). Single-method, stateless
    units with no lifecycle.
    """

    @property
    def manifest(self) -> EnricherManifest:
        """Declare inputs, outputs, tier, and scope."""
        ...

    async def enrich(
        self,
        *,
        bundle: EpisodeArtifactBundle | None,  # set for EPISODE scope
        corpus_root: Path,
        all_bundles: list[EpisodeArtifactBundle] | None,  # set for CORPUS scope
        config: dict[str, Any],
        ctx: RunContext,
    ) -> EnricherResult:
        """Compute enrichment. Return an ``EnricherResult`` — never raise.

        Catch exceptions internally and return ``result.status ==
        "failed"`` with ``error`` / ``error_class`` set. Never modify
        any core artifact file.

        Long-running bodies MUST check ``ctx.cancel_event.is_set()``
        between batches and bail cleanly with ``status == "cancelled"``
        + partial-output preservation.

        For sync deterministic bodies, decorate the implementation with
        ``@sync_enricher`` — the decorator runs the function in the
        default thread executor and wraps the return in
        ``EnricherResult``.

        RFC-118: an enricher whose manifest declares
        ``supports_incremental=True`` additionally implements::

            async def enrich_incremental(
                self, *, delta, prior_output, corpus_root, config, ctx
            ) -> EnricherResult

        where ``delta`` is a ``podcast_scraper.corpus_delta.CorpusDelta`` and
        ``prior_output`` is the prior envelope's ``data`` dict (or ``None``).
        It recomputes only what the delta touches (reusing cached raw scores)
        and returns the SAME ``data`` shape as ``enrich()`` — output-identical
        to a full pass over the same corpus (§7 reconciliation gate). The
        method is intentionally NOT part of this Protocol so the six
        full-recompute enrichers stay untouched; the executor dispatches on
        the manifest flag.
        """
        ...


def sync_enricher(
    func: Callable[..., Any],
) -> Callable[..., Coroutine[Any, Any, EnricherResult]]:
    """Decorator: wrap a sync enricher body to satisfy the async protocol.

    Runs the sync body via ``asyncio.to_thread`` so the executor's
    async machinery flows uninterrupted. Sync deterministic enrichers
    use this so authors don't pay the async ceremony tax.

    .. warning:: **Not cancellation-safe.** A sync body running in the thread
       cannot observe ``ctx.cancel_event`` (an ``asyncio.Event``) mid-computation,
       so ``wait_for``/timeout cancels the *awaitable wrapper* but the thread runs
       to completion, wasting a CPU core (review 2026-07-17 M14). Bodies with
       O(n^2)+ inner loops over large corpora SHOULD periodically check
       ``ctx.cancel_event.is_set()`` (``is_set()`` is thread-safe) and bail early.

    Behaviour:

    * If the wrapped function returns a ``dict``, the decorator wraps
      it in ``EnricherResult(status="ok", data=..., records_written=N)``
      where ``N`` is the largest top-level list length in the dict
      (the natural "primary record collection" — pairs / persons /
      topics / insight_segments / ...). Returns 0 for dicts with no
      list values.
    * If the wrapped function returns an ``EnricherResult``, it's
      passed through unchanged.
    * If the wrapped function raises, the decorator returns
      ``EnricherResult(status="failed", error=str(exc),
      error_class=type(exc).__name__)`` — matches the executor's
      safety-net contract.
    """

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> EnricherResult:
        """Async wrapper threading the sync body through asyncio.to_thread."""
        try:
            result = await asyncio.to_thread(func, *args, **kwargs)
        except Exception as exc:  # pylint: disable=broad-except
            return EnricherResult(
                status=STATUS_FAILED,
                error=str(exc),
                error_class=type(exc).__name__,
            )
        if isinstance(result, EnricherResult):
            return result
        if isinstance(result, dict):
            records = max(
                (len(v) for v in result.values() if isinstance(v, list)),
                default=0,
            )
            return EnricherResult(status=STATUS_OK, data=result, records_written=records)
        raise TypeError(
            "@sync_enricher: function must return dict or EnricherResult, "
            f"got {type(result).__name__}"
        )

    return wrapper


@dataclass
class EnricherSet:
    """Minimal stub — chunk 7 extends with profile-preset wiring.

    Defines which enrichers are active for a given run and their
    per-enricher config overrides. Chunk 1 ships this stub so the
    executor has something to consume via the no-op path; chunk 7
    wires ``ProfilePreset`` → ``EnricherSet`` construction with the
    profile-preset matrix from RFC-088 plan §"Profile-preset matrix".
    """

    enabled_enrichers: list[str] = field(default_factory=list)
    per_enricher_config: dict[str, dict[str, Any]] = field(default_factory=dict)
    opt_in_flags: dict[str, bool] = field(default_factory=dict)

    def is_enabled(self, enricher_id: str) -> bool:
        """True when this enricher should run in this set."""
        return enricher_id in self.enabled_enrichers

    def get_config(self, enricher_id: str) -> dict[str, Any]:
        """Per-enricher config override (empty dict when no override)."""
        return self.per_enricher_config.get(enricher_id, {})

    def has_opt_in(self, enricher_id: str) -> bool:
        """True when the LLM-tier opt-in flag is set for this enricher."""
        return bool(self.opt_in_flags.get(enricher_id, False))
