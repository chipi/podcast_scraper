"""Per-episode processing manifest (RFC-109 / ADR-132).

A ``<transcript-base>.manifest.json`` sidecar: the source of truth for **how** an episode was
processed — per-stage provenance, quality metrics, method versions, cost, and rework flags. It
complements ``metadata.json`` (the **product** record, ADR-133), which says what the episode *is*.

The honesty rule (ADR-132 §Convention 1): **each stage writes its own block from its own result,
never from ``cfg``.** A field no stage owns is not added — that is the ``whisper_model``-from-config
rot this artifact exists to prevent.

Versioning is layered (ADR-132 §Convention 2): ``git_sha`` (+ ``git_dirty``) is the exact-code
ground-truth backstop; ``pipeline_composition_version`` is a hash of *which stages ran* (the
stage-graph shape — a re-wire like moving the ASR gate downstream of diarization changes it); and
each stage's ``method_version`` (inside its block) is the reprocess **query key** — bumped when that
stage's logic changes, so "reprocess exactly the episodes produced by the old naming logic" is a
query, not a guess.

With a pipeline database the manifest is the episode's ``processing_manifests`` row for the run
directory (batch 3 item 46; one row per sidecar, a new run starting a new one): a stage merges its
block into the row and the roll-ups are recomputed under the row's lock, then the sidecar is
written from the row. Without one, the writer is a read-modify-write on
the sidecar: load-or-init, set ``stages[name]``, recompute the roll-ups, write back. Stages run
sequentially within one episode's worker and each episode has its own manifest, so there is no
cross-episode contention either way.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from .run_manifest import _get_git_info

logger = logging.getLogger(__name__)

# Bumped only on a breaking change to the top-level manifest shape.
MANIFEST_SCHEMA_VERSION = 1

# The reprocess query key, one per stage. Bump when a STAGE'S LOGIC changes (not its config). One
# edit here is greppable and is what makes "reprocess episodes below naming-3" expressible.
METHOD_VERSIONS: Dict[str, str] = {
    "asr": "asr-gate-1",  # ADR-131 speech-normalized coverage gate + failover
    "diarization": "diar-1",
    "naming": "naming-4",  # ADR-139 text-normalization contract: narrated-desk cue vocab +
    # case-blind metadata-anchored self-intro + nickname/ASR-fuzzy binding + org-form reject + "my
    # name is" discovery + Pattern-B (bounded unknown-vs-tape classification, defect-share alarm)
    # Not in CANONICAL_STAGE_ORDER on purpose: adding it there would change every
    # episode's pipeline_composition_version and invalidate existing reprocess queries for a
    # sidecar that no consumer reads yet.
    "turns": "turns-1",
    # RFC-124. This one IS in CANONICAL_STAGE_ORDER — see the note there for why the two
    # decisions differ.
    "translation": "translation-1",
    "summary": "summary-1",
    "gi": "gi-1",
    "kg": "kg-1",
}

# Canonical stage order for the composition hash — the order stages run in the pipeline. The
# composition version is derived from the SUBSET that actually ran, in this order.
# `translation` sits between naming and summary: naming runs on the SOURCE text (§5.4 C-6) and
# every downstream stage reads English.
#
# UNLIKE `turns`, THIS ONE IS IN THE ORDER, AND THAT MOVES EVERY EPISODE'S COMPOSITION HASH ONCE.
# The difference is that turns is a structural view of an artifact while translation is a stage in
# the graph — a pipeline with a translation step is genuinely not the pipeline without one, which
# is exactly what this hash exists to say. The cost is real and one-time: "reprocess everything
# below composition version X" stops matching pre-S2.2 episodes, so a query written against the
# old hash has to be reissued against the new one.
CANONICAL_STAGE_ORDER = ("asr", "diarization", "naming", "translation", "summary", "gi", "kg")

# Closed vocabulary of rework signals so the corpus ledger can GROUP BY them (ADR-132).
QUALITY_FLAGS = frozenset(
    {
        "asr_failover",
        "asr_speech_coverage_low",
        "asr_unpunctuated",  # #2284 — emitted since then, missing from this vocabulary until now
        "asr_language_mismatch",  # #2187
        "asr_untranscribed_speech",  # #2187
        "asr_speech_recovered",  # #2187 A2 (diarized and silent gaps)
        "asr_stretched_words_replaced",  # D16
        "asr_invented_lines_removed",  # #2187
        "asr_partly_unpunctuated",  # #2187
        "asr_punctuation_repaired",  # #2187
        "unnamed_dominant_voice",
        "guest_in_title_not_placed",
        "empty_host_anchor",
        "gi_all_gated",
        "kg_extraction_failed",  # backlog item 41: KG extraction attempted, nothing came back
    }
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class EpisodeCostProbe:
    """Per-episode cost capture for the summary/GI/KG stages, for the processing manifest (RFC-109).

    Summary/GI/KG cost is recorded by the LLM providers (gemini/deepseek/grok/anthropic/mistral, all
    via the same ``record_llm_summarization_call`` / ``record_llm_gi_call`` / ``record_llm_kg_call``
    / ``record_llm_gi_evidence_stage_call`` hooks) onto **run-level** accumulators on
    ``pipeline_metrics`` — which is shared across parallel episodes, so a before/after delta on it
    is racy. This probe wraps ``pipeline_metrics`` for the duration of ONE episode's LLM stages: it
    forwards every attribute and method to the real object (so run totals and all other counters
    stay correct) while capturing that episode's summary/GI/KG cost in isolation. Provider-agnostic:
    hooks the recorder methods every provider funnels cost through, not any one provider.
    """

    __slots__ = (
        "_inner",
        "summary_cost_usd",
        "gi_cost_usd",
        "kg_cost_usd",
        "speaker_detection_cost_usd",
        "translation_cost_usd",
        "translation_units",
        "translation_input_tokens",
        "translation_output_tokens",
    )

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "summary_cost_usd", 0.0)
        object.__setattr__(self, "gi_cost_usd", 0.0)
        object.__setattr__(self, "kg_cost_usd", 0.0)
        object.__setattr__(self, "speaker_detection_cost_usd", 0.0)
        object.__setattr__(self, "translation_cost_usd", 0.0)
        object.__setattr__(self, "translation_units", 0)
        object.__setattr__(self, "translation_input_tokens", 0)
        object.__setattr__(self, "translation_output_tokens", 0)

    def record_llm_translation_call(
        self, input_tokens: int, output_tokens: int, cost_usd: Optional[float] = None
    ) -> Any:
        """Accumulate this episode's translation cost AND its unit/token totals, then forward.

        TOKENS AND UNITS, not just cost, unlike every other recorder here. Translation is local
        GPU, so its cost is a measured zero and accumulating it alone would record nothing useful.
        What S2.10 needs to size translation capacity is how many UNITS an episode took and how
        many tokens they moved — and those are per-unit facts that only exist at this hook, since
        an episode makes 200-250 calls through it.
        """
        object.__setattr__(self, "translation_units", self.translation_units + 1)
        object.__setattr__(
            self, "translation_input_tokens", self.translation_input_tokens + int(input_tokens or 0)
        )
        object.__setattr__(
            self,
            "translation_output_tokens",
            self.translation_output_tokens + int(output_tokens or 0),
        )
        if cost_usd:
            object.__setattr__(
                self, "translation_cost_usd", self.translation_cost_usd + float(cost_usd)
            )
        return self._inner.record_llm_translation_call(
            input_tokens, output_tokens, cost_usd=cost_usd
        )

    def record_llm_speaker_detection_call(
        self, input_tokens: int, output_tokens: int, cost_usd: Optional[float] = None
    ) -> Any:
        """Accumulate this episode's speaker-detection cost, then forward to the real recorder.

        Added after the #1657 acceptance run showed ``naming.cost_usd: null`` on every episode
        while ``llm_speaker_detection_cost_usd`` was accruing at run level. Speaker naming is
        NOT always free — ``speaker_detector_provider: litellm`` in ``cloud_balanced`` resolves
        voices with a real LLM call — so the manifest was under-reporting every episode's true
        cost by exactly that amount, and ``cost_usd_total`` inherited the gap.
        """
        if cost_usd:
            object.__setattr__(
                self,
                "speaker_detection_cost_usd",
                self.speaker_detection_cost_usd + float(cost_usd),
            )
        return self._inner.record_llm_speaker_detection_call(
            input_tokens, output_tokens, cost_usd=cost_usd
        )

    def record_llm_summarization_call(
        self, input_tokens: int, output_tokens: int, cost_usd: Optional[float] = None
    ) -> Any:
        """Accumulate this episode's summary cost, then forward to the real recorder."""
        # Chunked summarization makes several calls per episode; each provider funnels through here,
        # so accumulating captures the full per-episode summary cost (the ProviderCallMetrics object
        # only carries token counts, never the priced cost — the block was None without it).
        if cost_usd:
            object.__setattr__(self, "summary_cost_usd", self.summary_cost_usd + float(cost_usd))
        return self._inner.record_llm_summarization_call(
            input_tokens, output_tokens, cost_usd=cost_usd
        )

    def record_llm_gi_call(
        self, input_tokens: int, output_tokens: int, cost_usd: Optional[float] = None
    ) -> Any:
        """Accumulate this episode's GI cost, then forward to the real recorder."""
        if cost_usd:
            object.__setattr__(self, "gi_cost_usd", self.gi_cost_usd + float(cost_usd))
        return self._inner.record_llm_gi_call(input_tokens, output_tokens, cost_usd=cost_usd)

    def record_llm_gi_evidence_stage_call(
        self, stage: str, input_tokens: int, output_tokens: int, cost_usd: Optional[float] = None
    ) -> Any:
        """Accumulate this episode's GI evidence-stage cost, then forward to the real recorder."""
        # Captured here because the inner impl routes its own record_llm_gi_call to ``inner`` (not
        # this probe), so a single provider call hits exactly one probe method — no double count.
        if cost_usd:
            object.__setattr__(self, "gi_cost_usd", self.gi_cost_usd + float(cost_usd))
        return self._inner.record_llm_gi_evidence_stage_call(
            stage, input_tokens, output_tokens, cost_usd=cost_usd
        )

    def record_llm_kg_call(
        self, input_tokens: int, output_tokens: int, cost_usd: Optional[float] = None
    ) -> Any:
        """Accumulate this episode's KG cost, then forward to the real recorder."""
        if cost_usd:
            object.__setattr__(self, "kg_cost_usd", self.kg_cost_usd + float(cost_usd))
        return self._inner.record_llm_kg_call(input_tokens, output_tokens, cost_usd=cost_usd)

    def __getattr__(self, name: str) -> Any:
        # Everything not overridden (counters, other recorders, attributes) forwards to the real
        # pipeline_metrics so run-level accounting is unchanged.
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        # Attribute writes (e.g. ``pm.gi_evidence_extract_quotes_calls += 1`` inside the builders)
        # must land on the real object, not this wrapper.
        setattr(object.__getattribute__(self, "_inner"), name, value)


def manifest_path(effective_output_dir: str, rel_transcript_path: str) -> str:
    """``<transcript-base>.manifest.json`` next to the transcript."""
    full = os.path.join(effective_output_dir, rel_transcript_path)
    base, _ = os.path.splitext(full)
    return base + ".manifest.json"


def git_ground_truth() -> Dict[str, Any]:
    """The exact-code backstop: short git SHA + dirty flag (ADR-132), via the run-manifest probe.

    The probe captures once per process, so every episode in a run records the commit that was
    on disk when the process started — not whatever HEAD drifted to by the time this particular
    manifest got written. See ``_get_git_info`` for why that distinction matters.
    """
    commit_sha, _branch, dirty = _get_git_info()
    return {"git_sha": (commit_sha[:7] if commit_sha else None), "git_dirty": bool(dirty)}


def pipeline_composition_version(stage_names: Iterable[str]) -> str:
    """Short deterministic hash of *which stages ran*, in canonical order — the stage-graph shape.

    Changes when a stage is added/removed/re-wired, which no single stage's ``method_version``
    captures. Independent of ``git_sha`` (which moves on every commit, including docs).
    """
    present = [s for s in CANONICAL_STAGE_ORDER if s in set(stage_names)]
    # Not a security hash — a short stable fingerprint of the stage-graph shape.
    digest = hashlib.sha1(",".join(present).encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return f"pc-{digest}"


def stage_block(
    *,
    ran: bool,
    method: Optional[str] = None,
    model: Optional[str] = None,
    method_version: Optional[str] = None,
    duration_s: Optional[float] = None,
    cost_usd: Optional[float] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    failover: Any = None,
    warnings: Optional[Sequence[str]] = None,
    error_class: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one stage's block in the common shape, dropping keys the stage did not set.

    ``ran`` is always present; every other key is included only when the owning stage supplies it,
    so absence is honest (nobody owns it) rather than a config-derived default.

    ``error_class`` marks a stage that was attempted and raised: the block then carries
    ``status: "failed"`` next to it. Without it a failed stage was visible only as a missing block.

    ``cost_usd`` is the exception and is ALWAYS present, because cost has three states and the
    other two are already spoken for: ``0.0`` means measured and free, a number means measured,
    and ``null`` means not measured. Dropping the key added a fourth, silent state that readers
    could only guess at — and it read as "free" to anyone summing the blocks. That is exactly how
    naming's cost went unnoticed on every episode of the acceptance run while the run-level
    counter kept climbing, and how ``cost_usd_total`` inherited the gap.
    """
    block: Dict[str, Any] = {"ran": bool(ran)}
    if method is not None:
        block["method"] = method
    if model is not None:
        block["model"] = model
    if method_version is not None:
        block["method_version"] = method_version
    if duration_s is not None:
        block["duration_s"] = round(float(duration_s), 3)
    block["cost_usd"] = None if cost_usd is None else round(float(cost_usd), 6)
    if metrics:
        block["metrics"] = {k: v for k, v in metrics.items() if v is not None}
    if failover is not None:
        block["failover"] = failover
    if warnings:
        block["warnings"] = list(warnings)
    if error_class:
        block["status"] = "failed"
        block["error_class"] = error_class
    return block


#: Transcription providers that run on hardware we own — no invoice, so a measured zero.
LOCAL_TRANSCRIPTION_PROVIDERS = frozenset(
    {"whisper", "local", "tailnet_dgx_whisper", "dgx", "moss", "faster_whisper"}
)
#: Diarization providers that run locally — same reasoning.
LOCAL_DIARIZATION_PROVIDERS = frozenset({"local", "pyannote", "tailnet_dgx", "dgx", "moss"})


def measured_or_unmeasured(
    measured: Optional[float], provider: Optional[str], local_providers: "frozenset[str]"
) -> Optional[float]:
    """Resolve a stage's ``cost_usd`` under one rule, applied identically everywhere.

    **``0.0`` means measured and free. ``None`` means nobody measured it.** They are different
    facts and the manifest must not blur them — a fabricated zero on an uninstrumented stage is
    how a cost roll-up silently under-reports, and a ``null`` on a stage that genuinely cost
    nothing reads as "we don't know" when we do.

    Before this, the same situation produced different answers: a locally-diarized episode
    recorded ``diarization.cost_usd: 0.0`` while ``naming.cost_usd`` was ``null``, though both
    ran locally and both were free. ADR-132 had specified ``None`` for local diarization; the
    code did the opposite. The rule below is the corrected intent — measured-and-free wins,
    because it carries information, and the ``null`` that remains then means something.
    """
    if measured is not None:
        return float(measured)
    if (provider or "").strip().lower() in local_providers:
        return 0.0
    return None


def _sum_cost(stages: Mapping[str, Any]) -> float:
    total = 0.0
    for blk in stages.values():
        if isinstance(blk, dict) and isinstance(blk.get("cost_usd"), (int, float)):
            total += float(blk["cost_usd"])
    return round(total, 6)


def _load(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _on_rows(episode_id: Optional[str]) -> bool:
    from podcast_scraper.db.settings import pipeline_is_configured

    return bool(episode_id) and pipeline_is_configured()


def run_dir_of(effective_output_dir: str) -> str:
    """The run directory's name, which keys the manifest's row beside the episode id."""
    return os.path.basename(os.path.normpath(effective_output_dir))


def read_stage(
    effective_output_dir: str,
    rel_transcript_path: str,
    stage: str,
    *,
    episode_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The manifest's current ``stages[stage]`` block, or ``None`` when there is no such block.

    For a stage that PATCHES its block: it starts from what is recorded and changes only what it
    measured, so a field it does not own survives instead of being rebuilt from a partial result.
    Read from the episode's row with a pipeline database and ``episode_id``, else the sidecar.
    """
    if _on_rows(episode_id):
        from podcast_scraper.db.operations_rows import manifest_of

        data = manifest_of(str(episode_id), run_dir_of(effective_output_dir))
    else:
        data = _load(manifest_path(effective_output_dir, rel_transcript_path))
    block = (data or {}).get("stages", {}).get(stage)
    return dict(block) if isinstance(block, dict) else None


def _init_manifest(
    episode_id: Optional[str], feed_id: Optional[str], run_id: Optional[str]
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "episode_id": episode_id,
        "feed_id": feed_id,
        "run_id": run_id,
        "generated_at": _utcnow(),
        "stages": {},
        "quality_flags": [],
        "cost_usd_total": 0.0,
    }
    manifest.update(git_ground_truth())
    return manifest


def update_stage(
    effective_output_dir: str,
    rel_transcript_path: str,
    stage: str,
    block: Mapping[str, Any],
    *,
    episode_id: Optional[str] = None,
    feed_id: Optional[str] = None,
    run_id: Optional[str] = None,
    quality_flags: Sequence[str] = (),
    drop_flags: Sequence[str] = (),
    run_key: Optional[str] = None,
) -> Optional[str]:
    """Read-modify-write the episode manifest: set ``stages[stage]``, merge flags, roll up cost.

    Called by the stage that produced ``block`` (stage ownership). Never raises into the pipeline —
    a manifest write failing must not lose the episode. Returns the path written, or ``None``.

    Flags are MERGED add-only, which is right for a stage that re-measures its own episode from
    scratch and wrong for one that REPAIRS a finding: a flag that was true before the repair would
    stay on the episode for good. ``drop_flags`` removes those, after ``quality_flags`` is merged.

    The stage's ``processing_stages`` row is written beside the file: ``run_key`` (the run's
    ``ingestion_runs`` key) and ``feed_id`` (the feed's URL, as every caller passes it) name its
    run; none leaves the row's ``run_id`` NULL.
    """
    if not rel_transcript_path or not stage:
        return None
    path = manifest_path(effective_output_dir, rel_transcript_path)
    if _on_rows(episode_id):
        merged = _merge_on_rows(
            str(episode_id),
            run_dir_of(effective_output_dir),
            stage,
            block,
            feed_id,
            run_id,
            quality_flags,
            drop_flags,
        )
        if merged is None:
            return None
        return _written(path, merged, stage, block, run_key, quality_flags, on_rows=True)
    from podcast_scraper.db.settings import pipeline_is_configured

    if pipeline_is_configured():
        logger.warning(
            "processing_manifest: %s has no episode id, so no row; the sidecar is written", path
        )
    data = _load(path) or _init_manifest(episode_id, feed_id, run_id)
    # git_sha is the exact-code backstop for the code that PRODUCED the manifest's current state
    # (ADR-132). On a reprocess/relabel the manifest file already exists, so _init_manifest is
    # skipped and the loaded git_sha is the ORIGINAL build's — which then rides into every
    # pipeline_stage event (o11y showed the ancestor sha, not the re-running commit). Refresh it to
    # the code writing NOW; per-stage code provenance is carried by each stage's method_version.
    data.update(git_ground_truth())
    # OVERWRITE identity when the caller supplies it (not backfill): a re-run over an existing
    # corpus must not inherit the PREVIOUS run's run_id from the stale manifest file (advisor #3).
    for key, val in (("episode_id", episode_id), ("feed_id", feed_id), ("run_id", run_id)):
        if val:
            data[key] = val
    stages = data.setdefault("stages", {})
    stages[stage] = dict(block)
    if quality_flags:
        existing = data.setdefault("quality_flags", [])
        for flag in quality_flags:
            if flag and flag not in existing:
                if flag not in QUALITY_FLAGS:
                    logger.debug("processing_manifest: out-of-vocab quality flag %r", flag)
                existing.append(flag)
    if drop_flags:
        data["quality_flags"] = [f for f in data.get("quality_flags", []) if f not in drop_flags]
    data["cost_usd_total"] = _sum_cost(stages)
    data["pipeline_composition_version"] = pipeline_composition_version(stages.keys())
    data["updated_at"] = _utcnow()
    return _written(path, data, stage, block, run_key, quality_flags)


def _merge_on_rows(
    episode_id: str,
    run_dir: str,
    stage: str,
    block: Mapping[str, Any],
    feed_id: Optional[str],
    run_id: Optional[str],
    quality_flags: Sequence[str],
    drop_flags: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Merge ``block`` into the episode's row and return the whole manifest (``update_stage``'s
    rules: identity overwritten when supplied, git provenance refreshed, flags merged then
    dropped, cost and composition recomputed)."""
    from podcast_scraper.db.operations_rows import merge_manifest_stage

    def roll_up(doc: Dict[str, Any]) -> Dict[str, Any]:
        flags = list(doc.get("quality_flags") or [])
        for flag in quality_flags or ():
            if flag and flag not in flags:
                if flag not in QUALITY_FLAGS:
                    logger.debug("processing_manifest: out-of-vocab quality flag %r", flag)
                flags.append(flag)
        if drop_flags:
            flags = [f for f in flags if f not in drop_flags]
        stages = doc.get("stages") or {}
        return {
            "quality_flags": flags,
            "cost_usd_total": _sum_cost(stages),
            "pipeline_composition_version": pipeline_composition_version(stages.keys()),
        }

    return merge_manifest_stage(
        episode_id,
        run_dir,
        stage,
        block,
        identity={"feed_id": feed_id, "run_id": run_id, **git_ground_truth()},
        roll_up=roll_up,
        schema_version=MANIFEST_SCHEMA_VERSION,
    )


def _written(
    path: str,
    data: Dict[str, Any],
    stage: str,
    block: Mapping[str, Any],
    run_key: Optional[str],
    quality_flags: Sequence[str],
    *,
    on_rows: bool = False,
) -> Optional[str]:
    """Write the sidecar from ``data``, then the stage's ``processing_stages`` row and event. On
    rows the manifest is already stored, so a sidecar that cannot be written stops nothing."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False, sort_keys=False)
        logger.debug("processing_manifest: wrote %s (stage=%s)", path, stage)
    except OSError as exc:
        logger.warning("processing_manifest: could not write %s: %s", path, exc)
        if not on_rows:
            return None
    from podcast_scraper.db.operations_rows import record_stage

    record_stage(
        data.get("episode_id"),
        stage,
        block,
        run_key=run_key,
        rss_url=data.get("feed_id"),
        git_sha=data.get("git_sha"),
    )
    _emit_stage_event(stage, dict(block), data, list(quality_flags or ()))
    return path


def _emit_stage_event(
    stage: str, block: Dict[str, Any], data: Mapping[str, Any], flags: Sequence[str]
) -> None:
    """Emit one canonical ``pipeline_stage`` observability event per stage write (RFC-109 §4).

    The manifest is a per-episode FILE; this is its backend sink. Each stage write emits a
    ``pipeline_stage`` event through the vendor-neutral ``emit_event`` (``sink="log"`` → stdout →
    Alloy → VictoriaLogs), correlated by ``episode_id``/``run_id`` so the per-episode quality + cost
    signal is queryable in Grafana alongside logs/traces/cost — not a dead sidecar. Best-effort:
    ``emit_event`` never raises, and this whole call is additionally guarded.
    """
    try:
        from ..obs.events import emit_event
        from ..utils import otel_init

        status = block.get("status") or ("ok" if block.get("ran") else "skipped")
        with otel_init.stage_span(
            stage,
            episode_id=data.get("episode_id"),
            feed_id=data.get("feed_id"),
            run_id=data.get("run_id"),
            duration_s=block.get("duration_s"),
            status=status,
            error_class=block.get("error_class"),
        ):
            _emit_stage_event_inner(emit_event, stage, block, data, flags, status)
    except Exception:  # noqa: BLE001 — telemetry must never break the manifest write
        logger.debug("processing_manifest: pipeline_stage emit failed", exc_info=True)


def _emit_stage_event_inner(
    emit_event: Any,
    stage: str,
    block: Dict[str, Any],
    data: Mapping[str, Any],
    flags: Sequence[str],
    status: str,
) -> None:
    """The ``emit_event`` call of :func:`_emit_stage_event`, run inside the stage's span."""
    emit_event(
        "pipeline_stage",
        stage=stage,
        episode_id=data.get("episode_id"),
        feed_id=data.get("feed_id"),
        run_id=data.get("run_id"),
        git_sha=data.get("git_sha"),
        # NB: pipeline_composition_version is deliberately NOT emitted per-stage — it is
        # recomputed on every RMW, so it would ship a different (partial) value on each of an
        # episode's stage events and poison any GROUP BY (advisor #7). File-only.
        ran=block.get("ran"),
        status=status,
        error_class=block.get("error_class"),
        method=block.get("method"),
        model=block.get("model"),
        method_version=block.get("method_version"),
        duration_s=block.get("duration_s"),
        cost_usd=block.get("cost_usd"),
        metrics=block.get("metrics") or None,
        quality_flags=list(flags) or None,
    )
