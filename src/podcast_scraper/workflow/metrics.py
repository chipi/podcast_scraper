"""Simple in-memory metrics collector for pipeline performance tracking."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

logger = logging.getLogger(__name__)


def _emit_episode_failed(episode_id: str, stage: Optional[str], error_type: Optional[str]) -> None:
    """Emit ``pipeline_episode.failed`` once, when an episode's status first turns ``failed``."""
    try:
        from ..obs.events import emit_event

        emit_event(
            "pipeline_episode.failed",
            episode_id=episode_id,
            stage=stage,
            error_class=error_type,
        )
    except Exception:  # noqa: BLE001 — telemetry must never break the pipeline
        logger.debug("pipeline_episode.failed emit failed", exc_info=True)


# ---- Interval helpers (#1180 parallelism overlap math) --------------------


def _merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Return a sorted, non-overlapping union of ``[start, end]`` intervals.

    Runs O(n log n). Preserves the input's units — used with monotonic-clock
    seconds. Empty input → empty list. Assumes ``start <= end``; callers
    (``record_*_thread_active``) enforce that at insert time.
    """
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda ab: ab[0])
    merged: List[Tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _intervals_intersection_total(
    a: List[Tuple[float, float]], b: List[Tuple[float, float]]
) -> float:
    """Total length of the intersection between two sets of intervals.

    Both inputs must already be sorted + merged (from ``_merge_intervals``).
    Linear time via two-pointer sweep.
    """
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


@dataclass
class EpisodeStatus:
    """Status tracking for a single episode."""

    episode_id: str
    episode_number: int
    status: Literal["ok", "failed", "skipped"]
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    stage: Optional[str] = (
        None  # Stage where error occurred (download, transcribe, summarize, etc.)
    )
    retry_count: int = 0


@dataclass
class EpisodeMetrics:
    """Per-episode metrics for provider comparison."""

    episode_id: str
    episode_number: int
    audio_sec: Optional[float] = None  # Audio duration in seconds
    transcribe_sec: Optional[float] = None  # Transcription time in seconds
    summary_sec: Optional[float] = None  # Summarization time in seconds
    gi_sec: Optional[float] = None  # GIL artifact generation time in seconds
    kg_sec: Optional[float] = None  # KG artifact generation time in seconds
    retries: int = 0  # Number of retries (transcription + summarization)
    rate_limit_sleep_sec: float = 0.0  # Time spent sleeping due to rate limits
    prompt_tokens: Optional[int] = None  # Input tokens (transcription + summarization)
    completion_tokens: Optional[int] = None  # Output tokens (transcription + summarization)
    estimated_cost: Optional[float] = None  # Estimated cost in USD


@dataclass
class Metrics:
    """In-memory metrics collector for pipeline execution.

    Tracks performance metrics per run and per stage to enable
    performance analysis and bottleneck identification.
    """

    # Per-run metrics
    run_duration_seconds: float = 0.0
    episodes_scraped_total: int = 0
    episodes_skipped_total: int = 0
    errors_total: int = 0
    # Episodes whose metadata generation blew the summarization deadline but still COMPLETED.
    # Counted separately from errors_total on purpose: these episodes succeeded, and folding
    # them into the error count is what made two fully-processed feeds read as failures.
    summarization_deadline_overruns: int = 0
    bytes_downloaded_total: int = 0

    # Processing statistics
    transcripts_downloaded: int = 0  # Direct transcript downloads
    transcripts_transcribed: int = 0  # Transcripts saved (from cache OR actual transcription)
    # Note: This counts transcripts saved regardless of source (cache hit or actual transcription).
    # When transcript cache is used, transcripts_transcribed will be > 0 but transcribe_count
    # and avg_transcribe_seconds will be 0 (no actual transcription work performed).
    episodes_summarized: int = 0  # Episodes with summaries generated
    metadata_files_generated: int = 0  # Metadata files created
    gi_artifacts_generated: int = 0  # GIL artifacts (gi.json) written
    gi_failures: int = 0  # GIL artifact generation failures (non-fatal)
    # GI counters. These MUST be declared here AND named in ``finish``'s dict literal: the
    # export is an explicit literal, not ``asdict``, so a counter that only exists via
    # ``setattr`` is silently dropped on the way to metrics.json. Every counter below shipped
    # that way — bumped at the call site, present in no artifact. The 2026-08-31 batch is the
    # cost: the value-gate rejection rate had to be reconstructed by grepping WARNING lines
    # because ``gi_value_gate_unsupported`` had been incrementing a stray attribute the whole
    # time. ``tests/unit/workflow/test_bumped_metrics_are_exported.py`` now fails the build.
    gi_insight_overgeneration_events: int = 0  # calls returning more insights than the ceiling
    gi_insight_overgenerated_total: int = 0  # Σ insights discarded above the ceiling
    gi_insight_overgeneration_severe_events: int = 0  # calls returning >=5x the ceiling
    # Truncation recovery. The failed counter is the one that costs data: nothing was
    # recoverable, so the episode loses its entire insight set.
    gi_insight_salvage_events: int = 0
    gi_insight_salvage_lines_recovered: int = 0
    gi_insight_salvage_failed_events: int = 0
    # #193b: of the cut replies, those whose reply was a decoding loop (a 12-gram repeated >= 50
    # times), not a list that ran long. Bumped in Common's generate_insights.
    gi_insight_salvage_loop_events: int = 0
    # Chunked extraction.
    gi_insight_chunks: int = 0  # Σ chunks the transcript was split into
    gi_insights_deduped: int = 0  # Σ insights dropped as near-duplicates across chunks
    # Value gate. ``self_grade`` is the one to watch on single-model
    # profiles: rater and summariser are the same model, so it grades its own output.
    gi_value_gate_calls: int = 0
    gi_insights_dropped_by_value_gate: int = 0
    gi_value_gate_self_grade: int = 0
    gi_value_gate_unsupported: int = 0
    gi_value_gate_failures: int = 0
    gi_value_gate_rejected_all: int = 0  # the gate rejected EVERY insight — usually a gate bug
    gi_value_gate_rater_build_failures: int = 0
    # Text of the insights the gate REMOVED (#1895 F2). gi.json keeps only survivors, so this
    # is the only record of the pre-gate set — and without it no rater comparison is possible
    # on a finished episode. list[dict], not a count: two raters can drop the same NUMBER
    # while disagreeing about WHICH, and that disagreement is the question.
    gi_value_gate_dropped_insights: List[Dict[str, Any]] = field(default_factory=list)
    # NOTE: the four ``gi_evidence_*_bundled_{calls,fallbacks}`` counters are declared further
    # down with the rest of the #698 bundled-mode block. They were already FIELDS; what they
    # lacked was a line in ``finish``, which is why they never reached metrics.json. Redeclaring
    # them here (as a first pass at this fix did) is a silent dataclass field override that only
    # mypy catches — flake8 and the tests both pass with a duplicate.
    # Artifacts shipped WITHOUT quotes because the evidence stack failed.
    gi_artifact_degraded_count: int = 0
    # Episodes whose extraction returned nothing at all. This one was guarded by
    # ``hasattr(pipeline_metrics, "gi_empty_extraction_count")`` against a field that did not
    # exist, so the count of "this episode got zero insights" was never once incremented.
    gi_empty_extraction_count: int = 0
    # A summary the repair path rescued and shipped (workflow/metadata_generation.py).
    llm_summary_repair_shipped: int = 0
    # Did the inline enrich-edges pass succeed? Its docstring calls this "Surfaced, not
    # fire-and-forget"; it was a bool on a stray attribute that reached no artifact.
    edges_enriched: bool = False
    # A run that selected episodes but produced no processing jobs: exits 0 having done nothing.
    selected_episodes_produced_no_jobs: int = 0
    # Diarization run-level rollups (o11y P1: previously only in the per-episode manifest, invisible
    # in metrics.json / run.jsonl). Cost is 0 for local diarizers, real USD for cloud (Deepgram).
    diarization_episodes: int = 0  # episodes that produced a diarization result
    diarization_speakers_total: int = 0  # Σ detected speakers across episodes
    diarization_speech_seconds_total: float = 0.0  # Σ diarized speech seconds
    diarization_cost_usd: float = 0.0  # Σ diarization cost (cloud diarizers)
    kg_artifacts_generated: int = 0  # KG artifacts (kg.json) written
    kg_failures: int = 0  # KG artifact generation failures (non-fatal)
    kg_provider_extractions: int = 0  # KG artifacts that used LLM extraction successfully
    # KG aggregate stats (per-artifact rollups; Issue KG parity with GIL metrics)
    kg_topic_nodes_total: int = 0  # Sum of Topic nodes across kg.json written this run
    kg_entity_nodes_total: int = 0  # Sum of Entity nodes across kg.json
    kg_episode_nodes_total: int = 0  # Sum of Episode nodes (typically == kg_artifacts_generated)
    kg_extractions_no_llm: int = (
        0  # Artifacts extracted without an LLM (metadata_only / topic_labels)
    )
    kg_extractions_provider: int = 0  # model_version startswith provider:
    gi_evidence_stack_completed: int = 0  # GIL artifacts that completed evidence QA+NLI path
    gi_evidence_extract_quotes_calls: int = 0  # extract_quotes calls on provider path
    # Candidates that passed QA threshold and were sent to NLI (may exceed completed NLI calls).
    gi_evidence_nli_candidates_queued: int = 0
    # score_entailment invocations that returned without raising (includes low scores).
    gi_evidence_score_entailment_calls: int = 0
    gi_episodes_zero_grounded_when_required: int = 0  # gi_require_grounding but 0 quotes
    gi_grounding_degraded: bool = False  # True if any episode had zero grounded quotes (above)
    gi_ad_quotes_refused: int = 0  # quote spans GI refused as advertisements (Common item 25)
    # Episodes whose transcript is structurally malformed for evidence extraction — a large
    # transcript on <=2 lines (an un-diarized single-line blob). Grounding silently collapses to
    # zero quotes on these, so surface the CAUSE loudly rather than only the symptom (#1182).
    gi_malformed_transcript_episodes: int = 0
    # GIL success metrics: accumulated across artifacts this run
    gi_insights_total: int = 0  # Total Insight nodes across all artifacts
    gi_quotes_total: int = 0  # Total Quote nodes across all artifacts
    gi_insights_grounded: int = 0  # Insights with ≥1 SUPPORTED_BY edge
    gi_artifacts_with_insights_and_quotes: int = 0  # Artifacts with ≥1 insight and ≥1 quote
    gi_quotes_verbatim: int = 0  # Quotes whose text matches transcript[char_start:char_end]
    gi_quotes_checked: int = 0  # Quotes checked for verbatim (had transcript)

    # Per-stage metrics
    time_scraping: float = 0.0
    time_parsing: float = 0.0
    time_normalizing: float = 0.0
    io_and_waiting_thread_sum_seconds: float = (
        0.0  # Sum of IO/waiting time across all threads (aggregate waiting time).
        # This is the sum of all sub-buckets and can exceed run_duration_seconds
        # because it represents total thread-time, not wall-clock time (Issue #391).
        # For wall-clock time, see io_and_waiting_wall_seconds.
    )
    io_and_waiting_wall_seconds: float = (
        0.0  # Wall-clock time spent in IO/waiting stages (measured by wall-clock spans).
        # This represents actual elapsed time, not sum across threads (Issue #391).
    )
    # Sub-buckets for io_and_waiting (Issue #387)
    time_download_wait_seconds: float = 0.0  # Time waiting for downloads to complete
    time_transcription_wait_seconds: float = 0.0  # Time waiting for transcription jobs
    time_summarization_wait_seconds: float = 0.0  # Time waiting for summarization
    time_thread_sync_seconds: float = 0.0  # Time spent in thread synchronization (join() calls)
    time_queue_wait_seconds: float = 0.0  # Time waiting in queues
    time_writing_storage: float = (
        0.0  # Actual file write time only (open/write/flush) - should be tiny
    )

    # Parallelism / overlap observability (#1180). These let us tell — without
    # a profiler — whether the two-thread audio↔LLM handoff (`orchestration.py`
    # TranscriptionProcessor + ProcessingProcessor) is actually overlapping
    # audio and LLM work, or silently serializing. See
    # docs/guides/PIPELINE_AND_WORKFLOW.md → "Parallelism observability".
    #
    # Intervals are appended live from the transcription/processing thread
    # entry+exit points; `_compute_overlap_ratio` merges + intersects at
    # snapshot time. Both lists carry (start, end) monotonic-clock timestamps
    # relative to the process; overlap math treats them as opaque numbers.
    transcription_thread_intervals: List[Tuple[float, float]] = field(default_factory=list)
    processing_thread_intervals: List[Tuple[float, float]] = field(default_factory=list)

    # Populated once at end-of-run via `finalize_parallelism_snapshot`; visible
    # in the run summary JSON export (``.pipeline_status.json`` is a separate
    # per-stage progress tracker and does not carry these fields). Kept as raw
    # fields so a partial pipeline (crash between record and finalize) still
    # exports the intervals for post-mortem analysis.
    processing_overlap_ratio: Optional[float] = None
    processing_thread_busy_ratio: Optional[float] = None
    processing_thread_queue_idle_seconds: float = 0.0

    # Inline vs safety-net (#1180). Every episode is expected to be processed
    # by the inline ProcessingProcessor while transcription is still going. If
    # the tail `parallel_episode_summarization` picks any up, that's the
    # inline path silently skipping episodes — surface it so we can debug.
    inline_processed_episodes_count: int = 0
    safety_net_processed_episodes_count: int = 0

    # Per-episode handoff latency: how long from transcript-saved to
    # processing-job-picked-up. Small p95 = healthy handoff; large = queue
    # backpressure or thread stall. Values in seconds, one per episode.
    handoff_latency_seconds_per_episode: List[float] = field(default_factory=list)

    # Per-episode operation timing (key = episode.idx, 1-based; safe under parallel workers)
    download_media_time_by_episode: Dict[int, float] = field(default_factory=dict)
    download_media_attempts: int = 0  # Total media download attempts (including reused/cached)
    # App-level episode download retries (after urllib3 retries; see Config episode_retry_*)
    episode_download_retries: int = 0
    episode_download_retry_sleep_seconds: float = 0.0
    _episode_download_retry_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    # Cold-archive uploads that failed after every attempt (batch 4 item 216).
    audio_archive_upload_failures: int = 0
    transcribe_time_by_episode: Dict[int, float] = field(
        default_factory=dict
    )  # Actual transcription only; omitted when transcript cache hit (no API transcribe)
    extract_names_time_by_episode: Dict[int, float] = field(default_factory=dict)
    summarize_time_by_episode: Dict[int, float] = field(default_factory=dict)
    cleaning_time_by_episode: Dict[int, float] = field(default_factory=dict)
    # Per-episode speaker-detection (naming) COST. ``llm_speaker_detection_cost_usd`` above is a
    # run-level accumulator shared by parallel episodes, so a before/after delta on it is racy and
    # cannot be attributed to one episode. The manifest needs the per-episode figure, and had no
    # source for it: naming.cost_usd was absent on every episode of the acceptance run while the
    # run-level counter was accruing. Absent from this dict means UNMEASURED (detection never ran);
    # 0.0 means measured and genuinely free (the deterministic detector made no LLM call).
    speaker_detection_cost_usd_by_episode: Dict[int, float] = field(default_factory=dict)
    # Per-episode stage OUTCOMES (#1647). The ``*_time_by_episode`` dicts above record
    # duration and nothing else, so a stage that was skipped, a stage that failed and was
    # swallowed, and a stage that was never configured all collapse to the same absence —
    # which is how #1646 stayed invisible across 72% of the corpus. An outcome is recorded
    # unconditionally, including for the paths that record no duration.
    # Shape: {episode_idx: {stage_name: {"outcome", "reason", "detail", "duration_seconds"}}}
    stage_outcomes_by_episode: Dict[int, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    _stage_outcome_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    gi_times: List[float] = field(default_factory=list)  # GIL artifact generation times per episode
    kg_times: List[float] = field(default_factory=list)  # KG artifact generation times per episode
    # Wall time for maybe_index_corpus; 0 if skipped or disabled
    vector_index_seconds: float = 0.0
    # Topic clustering artifact stats (post-index finalize step)
    topic_clusters_built: bool = False
    topic_cluster_count: int = 0
    topic_cluster_topic_count: int = 0
    topic_cluster_singletons: int = 0
    topic_cluster_seconds: float = 0.0
    # RFC-118 corpus-delta backbone: what this run's finalize saw as changed/removed
    # vs the persisted fingerprint manifest. -1 = delta not computed (backbone failed
    # or vector_search disabled), distinguishable from a real 0.
    corpus_delta_changed: int = -1
    corpus_delta_removed: int = -1
    corpus_delta_total: int = -1
    corpus_delta_seconds: float = 0.0
    # True when the clusters build was skipped outright on an empty delta (artifact
    # current); topic_cluster_* counts then reflect the reused artifact.
    topic_clusters_skipped_delta_empty: bool = False
    interim_index_checkpoint_attempts: int = 0
    interim_index_checkpoint_success: int = 0
    interim_index_checkpoint_failures: int = 0
    interim_index_checkpoint_seconds_total: float = 0.0
    interim_topic_cluster_checkpoint_attempts: int = 0
    interim_topic_cluster_checkpoint_success: int = 0
    interim_topic_cluster_checkpoint_failures: int = 0
    interim_topic_cluster_checkpoint_seconds_total: float = 0.0

    # LLM API call tracking (for cost estimation)
    llm_transcription_calls: int = 0  # Number of transcription API calls
    llm_transcription_audio_minutes: float = 0.0  # Total audio minutes transcribed
    llm_transcription_cost_usd: float = 0.0  # Accumulated transcription cost (Finding 17)
    llm_speaker_detection_calls: int = 0  # Number of speaker detection API calls
    llm_speaker_detection_input_tokens: int = 0  # Total input tokens for speaker detection
    llm_speaker_detection_output_tokens: int = 0  # Total output tokens for speaker detection
    llm_speaker_detection_cost_usd: float = 0.0  # Accumulated speaker-detection cost
    llm_summarization_calls: int = 0  # Number of summarization API calls
    llm_summarization_input_tokens: int = 0  # Total input tokens for summarization
    llm_summarization_output_tokens: int = 0  # Total output tokens for summarization
    llm_summarization_cost_usd: float = 0.0  # Accumulated summarization cost (Finding 20)
    # Translation (RFC-124). A run translates MANY units per episode, unlike every other LLM
    # operation here which is one-or-few calls per episode — so `calls` is the useful denominator
    # for "average tokens per unit", and a run where calls >> episodes is normal, not a bug.
    llm_translation_calls: int = 0
    llm_translation_input_tokens: int = 0
    llm_translation_output_tokens: int = 0
    llm_translation_cost_usd: float = 0.0  # Local GPU: measured zeros, not unmeasured Nones
    # Transcript semantic cleaning (LLM path; pattern-only runs do not increment these)
    llm_cleaning_calls: int = 0
    llm_cleaning_input_tokens: int = 0
    llm_cleaning_output_tokens: int = 0
    llm_cleaning_cost_usd: float = 0.0  # Accumulated semantic-cleaning cost
    # Grounded insights layer: generate_insights + extract_quotes + score_entailment (LLM path)
    llm_gi_calls: int = 0
    llm_gi_input_tokens: int = 0
    llm_gi_output_tokens: int = 0
    llm_gi_cost_usd: float = 0.0  # Accumulated GIL cost (insights + evidence stack)
    llm_gi_evidence_retries: int = 0  # Retries across GIL evidence LLM calls (extract_quotes / NLI)
    llm_gi_evidence_rate_limit_sleep_sec: float = 0.0  # Rate-limit sleep on those calls
    # GIL evidence-stack substage breakdown (#698 Phase 1: cost observability prerequisite for
    # bundling experiment). The sum of these substage buckets equals the evidence-stack share
    # of ``llm_gi_cost_usd``; ``insights`` generation is the remainder. Substage buckets are
    # only populated by providers that pass ``stage=`` to ``apply_gil_evidence_llm_call_metrics``
    # (Gemini in V1; others still aggregate into ``llm_gi_*`` only).
    llm_gi_extract_quotes_calls: int = 0
    llm_gi_extract_quotes_input_tokens: int = 0
    llm_gi_extract_quotes_output_tokens: int = 0
    llm_gi_extract_quotes_cost_usd: float = 0.0
    llm_gi_score_entailment_calls: int = 0
    llm_gi_score_entailment_input_tokens: int = 0
    llm_gi_score_entailment_output_tokens: int = 0
    llm_gi_score_entailment_cost_usd: float = 0.0
    # Bundled-mode counters (#698 Layer A: extract_quotes_bundled). When the
    # bundled call succeeds, ``llm_gi_extract_quotes_calls`` increments by 1 (one
    # bundled call covers all N insights) instead of N. ``bundled_calls`` and
    # ``bundled_fallbacks`` track adoption rate vs. the staged path so the
    # autoresearch matrix can attribute savings.
    gi_evidence_extract_quotes_bundled_calls: int = 0
    gi_evidence_extract_quotes_bundled_fallbacks: int = 0
    # Bundled-mode counters (#698 Layer B: score_entailment_bundled). The bundled
    # call internally chunks pairs at ``gil_evidence_nli_chunk_size``; each chunk
    # increments ``llm_gi_score_entailment_calls`` once instead of N times. The
    # ``..._pairs_total`` counter is the headline savings number — denominator
    # for "calls per pair" reduction in the autoresearch report.
    gi_evidence_score_entailment_bundled_calls: int = 0
    gi_evidence_score_entailment_bundled_fallbacks: int = 0
    gi_evidence_score_entailment_bundled_pairs_total: int = 0
    # Knowledge graph: extract_kg_graph (LLM provider path)
    llm_kg_calls: int = 0
    llm_kg_input_tokens: int = 0
    llm_kg_output_tokens: int = 0
    llm_kg_cost_usd: float = 0.0  # Accumulated KG extraction cost
    # Single-call clean + summary + bullets (Issue #477 bundled pipeline experiment)
    llm_bundled_clean_summary_calls: int = 0
    llm_bundled_clean_summary_input_tokens: int = 0
    llm_bundled_clean_summary_output_tokens: int = 0
    llm_bundled_clean_summary_cost_usd: float = 0.0  # Accumulated bundle-mode cost
    llm_bundled_fallback_to_staged_count: int = 0
    # #912 Path D — per-run JSON-parse failure counter for the bundled clean+summary
    # pipeline. Surfaced in metrics_report.md so future autoresearch sweeps can't
    # silently crown a flaky bundled candidate (#912 was originally hidden because
    # the eval framework retried failures internally without counting them). Total
    # is the sum across all failure kinds; the per-kind breakdown helps diagnose
    # whether failures are JSON-shape (parse) vs schema (missing fields).
    llm_bundled_parse_failures_total: int = 0
    llm_bundled_parse_failures_by_kind: Dict[str, int] = field(default_factory=dict)
    # RFC-089 (not in this repository) #5: summarization provider-swap fallback (DGX → Gemini).
    # Per-run signal: True/non-empty if the run had to fall back at least once.
    llm_summary_fallback_active_count: int = 0
    llm_summary_fallback_provider: Optional[str] = None
    # #988: per-stage retry-reason attribution. Stage → reason → count.
    # Stages are the canonical pipeline stages (summarization, gi, kg, cleaning,
    # speaker_detection, transcription). Reasons come from
    # ``provider_metrics.get_retry_reason`` (e.g. ``"503"``, ``"429"``,
    # ``"connection_reset"``). Lets the reliability eval slice 503 rates per
    # stage instead of conflating all cloud-LLM retries into a single bucket.
    # Populated by ``retry_with_metrics`` when callers pass both
    # ``pipeline_metrics`` and ``retry_context["stage"]`` — providers that
    # haven't been wired yet remain absent from the table rather than being
    # mis-attributed.
    llm_retry_reasons: Dict[str, Dict[str, int]] = field(default_factory=dict)
    _retry_reasons_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    # #652 Part C — deterministic post-extraction filter counters.
    ads_filtered_count: int = 0
    dialogue_insights_dropped_count: int = 0
    topics_normalized_count: int = 0
    entity_kinds_repaired_count: int = 0
    # #663 + #656 Stage D — pre-extraction transcript ad-excision (``gi.ad_regions``).
    # Run-level counters aggregating ``AdRegionMetadata.chars_removed`` across
    # every episode where the pump actually cut. Surfaced via
    # ``metrics.json`` for the per-episode ad-excision diagnostic.
    ad_chars_excised_preroll: int = 0
    ad_chars_excised_postroll: int = 0
    ad_episodes_with_excision_count: int = 0
    # #1981 — a supervision loop hit its wall-clock bound and abandoned work. The job still
    # reports `succeeded`, so without these a truncated run is INDISTINGUISHABLE from a finished
    # one: the Dwarkesh top-up returned success having transcribed 26 of 30 episodes, and the
    # shortfall was misread as the feed simply having fewer unprocessed episodes.
    pipeline_truncation_events: int = 0
    pipeline_abandoned_in_flight: int = 0
    pipeline_truncation_reasons: List[str] = field(default_factory=list)
    # #1982 — the LLM cleaning stage returned a fragment and was rejected in favour of the
    # pattern-cleaned text. Counts the episodes where semantic cleaning silently did nothing.
    llm_cleaning_rejected_events: int = 0
    llm_cleaning_rejected_chars_lost: int = 0
    # #1970 — quote extraction's reply was cut off mid-JSON (finish_reason == "length"), so the
    # bundled call yielded nothing and its insights risk shipping ungrounded. Measured 2026-09-05:
    # 26 of 33 parse failures were "Unterminated string", and ZERO were APIConnectionError — so
    # the invariant's "grounder disconnected OR transient connection failure" was a false
    # dichotomy. The real dominant cause is the output budget.
    gi_quote_extraction_truncated_events: int = 0
    # #193e: of those, the cuts that were a decoding loop (salvaged, not bisected) rather than a
    # budget overrun. Bumped in Common's extract_quotes_bundled.
    gi_quote_extraction_loop_events: int = 0
    # Bumped by an extension's GI stage: a quote bundle split in two (each half is another full
    # call, and a split logs nothing), and a quote or entailment bundle reply that is not JSON.
    gi_evidence_extract_quotes_bundled_bisects: int = 0
    gi_quote_bundle_json_invalid: int = 0
    gi_entailment_bundle_json_invalid: int = 0
    # Bumped by the caller holding the run's metrics, from what the reply's read returned: a quote
    # or entailment bundle recovered from text after its document; a reply whose stray backslashes
    # were read as text (one per reply); a structured re-roll, another paid call.
    gi_quote_bundle_salvaged: int = 0
    gi_entailment_bundle_salvaged: int = 0
    llm_reply_backslashes_read: int = 0
    llm_structured_rerolls: int = 0

    # Audio preprocessing metrics
    preprocessing_times: List[float] = field(
        default_factory=list
    )  # Preprocessing times per episode (actual processing time, not wall time)
    preprocessing_wall_times: List[float] = field(
        default_factory=list
    )  # Wall time for preprocessing per episode (includes cache checks, even for hits)
    preprocessing_cache_hit_times: List[float] = field(
        default_factory=list
    )  # Time spent on cache hits per episode
    preprocessing_cache_miss_times: List[float] = field(
        default_factory=list
    )  # Time spent on cache misses (actual preprocessing) per episode
    preprocessing_cache_hit_flags: List[bool] = field(
        default_factory=list
    )  # Boolean flag per episode indicating cache hit (True) or miss (False)
    preprocessing_original_sizes: List[int] = field(
        default_factory=list
    )  # Original audio file sizes in bytes
    preprocessing_preprocessed_sizes: List[int] = field(
        default_factory=list
    )  # Preprocessed audio file sizes in bytes
    preprocessing_saved_bytes: List[int] = field(
        default_factory=list
    )  # Bytes saved per episode (original - preprocessed)
    preprocessing_audio_metadata: List[Dict[str, Any]] = field(
        default_factory=list
    )  # Audio metadata per episode (bitrate, sample_rate, codec, channels)
    preprocessing_attempts: int = 0  # Total preprocessing attempts (cache hits + misses)
    preprocessing_cache_hits: int = 0  # Number of cache hits
    preprocessing_cache_misses: int = 0  # Number of cache misses

    # Per-episode status tracking (Issue #379)
    episode_statuses: List[EpisodeStatus] = field(default_factory=list)
    #: Metadata path -> (episode id, RSS guid) of each episode whose strict corpus sync was deferred
    #: to the end-of-run retry: ok and completed in the work list if it lands, failed if it is kept
    #: for a later run (CUT-L1).
    corpus_sync_deferred: Dict[str, Tuple[str, Optional[str]]] = field(default_factory=dict)
    _episode_statuses_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )  # Thread-safe access to episode_statuses

    # Per-episode metrics for provider comparison
    episode_metrics: List[EpisodeMetrics] = field(default_factory=list)
    _episode_metrics_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )  # Thread-safe access to episode_metrics
    _diarization_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )  # Thread-safe diarization rollups (parallel transcription consumers)

    # Device usage tracking per stage (Issue #387)
    transcription_device: Optional[str] = None  # Device used for transcription stage
    summarization_device: Optional[str] = None  # Device used for summarization stage

    _start_time: float = field(default_factory=time.time, init=False)

    @property
    def gi_evidence_path_provider(self) -> int:
        """Deprecated alias for :attr:`gi_evidence_stack_completed` (export/UI compat)."""
        return self.gi_evidence_stack_completed

    @gi_evidence_path_provider.setter
    def gi_evidence_path_provider(self, value: int) -> None:
        self.gi_evidence_stack_completed = value

    def record_stage(self, stage: str, duration: float) -> None:
        """Record time spent in a stage.

        Args:
            stage: Stage name ("scraping", "parsing", "normalizing", "writing_storage")
            duration: Duration in seconds
        """
        if stage == "scraping":
            self.time_scraping += duration
        elif stage == "parsing":
            self.time_parsing += duration
        elif stage == "normalizing":
            self.time_normalizing += duration
        elif stage == "io_and_waiting":
            self.io_and_waiting_thread_sum_seconds += duration
        elif stage == "writing_storage":
            # Actual file write time only (should be tiny)
            self.time_writing_storage += duration

    def record_download_wait_time(self, duration: float) -> None:
        """Record time waiting for downloads to complete (Issue #387).

        Args:
            duration: Duration in seconds
        """
        self.time_download_wait_seconds += duration
        # Also add to io_and_waiting_thread_sum for backward compatibility
        self.io_and_waiting_thread_sum_seconds += duration

    def record_transcription_wait_time(self, duration: float) -> None:
        """Record time waiting for transcription jobs (Issue #387).

        Args:
            duration: Duration in seconds
        """
        self.time_transcription_wait_seconds += duration
        # Also add to io_and_waiting_thread_sum for backward compatibility
        self.io_and_waiting_thread_sum_seconds += duration

    def record_summarization_wait_time(self, duration: float) -> None:
        """Record time waiting for summarization (Issue #387).

        Args:
            duration: Duration in seconds
        """
        self.time_summarization_wait_seconds += duration
        # Also add to io_and_waiting_thread_sum for backward compatibility
        self.io_and_waiting_thread_sum_seconds += duration

    def record_thread_sync_time(self, duration: float) -> None:
        """Record time spent in thread synchronization (join() calls) (Issue #387).

        Args:
            duration: Duration in seconds
        """
        self.time_thread_sync_seconds += duration
        # Also add to io_and_waiting_thread_sum for backward compatibility
        self.io_and_waiting_thread_sum_seconds += duration

    def record_queue_wait_time(self, duration: float) -> None:
        """Record time waiting in queues (Issue #387).

        Args:
            duration: Duration in seconds
        """
        self.time_queue_wait_seconds += duration
        # Also add to io_and_waiting_thread_sum for backward compatibility
        self.io_and_waiting_thread_sum_seconds += duration

    def record_io_waiting_wall_time(self, duration: float) -> None:
        """Record wall-clock time spent in IO/waiting (Issue #391).

        This measures actual elapsed time (not sum across threads) for waiting operations
        like thread joins, queue waits, etc. at the orchestration level.

        Args:
            duration: Wall-clock duration in seconds
        """
        self.io_and_waiting_wall_seconds += duration

    # ---- Parallelism observability (#1180) ---------------------------------

    def record_transcription_thread_active(self, start: float, end: float) -> None:
        """Record one busy interval of the TranscriptionProcessor thread.

        Called from ``stages/transcription.py`` around each per-job unit of
        work (transcript IO or blocking Whisper call). Many small intervals is
        fine — ``_compute_overlap_ratio`` merges before intersecting.
        """
        if end > start:
            self.transcription_thread_intervals.append((start, end))

    def record_processing_thread_active(self, start: float, end: float) -> None:
        """Record one busy interval of the ProcessingProcessor thread.

        Called from ``stages/processing.py`` around per-episode LLM/GI/KG
        work. Excludes queue.get() waits — those live in
        ``record_processing_queue_idle_time``.
        """
        if end > start:
            self.processing_thread_intervals.append((start, end))

    def record_processing_queue_idle_time(self, duration: float) -> None:
        """Cumulative time the processing thread was blocked on an empty queue.

        High = upstream stall (transcription is the bottleneck; bump
        ``transcription_parallelism``). Low = queue was full or downstream
        keeping up (bump ``processing_parallelism`` if wall-clock still slow).
        """
        if duration > 0:
            self.processing_thread_queue_idle_seconds += duration

    def record_inline_processed_episode(self) -> None:
        """One episode processed by the inline ProcessingProcessor thread."""
        self.inline_processed_episodes_count += 1

    def record_safety_net_processed_episode(self) -> None:
        """One episode processed by the tail ``parallel_episode_summarization``.

        Should be zero on a healthy run — inline path handles everything.
        Non-zero here is a signal the inline path skipped episodes; a warning
        is logged in ``finalize_parallelism_snapshot``.
        """
        self.safety_net_processed_episodes_count += 1

    def record_handoff_latency(self, seconds: float) -> None:
        """One (transcript-saved → job-picked-up) delta, in seconds."""
        if seconds >= 0:
            self.handoff_latency_seconds_per_episode.append(seconds)

    def finalize_parallelism_snapshot(
        self, *, pipeline_wall_seconds: Optional[float] = None
    ) -> None:
        """Compute derived parallelism ratios from the recorded intervals.

        Idempotent: safe to call multiple times (recomputes from source
        intervals). Emits an operational-warning log line when the safety-net
        counter is non-zero, per #1180 acceptance criteria.

        Args:
            pipeline_wall_seconds: If given, used as the denominator for
                ``processing_thread_busy_ratio``. Otherwise the widest
                interval span across all recorded intervals is used.
        """
        tx_merged = _merge_intervals(self.transcription_thread_intervals)
        proc_merged = _merge_intervals(self.processing_thread_intervals)

        tx_active = sum(e - s for s, e in tx_merged)
        proc_active = sum(e - s for s, e in proc_merged)
        overlap_active = _intervals_intersection_total(tx_merged, proc_merged)

        # Ratios stay None when the corresponding thread never engaged (dry-run,
        # disabled). A 0.0 would misread as "we tried and got zero overlap".
        self.processing_overlap_ratio = (overlap_active / tx_active) if tx_active > 0 else None

        # Busy ratio: only meaningful when the processing thread ran at least
        # once. Default denominator is the pipeline wall span.
        wall = pipeline_wall_seconds
        if wall is None and (tx_merged or proc_merged):
            starts = [s for s, _ in (tx_merged + proc_merged)]
            ends = [e for _, e in (tx_merged + proc_merged)]
            wall = max(ends) - min(starts) if starts and ends else None
        if proc_merged and wall and wall > 0:
            self.processing_thread_busy_ratio = proc_active / wall
        else:
            self.processing_thread_busy_ratio = None

        # Warn whenever the safety net fired AND we recorded any inline activity
        # in this run, INCLUDING the case where inline == 0. Two patterns qualify:
        #
        #   1. safety_net > 0 AND inline > 0 — the inline path handled some
        #      episodes but silently skipped others. Original #1180 wording.
        #   2. safety_net > 0 AND inline == 0 (pre-#1180 harden audit gap):
        #      pathological. Inline was enabled (transcription_thread_intervals
        #      shows the transcription thread ran) but produced zero episodes
        #      inline. Either the ProcessingProcessor crashed on the first job,
        #      the queue handoff broke, or ``generate_metadata`` was disabled
        #      and the whole inline branch was skipped — any of those is worth
        #      surfacing before an operator tunes the parallelism knobs.
        #
        # The gate is: transcription actually ran (has intervals). If no
        # transcription ran either, we're in a dry-run or transcription-off
        # config; safety_net > 0 with no inline path is not pathological there.
        inline_path_engaged = bool(self.transcription_thread_intervals) or (
            self.inline_processed_episodes_count > 0
        )
        if self.safety_net_processed_episodes_count > 0 and inline_path_engaged:
            logger.warning(
                "parallelism observability (#1180): %d episode(s) were processed "
                "by the tail parallel_episode_summarization safety net "
                "(inline_processed=%d). The inline ProcessingProcessor was "
                "engaged for this run; a healthy pipeline processes every "
                "episode inline. Investigate before tuning parallelism knobs.",
                self.safety_net_processed_episodes_count,
                self.inline_processed_episodes_count,
            )

    def log_parallelism_summary(self) -> None:
        """Emit a single INFO-level line with the #1180 parallelism ratios.

        Runs after ``finalize_parallelism_snapshot``. Format:

            Parallelism: overlap=0.72 busy=0.85 queue_idle=1.2s
                         inline=42 safety_net=0 handoff_p95=0.34s

        Ratios show as ``n/a`` when the corresponding thread never engaged
        (dry-run, disabled). Handoff p95 falls back to the max when there is
        only one sample, and shows ``n/a`` when there are none.
        """
        overlap = self.processing_overlap_ratio
        busy = self.processing_thread_busy_ratio
        overlap_s = f"{overlap:.2f}" if overlap is not None else "n/a"
        busy_s = f"{busy:.2f}" if busy is not None else "n/a"

        latencies = self.handoff_latency_seconds_per_episode
        if latencies:
            sorted_lat = sorted(latencies)
            p95_idx = max(0, int(round(0.95 * (len(sorted_lat) - 1))))
            p95 = sorted_lat[p95_idx]
            handoff_s = f"{p95:.2f}s"
        else:
            handoff_s = "n/a"

        logger.info(
            "Parallelism: overlap=%s busy=%s queue_idle=%.1fs "
            "inline=%d safety_net=%d handoff_p95=%s",
            overlap_s,
            busy_s,
            self.processing_thread_queue_idle_seconds,
            self.inline_processed_episodes_count,
            self.safety_net_processed_episodes_count,
            handoff_s,
        )

    def _parallelism_snapshot_dict(self) -> Dict[str, Any]:
        """Export subset for the parallelism observability fields (#1180).

        Extracted from ``finish`` so that method stays under the project's
        cognitive-complexity budget while still surfacing every #1180 field in
        the run summary JSON export. Ratios are ``None`` on runs where the
        corresponding thread never ran (dry-run, disabled).
        """
        return {
            "processing_overlap_ratio": (
                round(self.processing_overlap_ratio, 4)
                if self.processing_overlap_ratio is not None
                else None
            ),
            "processing_thread_busy_ratio": (
                round(self.processing_thread_busy_ratio, 4)
                if self.processing_thread_busy_ratio is not None
                else None
            ),
            "processing_thread_queue_idle_seconds": round(
                self.processing_thread_queue_idle_seconds, 2
            ),
            "inline_processed_episodes_count": self.inline_processed_episodes_count,
            "safety_net_processed_episodes_count": self.safety_net_processed_episodes_count,
            "handoff_latency_seconds_per_episode": [
                round(x, 3) for x in self.handoff_latency_seconds_per_episode
            ],
        }

    def record_transcription_device(self, device: str) -> None:
        """Record device used for transcription stage (Issue #387).

        Args:
            device: Device string (e.g., 'cpu', 'cuda', 'mps')
        """
        self.transcription_device = device

    def record_summarization_device(self, device: str) -> None:
        """Record device used for summarization stage (Issue #387).

        Args:
            device: Device string (e.g., 'cpu', 'cuda', 'mps')
        """
        self.summarization_device = device

    def record_download_media_attempt(self) -> None:
        """Record a media download attempt (called regardless of cache/reuse)."""
        self.download_media_attempts += 1

    def record_episode_download_retry(self, sleep_sec: float) -> None:
        """Record one application-level episode download retry and planned backoff sleep."""
        with self._episode_download_retry_lock:
            self.episode_download_retries += 1
            self.episode_download_retry_sleep_seconds += max(0.0, sleep_sec)

    def record_audio_archive_upload_failure(self) -> None:
        """Record one cold-archive upload that failed after its last attempt."""
        with self._episode_download_retry_lock:
            self.audio_archive_upload_failures += 1

    def record_download_media_time(self, duration: float, episode_idx: int) -> None:
        """Record time spent downloading media for an episode (by episode.idx).

        Set duration=0 when reuse_media skips HTTP or transcript cache makes download
        non-billable for reporting (audio was only needed for cache lookup).
        """
        self.download_media_time_by_episode[episode_idx] = duration

    def record_transcribe_time(self, duration: float, episode_idx: int) -> None:
        """Record time spent transcribing an episode (by episode.idx)."""
        self.transcribe_time_by_episode[episode_idx] = duration

    def record_extract_names_time(self, duration: float, episode_idx: int) -> None:
        """Record time spent extracting speaker names for an episode (by episode.idx)."""
        self.extract_names_time_by_episode[episode_idx] = duration

    def record_speaker_detection_cost(self, cost_usd: float, episode_idx: int) -> None:
        """Record what naming cost for ONE episode (by episode.idx).

        Call this whenever speaker detection actually ran, including when it cost nothing —
        a measured 0.0 (the deterministic detector made no LLM call) is a different fact from
        no entry at all (detection never ran), and the manifest reports them differently.
        """
        self.speaker_detection_cost_usd_by_episode[episode_idx] = float(cost_usd)

    def record_stage_outcome(
        self,
        stage: str,
        episode_idx: int,
        outcome: str,
        *,
        reason: Optional[str] = None,
        detail: Optional[Dict[str, Any]] = None,
        duration_seconds: Optional[float] = None,
    ) -> None:
        """Record WHAT HAPPENED to one stage for one episode (#1647).

        ``outcome`` is one of ``ran`` / ``skipped`` / ``failed`` / ``degraded``. Unlike the
        ``record_*_time`` methods this must be called on every path — especially the ones
        that return early and record no duration, because their silence is the defect.

        ``reason`` is a stable machine-readable slug (``media_over_size_limit``), not prose,
        so a report can group by it. ``detail`` carries the deciding inputs
        (``{"published_media_bytes": 95900000, "limit_bytes": 26214400}``) so an operator can
        see *why* without re-deriving it from logs that may not exist. Note the key names the
        **published** file: the upload cap applies after preprocessing, which typically cuts
        ~90 %, so this number is not the uploaded size (#1646 error 4).

        Thread-safe: episodes are processed on a pool, and two workers can land on different
        stages of different episodes at the same time.
        """
        record: Dict[str, Any] = {"outcome": outcome}
        if reason is not None:
            record["reason"] = reason
        if detail is not None:
            record["detail"] = detail
        if duration_seconds is not None:
            record["duration_seconds"] = duration_seconds
        with self._stage_outcome_lock:
            self.stage_outcomes_by_episode.setdefault(episode_idx, {})[stage] = record

    def stage_did_run(self, stage: str, episode_idx: int) -> Optional[bool]:
        """True/False if the ledger knows whether *stage* ran for this episode; None if not.

        The three states are all meaningful and must not be collapsed (#1647):
        True = it ran (possibly degraded), False = it was skipped or failed before doing work,
        None = nothing was recorded, so we genuinely do not know. Callers use None to preserve
        pre-ledger behaviour rather than to assume the worst.
        """
        record = self.stage_outcomes_by_episode.get(episode_idx, {}).get(stage)
        if not record:
            return None
        return record.get("outcome") in ("ran", "degraded")

    def record_summarize_time(self, duration: float, episode_idx: int) -> None:
        """Record time spent generating summary for an episode (by episode.idx)."""
        self.summarize_time_by_episode[episode_idx] = duration

    def record_cleaning_time(self, duration: float, episode_idx: int) -> None:
        """Record wall time for transcript cleaning before summarize (by episode.idx)."""
        self.cleaning_time_by_episode[episode_idx] = duration

    def record_gi_time(self, duration: float) -> None:
        """Record time spent generating GIL artifact for an episode.

        Args:
            duration: Duration in seconds
        """
        self.gi_times.append(duration)

    def record_diarization(
        self,
        *,
        num_speakers: Optional[int] = None,
        speech_seconds: Optional[float] = None,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Accumulate one episode's diarization stats into the run rollups (o11y P1, thread-safe).

        Makes diarization visible in ``metrics.json`` / ``run.jsonl`` like every other stage; the
        per-episode detail still lives in ``<base>.manifest.json``.
        """
        with self._diarization_lock:
            self.diarization_episodes += 1
            if num_speakers is not None:
                self.diarization_speakers_total += int(num_speakers)
            if speech_seconds is not None:
                self.diarization_speech_seconds_total += float(speech_seconds)
            if cost_usd is not None:
                self.diarization_cost_usd += float(cost_usd)

    def record_kg_time(self, duration: float) -> None:
        """Record time spent generating KG artifact for an episode.

        Args:
            duration: Duration in seconds
        """
        self.kg_times.append(duration)

    def record_kg_artifact_stats(self, payload: Dict[str, Any]) -> None:
        """Accumulate KG node counts and extraction-mode tallies from one kg.json payload.

        Args:
            payload: Parsed KG artifact dict (schema_version, extraction, nodes, edges).
        """
        mv = str((payload.get("extraction") or {}).get("model_version", "") or "")
        if mv.startswith("provider:"):
            self.kg_extractions_provider += 1
        else:
            self.kg_extractions_no_llm += 1
        for n in payload.get("nodes") or []:
            t = n.get("type")
            if t == "Topic":
                self.kg_topic_nodes_total += 1
            # RFC-097: v1.x Entity + v2.0 Person/Organization roll up to the
            # same kg_entity_nodes_total counter (semantic equivalents).
            elif t in ("Entity", "Person", "Organization", "Object"):
                self.kg_entity_nodes_total += 1
            elif t in ("Episode", "ContentItem"):
                self.kg_episode_nodes_total += 1

    def record_gi_success_counts(
        self,
        insights: int,
        quotes: int,
        grounded_insights: int,
        has_insights_and_quotes: bool,
        quotes_verbatim: int = 0,
        quotes_checked: int = 0,
    ) -> None:
        """Record GIL success metrics from one artifact.

        Call once per generated gi.json. Accumulates totals for grounding rate,
        quote validity rate, and extraction coverage.

        Args:
            insights: Number of Insight nodes in this artifact.
            quotes: Number of Quote nodes in this artifact.
            grounded_insights: Number of insights with ≥1 SUPPORTED_BY edge.
            has_insights_and_quotes: True if this artifact has ≥1 insight and ≥1 quote.
            quotes_verbatim: Number of quotes that matched transcript verbatim.
            quotes_checked: Number of quotes checked for verbatim (had transcript).
        """
        self.gi_insights_total += insights
        self.gi_quotes_total += quotes
        self.gi_insights_grounded += grounded_insights
        if has_insights_and_quotes:
            self.gi_artifacts_with_insights_and_quotes += 1
        self.gi_quotes_verbatim += quotes_verbatim
        self.gi_quotes_checked += quotes_checked

    def record_llm_transcription_call(
        self, audio_minutes: float, cost_usd: Optional[float] = None
    ) -> None:
        """Record an LLM transcription API call.

        Args:
            audio_minutes: Audio duration in minutes
            cost_usd: Optional estimated cost in USD; when provided, accumulates
                into ``llm_transcription_cost_usd`` (Finding 17).
        """
        self.llm_transcription_calls += 1
        self.llm_transcription_audio_minutes += audio_minutes
        if cost_usd is not None:
            self.llm_transcription_cost_usd += float(cost_usd)

    def record_llm_speaker_detection_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record an LLM speaker detection API call.

        Args:
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens used
            cost_usd: Optional estimated cost in USD.
        """
        self.llm_speaker_detection_calls += 1
        self.llm_speaker_detection_input_tokens += input_tokens
        self.llm_speaker_detection_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_speaker_detection_cost_usd += float(cost_usd)

    def record_llm_summarization_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record an LLM summarization API call.

        Args:
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens used
            cost_usd: Optional estimated cost in USD.
        """
        self.llm_summarization_calls += 1
        self.llm_summarization_input_tokens += input_tokens
        self.llm_summarization_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_summarization_cost_usd += float(cost_usd)

    def record_llm_translation_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record one LLM translation call — ONE UNIT, not one episode (RFC-124 / S2.3).

        An episode is roughly 200-250 units, so this counter climbs far faster than the other
        LLM recorders. That is the point: per-unit token totals are what S2.10 needs to size
        translation cost and capacity, and an episode-level counter would hide the distribution
        that actually drives it.
        """
        self.llm_translation_calls += 1
        self.llm_translation_input_tokens += input_tokens
        self.llm_translation_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_translation_cost_usd += float(cost_usd)

    def record_llm_cleaning_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record an LLM transcript-cleaning API call (semantic cleaning)."""
        self.llm_cleaning_calls += 1
        self.llm_cleaning_input_tokens += input_tokens
        self.llm_cleaning_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_cleaning_cost_usd += float(cost_usd)

    def record_llm_gi_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record an LLM call for the grounded-insights layer (insights / evidence stack)."""
        self.llm_gi_calls += 1
        self.llm_gi_input_tokens += input_tokens
        self.llm_gi_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_gi_cost_usd += float(cost_usd)

    def record_llm_gi_evidence_call_metrics(self, cm: Any) -> None:
        """Accumulate retries and rate-limit sleep from one GIL evidence LLM API call.

        Expects :class:`~podcast_scraper.utils.provider_metrics.ProviderCallMetrics`
        after :meth:`~podcast_scraper.utils.provider_metrics.ProviderCallMetrics.finalize`.
        """
        self.llm_gi_evidence_retries += int(getattr(cm, "retries", 0) or 0)
        self.llm_gi_evidence_rate_limit_sleep_sec += float(
            getattr(cm, "rate_limit_sleep_sec", 0.0) or 0.0
        )

    def record_llm_gi_evidence_stage_call(
        self,
        stage: Literal["extract_quotes", "score_entailment"],
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record one GIL evidence-stack LLM call attributed to a specific substage.

        Substage buckets (``extract_quotes`` vs ``score_entailment``) are the prerequisite
        for #698: without them, post-bundling cost reduction can't be measured per layer.
        Always also calls :meth:`record_llm_gi_call` so the parent aggregate stays in sync.
        """
        if stage == "extract_quotes":
            self.llm_gi_extract_quotes_calls += 1
            self.llm_gi_extract_quotes_input_tokens += int(input_tokens)
            self.llm_gi_extract_quotes_output_tokens += int(output_tokens)
            if cost_usd is not None:
                self.llm_gi_extract_quotes_cost_usd += float(cost_usd)
        elif stage == "score_entailment":
            self.llm_gi_score_entailment_calls += 1
            self.llm_gi_score_entailment_input_tokens += int(input_tokens)
            self.llm_gi_score_entailment_output_tokens += int(output_tokens)
            if cost_usd is not None:
                self.llm_gi_score_entailment_cost_usd += float(cost_usd)
        # Parent aggregate stays in sync for compatibility with existing dashboards.
        self.record_llm_gi_call(input_tokens, output_tokens, cost_usd=cost_usd)

    def record_llm_kg_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record an LLM call for KG extraction (extract_kg_graph)."""
        self.llm_kg_calls += 1
        self.llm_kg_input_tokens += input_tokens
        self.llm_kg_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_kg_cost_usd += float(cost_usd)

    def record_llm_bundled_clean_summary_call(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record one bundled LLM call (semantic clean + title + bullets, Issue #477).

        ``cost_usd`` is accumulated into ``llm_bundled_clean_summary_cost_usd`` so
        mega/bundled-mode runs surface their summary-side cost in cost_rollup
        alongside staged modes (#650/#651).
        """
        self.llm_bundled_clean_summary_calls += 1
        self.llm_bundled_clean_summary_input_tokens += input_tokens
        self.llm_bundled_clean_summary_output_tokens += output_tokens
        if cost_usd is not None:
            self.llm_bundled_clean_summary_cost_usd += float(cost_usd)

    def record_llm_bundled_fallback_to_staged(self) -> None:
        """Increment count when bundled clean+summary fails and staged path is used."""
        self.llm_bundled_fallback_to_staged_count += 1

    def record_llm_bundled_parse_failure(self, kind: str) -> None:
        """Increment the #912 Path D counter for one bundled JSON parse failure.

        ``kind`` is one of:
        - ``"not_valid_json"`` — initial ``json.loads`` failed
        - ``"not_an_object"`` — parsed JSON wasn't a dict
        - ``"missing_summary"`` — ``summary`` field absent or empty
        - ``"missing_bullets"`` — ``bullets`` field absent or empty
        - ``"guardrail_violation"`` — ADR-100 guardrail rejected the response

        Counts both the per-kind breakdown and the running total. Independent
        of retries — every parse failure observed bumps the counter, so a
        run that retried 3× and still failed counts 4 separate failures (3
        retries + the final raise), which is the right signal for surfacing
        instability in metrics_report.md.
        """
        self.llm_bundled_parse_failures_total += 1
        self.llm_bundled_parse_failures_by_kind[kind] = (
            self.llm_bundled_parse_failures_by_kind.get(kind, 0) + 1
        )

    def record_provider_retry(self, stage: str, reason: str) -> None:
        """Attribute one provider-call retry to a canonical pipeline stage (#988).

        ``stage`` is the canonical pipeline stage (``"summarization"``,
        ``"gi"``, ``"kg"``, ``"cleaning"``, ``"speaker_detection"``,
        ``"transcription"``, or ``"other"``). ``reason`` is the retry-reason
        slug produced by ``provider_metrics.get_retry_reason``
        (``"503"`` / ``"429"`` / ``"connection_reset"`` / etc.).

        Thread-safe; called from inside ``retry_with_metrics`` on each retry.
        """
        if not stage or not reason:
            return
        with self._retry_reasons_lock:
            bucket = self.llm_retry_reasons.setdefault(str(stage), {})
            bucket[str(reason)] = bucket.get(str(reason), 0) + 1

    def _snapshot_llm_retry_reasons(self) -> Dict[str, Dict[str, int]]:
        """Lock-protected deep copy for safe serialization (#988)."""
        with self._retry_reasons_lock:
            return {stage: dict(reasons) for stage, reasons in self.llm_retry_reasons.items()}

    def record_llm_summary_fallback_active(self, fallback_provider: str) -> None:
        """Record that the summarization stage fell back from its primary provider.

        RFC-089 (not in this repository) #5: signals that
        `degradation_policy.fallback_provider_on_failure`
        fired at least once during this run (e.g. DGX Ollama unreachable → Gemini).
        Operators monitor this to detect tailnet/host outages.
        """
        self.llm_summary_fallback_active_count += 1
        if not self.llm_summary_fallback_provider:
            self.llm_summary_fallback_provider = str(fallback_provider)

    # #652 Part C — post-extraction filter recorders.
    def record_ads_filtered(self, count: int) -> None:
        """Accumulate ad-filtered insight drops (#652 Finding 14-lite)."""
        self.ads_filtered_count += int(count)

    def record_dialogue_insights_dropped(self, count: int) -> None:
        """Accumulate dialogue-form insight drops (#652 Finding 12)."""
        self.dialogue_insights_dropped_count += int(count)

    def record_topics_normalized(self, count: int) -> None:
        """Accumulate topic normalizations (#652 Finding 2)."""
        self.topics_normalized_count += int(count)

    def record_entity_kinds_repaired(self, count: int) -> None:
        """Accumulate entity-kind repairs (#652 Finding 7)."""
        self.entity_kinds_repaired_count += int(count)

    # #663 + #656 Stage D — ad-region excision recorder.
    def record_ad_region_excision(self, preroll_chars: int, postroll_chars: int) -> None:
        """Accumulate per-episode pre-roll / post-roll ad-excision chars.

        Bumps ``ad_episodes_with_excision_count`` once per call where the
        aggregate ``preroll_chars + postroll_chars`` is > 0 so legacy /
        clean episodes don't inflate the "touched" count.
        """
        pre = max(0, int(preroll_chars or 0))
        post = max(0, int(postroll_chars or 0))
        self.ad_chars_excised_preroll += pre
        self.ad_chars_excised_postroll += post
        if pre + post > 0:
            self.ad_episodes_with_excision_count += 1

    def record_llm_cleaning_rejected(self, pattern_chars: int, llm_chars: int) -> None:
        """LLM cleaning returned a fragment; the pattern-cleaned text was kept instead (#1982)."""
        self.llm_cleaning_rejected_events += 1
        self.llm_cleaning_rejected_chars_lost += max(0, int(pattern_chars) - int(llm_chars))

    def record_truncation(self, stage: str, reason: str, abandoned_in_flight: int = 0) -> None:
        """Record that a supervision loop stopped early and left work undone (#1981).

        ``abandoned_in_flight`` is 0 for the sequential transcription loop — there queued work is
        simply never started rather than dropped mid-flight — so the EVENT count is the signal
        that a run was truncated, not the abandoned total.
        """
        self.pipeline_truncation_events += 1
        self.pipeline_abandoned_in_flight += max(0, int(abandoned_in_flight or 0))
        label = f"{stage}: {reason}"
        if label not in self.pipeline_truncation_reasons:
            self.pipeline_truncation_reasons.append(label)

    def record_preprocessing_time(self, duration: float) -> None:
        """Record time spent preprocessing audio for an episode.

        Args:
            duration: Duration in seconds
        """
        self.preprocessing_times.append(duration)

    def record_preprocessing_wall_time(self, duration: float) -> None:
        """Record wall time for preprocessing (includes cache checks, even for hits) (Issue #387).

        Args:
            duration: Wall time in seconds
        """
        self.preprocessing_wall_times.append(duration)

    def record_preprocessing_cache_hit_time(self, duration: float) -> None:
        """Record time spent on cache hit (Issue #387).

        Args:
            duration: Time in seconds
        """
        self.preprocessing_cache_hit_times.append(duration)

    def record_preprocessing_cache_miss_time(self, duration: float) -> None:
        """Record time spent on cache miss (actual preprocessing) (Issue #387).

        Args:
            duration: Time in seconds
        """
        self.preprocessing_cache_miss_times.append(duration)

    def record_preprocessing_cache_hit_flag(self, is_hit: bool) -> None:
        """Record cache hit/miss flag per episode (Issue #387).

        Args:
            is_hit: True if cache hit, False if cache miss
        """
        self.preprocessing_cache_hit_flags.append(is_hit)

    def record_preprocessing_size_reduction(
        self, original_size: int, preprocessed_size: int
    ) -> None:
        """Record audio file size reduction from preprocessing.

        Args:
            original_size: Original audio file size in bytes
            preprocessed_size: Preprocessed audio file size in bytes
        """
        self.preprocessing_original_sizes.append(original_size)
        self.preprocessing_preprocessed_sizes.append(preprocessed_size)
        saved_bytes = original_size - preprocessed_size
        self.preprocessing_saved_bytes.append(saved_bytes)

    def record_preprocessing_audio_metadata(
        self,
        bitrate: Optional[int] = None,
        sample_rate: Optional[int] = None,
        codec: Optional[str] = None,
        channels: Optional[int] = None,
    ) -> None:
        """Record audio metadata for an episode (Issue #387).

        Args:
            bitrate: Audio bitrate in bps
            sample_rate: Sample rate in Hz
            codec: Audio codec name
            channels: Number of audio channels
        """
        metadata: Dict[str, Any] = {}
        if bitrate is not None:
            metadata["bitrate"] = bitrate
        if sample_rate is not None:
            metadata["sample_rate"] = sample_rate
        if codec is not None:
            metadata["codec"] = codec
        if channels is not None:
            metadata["channels"] = channels
        self.preprocessing_audio_metadata.append(metadata)

    def record_preprocessing_attempt(self) -> None:
        """Record a preprocessing attempt (called for both cache hits and misses)."""
        self.preprocessing_attempts += 1

    def record_preprocessing_cache_hit(self) -> None:
        """Record a preprocessing cache hit."""
        self.preprocessing_cache_hits += 1

    def record_preprocessing_cache_miss(self) -> None:
        """Record a preprocessing cache miss."""
        self.preprocessing_cache_misses += 1

    def record_episode_status(
        self,
        episode_id: str,
        episode_number: int,
        status: Literal["ok", "failed", "skipped"],
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
        stage: Optional[str] = None,
        retry_count: int = 0,
    ) -> None:
        """Record status for an episode (thread-safe).

        Args:
            episode_id: Unique episode identifier
            episode_number: Episode number/index
            status: Episode status (ok, failed, skipped)
            error_type: Type of error if status is "failed"
            error_message: Error message if status is "failed"
            stage: Stage where error occurred
            retry_count: Number of retry attempts
        """
        episode_status = EpisodeStatus(
            episode_id=episode_id,
            episode_number=episode_number,
            status=status,
            error_type=error_type,
            error_message=error_message,
            stage=stage,
            retry_count=retry_count,
        )
        with self._episode_statuses_lock:
            self.episode_statuses.append(episode_status)

    def get_or_create_episode_status(self, episode_id: str, episode_number: int) -> EpisodeStatus:
        """Get existing episode status or create new one with 'queued' status (thread-safe).

        Args:
            episode_id: Unique episode identifier
            episode_number: Episode number/index

        Returns:
            EpisodeStatus object (existing or newly created)
        """
        with self._episode_statuses_lock:
            # Find existing status
            for status in self.episode_statuses:
                if status.episode_id == episode_id:
                    return status
            # Create new status with 'queued'
            episode_status = EpisodeStatus(
                episode_id=episode_id,
                episode_number=episode_number,
                status="ok",  # Start as 'ok' (will be updated as stages complete)
                stage="queued",
            )
            self.episode_statuses.append(episode_status)
            return episode_status

    def update_episode_status(
        self,
        episode_id: str,
        status: Optional[Literal["ok", "failed", "skipped"]] = None,
        stage: Optional[str] = None,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """Update existing episode status (thread-safe).

        Args:
            episode_id: Unique episode identifier
            status: New status (ok, failed, skipped) - optional, only updates if provided
            stage: Stage name (e.g., 'downloaded', 'transcribed', 'summarized', 'metadata_written')
            error_type: Type of error if status is "failed"
            error_message: Error message if status is "failed"
        """
        newly_failed = False
        with self._episode_statuses_lock:
            for episode_status in self.episode_statuses:
                if episode_status.episode_id == episode_id:
                    newly_failed = status == "failed" and episode_status.status != "failed"
                    if status is not None:
                        episode_status.status = status
                    if stage is not None:
                        episode_status.stage = stage
                    if error_type is not None:
                        episode_status.error_type = error_type
                    if error_message is not None:
                        episode_status.error_message = error_message
                    break
            else:
                # Not found: create a new status (defensive fallback - should be rare
                # after initialization)
                logger.debug(f"Episode status not found for {episode_id}, creating new entry")
                newly_failed = status == "failed"
                self.episode_statuses.append(
                    EpisodeStatus(
                        episode_id=episode_id,
                        episode_number=0,  # Unknown number
                        status=status or "ok",
                        stage=stage,
                        error_type=error_type,
                        error_message=error_message,
                    )
                )
        if newly_failed:
            _emit_episode_failed(episode_id, stage, error_type)

    def get_or_create_episode_metrics(self, episode_id: str, episode_number: int) -> EpisodeMetrics:
        """Get existing episode metrics or create new one (thread-safe).

        Args:
            episode_id: Unique episode identifier
            episode_number: Episode number/index

        Returns:
            EpisodeMetrics object (existing or newly created)
        """
        with self._episode_metrics_lock:
            # Find existing metrics
            for metrics in self.episode_metrics:
                if metrics.episode_id == episode_id:
                    return metrics
            # Create new metrics
            episode_metrics = EpisodeMetrics(
                episode_id=episode_id,
                episode_number=episode_number,
            )
            self.episode_metrics.append(episode_metrics)
            return episode_metrics

    def lookup_episode_metrics(self, episode_id: str) -> Optional[EpisodeMetrics]:
        """Return existing per-episode metrics row, if any (thread-safe)."""
        with self._episode_metrics_lock:
            for em in self.episode_metrics:
                if em.episode_id == episode_id:
                    return em
        return None

    def update_episode_metrics(
        self,
        episode_id: str,
        audio_sec: Optional[float] = None,
        transcribe_sec: Optional[float] = None,
        summary_sec: Optional[float] = None,
        gi_sec: Optional[float] = None,
        kg_sec: Optional[float] = None,
        retries: Optional[int] = None,
        rate_limit_sleep_sec: Optional[float] = None,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        estimated_cost: Optional[float] = None,
    ) -> None:
        """Update existing episode metrics (thread-safe).

        Args:
            episode_id: Unique episode identifier
            audio_sec: Audio duration in seconds
            transcribe_sec: Transcription time in seconds
            summary_sec: Summarization time in seconds
            gi_sec: GIL artifact generation time in seconds
            kg_sec: KG artifact generation time in seconds
            retries: Number of retries (will be added to existing count)
            rate_limit_sleep_sec: Time spent sleeping due to rate limits (will be added)
            prompt_tokens: Input tokens (will be added to existing count)
            completion_tokens: Output tokens (will be added to existing count)
            estimated_cost: Estimated cost in USD (will be added to existing cost)
        """
        with self._episode_metrics_lock:
            for metrics in self.episode_metrics:
                if metrics.episode_id == episode_id:
                    if audio_sec is not None:
                        metrics.audio_sec = audio_sec
                    if transcribe_sec is not None:
                        metrics.transcribe_sec = transcribe_sec
                    if summary_sec is not None:
                        metrics.summary_sec = summary_sec
                    if gi_sec is not None:
                        metrics.gi_sec = gi_sec
                    if kg_sec is not None:
                        metrics.kg_sec = kg_sec
                    if retries is not None:
                        metrics.retries += retries
                    if rate_limit_sleep_sec is not None:
                        metrics.rate_limit_sleep_sec += rate_limit_sleep_sec
                    if prompt_tokens is not None:
                        if metrics.prompt_tokens is None:
                            metrics.prompt_tokens = 0
                        metrics.prompt_tokens += prompt_tokens
                    if completion_tokens is not None:
                        if metrics.completion_tokens is None:
                            metrics.completion_tokens = 0
                        metrics.completion_tokens += completion_tokens
                    if estimated_cost is not None:
                        if metrics.estimated_cost is None:
                            metrics.estimated_cost = 0.0
                        metrics.estimated_cost += estimated_cost
                    return
            # If not found, create new metrics (defensive fallback - should be rare
            # after initialization)
            logger.debug(f"Episode metrics not found for {episode_id}, creating new entry")
            episode_metrics = EpisodeMetrics(
                episode_id=episode_id,
                episode_number=0,  # Unknown number
                audio_sec=audio_sec,
                transcribe_sec=transcribe_sec,
                summary_sec=summary_sec,
                gi_sec=gi_sec,
                kg_sec=kg_sec,
                retries=retries or 0,
                rate_limit_sleep_sec=rate_limit_sleep_sec or 0.0,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost=estimated_cost,
            )
            self.episode_metrics.append(episode_metrics)

    def finish(self) -> Dict[str, Any]:
        """Calculate final metrics and return as dict.

        ``http_urllib3_retry_events`` comes from the process-wide downloader counter
        (reset when ``configure_downloader`` runs at pipeline start). It is not
        safe to interpret for a single run if multiple pipelines execute
        concurrently in one process.

        Returns:
            Dictionary of all metrics with final values
        """
        self.run_duration_seconds = time.time() - self._start_time

        from ..rss.downloader import get_http_retry_event_count
        from ..rss.http_policy import get_http_policy_metrics_snapshot

        http_urllib3_retry_events = get_http_retry_event_count()
        http_policy_metrics = get_http_policy_metrics_snapshot()

        def _avg_episode_dict(d: Dict[int, float]) -> float:
            return round(sum(d.values()) / len(d), 2) if d else 0.0

        # Calculate averages for per-episode operations (dict keyed by episode.idx)
        avg_download_media = _avg_episode_dict(self.download_media_time_by_episode)
        avg_transcribe = _avg_episode_dict(self.transcribe_time_by_episode)
        avg_extract_names = _avg_episode_dict(self.extract_names_time_by_episode)
        avg_summarize = _avg_episode_dict(self.summarize_time_by_episode)
        avg_cleaning = _avg_episode_dict(self.cleaning_time_by_episode)
        avg_gi = round(sum(self.gi_times) / len(self.gi_times), 2) if self.gi_times else 0.0
        avg_kg = round(sum(self.kg_times) / len(self.kg_times), 2) if self.kg_times else 0.0

        def _avg_tokens_per_call(total: int, calls: int) -> float:
            if calls <= 0:
                return 0.0
            return round(total / calls, 2)

        sp_in_avg = _avg_tokens_per_call(
            self.llm_speaker_detection_input_tokens, self.llm_speaker_detection_calls
        )
        sp_out_avg = _avg_tokens_per_call(
            self.llm_speaker_detection_output_tokens, self.llm_speaker_detection_calls
        )
        sum_in_avg = _avg_tokens_per_call(
            self.llm_summarization_input_tokens, self.llm_summarization_calls
        )
        sum_out_avg = _avg_tokens_per_call(
            self.llm_summarization_output_tokens, self.llm_summarization_calls
        )
        cl_in_avg = _avg_tokens_per_call(self.llm_cleaning_input_tokens, self.llm_cleaning_calls)
        cl_out_avg = _avg_tokens_per_call(self.llm_cleaning_output_tokens, self.llm_cleaning_calls)
        gi_in_avg = _avg_tokens_per_call(self.llm_gi_input_tokens, self.llm_gi_calls)
        gi_out_avg = _avg_tokens_per_call(self.llm_gi_output_tokens, self.llm_gi_calls)
        kg_in_avg = _avg_tokens_per_call(self.llm_kg_input_tokens, self.llm_kg_calls)
        kg_out_avg = _avg_tokens_per_call(self.llm_kg_output_tokens, self.llm_kg_calls)
        bd_in_avg = _avg_tokens_per_call(
            self.llm_bundled_clean_summary_input_tokens,
            self.llm_bundled_clean_summary_calls,
        )
        bd_out_avg = _avg_tokens_per_call(
            self.llm_bundled_clean_summary_output_tokens,
            self.llm_bundled_clean_summary_calls,
        )

        gi_llm_calls_per_artifact = (
            round(self.llm_gi_calls / self.gi_artifacts_generated, 2)
            if self.gi_artifacts_generated
            else 0.0
        )
        kg_llm_calls_per_artifact = (
            round(self.llm_kg_calls / self.kg_artifacts_generated, 2)
            if self.kg_artifacts_generated
            else 0.0
        )
        cleaning_llm_calls_per_recorded = (
            round(self.llm_cleaning_calls / len(self.cleaning_time_by_episode), 2)
            if self.cleaning_time_by_episode
            else 0.0
        )
        avg_preprocessing = (
            round(sum(self.preprocessing_times) / len(self.preprocessing_times), 2)
            if self.preprocessing_times
            else 0.0
        )

        # Calculate average size reduction
        total_original = (
            sum(self.preprocessing_original_sizes) if self.preprocessing_original_sizes else 0
        )
        total_preprocessed = (
            sum(self.preprocessing_preprocessed_sizes)
            if self.preprocessing_preprocessed_sizes
            else 0
        )
        avg_size_reduction_percent = (
            round((1 - total_preprocessed / total_original) * 100, 1) if total_original > 0 else 0.0
        )

        # Per-stage cost aggregate (Findings 17 + 20): sum of the stage costs
        # populated by record_llm_*_call(cost_usd=...). Covers transcription,
        # summarization, speaker detection, cleaning, GI, KG, and the bundle
        # path (mega/bundled modes — Issue #477). Authoritative once all
        # providers pass cost_usd through; until then some fields read 0.
        total_stage_cost_usd = round(
            self.llm_transcription_cost_usd
            + self.llm_summarization_cost_usd
            + self.llm_speaker_detection_cost_usd
            + self.llm_cleaning_cost_usd
            + self.llm_gi_cost_usd
            + self.llm_kg_cost_usd
            + self.llm_bundled_clean_summary_cost_usd,
            6,
        )

        with self._episode_metrics_lock:
            total_episode_estimated_cost_usd_legacy = round(
                sum((em.estimated_cost or 0.0) for em in self.episode_metrics),
                6,
            )
            # Authoritative corpus-level cost: prefer stage-aggregate (covers all
            # 6 stages) and fall back to the legacy episode-level sum (covers
            # transcription + summary only) when stage aggregates haven't been
            # populated yet (pre-wiring or provider gap).
            total_episode_estimated_cost_usd = (
                total_stage_cost_usd
                if total_stage_cost_usd > 0
                else total_episode_estimated_cost_usd_legacy
            )
            total_episode_prompt_tokens = sum(
                (em.prompt_tokens or 0) for em in self.episode_metrics
            )
            total_episode_completion_tokens = sum(
                (em.completion_tokens or 0) for em in self.episode_metrics
            )

        out: Dict[str, Any] = {
            "schema_version": "1.0.0",  # Versioned schema for metrics (Issue #379)
            "run_duration_seconds": round(self.run_duration_seconds, 2),
            "episodes_scraped_total": self.episodes_scraped_total,
            "episodes_skipped_total": self.episodes_skipped_total,
            "errors_total": self.errors_total,
            "summarization_deadline_overruns": self.summarization_deadline_overruns,
            "bytes_downloaded_total": self.bytes_downloaded_total,
            # #1129/#1130 gap 5: forward-compatible canonical name for the retry-event
            # counter. Backed today by the same urllib3-based downloader as
            # ``http_urllib3_retry_events``. When RSS moves to httpx (#1194 —
            # chunk 3c follow-up tracking the migration), the semantics broaden
            # to include httpx retries without changing the exposed key.
            # Dashboards should read this key.
            "http_retry_events": http_urllib3_retry_events,
            # DEPRECATED alias — same value as ``http_retry_events``. Removal
            # criterion: no Grafana / alerting query has referenced
            # ``http_urllib3_retry_events`` for 30 days AND at least one major
            # release has shipped with both keys present. Track by grep of the
            # observability repo + Loki / Prometheus query history.
            "http_urllib3_retry_events": http_urllib3_retry_events,
            "episode_download_retries": self.episode_download_retries,
            "episode_download_retry_sleep_seconds": round(
                self.episode_download_retry_sleep_seconds, 3
            ),
            "audio_archive_upload_failures": self.audio_archive_upload_failures,
            "transcripts_downloaded": self.transcripts_downloaded,
            "transcripts_transcribed": self.transcripts_transcribed,
            "episodes_summarized": self.episodes_summarized,
            "metadata_files_generated": self.metadata_files_generated,
            "gi_artifacts_generated": self.gi_artifacts_generated,
            "gi_failures": self.gi_failures,
            "gi_insight_overgeneration_events": self.gi_insight_overgeneration_events,
            "gi_insight_overgenerated_total": self.gi_insight_overgenerated_total,
            "gi_insight_overgeneration_severe_events": self.gi_insight_overgeneration_severe_events,
            "gi_insight_salvage_events": self.gi_insight_salvage_events,
            "gi_insight_salvage_lines_recovered": self.gi_insight_salvage_lines_recovered,
            "gi_insight_salvage_failed_events": self.gi_insight_salvage_failed_events,
            "gi_insight_salvage_loop_events": self.gi_insight_salvage_loop_events,
            "gi_insight_chunks": self.gi_insight_chunks,
            "gi_insights_deduped": self.gi_insights_deduped,
            "gi_value_gate_calls": self.gi_value_gate_calls,
            "gi_insights_dropped_by_value_gate": self.gi_insights_dropped_by_value_gate,
            "gi_value_gate_self_grade": self.gi_value_gate_self_grade,
            "gi_value_gate_unsupported": self.gi_value_gate_unsupported,
            "gi_value_gate_failures": self.gi_value_gate_failures,
            "gi_value_gate_rejected_all": self.gi_value_gate_rejected_all,
            "gi_value_gate_rater_build_failures": self.gi_value_gate_rater_build_failures,
            "gi_value_gate_dropped_insights": list(self.gi_value_gate_dropped_insights),
            "gi_evidence_extract_quotes_bundled_calls": (
                self.gi_evidence_extract_quotes_bundled_calls
            ),
            "gi_evidence_extract_quotes_bundled_fallbacks": (
                self.gi_evidence_extract_quotes_bundled_fallbacks
            ),
            "gi_evidence_score_entailment_bundled_calls": (
                self.gi_evidence_score_entailment_bundled_calls
            ),
            "gi_evidence_score_entailment_bundled_fallbacks": (
                self.gi_evidence_score_entailment_bundled_fallbacks
            ),
            "gi_artifact_degraded_count": self.gi_artifact_degraded_count,
            "gi_empty_extraction_count": self.gi_empty_extraction_count,
            "llm_summary_repair_shipped": self.llm_summary_repair_shipped,
            "edges_enriched": self.edges_enriched,
            "selected_episodes_produced_no_jobs": self.selected_episodes_produced_no_jobs,
            "diarization_episodes": self.diarization_episodes,
            "diarization_speakers_total": self.diarization_speakers_total,
            "diarization_speech_seconds_total": round(self.diarization_speech_seconds_total, 2),
            "diarization_cost_usd": round(self.diarization_cost_usd, 6),
            "kg_artifacts_generated": self.kg_artifacts_generated,
            "kg_failures": self.kg_failures,
            "kg_provider_extractions": self.kg_provider_extractions,
            "kg_topic_nodes_total": self.kg_topic_nodes_total,
            "kg_entity_nodes_total": self.kg_entity_nodes_total,
            "kg_episode_nodes_total": self.kg_episode_nodes_total,
            "kg_extractions_no_llm": self.kg_extractions_no_llm,
            "kg_extractions_provider": self.kg_extractions_provider,
            "kg_avg_topics_per_artifact": (
                round(self.kg_topic_nodes_total / self.kg_artifacts_generated, 2)
                if self.kg_artifacts_generated
                else 0.0
            ),
            "kg_avg_entities_per_artifact": (
                round(self.kg_entity_nodes_total / self.kg_artifacts_generated, 2)
                if self.kg_artifacts_generated
                else 0.0
            ),
            "gi_evidence_stack_completed": self.gi_evidence_stack_completed,
            "gi_evidence_path_provider": self.gi_evidence_path_provider,
            "gi_evidence_extract_quotes_calls": self.gi_evidence_extract_quotes_calls,
            "gi_evidence_nli_candidates_queued": self.gi_evidence_nli_candidates_queued,
            "gi_evidence_score_entailment_calls": self.gi_evidence_score_entailment_calls,
            "gi_episodes_zero_grounded_when_required": self.gi_episodes_zero_grounded_when_required,
            "gi_grounding_degraded": self.gi_grounding_degraded,
            "gi_ad_quotes_refused": self.gi_ad_quotes_refused,
            "gi_malformed_transcript_episodes": self.gi_malformed_transcript_episodes,
            "gi_insights_total": self.gi_insights_total,
            "gi_quotes_total": self.gi_quotes_total,
            "gi_insights_grounded": self.gi_insights_grounded,
            "gi_artifacts_with_insights_and_quotes": self.gi_artifacts_with_insights_and_quotes,
            "gi_quotes_verbatim": self.gi_quotes_verbatim,
            "gi_quotes_checked": self.gi_quotes_checked,
            "gi_grounding_rate_pct": round(
                (
                    (self.gi_insights_grounded / self.gi_insights_total * 100.0)
                    if self.gi_insights_total
                    else 0.0
                ),
                1,
            ),
            "gi_quote_validity_rate_pct": round(
                (
                    (self.gi_quotes_verbatim / self.gi_quotes_checked * 100.0)
                    if self.gi_quotes_checked
                    else 0.0
                ),
                1,
            ),
            "gi_extraction_coverage_pct": round(
                (
                    (
                        self.gi_artifacts_with_insights_and_quotes
                        / self.gi_artifacts_generated
                        * 100.0
                    )
                    if self.gi_artifacts_generated
                    else 0.0
                ),
                1,
            ),
            "gi_avg_insights_per_episode": round(
                (
                    self.gi_insights_total / self.gi_artifacts_generated
                    if self.gi_artifacts_generated
                    else 0.0
                ),
                2,
            ),
            "gi_avg_quotes_per_episode": round(
                (
                    self.gi_quotes_total / self.gi_artifacts_generated
                    if self.gi_artifacts_generated
                    else 0.0
                ),
                2,
            ),
            "time_scraping": round(self.time_scraping, 2),
            "time_parsing": round(self.time_parsing, 2),
            "time_normalizing": round(self.time_normalizing, 2),
            "io_and_waiting_thread_sum_seconds": round(self.io_and_waiting_thread_sum_seconds, 2),
            "io_and_waiting_wall_seconds": round(self.io_and_waiting_wall_seconds, 2),
            # Deprecated alias for io_and_waiting_thread_sum_seconds (kept for export compat)
            "time_io_and_waiting": round(self.io_and_waiting_thread_sum_seconds, 2),
            # Sub-buckets for io_and_waiting (Issue #387)
            "time_download_wait_seconds": round(self.time_download_wait_seconds, 2),
            "time_transcription_wait_seconds": round(self.time_transcription_wait_seconds, 2),
            "time_summarization_wait_seconds": round(self.time_summarization_wait_seconds, 2),
            "time_thread_sync_seconds": round(self.time_thread_sync_seconds, 2),
            "time_queue_wait_seconds": round(self.time_queue_wait_seconds, 2),
            "time_writing_storage": round(
                self.time_writing_storage, 2
            ),  # Actual file write time only
            # Parallelism observability (#1180). Extracted so `finish` stays
            # within the cognitive-complexity budget.
            **self._parallelism_snapshot_dict(),
            # Per-episode averages
            "avg_download_media_seconds": avg_download_media,
            "avg_transcribe_seconds": avg_transcribe,
            "avg_extract_names_seconds": avg_extract_names,
            "avg_summarize_seconds": avg_summarize,
            "avg_cleaning_seconds": avg_cleaning,
            "avg_gi_seconds": avg_gi,
            "avg_kg_seconds": avg_kg,
            # Operation counts for context
            "download_media_count": len(self.download_media_time_by_episode),
            # Total download attempts (including reused/cached)
            "download_media_attempts": self.download_media_attempts,
            "transcribe_count": len(self.transcribe_time_by_episode),
            "extract_names_count": len(self.extract_names_time_by_episode),
            "summarize_count": len(self.summarize_time_by_episode),
            "cleaning_count": len(self.cleaning_time_by_episode),
            "gi_count": len(self.gi_times),
            "kg_count": len(self.kg_times),
            "vector_index_seconds": round(self.vector_index_seconds, 4),
            "topic_clusters_built": self.topic_clusters_built,
            "topic_cluster_count": self.topic_cluster_count,
            "topic_cluster_topic_count": self.topic_cluster_topic_count,
            "topic_cluster_singletons": self.topic_cluster_singletons,
            "topic_cluster_seconds": round(self.topic_cluster_seconds, 4),
            "corpus_delta_changed": self.corpus_delta_changed,
            "corpus_delta_removed": self.corpus_delta_removed,
            "corpus_delta_total": self.corpus_delta_total,
            "corpus_delta_seconds": round(self.corpus_delta_seconds, 4),
            "topic_clusters_skipped_delta_empty": self.topic_clusters_skipped_delta_empty,
            "interim_index_checkpoint_attempts": self.interim_index_checkpoint_attempts,
            "interim_index_checkpoint_success": self.interim_index_checkpoint_success,
            "interim_index_checkpoint_failures": self.interim_index_checkpoint_failures,
            "interim_index_checkpoint_seconds_total": round(
                self.interim_index_checkpoint_seconds_total, 4
            ),
            "interim_topic_cluster_checkpoint_attempts": (
                self.interim_topic_cluster_checkpoint_attempts
            ),
            "interim_topic_cluster_checkpoint_success": (
                self.interim_topic_cluster_checkpoint_success
            ),
            "interim_topic_cluster_checkpoint_failures": (
                self.interim_topic_cluster_checkpoint_failures
            ),
            "interim_topic_cluster_checkpoint_seconds_total": round(
                self.interim_topic_cluster_checkpoint_seconds_total, 4
            ),
            # LLM API call tracking
            "llm_transcription_calls": self.llm_transcription_calls,
            "llm_transcription_audio_minutes": round(self.llm_transcription_audio_minutes, 2),
            "llm_transcription_cost_usd": round(self.llm_transcription_cost_usd, 6),
            "llm_speaker_detection_calls": self.llm_speaker_detection_calls,
            "llm_speaker_detection_input_tokens": self.llm_speaker_detection_input_tokens,
            "llm_speaker_detection_output_tokens": self.llm_speaker_detection_output_tokens,
            "llm_speaker_detection_avg_input_tokens_per_call": sp_in_avg,
            "llm_speaker_detection_avg_output_tokens_per_call": sp_out_avg,
            "llm_speaker_detection_cost_usd": round(self.llm_speaker_detection_cost_usd, 6),
            "llm_summarization_calls": self.llm_summarization_calls,
            "llm_translation_calls": self.llm_translation_calls,
            "llm_translation_input_tokens": self.llm_translation_input_tokens,
            "llm_translation_output_tokens": self.llm_translation_output_tokens,
            "llm_translation_cost_usd": round(self.llm_translation_cost_usd, 6),
            "llm_summarization_input_tokens": self.llm_summarization_input_tokens,
            "llm_summarization_output_tokens": self.llm_summarization_output_tokens,
            "llm_summarization_avg_input_tokens_per_call": sum_in_avg,
            "llm_summarization_avg_output_tokens_per_call": sum_out_avg,
            "llm_summarization_cost_usd": round(self.llm_summarization_cost_usd, 6),
            "llm_cleaning_calls": self.llm_cleaning_calls,
            "llm_cleaning_input_tokens": self.llm_cleaning_input_tokens,
            "llm_cleaning_output_tokens": self.llm_cleaning_output_tokens,
            "llm_cleaning_avg_input_tokens_per_call": cl_in_avg,
            "llm_cleaning_avg_output_tokens_per_call": cl_out_avg,
            "llm_cleaning_calls_per_recorded_cleaning_episode": cleaning_llm_calls_per_recorded,
            "llm_cleaning_cost_usd": round(self.llm_cleaning_cost_usd, 6),
            "llm_gi_calls": self.llm_gi_calls,
            "llm_gi_input_tokens": self.llm_gi_input_tokens,
            "llm_gi_output_tokens": self.llm_gi_output_tokens,
            "llm_gi_avg_input_tokens_per_call": gi_in_avg,
            "llm_gi_avg_output_tokens_per_call": gi_out_avg,
            "llm_gi_calls_per_gi_artifact": gi_llm_calls_per_artifact,
            "llm_gi_evidence_retries": self.llm_gi_evidence_retries,
            "llm_gi_evidence_rate_limit_sleep_sec": round(
                self.llm_gi_evidence_rate_limit_sleep_sec, 4
            ),
            "llm_gi_cost_usd": round(self.llm_gi_cost_usd, 6),
            "llm_kg_calls": self.llm_kg_calls,
            "llm_kg_input_tokens": self.llm_kg_input_tokens,
            "llm_kg_output_tokens": self.llm_kg_output_tokens,
            "llm_kg_avg_input_tokens_per_call": kg_in_avg,
            "llm_kg_avg_output_tokens_per_call": kg_out_avg,
            "llm_kg_calls_per_kg_artifact": kg_llm_calls_per_artifact,
            "llm_kg_cost_usd": round(self.llm_kg_cost_usd, 6),
            "llm_bundled_clean_summary_calls": self.llm_bundled_clean_summary_calls,
            "llm_bundled_clean_summary_input_tokens": (self.llm_bundled_clean_summary_input_tokens),
            "llm_bundled_clean_summary_output_tokens": (
                self.llm_bundled_clean_summary_output_tokens
            ),
            "llm_bundled_clean_summary_avg_input_tokens_per_call": bd_in_avg,
            "llm_bundled_clean_summary_avg_output_tokens_per_call": bd_out_avg,
            "llm_bundled_clean_summary_cost_usd": round(self.llm_bundled_clean_summary_cost_usd, 6),
            "llm_bundled_fallback_to_staged_count": self.llm_bundled_fallback_to_staged_count,
            # #912 Path D — surfaces bundled JSON parse-failure count to
            # eval_pipeline_metrics.json so autoresearch sweeps catch flaky
            # bundled candidates instead of silently re-trying internally.
            "llm_bundled_parse_failures_total": self.llm_bundled_parse_failures_total,
            "llm_bundled_parse_failures_by_kind": dict(self.llm_bundled_parse_failures_by_kind),
            "llm_summary_fallback_active_count": self.llm_summary_fallback_active_count,
            "llm_summary_fallback_provider": self.llm_summary_fallback_provider,
            # #652 Part C — post-extraction filter counters.
            "ads_filtered_count": self.ads_filtered_count,
            "dialogue_insights_dropped_count": self.dialogue_insights_dropped_count,
            "topics_normalized_count": self.topics_normalized_count,
            "entity_kinds_repaired_count": self.entity_kinds_repaired_count,
            # #663 + #656 Stage D — pre-extraction ad-excision counters.
            "ad_chars_excised_preroll": self.ad_chars_excised_preroll,
            "ad_chars_excised_postroll": self.ad_chars_excised_postroll,
            "ad_episodes_with_excision_count": self.ad_episodes_with_excision_count,
            "pipeline_truncation_events": self.pipeline_truncation_events,
            "pipeline_abandoned_in_flight": self.pipeline_abandoned_in_flight,
            "pipeline_truncation_reasons": list(self.pipeline_truncation_reasons),
            "llm_cleaning_rejected_events": self.llm_cleaning_rejected_events,
            "llm_cleaning_rejected_chars_lost": self.llm_cleaning_rejected_chars_lost,
            "gi_quote_extraction_truncated_events": (self.gi_quote_extraction_truncated_events),
            "gi_quote_extraction_loop_events": self.gi_quote_extraction_loop_events,
            "gi_evidence_extract_quotes_bundled_bisects": (
                self.gi_evidence_extract_quotes_bundled_bisects
            ),
            "gi_quote_bundle_json_invalid": self.gi_quote_bundle_json_invalid,
            "gi_entailment_bundle_json_invalid": self.gi_entailment_bundle_json_invalid,
            "gi_quote_bundle_salvaged": self.gi_quote_bundle_salvaged,
            "gi_entailment_bundle_salvaged": self.gi_entailment_bundle_salvaged,
            "llm_reply_backslashes_read": self.llm_reply_backslashes_read,
            "llm_structured_rerolls": self.llm_structured_rerolls,
            "total_episode_estimated_cost_usd": total_episode_estimated_cost_usd,
            "total_stage_cost_usd": total_stage_cost_usd,
            "total_episode_estimated_cost_usd_legacy": total_episode_estimated_cost_usd_legacy,
            "total_episode_prompt_tokens": total_episode_prompt_tokens,
            "total_episode_completion_tokens": total_episode_completion_tokens,
            "llm_token_totals_by_stage": {
                "speaker_detection": {
                    "input": self.llm_speaker_detection_input_tokens,
                    "output": self.llm_speaker_detection_output_tokens,
                    "calls": self.llm_speaker_detection_calls,
                },
                "cleaning": {
                    "input": self.llm_cleaning_input_tokens,
                    "output": self.llm_cleaning_output_tokens,
                    "calls": self.llm_cleaning_calls,
                },
                "summarization": {
                    "input": self.llm_summarization_input_tokens,
                    "output": self.llm_summarization_output_tokens,
                    "calls": self.llm_summarization_calls,
                },
                "bundled_clean_summary": {
                    "input": self.llm_bundled_clean_summary_input_tokens,
                    "output": self.llm_bundled_clean_summary_output_tokens,
                    "calls": self.llm_bundled_clean_summary_calls,
                },
                "gi": {
                    "input": self.llm_gi_input_tokens,
                    "output": self.llm_gi_output_tokens,
                    "calls": self.llm_gi_calls,
                },
                "kg": {
                    "input": self.llm_kg_input_tokens,
                    "output": self.llm_kg_output_tokens,
                    "calls": self.llm_kg_calls,
                },
            },
            # Audio preprocessing metrics (Issue #387)
            "avg_preprocessing_seconds": avg_preprocessing,
            "preprocessing_count": len(self.preprocessing_times),
            "preprocessing_attempts": self.preprocessing_attempts,  # Total attempts (hits + misses)
            "avg_preprocessing_size_reduction_percent": avg_size_reduction_percent,
            "preprocessing_cache_hits": self.preprocessing_cache_hits,
            "preprocessing_cache_misses": self.preprocessing_cache_misses,
            # New preprocessing metrics (Issue #387)
            "avg_preprocessing_wall_ms": (
                round(
                    sum(self.preprocessing_wall_times) * 1000 / len(self.preprocessing_wall_times),
                    2,
                )
                if self.preprocessing_wall_times
                else 0.0
            ),
            "avg_preprocessing_cache_hit_ms": (
                round(
                    sum(self.preprocessing_cache_hit_times)
                    * 1000
                    / len(self.preprocessing_cache_hit_times),
                    2,
                )
                if self.preprocessing_cache_hit_times
                else 0.0
            ),
            "avg_preprocessing_cache_miss_ms": (
                round(
                    sum(self.preprocessing_cache_miss_times)
                    * 1000
                    / len(self.preprocessing_cache_miss_times),
                    2,
                )
                if self.preprocessing_cache_miss_times
                else 0.0
            ),
            "total_preprocessing_saved_bytes": (
                sum(self.preprocessing_saved_bytes) if self.preprocessing_saved_bytes else 0
            ),
            "avg_preprocessing_saved_bytes": (
                round(sum(self.preprocessing_saved_bytes) / len(self.preprocessing_saved_bytes), 2)
                if self.preprocessing_saved_bytes
                else 0.0
            ),
            "preprocessing_audio_metadata": self.preprocessing_audio_metadata,
            # Per-episode stage seconds (string keys for JSON); stage_truth snapshots
            "download_media_time_by_episode": {
                str(k): round(v, 4) for k, v in sorted(self.download_media_time_by_episode.items())
            },
            "transcribe_time_by_episode": {
                str(k): round(v, 4) for k, v in sorted(self.transcribe_time_by_episode.items())
            },
            "extract_names_time_by_episode": {
                str(k): round(v, 4) for k, v in sorted(self.extract_names_time_by_episode.items())
            },
            "summarize_time_by_episode": {
                str(k): round(v, 4) for k, v in sorted(self.summarize_time_by_episode.items())
            },
            "cleaning_time_by_episode": {
                str(k): round(v, 4) for k, v in sorted(self.cleaning_time_by_episode.items())
            },
            # Episode statuses
            "episode_statuses": [asdict(status) for status in self.episode_statuses],
            # Device usage per stage (Issue #387)
            "transcription_device": self.transcription_device,
            "summarization_device": self.summarization_device,
            # #988: per-stage retry-reason attribution (stage → reason → count).
            # Empty dict when no retries fired (or none of the firing call sites
            # were wired for stage attribution). Lock-protected read so a
            # concurrent ``record_provider_retry`` from a background retry
            # thread can't trigger ``RuntimeError: dictionary changed size
            # during iteration`` while finalize runs.
            "llm_retry_reasons": self._snapshot_llm_retry_reasons(),
        }
        out.update(http_policy_metrics)
        return out

    def to_json(self) -> str:
        """Convert metrics to JSON string.

        Returns:
            JSON string representation of all metrics
        """
        metrics_dict = self.finish()
        return json.dumps(metrics_dict, indent=2)

    def save_to_file(self, filepath: str | Path) -> None:
        """Save metrics to JSON file with validation and atomic write (Issue #387).

        This method ensures:
        - Metrics are complete (all required fields present)
        - Atomic write (write to temp file, then rename)
        - Schema validation (all expected keys are present)

        Args:
            filepath: Path to output JSON file

        Raises:
            ValueError: If metrics validation fails
            OSError: If file writing fails
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Get complete metrics dict
        metrics_dict = self.finish()

        # Validate metrics before writing (Issue #387)
        self._validate_metrics(metrics_dict)

        # Serialize to JSON
        metrics_json = json.dumps(metrics_dict, indent=2)

        # Atomic write: write to temp file, then rename (Issue #387)
        temp_filepath = filepath.with_suffix(filepath.suffix + ".tmp")
        try:
            temp_filepath.write_text(metrics_json, encoding="utf-8")
            temp_filepath.replace(filepath)  # Atomic rename
            logger.debug("Pipeline metrics saved to: %s", filepath)
        except Exception as e:
            # Clean up temp file on error
            if temp_filepath.exists():
                try:
                    temp_filepath.unlink()
                except Exception:
                    pass
            raise OSError(f"Failed to save metrics to {filepath}: {e}") from e

    def _validate_metrics(self, metrics_dict: Dict[str, Any]) -> None:
        """Validate metrics dict to ensure completeness (Issue #387).

        Checks that all expected keys are present and have valid values.

        Args:
            metrics_dict: Metrics dictionary to validate

        Raises:
            ValueError: If validation fails
        """
        # Required top-level keys (core metrics)
        required_keys = {
            "run_duration_seconds",
            "episodes_scraped_total",
            "episodes_skipped_total",
            "errors_total",
            "time_scraping",
            "time_parsing",
            "time_normalizing",
            "io_and_waiting_thread_sum_seconds",
            "io_and_waiting_wall_seconds",
            "time_io_and_waiting",  # Deprecated alias (export compat)
            "time_writing_storage",
            # Sub-buckets for io_and_waiting (Issue #387)
            "time_download_wait_seconds",
            "time_transcription_wait_seconds",
            "time_summarization_wait_seconds",
            "time_thread_sync_seconds",
            "time_queue_wait_seconds",
            # Parallelism observability (#1180). Always present in the export
            # even when None (dry-run / disabled) so schema stays stable.
            "processing_overlap_ratio",
            "processing_thread_busy_ratio",
            "processing_thread_queue_idle_seconds",
            "inline_processed_episodes_count",
            "safety_net_processed_episodes_count",
            "handoff_latency_seconds_per_episode",
            "schema_version",
            "vector_index_seconds",
        }

        missing_keys = required_keys - set(metrics_dict.keys())
        if missing_keys:
            raise ValueError(
                f"Metrics validation failed: missing required keys: {sorted(missing_keys)}"
            )

        # Validate schema version is present and valid
        schema_version = metrics_dict.get("schema_version")
        if schema_version is None:
            raise ValueError("Metrics validation failed: schema_version is missing")
        if not isinstance(schema_version, str):
            raise ValueError(
                f"Metrics validation failed: schema_version must be string, "
                f"got {type(schema_version)}"
            )

        # Validate numeric fields are not None (they can be 0, but not None)
        numeric_fields = [
            "run_duration_seconds",
            "episodes_scraped_total",
            "episodes_skipped_total",
            "errors_total",
            "time_scraping",
            "time_parsing",
            "time_normalizing",
            "io_and_waiting_thread_sum_seconds",
            "io_and_waiting_wall_seconds",
            "time_io_and_waiting",  # Deprecated alias (export compat)
            "time_writing_storage",
            "time_download_wait_seconds",
            "time_transcription_wait_seconds",
            "time_summarization_wait_seconds",
            "time_thread_sync_seconds",
            "time_queue_wait_seconds",
            "vector_index_seconds",
        ]
        for field_name in numeric_fields:
            if metrics_dict.get(field_name) is None:
                raise ValueError(
                    f"Metrics validation failed: {field_name} is None (must be numeric)"
                )

    def log_metrics(self) -> None:
        """Log metrics with each metric on its own line for better readability.

        Emits multiple log lines, one per metric, in format:
        Pipeline finished:
          - key: value
          - key: value
        ...

        Uses DEBUG level to avoid cluttering normal logs.
        Detailed metrics are available at DEBUG level, summary metrics at INFO level.
        """
        metrics_dict = self.finish()
        # Print each metric on its own line for better readability
        summary_lines = ["Pipeline finished (detailed metrics):"]
        for key, value in metrics_dict.items():
            # Format key names to be more readable (replace underscores with spaces, title case)
            readable_key = key.replace("_", " ").title()
            summary_lines.append(f"  - {readable_key}: {value}")
        summary = "\n".join(summary_lines)
        logger.debug(summary)  # Changed from logger.info() for quieter summaries
        # o11y P2: one compact INFO line so a default (non-DEBUG) prod run's log stream carries
        # per-stage signal, not just the 3 scattered INFO lines. Detail stays at DEBUG above.
        logger.info(self._stage_summary_line(metrics_dict))

    @staticmethod
    def _stage_summary_line(m: Dict[str, Any]) -> str:
        """One compact per-stage INFO summary: volume, failures, and cost (o11y P2)."""

        def g(key: str, default: Any = 0) -> Any:
            return m.get(key, default)

        return (
            "Stage summary — "
            f"ASR:{g('transcripts_transcribed')} "
            f"diar:{g('diarization_episodes')}ep/{g('diarization_speakers_total')}spk "
            f"summary:{g('episodes_summarized')} "
            f"GI:{g('gi_artifacts_generated')}(+{g('gi_failures')}f) "
            f"KG:{g('kg_artifacts_generated')}(+{g('kg_failures')}f) "
            f"cost:${g('total_stage_cost_usd', 0.0)}"
        )
