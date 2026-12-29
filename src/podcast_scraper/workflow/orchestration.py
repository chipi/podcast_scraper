"""Core workflow orchestration: main pipeline execution.

This module handles the main podcast scraping pipeline workflow.
Low MI (radon): see docs/ci/CODE_QUALITY_TRENDS.md § Low-MI modules.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    TYPE_CHECKING,
)

from .. import (
    config,
    models,
)

if TYPE_CHECKING:
    from ..models import Episode, TranscriptionJob
else:
    Episode = models.Episode  # type: ignore[assignment]
    TranscriptionJob = models.TranscriptionJob  # type: ignore[assignment]
from .. import stage_hooks
from ..providers.capabilities import get_provider_capabilities, is_local_provider
from ..rss import (
    extract_episode_description as _extract_episode_description_rss,
)
from ..utils.log_redaction import format_exception_for_log, redact_for_log
from . import apply_overrides
from .episode_processor import (
    _unsupported_language_skip_reason,
    process_episode_download as _process_episode_download_original,
    transcribe_media_to_text as _transcribe_media_to_text_original,
)


def _feed_language_refusal(cfg: config.Config) -> Optional[str]:
    """Why this whole feed is refused before any download, or ``None`` to proceed (#2283).

    The feed's resolved language — operator override, else its declared ``<language>`` — must be
    a recognised ISO code that the registry enables. No language is refused, never assumed
    English. Same rule and same sentence as the backstop inside transcription.
    """
    return _unsupported_language_skip_reason(cfg)


def extract_episode_description(item):  # noqa: F811
    """Extract episode description; workflow package may be patched in tests."""
    import sys
    from unittest.mock import Mock

    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, "extract_episode_description"):
        func = getattr(_workflow_pkg, "extract_episode_description")
        if isinstance(func, Mock) or func is not extract_episode_description:
            return func(item)
    return _extract_episode_description_rss(item)


from ..monitor.status import maybe_update_pipeline_status
from ..summarization.factory import (
    create_summarization_provider as _create_summarization_provider_factory,
)
from ..transcription.factory import (
    create_transcription_provider as _create_transcription_provider_factory,
)


def _create_speaker_detector_factory(cfg: config.Config) -> Optional[Any]:
    """The speaker stage's detector for ``cfg``, or None when no speaker stage is installed."""
    return stage_hooks.create_speaker_detector(cfg)


# Re-export factory functions for testability
create_summarization_provider = _create_summarization_provider_factory
create_speaker_detector = _create_speaker_detector_factory
create_transcription_provider = _create_transcription_provider_factory
from . import helpers as wf_helpers, metrics, stages as wf_stages


def _get_factory_function(factory_name: str, default_factory: Any) -> Any:
    """Get factory function; workflow package may be patched in tests.

    This allows tests to inject mock factory functions by patching
    the workflow module's factory function attributes.

    Args:
        factory_name: Name of the factory function (e.g., "create_transcription_provider")
        default_factory: Default factory function to use if no mock is found

    Returns:
        Factory function to use (either mock or default)
    """
    import sys
    from unittest.mock import Mock

    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, factory_name):
        func = getattr(_workflow_pkg, factory_name)
        if isinstance(func, Mock) or func is not default_factory:
            return func
    return default_factory


def _create_transcription_provider(
    cfg: config.Config,
) -> Optional[Any]:
    """Create and initialize transcription provider if needed.

    Args:
        cfg: Configuration object

    Returns:
        Transcription provider instance or None if not needed

    Raises:
        Exception: If provider initialization fails (fail-fast)
    """
    if not (cfg.transcribe_missing and not cfg.dry_run):
        return None

    try:
        factory_func = _get_factory_function(
            "create_transcription_provider", _create_transcription_provider_factory
        )
        # A clip-only stage needs the DGX provider ITSELF. Neither the coverage-gated nor the
        # fallback-chain wrapper forwards ``transcribe_clip`` (deliberately: under failover the
        # primary may be the dead endpoint and every clip would wait out its timeout), and
        # ``_clip_call_of`` answers a wrapper with one INFO line and no repair -- so the stage
        # would skip every window and exit 0.
        clip_only = cfg.pipeline_stage in config.STAGES_CALLING_ASR_CLIPS_ONLY
        provider = factory_func(cfg, _wrap_fallback=False) if clip_only else factory_func(cfg)
        provider.initialize()
        if clip_only and not callable(getattr(provider, "transcribe_clip", None)):
            raise RuntimeError(
                f"pipeline_stage={cfg.pipeline_stage} needs a transcription provider with "
                f"transcribe_clip; {type(provider).__name__} has none, so every flagged window "
                "would be skipped and the run would still exit 0."
            )
        logger.debug(
            "Transcription provider initialized: %s",
            type(provider).__name__,
        )
        return provider
    except Exception as exc:
        # A stage that never calls a transcription PROVIDER must not die because one could not
        # be built. ``relabel_only`` and ``rediarize_only`` set transcribe_missing=true purely
        # so the episode reaches the transcription stage and gets intercepted; they consume the
        # provider only as the OPTIONAL formatter argument of ``_format_transcript_if_needed``
        # (whose signature defaults it to None). Raising here made both stages unusable on the
        # default cloud profile with "Deepgram API key required" — a credential they cannot use
        # — which is the same barrier the config validator was fixed for. Two gates, one cause.
        if str(getattr(cfg, "pipeline_stage", "") or "") in config.STAGES_THAT_NEVER_TRANSCRIBE:
            logger.warning(
                "Transcription provider could not be initialized (%s), but pipeline_stage=%s "
                "never calls one — continuing without it. Screenplay formatting falls back to "
                "the provider-independent path.",
                format_exception_for_log(exc),
                cfg.pipeline_stage,
            )
            return None
        logger.error(
            "Failed to initialize transcription provider: %s",
            format_exception_for_log(exc),
        )
        # Fail fast - provider initialization should succeed
        raise


def _create_speaker_detector(
    cfg: config.Config,
) -> Optional[Any]:
    """Create and initialize speaker detector if needed.

    Args:
        cfg: Configuration object

    Returns:
        Speaker detector instance or None if not needed

    Raises:
        Exception: If provider initialization fails (fail-fast)
    """
    if not (cfg.auto_speakers and not cfg.dry_run):
        return None

    try:
        factory_func = _get_factory_function(
            "create_speaker_detector", _create_speaker_detector_factory
        )
        detector = factory_func(cfg)
        if detector is None:
            return None
        detector.initialize()
        logger.debug(
            "Speaker detector initialized: %s",
            type(detector).__name__,
        )
        # Warm up Ollama models if using Ollama provider (loads models before real work)
        if hasattr(detector, "warmup"):
            try:
                detector.warmup(timeout_s=600)  # 10 minute timeout for first load
                logger.debug("Ollama speaker detection models warmed up")
            except Exception as exc:
                logger.warning(
                    "Failed to warm up Ollama speaker detection models: %s",
                    format_exception_for_log(exc),
                )
                # Don't fail - models will load on first use, just slower
        return detector
    except Exception as exc:
        logger.error(
            "Failed to initialize speaker detector: %s",
            format_exception_for_log(exc),
        )
        # Fail fast - provider initialization should succeed
        raise


def _create_summarization_provider(
    cfg: config.Config,
) -> Optional[Any]:
    """Create and initialize summarization provider if needed.

    Args:
        cfg: Configuration object

    Returns:
        Summarization provider instance or None if not needed

    Raises:
        ImportError: If dependencies are missing when generate_summaries=True
        RuntimeError: If provider initialization fails when generate_summaries=True
    """
    if not (cfg.generate_summaries and not cfg.dry_run):
        return None

    try:
        factory_func = _get_factory_function(
            "create_summarization_provider", _create_summarization_provider_factory
        )
        provider = factory_func(cfg)
        provider.initialize()
        logger.debug(
            "Summarization provider initialized: %s",
            type(provider).__name__,
        )
        # Warm up Ollama models if using Ollama provider (loads models before real work)
        if hasattr(provider, "warmup"):
            try:
                provider.warmup(timeout_s=600)  # 10 minute timeout for first load
                logger.debug("Ollama summarization models warmed up")
            except Exception as exc:
                logger.warning(
                    "Failed to warm up Ollama summarization models: %s",
                    format_exception_for_log(exc),
                )
                # Don't fail - models will load on first use, just slower
        # RFC-089 (not in this repository) #5: wrap with cloud-fallback if degradation_policy
        # declares one.
        from ..summarization.fallback import (
            log_fallback_chain_preflight,
            wrap_with_fallback_if_configured,
        )

        # #23: prove the ladder can actually be BUILT, here, once, at the start of the run.
        # The tiers are constructed lazily on first failure, so without this their health is
        # only discovered during an outage — the one moment nobody wants to discover it. On
        # 2026-08-16 an 11-profile ladder pointed entirely at a `deepseek` tier that could not
        # be built for want of a key; it logged the failure and recovered nothing.
        log_fallback_chain_preflight(cfg, stage="summary")

        provider = wrap_with_fallback_if_configured(provider, cfg)
        return provider
    except ImportError as e:
        # Fail fast when generate_summaries=True - dependencies must be available
        error_msg = (
            f"Summarization dependencies not available but generate_summaries=True: {e}. "
            "Install ML dependencies or set generate_summaries=False."
        )
        logger.error("%s", redact_for_log(error_msg))
        raise RuntimeError(redact_for_log(error_msg)) from e
    except Exception as e:
        # Fail fast - provider initialization must succeed when generate_summaries=True
        error_msg = (
            f"Failed to initialize summarization provider (generate_summaries=True): {e}. "
            "Cannot proceed with summarization."
        )
        logger.error("%s", redact_for_log(error_msg))
        raise RuntimeError(redact_for_log(error_msg)) from e


def _create_all_providers(
    cfg: config.Config,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Create all providers needed for the pipeline.

    Args:
        cfg: Configuration object

    Returns:
        Tuple of (transcription_provider, speaker_detector, summary_provider)
        Each may be None if not needed

    Raises:
        Exception: If any required provider initialization fails
    """
    transcription_provider = _create_transcription_provider(cfg)
    speaker_detector = _create_speaker_detector(cfg)
    summary_provider = _create_summarization_provider(cfg)
    return transcription_provider, speaker_detector, summary_provider


def _log_provider_ownership(
    cfg: config.Config,
    transcription_provider: Optional[Any],
    speaker_detector: Optional[Any],
    summary_provider: Optional[Any],
) -> None:
    """Log provider ownership for each capability at run start.

    Args:
        cfg: Configuration object
        transcription_provider: Optional transcription provider instance
        speaker_detector: Optional speaker detector instance
        summary_provider: Optional summarization provider instance
    """
    # Determine transcription provider and location using capabilities
    if cfg.transcribe_missing and transcription_provider is not None:
        transcription_caps = get_provider_capabilities(transcription_provider)
        transcription_location = "local" if is_local_provider(transcription_provider) else "api"
        transcription_str = f"{transcription_caps.provider_name}({transcription_location})"
    else:
        transcription_str = "disabled"

    # Determine summarization provider and location using capabilities
    if cfg.generate_summaries and summary_provider is not None:
        summary_caps = get_provider_capabilities(summary_provider)
        summarization_location = "local" if is_local_provider(summary_provider) else "api"
        summarization_str = f"{summary_caps.provider_name}({summarization_location})"
    else:
        summarization_str = "disabled"

    # Determine entities (speaker detection) provider and location using capabilities
    if cfg.auto_speakers and speaker_detector is not None:
        speaker_caps = get_provider_capabilities(speaker_detector)
        entities_location = "local" if is_local_provider(speaker_detector) else "api"
        entities_str = f"{speaker_caps.provider_name}({entities_location})"
    else:
        entities_str = "disabled"

    # Determine diarization (part of transcription when screenplay enabled)
    if (
        cfg.transcribe_missing
        and cfg.screenplay
        and cfg.screenplay_num_speakers
        and cfg.screenplay_num_speakers > 0
    ):
        # Diarization is handled by transcription provider
        if transcription_provider is not None:
            transcription_caps = get_provider_capabilities(transcription_provider)
            diarization_location = "local" if is_local_provider(transcription_provider) else "api"
            diarization_str = f"{transcription_caps.provider_name}({diarization_location})"
        else:
            diarization_str = "none"
    else:
        diarization_str = "none"

    parts = [
        f"ownership: transcription={transcription_str}, "
        f"summarization={summarization_str}, "
        f"entities={entities_str}, "
        f"diarization={diarization_str}"
    ]
    if getattr(cfg, "generate_gi", False) and getattr(cfg, "gi_require_grounding", True):
        parts.append(
            "gil_evidence: quote=%s entail=%s"
            % (
                getattr(cfg, "quote_extraction_provider", "transformers"),
                getattr(cfg, "entailment_provider", "transformers"),
            )
        )
    logger.info(" | ".join(parts))


def _log_episode_metrics(
    episode_id: str,
    episode_number: Optional[int],
    pipeline_metrics: metrics.Metrics,
    cfg: config.Config,
    audio_sec: Optional[float] = None,
    transcribe_sec: Optional[float] = None,
    summary_sec: Optional[float] = None,
    retries: int = 0,
    rate_limit_sleep_sec: float = 0.0,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    estimated_cost: Optional[float] = None,
) -> None:
    """Log standardized per-episode metrics for provider comparison.

    All episodes log the same structure with null values for missing data,
    ensuring parsers don't need to branch.

    Log fields are read from the merged in-memory row after ``update_episode_metrics``,
    so a later call (e.g. after summarization) still shows audio/transcribe set earlier
    (e.g. transcript cache hit with ``transcribe_sec=0``).

    Args:
        episode_id: Unique episode identifier
        episode_number: Episode number/index (optional)
        pipeline_metrics: Metrics collector
        cfg: Configuration object (for cost calculation)
        audio_sec: Audio duration in seconds
        transcribe_sec: Transcription time in seconds
        summary_sec: Summarization time in seconds
        retries: Number of retries
        rate_limit_sleep_sec: Time spent sleeping due to rate limits
        prompt_tokens: Input tokens
        completion_tokens: Output tokens
        estimated_cost: Estimated cost in USD
    """
    # Update metrics storage
    if pipeline_metrics is not None:
        pipeline_metrics.update_episode_metrics(
            episode_id=episode_id,
            audio_sec=audio_sec,
            transcribe_sec=transcribe_sec,
            summary_sec=summary_sec,
            retries=retries,
            rate_limit_sleep_sec=rate_limit_sleep_sec,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost=estimated_cost,
        )

    row = (
        pipeline_metrics.lookup_episode_metrics(episode_id)
        if pipeline_metrics is not None
        else None
    )

    # Format values for logging (merged row when available)
    episode_number_str = str(episode_number) if episode_number is not None else "?"
    if row is not None:
        audio_str = f"{row.audio_sec:.1f}" if row.audio_sec is not None else "null"
        transcribe_str = f"{row.transcribe_sec:.1f}" if row.transcribe_sec is not None else "null"
        summary_str = f"{row.summary_sec:.1f}" if row.summary_sec is not None else "null"
        retries_str = str(row.retries)
        rate_limit_str = (
            f"{row.rate_limit_sleep_sec:.1f}" if row.rate_limit_sleep_sec > 0 else "null"
        )
        prompt_tokens_str = str(row.prompt_tokens) if row.prompt_tokens is not None else "null"
        completion_tokens_str = (
            str(row.completion_tokens) if row.completion_tokens is not None else "null"
        )
        cost_str = f"{row.estimated_cost:.4f}" if row.estimated_cost is not None else "null"
    else:
        audio_str = f"{audio_sec:.1f}" if audio_sec is not None else "null"
        transcribe_str = f"{transcribe_sec:.1f}" if transcribe_sec is not None else "null"
        summary_str = f"{summary_sec:.1f}" if summary_sec is not None else "null"
        retries_str = str(retries)
        rate_limit_str = f"{rate_limit_sleep_sec:.1f}" if rate_limit_sleep_sec > 0 else "null"
        prompt_tokens_str = str(prompt_tokens) if prompt_tokens is not None else "null"
        completion_tokens_str = str(completion_tokens) if completion_tokens is not None else "null"
        cost_str = f"{estimated_cost:.4f}" if estimated_cost is not None else "null"

    logger.info(
        f"[{episode_number_str}] episode_metrics: "
        f"audio_sec={audio_str}, "
        f"transcribe_sec={transcribe_str}, "
        f"summary_sec={summary_str}, "
        f"retries={retries_str}, "
        f"rate_limit_sleep_sec={rate_limit_str}, "
        f"prompt_tokens={prompt_tokens_str}, "
        f"completion_tokens={completion_tokens_str}, "
        f"estimated_cost={cost_str}"
    )


def _log_episode_results(
    pipeline_metrics: metrics.Metrics, episodes: List[Episode]  # type: ignore[valid-type]
) -> None:
    """Log episode processing results at run end.

    Args:
        pipeline_metrics: Metrics collector with episode statuses
        episodes: List of episodes processed
    """
    total_episodes = len(episodes)
    ok_count = 0
    failed_count = 0
    skipped_count = 0

    # Count statuses from episode_statuses if available
    if hasattr(pipeline_metrics, "episode_statuses") and pipeline_metrics.episode_statuses:
        for status in pipeline_metrics.episode_statuses:
            if status.status == "ok":
                ok_count += 1
            elif status.status == "failed":
                failed_count += 1
            elif status.status == "skipped":
                skipped_count += 1
        # Use episode_statuses count as authoritative total if available
        total_episodes = len(pipeline_metrics.episode_statuses)
    else:
        # Fallback: estimate from metrics
        # This is less accurate but better than nothing
        ok_count = (
            pipeline_metrics.transcripts_downloaded + pipeline_metrics.transcripts_transcribed
        )
        skipped_count = pipeline_metrics.episodes_skipped_total
        failed_count = pipeline_metrics.errors_total
        # Adjust total if we're using fallback and episodes list is empty
        if total_episodes == 0:
            total_episodes = ok_count + skipped_count + failed_count

    logger.info(
        f"result: episodes={total_episodes} ok={ok_count} "
        f"failed={failed_count} skipped={skipped_count}"
    )


def _log_effective_parallelism(cfg: config.Config, summary_provider: Optional[Any]) -> None:
    """Log effective parallelism for all pipeline stages in one line (Issue #380).

    Args:
        cfg: Configuration object
        summary_provider: Optional summary provider instance (for device detection)
    """
    transcription_configured = cfg.transcription_parallelism
    transcription_effective = (
        1 if cfg.transcription_provider == "whisper" else transcription_configured
    )
    if transcription_effective != transcription_configured:
        trans_part = (
            f"transcribe=effective={transcription_effective} "
            f"(configured={transcription_configured}, {cfg.transcription_provider})"
        )
    else:
        trans_part = f"transcribe={transcription_effective}"

    proc_part = f"processing={cfg.processing_parallelism}"

    if cfg.generate_summaries:
        model_device = "cpu"  # Default
        if cfg.summarization_device:
            model_device = cfg.summarization_device.lower()
        elif summary_provider:
            if hasattr(summary_provider, "_map_model") and summary_provider._map_model:
                if hasattr(summary_provider._map_model, "device"):
                    model_device = summary_provider._map_model.device
            elif hasattr(summary_provider, "_reduce_model") and summary_provider._reduce_model:
                if hasattr(summary_provider._reduce_model, "device"):
                    model_device = summary_provider._reduce_model.device
            elif cfg.summary_device:
                model_device = cfg.summary_device
            elif hasattr(summary_provider, "device"):
                model_device = summary_provider.device

        serialization_reasons = []
        if model_device in ("mps", "cuda"):
            if cfg.mps_exclusive:
                serialization_reasons.append("mps_exclusive")
            if summary_provider and hasattr(summary_provider, "_map_model"):
                if hasattr(summary_provider._map_model, "_summarize_lock"):
                    serialization_reasons.append("tokenizer_lock")
        serialization_suffix = (
            f" serialized=({', '.join(serialization_reasons)})" if serialization_reasons else ""
        )

        if model_device == "cpu":
            max_workers_limit = (
                cfg.summary_max_workers_cpu if cfg.summary_max_workers_cpu is not None else 4
            )
            estimated_workers = min(cfg.summary_batch_size or 1, max_workers_limit)
        elif model_device in ("mps", "cuda"):
            max_workers_limit = (
                cfg.summary_max_workers_gpu if cfg.summary_max_workers_gpu is not None else 2
            )
            estimated_workers = min(max_workers_limit, cfg.summary_batch_size or 1)
        else:
            estimated_workers = 1
        sum_part = (
            f"summary_workers={estimated_workers} device={model_device}{serialization_suffix}"
        )
    else:
        sum_part = "summary=N/A (summarization disabled)"

    logger.info(
        "parallelism: download=%s %s %s %s",
        cfg.workers,
        trans_part,
        proc_part,
        sum_part,
    )


def create_speaker_detector(cfg: config.Config):  # type: ignore[no-redef]  # noqa: F811
    """Create speaker detector, using re-exported version if available (for testability).

    This wrapper allows tests to patch podcast_scraper.workflow.create_speaker_detector
    and have it work even though workflow.py imports the function directly.
    """
    import sys
    from unittest.mock import Mock

    # Check if package has re-exported (patched) version
    # Use explicit package name since workflow.py is loaded dynamically
    # and __package__ might not be set correctly
    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, "create_speaker_detector"):
        func = getattr(_workflow_pkg, "create_speaker_detector")
        # If it's a Mock (patched), use it
        if isinstance(func, Mock):
            return func(cfg)
        # If it's different from factory (but not this wrapper), use it
        # (handles case where re-export points to a different function)
        if func is not _create_speaker_detector_factory and func is not create_speaker_detector:
            return func(cfg)
    # Otherwise use factory directly
    return _create_speaker_detector_factory(cfg)


def create_transcription_provider(cfg: config.Config):  # type: ignore[no-redef]  # noqa: F811
    """Create transcription provider, using re-exported version if available (for testability).

    This wrapper allows tests to patch podcast_scraper.workflow.create_transcription_provider
    and have it work even though workflow.py imports the function directly.
    """
    import sys
    from unittest.mock import Mock

    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, "create_transcription_provider"):
        func = getattr(_workflow_pkg, "create_transcription_provider")
        if isinstance(func, Mock):
            return func(cfg)
        if (
            func is not _create_transcription_provider_factory
            and func is not create_transcription_provider
        ):
            return func(cfg)
    return _create_transcription_provider_factory(cfg)


def transcribe_media_to_text(*args, **kwargs):  # noqa: F811
    """Transcribe media to text, using re-exported version if available (for testability).

    This wrapper allows tests to patch podcast_scraper.workflow.transcribe_media_to_text
    and have it work even though workflow.py imports the function directly.
    """
    import sys
    from unittest.mock import Mock

    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, "transcribe_media_to_text"):
        func = getattr(_workflow_pkg, "transcribe_media_to_text")
        if isinstance(func, Mock):
            return func(*args, **kwargs)
        if func is not _transcribe_media_to_text_original and func is not transcribe_media_to_text:
            return func(*args, **kwargs)
    return _transcribe_media_to_text_original(*args, **kwargs)


def process_episode_download(*args, **kwargs):  # noqa: F811
    """Process episode download, using re-exported version if available (for testability).

    This wrapper allows tests to patch podcast_scraper.workflow.process_episode_download
    and have it work even though workflow.py imports the function directly.
    """
    import sys
    from unittest.mock import Mock

    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, "process_episode_download"):
        func = getattr(_workflow_pkg, "process_episode_download")
        if isinstance(func, Mock):
            return func(*args, **kwargs)
        if func is not _process_episode_download_original and func is not process_episode_download:
            return func(*args, **kwargs)
    return _process_episode_download_original(*args, **kwargs)


logger = logging.getLogger(__name__)

# Module-level registry for preloaded MLProvider instance
# This allows factories to reuse the same instance across capabilities
_preloaded_ml_provider: Optional[Any] = None
_preloaded_ml_provider_lock = threading.Lock()

# GitHub #539: defer tearing down the shared ML singleton between multi-feed iterations
# so Whisper / torch are not reloaded in a poisoned HF state after feed 1.
_multi_feed_defer_preloaded_ml_cleanup: bool = False


def begin_multi_feed_ml_batch() -> None:
    """Signal that sequential ``run_pipeline`` calls share one ML preload lifecycle (#539)."""
    global _multi_feed_defer_preloaded_ml_cleanup
    _multi_feed_defer_preloaded_ml_cleanup = True


def end_multi_feed_ml_batch() -> None:
    """End multi-feed batch: teardown shared ML singleton and reset defer flag."""
    global _multi_feed_defer_preloaded_ml_cleanup
    try:
        finalize_deferred_multi_feed_ml_cleanup()
    finally:
        _multi_feed_defer_preloaded_ml_cleanup = False


def multi_feed_ml_cleanup_deferred() -> bool:
    """True while ``run_pipeline`` should not unload the shared ML preload singleton."""
    return _multi_feed_defer_preloaded_ml_cleanup


def finalize_deferred_multi_feed_ml_cleanup() -> None:
    """Run ML singleton cleanup once after the last multi-feed ``run_pipeline`` (#539)."""
    global _preloaded_ml_provider
    with _preloaded_ml_provider_lock:
        if _preloaded_ml_provider is not None:
            try:
                _preloaded_ml_provider.cleanup()
            except Exception as e:
                logger.warning(
                    "Error cleaning up preloaded MLProvider after multi-feed batch: %s",
                    format_exception_for_log(e),
                )
            finally:
                _preloaded_ml_provider = None
    try:
        from .stages import setup as wf_setup

        wf_setup._preloaded_ml_provider = None
    except Exception:
        logger.debug("Could not sync setup preloaded ML pointer", exc_info=True)
    try:
        from ..providers.ml import extractive_qa

        extractive_qa.clear_qa_model_cache()
    except ImportError:
        pass


# Base timeout for thread joins (transcription / processing).
# Scaled up for large episode counts — see _thread_join_timeout().
_THREAD_JOIN_TIMEOUT_BASE = 600  # seconds
_THREAD_JOIN_TIMEOUT_PER_EPISODE = 120  # additional seconds per episode
_INTERIM_CHECKPOINT_COOLDOWN_SECONDS = 30.0


def _feed_url_for_cost_incident(feed: Any, cfg: config.Config) -> Optional[str]:
    from .cost_monitoring import feed_url_for_cost_incident

    return feed_url_for_cost_incident(feed, cfg)


def _incident_log_path_for_run(cfg: config.Config, effective_output_dir: str) -> str:
    """Resolve corpus incident log path for soft-cap policy rows (#804)."""
    from pathlib import Path

    explicit = (cfg.incident_log_path or "").strip()
    if explicit:
        return explicit
    return str(Path(effective_output_dir) / "corpus_incidents.jsonl")


def _thread_join_timeout(num_episodes: int, cfg: Optional[Any] = None) -> float:
    """Join timeout scaled by episode count, using the CONFIGURED per-episode ASR budget.

    ``_THREAD_JOIN_TIMEOUT_PER_EPISODE`` (120s) was calibrated for API Whisper, where "each
    episode can take 60-90s+". That is no longer the workload. Measured over 74 episodes of the
    2026-08-31 DGX batch: asr p50=496s, p90=706s, p99=1168s — so the allowance was **24% of the
    MEDIAN episode**, and the "Transcription thread did not finish within Ns" warning was
    guaranteed on any multi-episode feed rather than being a signal about anything.

    Nothing broke: the caller falls through to an unbounded ``join()``, so the run completes.
    But a warning that fires on every healthy batch is one nobody reads, and it was firing
    alongside the genuinely interesting ones.

    So the per-episode allowance now comes from ``transcription_timeout`` — the operator's own
    statement of how long ONE episode may take (default 1800s). If a single episode cannot
    exceed that, N episodes cannot exceed N times it, and the bound stays meaningful when the
    ASR backend changes. The hardcoded constant is the floor, so a config with the timeout
    disabled (``None``) keeps the old behaviour rather than collapsing to zero.

    Deliberately derived rather than re-hardcoded to a bigger number: a second independent
    constant would drift out of step with the timeout the same way this one drifted out of step
    with the ASR backend.
    """
    per_episode: float = float(_THREAD_JOIN_TIMEOUT_PER_EPISODE)
    configured = getattr(cfg, "transcription_timeout", None) if cfg is not None else None
    if isinstance(configured, (int, float)) and configured > 0:
        per_episode = max(per_episode, float(configured))
    return _THREAD_JOIN_TIMEOUT_BASE + max(0, num_episodes) * per_episode


def _join_worker_threads_before_cleanup(
    threads: "list[Optional[threading.Thread]]",
    num_episodes: int,
    cfg: Optional[Any] = None,
) -> None:
    """Join the pipeline's non-daemon worker threads, bounded-then-blocking.

    #1570/#1564: when an exception (e.g. ``CostCapExceeded``) unwinds out of Step 9, the Step-9
    ``finally`` releases the ProcessingProcessor into drain mode but the Step-9.5 join sits AFTER
    the try, so it is skipped — the exception races on to ``run_pipeline``'s provider cleanup,
    which resets the shared ``summary_provider``'s init flags WHILE the worker is still calling
    ``clean_transcript`` on it (the "not initialized" storm, 12x/52s). Calling this on the
    exception path joins the workers first, so the provider is cleaned up only once nothing can
    touch it. On the success path Step 9.5 already joins, so this is a no-op there. Mirrors the
    bounded-then-blocking pattern of Steps 9/9.5 so a slow drain logs before it blocks silently.
    """
    join_timeout = _thread_join_timeout(num_episodes, cfg)
    for thread in threads:
        if thread is None or not thread.is_alive():
            continue
        thread.join(timeout=join_timeout)
        if thread.is_alive():
            logger.warning(
                "%s did not finish within %ss on the exception-cleanup path; blocking until it "
                "exits so provider cleanup cannot race a live worker (#1570).",
                thread.name,
                join_timeout,
            )
            thread.join()


class _InterimCheckpointManager:
    """Best-effort, non-blocking checkpoint scheduler for index/topic clusters."""

    def __init__(self, cfg: config.Config, output_dir: str, pipeline_metrics: Any) -> None:
        self._cfg = cfg
        self._output_dir = output_dir
        self._pipeline_metrics = pipeline_metrics
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._watcher_thread: Optional[threading.Thread] = None
        self._index_thread: Optional[threading.Thread] = None
        self._index_pending = False
        self._cluster_pending = False
        self._cluster_requested = False
        self._last_index_started_at = 0.0
        self._last_cluster_started_at = 0.0
        self._last_seen_success_count = 0
        self._next_index_threshold = 0
        self._next_cluster_threshold = 0

        index_cfg = cfg.interim_index_checkpoint_every_episodes
        cluster_cfg = cfg.interim_topic_cluster_checkpoint_every_episodes
        self._index_interval = 25 if index_cfg is None else max(0, int(index_cfg))
        self._cluster_interval = 100 if cluster_cfg is None else max(0, int(cluster_cfg))
        from podcast_scraper.workflow import chain

        if chain.armed():
            # RFC-145 Decision 3: a chained run indexes once, in its index link; a checkpoint's
            # index child beside this process would be charged to the same memory limit.
            self._index_interval = self._cluster_interval = 0

        if self._index_interval > 0:
            self._next_index_threshold = self._index_interval
        if self._cluster_interval > 0:
            self._next_cluster_threshold = self._cluster_interval

    def is_enabled(self) -> bool:
        return getattr(self._cfg, "vector_search", False) and (
            self._index_interval > 0 or self._cluster_interval > 0
        )

    def start(self) -> None:
        if not self.is_enabled():
            return
        self._watcher_thread = threading.Thread(
            target=self._watch_success_progress,
            name="InterimCheckpointWatcher",
            daemon=True,
        )
        self._watcher_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._watcher_thread is not None:
            self._watcher_thread.join(timeout=2.0)
        if self._index_thread is not None:
            self._index_thread.join(timeout=5.0)
            if self._index_thread.is_alive():
                logger.warning("interim-checkpoint: index worker still running during shutdown")

    def _watch_success_progress(self) -> None:
        while not self._stop_event.is_set():
            success_count = int(getattr(self._pipeline_metrics, "transcripts_downloaded", 0)) + int(
                getattr(self._pipeline_metrics, "transcripts_transcribed", 0)
            )
            if success_count > self._last_seen_success_count:
                self._last_seen_success_count = success_count
                self._maybe_schedule_for_success_count(success_count)
            self._stop_event.wait(1.0)

    def _maybe_schedule_for_success_count(self, success_count: int) -> None:
        trigger_index = False
        trigger_cluster = False
        with self._lock:
            if self._index_interval > 0 and success_count >= self._next_index_threshold:
                trigger_index = True
                while self._next_index_threshold <= success_count:
                    self._next_index_threshold += self._index_interval
            if self._cluster_interval > 0 and success_count >= self._next_cluster_threshold:
                trigger_cluster = True
                while self._next_cluster_threshold <= success_count:
                    self._next_cluster_threshold += self._cluster_interval

        if trigger_index:
            self._enqueue_index(cluster_requested=False)
        if trigger_cluster:
            # Cluster checkpoints require an index refresh first.
            self._enqueue_index(cluster_requested=True)

    def _enqueue_index(self, cluster_requested: bool) -> None:
        now = time.monotonic()
        with self._lock:
            if cluster_requested:
                self._cluster_requested = True
            worker_running = self._index_thread is not None and self._index_thread.is_alive()
            in_cooldown = (now - self._last_index_started_at) < _INTERIM_CHECKPOINT_COOLDOWN_SECONDS
            if worker_running or in_cooldown:
                self._index_pending = True
                if cluster_requested:
                    self._cluster_pending = True
                logger.info(
                    "interim-checkpoint enqueue: kind=index pending=%s cluster_requested=%s",
                    True,
                    cluster_requested,
                )
                return
            self._last_index_started_at = now
            self._index_thread = threading.Thread(
                target=self._run_index_worker,
                name="InterimIndexCheckpoint",
                daemon=True,
            )
            self._index_thread.start()

    def _run_index_worker(self) -> None:
        cluster_requested = False
        index_ok = False
        self._pipeline_metrics.interim_index_checkpoint_attempts += 1
        started_at = time.perf_counter()
        try:
            from podcast_scraper.search.indexer import maybe_index_corpus

            with self._lock:
                cluster_requested = self._cluster_requested
            logger.info(
                "interim-checkpoint start: kind=index success_count=%s cluster_requested=%s",
                self._last_seen_success_count,
                cluster_requested,
            )
            maybe_index_corpus(self._output_dir, self._cfg)
            index_ok = True
            self._pipeline_metrics.interim_index_checkpoint_success += 1
        except Exception as exc:
            self._pipeline_metrics.interim_index_checkpoint_failures += 1
            logger.warning(
                "interim-checkpoint fail: kind=index error=%s",
                format_exception_for_log(exc),
            )
        finally:
            duration = time.perf_counter() - started_at
            self._pipeline_metrics.interim_index_checkpoint_seconds_total += duration
            logger.info(
                "interim-checkpoint finish: kind=index ok=%s seconds=%.3f",
                index_ok,
                duration,
            )

        if cluster_requested and index_ok:
            self._run_cluster_checkpoint()

        with self._lock:
            rerun_needed = self._index_pending
            rerun_cluster = self._cluster_pending
            self._index_pending = False
            self._cluster_pending = False
            self._cluster_requested = False
            if rerun_cluster:
                self._cluster_requested = True
        if rerun_needed and not self._stop_event.is_set():
            self._enqueue_index(cluster_requested=rerun_cluster)

    def _run_cluster_checkpoint(self) -> None:
        now = time.monotonic()
        if (now - self._last_cluster_started_at) < _INTERIM_CHECKPOINT_COOLDOWN_SECONDS:
            return
        self._last_cluster_started_at = now
        self._pipeline_metrics.interim_topic_cluster_checkpoint_attempts += 1
        started_at = time.perf_counter()
        try:
            logger.info(
                "interim-checkpoint start: kind=topic_cluster success_count=%s",
                self._last_seen_success_count,
            )
            _maybe_build_topic_clusters_after_index(
                self._output_dir,
                self._pipeline_metrics,
                threshold=getattr(self._cfg, "topic_cluster_threshold", None),
            )
            self._pipeline_metrics.interim_topic_cluster_checkpoint_success += 1
        except Exception as exc:
            self._pipeline_metrics.interim_topic_cluster_checkpoint_failures += 1
            logger.warning(
                "interim-checkpoint fail: kind=topic_cluster error=%s",
                format_exception_for_log(exc),
            )
        finally:
            duration = time.perf_counter() - started_at
            self._pipeline_metrics.interim_topic_cluster_checkpoint_seconds_total += duration
            logger.info(
                "interim-checkpoint finish: kind=topic_cluster seconds=%.3f",
                duration,
            )


def _both_providers_use_mps(
    cfg: config.Config, transcription_provider: Any, summary_provider: Any
) -> bool:
    """Check if both transcription and summarization stages use MPS (Issue #387).

    Updated to check stage-level device config (transcription_device, summarization_device)
    which override provider-specific devices. This allows CPU/GPU mix to regain overlap.

    Args:
        cfg: Configuration object
        transcription_provider: Transcription provider instance
        summary_provider: Summarization provider instance (can be None)

    Returns:
        True if both stages use MPS, False otherwise
    """
    # Check transcription stage device (Issue #387)
    # Stage-level device overrides provider-specific device
    transcription_uses_mps = False
    if cfg.transcription_device:
        # Stage-level device config takes precedence
        transcription_uses_mps = cfg.transcription_device.lower() == "mps"
    elif transcription_provider is not None:
        # Fallback to provider-specific device detection
        # Only local (ML) providers use MPS; API providers don't
        if is_local_provider(transcription_provider):
            # MLProvider uses _detect_whisper_device() method
            try:
                whisper_device = transcription_provider._detect_whisper_device()
                transcription_uses_mps = whisper_device == "mps"
            except Exception:
                # If method doesn't exist or fails, assume not MPS
                transcription_uses_mps = False
        else:
            # API providers don't use MPS (API-based)
            transcription_uses_mps = False

    # Short-circuit: if the transcription side already resolved to not-MPS
    # (post-#1145 transformers-v5 fix, Whisper local is coerced to CPU so
    # this is now the common case), skip the summarization probe. Avoids
    # emitting the #1180 fallback WARNING for a decision the function has
    # already made. Also brings the function back under the cognitive-
    # complexity budget.
    if not transcription_uses_mps:
        return False
    return _summarization_uses_mps(cfg, summary_provider)


def _summarization_uses_mps(cfg: config.Config, summary_provider: Any) -> bool:
    """Probe whether the summarization stage will run on MPS (Issue #387).

    Extracted from ``_both_providers_use_mps`` (see #1180 audit) so the parent
    stays under the cognitive-complexity budget; behaviour is unchanged.
    """
    # Check summarization stage device (Issue #387)
    # Stage-level device overrides provider-specific device
    summarization_uses_mps = False
    if cfg.summarization_device:
        # Stage-level device config takes precedence
        summarization_uses_mps = cfg.summarization_device.lower() == "mps"
    elif summary_provider is not None and cfg.generate_summaries:
        # Fallback to provider-specific device detection
        # Only local (ML) providers use MPS; API providers don't
        if is_local_provider(summary_provider):
            # MLProvider uses SummaryModel which has device attribute
            try:
                # First check if models are initialized and have device attribute
                if hasattr(summary_provider, "_map_model") and summary_provider._map_model:
                    if hasattr(summary_provider._map_model, "device"):
                        map_device = summary_provider._map_model.device
                        summarization_uses_mps = map_device == "mps"
                # Also check reduce_model if map_model not available
                elif hasattr(summary_provider, "_reduce_model") and summary_provider._reduce_model:
                    if hasattr(summary_provider._reduce_model, "device"):
                        reduce_device = summary_provider._reduce_model.device
                        summarization_uses_mps = reduce_device == "mps"
                # Fallback: check summary_device from config
                if not summarization_uses_mps and cfg.summary_device:
                    summarization_uses_mps = cfg.summary_device == "mps"
                # Final fallback: auto-detect if MPS is available (when device not explicitly set).
                # #1180 gap 5: models may be unloaded at pipeline setup time, so we cannot query
                # their actual device. Assuming MPS-when-available prevents crashes but silently
                # over-serializes when the provider will resolve to CPU. Log a WARNING so the
                # operator can trace a low processing_overlap_ratio back to this decision.
                if not summarization_uses_mps and not cfg.summary_device:
                    try:
                        import torch

                        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                            summarization_uses_mps = True
                            logger.warning(
                                "MPS-exclusive check: summarization provider models "
                                "unloaded at setup time; falling back to "
                                "torch.backends.mps.is_available()=True. If the provider "
                                "will actually run on CPU, this over-serializes and disables "
                                "audio↔LLM overlap. Set cfg.summarization_device or "
                                "cfg.summary_device explicitly, or cfg.mps_exclusive=False, "
                                "to override. See #1180 audit."
                            )
                    except ImportError:
                        summarization_uses_mps = False
            except Exception:
                # If attributes don't exist or fail, check config
                if cfg.summary_device:
                    summarization_uses_mps = cfg.summary_device == "mps"
                # Final fallback: auto-detect if MPS is available (see #1180 gap 5 comment
                # above — the same over-serialize / silent-overlap-loss risk applies here).
                elif not cfg.summary_device:
                    try:
                        import torch

                        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                            summarization_uses_mps = True
                            logger.warning(
                                "MPS-exclusive check: summarization provider raised while "
                                "probing model device; falling back to "
                                "torch.backends.mps.is_available()=True. See #1180 audit."
                            )
                    except ImportError:
                        summarization_uses_mps = False

    return summarization_uses_mps


class _FeedMetadata(NamedTuple):
    """Feed metadata for metadata generation."""

    description: Optional[str]
    image_url: Optional[str]
    last_updated: Optional[datetime]


class _HostDetectionResult(NamedTuple):
    """Result of host detection and pattern analysis."""

    cached_hosts: Set[str]
    heuristics: Optional[Dict[str, Any]]
    speaker_detector: Any = None  # Stage 3: Optional SpeakerDetector instance


class _TranscriptionResources(NamedTuple):
    """Resources needed for transcription."""

    transcription_provider: Any  # Stage 2: TranscriptionProvider instance
    temp_dir: Optional[str]
    transcription_jobs: List[TranscriptionJob]  # type: ignore[valid-type]
    transcription_jobs_lock: Optional[threading.Lock]
    saved_counter_lock: Optional[threading.Lock]


class _ProcessingJob(NamedTuple):
    """Job for processing (metadata/summarization) stage."""

    episode: Episode  # type: ignore[valid-type]
    transcript_path: str
    transcript_source: Literal["direct_download", "whisper_transcription"]
    detected_names: Optional[List[str]]
    whisper_model: Optional[str]


class _ProcessingResources(NamedTuple):
    """Resources needed for processing stage."""

    processing_jobs: List[_ProcessingJob]
    processing_jobs_lock: Optional[threading.Lock]
    processing_complete_event: Optional[threading.Event]


def _setup_pipeline_environment(
    cfg: config.Config,
) -> Tuple[str, Optional[str], Optional[str], Any]:
    """Initialize pipeline environment and metrics.

    Args:
        cfg: Configuration object

    Returns:
        Tuple of (effective_output_dir, run_suffix, full_config_string, pipeline_metrics)
    """
    # Initialize ML environment variables (suppress progress bars, etc.)
    wf_stages.setup.initialize_ml_environment()

    # Set reproducibility seeds if configured (Issue #429)
    wf_stages.setup.set_reproducibility_seeds(cfg)

    # Apply configurable HTTP retry policy from Config
    from ..rss.downloader import configure_downloader
    from ..rss.http_policy import configure_http_policy

    configure_downloader(
        http_retry_total=cfg.http_retry_total,
        http_backoff_factor=cfg.http_backoff_factor,
        rss_retry_total=cfg.rss_retry_total,
        rss_backoff_factor=cfg.rss_backoff_factor,
    )
    configure_http_policy(
        rss_url=cfg.rss_url or "",
        host_request_interval_ms=cfg.host_request_interval_ms,
        host_max_concurrent=cfg.host_max_concurrent,
        circuit_breaker_enabled=cfg.circuit_breaker_enabled,
        circuit_breaker_failure_threshold=cfg.circuit_breaker_failure_threshold,
        circuit_breaker_window_seconds=cfg.circuit_breaker_window_seconds,
        circuit_breaker_cooldown_seconds=cfg.circuit_breaker_cooldown_seconds,
        circuit_breaker_scope=cfg.circuit_breaker_scope,
        rss_conditional_get=cfg.rss_conditional_get,
        rss_cache_dir=cfg.rss_cache_dir,
    )

    # Initialize metrics collector
    from . import metrics

    pipeline_metrics = metrics.Metrics()

    # The run budget is PROCESS-scoped, not per-feed: cli calls run_pipeline once per feed, and a
    # cap that reset here would be a per-feed cap wearing a per-run name — which is what let $48
    # through a $5 cap on 2026-08-18. configure_run_budget carries spend forward deliberately.
    from .run_budget import configure_run_budget

    configure_run_budget(cfg)

    # Setup pipeline environment
    effective_output_dir, run_suffix, full_config_string = (
        wf_stages.setup.setup_pipeline_environment(cfg)
    )

    return effective_output_dir, run_suffix, full_config_string, pipeline_metrics


def _setup_jsonl_emitter(
    cfg: config.Config,
    effective_output_dir: str,
    pipeline_metrics: Any,
) -> Optional[Any]:
    """Initialize JSONL emitter if enabled.

    Args:
        cfg: Configuration object
        effective_output_dir: Output directory path
        pipeline_metrics: Metrics collector

    Returns:
        JSONL emitter instance or None if disabled
    """
    if not cfg.jsonl_metrics_enabled:
        return None

    from .jsonl_emitter import JSONLEmitter

    jsonl_path = cfg.jsonl_metrics_path
    if jsonl_path is None:
        jsonl_path = os.path.join(effective_output_dir, "run.jsonl")
    jsonl_emitter = JSONLEmitter(
        pipeline_metrics,
        jsonl_path,
        echo_stdout=cfg.jsonl_metrics_echo_stdout,
    )
    jsonl_emitter.__enter__()
    jsonl_emitter.emit_run_started(cfg, run_id=cfg.run_id)
    return jsonl_emitter


def _fetch_and_prepare_episodes(
    cfg: config.Config,
    pipeline_metrics: Any,
) -> Tuple[Any, Any, Any, List[Episode]]:  # type: ignore[valid-type]
    """Fetch RSS feed and prepare episodes with status initialization.

    Args:
        cfg: Configuration object
        pipeline_metrics: Metrics collector

    Returns:
        Tuple of (feed, rss_bytes, feed_metadata, episodes)
    """
    # Step 2: Fetch and parse RSS feed (scraping stage)
    scraping_start = time.time()
    feed, rss_bytes = wf_stages.scraping.fetch_and_parse_feed(cfg)
    pipeline_metrics.record_stage("scraping", time.time() - scraping_start)

    # Step 3: Extract feed metadata (if metadata generation enabled)
    # Reuse RSS bytes from initial fetch to avoid duplicate network request
    feed_metadata = wf_stages.scraping.extract_feed_metadata_for_generation(cfg, feed, rss_bytes)

    # Step 4: Prepare episodes from RSS items (parsing stage)
    parsing_start = time.time()
    episodes = wf_stages.scraping.prepare_episodes_from_feed(feed, cfg)
    pipeline_metrics.episodes_scraped_total = len(episodes)
    pipeline_metrics.record_stage("parsing", time.time() - parsing_start)

    # Initialize episode statuses (Issue #391)
    if pipeline_metrics is not None:
        from ..rss.parser import extract_episode_published_date
        from .metadata_generation import generate_episode_id

        for episode in episodes:
            # Extract episode metadata for ID generation
            episode_guid = None
            episode_link = None
            episode_published_date = None
            episode_number = getattr(episode, "number", None)

            if hasattr(episode, "item") and episode.item is not None:
                # Extract GUID from RSS item
                guid_elem = episode.item.find("guid")
                if guid_elem is not None and guid_elem.text:
                    episode_guid = guid_elem.text.strip()
                # Extract link
                link_elem = episode.item.find("link")
                if link_elem is not None and link_elem.text:
                    episode_link = link_elem.text.strip()
                # Extract published date
                episode_published_date = extract_episode_published_date(episode.item)

            # Generate stable episode ID
            episode_id = generate_episode_id(
                feed_url=cfg.rss_url or "",
                episode_title=episode.title,
                episode_guid=episode_guid,
                published_date=episode_published_date,
                episode_link=episode_link,
                episode_number=episode_number,
            )

            # Create initial status entry (queued)
            pipeline_metrics.get_or_create_episode_status(
                episode_id=episode_id, episode_number=episode.idx
            )
            # Create initial metrics entry (to avoid warnings when updating later)
            pipeline_metrics.get_or_create_episode_metrics(
                episode_id=episode_id, episode_number=episode.idx
            )

    return feed, rss_bytes, feed_metadata, episodes


def _setup_logging_and_devices(
    cfg: config.Config,
    transcription_provider: Optional[Any],
    speaker_detector: Optional[Any],
    summary_provider: Optional[Any],
    pipeline_metrics: Any,
) -> None:
    """Log provider configuration and record device usage.

    Args:
        cfg: Configuration object
        transcription_provider: Optional transcription provider
        speaker_detector: Optional speaker detector
        summary_provider: Optional summarization provider
        pipeline_metrics: Metrics collector
    """
    # Step 1.7: Log effective parallelism configuration (Issue #380)
    _log_effective_parallelism(cfg, summary_provider)

    # Step 1.7.5: Log provider ownership for each capability
    _log_provider_ownership(cfg, transcription_provider, speaker_detector, summary_provider)

    # Step 1.8: Record device usage per stage (Issue #387)
    if transcription_provider is not None:
        # Get transcription device (stage-level config takes precedence)
        if cfg.transcription_device:
            transcription_device = cfg.transcription_device.lower()
        elif hasattr(transcription_provider, "_detect_whisper_device"):
            try:
                transcription_device = transcription_provider._detect_whisper_device()
            except Exception:
                transcription_device = "unknown"
        else:
            transcription_device = cfg.whisper_device or "auto"
        pipeline_metrics.record_transcription_device(transcription_device)
        logger.debug("Transcription device: %s", transcription_device)

    if summary_provider is not None and cfg.generate_summaries:
        # Get summarization device (stage-level config takes precedence)
        if cfg.summarization_device:
            summarization_device = cfg.summarization_device.lower()
        elif hasattr(summary_provider, "_map_model") and summary_provider._map_model:
            if hasattr(summary_provider._map_model, "device"):
                summarization_device = summary_provider._map_model.device
            else:
                summarization_device = cfg.summary_device or "auto"
        else:
            summarization_device = cfg.summary_device or "auto"
        pipeline_metrics.record_summarization_device(summarization_device)
        logger.debug("Summarization device: %s", summarization_device)


def _create_run_manifest(
    cfg: config.Config,
    effective_output_dir: str,
) -> Optional[Any]:
    """Create and save run manifest if not in dry-run mode.

    Args:
        cfg: Configuration object
        effective_output_dir: Output directory path

    Returns:
        Run manifest object or None if dry-run or creation failed
    """
    if cfg.dry_run:
        return None

    try:
        from .run_manifest import create_run_manifest

        run_manifest = create_run_manifest(
            cfg=cfg,
            output_dir=effective_output_dir,
            run_id=cfg.run_id,
        )
        manifest_path = os.path.join(effective_output_dir, "run_manifest.json")
        run_manifest.save_to_file(manifest_path)
        return run_manifest
    except Exception as e:
        logger.warning("Failed to generate run manifest: %s", format_exception_for_log(e))
        return None


def _setup_pipeline_resources(
    cfg: config.Config,
    feed: Any,
    episodes: List[Episode],  # type: ignore[valid-type]
    effective_output_dir: str,
    transcription_provider: Optional[Any],
    speaker_detector: Optional[Any],
    pipeline_metrics: Any,
) -> Tuple[float, Any, Any, Any]:
    """Setup pipeline resources: host detection, transcription, and processing resources.

    Args:
        cfg: Configuration object
        feed: Parsed RSS feed object
        episodes: List of episodes
        effective_output_dir: Output directory path
        transcription_provider: Optional transcription provider
        speaker_detector: Optional speaker detector
        pipeline_metrics: Metrics collector

    Returns:
        Tuple of (normalizing_start, host_detection_result, transcription_resources, processing_resources)  # noqa: E501
    """
    # Step 5: Detect hosts and analyze patterns (if auto_speakers enabled)
    # This is part of normalizing stage
    maybe_update_pipeline_status(
        cfg,
        effective_output_dir,
        stage="speaker_detection",
        episode_total=len(episodes),
    )
    normalizing_start = time.time()
    host_detection_result = stage_hooks.feed_hosts(
        cfg, feed, episodes, pipeline_metrics, speaker_detector=speaker_detector
    )

    # Step 6: Setup transcription resources (Whisper model, temp dir)
    transcription_resources = wf_stages.transcription.setup_transcription_resources(
        cfg, effective_output_dir, transcription_provider=transcription_provider
    )

    # Step 6.5: Setup processing resources (metadata/summarization queue)
    processing_resources = wf_stages.processing.setup_processing_resources(cfg)

    return normalizing_start, host_detection_result, transcription_resources, processing_resources


def _cleanup_providers(
    transcription_resources: Optional[Any],
    summary_provider: Optional[Any],
) -> None:
    """Cleanup all providers to free memory and prevent leaks.

    This function is called in the finally block to ensure cleanup
    happens even if exceptions occur during processing.

    Args:
        transcription_resources: Transcription resources (may contain provider)
        summary_provider: Optional summarization provider
    """
    global _preloaded_ml_provider
    defer = multi_feed_ml_cleanup_deferred()
    with _preloaded_ml_provider_lock:
        pre_snapshot = _preloaded_ml_provider

    # Stage 2: Cleanup transcription provider (which handles model unloading)
    if (
        transcription_resources is not None
        and transcription_resources.transcription_provider is not None
    ):
        tp = transcription_resources.transcription_provider
        skip_tp = bool(defer and pre_snapshot is not None and tp is pre_snapshot)
        if not skip_tp:
            try:
                tp.cleanup()
                logger.debug("Cleaned up transcription provider")
            except Exception as e:
                logger.warning(
                    "Failed to cleanup transcription provider: %s",
                    format_exception_for_log(e),
                )

    # Stage 4: Cleanup preloaded MLProvider instance (skipped mid multi-feed batch; #539)
    with _preloaded_ml_provider_lock:
        if _preloaded_ml_provider is not None and not defer:
            try:
                _preloaded_ml_provider.cleanup()
            except Exception as e:
                logger.warning(
                    "Error cleaning up preloaded MLProvider: %s",
                    format_exception_for_log(e),
                )
            finally:
                _preloaded_ml_provider = None

    if summary_provider is not None:
        skip_sp = bool(defer and pre_snapshot is not None and summary_provider is pre_snapshot)
        if not skip_sp:
            try:
                summary_provider.cleanup()
                logger.debug("Cleaned up summarization provider")
            except Exception as e:
                logger.warning(
                    "Failed to cleanup summarization provider: %s",
                    format_exception_for_log(e),
                )

    # Note: spaCy model cache was removed. Models are managed by providers
    # and cleaned up via provider.cleanup() method above.


def _finalize_metrics_path(cfg: config.Config, effective_output_dir: str) -> Optional[str]:
    """Resolve metrics output path from config. Returns None if disabled."""
    if cfg.metrics_output is not None:
        return cfg.metrics_output if cfg.metrics_output else None
    return os.path.join(effective_output_dir, "metrics.json")


def _log_cost_summary_line(pipeline_metrics: Any) -> None:
    """Log a compact cost summary at end of run (#650).

    Emits ``LLM: $X.XX • Transcription: $Y.YY • Total: $Z.ZZ`` so every
    run's cost is visible on the console without needing to open
    ``metrics.json``. Silent when all three totals are zero (local-only
    runs or dry runs).
    """
    tr = float(getattr(pipeline_metrics, "llm_transcription_cost_usd", 0.0) or 0.0)
    llm = (
        float(getattr(pipeline_metrics, "llm_summarization_cost_usd", 0.0) or 0.0)
        + float(getattr(pipeline_metrics, "llm_speaker_detection_cost_usd", 0.0) or 0.0)
        + float(getattr(pipeline_metrics, "llm_cleaning_cost_usd", 0.0) or 0.0)
        + float(getattr(pipeline_metrics, "llm_gi_cost_usd", 0.0) or 0.0)
        + float(getattr(pipeline_metrics, "llm_kg_cost_usd", 0.0) or 0.0)
    )
    total = tr + llm
    if total == 0.0:
        return
    logger.info(
        "Run cost — LLM: $%.4f • Transcription: $%.4f • Total: $%.4f",
        llm,
        tr,
        total,
    )


def _emit_run_timing_event(pipeline_metrics: Any) -> None:
    """Ship the run's stage-time accounting to the event stream (#1888).

    The per-stage timings have always been collected, but they only ever reached
    ``run.json`` and ``metrics.json`` on the box — a VictoriaLogs query for
    ``run_duration_seconds`` / ``avg_gi_seconds`` over three days of production
    returned zero lines. Without them the "how much of wall-clock is the accelerator
    actually busy" question can only be eyeballed from one run's logs.

    Stages are reported as totals, not averages, because the ratio against
    ``run_duration_sec`` is the quantity of interest. ``unaccounted_sec`` is the
    residual — orchestration, queue waits, and anything not timed — and is the
    honest measure of how much of the run nothing is claiming.

    No machine label is attached on purpose. Which stage ran on the DGX vs a cloud
    endpoint is a property of the profile, and the run context stamped onto every
    event (#1874) already carries ``profile`` plus the per-stage providers, so the
    split is derivable at query time and stays correct for hybrid profiles. Baking a
    ``machine`` field in here would hardcode one profile's topology into every run.

    Best-effort: telemetry must never fail a run that otherwise succeeded.
    """
    try:
        m = pipeline_metrics.finish()

        def _total(avg_key: str, count_key: str) -> float:
            return round(float(m.get(avg_key) or 0.0) * int(m.get(count_key) or 0), 2)

        # Stages that issue model calls. On prod_dgx_full every one of these is the
        # DGX; on a cloud profile they are the vendor. Read with the run context.
        # Typed Any, not float: these are splatted into ``emit_event(**fields)``, whose
        # signature also declares real keyword params (sink/corpus_dir/logger/ts), so a
        # narrower value type makes mypy match them against those instead of **fields.
        model_stages: Dict[str, Any] = {
            "transcribe_sec_total": _total("avg_transcribe_seconds", "transcribe_count"),
            "summarize_sec_total": _total("avg_summarize_seconds", "summarize_count"),
            "cleaning_sec_total": _total("avg_cleaning_seconds", "cleaning_count"),
            "gi_sec_total": _total("avg_gi_seconds", "gi_count"),
            "kg_sec_total": _total("avg_kg_seconds", "kg_count"),
            "extract_names_sec_total": _total("avg_extract_names_seconds", "extract_names_count"),
        }
        # Stages that run on the box hosting the pipeline, whatever the profile.
        local_stages: Dict[str, Any] = {
            "download_media_sec_total": _total(
                "avg_download_media_seconds", "download_media_count"
            ),
            "vector_index_sec": round(float(m.get("vector_index_seconds") or 0.0), 2),
            "topic_cluster_sec": round(float(m.get("topic_cluster_seconds") or 0.0), 2),
            "corpus_delta_sec": round(float(m.get("corpus_delta_seconds") or 0.0), 2),
            "scraping_sec": round(float(m.get("time_scraping") or 0.0), 2),
            "parsing_sec": round(float(m.get("time_parsing") or 0.0), 2),
            "normalizing_sec": round(float(m.get("time_normalizing") or 0.0), 2),
            "writing_storage_sec": round(float(m.get("time_writing_storage") or 0.0), 2),
        }

        run_sec = round(float(m.get("run_duration_seconds") or 0.0), 2)
        model_sec = round(sum(model_stages.values()), 2)
        local_sec = round(sum(local_stages.values()), 2)
        episodes = int(m.get("episodes_scraped_total") or 0)

        # A "share of wall-clock" is only meaningful when the stages ran end-to-end. The
        # pipeline processes episodes on a pool (``processing=2`` by default), so on a
        # multi-episode run the per-stage seconds OVERLAP and their sum can exceed the
        # run's wall-clock. Emitting that ratio as a percentage produced
        # ``model_stage_share_pct: 203.1`` on prod (2026-08-31) — a number that cannot be
        # true and silently invited wrong conclusions about where time goes.
        #
        # So: report the share ONLY for single-episode runs, where it is exact, and always
        # report the concurrency-honest form — stage-seconds per wall-second, which is the
        # mean number of model stages in flight. 2.03 means "about two streams running",
        # not "203% of the run". ``episodes_in_run`` lets any consumer normalise itself.
        # ``== 1``, not ``<= 1``. episodes==0 means the count never got set (any path that
        # skips where episodes_scraped_total is assigned), i.e. UNKNOWN — and treating
        # unknown as single re-emits share_pct for a concurrent run, which is how the
        # meaningless 203%% was produced in the first place. Unknown must suppress it.
        single = episodes == 1
        share_pct = round(model_sec / run_sec * 100.0, 1) if (run_sec and single) else None
        concurrency = round(model_sec / run_sec, 2) if run_sec else None

        from ..obs.events import emit_event

        emit_event(
            "run_timing",
            logger=logger,
            run_duration_sec=run_sec,
            model_stage_sec_total=model_sec,
            local_stage_sec_total=local_sec,
            unaccounted_sec=(
                round(max(0.0, run_sec - model_sec - local_sec), 2) if single else None
            ),
            model_stage_share_pct=share_pct,
            mean_model_stage_concurrency=concurrency,
            episodes_in_run=episodes,
            # NAMED for what it actually divides by. ``episodes_scraped_total`` is the
            # SELECTED set (orchestration sets it to len(episodes)), skips included — so on
            # a run where most episodes skip, this understates per-episode cost by the skip
            # ratio. A field called ``per_episode`` reading low is exactly the plausible-
            # but-wrong number this event exists to stop producing; the name now states
            # which denominator was used.
            model_stage_sec_per_selected_episode=(
                round(model_sec / episodes, 2) if episodes else None
            ),
            episodes_scraped=m.get("episodes_scraped_total"),
            episodes_skipped=m.get("episodes_skipped_total"),
            **model_stages,
            **local_stages,
        )
    except Exception:  # noqa: BLE001 — telemetry must never break the run
        logger.debug("run_timing event not emitted", exc_info=True)


def _finalize_emit_and_save(
    jsonl_emitter: Optional[Any],
    pipeline_metrics: Any,
    metrics_path: Optional[str],
) -> Optional[str]:
    """Emit run_finished, save metrics, close JSONL emitter.

    Returns:
        Absolute path to metrics file if written successfully, else None.
    """
    _emit_run_timing_event(pipeline_metrics)
    if jsonl_emitter:
        try:
            jsonl_emitter.emit_run_finished()
        except Exception as e:
            logger.warning(
                "Failed to emit run_finished JSONL event: %s",
                format_exception_for_log(e),
            )
    written: Optional[str] = None
    if metrics_path:
        try:
            pipeline_metrics.save_to_file(metrics_path)
            written = os.path.abspath(metrics_path)
        except Exception as e:
            logger.warning(
                "Failed to save metrics to %s: %s",
                metrics_path,
                format_exception_for_log(e),
            )
    if jsonl_emitter:
        try:
            jsonl_emitter.__exit__(None, None, None)
        except Exception as e:
            logger.warning("Failed to close JSONL emitter: %s", format_exception_for_log(e))
    return written


def _finalize_run_index(
    cfg: config.Config,
    pipeline_metrics: Any,
    episodes: List[Episode],  # type: ignore[valid-type]
    effective_output_dir: str,
    run_suffix: Optional[str],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Generate and save run index if not dry_run.

    Returns:
        Tuple of (absolute path to index.json or None,
        failure_summary dict or None).
    """
    if cfg.dry_run:
        return None, None
    try:
        from .run_index import build_failure_summary, create_run_index

        episode_statuses = (
            getattr(pipeline_metrics, "episode_statuses", None)
            if hasattr(pipeline_metrics, "episode_statuses")
            else None
        )
        run_index = create_run_index(
            run_id=cfg.run_id or datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
            feed_url=cfg.rss_url,
            episodes=episodes,
            effective_output_dir=effective_output_dir,
            episode_statuses=episode_statuses,
            run_suffix=run_suffix,
            pipeline_append=getattr(cfg, "append", False),
        )
        index_path = os.path.join(effective_output_dir, "index.json")
        run_index.save_to_file(index_path)

        failure_summary = build_failure_summary(run_index)
        if failure_summary["total_failed"] > 0:
            logger.info(
                "Failure summary: %d episodes failed — %s",
                failure_summary["total_failed"],
                ", ".join(f"{t}: {n}" for t, n in failure_summary["by_error_type"].items()),
            )

        return os.path.abspath(index_path), failure_summary
    except Exception as e:
        logger.warning(
            "Failed to generate run index: %s",
            format_exception_for_log(e),
        )
        return None, None


def _run_key(cfg: config.Config, effective_output_dir: str) -> str:
    """The run's ``ingestion_runs`` key: its ``--run-id``, else its run directory's name (both
    known at its start; ``run.json``'s own ``run_id`` is stamped at its end when none was given)."""
    return cfg.run_id or os.path.basename(os.path.normpath(effective_output_dir))


def _open_run_row(cfg: config.Config, effective_output_dir: str) -> None:
    """The run's row, ``running`` from its start (none for a dry run, as for ``run.json``)."""
    if cfg.dry_run:
        return
    from podcast_scraper.db import ingestion_runs

    ingestion_runs.record_run(
        _run_key(cfg, effective_output_dir), cfg.rss_url, status=ingestion_runs.RUNNING
    )


def _fail_run_row(cfg: config.Config, effective_output_dir: str) -> None:
    """The run raised: close its row ``failed`` unless its end was written (none for a dry run).
    Never raises over the run's own error."""
    if cfg.dry_run:
        return
    try:
        from podcast_scraper.db import ingestion_runs

        ingestion_runs.fail_running_run(_run_key(cfg, effective_output_dir), cfg.rss_url)
    except Exception:  # noqa: BLE001 - the run's own error is the one that propagates
        logger.warning("could not close the run's row after it raised", exc_info=True)


def _finalize_run_summary(
    cfg: config.Config,
    run_manifest: Optional[Any],
    pipeline_metrics: Any,
    effective_output_dir: str,
    failure_summary: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Generate and save run summary if not dry_run.

    Returns:
        Absolute path to run.json if written successfully, else None.
    """
    if cfg.dry_run:
        return None
    try:
        from .run_summary import create_run_summary, save_run_summary

        run_summary = create_run_summary(
            run_manifest=run_manifest,
            pipeline_metrics=pipeline_metrics,
            output_dir=effective_output_dir,
            run_id=cfg.run_id,
            failure_summary=failure_summary,
        )
        from podcast_scraper.db import ingestion_runs

        ingestion_runs.record_run(
            _run_key(cfg, effective_output_dir),
            cfg.rss_url,
            status=ingestion_runs.summary_status(run_summary),
            summary=run_summary,
        )
        path = save_run_summary(run_summary, effective_output_dir)
        from podcast_scraper.db.operations_rows import record_run_outcomes

        from .run_index import _build_status_map

        record_run_outcomes(
            _run_key(cfg, effective_output_dir),
            cfg.rss_url,
            _build_status_map(getattr(pipeline_metrics, "episode_statuses", None)),
        )
        return os.path.abspath(path)
    except Exception as e:
        logger.warning(
            "Failed to generate run summary: %s",
            format_exception_for_log(e),
        )
        return None


def _finalize_ml_cleanup(
    summary_provider: Optional[Any],
    transcription_provider: Optional[Any],
) -> None:
    """Clean up ML providers (idempotent) and free PyTorch/MPS memory."""
    try:
        if summary_provider is not None:
            logger.debug("Cleaning up summary provider before exit")
            summary_provider.cleanup()
        if transcription_provider is not None and transcription_provider != summary_provider:
            logger.debug("Cleaning up transcription provider before exit")
            transcription_provider.cleanup()
        try:
            import gc

            import torch

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                if hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
                    logger.debug("Cleared MPS cache before exit")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.debug("Cleared CUDA cache before exit")
            if os.environ.get("PYTEST_CURRENT_TEST") is None:
                gc.collect()
                logger.debug("Ran garbage collection before exit")
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("Error during final cleanup (non-fatal): %s", exc)
    except Exception as exc:
        logger.debug("Error during provider cleanup (non-fatal): %s", exc)


def _index_and_derive_in_process(
    cfg: config.Config,
    _corpus_finalize_dir: str,
    pipeline_metrics: Any,
    _corpus_delta: Optional[Any],
    _index_wanted: bool,
) -> None:
    """The one-feed finalize's index, themes, ``corpus_indexed`` and manifest, in this process:
    every run without the nightly chain (RFC-145)."""
    from podcast_scraper.search.indexer import maybe_index_corpus

    # Incremental upsert (skips unchanged episodes) — NOT a full rebuild. Adding one
    # episode stats the corpus and upserts only the new vectors.
    _indexed = maybe_index_corpus(
        _corpus_finalize_dir,
        cfg,
        backbone_changed_relpaths=(
            _corpus_delta.changed_metadata_relpaths(Path(_corpus_finalize_dir))
            if _corpus_delta is not None
            else None
        ),
    )
    # A multi-feed batch defers BOTH the index and the clusters to finalize_multi_feed_batch,
    # which builds them at the corpus parent. maybe_index_corpus already honours that flag;
    # without the same guard here every feed of a nightly warned that a run directory has no
    # index (2026-10-02: once per feed), for a step that cannot apply there.
    if getattr(cfg, "skip_auto_vector_index", False) is True:
        logger.info("topic-clusters + ad signatures: deferred to the multi-feed batch finalize")
    else:
        _maybe_build_topic_clusters_after_index(
            _corpus_finalize_dir,
            pipeline_metrics,
            threshold=getattr(cfg, "topic_cluster_threshold", None),
            delta=_corpus_delta,
        )
        stage_hooks.corpus_derived(Path(_corpus_finalize_dir))
        # As the multi-feed batch does after its index and clusters: what an owner derives
        # from the index (Common's insight clusters and groupings publish), then the
        # projections build. A single-feed run never fired it, so its groupings never
        # reached the rows. Not when the index build did not complete (the hook's contract),
        # and not when the run changed nothing: Common's insight-clusters rebuild re-embeds
        # every insight on each call (840 s on snapshot-prod-20261124, ingestion 2026-11-27).
        # A delta that could not be computed (None) is not known to be empty, so it fires.
        if _indexed is True and not (_corpus_delta is not None and _corpus_delta.is_empty):
            stage_hooks.corpus_indexed(Path(_corpus_finalize_dir))
    # The batch's rule (finalize_multi_feed_batch): after a failed index the fingerprints stay,
    # so the next run sees these episodes as changed and re-derives. Advancing them made its
    # delta empty, and the themes skip-gate and the corpus_indexed skip above kept a stale
    # output (RFC-145 §2). A run that wants no index has nothing derived from one to go stale.
    if _corpus_delta is not None and (_indexed is True or not _index_wanted):
        from podcast_scraper.corpus_delta import write_fingerprint_manifest

        write_fingerprint_manifest(Path(_corpus_finalize_dir), _corpus_delta.fingerprints)


def _finalize_pipeline(
    cfg: config.Config,
    saved: int,
    transcription_resources: Any,
    effective_output_dir: str,
    run_suffix: Optional[str],
    pipeline_metrics: Any,
    episodes: List[Episode],  # type: ignore[valid-type]
    jsonl_emitter: Optional[Any],
    run_manifest: Optional[Any],
    summary_provider: Optional[Any],
    transcription_provider: Optional[Any],
) -> Tuple[int, str]:
    """Finalize pipeline: cleanup, save metrics, generate reports, and cleanup resources.

    Args:
        cfg: Configuration object
        transcription_resources: Transcription resources (for temp dir cleanup)
        effective_output_dir: Output directory path
        run_suffix: Run ID suffix
        pipeline_metrics: Metrics collector
        episodes: List of processed episodes
        jsonl_emitter: Optional JSONL emitter
        run_manifest: Optional run manifest
        summary_provider: Optional summarization provider
        transcription_provider: Optional transcription provider

    Returns:
        Tuple of (count, summary) from generate_pipeline_summary
    """
    wf_helpers.cleanup_pipeline(temp_dir=transcription_resources.temp_dir)
    # #1180: compute overlap / busy ratios BEFORE log_metrics + save so both
    # export paths see the final numbers. finalize_parallelism_snapshot is
    # idempotent — safe if a caller ever calls this twice.
    try:
        pipeline_metrics.finalize_parallelism_snapshot(
            pipeline_wall_seconds=pipeline_metrics.run_duration_seconds or None
        )
        # #1180 gap 4: single INFO line so the ratios show up in normal logs,
        # not just the DEBUG dump inside log_metrics. Guarded so the run
        # completes even if the summary emission itself raises.
        pipeline_metrics.log_parallelism_summary()
    except Exception:  # pragma: no cover - observability must never break the run
        logger.debug("finalize_parallelism_snapshot failed (non-fatal)", exc_info=True)
    pipeline_metrics.log_metrics()
    _log_episode_results(pipeline_metrics, episodes)
    metrics_path = _finalize_metrics_path(cfg, effective_output_dir)
    metrics_written = _finalize_emit_and_save(jsonl_emitter, pipeline_metrics, metrics_path)
    _log_cost_summary_line(pipeline_metrics)
    index_written, failure_summary = _finalize_run_index(
        cfg, pipeline_metrics, episodes, effective_output_dir, run_suffix
    )
    from .show_metadata import feed_dir_for_run, write_show_metadata

    _feed_dir = feed_dir_for_run(Path(effective_output_dir))
    if _feed_dir is not None:
        write_show_metadata(_feed_dir)
    # Skip the import entirely when vector indexing is disabled. The
    # ``search.indexer`` module pulls in numpy + the ML stack at load time, which
    # cloud-thin builds (``[llm]`` extras, ``vector_search: false``)
    # don't ship — without this guard the finalize step crashes with
    # ``ModuleNotFoundError: numpy`` despite the rest of the pipeline
    # succeeding cleanly.
    # Incremental corpus integration: the edge-derivation / index / clusters / enrichment passes
    # must target the shared CORPUS ROOT for ``--single-feed-uses-corpus-layout`` adds, else they
    # build a throwaway run-local index and the episode never weaves into the corpus. See
    # ``_corpus_finalize_dir_for``.
    _corpus_finalize_dir = _corpus_finalize_dir_for(cfg, effective_output_dir)
    # One feed's step of a multi-feed batch: its finalize dir is its run dir, and
    # finalize_multi_feed_batch does the corpus-root work once for the whole batch. Without
    # this every feed wrote a stamp, a ledger, a delta and an enrichment job into its run dir,
    # where nothing reads them (80 orphaned enrichment rows a nightly, through 2026-11-07).
    from podcast_scraper.workflow.corpus_operations import is_multi_feed_batch_child

    _batch_child = is_multi_feed_batch_child(cfg)
    _vidx_t0 = time.perf_counter()
    if getattr(cfg, "vector_search", True):
        maybe_update_pipeline_status(
            cfg,
            effective_output_dir,
            stage="vector_indexing",
            episode_total=len(episodes),
        )
        # Derive relational edges (HAS_EPISODE / MENTIONS / SPOKEN_BY) into each gi.json inline so a
        # fresh add is COMPLETE with no manual enrich-edges CLI pass — the edges went stale on every
        # add before this. Run it BEFORE the index build so the LanceDB index reflects the freshly
        # derived edges in the same run (harden #4). Errors are surfaced (logged + a metric flag +
        # the completeness gate catches missing edges), never fire-and-forget. Under the
        # vector_search guard because the edge walker imports search.indexer (numpy) — the
        # incremental-add profile cloud_balanced ships it; cloud_thin does not and skips indexing.
        _finalize_enrich_edges(
            _corpus_finalize_dir, pipeline_metrics, defer_corpus_writes=_batch_child
        )
        # RFC-118: the shared delta backbone. Computed ONCE per run — AFTER enrich-edges (so
        # the gi hashes reflect the freshly derived edges) and BEFORE any derivation consumes
        # it. Every corpus derivation below scopes/reports against this one definition of
        # "what changed"; the manifest advances only after the synchronous derivations
        # succeed, so a failed finalize re-derives next run instead of stale-skipping.
        # A batch child builds no index or clusters here (skip_auto_vector_index), so a delta of
        # its run dir would scope nothing; the batch computes one at the corpus root.
        _corpus_delta = (
            None
            if _batch_child
            else _compute_corpus_delta_safe(_corpus_finalize_dir, pipeline_metrics)
        )
        from podcast_scraper.workflow import chain

        _index_wanted = getattr(cfg, "skip_auto_vector_index", False) is not True
        if _index_wanted and chain.armed():
            # RFC-145: the index, the themes, corpus_indexed and the manifest run in the chain's
            # next two links; cli.main execs the first after this run's exit code. What reads
            # segments, not the index, stays here.
            stage_hooks.corpus_derived(Path(_corpus_finalize_dir))
            _idx_cfg = cfg.model_copy(update={"output_dir": _corpus_finalize_dir})
            _handoff = chain.start_pipeline_chain(
                Path(_corpus_finalize_dir),
                config_dump=_idx_cfg.model_dump(mode="json"),
                delta=_corpus_delta,
            )
            logger.info("Corpus index and derivations: chained (%s)", _handoff.parent.name)
        else:
            _index_and_derive_in_process(
                cfg, _corpus_finalize_dir, pipeline_metrics, _corpus_delta, _index_wanted
            )
    pipeline_metrics.vector_index_seconds = round(time.perf_counter() - _vidx_t0, 4)
    if metrics_path:
        try:
            pipeline_metrics.save_to_file(metrics_path)
            metrics_written = os.path.abspath(metrics_path)
        except Exception as e:
            logger.warning(
                "Failed to re-save metrics after vector indexing to %s: %s",
                metrics_path,
                format_exception_for_log(e),
            )
    summary_written = _finalize_run_summary(
        cfg,
        run_manifest,
        pipeline_metrics,
        effective_output_dir,
        failure_summary=failure_summary,
    )
    artifact_paths = [p for p in (metrics_written, index_written, summary_written) if p]
    if artifact_paths:
        logger.info("run artifacts written: %s", " | ".join(artifact_paths))
    _finalize_ml_cleanup(summary_provider, transcription_provider)
    from .cost_monitoring import maybe_emit_run_cost_sentry_alert

    maybe_emit_run_cost_sentry_alert(cfg, pipeline_metrics)
    # RFC-088 chunk-9 follow-up: enqueue the enrichment-layer pass as a QUEUED job in the
    # shared jobs registry, which the API server promotes when a slot is free. The pipeline
    # does not wait for it, so its wall-clock is unaffected; the job tracks itself via the
    # registry, JSONL and run_summary. Gated on cfg.enrichment.enabled (default off). A batch
    # child leaves it to finalize_multi_feed_batch, which enqueues once at the corpus root.
    if not _batch_child:
        _maybe_spawn_enrichment_after_pipeline(cfg, _corpus_finalize_dir)
    stage_hooks.run_finalized(_corpus_finalize_dir, effective_output_dir)
    _maybe_evict_local_audio_after_offload(cfg, effective_output_dir)
    return wf_helpers.generate_pipeline_summary(
        cfg, saved, transcription_resources, effective_output_dir, pipeline_metrics, episodes
    )


def _maybe_evict_local_audio_after_offload(cfg: config.Config, effective_output_dir: str) -> None:
    """Reclaim this run's local ``media/`` audio once it is confirmed in cold storage (#1787).

    Only fires with ``audio_evict_local_after_offload`` AND a remote backend — the audio was
    uploaded to cold as each episode processed (``store_via``), so by finalize it is present
    and the local working copy is disposable. Guarded, best-effort, never fatal: it deletes
    only ``media/`` files whose audio ``already_archived`` confirms in cold.
    """
    if not getattr(cfg, "audio_evict_local_after_offload", False):
        return
    if getattr(cfg, "audio_storage_backend", "local") != "remote":
        # Evicting with a local backend would delete the archive's only copy — never do that.
        logger.debug("audio eviction: skipped (audio_storage_backend is not 'remote')")
        return
    try:
        from ..archive.offload import evict_run_dir
        from ..utils.audio_cache import resolve_backend

        backend = resolve_backend(cfg, effective_output_dir)
        if backend is None:
            return
        evict_run_dir(effective_output_dir, backend)
    except Exception:  # pragma: no cover - a reclaim step must never break a finished run
        logger.warning("audio eviction: end-of-run pass failed (non-fatal)", exc_info=True)


# NOTE (2026-08-21): a start-of-run, CORPUS-WIDE orphan sweep used to live here. It walked
# every run dir under the corpus root and asked cold storage about EVERY episode — one rclone
# subprocess each, sequential — before run_pipeline had even fetched the feed, let alone applied
# the --reprocess-episode-ids work-list three lines later in _fetch_and_prepare_episodes.
#
# A one-episode repair therefore paid a whole-corpus cost it never asked for: ~16 minutes of
# silence on the 678-episode prod corpus, twice, before any work began. It could not be filtered
# (sweep_corpus takes no episode argument and the work-list is not resolved yet) and it could not
# fail loudly (wrapped in try/except by design), so it could only ever be slow.
#
# Reclaiming audio a crashed run stranded is real maintenance, but it is not a precondition of
# processing an episode. It now runs on demand: `archive sweep`, driven by sweep-prod-audio.yml.
# The END-of-run eviction above stays — it is scoped to the run's own episodes, which is one
# rclone call for a one-episode repair, and it is what keeps local audio from accumulating.


def _maybe_spawn_enrichment_after_pipeline(cfg: config.Config, effective_output_dir: str) -> None:
    """Enqueue a ``corpus_enrichment`` job for ``effective_output_dir`` (RFC-088 chunk 9).

    This is the automatic ingest → enrich chain: when the pipeline finalizes and
    ``enrichment.enabled`` is set, enrichment runs over the just-ingested corpus.
    The job runs the same ``enrich`` main-CLI verb as a manual / scheduled run
    (#1069 consistency).

    The pipeline doesn't block on enrichment. The row lands QUEUED in the
    ``corpus.jobs`` table (one database serves one corpus); the API server promotes it
    when a slot frees, so the database must be the one the API serves. A multi-feed
    batch child does not call this; ``finalize_multi_feed_batch`` calls it once at
    the corpus root.

    Gate: ``cfg.enrichment.enabled == True``. Default off — operators
    opt in per-profile via the ``enrichment:`` block in
    ``viewer_operator.yaml`` (or per-run via the CLI's --profile flag).

    A failed enqueue (import error, unwritable registry, bad value) never breaks
    the pipeline: it is logged at WARNING and the pipeline returns normally.
    """
    block = getattr(cfg, "enrichment", None) or {}
    if not (isinstance(block, dict) and block.get("enabled")):
        return
    profile = getattr(cfg, "profile", None) or block.get("profile")
    # Auto-pass --with-ml when the resolved enricher set includes any
    # enricher that needs an injected provider (manifest.provider_requirement
    # declared). Two detection paths:
    #   1. Operator-side: the cfg.enrichment block carries an explicit
    #      ``provider:`` sub-block under any enricher (operator opted into
    #      a specific provider type).
    #   2. Profile-side: the resolved profile's EnricherSet enables an
    #      enricher whose manifest carries provider_requirement, even
    #      though the operator YAML doesn't override anything. Without
    #      this branch, operators running ``profile: cloud_thin`` (which
    #      enables topic_similarity + topic_consensus by default) would
    #      see those silently warned-skipped — that's the bug the prior
    #      Option-1 hinted warning surfaced.
    enrichers_block = block.get("enrichers") if isinstance(block, dict) else None
    operator_has_provider = isinstance(enrichers_block, dict) and any(
        isinstance(cfg_block, dict) and isinstance(cfg_block.get("provider"), dict)
        for cfg_block in enrichers_block.values()
    )
    profile_needs_ml = False
    if profile and not operator_has_provider:
        try:
            from podcast_scraper.enrichment.eval.admission import known_enricher_manifests
            from podcast_scraper.enrichment.profile_sets import (
                enricher_set_for_profile as _resolver,
            )

            _resolved = _resolver(str(profile))
            _manifests = known_enricher_manifests()
            for eid in _resolved.enabled_enrichers:
                m = _manifests.get(eid)
                if m is not None and getattr(m, "provider_requirement", None) is not None:
                    profile_needs_ml = True
                    break
        except (ImportError, ValueError):
            profile_needs_ml = False
    needs_ml = bool(operator_has_provider or profile_needs_ml)
    # ENQUEUE, do not spawn (#1653).
    #
    # This used to be a detached ``subprocess.Popen``. Everything about that was invisible:
    # no row in ``GET /api/jobs``, so it could not be listed, cancelled, or reconciled; not
    # serialised against ``max_concurrent_jobs``, so it could run alongside an ingest; and its
    # argv omitted ``--config``, so the child silently fell back to a different operator YAML
    # than the caller was using. The docstring above claimed it "tracks itself via the shared
    # jobs registry" — it never did, which is why the registry holds only operator-queued
    # ``corpus_enrichment`` rows and the documented auto-chain has produced zero runs (H7).
    #
    # It matters more now than it did: before #1648 the child resolved an EMPTY enricher set
    # and did 3 ms of nothing, so a stray spawn was harmless. With the profile finally reaching
    # the child, the same code path does a full corpus pass — unqueued and uncancellable, and
    # potentially concurrent with the very repair that is rewriting its inputs.
    #
    # The registry is the ``corpus.jobs`` table, shared by every container through the
    # pipeline_rw database, so this process can enqueue even though only the API server may
    # spawn. It lands as QUEUED for exactly that reason (``force_queued``): RUNNING is a promise
    # that a process was started, and this process cannot keep it. The API server drains the
    # queue when a job finishes — including when THIS pipeline job finishes — so the chain still
    # fires, just visibly and in order.
    try:
        from podcast_scraper.server.jobs import enqueue_enrichment_job
        from podcast_scraper.server.pipeline_job_registry import STORE_ERRORS
    except ImportError as exc:
        logger.warning(
            "enrichment: could not enqueue the follow-up pass (%s); the pipeline returns "
            "normally and enrichment must be queued manually",
            exc,
        )
        return
    not_enqueued: tuple[type[Exception], ...] = (OSError, ValueError, *STORE_ERRORS)
    try:
        operator_yaml = _operator_yaml_for_enrichment(cfg, effective_output_dir)
        rec = enqueue_enrichment_job(
            Path(effective_output_dir),
            corpus_only=False,
            operator_yaml=operator_yaml,
            profile=str(profile) if profile else None,
            with_ml=needs_ml,
            force_queued=True,
        )
        logger.info(
            "enrichment: enqueued corpus_enrichment job %s (queued; the API server promotes "
            "it when a slot frees). profile=%s config=%s",
            rec.get("job_id"),
            profile,
            operator_yaml,
        )
    except not_enqueued as exc:
        # Never break the pipeline over the follow-up pass — but say so at WARNING, because a
        # silent failure here is precisely what hid the old spawn for months. A run with no
        # pipeline_rw URL is a supported state: its work is done, so it must not exit non-zero.
        logger.warning(
            "enrichment: could not enqueue the follow-up pass (%s); the pipeline returns "
            "normally and enrichment must be queued manually",
            exc,
        )


def _operator_yaml_for_enrichment(cfg: config.Config, effective_output_dir: str) -> Optional[Path]:
    """Operator YAML the enrichment child should read, or None to let it use its default.

    Passing this closes the ``--config`` gap: the old spawn omitted it entirely, so the child
    fell back to ``<corpus>/viewer_operator.yaml`` regardless of what the parent was running
    with. Silent divergence between the two is unreadable from the outside.
    """
    explicit = getattr(cfg, "config_path", None)
    if explicit:
        candidate = Path(str(explicit))
        if candidate.is_file():
            return candidate
    default = Path(effective_output_dir) / "viewer_operator.yaml"
    return default if default.is_file() else None


def _corpus_finalize_dir_for(cfg: config.Config, effective_output_dir: str) -> str:
    """Directory the corpus-integration finalize (edges / index / clusters / enrichment) targets.

    For ``--single-feed-uses-corpus-layout`` runs the pipeline writes into
    ``<corpus>/feeds/<slug>/run_<id>/`` (``effective_output_dir``), but the integration passes must
    target the shared CORPUS ROOT so an incremental add weaves into the corpus rather than building
    a throwaway run-local index that search never reads. Returns the corpus root when it resolves,
    else the run's own output dir — all non-corpus-layout runs (legacy single-feed, and each
    multi-feed per-feed step) keep their existing scope. A per-feed step's edge pass stays
    run-scoped; its corpus-root work is skipped in ``_finalize_pipeline`` and done once by
    ``finalize_multi_feed_batch`` (``is_multi_feed_batch_child``).
    """
    if getattr(cfg, "single_feed_uses_corpus_layout", False):
        from podcast_scraper.workflow.corpus_operations import (
            corpus_parent_for_manifest_stamp_from_cfg,
        )

        root = corpus_parent_for_manifest_stamp_from_cfg(cfg)
        if root:
            return root
    return effective_output_dir


def _finalize_enrich_edges(
    output_dir: str, pipeline_metrics: Any, *, defer_corpus_writes: bool = False
) -> None:
    """Run the idempotent enrich-edges pass inline (HAS_EPISODE / MENTIONS / SPOKEN_BY → gi.json).

    Surfaced, not fire-and-forget: sets ``pipeline_metrics.edges_enriched`` and logs at ERROR on
    failure so a broken pass is visible (and the completeness gate flags the missing edges) rather
    than silently leaving a fresh add without its relational edges.

    ``defer_corpus_writes``: a multi-feed batch child's ``output_dir`` is its run dir, so the
    cache stamp and the identity ledger are left to the batch (see ``run_enrich_edges_cli``).
    """
    from argparse import Namespace

    args = Namespace(
        output_dir=output_dir,
        no_speaker=False,
        use_ner=False,
        retro_audit=False,
        defer_corpus_writes=defer_corpus_writes,
    )
    try:
        rc = stage_hooks.enrich_edges(args, logger)
        if rc is None:  # no insight stage: no gi.json to enrich (E04 S4)
            return
        pipeline_metrics.edges_enriched = rc == 0
        if rc != 0:
            logger.error(
                "enrich-edges returned non-zero (%s); relational edges may be incomplete", rc
            )
    except Exception as exc:  # noqa: BLE001 — surface the failure, don't crash a completed ingest
        pipeline_metrics.edges_enriched = False
        logger.error("enrich-edges failed inline: %s", format_exception_for_log(exc))


def _compute_corpus_delta_safe(output_dir: str, pipeline_metrics: Any) -> Optional[Any]:
    """Compute the RFC-118 corpus delta for this run; ``None`` when it cannot be computed.

    Guarded because the backbone is scoping/reporting infrastructure: a delta failure
    must degrade every consumer to its pre-backbone behaviour (index fingerprint skip,
    cluster inner gate, full enrichment), never break the finalize.
    """
    _t0 = time.perf_counter()
    try:
        from podcast_scraper.corpus_delta import compute_corpus_delta

        delta = compute_corpus_delta(Path(output_dir))
    except Exception as exc:  # noqa: BLE001 — backbone failure must never fail a finished run
        logger.warning("corpus_delta: could not compute (%s); derivations run unscoped", exc)
        return None
    pipeline_metrics.corpus_delta_changed = len(delta.changed_ids)
    pipeline_metrics.corpus_delta_removed = len(delta.removed_ids)
    pipeline_metrics.corpus_delta_total = len(delta.all_bundles)
    pipeline_metrics.corpus_delta_seconds = round(time.perf_counter() - _t0, 4)
    logger.info("corpus_delta: %s", json.dumps(delta.summary(), sort_keys=True))
    return delta


def _maybe_build_topic_clusters_after_index(
    output_dir: str,
    pipeline_metrics: Any,
    *,
    threshold: Optional[float] = None,
    delta: Optional[Any] = None,
) -> None:
    """Build ``search/topic_clusters.json`` when the LanceDB index exists.

    The full incremental pipeline always runs this after vector indexing for
    vector-search-enabled profiles. If the index file is missing, we log and
    return so pipeline finalize stays resilient in first-run or partial-data
    scenarios.

    ``threshold`` is the registry-driven similarity threshold (per #991). When
    ``None``, the builder's function-default applies — callers that don't
    have a Config (tests, ad-hoc scripts) keep working unchanged.

    ``delta`` (RFC-118) is the run's corpus delta. An EMPTY delta with a current
    clusters artifact skips the build entirely — the builder's inner row-fingerprint
    gate still exists but requires loading the index and collecting topic rows,
    which is exactly the whole-corpus cost a 1-episode repair must not pay. The
    outer gate additionally requires the recorded ``embedding_model`` to match the
    live index's, because an embedding-model change re-embeds without changing
    gi/kg content (the one legitimate way the backbone under-reports).
    """
    from podcast_scraper.search.hybrid_search import lance_index_dir

    index_dir = Path(output_dir).resolve() / "search"
    lance_dir = lance_index_dir(Path(output_dir).resolve())
    if not (lance_dir.is_dir() and any(lance_dir.iterdir())):
        logger.warning("topic-clusters: skipped (missing LanceDB index at %s)", lance_dir)
        pipeline_metrics.topic_clusters_built = False
        return

    if delta is not None and delta.is_empty:
        skipped = skip_topic_clusters_on_empty_delta(index_dir, lance_dir, pipeline_metrics)
        if skipped:
            return

    from podcast_scraper.search.groupings import build_topic_clusters_for_corpus

    _t0 = time.perf_counter()
    # No ``index_dir``: the builder resolves the index through ``lance_index_dir``, which honours
    # PODCAST_SEARCH_INDEX_DIR (an index placed outside the corpus dir, cut-over step 4).
    kwargs: Dict[str, Any] = {}
    if threshold is not None:
        kwargs["threshold"] = threshold
    payload = build_topic_clusters_for_corpus(output_dir, **kwargs)
    if payload is None:
        logger.info("topic-clusters: skipped (no installed extension provides themes)")
        pipeline_metrics.topic_clusters_built = False
        return
    pipeline_metrics.topic_clusters_built = True
    pipeline_metrics.topic_cluster_count = int(payload.get("cluster_count") or 0)
    pipeline_metrics.topic_cluster_topic_count = int(payload.get("topic_count") or 0)
    pipeline_metrics.topic_cluster_singletons = int(payload.get("singletons") or 0)
    pipeline_metrics.topic_cluster_seconds = round(time.perf_counter() - _t0, 4)
    summary = {
        "built": True,
        "topic_count": pipeline_metrics.topic_cluster_topic_count,
        "cluster_count": pipeline_metrics.topic_cluster_count,
        "singletons": pipeline_metrics.topic_cluster_singletons,
        "seconds": pipeline_metrics.topic_cluster_seconds,
        "schema_version": payload.get("schema_version"),
    }
    logger.info(
        "topic-clusters: schema_version=%s topics=%s clusters=%s",
        payload.get("schema_version"),
        payload.get("topic_count"),
        payload.get("cluster_count"),
    )
    logger.info("topic_clusters_summary: %s", json.dumps(summary, sort_keys=True))


def skip_topic_clusters_on_empty_delta(
    index_dir: Path, lance_dir: Path, pipeline_metrics: Optional[Any] = None
) -> bool:
    """Outer RFC-118 skip-gate: reuse the existing clusters artifact when nothing changed.

    Returns True (skip) only when the artifact exists, parses, and records the same
    ``embedding_model`` the live index was built with — the one divergence an empty
    corpus delta cannot see. Metrics are populated from the existing payload so the
    run summary reports real counts, plus ``topic_clusters_skipped_delta_empty`` so
    a skip is distinguishable from a build.

    Over rows the artifact is the published theme build's recorded document fields
    (``intents.cluster_build_meta``): there is no ``topic_clusters.json`` beside the index.

    Reads the index's ``index_meta.json`` sidecar directly (not via LanceDBBackend,
    whose constructor opens a live lancedb connection) — the gate must stay cheap
    and importable without the search ML stack.
    """
    from podcast_scraper.db.settings import corpus_served_from_rows

    rows = corpus_served_from_rows()
    target = index_dir / "topic_clusters.json"
    if not rows and not target.is_file():
        return False
    try:
        payload = (
            _published_theme_stats() if rows else json.loads(target.read_text(encoding="utf-8"))
        )
        index_meta = json.loads((lance_dir / "index_meta.json").read_text(encoding="utf-8"))
        index_model = str(index_meta.get("embedding_model") or "")
    except Exception:  # noqa: BLE001 — unreadable artifact/index meta → build normally
        logger.warning(
            "topic-clusters: skip gate could not read the recorded themes", exc_info=True
        )
        return False
    if not isinstance(payload, dict) or str(payload.get("model") or "") != index_model:
        return False
    if pipeline_metrics is not None:
        pipeline_metrics.topic_clusters_built = True
        pipeline_metrics.topic_clusters_skipped_delta_empty = True
        pipeline_metrics.topic_cluster_count = int(payload.get("cluster_count") or 0)
        pipeline_metrics.topic_cluster_topic_count = int(payload.get("topic_count") or 0)
        pipeline_metrics.topic_cluster_singletons = int(payload.get("singletons") or 0)
    logger.info(
        "topic-clusters: skipped (corpus delta empty; %s current for model %s)",
        "the published theme build" if rows else target.name,
        index_model or "<unset>",
    )
    return True


def _published_theme_stats() -> Optional[Dict[str, Any]]:
    """The published theme build's recorded document fields (``model``, ``cluster_count`` and
    the rest), or None with no published theme build."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import pipeline_rw_engine, read_connection

    with read_connection(pipeline_rw_engine()) as conn:
        meta = intents.cluster_build_meta(conn, "theme")
    return None if meta is None else dict(meta["stats"])


def _preload_ml_models_if_needed(cfg: config.Config) -> None:  # noqa: F811
    """Preload ML models early in the pipeline if configured to use them.

    Uses re-exported version if available (for testability).

    This wrapper allows tests to patch podcast_scraper.workflow._preload_ml_models_if_needed
    and have it work even though workflow.py imports the function directly.

    Args:
        cfg: Configuration object

    Raises:
        RuntimeError: If required model cannot be loaded
        ImportError: If ML dependencies are not installed
    """
    import sys
    from unittest.mock import Mock

    _workflow_pkg = sys.modules.get("podcast_scraper.workflow")
    if _workflow_pkg and hasattr(_workflow_pkg, "_preload_ml_models_if_needed"):
        func = getattr(_workflow_pkg, "_preload_ml_models_if_needed")
        if isinstance(func, Mock):
            func(cfg)  # type: ignore[no-any-return]
            return
        if func is not _preload_ml_models_if_needed:
            func(cfg)  # type: ignore[no-any-return]
            return
    wf_stages.setup.preload_ml_models_if_needed(cfg)


def _process_episodes_with_threading(
    cfg: config.Config,
    episodes: List[Episode],  # type: ignore[valid-type]
    feed: Any,
    effective_output_dir: str,
    run_suffix: Optional[str],
    feed_metadata: Any,
    host_detection_result: Any,
    transcription_resources: Any,
    processing_resources: Any,
    pipeline_metrics: Any,
    summary_provider: Optional[Any],
    transcription_provider: Optional[Any],
    normalizing_start: float,
    interim_checkpoint_manager: Optional[_InterimCheckpointManager] = None,
) -> int:
    """Process episodes with concurrent downloads, transcription, and metadata generation.

    This function orchestrates the main processing stage:
    - Prepares download arguments
    - Starts concurrent threads for transcription and metadata processing
    - Processes episode downloads
    - Waits for transcription and processing threads to complete
    - Runs parallel summarization if needed

    Args:
        cfg: Configuration object
        episodes: List of episodes to process
        feed: Parsed RSS feed object
        effective_output_dir: Output directory path
        run_suffix: Run ID suffix for file naming
        feed_metadata: Feed metadata for generation
        host_detection_result: Host detection results
        transcription_resources: Transcription resources (provider, temp dir, queue)
        processing_resources: Processing resources (metadata/summarization queue)
        pipeline_metrics: Metrics collector
        summary_provider: Optional summarization provider
        transcription_provider: Optional transcription provider
        normalizing_start: Start time for normalizing stage (for metrics)

    Returns:
        Number of episodes successfully processed (saved count)
    """
    # Step 7: Prepare episode processing arguments with speaker detection
    if interim_checkpoint_manager is not None:
        interim_checkpoint_manager.start()
    download_args = wf_stages.processing.prepare_episode_download_args(
        episodes,
        cfg,
        effective_output_dir,
        run_suffix,
        transcription_resources,
        host_detection_result,
        pipeline_metrics,
        feed_authors=list(getattr(feed, "authors", None) or []),
    )
    pipeline_metrics.record_stage("normalizing", time.time() - normalizing_start)

    # Step 8: Process episodes (download transcripts or queue transcription jobs)
    # Start processing stage concurrently (metadata/summarization)
    # NOTE: writing_start measures the entire "processing" stage, not just file I/O
    # This includes: downloads, transcription waiting, thread synchronization, AND actual I/O
    # For accurate I/O metrics, check [STORAGE I/O] debug logs
    transcription_complete_event = threading.Event()
    downloads_complete_event = threading.Event()  # Signal when all downloads are complete
    transcription_saved = [0]  # Use list to allow modification from thread

    maybe_update_pipeline_status(
        cfg,
        effective_output_dir,
        stage="media_download",
        episode_total=len(episodes),
    )

    # Determine if we should serialize MPS work to prevent memory contention
    should_serialize_mps = False
    if cfg.mps_exclusive:
        should_serialize_mps = _both_providers_use_mps(
            cfg, transcription_provider, summary_provider
        )
        if should_serialize_mps:
            logger.info(
                "MPS exclusive mode enabled: Serializing GPU work "
                "(transcription completes before summarization starts)"
            )

    # Start processing thread if metadata generation is enabled
    processing_thread = None
    transcription_thread = None  # #1570: referenced in the exception-path join below even when
    # transcription is disabled (dry-run / transcribe_missing=False), so it must always be bound.
    if cfg.generate_metadata:
        maybe_update_pipeline_status(
            cfg,
            effective_output_dir,
            stage="transcript_cleaning",
            episode_total=len(episodes),
        )
        processing_thread = threading.Thread(
            target=wf_stages.processing.process_processing_jobs_concurrent,
            args=(
                processing_resources,
                feed,
                cfg,
                effective_output_dir,
                run_suffix,
                feed_metadata,
                host_detection_result,
                pipeline_metrics,
                summary_provider,
                transcription_complete_event,
                should_serialize_mps,
            ),
            daemon=False,
            name="ProcessingProcessor",
        )
        processing_thread.start()
        logger.debug(
            "Started concurrent processing thread (parallelism=%d)", cfg.processing_parallelism
        )

    # Start transcription processing concurrently if transcription is enabled
    if cfg.transcribe_missing and not cfg.dry_run:
        maybe_update_pipeline_status(
            cfg,
            effective_output_dir,
            stage="transcription",
            episode_total=len(episodes),
        )
        # Start transcription processing in background thread
        transcription_thread = threading.Thread(
            target=wf_stages.transcription.process_transcription_jobs_concurrent,
            args=(
                transcription_resources,
                download_args,
                episodes,
                feed,
                cfg,
                effective_output_dir,
                run_suffix,
                feed_metadata,
                host_detection_result,
                processing_resources,
                pipeline_metrics,
                summary_provider,
                # Pass downloads_complete_event, not transcription_complete_event
                downloads_complete_event,
                transcription_saved,
            ),
            daemon=False,
            name="TranscriptionProcessor",
        )
        transcription_thread.start()
        logger.debug("Started concurrent transcription processing thread")

    # THE TRY STARTS HERE, NOT AT STEP 9 (widened 2026-08-19 after advisor review).
    #
    # My first version of this guard began at Step 9. That released the PROCESSING thread and
    # left the TRANSCRIPTION thread exposed to the identical wedge one stage earlier:
    # process_episodes below deliberately re-raises CostCapExceeded (processing.py:1605) and
    # ResilienceFuseOpenError (processing.py:1607, the ADR-122 reprocess-mode halt), and
    # downloads_complete_event.set() sat AFTER it. An escape there left that event unset — and
    # the TranscriptionProcessor loop's ONLY exit is that event plus an empty queue. Unlike the
    # processing loop it has no main-thread-liveness check and no wall-clock budget (#1180), and
    # it is non-daemon, so the process could never exit. Container B reproduced exactly, in the
    # other thread.
    #
    # It matters for the pending repair specifically: ResilienceFuseOpenError in reprocess mode
    # is a realistic outcome of that run, and the sequential download path that re-raises is
    # taken unconditionally when workers <= 1 or a single episode is queued (processing.py:1811).
    try:
        # Track download wait time (Issue #387, #391)
        download_start = time.time()
        saved = wf_stages.processing.process_episodes(
            download_args,
            episodes,
            feed,
            cfg,
            effective_output_dir,
            run_suffix,
            feed_metadata,
            host_detection_result,
            transcription_resources,
            processing_resources,
            pipeline_metrics,
            summary_provider,
        )
        download_wait_time = time.time() - download_start
        if pipeline_metrics is not None:
            pipeline_metrics.record_download_wait_time(download_wait_time)
            # Track wall-clock time for downloads (Issue #391)
            pipeline_metrics.record_io_waiting_wall_time(download_wait_time)

        maybe_update_pipeline_status(
            cfg,
            effective_output_dir,
            stage="audio_preprocessing",
            episode_total=len(episodes),
        )

        # Signal that downloads are complete (so transcription thread can exit when queue is empty)
        if cfg.transcribe_missing and not cfg.dry_run:
            downloads_complete_event.set()

        # THE EVENT MUST BE SET EVEN IF THIS BLOCK RAISES (2026-08-12, still live 2026-08-19).
        #
        # check_cost_soft_cap_at_stage below raises CostCapExceeded, and the only place that sets
        # transcription_complete_event was AFTER it, in Step 9.5. So a tripped cap unwound past the
        # set, and the ProcessingProcessor thread — whose continue-predicate waits on that event —
        # never terminated. The process then never exited and the container never died: prod was
        # found on 2026-08-19 with a container Up 7 DAYS whose process had raised
        # `CostCapExceeded: $12.4599 > $5.0000` on 2026-08-12 09:28Z.
        #
        # The #1180 supervision work bounds that spin to DEFAULT_PROCESSING_LOOP_BUDGET_SECONDS
        # (4 hours), which turns a permanent zombie into a 4-hour one. This removes it instead.
        #
        # try/finally rather than moving one line, because the hazard is not specific to the cost
        # cap: ANY exception escaping Step 9 — a provider error, a disk failure — wedges the same
        # way. This matters more now than it did yesterday, because the cost work in this branch
        # makes the cap ACTUALLY TRIP; without this, a working cap would produce zombies.
        # Step 9: Wait for transcription to complete (if started)
        if cfg.transcribe_missing and not cfg.dry_run:
            # Bound above (same condition guards its creation); the None-init for the exception-path
            # join widened the type, so narrow it back for this block.
            assert transcription_thread is not None
            # Track thread sync time for transcription (Issue #387)
            transcription_sync_start = time.time()
            # Wait for transcription thread to finish processing remaining jobs.
            # Timeout scales with episode count so large batches aren't killed early.
            join_timeout = _thread_join_timeout(len(episodes), cfg)
            transcription_thread.join(timeout=join_timeout)
            if transcription_thread.is_alive():
                logger.warning(
                    "Transcription thread did not finish within %ss "
                    "(%d episodes); will block until thread exits "
                    "to prevent cross-feed races",
                    join_timeout,
                    len(episodes),
                )
                transcription_thread.join()
            transcription_sync_time = time.time() - transcription_sync_start
            if pipeline_metrics is not None:
                pipeline_metrics.record_thread_sync_time(transcription_sync_time)
                pipeline_metrics.record_transcription_wait_time(transcription_sync_time)
            saved += transcription_saved[0]
            logger.debug("Concurrent transcription processing completed")
            from .cost_monitoring import check_cost_soft_cap_at_stage

            check_cost_soft_cap_at_stage(
                cfg,
                pipeline_metrics,
                stage="transcription",
                incident_log_path=_incident_log_path_for_run(cfg, effective_output_dir),
                feed_url=_feed_url_for_cost_incident(feed, cfg),
            )
        elif cfg.transcribe_missing:
            # Dry-run mode: process transcription jobs sequentially after downloads
            transcription_start = time.time()
            saved += wf_stages.transcription.process_transcription_jobs(
                transcription_resources,
                download_args,
                episodes,
                feed,
                cfg,
                effective_output_dir,
                run_suffix,
                feed_metadata,
                host_detection_result,
                pipeline_metrics,
                summary_provider,
            )
            transcription_wait_time = time.time() - transcription_start
            if pipeline_metrics is not None:
                pipeline_metrics.record_transcription_wait_time(transcription_wait_time)
            from .cost_monitoring import check_cost_soft_cap_at_stage

            check_cost_soft_cap_at_stage(
                cfg,
                pipeline_metrics,
                stage="transcription",
                incident_log_path=_incident_log_path_for_run(cfg, effective_output_dir),
                feed_url=_feed_url_for_cost_incident(feed, cfg),
            )

    finally:
        # RELEASE BOTH WORKERS, ALWAYS. Each event is the sole exit condition for one non-daemon
        # thread, so leaving either unset on an exception path means the process cannot exit —
        # which is how a container was found Up 7 days. Order does not matter; both are
        # idempotent, and setting an event for a thread that already finished is a no-op.
        try:
            downloads_complete_event.set()  # releases TranscriptionProcessor
        except Exception:  # noqa: BLE001 - never mask the original exception
            logger.debug("downloads_complete_event.set() failed", exc_info=True)
        if processing_thread is not None:
            transcription_complete_event.set()  # releases ProcessingProcessor

        # #1570/#1564: on the EXCEPTION path only, join the workers HERE. Step 9.5's join sits after
        # this try and is skipped when Step 9 raises (e.g. CostCapExceeded), so without this the
        # exception unwinds to run_pipeline's provider cleanup while the just-released
        # ProcessingProcessor is still draining — cleanup resets the shared summary_provider's init
        # flags mid-drain and the next clean_transcript raises "not initialized" (the 12x/52s storm,
        # timestamp-matched to the 2026-08-12 CostCapExceeded incident above). Joining before the
        # exception propagates guarantees no live worker can touch a cleaned-up provider. The
        # success path (no exception in flight) is untouched — Step 9.5 joins as before.
        if sys.exc_info()[0] is not None:
            _join_worker_threads_before_cleanup(
                [transcription_thread, processing_thread], len(episodes), cfg
            )

    # Step 9.5: Wait for processing to complete (if started)
    if processing_thread is not None:
        # Already set by Step 9's finally, on both the success and the exception path.
        # Kept because Event.set() is idempotent and this is the documented handoff point.
        transcription_complete_event.set()
        # Track thread sync time for processing (Issue #387, #391)
        processing_sync_start = time.time()
        # Wait for processing thread to finish
        join_timeout_proc = _thread_join_timeout(len(episodes), cfg)
        processing_thread.join(timeout=join_timeout_proc)
        if processing_thread.is_alive():
            logger.warning(
                "Processing thread did not finish within %ss "
                "(%d episodes); will block until thread exits "
                "to prevent cross-feed races",
                join_timeout_proc,
                len(episodes),
            )
            processing_thread.join()
        processing_sync_time = time.time() - processing_sync_start
        if pipeline_metrics is not None:
            pipeline_metrics.record_thread_sync_time(processing_sync_time)
            # Track wall-clock time for processing thread sync (Issue #391)
            pipeline_metrics.record_io_waiting_wall_time(processing_sync_time)
        logger.debug("Concurrent processing completed")
        from .cost_monitoring import check_cost_soft_cap_at_stage

        check_cost_soft_cap_at_stage(
            cfg,
            pipeline_metrics,
            stage="processing",
            incident_log_path=_incident_log_path_for_run(cfg, effective_output_dir),
            feed_url=_feed_url_for_cost_incident(feed, cfg),
        )

    # Log io_and_waiting breakdown (Issue #387, #391)
    # Note: io_and_waiting_thread_sum_seconds is the sum of sub-buckets
    # (aggregate across threads). Sub-buckets are recorded individually and
    # automatically add to io_and_waiting_thread_sum_seconds
    if pipeline_metrics is not None:
        logger.debug(
            "[IO METRIC] io_and_waiting thread_sum: %.2fs, wall_clock: %.2fs "
            "(sum of sub-buckets: download_wait=%.2fs, transcription_wait=%.2fs, "
            "thread_sync=%.2fs, queue_wait=%.2fs, summarization_wait=%.2fs)",
            pipeline_metrics.io_and_waiting_thread_sum_seconds,
            pipeline_metrics.io_and_waiting_wall_seconds,
            pipeline_metrics.time_download_wait_seconds,
            pipeline_metrics.time_transcription_wait_seconds,
            pipeline_metrics.time_thread_sync_seconds,
            pipeline_metrics.time_queue_wait_seconds,
            pipeline_metrics.time_summarization_wait_seconds,
        )

    # Step 10: Parallel episode summarization (if enabled and multiple episodes)
    # Process episodes that need summarization in parallel for better performance
    # This runs after all episodes are processed and checks for episodes that might
    # have been skipped during inline processing or need summary regeneration
    # Note: Parallel summarization uses direct model loading for thread safety
    # (each worker needs its own model instance). This is intentional and not a fallback.
    if (
        cfg.generate_summaries
        and cfg.generate_metadata
        and summary_provider is not None
        and not cfg.dry_run
        and len(episodes) > 1
    ):
        # Only run parallel summarization if we have multiple episodes to process
        # It will skip episodes that already have summaries
        # Track summarization wait time (Issue #387)
        maybe_update_pipeline_status(
            cfg,
            effective_output_dir,
            stage="summarization",
            episode_total=len(episodes),
        )
        summarization_start = time.time()
        wf_stages.summarization.parallel_episode_summarization(
            episodes=episodes,
            feed=feed,
            cfg=cfg,
            effective_output_dir=effective_output_dir,
            run_suffix=run_suffix,
            feed_metadata=feed_metadata,
            host_detection_result=host_detection_result,
            summary_provider=summary_provider,
            download_args=download_args,
            pipeline_metrics=pipeline_metrics,
        )
        summarization_wait_time = time.time() - summarization_start
        if pipeline_metrics is not None:
            pipeline_metrics.record_summarization_wait_time(summarization_wait_time)
            # Track wall-clock time for summarization wait (Issue #391)
            pipeline_metrics.record_io_waiting_wall_time(summarization_wait_time)
        from .cost_monitoring import check_cost_soft_cap_at_stage

        check_cost_soft_cap_at_stage(
            cfg,
            pipeline_metrics,
            stage="summarization",
            incident_log_path=_incident_log_path_for_run(cfg, effective_output_dir),
            feed_url=_feed_url_for_cost_incident(feed, cfg),
        )

    return saved


def resolve_log_file_path(
    log_file: Optional[str],
    output_dir: Optional[str],
) -> Optional[str]:
    """Resolve a relative ``log_file`` under ``output_dir`` (absolute paths unchanged).

    Keeps ``pipeline.log`` next to corpus output when ``output_dir`` is overridden
    (e.g. acceptance sessions). Non-string or empty ``output_dir`` leaves ``log_file``
    unchanged so tests using mocks are unaffected.
    """
    if not log_file:
        return log_file
    if os.path.isabs(log_file):
        return log_file
    if not isinstance(output_dir, str) or not output_dir.strip():
        return log_file
    return os.path.normpath(os.path.join(output_dir, log_file))


def apply_log_level(level: str, log_file: Optional[str] = None, json_logs: bool = False) -> None:
    """Apply logging level to root logger and configure handlers.

    Args:
        level: Log level string (e.g., 'DEBUG', 'INFO', 'WARNING')
        log_file: Optional path to log file. If provided, logs will be written to both
                  console and file.
        json_logs: If True, use JSON formatter for structured logging (Issue #379)

    Raises:
        ValueError: If log level is invalid
        OSError: If log file cannot be created or written to
    """
    numeric_level = getattr(logging, str(level).upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")

    root_logger = logging.getLogger()

    # Choose formatter based on json_logs flag (Issue #379)
    formatter: logging.Formatter
    if json_logs:
        from ..utils.json_logging import JSONFormatter

        formatter = JSONFormatter()
    else:
        # #1053: CorrelationFormatter stamps the run_id join key onto every line, so the
        # run's logs are correlatable in Loki alongside its cost events / Langfuse trace.
        from ..utils.correlation import CorrelationFormatter

        formatter = CorrelationFormatter(
            (
                "%(asctime)s %(levelname)s %(name)s "
                "[run=%(run_id)s feed=%(feed_id)s profile=%(profile)s trace=%(trace_id)s]: "
                "%(message)s"
            )
        )

    root_logger.setLevel(numeric_level)
    for handler in root_logger.handlers:
        handler.setLevel(numeric_level)
        # Update formatter if json_logs changed
        handler.setFormatter(formatter)

    # A CONSOLE HANDLER IS NOT OPTIONAL — 2026-08-22, #1807.
    #
    # This used to be `if not root_logger.handlers: add a console handler; else: just update the
    # ones already there`. In the prod image OpenTelemetry attaches its own handler to the ROOT
    # logger at import, so `handlers` was never empty, the else-branch ran, and NO console handler
    # was ever added. Measured inside the deployed image:
    #
    #     ROOT HANDLERS after import:          [<LoggingHandler (NOTSET)>]
    #     ROOT HANDLERS after apply_log_level: [<LoggingHandler (INFO)>]
    #     HAS CONSOLE HANDLER: False
    #     (and the probe's own warning line never appeared)
    #
    # Every application log line in production therefore went into the OTEL handler and nowhere
    # else. `docker logs` was empty, so the box-local tee was empty, so the Actions log was empty,
    # so VictoriaLogs — which scrapes docker logs — was empty. A 31-minute run emitted three lines,
    # and all three came from the reindex SUBPROCESS, which calls `logging.basicConfig` itself.
    #
    # That is why two production incidents presented as silence rather than as slowness, and why
    # every log-capture mitigation built during them captured nothing: they all sit downstream of
    # stdout, and nothing was writing to stdout.
    #
    # FileHandler subclasses StreamHandler, so the check must exclude it explicitly or a run with
    # --log-file would still count as "has console".
    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root_logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # Add file handler if log_file is specified
    if log_file:
        # Check if file handler already exists
        file_handler_exists = any(
            isinstance(h, logging.FileHandler) and h.baseFilename == os.path.abspath(log_file)
            for h in root_logger.handlers
        )

        if not file_handler_exists:
            # Create directory if it doesn't exist
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            # Set up file handler
            file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
            logger.info(f"Logging to file: {log_file}")

    # Quiet httpx/httpcore request INFO lines when the app runs at INFO or higher
    if numeric_level >= logging.INFO:
        for _noisy in ("httpx", "httpcore"):
            logging.getLogger(_noisy).setLevel(logging.WARNING)

    logger.setLevel(numeric_level)


def stamp_run_identity(cfg: Any) -> Dict[str, Any]:
    """Establish WHO this run is for every signal it will raise, and return the routing.

    One named function because four surfaces read this identity (logs, events, spans, Sentry)
    and a batch reuses one process for many feeds. It is called at the start of every run —
    including each feed of a multi-feed batch — and REPLACES rather than merges: set_run_context
    merges, so without clearing first a feed inherits any key the next feed's config leaves
    unset, and a plain cloud_balanced feed following a DGX-pinned one reported the pinned feed's
    ASR fallback. Stamping the WRONG routing is worse than stamping none, because the entire
    value of these fields is being trustworthy without a cross-check.

    Extracted from run_pipeline so a test can exercise the REAL per-run setup instead of
    re-implementing "clear then set" and thereby proving only that the test knows the rule.
    Never raises: telemetry must not break a run.
    """
    try:
        from podcast_scraper.obs.events import (
            clear_run_context,
            run_context_from_config,
            set_run_context,
        )
        from podcast_scraper.utils import correlation

        clear_run_context()
        routing = run_context_from_config(cfg)
        set_run_context(**routing)
        # #1873: mirror onto the shared correlation context so LOG LINES, spans and Sentry tags
        # carry it too — not only events.
        correlation.set_profile(routing.get("profile"))
        correlation.set_feed_id(getattr(cfg, "rss_url", None))
        logger.info("run routing: %s", json.dumps(routing, sort_keys=True))
        return routing
    except Exception:  # pragma: no cover - never block a run on o11y tagging
        logger.debug("run-context tagging skipped", exc_info=True)
        return {}


def _begin_run(
    cfg: config.Config,
) -> Tuple[config.Config, str, Optional[str], Optional[str], Any]:
    """The start every run shares, podcast or text (ADR-177): the run-level LLM call fuse, the
    correlation id, the run identity stamp, the pipeline environment, the show sidecar and the
    default incident log. Returns ``(cfg, effective_output_dir, run_suffix, full_config_string,
    pipeline_metrics)``; ``cfg`` may be a copy with the incident log path set."""
    # Install the run-level LLM call fuse for the WHOLE production run, in the main thread, before
    # any stage or worker starts. This is the hard ceiling on total spend: retry_with_metrics ticks
    # it on every attempt, and the fuse is process-global so it is enforced inside the
    # summarization/processing ThreadPoolExecutor workers too (a ContextVar would not reach them).
    # The finer per-episode fuse — which catches a single-episode storm below the run ceiling (the
    # ~3,500-call incident) — is installed per episode in generate_episode_metadata, where that
    # storm (bundled GI evidence → per-pair fallback) actually runs.
    from ..utils import llm_call_fuse

    llm_call_fuse.install_run(getattr(cfg, "llm_max_calls_per_run", 0))

    # GitHub #562: reset gates before setup (setup is outside try/finally below).
    try:
        config.reset_screenplay_issue_562_gates()
    except Exception:  # pragma: no cover - defensive import/cleanup
        logger.debug("reset_screenplay_issue_562_gates (startup) failed", exc_info=True)

    # #1053: resolve this run's correlation id ONCE, up front, so every o11y signal
    # (Loki cost event + logs, Sentry scope, Langfuse trace) for the run stamps the same
    # join key. Process-global because the pipeline is a per-run subprocess.
    from podcast_scraper.utils import correlation

    correlation.set_run_id(correlation.resolve_run_id(cfg.run_id))
    # Mirror the join key onto the Sentry scope so errors correlate too (no-op without Sentry).
    try:
        from podcast_scraper.utils.sentry_init import set_run_tag

        set_run_tag(correlation.get_run_id())
    except Exception:  # pragma: no cover - never block a run on o11y tagging
        logger.debug("sentry run-tag skipped", exc_info=True)

    # Same idea one level up: stamp WHICH profile this run resolved to, and what that
    # profile actually routed each stage to, onto every event the run emits. Resolved here
    # (not from the profile name at read time) because three layers can move routing under a
    # profile — corpus YAML, the feed's own pin, and a per-request override (#1872) — so the
    # name alone no longer implies the routing, and a cost anomaly's first question ("which
    # profile, and was ASR on the DGX or Deepgram?") must be answerable from the event.
    stamp_run_identity(cfg)

    # Step 1: Setup pipeline environment
    effective_output_dir, run_suffix, full_config_string, pipeline_metrics = (
        _setup_pipeline_environment(cfg)
    )
    # Show sidecar: from here on, this run's show events (and every ERROR it logs) are appended
    # to feeds/<feed>/show_events/<run>.jsonl, folded into show.json at finalize.
    from .show_events import bind_show

    bind_show(
        effective_output_dir,
        rss_url=cfg.rss_url,
        run_key=_run_key(cfg, effective_output_dir),
    )
    # The same key for every row writer of the run (``workflow.run_key``, item 46).
    from .run_key import bind_run

    bind_run(_run_key(cfg, effective_output_dir))

    # GitHub #557: structured incident log (episode/feed scope); default beside run artifacts.
    if not (cfg.incident_log_path or "").strip():
        cfg = cfg.model_copy(
            update={
                "incident_log_path": str(Path(effective_output_dir) / "corpus_incidents.jsonl"),
            }
        )
    return cfg, effective_output_dir, run_suffix, full_config_string, pipeline_metrics


def _end_run_bindings() -> None:
    """What :func:`_begin_run` bound for the run: the show sidecar and the run key."""
    from .run_key import bind_run
    from .show_events import unbind_show

    unbind_show()
    bind_run(None)


def _corpus_deferred(step: str, directory: Optional[str], **kwargs: Any) -> None:
    """w-public: retry the episodes whose corpus sync is to be tried again (``db.corpus_writer``'s
    ``retry_deferred`` at a run's start, ``flush_deferred`` at its end); never stops the run."""
    if not directory:
        return
    try:
        from ..db import corpus_writer

        getattr(corpus_writer, step)(directory, **kwargs)
    except Exception:  # noqa: BLE001 - a corpus write never stops the pipeline (yet)
        logger.warning("corpus write %s failed", step, exc_info=True)


def _flush_corpus_deferred(directory: Optional[str], pipeline_metrics: Any) -> None:
    """The end-of-run retry (``flush_deferred``), before the run is counted: an episode whose
    strict sync was deferred (``corpus_sync_deferred``) stays ok, and is completed in the work
    list, when the retry lands it, and is failed when it is kept for a later run (CUT-L1)."""
    from .worklist_report import mark_worklist_completed

    _corpus_deferred("flush_deferred", directory)
    deferred = getattr(pipeline_metrics, "corpus_sync_deferred", None)
    if not directory or not deferred:
        return
    try:
        from ..db import corpus_writer

        left = corpus_writer.deferred_in(directory)
    except Exception:  # noqa: BLE001 - counting never stops the pipeline
        logger.warning("corpus write: could not read what the retry left", exc_info=True)
        return
    for metadata, (episode_id, guid) in sorted(deferred.items()):
        if metadata in left:
            pipeline_metrics.update_episode_status(
                episode_id=episode_id,
                status="failed",
                error_type="CorpusSyncDeferred",
                error_message="the corpus sync is kept for a later run",
            )
        else:
            mark_worklist_completed(episode_id, guid)
    deferred.clear()


def run_pipeline(cfg: config.Config) -> Tuple[int, str]:
    """Execute the main podcast scraping pipeline.

    This is the primary entry point for programmatic use of podcast_scraper. It orchestrates
    the complete workflow from RSS feed fetching to transcript generation and optional
    metadata/summarization.

    The pipeline executes the following stages:

    1. Set up the run directory, metrics, budgets and the run manifest
    2. Fetch and parse the RSS feed and select the episodes
    3. Detect hosts and guests (if auto-detection is enabled)
    4. Process episodes, with three workers running at once:
       - downloads: publisher transcripts, or media queued for transcription
       - transcription (its own thread, a pool of ``transcription_parallelism``):
         preprocessing, ASR, diarization and speaker naming, the transcript and its
         sidecars (segments, turns, ad-free base)
       - processing (its own thread, a pool of ``processing_parallelism``): metadata,
         translation, summary, GI, KG, bridge and context digest
    5. Summarize any episodes still without a summary (if enabled)
    6. Finalize the run: run.json, index.json, metrics, the search index when
       ``vector_search`` is on, and the enrichment job enqueue

    Args:
        cfg: Configuration object with all pipeline settings. See `Config` for available options.
            Download resilience (HTTP/RSS urllib3 retries, optional episode-level retries,
            and optional Issue #522 fair-HTTP fields) is controlled via ``http_retry_*``,
            ``rss_retry_*``, ``episode_retry_*``, ``host_*``, ``circuit_breaker_*``,
            ``rss_conditional_get``, and ``rss_cache_dir`` (defaults and CLI flags are
            documented in CONFIGURATION.md / CLI.md).

    Returns:
        Tuple[int, str]: A tuple containing:

            - count (int): Number of episodes processed (transcripts saved or planned)
            - summary (str): Human-readable summary message describing the run

    Raises:
        RuntimeError: If output directory cleanup fails when `clean_output=True`
        ValueError: If RSS URL is invalid or feed cannot be parsed
        FileNotFoundError: If configuration file references missing files
        OSError: If file system operations fail

    Example:
        >>> from podcast_scraper import Config, run_pipeline
        >>>
        >>> cfg = Config(
        ...     rss="https://example.com/feed.xml",
        ...     output_dir="./transcripts",
        ...     max_episodes=10
        ... )
        >>> count, summary = run_pipeline(cfg)
        >>> print(f"Downloaded {count} transcripts: {summary}")
        Downloaded 10 transcripts: Processed 10/50 episodes

    Example with Whisper transcription:
        >>> cfg = Config(
        ...     rss="https://example.com/feed.xml",
        ...     transcribe_missing=True,
        ...     whisper_model="base",
        ...     screenplay=True,
        ...     num_speakers=2
        ... )
        >>> count, summary = run_pipeline(cfg)

    Example with metadata and summaries:
        >>> cfg = Config(
        ...     rss="https://example.com/feed.xml",
        ...     generate_metadata=True,
        ...     generate_summaries=True
        ... )
        >>> count, summary = run_pipeline(cfg)

    Note:
        For non-interactive use (daemons, services), consider using the `service.run()`
        function instead, which provides structured error handling and return values.

    See Also:
        - `Config`: Configuration model with all available options
        - `service.run()`: Service API with structured error handling
        - `load_config_file()`: Load configuration from JSON/YAML file
    """
    # #1454: validate the required RSS input at the entry, before any processing, rather than let a
    # URL-less cfg reach `fetch_and_parse_feed` deep in the run and surface via the CLI catch-all as
    # a generic "Unexpected failure". The CLI arg parser already checks this for its own path; this
    # guards every OTHER caller (server jobs, programmatic `run_pipeline(cfg)`) with the same clear,
    # actionable message. rss_urls (the multi-feed field) counts as provided.
    if not getattr(cfg, "rss_url", None) and not getattr(cfg, "rss_urls", None):
        raise ValueError(
            "RSS URL is required: set `rss` (positional / --rss / --rss-file), a `--feeds-spec`, "
            "or `rss_urls` in config before running the pipeline."
        )
    wf_stages.scraping.refuse_files_mode_reprocess_on_rows(cfg)
    cfg, effective_output_dir, run_suffix, full_config_string, pipeline_metrics = _begin_run(cfg)
    _corpus_deferred("retry_deferred", cfg.output_dir)
    _open_run_row(cfg, effective_output_dir)

    monitor_proc: Optional[Any] = None
    py_spy_stop: Optional[Callable[[], None]] = None
    if cfg.monitor:
        from ..monitor.py_spy_listener import start_py_spy_stdin_listener
        from ..monitor.runner import start_monitor_subprocess

        monitor_proc = start_monitor_subprocess(
            pipeline_pid=os.getpid(),
            output_dir=effective_output_dir,
        )
        py_spy_stop = start_py_spy_stdin_listener(
            output_dir=effective_output_dir,
            enabled=True,
        )

    try:
        stage_hooks.run_started(cfg)

        # Initialize JSONL emitter if enabled
        jsonl_emitter = _setup_jsonl_emitter(cfg, effective_output_dir, pipeline_metrics)

        # Step 1.5: Create run manifest
        run_manifest = _create_run_manifest(cfg, effective_output_dir)

        # Step 2-4: Fetch and prepare episodes
        maybe_update_pipeline_status(cfg, effective_output_dir, stage="rss_feed_fetch")
        feed, rss_bytes, feed_metadata, episodes = _fetch_and_prepare_episodes(
            cfg, pipeline_metrics
        )

        # #2172: carry the feed's DECLARED language onto the config every later stage reads, so
        # `languages.transcription_language(cfg)` — THE one reader (S0.6) — sees the channel tag
        # instead of answering from the profile default. Without this the transcriber said `en`
        # for a feed declaring `es-ES` while the metadata writer said `es / rss`, and a `de`
        # feed produced no skip reason at all.
        #
        # Set here rather than inside `_fetch_and_prepare_episodes` because the config is frozen
        # and the replacement has to be visible to everything downstream; this is the first point
        # where the parsed feed and the config that flows onward are both in hand.
        # Unconditional when the feed declares a tag: the MEASURED value outranks anything
        # already sitting in the field. An earlier `and not getattr(cfg, ...)` guard here
        # defended no named case and created one — a stale or profile-set value would win over
        # the real channel tag while `language_source` still reported `rss`, which means
        # "measured from the feed". That is a provenance lie, and provenance is the only thing
        # that distinguishes a measured corpus from a defaulted one.
        _declared = getattr(feed, "language", None)
        # A real tag only: a non-string (a test's MagicMock feed) is "the feed said nothing",
        # exactly as `resolve_language` reads it, and must not overwrite a configured value.
        if isinstance(_declared, str) and _declared.strip():
            cfg = cfg.model_copy(update={"feed_declared_language": _declared})
            logger.info(
                "    feed declares language %r; it now routes transcription and the skip gate",
                _declared,
            )

        # FAIL FAST ON LANGUAGE (#2283). No language — none declared, or not an ISO code — or one
        # the registry does not enable: refuse the WHOLE FEED here, before a single episode is
        # prepared, downloaded or transcribed. The gate inside transcription used to be the only
        # one, which meant the audio was already downloaded, and the publisher-transcript path
        # never reached it at all.
        #
        # OPERATOR OVERRIDES FIRST (#2283): an override can be what gives a feed its language, so
        # it is applied before the gate decides. Feed fields land on the feed / config; episode
        # fields on each episode's RSS <item> (every reader re-parses it). See apply_overrides.
        cfg, episodes, _feed_override = apply_overrides.apply_to_run(
            cfg, feed, feed_metadata, episodes
        )
        cfg, episodes, _language_refusal = apply_overrides.gate_languages(
            cfg, episodes, _feed_language_refusal
        )
        if _language_refusal is not None:
            logger.warning("REFUSED feed %s: %s", cfg.rss_url, _language_refusal)
            maybe_update_pipeline_status(cfg, effective_output_dir, stage="done")
            return 0, f"refused: {_language_refusal}"

        # The show's name, description and category in English, once per feed and before the
        # episodes, so one run gives a show one name (#2776; `translation.show_texts`).
        from .show_metadata import feed_dir_for_run
        from .translation_stage import run_show_translation

        _show_dir = feed_dir_for_run(Path(effective_output_dir))
        if _show_dir is not None:
            run_show_translation(
                cfg,
                feed_dir=_show_dir,
                feed_language=getattr(feed, "language", None),
                title=getattr(feed, "title", None),
                description=getattr(feed_metadata, "description", None),
                category=getattr(feed_metadata, "category", None),
            )

        # THE CONFIG IS NOW FINAL, AND NOTHING ABOVE THIS LINE MAY CAPTURE IT. Steps 1.5-1.8 used
        # to run before the RSS fetch, which put them before the `model_copy` above — so every
        # object built there held the PREVIOUS Config instance, the one without
        # `feed_declared_language`. `MLProvider.__init__` stores `self.cfg`, and
        # `MLProvider.detect_speakers` resolves `transcription_language(self.cfg)` from that
        # stored copy to feed the S2.14 guard, which therefore answered from the profile default
        # for the whole run:
        # for a feed declaring `es-ES`, English NER ran over the Spanish feed title and
        # description, which §5.2 measured as precision 67% -> 18% — phantom people in the
        # roster and then in the KG, which is the failure S2.14 exists to prevent.
        # `preload_ml_models_if_needed` has the same shape: it caches a provider in a module
        # global that keeps its own `cfg`.
        #
        # The fix is the ORDER, not a second write. Refreshing `provider.cfg` after the copy
        # would have worked for the two providers that exist today and silently failed for the
        # third one someone adds. One config instance for the run, settled before anything can
        # hold it, is the only version of this that stays true.
        # `tests/unit/.../workflow/test_run_config_is_final_before_providers.py` pins the order,
        # and fails if a call that captures the config moves back above the write.
        #
        # What this changes in failure ordering, stated because it is a real change: a broken
        # provider config now surfaces after the RSS fetch rather than before it. The fetch is
        # cached and cheap and the manifest is still written first, so the run that fails is the
        # same run, one network round trip later.

        # Step 1.6: Preload ML models if configured
        wf_stages.setup.preload_ml_models_if_needed(cfg)

        # Step 1.7: Create all providers once (singleton pattern per run)
        # Providers are created here and passed to stages to avoid redundant initialization
        transcription_provider, speaker_detector, summary_provider = _create_all_providers(cfg)

        # Step 1.8: Setup logging and device tracking
        _setup_logging_and_devices(
            cfg, transcription_provider, speaker_detector, summary_provider, pipeline_metrics
        )

        # Step 5-6.5: Setup pipeline resources
        normalizing_start, host_detection_result, transcription_resources, processing_resources = (
            _setup_pipeline_resources(
                cfg,
                feed,
                episodes,
                effective_output_dir,
                transcription_provider,
                speaker_detector,
                pipeline_metrics,
            )
        )
        # An operator `hosts` override REPLACES the detected host set (#2283) — not unioned with
        # it, which is the whole difference from config `known_hosts`. The per-episode author
        # fallback is cleared too, so no episode re-adds a host the override removed.
        if (
            _feed_override is not None
            and _feed_override.hosts is not None
            and host_detection_result is not None
        ):
            host_detection_result = host_detection_result._replace(
                cached_hosts=set(_feed_override.hosts), episode_author_hosts=frozenset()
            )
            logger.info("    operator override: feed hosts = %s", _feed_override.hosts)

        # Wrap processing + finalize: JSONL must stay open until _finalize_pipeline
        # calls emit_run_finished (see _finalize_emit_and_save). Closing the emitter in
        # the inner finally was too early and broke run_finished emission.
        interim_checkpoint_manager = _InterimCheckpointManager(
            cfg=cfg,
            output_dir=effective_output_dir,
            pipeline_metrics=pipeline_metrics,
        )
        try:
            try:
                saved = _process_episodes_with_threading(
                    cfg=cfg,
                    episodes=episodes,
                    feed=feed,
                    effective_output_dir=effective_output_dir,
                    run_suffix=run_suffix,
                    feed_metadata=feed_metadata,
                    host_detection_result=host_detection_result,
                    transcription_resources=transcription_resources,
                    processing_resources=processing_resources,
                    pipeline_metrics=pipeline_metrics,
                    summary_provider=summary_provider,
                    transcription_provider=transcription_provider,
                    normalizing_start=normalizing_start,
                    interim_checkpoint_manager=interim_checkpoint_manager,
                )

            finally:
                interim_checkpoint_manager.stop()
                # Step 9.5: Unload models to free memory
                _cleanup_providers(transcription_resources, summary_provider)

            # Before the run is counted: a deferred sync's episode is failed only if kept.
            _flush_corpus_deferred(effective_output_dir, pipeline_metrics)

            # Step 10-15: Finalize pipeline (metrics, JSONL run_finished, index, …)
            result = _finalize_pipeline(
                cfg=cfg,
                saved=saved,
                transcription_resources=transcription_resources,
                effective_output_dir=effective_output_dir,
                run_suffix=run_suffix,
                pipeline_metrics=pipeline_metrics,
                episodes=episodes,
                jsonl_emitter=jsonl_emitter,
                run_manifest=run_manifest,
                summary_provider=summary_provider,
                transcription_provider=transcription_provider,
            )
        except BaseException:
            if jsonl_emitter is not None:
                try:
                    jsonl_emitter.__exit__(None, None, None)
                except Exception:
                    pass
            # Kept for the next run, not retried: the process may be stopping.
            _corpus_deferred("flush_deferred", effective_output_dir, retry=False)
            raise

        # Step 16: after per-episode finalize, so every artifact is on disk.
        stage_hooks.run_completed(cfg, effective_output_dir)

        maybe_update_pipeline_status(cfg, effective_output_dir, stage="done")
        return result
    except BaseException:
        _fail_run_row(cfg, effective_output_dir)
        raise
    finally:
        _end_run_bindings()
        # GitHub #562: allow coercion INFO + screenplay warnings on the next Config / run.
        try:
            config.reset_screenplay_issue_562_gates()
        except Exception:  # pragma: no cover - defensive import/cleanup
            logger.debug("reset_screenplay_issue_562_gates failed", exc_info=True)
        if py_spy_stop is not None:
            py_spy_stop()
        if monitor_proc is not None:
            monitor_proc.join(timeout=30)
            if monitor_proc.is_alive():
                monitor_proc.terminate()
                monitor_proc.join(timeout=5)
