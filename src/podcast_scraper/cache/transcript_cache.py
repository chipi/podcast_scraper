"""Caching utilities for transcript files.

This module provides transcript caching by audio hash to enable fast
multi-provider experimentation without re-transcribing the same audio.
"""

import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from podcast_scraper.utils.log_redaction import format_exception_for_log
from podcast_scraper.utils.utc import utc_iso, utc_now

logger = logging.getLogger(__name__)

# Use constant for consistency with other cache directories
TRANSCRIPT_CACHE_DIR = ".cache/transcripts"


def transcript_cache_stem(
    audio_hash: str,
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    preprocessing: Optional[str] = None,
    speakers: Optional[str] = None,
) -> str:
    """Cache filename stem: audio hash plus a provider/model/preprocessing/speakers fingerprint.

    ``audio_hash`` is taken over the *original* media, but the transcriber never sees that file —
    it sees the **preprocessed** one. So the preprocessing settings are part of what produced the
    transcript and must be part of its key: without them, changing the preprocessing silently
    re-serves a transcript built under the old settings. That is exactly what happened in #1173,
    where transcripts cut from silence-stripped audio (and therefore carrying drifted timestamps)
    were replayed even after the preprocessor was fixed.

    ``speakers`` names the speaker stage that ran after ASR (#2775). A hit returns before that
    stage, so an entry without speakers replayed to a run that diarizes left the episode with no
    speakers, and a non-English episode was never translated.
    """
    if not provider_name and not model and not preprocessing and not speakers:
        return audio_hash
    fp_source = f"{provider_name or ''}|{model or ''}|{preprocessing or ''}"
    if speakers:
        fp_source += f"|{speakers}"
    fp = hashlib.sha256(fp_source.encode("utf-8")).hexdigest()[:8]
    return f"{audio_hash}_{fp}"


def _cache_path_for_stem(stem: str, cache_dir: str) -> str:
    return os.path.join(cache_dir, f"{stem}.json")


def _legacy_entry_matches(
    cache_data: Dict[str, Any],
    provider_name: Optional[str],
    model: Optional[str],
    speakers: Optional[str] = None,
) -> bool:
    """True if a bare-hash (legacy) cache entry is safe to serve for this request.

    Only when the requested provider/model match the entry's recorded values. A
    pre-Wave-3 entry has no ``provider``/``model`` fields, so it does not match a
    fingerprinted request and is treated as a miss (regenerated once on upgrade).
    No legacy entry records ``speakers``, so none is served to a request that names them.
    """
    if provider_name and cache_data.get("provider") != provider_name:
        return False
    if model and cache_data.get("model") != model:
        return False
    if speakers and cache_data.get("speakers") != speakers:
        return False
    return True


def get_audio_hash(audio_path: str) -> str:
    """Generate hash of audio file (first 1MB for speed).

    Args:
        audio_path: Path to audio file

    Returns:
        SHA256 hash (first 16 hex chars for cache key)
    """
    hasher = hashlib.sha256()
    try:
        with open(audio_path, "rb") as f:
            # Hash first 1MB for performance (same as preprocessing cache)
            hasher.update(f.read(1024 * 1024))
    except OSError as exc:
        logger.warning(
            "Failed to hash audio file for transcript cache: %s",
            format_exception_for_log(exc),
        )
        # Use file path as fallback (not ideal, but better than failing)
        hasher.update(audio_path.encode("utf-8"))
    return hasher.hexdigest()[:16]  # 16 hex chars (64 bits)


def _parse_segments_from_cache(
    cache_data: Dict[str, Any],
    cache_path: str,
) -> Optional[List[Dict[str, Any]]]:
    """Return validated segment list from cache payload, or None."""
    if "segments" not in cache_data:
        return None
    raw: Any = cache_data["segments"]
    if raw is None:
        return None
    if not isinstance(raw, list):
        logger.warning(
            "Cached transcript has invalid 'segments' (expected list of objects): %s",
            cache_path,
        )
        return None
    if not raw:
        return None
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            logger.warning(
                "Cached transcript 'segments' must be a list of objects; ignoring: %s",
                cache_path,
            )
            return None
        out.append(item)
    return out


def get_cached_transcript_entry(
    audio_hash: str,
    cache_dir: str = TRANSCRIPT_CACHE_DIR,
    *,
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    preprocessing: Optional[str] = None,
    speakers: Optional[str] = None,
) -> Optional[Tuple[str, Optional[List[Dict[str, Any]]]]]:
    """Load transcript and optional segments from cache.

    Args:
        audio_hash: Hash of audio file (from get_audio_hash())
        cache_dir: Cache directory path
        provider_name: Transcription provider id for fingerprinted lookup
        model: Transcription model id for fingerprinted lookup
        preprocessing: Fingerprint of the audio-preprocessing settings (#1173) — the transcriber
            sees the preprocessed audio, so these settings are part of the transcript's identity
        speakers: Fingerprint of the speaker stage after ASR (#2775)

    Returns:
        ``(transcript, segments)`` on hit (segments may be None), else None.
    """
    stem = transcript_cache_stem(audio_hash, provider_name, model, preprocessing, speakers)
    cache_path = _cache_path_for_stem(stem, cache_dir)
    used_legacy_fallback = False
    if not os.path.exists(cache_path) and stem != audio_hash:
        cache_path = _cache_path_for_stem(audio_hash, cache_dir)
        used_legacy_fallback = True
    if not os.path.exists(cache_path):
        logger.debug("Transcript cache miss: %s", stem)
        return None

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            cache_data: Dict[str, Any] = json.load(f)
        if used_legacy_fallback and not _legacy_entry_matches(
            cache_data, provider_name, model, speakers
        ):
            # A bare-hash entry predates provider/model keying. Serving it for a
            # different provider/model would defeat the isolation the fingerprint
            # adds, so only trust it when its recorded metadata matches the request.
            logger.debug("Legacy cache entry provider/model mismatch; miss: %s", cache_path)
            return None
        transcript: Any = cache_data.get("transcript")
        if not transcript or not isinstance(transcript, str):
            logger.warning("Cached transcript file missing 'transcript' field: %s", cache_path)
            return None
        segments = _parse_segments_from_cache(cache_data, cache_path)
        logger.debug("Transcript cache hit: %s", audio_hash)
        return (str(transcript), segments)
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        logger.warning(
            "Failed to read cached transcript: %s",
            format_exception_for_log(exc),
        )
        return None


def get_cached_transcript(
    audio_hash: str,
    cache_dir: str = TRANSCRIPT_CACHE_DIR,
    *,
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    preprocessing: Optional[str] = None,
    speakers: Optional[str] = None,
) -> Optional[str]:
    """Check if transcript exists in cache.

    Args:
        audio_hash: Hash of audio file (from get_audio_hash())
        cache_dir: Cache directory path

    Returns:
        Transcript text if cache hit, None otherwise
    """
    entry = get_cached_transcript_entry(
        audio_hash,
        cache_dir,
        provider_name=provider_name,
        model=model,
        preprocessing=preprocessing,
        speakers=speakers,
    )
    if entry is None:
        return None
    return entry[0]


def save_transcript_to_cache(
    audio_hash: str,
    transcript: str,
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    cache_dir: str = TRANSCRIPT_CACHE_DIR,
    segments: Optional[List[Dict[str, Any]]] = None,
    preprocessing: Optional[str] = None,
    speakers: Optional[str] = None,
) -> str:
    """Save transcript to cache.

    Args:
        audio_hash: Hash of audio file (from get_audio_hash())
        transcript: Transcript text to cache
        provider_name: Optional provider name (e.g., "whisper", "openai")
        model: Optional model identifier (e.g., "large-v3", "whisper-1")
        cache_dir: Cache directory path
        segments: Optional Whisper-style segments for GI timestamp mapping
            (``start``/``end`` seconds, ``text`` per item); omitted from JSON when empty

    Returns:
        Path to cached transcript file
    """
    os.makedirs(cache_dir, exist_ok=True)
    stem = transcript_cache_stem(audio_hash, provider_name, model, preprocessing, speakers)
    cache_path = _cache_path_for_stem(stem, cache_dir)

    cache_data: Dict[str, Any] = {
        "transcript": transcript,
        "cached_at": utc_iso(utc_now()),
    }
    if preprocessing:
        cache_data["preprocessing"] = preprocessing
    if speakers:
        cache_data["speakers"] = speakers
    if provider_name:
        cache_data["provider"] = provider_name
    if model:
        # Ensure model is a string (defensive check for non-serializable objects)
        if isinstance(model, str):
            cache_data["model"] = model
        else:
            # Convert to string representation if not already a string
            # This handles cases where a model object might be passed instead of a string
            cache_data["model"] = str(model)
            logger.warning(
                "Model passed to cache was not a string, converted to string: %s",
                type(model).__name__,
            )
    if segments:
        cache_data["segments"] = segments

    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                cache_data,
                f,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        logger.debug("Saved transcript to cache: %s", cache_path)
        return cache_path
    except OSError as exc:
        logger.warning(
            "Failed to save transcript to cache: %s",
            format_exception_for_log(exc),
        )
        raise
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Failed to serialize transcript cache (segments not JSON-serializable?): %s",
            format_exception_for_log(exc),
        )
        raise
