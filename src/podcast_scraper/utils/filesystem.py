"""Filesystem utilities for podcast_scraper."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

from platformdirs import user_cache_dir, user_data_dir

from .. import config
from .corpus_walk import SOURCES_DIR

logger = logging.getLogger(__name__)

TEMP_DIR_NAME = ".tmp_media"
TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
URL_HASH_LENGTH = 8
WHISPER_TITLE_MAX_CHARS = 32
EPISODE_NUMBER_FORMAT_WIDTH = 4
#: ext4/APFS/overlayfs cap one path component at 255 BYTES (not characters).
MAX_FILENAME_BYTES = 255
#: Room kept for whatever is appended to a transcript stem: the longest sidecar suffix in use is
#: ``.speakers.diagnostics.json`` (26 bytes); 32 leaves slack.
ARTIFACT_SUFFIX_RESERVE_BYTES = 32
_MIN_TITLE_BYTES = 16
TRANSCRIPTS_SUBDIR = "transcripts"
METADATA_SUBDIR = "metadata"
_PLATFORMDIR_APP_NAMES = ("podcast_scraper", "podcast-scraper", "Podcast Scraper")


def names_the_same_episode(meta_stem: str, transcript_stem: str) -> bool:
    """Do these two filenames name the same episode, allowing for a truncated title?

    The metadata filename truncates the episode title to ``WHISPER_TITLE_MAX_CHARS``; the
    transcript filename does not. Both keep the same trailing identifier — a per-episode guid for
    a downloaded transcript, a per-RUN timestamp for a transcribed one. So strip the common tail
    and the remainder is the title as each file spells it; if one spells a prefix of the other,
    they are the same episode.

    A PLAIN EQUALITY TEST IS WRONG AND THE NUMBER IT PRODUCES IS WRONG. It called 128 episodes
    mispaired that are not — ``0006 - This Funding Model is Helping Fi_<guid>`` against ``0006 -
    This Funding Model is Helping Fight Climate Change_<guid>`` — which is how #2082's headline
    was 275 instead of 147. Measured on the 2026-09-20 snapshot: 280 of 2,298 records have a
    pointer stem that differs from the metadata stem, and this test clears all but the real ones.

    This lives here, not in the audit script that first needed it, because the PIPELINE needs the
    same answer: ``stages.scraping._transcript_beside_metadata`` uses it to refuse a stored
    pointer that names another episode, and a second implementation there would be free to
    disagree with the audit about which episodes are damaged.

    The residual risk is stated rather than hidden: two episodes in the SAME run whose titles
    agree for the first 32 characters would compare equal here. Nothing in the snapshot does.
    """
    if meta_stem == transcript_stem:
        return True
    # Test 1 — the COMMON-tail test. Correct whenever both files carry the same trailing
    # identifier, which is the ordinary case: a per-episode guid, or a per-run stamp when both
    # artifacts came out of the same run. Strip the shared tail and compare what is left.
    n = 0
    while (
        n < min(len(meta_stem), len(transcript_stem))
        and meta_stem[-1 - n] == transcript_stem[-1 - n]
    ):
        n += 1
    a = meta_stem[: len(meta_stem) - n].rstrip()
    b = transcript_stem[: len(transcript_stem) - n].rstrip()
    if bool(a) and bool(b) and (a.startswith(b) or b.startswith(a)):
        return True
    # Test 2 — DIFFERENT RUNS. The premise of test 1 is that both stems end in the same
    # identifier, and a reprocess breaks it: it writes fresh metadata into a NEW run while the
    # transcript stays in the OLD one, so the tails are two different run ids, the common suffix
    # is empty, and test 1 compares whole strings that diverge at the stamp. A correctly-paired
    # episode then reads as mispaired. `run_index._transcript_beside`'s own docstring calls this
    # state normal ("THE NEWEST RECORD IS NOT ALWAYS THE ONE WITH THE TRANSCRIPT"), and measured
    # on the 2026-09-25 prod corpus it is 34 of 2002 served episodes — every one a false
    # positive, no genuine mispairing among them. Five of them refused mid-batch as
    # `TranscriptUnresolved`, which is how this surfaced.
    #
    # So strip each stem's OWN run identifier and compare again. The INDEX AND TITLE both have to
    # agree by prefix, which is what keeps the #2082 corruption caught: that handed an episode a
    # different episode's transcript from another run, so the titles disagree even though the idx
    # collides. Removing the tails cannot make two different titles match.
    a2, b2 = _strip_run_identifier(meta_stem), _strip_run_identifier(transcript_stem)
    if a2 == meta_stem and b2 == transcript_stem:
        return False  # neither carried a recognisable run id — nothing new to compare
    return bool(a2) and bool(b2) and (a2.startswith(b2) or b2.startswith(a2))


#: A run identifier at the END of an artifact stem. Shapes seen on prod, longest first:
#:   _<uuid>_<YYYYMMDD-HHMMSS>_<hex>   _7096bc13-...-798ce307b1d6_20260827-211855_285e51f2
#:   _<YYYYMMDD-HHMMSS>_<hex>          _20260805-183456_7a69fc41
#:   _<YYYYMMDD-HHMMSS>                _20260924-063930
#: Anchored to the end and requiring the timestamp, so a title ending in an underscore or a
#: number is never mistaken for one.
_RUN_ID_TAIL = re.compile(
    r"_(?:[0-9a-fA-F]{8}-[0-9a-fA-F-]{20,40}_)?\d{8}-\d{6}(?:_[0-9a-zA-Z]{4,})?$"
)


def _strip_run_identifier(stem: str) -> str:
    """*stem* without its trailing run identifier, or unchanged when it has none.

    Only ever removes a tail that contains a real ``YYYYMMDD-HHMMSS`` stamp, so a per-episode
    guid (the downloaded-transcript case) is left alone — test 1 already handles those, and
    stripping a guid here would discard the very thing distinguishing two episodes of one feed.
    """
    return _RUN_ID_TAIL.sub("", stem).rstrip()


def _platformdirs_safe_roots() -> set[Path]:
    """Return resolved platformdirs locations considered safe for outputs."""

    roots: set[Path] = set()
    for getter in (user_data_dir, user_cache_dir):
        for app_name in _PLATFORMDIR_APP_NAMES:
            try:
                location = getter(app_name)
            # Fall back to next candidate on failure
            except Exception:  # nosec B112
                continue
            if not location:
                continue
            try:
                resolved = Path(location).expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            roots.add(resolved)
    return roots


_PLATFORMDIR_SAFE_ROOTS = _platformdirs_safe_roots()


def sanitize_filename(name: str) -> str:
    """Sanitize strings for safe filename usage."""
    cleaned = name.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = " ".join(cleaned.split())
    safe_chars = []
    for ch in cleaned:
        if ch.isalnum() or ch in {"_", "-", " ", "."}:
            safe_chars.append(ch)
        else:
            safe_chars.append("_")
    safe = "".join(safe_chars).strip()
    # If result is empty or only underscores/spaces, return "untitled"
    if not safe or safe.replace("_", "").replace("-", "").replace(".", "").strip() == "":
        return "untitled"
    return safe


def write_file(path: str, data: bytes, pipeline_metrics=None) -> None:
    """Persist arbitrary bytes to disk, creating parent directories as needed.

    This function is instrumented to log detailed I/O metrics for performance analysis.
    Each write operation logs: file path, bytes written, and elapsed time.

    Args:
        path: File path to write to
        data: Bytes to write
        pipeline_metrics: Optional metrics object to record write time
    """
    import logging
    import time

    logger = logging.getLogger(__name__)
    write_start = time.time()
    bytes_written = len(data)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)

    write_elapsed = time.time() - write_start
    # Log detailed I/O metrics for performance analysis
    # This helps identify if "writing_storage" metric is measuring actual I/O or waiting time
    logger.debug(
        "[STORAGE I/O] file=%s bytes=%d elapsed=%.3fs",
        path,
        bytes_written,
        write_elapsed,
    )

    # Record actual file write time in metrics (separate from io_and_waiting stage total)
    if pipeline_metrics is not None:
        pipeline_metrics.record_stage("writing_storage", write_elapsed)


def validate_and_normalize_output_dir(path: str) -> str:
    """Validate and normalize output directory path.

    Uses path validation to ensure the path is safe (Issue #379).
    """
    from .path_validation import validate_path_is_safe

    if not path or not path.strip():
        raise ValueError("Output directory path cannot be empty")

    # codeql[py/path-injection] -- request path anchor-guarded (Type 1; CODEQL_DISMISSALS.md).
    path_obj = Path(path).expanduser()
    try:
        resolved = path_obj.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Invalid output directory path: {path} ({exc})")

    # Use path validation to check if path is safe
    safe_roots = [Path.cwd().resolve(), Path.home().resolve(), *_PLATFORMDIR_SAFE_ROOTS]
    if not validate_path_is_safe(str(resolved), trusted_roots=safe_roots, allow_absolute=True):
        logger.warning(
            f"Output directory {resolved} is outside recommended locations (home or app data)."
        )

    return str(resolved)


def feed_workspace_dirname(rss_url: str) -> str:
    """Stable directory name for one feed under ``<corpus>/feeds/`` (GitHub #440).

    Uses the same host + URL-hash pattern as :func:`derive_output_dir`, without the
    ``output/`` prefix, so corpus layout is ``<parent>/feeds/rss_<host>_<hash>/``.
    """
    trimmed = (rss_url or "").strip()
    parsed = urlparse(trimmed)
    base = parsed.netloc or "feed"
    safe_base = sanitize_filename(base)
    digest = hashlib.sha1(trimmed.encode("utf-8"), usedforsecurity=False).hexdigest()
    return f"rss_{safe_base}_{digest[:URL_HASH_LENGTH]}"


def corpus_feed_output_dir(corpus_parent: str, rss_url: str) -> str:
    """Resolve ``<corpus_parent>/feeds/<feed_workspace_dirname>/`` (validated path)."""
    parent = validate_and_normalize_output_dir(corpus_parent)
    leaf = os.path.join(parent, "feeds", feed_workspace_dirname(rss_url))
    return validate_and_normalize_output_dir(leaf)


def corpus_source_output_dir(
    corpus_parent: str, source_url: str, content_type: Optional[str] = None
) -> str:
    """A source's workspace in the corpus: ``feeds/<slug>/`` for a podcast (no type, or
    ``podcast_episode``), ``sources/<type>/<slug>/`` for any other type; the same slug either way.
    """
    if not content_type or content_type == "podcast_episode":
        return corpus_feed_output_dir(corpus_parent, source_url)
    parent = validate_and_normalize_output_dir(corpus_parent)
    leaf = os.path.join(
        parent, SOURCES_DIR, sanitize_filename(content_type), feed_workspace_dirname(source_url)
    )
    return validate_and_normalize_output_dir(leaf)


def corpus_root_of_workspace(workspace: Path) -> Optional[Path]:
    """The corpus root a source's workspace sits in: ``<root>/feeds/<slug>`` for a podcast,
    ``<root>/sources/<type>/<slug>`` for another type; ``None`` for any other path."""
    if workspace.parent.name == "feeds" and workspace.parent.parent.name:
        return workspace.parent.parent
    if (
        workspace.parent.parent.name == SOURCES_DIR
        and workspace.parent.name
        and workspace.parent.parent.parent.name
    ):
        return workspace.parent.parent.parent
    return None


def derive_output_dir(rss_url: str, override: Optional[str]) -> str:
    """Compute the default output directory for an RSS feed."""
    if override:
        return validate_and_normalize_output_dir(override)
    parsed = urlparse(rss_url)
    base = parsed.netloc or "feed"
    safe_base = sanitize_filename(base)
    # Deterministic hash for directory naming (not security sensitive)
    digest = hashlib.sha1(rss_url.encode("utf-8"), usedforsecurity=False).hexdigest()
    return f"output/rss_{safe_base}_{digest[:URL_HASH_LENGTH]}"


def _shorten_model_name(model_name: str) -> str:
    """Shorten model name for use in run suffix.

    Removes common prefixes like "facebook/", "google/", etc. and keeps
    only the essential model identifier.

    Args:
        model_name: Full model identifier (e.g., "facebook/bart-large-cnn")

    Returns:
        Shortened model name (e.g., "bart-large-cnn")
    """
    # Remove common prefixes
    for prefix in ["facebook/", "google/", "sshleifer/", "allenai/"]:
        if model_name.startswith(prefix):
            return model_name[len(prefix) :]
    return model_name


def _build_provider_model_suffix(cfg: config.Config) -> Optional[str]:
    """Build a compact run suffix that includes all providers and models.

    Creates a short identifier that includes:
    - Transcription provider + model (if transcription is used)
    - Summary provider + models (if summaries are generated)
    - Speaker detection provider + model (if speaker detection is used)

    Format: <transcription>_<summary>_<speaker>
    Example: "w_base.en_tf_bart-large-cnn_sp_en_core_web_sm"

    Args:
        cfg: Configuration object

    Returns:
        Compact run suffix string or None if no ML features are used
    """
    parts = []

    # Transcription provider + model. Covers every value in
    # ``transcription_provider: Literal[...]`` so run-dir names encode provider
    # choice and don't collide across providers (post-#646 audit).
    _TRANSCRIPTION_SHORTS = {
        "openai": ("oa", "openai_transcription_model", "whisper-1"),
        "gemini": ("gm", "gemini_transcription_model", "gemini-2.5-flash-lite"),
        "mistral": ("ms", "mistral_transcription_model", "voxtral-mini-latest"),
        "deepgram": ("dg", "deepgram_model", "nova-3"),
    }
    if cfg.transcribe_missing:
        if cfg.transcription_provider == "whisper":
            model_short = _shorten_model_name(cfg.whisper_model)
            parts.append(f"w_{sanitize_filename(model_short)}")
        elif cfg.transcription_provider in _TRANSCRIPTION_SHORTS:
            prefix, attr, default = _TRANSCRIPTION_SHORTS[cfg.transcription_provider]
            model = getattr(cfg, attr, default) or default
            parts.append(f"{prefix}_{sanitize_filename(model)}")

    # Summary provider + models. Covers every cloud LLM value in
    # ``summary_provider: Literal[...]`` so run-dir names don't collide across
    # providers (post-#646 audit).
    _SUMMARY_SHORTS = {
        "openai": ("oa", "openai_summary_model", "gpt-4o-mini"),
        "gemini": ("gm", "gemini_summary_model", "gemini-2.5-flash-lite"),
        "anthropic": ("an", "anthropic_summary_model", "claude-haiku-4-5"),
        "deepseek": ("ds", "deepseek_summary_model", "deepseek-chat"),
        "mistral": ("ms", "mistral_summary_model", "mistral-small-latest"),
        "grok": ("gk", "grok_summary_model", "grok-3-mini"),
        "ollama": ("ol", "ollama_summary_model", "qwen3.5:9b"),
        "groq": ("gq", "groq_summary_model", "llama-3.3-70b-versatile"),
    }
    if cfg.generate_summaries:
        if cfg.summary_provider in ("transformers", "local"):
            # Import here to avoid circular dependency
            from ..providers.ml import summarizer

            map_model = summarizer.select_summary_model(cfg)
            reduce_model = summarizer.select_reduce_model(cfg, map_model)

            map_short = _shorten_model_name(map_model)
            parts.append(f"tf_{sanitize_filename(map_short)}")

            # Only include reduce model if different from map model
            if reduce_model != map_model:
                reduce_short = _shorten_model_name(reduce_model)
                parts.append(f"r_{sanitize_filename(reduce_short)}")
        elif cfg.summary_provider in _SUMMARY_SHORTS:
            prefix, attr, default = _SUMMARY_SHORTS[cfg.summary_provider]
            model = getattr(cfg, attr, default) or default
            parts.append(f"{prefix}_{_shorten_model_name(sanitize_filename(model))}")

    # Speaker detection provider + model
    if cfg.screenplay or cfg.auto_speakers:
        if cfg.speaker_detector_provider in ("spacy", "ner"):
            ner_model = cfg.ner_model
            if not ner_model:
                # Use default NER model when not specified
                ner_model = config.DEFAULT_NER_MODEL
            # Shorten common spaCy model names
            if ner_model.startswith("en_core_web_"):
                model_short = ner_model.replace("en_core_web_", "spacy_")
            else:
                model_short = ner_model
            parts.append(f"sp_{sanitize_filename(model_short)}")
        elif cfg.speaker_detector_provider == "openai":
            model = getattr(cfg, "openai_speaker_model", "gpt-4o-mini")
            parts.append(f"oa_{sanitize_filename(model)}")

    if not parts:
        return None

    return "_".join(parts)


def setup_output_directory(cfg: config.Config) -> Tuple[str, Optional[str], Optional[str]]:
    """Derive the effective output directory and run suffix for a configuration.

    Creates the output directory structure with transcripts/ and metadata/ subdirectories.
    The structure is:
    - output_dir/run_<suffix>/transcripts/
    - output_dir/run_<suffix>/metadata/

    Or if no run_suffix:
    - output_dir/transcripts/
    - output_dir/metadata/

    The run_suffix uses a short hash-based format (Issue #380):
    - Format: run_<timestamp>_<8-char-hash>
    - Hash is derived from SHA256 of full provider/model config string
    - Full config string is stored in run_manifest.json for reproducibility

    If a directory with the same name already exists and clean_output is False,
    a counter is appended to make it unique (e.g., run_<suffix>_1, run_<suffix>_2).

    With ``append=True`` (GitHub #444), the suffix is **stable** (no timestamp) so
    repeated invocations reuse the same ``run_*`` directory for the same provider/model
    fingerprint. An existing directory is reused instead of allocating ``_1``, ``_2``.

    Returns:
        Tuple of (effective_output_dir, run_suffix, full_config_string)
        - effective_output_dir: Full path to output directory
        - run_suffix: Short hash-based suffix for directory name
        - full_config_string: Full provider/model config string (for manifest)
    """
    import hashlib

    # Build full provider/model config string
    full_config_string = _build_provider_model_suffix(cfg)

    # Generate short hash-based suffix (Issue #380) or stable append suffix (#444)
    run_suffix: Optional[str] = None
    append_mode = getattr(cfg, "append", False)

    if append_mode:
        if full_config_string:
            config_hash = hashlib.sha256(full_config_string.encode("utf-8")).hexdigest()[:8]
            run_suffix = f"append_{config_hash}"
        else:
            run_suffix = "append"
        if cfg.run_id and cfg.run_id.lower() != "auto":
            run_id_safe = sanitize_filename(cfg.run_id)
            run_suffix = f"{run_id_safe}_{run_suffix}"
    else:
        timestamp = time.strftime(TIMESTAMP_FORMAT, time.gmtime())

        if full_config_string:
            # Generate 8-character hash from full config string
            config_hash = hashlib.sha256(full_config_string.encode("utf-8")).hexdigest()[:8]
            run_suffix = f"{timestamp}_{config_hash}"
        else:
            # No ML features, use timestamp only
            run_suffix = timestamp

        # Prepend run_id if provided
        if cfg.run_id:
            if cfg.run_id.lower() == "auto":
                # run_id="auto" already handled by timestamp above
                pass
            else:
                # Prepend user-provided run_id to the hash-based suffix
                run_id_safe = sanitize_filename(cfg.run_id)
                run_suffix = f"{run_id_safe}_{run_suffix}"

    output_dir = cfg.output_dir
    if output_dir is None:
        raise ValueError("Configuration output_dir must be defined before running the pipeline")

    # Base effective output directory
    base_effective_output_dir = (
        os.path.join(output_dir, f"run_{run_suffix}") if run_suffix else output_dir
    )

    # If clean_output is False and directory exists, append counter to make it unique
    effective_output_dir = base_effective_output_dir
    if append_mode and run_suffix and os.path.isdir(base_effective_output_dir):
        effective_output_dir = base_effective_output_dir
    elif not cfg.clean_output and run_suffix and os.path.exists(base_effective_output_dir):
        counter = 1
        while True:
            effective_output_dir = f"{base_effective_output_dir}_{counter}"
            if not os.path.exists(effective_output_dir):
                # Update run_suffix to include counter
                run_suffix = f"{run_suffix}_{counter}"
                logger.info(
                    "Output directory already exists, using unique name: %s",
                    effective_output_dir,
                )
                break
            counter += 1
            # Safety limit to prevent infinite loops
            if counter > 10000:
                raise RuntimeError(
                    f"Too many existing directories with similar names: {base_effective_output_dir}"
                )

    # Create transcripts/ and metadata/ subdirectories
    transcripts_dir = os.path.join(effective_output_dir, TRANSCRIPTS_SUBDIR)
    metadata_dir = os.path.join(effective_output_dir, METADATA_SUBDIR)
    os.makedirs(transcripts_dir, exist_ok=True)
    os.makedirs(metadata_dir, exist_ok=True)

    return effective_output_dir, run_suffix, full_config_string


def truncate_whisper_title(
    title: str, *, for_log: bool, max_len: int = WHISPER_TITLE_MAX_CHARS
) -> str:
    """Shorten episode titles so that Whisper filenames and logs remain manageable."""
    if len(title) <= max_len:
        return title
    if for_log and max_len > 1:
        return f"{title[: max_len - 1]}…"
    return title[:max_len]


def build_transcript_base_name(idx: int, title_safe: str, run_suffix: Optional[str]) -> str:
    """Stem shared by a downloaded transcript and every sidecar derived from it.

    ``NNNN - <title><_run>``. The title is cut on a UTF-8 byte budget so that the stem plus the
    longest sidecar suffix stays under :data:`MAX_FILENAME_BYTES`; a title that already fits is
    returned byte-for-byte unchanged. The prefix and run tag are never cut: they keep names unique
    and let other code find the files.
    """
    run_tag = f"_{run_suffix}" if run_suffix else ""
    prefix = f"{idx:0{EPISODE_NUMBER_FORMAT_WIDTH}d} - "
    budget = max(
        MAX_FILENAME_BYTES
        - ARTIFACT_SUFFIX_RESERVE_BYTES
        - len(prefix.encode("utf-8"))
        - len(run_tag.encode("utf-8")),
        _MIN_TITLE_BYTES,
    )
    encoded = title_safe.encode("utf-8")
    if len(encoded) > budget:
        # errors="ignore" drops the partial multi-byte character the cut may leave at the end.
        title_safe = encoded[:budget].decode("utf-8", errors="ignore").rstrip(" .")
    return f"{prefix}{title_safe}{run_tag}"


def build_whisper_output_name(idx: int, ep_title_safe: str, run_suffix: Optional[str]) -> str:
    """Construct the filename for a Whisper transcript, including run suffix if present."""
    run_tag = f"_{run_suffix}" if run_suffix else ""
    safe_title = truncate_whisper_title(ep_title_safe, for_log=False)
    return f"{idx:0{EPISODE_NUMBER_FORMAT_WIDTH}d} - {safe_title}{run_tag}.txt"


def build_whisper_output_path(
    idx: int, ep_title_safe: str, run_suffix: Optional[str], output_dir: str
) -> str:
    """Return the full path where a Whisper transcript should be stored.

    Transcripts are stored in the transcripts/ subdirectory within the output directory.
    """
    transcripts_dir = os.path.join(output_dir, TRANSCRIPTS_SUBDIR)
    return os.path.join(transcripts_dir, build_whisper_output_name(idx, ep_title_safe, run_suffix))


__all__ = [
    "TEMP_DIR_NAME",
    "TIMESTAMP_FORMAT",
    "URL_HASH_LENGTH",
    "WHISPER_TITLE_MAX_CHARS",
    "EPISODE_NUMBER_FORMAT_WIDTH",
    "TRANSCRIPTS_SUBDIR",
    "METADATA_SUBDIR",
    "sanitize_filename",
    "write_file",
    "validate_and_normalize_output_dir",
    "corpus_feed_output_dir",
    "derive_output_dir",
    "feed_workspace_dirname",
    "setup_output_directory",
    "truncate_whisper_title",
    "build_transcript_base_name",
    "build_whisper_output_name",
    "build_whisper_output_path",
]
