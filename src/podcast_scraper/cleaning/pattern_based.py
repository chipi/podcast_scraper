"""Pattern-based transcript cleaning (default implementation).

This module provides the default pattern-based cleaning implementation
that is used by all providers unless they provide a custom cleaner.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class PatternBasedCleaner:
    """Default pattern-based transcript cleaner.

    This is the standard cleaning implementation used by all providers
    unless they provide a custom cleaner. Uses pattern matching to remove
    timestamps, normalize speakers, remove sponsor blocks, etc.
    """

    def __init__(self, *, confidence_threshold: Optional[float] = None):
        """Initialize pattern-based cleaner.

        ``confidence_threshold`` (when set) tunes the commercial detector's removal
        bar; ``None`` uses the detector's default.
        """
        self._confidence_threshold = confidence_threshold

    def clean(
        self,
        text: str,
        *,
        diarization_segments: Optional[list] = None,
        host_speaker_id: Optional[str] = None,
        crosspromo_cue_patterns: Optional[list] = None,
        input_is_adfree: bool = False,
    ) -> str:
        """Clean transcript using pattern-based rules.

        Wraps :func:`preprocessing.clean_for_summarization` for the baseline
        cleaning (timestamps, speaker normalization, phrase-trigger sponsor
        removal), then applies :func:`gi.ad_regions.excise_ad_regions` to
        remove pre-roll and post-roll ad blocks detected by pattern density
        (#663). The density pass catches modern sponsor reads (e.g.,
        ``Visit ramp.com``, ``Learn more at rogo.ai``) that the four
        built-in trigger phrases in ``remove_sponsor_blocks`` miss.

        Optional diarization segments enable commercial Phase 2 confidence
        signals when speaker ids are present on ``.segments.json`` rows.

        Args:
            text: Raw transcript text
            diarization_segments: Optional timed segments with ``speaker`` ids
            host_speaker_id: Host pyannote speaker id for diarization signals
            input_is_adfree: ``text`` is the ad-free body; the commercial detector is skipped
                (C197). ``excise_ads`` still runs.

        Returns:
            Cleaned transcript text
        """
        # Import here to avoid circular dependency
        from .. import preprocessing, stage_hooks

        cleaned: str = preprocessing.clean_for_summarization(  # type: ignore[attr-defined]
            text,
            diarization_segments=diarization_segments,
            host_speaker_id=host_speaker_id,
            confidence_threshold=self._confidence_threshold,
            crosspromo_cue_patterns=crosspromo_cue_patterns,
            input_is_adfree=input_is_adfree,
        )
        cleaned, _, meta = stage_hooks.excise_ads(cleaned)
        if meta.chars_removed:
            logger.debug(
                "PatternBasedCleaner: excised %d ad chars " "(preroll=%s, postroll=%s, hits=%d/%d)",
                meta.chars_removed,
                meta.preroll_cut_end,
                meta.postroll_cut_start,
                meta.preroll_pattern_hits,
                meta.postroll_pattern_hits,
            )
        return cleaned

    def remove_sponsors(self, text: str) -> str:
        """Remove sponsor blocks from transcript.

        Args:
            text: Transcript text

        Returns:
            Text with sponsor blocks removed
        """
        from .. import preprocessing

        result: str = preprocessing.remove_sponsor_blocks(text)  # type: ignore[attr-defined]
        return result

    def remove_outros(self, text: str) -> str:
        """Remove outro blocks from transcript.

        Args:
            text: Transcript text

        Returns:
            Text with outro blocks removed
        """
        from .. import preprocessing

        result: str = preprocessing.remove_outro_blocks(text)  # type: ignore[attr-defined]
        return result
