"""Provider-agnostic preprocessing functions.

This module contains preprocessing functions that are shared across
all providers (local transformers, OpenAI, etc.). These functions
clean and normalize transcripts before summarization or other processing.

Functions moved from summarizer.py in Stage 1 of incremental modularization.
"""

import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)

# Outro removal patterns
OUTRO_BLOCK_PATTERNS = [
    r"thank you so much for listening.*?(?=\n\n|\Z)",
    r"if you enjoyed this episode.*?(?=\n\n|\Z)",
    r"please (rate|review|subscribe).*?(?=\n\n|\Z)",
    r"you can find (more|the newsletter) at .*?(?=\n\n|\Z)",
    r"lennyspodcast\.com.*?(?=\n\n|\Z)",
]

# Artifact patterns that leak into BART/LED summaries (Issue #283)
# These are formatting markers, speaker labels, and non-content tokens
# that get copied verbatim by summarization models
SUMMARIZATION_ARTIFACT_PATTERNS = [
    r"TextColor-?\s*",  # Caption/subtitle formatting
    r"\bMUSIC\b",  # Production markers
    r"\bSPEAKER\s*\d+\s*:?",  # Generic speaker labels
    r"\[(?:MUSIC|LAUGHTER|APPLAUSE|CROSSTALK|INAUDIBLE)\]",  # Bracketed annotations
    r"<[^>]+>",  # HTML-like tags
    r"▬+",  # Box drawing characters
    r"escription-?\s*",  # Truncated "description" artifact
    r"N-P-R\.?\s*",  # Spelled-out NPR
    r"\bSOUNDBITE\b",  # Soundbite markers
    r"\bUNIDENTIFIED\s+(PERSON|SPEAKER|VOICE)\s*:?",  # Unidentified speaker
]

# Garbage line patterns - website boilerplate that leaks into transcripts
# BART/LED will surface these as "clean declarative sentences" if not removed
# This is the #1 easy win for transcript sanitation
#
# IMPORTANT: These patterns must be VERY SPECIFIC to avoid false positives.
# Use anchors (^) and non-greedy matches where possible.
# The transcript may be a single long line, so patterns like "back to .* page"
# can match across the entire content!
GARBAGE_LINE_PATTERNS = [
    r"^back to (?:the )?(?:home|main|top|previous) page",  # Specific navigation
    r"^back to top$",  # Standalone "back to top"
    r"^article continues",  # "Article continues below" etc.
    r"^home\s*page$",  # Standalone "home page"
    r"^click here\b",
    r"^sign up\b",
    r"^log in\b",
    r"^subscribe now\b",
    r"^share this\b",
    r"^read more\b",
    r"^learn more$",
    r"^view all$",
    r"^see all$",
    r"^load more$",
    r"^show more$",
    r"^privacy policy$",
    r"^terms of service$",
    r"^cookie policy$",
    r"^all rights reserved$",
    r"^copyright \d{4}",
    r"^©\s*\d{4}",
    r"^skip to content$",
    r"^skip to main$",
    r"^advertisement$",
    r"^sponsored content$",
    r"^related articles$",
    r"^you may also like$",
    r"^recommended for you$",
    r"^continue reading$",
    r"^mail online$",
]

# Inline garbage patterns - website chrome that can appear WITHIN text
# These are safe to remove from anywhere because they're very specific
# and unlikely to appear in legitimate podcast content
INLINE_GARBAGE_PATTERNS = [
    r"Back to Mail Online[^.]*\.",  # "Back to Mail Online home page."
    r"Back to the page you came from[^.]*\.",
    r"Click here to [^.]*\.",
    r"Visit our website at [^.]*\.",
    r"For more information,? visit [^.]*\.",
    r"Subscribe to our newsletter[^.]*\.",
    r"Follow us on [^.]*\.",
    r"Share this (?:article|story|episode)[^.]*\.",
    r"Read the full (?:article|story|transcript) at [^.]*\.",
]

# Credit block patterns - podcast credits that should be removed FIRST
# Credits are grammatically perfect, compact, and named-entity rich
# If not removed early, they become the highest-probability summary target
# when other content is filtered out
#
# IMPORTANT: These patterns must be VERY SPECIFIC to avoid removing content.
# Use ^ anchors and re.match() to ensure patterns only match at line start.
CREDIT_BLOCK_PATTERNS = [
    r"^this episode was produced by\b",
    r"^produced by\b",
    r"^edited by\b",
    r"^fact[- ]?check(?:ed|ing)? by\b",
    r"^music by\b",
    r"^sound design by\b",
    r"^engineering by\b",
    r"^mixed by\b",
    r"^mastered by\b",
    r"^executive producer\b",
    r"^senior producer\b",
    r"^associate producer\b",
    # Any show's production credit, no show named: up to five title-case words, then "is a
    # production of" (case-sensitive name, so a sentence such as "We talked about ..." is kept).
    r"^(?-i:(?:The )?[A-Z0-9][\w'’&.-]*(?: [A-Z0-9][\w'’&.-]*){0,4})"
    r" is an? (?:\w+ )?production of\b",
    r"^special thanks to\b",
    r"^additional reporting by\b",
    r"^research by\b",
    r"^graphics by\b",
    r"^video by\b",
    r"^(?:our )?theme music (?:is |was )?(?:by|from)\b",
]


def clean_transcript(
    text: str,
    remove_timestamps: bool = True,
    normalize_speakers: bool = True,
    collapse_blank_lines: bool = True,
    remove_fillers: bool = False,
) -> str:
    """Clean podcast transcript for better summarization quality.

    Preprocessing is essential for improving summarization quality:
    - Strips timestamps like [00:12:34] (language-agnostic, works for all languages)
    - Removes only generic speaker tags (Speaker 1:, SPEAKER 1:, Host:, etc.)
      Preserves actual speaker names (e.g., "John Doe:", "Jane Smith:")
    - Collapses excessive blank lines
    - Optionally removes filler tokens (English-only, disabled by default
      for multi-language support)

    Note: This function is conservative to preserve speaker names detected via NER
    and to work with transcripts in any language. Only generic English patterns are removed.

    Args:
        text: Raw transcript text
        remove_timestamps: Whether to remove timestamp patterns like [00:12:34]
        normalize_speakers: Whether to remove generic speaker tags (preserves actual names)
        collapse_blank_lines: Whether to collapse multiple blank lines into single line
        remove_fillers: Whether to remove common English filler words (disabled by default)

    Returns:
        Cleaned transcript text
    """
    cleaned = text

    # Remove timestamps like [00:12:34] or [1:23:45]
    # This is language-agnostic (numbers work for all languages)
    if remove_timestamps:
        # Match patterns like [00:12:34], [1:23:45], [12:34]
        timestamp_pattern = r"\[\d{1,2}:\d{2}(?::\d{2})?\]"
        cleaned = re.sub(timestamp_pattern, "", cleaned)

    # Normalize speaker tags - ONLY remove generic patterns, preserve actual names
    # This is conservative to avoid removing real speaker names detected via NER
    if normalize_speakers:
        # Only match generic English patterns that are clearly not real names:
        # - "SPEAKER 1:", "Speaker 1:", "Speaker 2:" (all caps or title case with number)
        # - "Host:", "Guest:", "Interviewer:", "Interviewee:" (generic role labels)
        # - "Person 1:", "Person 2:" (generic person labels)
        #
        # We do NOT remove patterns that look like real names:
        # - "John Doe:", "Jane Smith:" (capitalized words without numbers/roles)
        # - Multi-word capitalized names
        #
        # Pattern explanation:
        # - (^|\n)\s*SPEAKER\s+\d+\s*: matches "SPEAKER 1:" at start of line
        #   (with optional leading whitespace)
        # - (^|\n)\s*Speaker\s+\d+\s*: matches "Speaker 1:" at start of line
        #   (with optional leading whitespace)
        # - (^|\n)\s*(Host|Guest|Interviewer|Interviewee)\s*: matches generic roles at start of line
        # - (^|\n)\s*Person\s+\d+\s*: matches "Person 1:" at start of line
        #
        # Note: We use (^|\n) to match start of string OR start of line (after newline)
        # This handles cases where timestamps were removed, leaving leading spaces
        generic_speaker_patterns = [
            r"(^|\n)\s*SPEAKER\s+\d+\s*:",  # "SPEAKER 1:" (all caps)
            r"(^|\n)\s*Speaker\s+\d+\s*:",  # "Speaker 1:" (title case)
            r"(^|\n)\s*(Host|Guest|Interviewer|Interviewee)\s*:",  # Generic roles
            r"(^|\n)\s*Person\s+\d+\s*:",  # "Person 1:"
        ]
        for pattern in generic_speaker_patterns:
            cleaned = re.sub(pattern, r"\1", cleaned, flags=re.IGNORECASE | re.MULTILINE)

    # Collapse excessive blank lines (3+ consecutive newlines -> 2 newlines)
    # This is language-agnostic
    if collapse_blank_lines:
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Optionally remove filler words/phrases (English-only, disabled by default)
    # Note: This is language-specific and won't work for non-English transcripts
    # Only enable if you're certain transcripts are English
    if remove_fillers:
        # Common English filler words/phrases (case-insensitive)
        # WARNING: These patterns are English-specific and may not work for other languages
        fillers = [
            r"\buh\b",
            r"\bum\b",
            r"\byou know\b",
            r"\bi mean\b",
            # Note: "like", "well", "so" are too common as legitimate words
            # Only remove them if they appear in specific filler contexts
        ]
        # Only remove fillers that appear at start of sentence or after punctuation
        for filler in fillers:
            # Match filler at start of line or after punctuation/space
            pattern = rf"(?:^|[\s\.\!\?])({filler})(?:\s|$)"
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE | re.MULTILINE)

    # Clean up extra whitespace (language-agnostic)
    cleaned = re.sub(r" +", " ", cleaned)  # Multiple spaces -> single space
    cleaned = re.sub(r"\n +", "\n", cleaned)  # Spaces at start of line
    cleaned = cleaned.strip()

    return cleaned


def remove_sponsor_blocks(
    text: str,
    *,
    diarization_segments: Optional[List[dict]] = None,
    host_speaker_id: Optional[str] = None,
    confidence_threshold: Optional[float] = None,
    input_is_adfree: bool = False,
) -> str:
    """Remove sponsor/advertisement blocks from transcript.

    Through the ``remove_commercials`` stage hook; the built-in owner is
    :class:`~podcast_scraper.cleaning.commercial.CommercialDetector` (confidence-scored
    patterns + positional heuristics). Without an owner the text comes back unchanged.

    Args:
        text: Transcript text potentially containing sponsor blocks
        diarization_segments: Optional timed segments with speaker ids
        host_speaker_id: Optional host speaker id for diarization-enhanced detection
        input_is_adfree: The text is the ad-free body, so it is returned as it is. The detector
            cut real content from text the ad cut had already cleaned, 5% or more of the words
            on about a quarter of the measured items (C197).

    Returns:
        Text with sponsor blocks removed
    """
    if input_is_adfree:
        return text

    from .. import stage_hooks

    return stage_hooks.remove_commercials(
        text,
        diarization_segments=diarization_segments,
        host_speaker_id=host_speaker_id,
        confidence_threshold=confidence_threshold,
    )


#: Outro patterns only apply within this many characters of the transcript END.
#: 2026-08-25 prod incident (#1822): "please subscribe" said in an episode's INTRO
#: matched `please (rate|review|subscribe).*?(?=\n\n|\Z)` with DOTALL, and because
#: clean_transcript's collapse_blank_lines had removed every `\n\n` boundary, the
#: lazy match ran to \Z — 111,800 of 113,694 chars deleted (98%). Outros are, by
#: definition, at the end; scoping the patterns to the tail makes an early match
#: structurally incapable of eating the episode.
_OUTRO_TAIL_CHARS = 4000

#: Reject any outro pass that removes more than this fraction of its input —
#: an outro is a sign-off, not the show. Belt-and-braces under the tail scope.
#: Only applied at real-transcript sizes: a short text can legitimately be
#: mostly outro (and the unit fixtures are exactly that shape).
_OUTRO_MAX_REMOVAL_RATIO = 0.5
_OUTRO_MIN_CHARS_FOR_FLOOR = 2000


def remove_outro_blocks(text: str) -> str:
    """Remove outro/closing blocks from the transcript TAIL.

    Patterns match only within the last ``_OUTRO_TAIL_CHARS`` characters (see the
    #1822 incident note above), and a result that lost more than
    ``_OUTRO_MAX_REMOVAL_RATIO`` of the input is rejected wholesale.

    Args:
        text: Transcript text potentially containing outro blocks

    Returns:
        Text with outro blocks removed
    """
    if not text:
        return text
    head, tail = text[:-_OUTRO_TAIL_CHARS], text[-_OUTRO_TAIL_CHARS:]
    cleaned_tail = tail
    for pattern in OUTRO_BLOCK_PATTERNS:
        cleaned_tail = re.sub(pattern, "", cleaned_tail, flags=re.IGNORECASE | re.DOTALL)
    cleaned = head + cleaned_tail
    if len(text) >= _OUTRO_MIN_CHARS_FOR_FLOOR and len(cleaned) < (
        len(text) * _OUTRO_MAX_REMOVAL_RATIO
    ):
        logger.warning(
            "remove_outro_blocks would remove %d of %d chars (>%.0f%%) — rejecting the "
            "pass and keeping the input (an outro is a sign-off, not the show; #1822)",
            len(text) - len(cleaned),
            len(text),
            _OUTRO_MAX_REMOVAL_RATIO * 100,
        )
        return text
    return cleaned


def remove_summarization_artifacts(text: str) -> str:
    """Remove artifacts that BART/LED models copy verbatim.

    These include formatting markers, speaker labels, and other
    non-content tokens that leak into summaries. This should be
    called before summarization to prevent garbage in output.

    Args:
        text: Text potentially containing artifacts

    Returns:
        Text with artifacts removed
    """
    cleaned = text
    for pattern in SUMMARIZATION_ARTIFACT_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    # Clean up any resulting double spaces or orphaned punctuation
    cleaned = re.sub(r" +", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?])", r"\1", cleaned)
    return cleaned.strip()


def artifact_scrub_v1(text: str) -> str:
    """Remove transcript artifacts and render tokens that leak into summaries.

    This function removes:
    - Bullet corruption (=-, -=)
    - Divider noise (///, \\\\)
    - Render/style tokens (TextColor, BgColor, etc.)
    - Spurious prefix artifacts (Subur-, Exting, etc.)

    These artifacts are often copied verbatim by summarization models,
    so removing them before chunking prevents them from echoing through
    both map and reduce stages.

    Args:
        text: Text potentially containing transcript artifacts

    Returns:
        Text with artifacts removed and normalized
    """
    # Artifact removal rules (applied in order)
    artifact_rules = [
        # Bullet corruption -> normalize to hyphen bullet
        (re.compile(r"\s*(?:=-|-=?=)\s*"), " - "),  # catches =- and variants
        (re.compile(r"\s*-\=\s*"), " - "),  # catches -=
        # Excess slashes/backslashes noise
        (re.compile(r"/{3,}"), "\n"),  # /// or more -> newline
        (re.compile(r"\\{3,}"), " "),  # \\\\\ -> space
        # Render/style tokens (CamelCase UI/render properties)
        (
            re.compile(
                r"\b(?:TextColor|BgColor|ForegroundColor|BackgroundColor|FontSize|FontWeight)\w*\b"
            ),
            "",
        ),
        # Spurious prefix artifacts
        (re.compile(r"\bSubur-\s*"), ""),  # "Subur-" prefix
        (re.compile(r"\bExting\w*\b", re.IGNORECASE), ""),  # Exting, extingacebook, etc.
        (re.compile(r"\bDesc-\w*\b", re.IGNORECASE), ""),  # Desc-/description-like artifacts
        # Clean up double spaces after removals
        (re.compile(r"[ \t]{2,}"), " "),
        (re.compile(r"\n{3,}"), "\n\n"),
    ]

    cleaned = text
    for pattern, replacement in artifact_rules:
        cleaned = pattern.sub(replacement, cleaned)

    return cleaned.strip()


def strip_garbage_lines(text: str) -> str:
    """Remove website boilerplate and navigation garbage from transcripts.

    BART/LED will surface garbage like "Back to Mail Online home page"
    as clean declarative sentences if not removed. This is the #1 easy win
    for transcript sanitation.

    This function handles TWO types of garbage:
    1. Line-level: Entire lines that are garbage (anchored patterns)
    2. Inline: Garbage phrases embedded within legitimate text

    Args:
        text: Text potentially containing garbage lines

    Returns:
        Text with garbage removed
    """
    # Step 1: Remove inline garbage (embedded within text)
    # These are very specific patterns safe to remove from anywhere
    for pattern in INLINE_GARBAGE_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Step 2: Remove garbage lines (anchored to line start)
    lines = text.splitlines()
    kept = []
    for ln in lines:
        stripped_ln = ln.strip()
        if not stripped_ln:
            kept.append(ln)  # Keep blank lines for structure
            continue
        # Check if line matches any garbage pattern (anchored to start)
        if any(re.match(p, stripped_ln, re.IGNORECASE) for p in GARBAGE_LINE_PATTERNS):
            continue
        kept.append(ln)
    return "\n".join(kept)


def is_junk_line(line: str) -> bool:
    """Detect lines dominated by punctuation or artifacts.

    Args:
        line: A single line of text to check

    Returns:
        True if the line is considered junk (mostly punctuation or known artifacts)

    Examples:
        >>> is_junk_line("////")
        True
        >>> is_junk_line("=-=-=-=-=-")
        True
        >>> is_junk_line("(Pause)")
        True
        >>> is_junk_line("Hello world")
        False
        >>> is_junk_line("")
        False
    """
    stripped = line.strip()
    if not stripped:
        return False
    # Lines that are mostly punctuation
    punct_ratio = sum(1 for c in stripped if c in "=/\\-_|") / len(stripped)
    if punct_ratio > 0.5:
        return True
    # Known artifacts
    artifacts = ["Desc-", "(Pause)", "[music]", "subscribe", "////"]
    return any(art.lower() in stripped.lower() for art in artifacts)


def strip_episode_header(text: str) -> str:
    """Remove episode title/metadata header block.

    Args:
        text: Transcript text possibly containing header metadata

    Returns:
        Text with header lines removed

    Examples:
        >>> text = "# My Podcast\\n## Episode 1\\nHost: Maya\\n\\nMaya: Welcome!"
        >>> result = strip_episode_header(text)
        >>> "# My Podcast" not in result
        True
        >>> "Host: Maya" not in result
        True
        >>> "Maya: Welcome!" in result
        True
    """
    patterns = [
        r"^#\s+.*?\n",  # Markdown H1: "# Title"
        r"^##\s+.*?\n",  # Markdown H2: "## Subtitle"
        r"^Host:\s*\w+.*?\n",  # "Host: Maya"
        r"^Guest:\s*\w+.*?\n",  # "Guest: Liam"
        r"^Guests?:\s*.*?\n",  # "Guests: A, B, C"
    ]
    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def anonymize_speakers(text: str) -> str:
    """Replace speaker names with anonymous labels (A:, B:, C:...).

    Args:
        text: Transcript text with speaker labels like "Maya: Hello"

    Returns:
        Text with anonymized labels like "A: Hello"

    Examples:
        >>> text = "Maya: Hi there\\nLiam: Hello\\nMaya: How are you?"
        >>> result = anonymize_speakers(text)
        >>> "A: Hi there" in result
        True
        >>> "B: Hello" in result
        True
        >>> "A: How are you?" in result
        True
        >>> "Maya" not in result
        True
        >>> "Liam" not in result
        True

        A titled speaker is anonymized too — this used to leak:

        >>> "Dr. Adam Rodman" not in anonymize_speakers("Dr. Adam Rodman: Hello")
        True
    """
    # An honorific prefix ("Dr.", "Prof.", "Sen.") used to defeat this entirely: the old pattern was
    # ``[A-Z][a-z]+`` optionally twice, so it anonymized "<First> <Last>:" but walked straight past
    # "Dr. Adam Rodman:" — the period is not a space. Titled speakers are overwhelmingly the GUESTS
    # (doctors, professors, senators), so the speaker-name leak this function exists to stop was
    # still wide open for exactly the people the episode is built around. Also allows a third name
    # token ("Ana Maria Cox:"), which the two-token cap dropped for the same silent reason.
    speaker_pattern = (
        r"^((?:(?:Dr|Mr|Mrs|Ms|Prof|Sen|Rep|Gov|Lt|Sgt|Capt|Rev|Fr)\.?\s+)?"
        r"[A-Z][a-z]+(?:\s[A-Z][a-z'’-]+){0,2})(?:\s*\([^)]+\))?\s*:"
    )
    speakers_seen: dict[str, str] = {}
    lines = text.splitlines()
    result = []

    for line in lines:
        match = re.match(speaker_pattern, line)
        if match:
            name = match.group(1)
            if name not in speakers_seen:
                speakers_seen[name] = chr(ord("A") + len(speakers_seen))
            anon = speakers_seen[name]
            line = re.sub(speaker_pattern, f"{anon}:", line)
        result.append(line)

    return "\n".join(result)


def strip_credits(text: str) -> str:
    """Remove podcast credits blocks from transcripts.

    Credits are grammatically perfect, compact, and named-entity rich.
    If not removed FIRST (before chunking), they become the highest-probability
    summary target when other content is filtered out.

    This MUST be applied before:
    - chunking
    - MAP
    - REDUCE
    - DISTILL

    Credits should never reach the model at all.

    Args:
        text: Text potentially containing credits

    Returns:
        Text with credit lines removed
    """
    lines = text.splitlines()
    kept = []
    for ln in lines:
        # Strip leading/trailing whitespace for accurate matching
        stripped_ln = ln.strip()
        if not stripped_ln:
            kept.append(ln)  # Keep blank lines for structure
            continue

        # Check if line matches any credit pattern, anchored to start of line
        if any(re.match(p, stripped_ln, re.IGNORECASE) for p in CREDIT_BLOCK_PATTERNS):
            continue
        kept.append(ln)
    return "\n".join(kept)


def clean_for_summarization(
    text: str,
    *,
    diarization_segments: Optional[List[dict]] = None,
    host_speaker_id: Optional[str] = None,
    confidence_threshold: Optional[float] = None,
    crosspromo_cue_patterns: Optional[List[str]] = None,
    input_is_adfree: bool = False,
) -> str:
    """High-level cleaner for BOTH:
      - offline .cleaned.txt generation
      - runtime summarization (if you want consistency)

    Pipeline:
    1. Strips credits FIRST (they're high-confidence targets if left in)
    2. Strips garbage lines (website boilerplate)
    3. Removes timestamps and normalizes speakers
    4. Removes sponsor blocks
    5. Removes outro blocks
    6. Removes summarization artifacts (Issue #283)

    NOTE: Show framing and anecdote removal are now DISABLED here.
    These were too aggressive and removed signal content.
    Light pruning should only happen AFTER DISTILL, not before MAP.

    Args:
        text: Raw transcript text
        input_is_adfree: The text is the ad-free body: step 4 (the commercial detector) is
            skipped; every other step runs (C197).

    Returns:
        Cleaned transcript text ready for summarization
    """
    # Excise an opening host-read cross-promo FIRST, while the text still matches
    # the diarization segment texts (before normalization). Diarization-driven:
    # a leading block by voices that never recur later (#1188). No-op without
    # segments.
    from .. import stage_hooks

    text = stage_hooks.excise_crosspromo(
        text,
        diarization_segments=diarization_segments,
        host_speaker_id=host_speaker_id,
        extra_cue_patterns=crosspromo_cue_patterns,
    )

    # Strip credits FIRST - they're high-confidence summary targets if left in
    # Credits are grammatically perfect, compact, and named-entity rich
    text = strip_credits(text)

    # Strip garbage lines - website boilerplate
    text = strip_garbage_lines(text)

    text = clean_transcript(
        text,
        remove_timestamps=True,
        normalize_speakers=True,
        collapse_blank_lines=True,
        remove_fillers=False,  # or True if you're sure it's all English
    )
    text = remove_sponsor_blocks(
        text,
        diarization_segments=diarization_segments,
        host_speaker_id=host_speaker_id,
        confidence_threshold=confidence_threshold,
        input_is_adfree=input_is_adfree,
    )
    text = remove_outro_blocks(text)
    text = remove_summarization_artifacts(text)

    # NOTE: remove_show_framing() and remove_anecdotes() are intentionally
    # NOT called here anymore. They were too aggressive and removed signal.
    # Light pruning should only happen AFTER DISTILL, not before MAP.

    return text.strip()


#: A bullet that is page furniture as a whole, and nothing else. Matched against one parsed bullet,
#: never against the reply: run over the raw JSON, ``\bTranscript\b[^.]*`` deleted from every
#: "transcript" to the next period inside the bullet strings, and prod stored "A fabricated" for
#: "A fabricated transcript purporting to show ..." (item 886, 2026-12-07; operator 2026-12-10).
_FURNITURE_BULLET = re.compile(
    r"(?:continue reading(?: below)?|read more(?: about [^.]*)?|more from [^.]*|advertisement"
    r"|sponsored content|sign up for [^.]*|subscribe to [^.]*|newsletter|transcript)[\s.:!…]*",
    re.IGNORECASE,
)


def drop_furniture_bullets(bullets: List[str]) -> List[str]:
    """The bullets that are not page furniture as a whole ("Continue Reading", "Subscribe to our
    newsletter."). A bullet that only mentions such a word ("The leaked transcript ...") stays.

    Examples:
        >>> drop_furniture_bullets(["A point.", "Read more about this topic.", "Transcript:"])
        ['A point.']
    """
    return [b for b in bullets if not _FURNITURE_BULLET.fullmatch(b.strip())]


def sanitize_summary(text: str) -> str:
    """Tidy one summary bullet's whitespace and stray periods; it deletes no words.

    Examples:
        >>> sanitize_summary("One.. two . three")
        'One. two. three'
    """
    if not text:
        return text

    cleaned = text
    # Line breaks are kept: a reply with one bullet per line parses into bullets only while
    # they are there. Spaces inside a line collapse; three or more breaks become a paragraph.
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)
    cleaned = re.sub(r" ?\n ?", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"\.[^\S\n]*\.+", ".", cleaned)  # Multiple periods -> single period
    cleaned = re.sub(r"[^\S\n]+\.", ".", cleaned)  # Space before period -> period
    cleaned = cleaned.strip()

    return cleaned
