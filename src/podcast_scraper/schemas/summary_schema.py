"""Normalized summary output schema and parsing.

This module provides a stable, normalized schema for episode summaries with
strict parsing, validation, and repair capabilities.

The schema supports:
- Structured output from JSON mode providers (strict parsing)
- Best-effort parsing from text-only providers (heuristics, regex)
- Degraded status tracking when parsing fails
- Raw text preservation for failed parses
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

from podcast_scraper import config_constants

logger = logging.getLogger(__name__)

# Sentence-split fallback for prose: merge overflow so we do not emit dozens of fragments.
# Align with downstream budget (GI/KG default max bullets), not a fixed “summary length”.
_HEURISTIC_BULLET_CAP = config_constants.DEFAULT_SUMMARY_BULLETS_DOWNSTREAM_MAX
# Multi-paragraph heuristic: allow a bit more than sentence cap for explicit paragraph breaks.
_HEURISTIC_PARAGRAPH_CAP = max(24, _HEURISTIC_BULLET_CAP + 4)


class SummarySchema(BaseModel):
    """Normalized summary schema with validation.

    This schema defines the standard structure for episode summaries,
    ensuring consistency across all providers.

    Attributes:
        title: Episode summary title (optional, can be derived from episode title)
        bullets: List of key takeaways/bullet points (required)
        key_quotes: Optional list of notable quotes from the episode
        named_entities: Optional list of important entities mentioned
        timestamps: Optional list of timestamp references with descriptions
        status: Parsing status (valid, degraded, invalid). JSON with title + bullets
            is valid even if optional key_quotes / named_entities are omitted.
        raw_text: Original raw text if parsing was degraded/invalid
    """

    title: Optional[str] = Field(default=None, description="Summary title")
    bullets: List[str] = Field(default_factory=list, description="Key takeaways/bullet points")
    key_quotes: Optional[List[str]] = Field(
        default=None, description="Notable quotes from the episode"
    )
    named_entities: Optional[List[str]] = Field(
        default=None, description="Important entities mentioned"
    )
    timestamps: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Timestamp references with descriptions"
    )
    status: Literal["valid", "degraded", "invalid"] = Field(
        default="valid", description="Parsing status"
    )
    raw_text: Optional[str] = Field(default=None, description="Original raw text if parsing failed")

    @field_validator("bullets")
    @classmethod
    def validate_bullets(cls, v: List[str]) -> List[str]:
        """Reject a summary that carries no readable bullet.

        The emptiness check runs on the CLEANED list, not the input. It used to run first,
        so ``bullets=[]`` raised while ``bullets=["", "   "]`` was accepted and then filtered
        down to ``[]`` — the validator produced the exact object it exists to reject, and
        handed it back with ``status="valid"``.
        """
        cleaned = [bullet.strip() for bullet in v if bullet.strip()]
        if not cleaned:
            raise ValueError("bullets list cannot be empty")
        return cleaned

    @field_validator("key_quotes")
    @classmethod
    def validate_key_quotes(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """Validate key_quotes are non-empty strings."""
        if v is None:
            return None
        return [quote.strip() for quote in v if quote.strip()] or None

    def to_dict(self) -> Dict[str, Any]:
        """Convert schema to dictionary."""
        result: Dict[str, Any] = {
            "bullets": self.bullets,
            "status": self.status,
        }
        if self.title:
            result["title"] = self.title
        if self.key_quotes:
            result["key_quotes"] = self.key_quotes
        if self.named_entities:
            result["named_entities"] = self.named_entities
        if self.timestamps:
            result["timestamps"] = self.timestamps
        if self.raw_text:
            result["raw_text"] = self.raw_text
        return result


@dataclass
class ParseResult:
    """Result of summary parsing attempt."""

    schema: Optional[SummarySchema]
    success: bool
    error: Optional[str] = None
    repair_attempted: bool = False


#: json's messages for a backslash before a character that is no JSON escape, and for a ``\\u``
#: with no four hex digits after it.
_INVALID_ESCAPES = ("Invalid \\escape", "Invalid \\uXXXX escape")
_JSON_ESCAPES = frozenset('"\\/bfnrt')
_HEX = frozenset("0123456789abcdefABCDEF")


def _read_stray_backslashes(text: str) -> Tuple[str, int]:
    """*text* with each backslash that starts no JSON escape read as text.

    Prod 2026-12-23: a summary of an article about TLA+ was lost because its bullets wrote the
    language's operators (``\\in``, ``\\A``, ``/\\``) with one backslash, which no JSON escape
    starts. ``\\'`` reads as ``'``, as KG reads it; any other such backslash stays a backslash.
    Valid escapes are kept as written. Outside strings a backslash is invalid JSON either way.
    """
    out: List[str] = []
    read = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            nxt = text[i + 1 : i + 2]
            hex4 = text[i + 2 : i + 6]
            if nxt and nxt in _JSON_ESCAPES:
                out.append(ch + nxt)
                i += 2
            elif nxt == "u" and len(hex4) == 4 and set(hex4) <= _HEX:
                out.append(text[i : i + 6])
                i += 6
            elif nxt == "'":
                out.append("'")
                read += 1
                i += 2
            else:
                out.append("\\\\")
                read += 1
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), read


def describe_summary_reply_failure(text: str) -> str:
    """Why a summary reply was refused, for the log: the step that refused it, the JSON error,
    its position and the characters around it, and the reply's length and hash.

    Prod 2026-12-23: a lost summary's log held the reply's first 400 and last 200 characters, and
    the fault was in the 1,100 between them.
    """
    unfenced = _strip_markdown_json_fence((text or "").strip())
    digest = hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]
    try:
        json.loads(unfenced)
    except json.JSONDecodeError as err:
        near = unfenced[max(0, err.pos - 40) : err.pos + 40]
        return (
            f"step=json error={err.msg!r} pos={err.pos} near={near!r} "
            f"len={len(text)} sha256={digest}"
        )
    return f"step=schema len={len(text)} sha256={digest}"


def _structured_summary_json_parse_failed(unfenced: str) -> bool:
    """True when *unfenced* is not valid JSON (strict parse).

    Used to refuse prose heuristics on truncated Gemini-style blobs: if the model
    clearly intended a ``title`` + ``bullets`` object but ``json.loads`` fails,
    treating the tail as "sentences" produces a single toxic bullet and hides the
    failure from callers that only check ``ParseResult.success``.
    """
    try:
        json.loads(unfenced)
    except json.JSONDecodeError:
        return True
    return False


def _looks_like_structured_summary_json_contract(text: str) -> bool:
    """Heuristic: model tried to return the normalized JSON summary object.

    Matches prompts that ask for ``title`` + ``bullets`` / ``key_points`` / ``takeaways``, and an
    object that opens with its ``title`` key but lost the ``"bullets": [`` key before its strings
    (In Moscow's Shadows 274, 2026-12-07: the heuristics stored the raw object as its one bullet).
    Scoped to the opening of the payload to avoid scanning huge truncated blobs.
    """
    s = text.strip()
    if not s.startswith("{"):
        return False
    head = s[:8000].lower()
    return (
        '"bullets"' in head
        or '"key_points"' in head
        or '"takeaways"' in head
        or "'bullets'" in head
        or re.match(r'\{\s*"title"\s*:', head) is not None
    )


def _strip_markdown_json_fence(text: str) -> str:
    """Remove leading `` ```json `` / `` ``` `` and trailing `` ``` `` from LLM output.

    Models often emit `` ```json { ... } ``` `` on **one line** (no newline after the
    fence). Older repair logic only stripped `` ```json `` when followed by ``\\n``,
    which left the fence in place and broke ``json.loads``.
    """
    t = text.strip()
    if not t:
        return t
    t = re.sub(r"^```(?:json)?\s*", "", t, count=1, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def parse_summary_output(
    text: str, provider: Any, episode_title: Optional[str] = None
) -> ParseResult:
    """Parse summary output from provider response.

    This function attempts multiple parsing strategies:
    1. Strict JSON parsing (for JSON mode providers)
    2. Best-effort JSON parsing (repair malformed JSON)
    3. Heuristic text parsing (extract bullets, quotes, etc.)

    If (1) and (2) do not yield a schema but the text still looks like the
    structured JSON summary contract (e.g. ``{"title":...,"bullets":[...``) and
    strict JSON parse of the fence-stripped text still fails, (3) is skipped
    and ``success=False`` is returned so callers can fail the episode instead
    of storing a single degraded "bullet" of raw JSON.

    Args:
        text: Raw summary text from provider
        provider: Provider instance (for capability detection)
        episode_title: Optional episode title for context

    Returns:
        ParseResult with parsed schema or error information
    """
    if not text or not text.strip():
        return ParseResult(
            schema=None,
            success=False,
            error="Empty summary text",
        )

    text_stripped = text.strip()
    unfenced = _strip_markdown_json_fence(text_stripped)

    # Strategy 1: Try strict JSON parsing
    strict_error: Optional[json.JSONDecodeError] = None
    try:
        data = json.loads(unfenced)
        schema = _validate_and_create_schema(data, text, episode_title)
        if schema:
            return ParseResult(schema=schema, success=True)
    except json.JSONDecodeError as err:
        strict_error = err  # Not JSON, try other strategies

    # Strategy 1b: backslashes the model wrote as text (see _read_stray_backslashes).
    if strict_error is not None and strict_error.msg.startswith(_INVALID_ESCAPES):
        read_text, read = _read_stray_backslashes(unfenced)
        try:
            schema = _validate_and_create_schema(json.loads(read_text), text, episode_title)
        except json.JSONDecodeError:
            schema = None
        if read and schema:
            logger.warning(
                "summary reply held %d backslash(es) that start no JSON escape; read them as "
                "text and parsed it",
                read,
            )
            return ParseResult(schema=schema, success=True, repair_attempted=True)

    # Strategy 2: Try to repair malformed JSON
    repaired_json = _repair_json(text_stripped)
    if repaired_json:
        try:
            data = json.loads(repaired_json)
            schema = _validate_and_create_schema(data, text, episode_title)
            if schema:
                # #1878 policy: a repair that had to TERMINATE AN OPEN STRING fabricated the end
                # of the final bullet — mark degraded so a half-bullet summary is never trusted as
                # whole. Pure bracket-append (content complete, envelope missing) stays valid.
                if _closer_had_to_close_a_string(_strip_markdown_json_fence(text_stripped)):
                    schema.status = "degraded"
                return ParseResult(schema=schema, success=True, repair_attempted=True)
        except json.JSONDecodeError:
            pass  # Repair failed

    # Strategy 2b: a quoted term inside a string value (see _repair_inner_quotes).
    quoted = _repair_inner_quotes(unfenced)
    if quoted is not None:
        try:
            schema = _validate_and_create_schema(json.loads(quoted), text, episode_title)
        except json.JSONDecodeError:
            schema = None
        if schema:
            return ParseResult(schema=schema, success=True, repair_attempted=True)

    # Strategy 2c: a complete reply with one flaw (see _complete_reply_readings); only for a reply
    # the guard below would otherwise refuse, so a reply that parsed before parses as it did.
    if _looks_like_structured_summary_json_contract(unfenced):
        for data in _complete_reply_readings(unfenced):
            schema = _validate_and_create_schema(data, text, episode_title)
            if schema:
                return ParseResult(schema=schema, success=True, repair_attempted=True)

    if _looks_like_structured_summary_json_contract(
        unfenced
    ) and _structured_summary_json_parse_failed(unfenced):
        return ParseResult(
            schema=None,
            success=False,
            error=(
                "Structured summary JSON was incomplete or invalid (e.g. truncated). "
                "Skipping prose fallback; retry summarization for this episode."
            ),
        )

    # Strategy 3: Best-effort text parsing (use fence-stripped text)
    schema = _parse_text_heuristics(unfenced, episode_title)
    if schema:
        return ParseResult(
            schema=schema,
            success=True,
            repair_attempted=True,
        )

    # All strategies failed
    return ParseResult(
        schema=SummarySchema(
            bullets=[text[:200] + "..." if len(text) > 200 else text],
            status="invalid",
            raw_text=text,
        ),
        success=False,
        error="All parsing strategies failed",
    )


def _validate_and_create_schema(
    data: Dict[str, Any], raw_text: str, episode_title: Optional[str]
) -> Optional[SummarySchema]:
    """Validate parsed data and create SummarySchema.

    Args:
        data: Parsed JSON data
        raw_text: Original raw text
        episode_title: Optional episode title

    Returns:
        SummarySchema if valid, None otherwise
    """
    try:
        # Extract fields with defaults
        title = data.get("title") or episode_title
        bullets = data.get("bullets") or data.get("key_points") or data.get("takeaways") or []
        key_quotes = data.get("key_quotes") or data.get("quotes") or None
        named_entities = data.get("named_entities") or data.get("entities") or None
        timestamps = data.get("timestamps") or None

        # Ensure bullets is a list of strings
        if isinstance(bullets, str):
            bullets = [bullets]
        elif not isinstance(bullets, list):
            bullets = []

        # Normalize bullets
        bullets = [str(b).strip() for b in bullets if str(b).strip()]

        if not bullets:
            # Try to extract from summary field
            summary_text = data.get("summary") or data.get("text") or ""
            if summary_text:
                bullets = _extract_bullets_from_text(str(summary_text))

        if not bullets:
            return None  # Cannot create schema without bullets

        # JSON bullet summaries often omit key_quotes / named_entities; that is still a
        # complete contract when title (or episode_title fallback) and bullets exist.
        title_clean = title.strip() if isinstance(title, str) else ""
        if not title_clean:
            status: Literal["valid", "degraded", "invalid"] = "degraded"
        else:
            status = "valid"

        return SummarySchema(
            title=title,
            bullets=bullets,
            key_quotes=key_quotes,
            named_entities=named_entities,
            timestamps=timestamps,
            status=status,
            raw_text=None if status == "valid" else raw_text,
        )
    except Exception as e:
        logger.debug(f"Failed to create schema from data: {e}")
        return None


def _close_unterminated_json(text: str) -> Optional[str]:
    """Append the closing tokens a truncated-at-the-end JSON document is missing.

    2026-08-30 (#1878): two production summaries arrived as COMPLETE, coherent JSON that stopped
    one token early — the final bullet string properly closed, then the backend emitted
    ``finish_reason: stop`` without ever writing the trailing ``]`` and ``}``. The parser threw
    both away and the episodes shipped with no summary, even though every byte of content was
    present. This repairs exactly that shape: scan with full string/escape awareness, then close
    an unterminated trailing string and append the unclosed brackets in stack order.

    APPEND-ONLY by design: the input text is never modified, so this cannot corrupt a document —
    the worst case is the closed document still failing schema validation, which is where we
    already were. Returns None when the text is not bracket-open (nothing to fix) or is broken in
    a way appending cannot fix (e.g. mismatched closers), so callers can distinguish "repaired"
    from "not this failure mode".
    """
    stack = []
    in_string = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = in_string
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return None  # mismatched closer — appending cannot fix this document
            stack.pop()
    if not stack and not in_string:
        return None  # already balanced — the failure is something else
    suffix = ('"' if in_string else "") + "".join(reversed(stack))
    return text + suffix


_VALUE_OPENERS = "“„«"
_STRING_ENDERS = ",]}:"


def _repair_inner_quotes(text: str) -> Optional[str]:
    """The JSON with the quotes of a quoted term inside a string value escaped; ``None`` when
    nothing needed it.

    A bullet that opens with a quoted term broke the string around it: ``["AGI-pilled" describes
    ...`` (news, 2026-11-18) and ``[“Are We Cooking?” rebrand ...`` (prod podcast, 2026-11-08),
    both summaries lost after the re-roll. A ``"`` inside a string closes it only when the next
    non-space character can follow a string (``,`` ``]`` ``}`` ``:``); any other is escaped. A
    value that opens with a typographic quote gets the ``"`` it lacks. A string left with an odd
    number of escaped quotes, not opening with one, had its term's opening quote taken as the
    delimiter: it is put back. Content is never dropped, only quotes escaped or added.
    """
    out: List[str] = []
    in_string = False
    escaped = False
    repaired = False
    start = 0
    inner = 0
    last = ""
    n = len(text)
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
                out.append(ch)
            elif ch == "\\":
                escaped = True
                out.append(ch)
            elif ch == '"':
                j = i + 1
                while j < n and text[j].isspace():
                    j += 1
                if j >= n or text[j] in _STRING_ENDERS:
                    if inner % 2 == 1 and not "".join(out[start : start + 2]) == '\\"':
                        out.insert(start, '\\"')
                    in_string = False
                    last = '"'
                    out.append(ch)
                else:
                    out.append('\\"')
                    inner += 1
                    repaired = True
            else:
                out.append(ch)
            continue
        if ch == '"':
            in_string, inner = True, 0
            out.append(ch)
            start = len(out)
        elif ch in _VALUE_OPENERS and last in "[,:":
            in_string, inner = True, 0
            out.append('"')
            start = len(out)
            out.append(ch)
            repaired = True
        else:
            out.append(ch)
            if not ch.isspace():
                last = ch
    return "".join(out) if repaired and not in_string else None


def _complete_reply_readings(text: str) -> Iterator[Any]:
    """The parses of a reply that is complete but has one flaw, in order; nothing is made up.

    Batch 3 item 30, 15 prod replies (2026-10-15 to 2026-12-11) the parser refused:

    - a raw newline inside a string, before its closing quote (1): parsed with ``strict=False``;
    - a complete object followed by more text, a second object, ``---`` or a stray ``}`` (6): the
      first object (``raw_decode``);
    - a string whose closing quote is missing where a newline and then ``]`` or the next bullet's
      ``"`` follow it (8): :func:`_close_strings_at_line_ends`.

    Unlike #1878's truncation, the bullet's end and the closing brackets are in the reply, so the
    summary stays ``valid``.
    """
    try:
        yield json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass
    try:
        yield json.JSONDecoder().raw_decode(text)[0]
    except json.JSONDecodeError:
        pass
    closed = _close_strings_at_line_ends(text)
    if closed is not None:
        try:
            yield json.loads(closed)
        except json.JSONDecodeError:
            pass


def _close_strings_at_line_ends(text: str) -> Optional[str]:
    """The text with ``"`` added where a string runs into a newline followed by ``]`` (``",``
    when the next bullet's ``"`` follows); ``None`` when no string does, or one runs into a
    newline followed by anything else."""
    out: List[str] = []
    in_string = False
    escaped = False
    closed = False
    n = len(text)
    for i, ch in enumerate(text):
        if in_string and ch == "\n" and not escaped:
            j = i
            while j < n and text[j].isspace():
                j += 1
            if j >= n or text[j] not in ']"':
                return None
            out.append('"' if text[j] == "]" else '",')
            in_string, closed = False, True
        elif escaped:
            escaped = False
        elif ch == "\\":
            escaped = in_string
        elif ch == '"':
            in_string = not in_string
        out.append(ch)
    return "".join(out) if closed else None


def _closer_had_to_close_a_string(text: str) -> bool:
    """True when ``_close_unterminated_json`` would need to terminate an open string.

    The policy split (#1878 review): pure bracket-append means the content was COMPLETE and only
    the envelope was missing — that repairs to ``status="valid"``. Closing an unterminated STRING
    means the final bullet was cut mid-sentence and the repair fabricated its ending — that ships
    as ``status="degraded"`` so downstream (and the operator) can see a half-bullet summary for
    what it is instead of trusting it as whole.
    """
    in_string = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = in_string
            continue
        if ch == '"':
            in_string = not in_string
    return in_string


def _repair_json(text: str) -> Optional[str]:
    """Attempt to repair malformed JSON.

    Common repairs:
    - Remove markdown code fences
    - Remove trailing commas
    - Close unterminated trailing strings/brackets (append-only — see
      ``_close_unterminated_json`` for the production failure that demanded it)

    Args:
        text: Potentially malformed JSON text

    Returns:
        Repaired JSON string if possible, None otherwise
    """
    text = _strip_markdown_json_fence(text)

    # Remove trailing commas (simple heuristic)
    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)

    text = text.strip()
    if not text:
        return None

    closed = _close_unterminated_json(text)
    if closed is not None:
        try:
            json.loads(closed)
            return closed
        except json.JSONDecodeError:
            pass  # closing did not make it valid; return the milder repairs below

    return text


def _parse_text_heuristics(text: str, episode_title: Optional[str]) -> Optional[SummarySchema]:
    """Parse summary from plain text using heuristics.

    Extracts:
    - Bullets from bullet points (•, -, *, etc.)
    - Quotes from quoted text
    - Entities from capitalized phrases

    Args:
        text: Plain text summary
        episode_title: Optional episode title

    Returns:
        SummarySchema if parsing succeeds, None otherwise
    """
    bullets = _extract_bullets_from_text(text)
    if not bullets:
        return None

    key_quotes = _extract_quotes_from_text(text)
    named_entities = _extract_entities_from_text(text)

    return SummarySchema(
        title=episode_title,
        bullets=bullets,
        key_quotes=key_quotes if key_quotes else None,
        named_entities=named_entities if named_entities else None,
        status="degraded",  # Heuristic parsing is always degraded
        raw_text=text,
    )


def _extract_bullets_from_text(text: str) -> List[str]:
    """Extract bullet points from text.

    Supports:
    - • bullet points
    - - dashes
    - * asterisks
    - Numbered lists
    """
    bullets = []

    # Pattern for bullet points
    bullet_patterns = [
        r"^[\s]*[•\-\*]\s+(.+)$",  # •, -, or *
        r"^[\s]*\d+[\.\)]\s+(.+)$",  # Numbered lists
    ]

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        for pattern in bullet_patterns:
            match = re.match(pattern, line)
            if match:
                bullets.append(match.group(1).strip())
                break

    # If no bullets found, try to split by paragraphs
    if not bullets:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paragraphs) == 1 and len(paragraphs[0]) > 200:
            # Single prose block (common for LLMs asked for "paragraphs"): split sentences
            raw = paragraphs[0].strip()
            sentences = re.split(r"(?<=[.!?])\s+", raw)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 12]
            cap = _HEURISTIC_BULLET_CAP
            if len(sentences) <= cap:
                bullets = sentences
            else:
                # Merge tail so we do not return dozens of tiny bullets
                head = sentences[: cap - 1]
                tail = " ".join(sentences[cap - 1 :])
                bullets = head + ([tail] if tail else [])
        else:
            bullets = paragraphs[:_HEURISTIC_PARAGRAPH_CAP]

    return bullets


def _extract_quotes_from_text(text: str) -> List[str]:
    """Extract quoted text from summary."""
    # Pattern for quoted text
    quote_pattern = r'["""]([^"""]+)["""]'
    quotes = re.findall(quote_pattern, text)
    return [q.strip() for q in quotes if q.strip()][:5]  # Limit to 5 quotes


def _extract_entities_from_text(text: str) -> List[str]:
    """Extract named entities (capitalized phrases) from text."""
    # Simple heuristic: extract capitalized phrases
    # This is a basic implementation; could be enhanced with NER
    entity_pattern = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b"
    entities = re.findall(entity_pattern, text)
    # Filter out common words
    common_words = {"The", "This", "That", "These", "Those", "A", "An"}
    entities = [e for e in entities if e not in common_words]
    return list(set(entities))[:10]  # Limit to 10 unique entities


def validate_summary_schema(data: Dict[str, Any]) -> bool:
    """Validate that data conforms to SummarySchema.

    Args:
        data: Dictionary to validate

    Returns:
        True if valid, False otherwise
    """
    try:
        SummarySchema(**data)
        return True
    except Exception:
        return False
