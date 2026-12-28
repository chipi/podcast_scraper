"""Defensive JSON parsing helpers for LLM provider responses.

LLM APIs (especially Gemini) sometimes return malformed JSON:
- Markdown code fences wrapping valid JSON
- Duplicate JSON objects on separate lines
- Raw control characters inside string values

This module provides a single ``parse_llm_json()`` entry point that
handles all known edge cases.  Use it for every ``json.loads()`` call
on LLM output instead of raw ``json.loads()``.

See GitHub #583 for the full inventory of issues.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

#: json's messages for a backslash that starts no JSON escape: before any other character, and a
#: ``\\u`` without four hex digits after it.
INVALID_ESCAPE_ERRORS = ("Invalid \\escape", "Invalid \\uXXXX escape")
_JSON_ESCAPES = frozenset('"\\/bfnrt')
_HEX = frozenset("0123456789abcdefABCDEF")


def read_stray_backslashes(text: str) -> Tuple[str, int]:
    """*text* with each backslash inside a JSON string that starts no JSON escape read as text,
    and how many were read.

    Models write backslashes as text: a TLA+ operator (``\\in``, ``/\\``), a ``\\'``. One is
    enough to make the whole reply invalid JSON (prod 2026-12-23, a summary; rehearsal 2026-12-20,
    two KG replies). ``\\'`` reads as ``'``; any other such backslash stays a backslash. Valid
    escapes and everything outside strings are kept as written, so valid JSON comes back unchanged.
    """
    out: List[str] = []
    in_string = False
    read = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string and ch == "\\":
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
        if ch == '"':
            in_string = not in_string
        out.append(ch)
        i += 1
    return "".join(out), read


def loads_reply(text: str, **kwargs: Any) -> Any:
    """``json.loads`` of a model's reply, reading its stray backslashes as text when json stops on
    one (:func:`read_stray_backslashes`).

    A reply that is still not JSON raises the error of the read text: ``err.doc`` is that text,
    and ``err.pos`` a place in it.
    """
    return loads_reply_counted(text, **kwargs)[0]


def loads_reply_counted(text: str, **kwargs: Any) -> Tuple[Any, int]:
    """:func:`loads_reply`, and the number of stray backslashes it read as text (0 when json read
    the reply as written), so a caller holding the run's metrics can count the reply."""
    try:
        return json.loads(text, **kwargs), 0
    except json.JSONDecodeError as err:
        if not err.msg.startswith(INVALID_ESCAPE_ERRORS):
            raise
        read, count = read_stray_backslashes(text)
    value = json.loads(read, **kwargs)
    logger.warning(
        "model reply held %d backslash(es) that start no JSON escape; read them as text", count
    )
    return value, count


def strip_code_fences(text: str) -> str:
    """Strip markdown code fences (``\\`\\`\\`json ... \\`\\`\\```) from LLM responses."""
    stripped = re.sub(r"^```(?:json)?\s*\n?", "", text.strip(), flags=re.MULTILINE)
    stripped = re.sub(r"\n?```\s*$", "", stripped.strip(), flags=re.MULTILINE)
    return stripped.strip()


def parse_llm_json(raw: str) -> Dict[str, Any]:
    """Parse JSON from an LLM response, handling known provider quirks.

    Applies defenses in order:

    1. Strip markdown code fences (Anthropic, Mistral, sometimes Gemini)
    2. ``json.loads(strict=False)`` to tolerate control characters (Gemini)
    3. First-line fallback for duplicate JSON objects (Gemini)
    4. Empty-object fallback if all parsing fails

    Args:
        raw: Raw text from LLM response (may include fences, duplicates, etc.)

    Returns:
        Parsed dict.  Returns ``{}`` if all parsing attempts fail.
    """
    if not raw or not raw.strip():
        return {}

    cleaned = strip_code_fences(raw)

    # Attempt 1: full text, strict=False
    try:
        result = loads_reply(cleaned, strict=False)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # Attempt 2: first line only (handles duplicate JSON objects)
    first_line = cleaned.split("\n")[0].strip()
    if first_line:
        try:
            result = loads_reply(first_line, strict=False)
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    # Attempt 3: find first { ... } block via regex
    m = re.search(r"\{[\s\S]*?\}", cleaned)
    if m:
        try:
            result = loads_reply(m.group(0), strict=False)
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    return {}
