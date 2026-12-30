"""Redact likely secrets from strings before logging or returning to callers.

Used for pipeline errors, API exception messages, and any user/server-provided text
that might echo tokens (Bearer, OpenAI-style keys, etc.).
"""

from __future__ import annotations

import re
from typing import Optional, Pattern

# Order matters: more specific patterns first.
_REDACT_PATTERNS: tuple[tuple[Pattern[str], str], ...] = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-~+/=]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(Basic\s+)[A-Za-z0-9+/=]+"), r"\1[REDACTED]"),
    # Google API keys (Gemini, Maps, etc.) — distinct from OpenAI sk-* keys
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{25,45}\b"), "AIza[REDACTED]"),
    (re.compile(r"\bsk-ant-api[A-Za-z0-9\-_]{8,}\b"), "sk-ant-[REDACTED]"),
    (re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{8,}\b"), "sk-proj-[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9\-_]{12,}\b"), "sk-[REDACTED]"),
    (
        re.compile(r"(?i)(api[_-]?key)([\"']?\s*[:=]\s*)([\"']?)[A-Za-z0-9\-_.]{8,}\3?"),
        r"\1\2\3[REDACTED]\3",
    ),
    (re.compile(r"(?i)(password)([\"']?\s*[:=]\s*)([\"']?)[^\s\"']{4,}\3?"), r"\1\2\3[REDACTED]\3"),
    (re.compile(r"(?i)(secret)([\"']?\s*[:=]\s*)([\"']?)[^\s\"']{4,}\3?"), r"\1\2\3[REDACTED]\3"),
)

_DEFAULT_MAX_LEN = 2000


def redact_for_log(text: Optional[str], *, max_len: int = _DEFAULT_MAX_LEN) -> str:
    """Return *text* with common token patterns replaced and length capped.

    Args:
        text: Raw message (may be None).
        max_len: Maximum length after redaction; longer strings are truncated with a suffix.

    Returns:
        Safe string for logs or external error fields.
    """
    if text is None:
        return ""
    s = str(text)
    if len(s) > max_len * 4:
        s = s[: max_len * 4]
    for pattern, repl in _REDACT_PATTERNS:
        s = pattern.sub(repl, s)
    if len(s) > max_len:
        s = s[:max_len] + "…[truncated]"
    return s


_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>()]+")


def _redacted_url(url: str) -> str:
    base, hash_mark, fragment = url.partition("#")
    base, question, query = base.partition("?")
    scheme, _sep, rest = base.partition("://")
    netloc, slash, path = rest.partition("/")
    if "@" in netloc:
        netloc = "[REDACTED]@" + netloc.rsplit("@", 1)[1]
    parts = []
    for part in query.split("&") if query else []:
        key, eq, value = part.partition("=")
        parts.append(f"{key}={'[REDACTED]' if value else ''}" if eq else "[REDACTED]")
    return f"{scheme}://{netloc}{slash}{path}{question}{'&'.join(parts)}{hash_mark}{fragment}"


def redact_urls(text: str) -> str:
    """*text* with each URL's credentials and every query value replaced, its scheme, host, path,
    query keys and fragment kept: an HTTP client's error names the request URL, and a key is
    often a query value (``?api_key=``) no token pattern knows."""
    return _URL.sub(lambda m: _redacted_url(m.group(0)), text)


def format_exception_for_log(exc: BaseException, *, max_len: int = _DEFAULT_MAX_LEN) -> str:
    """String form of *exc* after redaction (for ``logger...(..., %s, exc)`` replacements)."""
    return redact_for_log(str(exc), max_len=max_len)
