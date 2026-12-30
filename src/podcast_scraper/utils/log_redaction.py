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


# A URL runs to whitespace or a character no client sends unencoded and free text uses around it.
# Parentheses and quotes stay in: a password or a value may hold them, and cutting there leaves
# the rest of it in the text.
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"<>]+")
_CLOSER = {"(": ")", "'": "'", "[": "]"}


def _redacted_params(params: str) -> str:
    parts = []
    for part in params.split("&") if params else []:
        key, eq, value = part.partition("=")
        parts.append(f"{key}={'[REDACTED]' if value else ''}" if eq else "[REDACTED]")
    return "&".join(parts)


def _redacted_fragment(fragment: str) -> str:
    """A fragment that carries parameters (an OAuth reply's ``#access_token=``, a hash route's
    ``#/cb?code=``) has their values replaced; an anchor (``#section-2``) is kept."""
    route, question, query = fragment.partition("?")
    if question:
        return f"{route}?{_redacted_params(query)}"
    if "=" in fragment:
        return _redacted_params(fragment)
    return fragment


def _redacted_url(url: str) -> str:
    scheme, _sep, rest = url.partition("://")
    # The authority ends at the first "/", "?" or "#" after its last "@": a password may hold an
    # "@", and an "@" further on, in the path, is not userinfo.
    head = len(rest)
    for mark in "/?#":
        at = rest.find(mark)
        if at != -1:
            head = min(head, at)
    at = rest.rfind("@", 0, head)
    if at != -1:
        tail = rest[at + 1 :]
        stops = [i for i in (tail.find(m) for m in "/?#") if i != -1]
        host_end = at + 1 + (min(stops) if stops else len(tail))
        netloc, rest = "[REDACTED]@" + rest[at + 1 : host_end], rest[host_end:]
    else:
        netloc, rest = rest[:head], rest[head:]
    base, hash_mark, fragment = rest.partition("#")
    path, question, query = base.partition("?")
    query = _redacted_params(query) if question else ""
    fragment = _redacted_fragment(fragment) if hash_mark else ""
    return f"{scheme}://{netloc}{path}{question}{query}{hash_mark}{fragment}"


def _redacted_match(match: "re.Match[str]") -> str:
    url, trail = match.group(0), ""
    before = match.string[match.start() - 1] if match.start() else ""
    closer = _CLOSER.get(before)
    if closer and url.endswith(closer):
        url, trail = url[:-1], closer
    elif url.endswith(")") and url.count("(") < url.count(")"):
        url, trail = url[:-1], ")"
    return _redacted_url(url) + trail


def redact_urls(text: str) -> str:
    """*text* with each URL's credentials and every query value replaced, its scheme, host, path,
    query keys and fragment kept: an HTTP client's error names the request URL, and a key is
    often a query value (``?api_key=``) no token pattern knows. A fragment's parameters are query
    values too. A URL opened by a quote or a bracket, or inside parentheses it does not
    balance, ends before the closing one."""
    return _URL.sub(_redacted_match, text)


def format_exception_for_log(exc: BaseException, *, max_len: int = _DEFAULT_MAX_LEN) -> str:
    """String form of *exc* after redaction (for ``logger...(..., %s, exc)`` replacements)."""
    return redact_for_log(str(exc), max_len=max_len)
