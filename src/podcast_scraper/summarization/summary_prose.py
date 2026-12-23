"""The episode summary's prose forms, read from a summary reply (record ``summary_prose``, D1).

The bullets come out of the reply through :func:`podcast_scraper.schemas.parse_summary_output`;
the prose is read here from the same reply text, beside that parser, which keeps its bullet rules.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterator, Mapping, Optional

from ..schemas.summary_schema import (
    _closer_had_to_close_a_string,
    _complete_reply_readings,
    _repair_json,
    _strip_markdown_json_fence,
)

#: The reply keys a summary's prose forms come from, as the shared summary spec names them.
PROSE_KEYS = ("summary", "summary_long")


def _readings(text: str) -> Iterator[Any]:
    unfenced = _strip_markdown_json_fence(text)
    try:
        yield json.loads(unfenced)
    except json.JSONDecodeError:
        pass
    yield from _complete_reply_readings(unfenced)
    # A repair that had to close an open string made up that string's end, and the prose may be
    # the string it closed; only a repair that appended brackets is read.
    repaired = _repair_json(text.strip())
    if repaired and not _closer_had_to_close_a_string(unfenced):
        try:
            yield json.loads(repaired)
        except json.JSONDecodeError:
            pass


def is_structured_reply(text: Any) -> bool:
    """True when *text* is a reply in a summary's JSON contract, not prose: it opens a JSON
    object or array, cut off or not, or a reading of it is an object."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _strip_markdown_json_fence(text).startswith(("{", "[")):
        return True
    return any(isinstance(data, dict) for data in _readings(text))


def prose_fields(text: Any) -> Dict[str, str]:
    """``{"summary": ..., "summary_long": ...}`` from a summary reply, each only when present.

    A form is present when the reply's first JSON object reading has it as a non-empty string.
    Plain prose, a reply with no such key, and a key holding anything but text give nothing.
    """
    if not isinstance(text, str) or not text.strip():
        return {}
    for data in _readings(text):
        if isinstance(data, dict):
            return {
                key: data[key].strip()
                for key in PROSE_KEYS
                if isinstance(data.get(key), str) and data[key].strip()
            }
    return {}


def shown_summary(summary: Any) -> Optional[str]:
    """The summary an episode shows, from its stored ``summary`` block; every reader takes it here.

    The prose ``summary``; an episode without prose shows its first two stored bullets joined, as
    before the prose existed (the operator's decision of 2026-12-23). ``raw_text`` and
    ``short_summary`` are not read: the first is a failed parse's reply, the second a copy of the
    join.
    """
    if not isinstance(summary, Mapping):
        return None
    prose = summary.get("summary")
    if isinstance(prose, str) and prose.strip():
        return prose.strip()
    bullets = summary.get("bullets")
    if not isinstance(bullets, list):
        return None
    kept = [b.strip() for b in bullets if isinstance(b, str) and b.strip()]
    return " ".join(kept[:2]) or None
