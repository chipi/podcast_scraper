"""An error or reason text capped to a length without losing the words at its end.

Every place that stores, logs or shows an error's text at a bounded length goes through
:func:`cap_reason` (batch 4 item 10, then audit D24): a cut from the end dropped the words after
a long path ("... is unreadab"), and after a long quoted value ("'...' is not of type 'object'").
"""

from __future__ import annotations

import re

#: An unbroken run: no space, no quote (a path, a URL, a quoted value's inside).
_RUN_TOKEN = re.compile(r"[^\s'\"]+")
_CUT = "…"
_RUN_KEEP_MIN = 16


def cap_reason(reason: str, max_len: int) -> str:
    """At most ``max_len`` characters, the reason's start and its end both kept.

    Over the cap, the longest unbroken run loses its middle first, keeping its start and more of
    its end (a path's file name); text with no run left to shorten keeps its first third and its
    end, its middle elided.
    """
    while len(reason) > max_len:
        runs = [m for m in _RUN_TOKEN.finditer(reason) if len(m.group()) > _RUN_KEEP_MIN + 1]
        if not runs:
            return _elide_middle(reason, max_len)
        m = max(runs, key=lambda found: len(found.group()))
        run = m.group()
        keep = max(len(run) - (len(reason) - max_len) - len(_CUT), _RUN_KEEP_MIN)
        head = keep // 3
        shorter = run[:head] + _CUT + run[len(run) - (keep - head) :]
        if len(shorter) >= len(run):
            return _elide_middle(reason, max_len)
        reason = reason[: m.start()] + shorter + reason[m.end() :]
    return reason


def _elide_middle(text: str, max_len: int) -> str:
    keep = max_len - len(_CUT)
    if keep < 2:
        return text[:max_len]
    head = keep // 3
    return text[:head] + _CUT + text[len(text) - (keep - head) :]
