"""An error or reason text capped to a length without losing its words to a long path.

Every place that stores, logs or shows an error's text at a bounded length goes through
:func:`cap_reason` (batch 4 item 10, then audit D24): a cut from the end dropped the words after
a long path ("... is unreadab").
"""

from __future__ import annotations

import re

#: A path-like run: non-space characters with at least one slash.
_PATH_TOKEN = re.compile(r"[^\s'\"]*/[^\s'\"]*")
_PATH_CUT = "…"
_PATH_KEEP_MIN = 16


def cap_reason(reason: str, max_len: int) -> str:
    """At most ``max_len`` characters, the reason's words kept whole where a path made it long.

    Over the cap, the longest path loses its middle first, keeping its start and more of its end
    (the file name); only text with no path left to shorten is cut at the end.
    """
    while len(reason) > max_len:
        paths = [m for m in _PATH_TOKEN.finditer(reason) if len(m.group()) > _PATH_KEEP_MIN + 1]
        if not paths:
            return reason[:max_len]
        m = max(paths, key=lambda found: len(found.group()))
        path = m.group()
        keep = max(len(path) - (len(reason) - max_len) - len(_PATH_CUT), _PATH_KEEP_MIN)
        head = keep // 3
        shorter = path[:head] + _PATH_CUT + path[len(path) - (keep - head) :]
        if len(shorter) >= len(path):
            return reason[:max_len]
        reason = reason[: m.start()] + shorter + reason[m.end() :]
    return reason
