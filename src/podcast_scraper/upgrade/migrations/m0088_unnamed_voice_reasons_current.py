"""0088 — each stored voice reason is the one Common now writes (batch 4 A3, D6, item 82).

Record: ``docs/wip/changes/0088_unnamed_voice_reasons_current.md``. Common's
``build_speaker_diagnostics`` (de1ef4e1) gives every unnamed voice a reason and a named voice
none. ``_why_unresolved`` now says first what unnamed a voice: an ad voice is typed commercial and
never named, and a voice whose ``source`` is not ``raw`` was named by a rung and then had the name
taken off. A show-centric feed's unnamed host gets its own reason before either. Each of those
follows from what the sidecar stores (the entry's ``voice_type``, ``source`` and ``role``, and the
sidecar's ``summary.show_centric``). A raw voice's reason depends on run-time evidence the entry
does not store, and its wording did not change, so a raw voice is left as it is.

Sidecars written before de1ef4e1 give those voices a raw voice's reason, some unnamed ad voices
carry no reason, and older writers left ``reason`` and ``expected`` on voices named later. For
each entry the rule rewrites the reason, adds it, or removes both keys from a named voice; nothing
else in the body moves.

Writes ``item_sidecars`` of kind ``speaker_diagnostics`` only: the body and ``updated_at``, which
is what moves the feed's diagnostics stamp. Verify, in the apply's transaction: no entry differs
from the rule. Undo restores the receipts, ``updated_at`` included.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import func, text
from sqlalchemy.engine import Connection

from ..rows import RowContext, RowMigration, RowResult

MIGRATION_ID = "0088_unnamed_voice_reasons_current"

#: Common's reason for a show-centric feed's unnamed host, given before ``_why_unresolved``.
SHOW_CENTRIC = "show-centric feed — host name not expected"

#: The keys Common writes only for an unnamed voice, so a named entry carries neither.
NAMED_DROPS = ("reason", "expected")

_COUNTS = (
    "sidecars_read",
    "sidecars_changed",
    "reasons_rewritten",
    "reasons_added",
    "reasons_removed",
)

_DIAGNOSTICS = (
    "select item_id, body from corpus.item_sidecars"
    " where kind = 'speaker_diagnostics' order by item_id"
)


def show_centric_of(body: Any) -> bool:
    """Whether the sidecar was written for a show-centric feed (``summary.show_centric``)."""
    summary = body.get("summary") if isinstance(body, dict) else None
    return isinstance(summary, dict) and summary.get("show_centric") is True


def current_reason(entry: Dict[str, Any], show_centric: bool) -> Optional[str]:
    """Common's reason for an unnamed entry, where the stored entry alone decides it; None for a
    raw voice, whose reason also depends on run-time evidence."""
    if show_centric and entry.get("role") == "host":
        return SHOW_CENTRIC
    if entry.get("voice_type") == "commercial":
        return "an ad voice (typed commercial): ad voices are not named"
    if entry.get("source") == "talk_floor":
        return "named, then removed by the talk floor (too little talk to name)"
    if entry.get("source") != "raw":
        return f"named, then removed by {entry.get('source')}"
    return None


def action_for(entry: Any, show_centric: bool) -> Optional[Tuple[str, Optional[str]]]:
    """What the rule does to one stored entry: ``("remove", None)`` for a named voice holding a
    ``reason`` or ``expected``; ``("add", text)`` or ``("rewrite", text)`` for an unnamed one
    whose reason is missing or differs from Common's; None when the entry already agrees or the
    rule cannot decide it."""
    if not isinstance(entry, dict):
        return None
    if entry.get("named"):
        return ("remove", None) if any(k in entry for k in NAMED_DROPS) else None
    want = current_reason(entry, show_centric)
    if want is None:
        return None
    if "reason" not in entry:
        return ("add", want)
    if entry["reason"] == want:
        return None
    return ("rewrite", want)


def reasons_current(body: Any) -> Tuple[Any, Dict[str, int]]:
    """``body`` with the rule applied, and how many reasons were rewritten, added and removed; the
    body itself, untouched, when the rule changes nothing."""
    done = {"rewrite": 0, "add": 0, "remove": 0}
    voices = body.get("voices") if isinstance(body, dict) else None
    if not isinstance(voices, list):
        return body, done
    show = show_centric_of(body)
    if not any(action_for(e, show) for e in voices):
        return body, done
    after = copy.deepcopy(body)
    for e in after["voices"]:
        act = action_for(e, show)
        if act is None:
            continue
        if act[0] == "remove":
            for key in NAMED_DROPS:
                e.pop(key, None)
        else:
            e["reason"] = act[1]
        done[act[0]] += 1
    return after, done


class UnnamedVoiceReasonsCurrentMigration(RowMigration):
    """0088: each stored voice reason is the one Common now writes."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 onwards.
    to_version = "2.8.38"
    description = "Store each speaker-diagnostics voice reason as Common now writes it"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Rewrite each speaker-diagnostics sidecar the rule changes, one receipt per sidecar; the
        items touched are those sidecars' items."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        touched = set()
        for item, body in ctx.conn.execute(text(_DIAGNOSTICS)).all():
            counts["sidecars_read"] += 1
            after, done = reasons_current(body)
            if not any(done.values()):
                continue
            ctx.rows.update(
                "item_sidecars",
                {"item_id": item, "kind": "speaker_diagnostics"},
                {"body": after, "updated_at": func.now()},
            )
            counts["sidecars_changed"] += 1
            counts["reasons_rewritten"] += done["rewrite"]
            counts["reasons_added"] += done["add"]
            counts["reasons_removed"] += done["remove"]
            touched.add(int(item))
        return RowResult(
            item_ids=touched,
            message=(
                f"{counts['reasons_rewritten']} reason(s) rewritten,"
                f" {counts['reasons_added']} added and {counts['reasons_removed']} removed in"
                f" {counts['sidecars_changed']} of {counts['sidecars_read']}"
                " speaker-diagnostics sidecar(s)"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """No stored entry differs from the rule, re-read in the apply's transaction."""
        bad = [
            int(item)
            for item, body in conn.execute(text(_DIAGNOSTICS)).all()
            if any(reasons_current(body)[1].values())
        ]
        if bad:
            return False, f"{len(bad)} sidecar(s) still differ from the rule, e.g. items {bad[:5]}"
        return True, "every stored voice reason is the one Common now writes"
