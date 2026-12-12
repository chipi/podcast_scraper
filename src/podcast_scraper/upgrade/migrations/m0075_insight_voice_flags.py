"""0075 — every served insight's voice flags are what the writer stamps from its quotes (batch 3;
rebuilds the withdrawn 0060).

Record: ``docs/wip/changes/0075_insight_voice_flags.md``. Per served podcast insight, from its
first supporting quote (``insight_support.ord``, then evidence id) and that quote's segment, as
Common's GI writer stamps it (``gi/pipeline.py`` ``_voice_type_for_char_range``,
``_voice_flags_for_insight``): ``speaker_voice_type`` is the segment's type, else ``unknown`` for a
raw label (``is_raw_speaker_label``), else none; ``surfaceable`` is false for commercial,
unknown and unidentified, else NULL (shown); ``routing_tag`` and ``salience`` follow from ``tier``,
``grounded`` and ``surfaceable`` (``m0072.route_and_tag``, Common ``_apply_route_and_tag``). An
insight with no quote keeps its stored flags (the operator, 2026-12-12: the writer would show it
again). Writes ``insights`` only.

Verify, in the apply's transaction: no served insight differs from the rule. Undo restores the
receipts.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.engine import Connection

from ...graph_id_utils import is_raw_speaker_label
from ..rows import RowContext, RowMigration, RowResult
from .m0072_published_names_completed import route_and_tag

MIGRATION_ID = "0075_insight_voice_flags"
NOT_SURFACEABLE = frozenset({"commercial", "unknown", "unidentified"})

_COUNTS = ("insights_read", "insights_changed", "type_changed", "surfaceable_changed")

#: Each served podcast insight with its first quote's segment (none when it has no quote).
_INSIGHTS = (
    "with fq as (select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq"
    " from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id"
    " order by su.insight_id, su.ord, e.evidence_id)"
    " select i.insight_id, i.speaker_voice_type, i.surfaceable, i.routing_tag, i.salience,"
    " i.tier, i.grounded, fq.insight_id is not null as quoted, s.speaker_label, s.voice_type"
    " from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id"
    " and ci.served = 1 and ci.content_type = 'podcast_episode'"
    " left join fq on fq.insight_id = i.insight_id"
    " left join corpus.segments s on s.document_id = fq.document_id and s.seq = fq.start_seq"
    " order by i.insight_id"
)


def flags(
    quoted: bool, label: Optional[str], vtype: Optional[str]
) -> Tuple[Optional[str], Optional[bool]]:
    """The writer's ``(speaker_voice_type, surfaceable)`` for an insight's first quote's segment
    (``quoted`` true; an insight with no quote is left as stored, :func:`target`)."""
    kind = vtype or ("unknown" if is_raw_speaker_label(label) else None)
    return kind, (False if kind in NOT_SURFACEABLE else None)


def target(r: Any) -> Dict[str, Any]:
    """The row's flag columns as the writer stamps them; none for an insight with no quote, which
    keeps its stored flags (operator, 2026-12-12, §5 C1: the writer would show the 96 no-quote
    insights again, and they stay hidden)."""
    if not r.quoted:
        return {}
    vt, surf = flags(True, r.speaker_label, r.voice_type)
    values: Dict[str, Any] = {"speaker_voice_type": vt, "surfaceable": surf}
    if isinstance(r.tier, int):
        tag, salience = route_and_tag(r.tier, bool(r.grounded), surf)
        values.update(routing_tag=tag, salience=salience)
    return values


def differs(r: Any, values: Dict[str, Any]) -> bool:
    """Whether the row's stored flags are not ``values``; salience compared to 4 places, as it is
    stamped (the column is REAL)."""
    for k, v in values.items():
        stored = getattr(r, k)
        if k == "salience" and stored is not None and v is not None:
            if round(float(stored), 4) != round(float(v), 4):
                return True
        elif stored != v:
            return True
    return False


class InsightVoiceFlagsMigration(RowMigration):
    """0075: an insight's voice flags follow its first quote's segment."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0074.
    to_version = "2.8.25"
    description = "Restamp every served insight's voice flags from its quotes (rebuilds 0060)"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Restamp each served podcast insight whose flags are not the writer's, one receipt per
        row; the items touched are the ones those insights belong to."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        touched = set()
        for r in ctx.conn.execute(text(_INSIGHTS)).all():
            counts["insights_read"] += 1
            values = target(r)
            if not differs(r, values):
                continue
            if ctx.rows.update("insights", {"insight_id": r.insight_id}, values):
                counts["insights_changed"] += 1
                counts["type_changed"] += int(r.speaker_voice_type != values["speaker_voice_type"])
                counts["surfaceable_changed"] += int(r.surfaceable != values["surfaceable"])
                touched.add(r.insight_id)
        items = {
            int(x)
            for x in ctx.conn.execute(
                text("select distinct item_id from corpus.insights where insight_id = any(:ids)"),
                {"ids": list(touched)},
            ).scalars()
        }
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['insights_changed']} of {counts['insights_read']} insight(s) restamped"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """Every served podcast insight's flags are the writer's, re-read in the apply's
        transaction."""
        bad = [r.insight_id for r in conn.execute(text(_INSIGHTS)).all() if differs(r, target(r))]
        if bad:
            return False, f"{len(bad)} insight(s) differ from the rule, e.g. {bad[:5]}"
        return True, "every served insight's flags follow its first quote"
