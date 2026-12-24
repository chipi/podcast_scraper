"""0087 — a served insight with no supporting quote is stored not surfaceable, as the GI writer now
writes it (batch 4 items 26 and 25, audit C10 gap 2).

Record: ``docs/wip/changes/0087_unquoted_insights_not_surfaceable.md``. Common's GI writer
(``ungrounded_insight_not_surfaceable``) stamps ``surfaceable: false`` on an insight left with no
quote, and ``routing_tag`` and ``salience`` follow from it (``m0072.route_and_tag``, Common
``_apply_route_and_tag``): ``connect`` for tier 1 to 3, ``drop`` for tier 0. Rows from before it
keep ``surfaceable`` NULL, and the tier 2 and 3 ones ``routing_tag: surface``. Nothing shows them
(``insight_shown`` needs a quote), but a reader trusting ``routing_tag`` would. This supersedes
0075's "an insight with no quote keeps its stored flags". Writes ``insights`` only: the voice
type, ``rank``, ``visible`` and every quoted insight stay as stored.

Verify, in the apply's transaction: no served unquoted insight differs from the rule. Undo
restores the receipts.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from sqlalchemy import text
from sqlalchemy.engine import Connection

from ..rows import RowContext, RowMigration, RowResult
from .m0072_published_names_completed import route_and_tag
from .m0075_insight_voice_flags import differs

MIGRATION_ID = "0087_unquoted_insights_not_surfaceable"

_COUNTS = ("insights_read", "insights_changed", "routing_changed", "surfaceable_changed")

#: Each served podcast insight with no supporting quote.
_UNQUOTED = (
    "select i.insight_id, i.surfaceable, i.routing_tag, i.salience, i.tier, i.grounded"
    " from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id"
    " and ci.served = 1 and ci.content_type = 'podcast_episode'"
    " where not exists (select 1 from corpus.insight_support su"
    " where su.insight_id = i.insight_id)"
    " order by i.insight_id"
)


def target(r: Any) -> Dict[str, Any]:
    """The writer's flags for an insight with no quote: not surfaceable, routed and weighted by
    its tier (a row with no integer tier keeps its routing and salience)."""
    values: Dict[str, Any] = {"surfaceable": False}
    if isinstance(r.tier, int):
        tag, salience = route_and_tag(r.tier, bool(r.grounded), False)
        values.update(routing_tag=tag, salience=salience)
    return values


class UnquotedInsightsNotSurfaceableMigration(RowMigration):
    """0087: an insight with no supporting quote is not surfaceable."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 onwards.
    to_version = "2.8.37"
    description = "Store every served insight with no supporting quote as not surfaceable"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Restamp each served unquoted insight whose flags are not the writer's, one receipt per
        row; the items touched are the ones those insights belong to."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        touched = set()
        for r in ctx.conn.execute(text(_UNQUOTED)).all():
            counts["insights_read"] += 1
            values = target(r)
            if not differs(r, values):
                continue
            if ctx.rows.update("insights", {"insight_id": r.insight_id}, values):
                counts["insights_changed"] += 1
                counts["routing_changed"] += int(
                    r.routing_tag != values.get("routing_tag", r.routing_tag)
                )
                counts["surfaceable_changed"] += int(r.surfaceable is not False)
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
                f"{counts['insights_changed']} of {counts['insights_read']} unquoted insight(s)"
                " stored not surfaceable"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """Every served unquoted insight's flags are the writer's, re-read in the apply's
        transaction."""
        bad = [r.insight_id for r in conn.execute(text(_UNQUOTED)).all() if differs(r, target(r))]
        if bad:
            return False, f"{len(bad)} unquoted insight(s) differ from the rule, e.g. {bad[:5]}"
        return True, "every served unquoted insight is stored not surfaceable"
