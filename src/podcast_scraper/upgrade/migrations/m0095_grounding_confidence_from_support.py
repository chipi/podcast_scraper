"""0095 — each insight's ``grounding_confidence`` is the best score of the support rows it has now.

Record: ``docs/changes/0095_grounding_confidence_from_support.md``. GI writes the value once, as
the best ``nli_score`` among an insight's ``SUPPORTED_BY`` edges; later row migrations removed
some supporting quotes and left the value, so it can name a quote the insight no longer has.
0089 stored each support row's score (``insight_support.nli_score``), so this reads those rows
alone, with no file and no model.

A grounded insight whose value differs from the max of its scored support rows gets that max. An
ungrounded insight with a value gets NULL, as Common's GI writer gives it none. A grounded insight
with no scored support row is left as it is. Writes ``insights.grounding_confidence`` only, and
refuses unless 0089 is applied.

Verify, in the apply's transaction: every grounded insight with a scored support row holds the
max, and no ungrounded insight holds a value. Undo restores the receipts.
"""

from __future__ import annotations

from typing import Tuple

from sqlalchemy import select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import corpus_migrations

from ..rows import RowContext, RowMigration, RowResult
from .m0089_insight_support_nli_score import MIGRATION_ID as SCORES_MIGRATION

MIGRATION_ID = "0095_grounding_confidence_from_support"

_INSIGHTS = text(
    "select i.insight_id, i.item_id, i.grounded, i.grounding_confidence as stored, s.best,"
    " coalesce(s.scored, 0) as scored from corpus.insights i left join"
    " (select insight_id, max(nli_score) as best, count(nli_score) as scored"
    " from corpus.insight_support group by insight_id) s on s.insight_id = i.insight_id"
    " where i.grounding_confidence is not null or s.scored > 0"
)
_OFF_RULE = text(
    "select i.insight_id from corpus.insights i left join"
    " (select insight_id, max(nli_score) as best from corpus.insight_support"
    " group by insight_id) s on s.insight_id = i.insight_id"
    " where (i.grounded is true and s.best is not null"
    " and i.grounding_confidence is distinct from s.best)"
    " or (i.grounded is not true and i.grounding_confidence is not null)"
    " order by i.insight_id"
)


def _scores_applied(conn: Connection) -> bool:
    status = conn.execute(
        select(corpus_migrations.c.status).where(corpus_migrations.c.natural_id == SCORES_MIGRATION)
    ).scalar()
    return status == "applied"


class GroundingConfidenceFromSupportMigration(RowMigration):
    """0095: ``grounding_confidence`` from the max ``nli_score`` of the current support rows."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 onwards.
    to_version = "2.8.45"
    description = "Set each insight's grounding confidence from its current support rows' scores"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the max where a grounded insight's value differs from it, NULL on an ungrounded
        insight's value; one receipt per insight changed."""
        if not _scores_applied(ctx.conn):
            raise ValueError(
                f"{MIGRATION_ID} reads 0089's stored scores:"
                f" it needs {SCORES_MIGRATION} applied first"
            )
        counts = {"lowered": 0, "raised": 0, "emptied": 0, "unscored_left": 0}
        items = set()
        for r in ctx.conn.execute(_INSIGHTS).all():
            if r.grounded is not True:
                if r.stored is None:
                    continue
                value = None
                counts["emptied"] += 1
            elif r.scored == 0:
                counts["unscored_left"] += 1
                continue
            elif r.stored == r.best:
                continue
            else:
                value = r.best
                counts["lowered" if r.stored is not None and r.stored > r.best else "raised"] += 1
            if ctx.rows.update(
                "insights",
                {"insight_id": r.insight_id},
                {"grounding_confidence": value},
                item=r.item_id,
            ):
                items.add(r.item_id)
        changed = counts["lowered"] + counts["raised"] + counts["emptied"]
        return RowResult(
            item_ids=items,
            message=(
                f"{changed} insight(s) given their support rows' best score:"
                f" {counts['lowered']} lowered, {counts['raised']} raised,"
                f" {counts['emptied']} ungrounded emptied"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """Every grounded insight with a scored support row holds the max; no ungrounded insight
        holds a value."""
        bad = list(conn.execute(_OFF_RULE).scalars())
        if bad:
            return False, f"{len(bad)} insight(s) off the rule, e.g. {bad[:5]}"
        return True, "every insight holds its support rows' best score, or none when ungrounded"
