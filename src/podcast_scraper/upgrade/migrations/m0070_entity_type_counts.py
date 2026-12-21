"""0070 — the published projection build's counts per source type, on rows (RFC-139 §1, batch 3).

``entity_type_counts`` (corpus_0035) splits an entity's ``entity_item_counts`` row by the type of
the items it is on. The projection build writes it from now on; the build that is published when
this lands was made without it. This migration gives that build its rows with the function the
build uses (:func:`~podcast_scraper.db.projections.type_counts`), so the two cannot differ. It only
inserts: a row already there (a build made by the new code) is left as it is, and undo deletes what
was inserted. The rows come from the live corpus, so a published build that is not current (its
``inputs`` are not :func:`~podcast_scraper.db.projections.inputs_now`) is refused before anything
is written: build the projections first. Record: ``docs/wip/changes/0070_entity_type_counts.md``.
"""

from __future__ import annotations

from typing import Dict, Set, Tuple

from sqlalchemy import func, select
from sqlalchemy.engine import Connection

from ...db.projections import graph_build_id, inputs_now, type_counts
from ...db.schema import entity_item_counts, entity_type_counts, projection_builds
from ...db.viewer import Viewer
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0070_entity_type_counts"


class EntityTypeCountsMigration(RowMigration):
    """0070: the published build's ``entity_type_counts``, as the build writes them."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0068; 2.8.19 is left for 0069.
    to_version = "2.8.20"
    description = "Write the published projection build's counts per source type"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Insert the published build's missing per-type rows; nothing when none is published."""
        counts: Dict[str, int] = {"inserted": 0, "unchanged": 0, "entities": 0}
        build_id = graph_build_id(ctx.conn)
        if build_id is None:
            return RowResult(
                message="no published projections build: nothing written", counts=counts
            )
        built_from = dict(
            ctx.conn.execute(
                select(projection_builds.c.inputs).where(projection_builds.c.build_id == build_id)
            ).scalar_one()
            or {}
        )
        now = inputs_now(ctx.conn)
        if built_from != now:
            moved = ", ".join(
                f"{k} {built_from.get(k)} -> {now[k]}" for k in now if built_from.get(k) != now[k]
            )
            raise RowsRefused(
                f"published projections build {build_id} is not current ({moved}): "
                "build the projections first (build-projections), then run 0070"
            )
        present: Set[Tuple[int, str]] = {
            (int(entity_id), str(content_type))
            for entity_id, content_type in ctx.conn.execute(
                select(entity_type_counts.c.entity_id, entity_type_counts.c.content_type).where(
                    entity_type_counts.c.build_id == build_id
                )
            )
        }
        wanted = sorted(ctx.conn.execute(type_counts(Viewer.PUBLIC)).all(), key=lambda r: r[:2])
        for entity_id, content_type, items, insights in wanted:
            counts[f"rows_{content_type}"] = counts.get(f"rows_{content_type}", 0) + 1
            if (int(entity_id), str(content_type)) in present:
                counts["unchanged"] += 1
                continue
            counts["inserted"] += 1
            ctx.rows.insert(
                "entity_type_counts",
                {
                    "build_id": build_id,
                    "entity_id": int(entity_id),
                    "content_type": str(content_type),
                    "items": int(items),
                    "insights": int(insights),
                },
            )
        counts["entities"] = len({int(r[0]) for r in wanted})
        return RowResult(
            message=(
                f"build {build_id}: {counts['inserted']} per-type row(s) inserted, "
                f"{counts['unchanged']} already there, for {counts['entities']} entities"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, for the published build: each entity's type rows sum to its
        ``entity_item_counts`` items and insights, and no type row names an entity that has no
        counts row."""
        build_id = graph_build_id(conn)
        if build_id is None:
            return True, "no published projections build: no type rows to check"
        typed = (
            select(
                entity_type_counts.c.entity_id,
                func.sum(entity_type_counts.c["items"]).label("items"),
                func.sum(entity_type_counts.c.insights).label("insights"),
            )
            .where(entity_type_counts.c.build_id == build_id)
            .group_by(entity_type_counts.c.entity_id)
            .subquery("typed")
        )
        totals = entity_item_counts
        off = (
            conn.execute(
                select(totals.c.entity_id)
                .select_from(totals.outerjoin(typed, typed.c.entity_id == totals.c.entity_id))
                .where(
                    totals.c.build_id == build_id,
                    (func.coalesce(typed.c["items"], 0) != totals.c["items"])
                    | (func.coalesce(typed.c.insights, 0) != totals.c.insights),
                )
                .order_by(totals.c.entity_id)
            )
            .scalars()
            .all()
        )
        if off:
            return False, (
                f"{len(off)} entity(ies) whose type rows do not sum to their counts row "
                f"(e.g. {off[:3]})"
            )
        strays = (
            conn.execute(
                select(typed.c.entity_id)
                .select_from(
                    typed.outerjoin(
                        totals,
                        (totals.c.entity_id == typed.c.entity_id) & (totals.c.build_id == build_id),
                    )
                )
                .where(totals.c.entity_id.is_(None))
                .order_by(typed.c.entity_id)
            )
            .scalars()
            .all()
        )
        if strays:
            return False, (
                f"{len(strays)} entity(ies) with type rows and no counts row (e.g. {strays[:3]})"
            )
        entities_with_items = conn.execute(
            select(func.count()).where(totals.c.build_id == build_id, totals.c["items"] > 0)
        ).scalar_one()
        rows = conn.execute(
            select(func.count()).where(entity_type_counts.c.build_id == build_id)
        ).scalar_one()
        return True, (
            f"build {build_id}: {entities_with_items} entity(ies) with items and {rows} type "
            "row(s); every entity's types sum to its counts row"
        )
