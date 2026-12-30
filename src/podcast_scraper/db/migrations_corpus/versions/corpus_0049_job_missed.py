"""corpus: a data job slot can end missed, with its reason

Revision ID: corpus_0049_job_missed
Revises: corpus_0047_identity_decisions
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0049_job_missed"
# 0048 is held for another branch, which chains after this one when it lands (batch 6).
down_revision = "corpus_0047_identity_decisions"
branch_labels = None
depends_on = None

#: corpus_0044's statuses, which the downgrade restores.
_OLD_STATUSES = "'running', 'succeeded', 'failed', 'stale', 'skipped'"
_STATUSES = "'running', 'succeeded', 'failed', 'stale', 'skipped', 'missed'"


def upgrade() -> None:
    """Add the status ``missed``, which only a data job row with a reason can have (batch 5, the
    extension owner's missing records): a slot the schedule should have run and no worker did,
    because the worker was down, the slot's run was refused while the previous one ran, or the
    attempt that would have run it was lost. Every such slot of every entry in a chain gets a row,
    so nothing is lost silently. Unlike ``skipped``, a missed slot does not hand on to its
    dependents, so it is its own status and not a reason on ``skipped``.

    Expand-only (ADR-184): no row changes and nothing is backfilled. Pipeline readers filter
    ``job_kind IS NULL``, so they never see ``missed``. The status check is replaced, not altered:
    one transaction, a scan of ``ingestion_runs`` under its lock (10,415 rows on g95,
    2026-12-28)."""
    schema = context.config.attributes["plane"]
    op.drop_constraint(
        "ingestion_runs_status_check", "ingestion_runs", type_="check", schema=schema
    )
    op.create_check_constraint(
        "ingestion_runs_status_check",
        "ingestion_runs",
        f"status IN ({_STATUSES})",
        schema=schema,
    )
    op.create_check_constraint(
        "ingestion_runs_missed_is_a_job",
        "ingestion_runs",
        "status <> 'missed' OR (job_kind IS NOT NULL AND end_reason IS NOT NULL)",
        schema=schema,
    )


def downgrade() -> None:
    """Refuse while any row is ``missed``: the old status check cannot hold it, and turning it
    into another status would say the slot ran or was skipped. Otherwise drop the check and
    restore corpus_0044's status check."""
    schema = context.config.attributes["plane"]
    runs = sa.table("ingestion_runs", sa.column("status"), schema=schema)
    missed = (
        op.get_bind()
        .execute(sa.select(sa.func.count()).select_from(runs).where(runs.c.status == "missed"))
        .scalar_one()
    )
    if missed:
        raise RuntimeError(
            f"corpus_0049 downgrade refused: {missed} ingestion_runs row(s) are missed; "
            "corpus_0044's status check cannot hold them"
        )
    op.drop_constraint(
        "ingestion_runs_missed_is_a_job", "ingestion_runs", type_="check", schema=schema
    )
    op.drop_constraint(
        "ingestion_runs_status_check", "ingestion_runs", type_="check", schema=schema
    )
    op.create_check_constraint(
        "ingestion_runs_status_check",
        "ingestion_runs",
        f"status IN ({_OLD_STATUSES})",
        schema=schema,
    )
