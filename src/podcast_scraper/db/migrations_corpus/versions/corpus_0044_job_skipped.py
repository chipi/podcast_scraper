"""corpus: a data job attempt can end skipped, with its reason

Revision ID: corpus_0044_job_skipped
Revises: corpus_0043_evidence_where
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0044_job_skipped"
down_revision = "corpus_0043_evidence_where"
branch_labels = None
depends_on = None

#: corpus_0022's statuses, which the downgrade restores.
_OLD_STATUSES = "'running', 'succeeded', 'failed', 'stale'"
_STATUSES = "'running', 'succeeded', 'failed', 'stale', 'skipped'"


def upgrade() -> None:
    """Add nullable ``ingestion_runs.end_reason`` (TEXT, 1 to 500 characters) and the status
    ``skipped``, which only a data job attempt with a reason can have (batch 5 row 17, the
    extension owner's A5). A job that ran its check and had nothing to do, or found a precondition
    unmet, raises ``JobSkipped(reason)``: the worker closes its row ``skipped`` with that reason,
    retries nothing and emits no failure event.

    Expand-only (ADR-184): no row changes and nothing is backfilled, since no row is skipped
    before this. Pipeline readers filter ``job_kind IS NULL``, so they never see ``skipped``, and
    an older reader never selects ``end_reason``. The status check is replaced, not altered: one
    transaction, a scan of ``ingestion_runs`` under its lock (10,415 rows on g95, 2026-12-28)."""
    schema = context.config.attributes["plane"]
    op.add_column(
        "ingestion_runs", sa.Column("end_reason", sa.Text(), nullable=True), schema=schema
    )
    op.create_check_constraint(
        "ingestion_runs_end_reason_check",
        "ingestion_runs",
        "end_reason IS NULL OR char_length(end_reason) BETWEEN 1 AND 500",
        schema=schema,
    )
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
        "ingestion_runs_skipped_is_a_job",
        "ingestion_runs",
        "status <> 'skipped' OR (job_kind IS NOT NULL AND end_reason IS NOT NULL)",
        schema=schema,
    )


def downgrade() -> None:
    """Refuse while any row is ``skipped``: the old status check cannot hold it, and turning it
    into another status would rewrite what the job said. Otherwise drop both checks and the
    column, losing the reasons written since, and restore corpus_0022's status check."""
    schema = context.config.attributes["plane"]
    runs = sa.table("ingestion_runs", sa.column("status"), schema=schema)
    skipped = (
        op.get_bind()
        .execute(sa.select(sa.func.count()).select_from(runs).where(runs.c.status == "skipped"))
        .scalar_one()
    )
    if skipped:
        raise RuntimeError(
            f"corpus_0044 downgrade refused: {skipped} ingestion_runs row(s) are skipped; "
            "corpus_0022's status check cannot hold them"
        )
    op.drop_constraint(
        "ingestion_runs_skipped_is_a_job", "ingestion_runs", type_="check", schema=schema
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
    op.drop_constraint(
        "ingestion_runs_end_reason_check", "ingestion_runs", type_="check", schema=schema
    )
    op.drop_column("ingestion_runs", "end_reason", schema=schema)
