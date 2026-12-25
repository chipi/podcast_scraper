"""corpus: a jobs-worker attempt's row in ingestion_runs names its data job kind

Revision ID: corpus_0040_job_kind
Revises: corpus_0039_document_kinds
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0040_job_kind"
down_revision = "corpus_0039_document_kinds"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``ingestion_runs.job_kind`` and a partial index on ``status`` over the rows that set it.

    A data job's attempt (RFC-141 §7, #2836) is an ``ingestion_runs`` row with ``job_kind`` set;
    NULL is a pipeline run, so every existing row stays one and nothing is backfilled. Readers of
    pipeline runs filter ``job_kind IS NULL``; the worker's start sweep reads the running job rows
    through the index. Expand-only (ADR-184): an older reader sees the column it never selects."""
    schema = context.config.attributes["plane"]
    op.add_column("ingestion_runs", sa.Column("job_kind", sa.Text(), nullable=True), schema=schema)
    op.create_index(
        "ingestion_runs_job_status_idx",
        "ingestion_runs",
        ["status"],
        schema=schema,
        postgresql_where=sa.text("job_kind IS NOT NULL"),
    )


def downgrade() -> None:
    """Drop the index and the column; the job rows stay and read as pipeline runs."""
    schema = context.config.attributes["plane"]
    op.drop_index("ingestion_runs_job_status_idx", table_name="ingestion_runs", schema=schema)
    op.drop_column("ingestion_runs", "job_kind", schema=schema)
