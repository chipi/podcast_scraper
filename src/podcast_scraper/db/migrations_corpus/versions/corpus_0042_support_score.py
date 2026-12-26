"""corpus: insight_support keeps each quote's support score

Revision ID: corpus_0042_support_score
Revises: corpus_0041_written_kinds
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0042_support_score"
down_revision = "corpus_0041_written_kinds"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add a nullable ``insight_support.nli_score`` (REAL, the float GI writes on each
    ``SUPPORTED_BY`` edge as ``properties.nli_score``; batch 4 item A7). Expand-only (ADR-184): no
    row changes and no writer must set it; the backfill (m0089) fills it from the stored GI files.
    """
    schema = context.config.attributes["plane"]
    op.add_column(
        "insight_support", sa.Column("nli_score", sa.REAL(), nullable=True), schema=schema
    )


def downgrade() -> None:
    """Drop the column; its scores are lost, so undo m0089 first to keep its receipts' account."""
    schema = context.config.attributes["plane"]
    op.drop_column("insight_support", "nli_score", schema=schema)
