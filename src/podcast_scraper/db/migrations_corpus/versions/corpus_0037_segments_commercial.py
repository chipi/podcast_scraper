"""corpus: the commercial segments, indexed by the quote that covers them (batch 3)

Revision ID: corpus_0037_segments_commercial
Revises: corpus_0036_operations_readers
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0037_segments_commercial"
down_revision = "corpus_0036_operations_readers"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """``segments_commercial_idx``: the canonical insights build reads the insights whose quote
    covers a commercial segment of its own document. With no index on ``voice_type`` that read
    scanned every segment and passed corpus_ro's 5 s statement timeout on prod (2026-12-13 02:09Z).
    Partial: about one segment in a hundred is commercial, so the index is small. On the
    partitioned table it is made on every partition, under a SHARE lock (writes wait, reads go on).
    """
    schema = context.config.attributes["plane"]
    op.create_index(
        "segments_commercial_idx",
        "segments",
        ["item_id", "document_id", "seq"],
        postgresql_where=sa.text("voice_type = 'commercial'"),
        schema=schema,
    )


def downgrade() -> None:
    """Back to corpus_0036: the index is dropped; the canonical build scans segments again."""
    schema = context.config.attributes["plane"]
    op.drop_index("segments_commercial_idx", table_name="segments", schema=schema)
