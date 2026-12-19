"""corpus: the series a migration retired, which no writer writes again (batch 3, 0084)

Revision ID: corpus_0038_documents_retired
Revises: corpus_0037_segments_commercial
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0038_documents_retired"
down_revision = "corpus_0037_segments_commercial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``documents_retired``: one row per (item, kind, variant) a migration deleted for good.
    ``corpus_writer.sync_documents`` and the importer read it by its key before they write a
    document and skip a retired series, so a stale file beside the item cannot bring back what the
    migration deleted (0084's cleaned transcripts, whose ``.cleaned.txt`` files are still on prod).
    Expand-only and empty: no existing table, row or index is touched. The table follows its
    item (``ON DELETE CASCADE``, as ``documents`` does); the migration's row is kept
    (``migration_id`` has no cascade). The plane roles' grants come from the schema's default
    privileges, as for every table."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "documents_retired",
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("variant", sa.Text(), nullable=False),
        sa.Column("migration_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "retired_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("item_id", "kind", "variant", name="documents_retired_pkey"),
        sa.ForeignKeyConstraint(
            ["item_id"],
            [f"{schema}.content_items.item_id"],
            name="documents_retired_item_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["migration_id"],
            [f"{schema}.corpus_migrations.migration_id"],
            name="documents_retired_migration_fkey",
        ),
        sa.CheckConstraint(
            "kind IN ('transcript', 'article')", name="documents_retired_kind_check"
        ),
        sa.CheckConstraint(
            "variant IN ('raw', 'cleaned', 'adfree', 'en')", name="documents_retired_variant_check"
        ),
        schema=schema,
    )
    op.create_index(
        "documents_retired_migration_idx", "documents_retired", ["migration_id"], schema=schema
    )


def downgrade() -> None:
    """Back to corpus_0037: the marker rows go with the table."""
    schema = context.config.attributes["plane"]
    op.drop_index("documents_retired_migration_idx", table_name="documents_retired", schema=schema)
    op.drop_table("documents_retired", schema=schema)
