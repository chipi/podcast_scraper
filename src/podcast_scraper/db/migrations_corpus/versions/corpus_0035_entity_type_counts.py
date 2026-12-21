"""corpus: an entity's counts per source type (RFC-139 §1)

Revision ID: corpus_0035_entity_type_counts
Revises: corpus_0034_audience
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0035_entity_type_counts"
down_revision = "corpus_0034_audience"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``entity_type_counts``: the projection build's ``entity_item_counts`` split by the
    type of the item. It is empty until a build writes it; the rows migration 0070 fills the
    published build's (RFC-139 §Rollout). ``entity_item_counts`` is not touched."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "entity_type_counts",
        sa.Column("build_id", sa.BigInteger(), nullable=False),
        sa.Column("entity_id", sa.BigInteger(), nullable=False),
        sa.Column("content_type", sa.Text(), nullable=False),
        sa.Column("items", sa.Integer(), nullable=False),
        sa.Column("insights", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint(
            "build_id", "entity_id", "content_type", name="entity_type_counts_pkey"
        ),
        sa.ForeignKeyConstraint(
            ["build_id"],
            [f"{schema}.projection_builds.build_id"],
            name="entity_type_counts_build_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["entity_id"], [f"{schema}.entities.entity_id"], name="entity_type_counts_entity_fkey"
        ),
        schema=schema,
    )
    op.create_index(
        "entity_type_counts_entity_idx", "entity_type_counts", ["entity_id"], schema=schema
    )


def downgrade() -> None:
    """Back to corpus_0034: the table and its counts are dropped; the build can write them again."""
    schema = context.config.attributes["plane"]
    op.drop_index("entity_type_counts_entity_idx", table_name="entity_type_counts", schema=schema)
    op.drop_table("entity_type_counts", schema=schema)
