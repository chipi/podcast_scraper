"""corpus: the storyline registry's history seeds are rows

Revision ID: corpus_0031_registry_seeds
Revises: corpus_0030_segment_voice_id
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0031_registry_seeds"
down_revision = "corpus_0030_segment_voice_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """``cluster_registry_seeds``: one row per storyline history seed, today's
    ``enrichments/storyline_registry.seed.json`` (plan row 24, item 10). The seed command writes
    one; the next storyline run takes the oldest pending one into the build it publishes, and a
    pending one can be withdrawn. Cluster builds stay immutable: the seed is not written into one.
    ``taken_at`` marks a seed taken; ``taken_build_id`` names the build and is set null when
    ``publish_groupings`` prunes that build, so a pruned build never makes its seed pending again.
    On prod it runs at schema head on empty tables, before the import."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "cluster_registry_seeds",
        sa.Column("seed_id", sa.Text(), nullable=False),
        sa.Column("registry", postgresql.JSONB(), nullable=False),
        sa.Column(
            "written_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("taken_build_id", sa.BigInteger(), nullable=True),
        sa.Column("taken_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("seed_id", name="cluster_registry_seeds_pkey"),
        sa.ForeignKeyConstraint(
            ["taken_build_id"],
            [f"{schema}.cluster_builds.build_id"],
            name="cluster_registry_seeds_build_fkey",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "taken_at IS NULL OR withdrawn_at IS NULL", name="cluster_registry_seeds_state_check"
        ),
        sa.CheckConstraint(
            "taken_build_id IS NULL OR taken_at IS NOT NULL",
            name="cluster_registry_seeds_taken_check",
        ),
        schema=schema,
    )
    op.create_index(
        "cluster_registry_seeds_build_idx",
        "cluster_registry_seeds",
        ["taken_build_id"],
        schema=schema,
    )


def downgrade() -> None:
    """Drops the table."""
    schema = context.config.attributes["plane"]
    op.drop_table("cluster_registry_seeds", schema=schema)
