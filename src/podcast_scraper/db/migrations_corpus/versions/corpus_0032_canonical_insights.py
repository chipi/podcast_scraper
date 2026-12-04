"""corpus: canonical insights (L1), one statement across episodes

Revision ID: corpus_0032_canonical_insights
Revises: corpus_0031_registry_seeds
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0032_canonical_insights"
down_revision = "corpus_0031_registry_seeds"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """CRFC-007 §3.4, plan row 27 (canonical insights B1). Common's nightly build hands the
    groupings publish a ``canonical`` payload; it is written under the cluster build's id, so a
    canonical build is published, carried over and pruned with the cluster build it rides in
    (published and the newest retired, by ``ON DELETE CASCADE``).

    - ``canonical_insight_ids``: one durable surrogate per canonical's UUIDv7 natural id, never
      reused, as ``cluster_ids`` is for clusters. The natural id is unique here.
    - ``canonical_insights``: one row per canonical per build. Unlike §3.4's sketch, the natural
      id is unique per build, not across the table: two builds are kept, and a canonical that
      survives a rebuild has a row in each (database, 2026-12-02). Its counts are columns
      computed at publish over the kept members, so no request counts members.
    - ``canonical_insight_members``: an insight is in at most one canonical per build (the
      primary key).
    - ``canonical_insight_id_history``: a merge or split between two builds; a split maps one old
      id to several new ones, so the new id is in the key.

    On prod it runs at schema head on empty tables, before the import."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "canonical_insight_ids",
        sa.Column("canonical_insight_id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("natural_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.PrimaryKeyConstraint("canonical_insight_id", name="canonical_insight_ids_pkey"),
        sa.UniqueConstraint("natural_id", name="canonical_insight_ids_natural_id_key"),
        schema=schema,
    )
    op.create_table(
        "canonical_insights",
        sa.Column("build_id", sa.BigInteger(), nullable=False),
        sa.Column("canonical_insight_id", sa.BigInteger(), nullable=False),
        sa.Column("representative_insight_id", sa.BigInteger(), nullable=False),
        sa.Column("insight_type", sa.Text(), nullable=True),
        sa.Column("member_count", sa.Integer(), nullable=False),
        sa.Column("item_count", sa.Integer(), nullable=False),
        sa.Column("speaker_count", sa.Integer(), nullable=False),
        sa.Column("publisher_count", sa.Integer(), nullable=False),
        sa.Column("first_published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_published_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("build_id", "canonical_insight_id", name="canonical_insights_pkey"),
        sa.ForeignKeyConstraint(
            ["build_id"],
            [f"{schema}.cluster_builds.build_id"],
            name="canonical_insights_build_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["canonical_insight_id"],
            [f"{schema}.canonical_insight_ids.canonical_insight_id"],
            name="canonical_insights_id_fkey",
        ),
        sa.ForeignKeyConstraint(
            ["representative_insight_id"],
            [f"{schema}.insights.insight_id"],
            name="canonical_insights_representative_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("member_count >= 2", name="canonical_insights_members_check"),
        schema=schema,
    )
    op.create_index(
        "canonical_insights_recent_idx",
        "canonical_insights",
        ["build_id", sa.text("last_published_at DESC")],
        schema=schema,
    )
    op.create_index(
        "canonical_insights_id_idx",
        "canonical_insights",
        ["canonical_insight_id"],
        schema=schema,
    )
    op.create_index(
        "canonical_insights_representative_idx",
        "canonical_insights",
        ["representative_insight_id"],
        schema=schema,
    )
    op.create_table(
        "canonical_insight_members",
        sa.Column("build_id", sa.BigInteger(), nullable=False),
        sa.Column("insight_id", sa.BigInteger(), nullable=False),
        sa.Column("canonical_insight_id", sa.BigInteger(), nullable=False),
        sa.Column("similarity", sa.REAL(), nullable=True),
        sa.PrimaryKeyConstraint("build_id", "insight_id", name="canonical_insight_members_pkey"),
        sa.ForeignKeyConstraint(
            ["build_id", "canonical_insight_id"],
            [
                f"{schema}.canonical_insights.build_id",
                f"{schema}.canonical_insights.canonical_insight_id",
            ],
            name="canonical_insight_members_canonical_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["insight_id"],
            [f"{schema}.insights.insight_id"],
            name="canonical_insight_members_insight_fkey",
            ondelete="CASCADE",
        ),
        schema=schema,
    )
    op.create_index(
        "canonical_insight_members_canonical_idx",
        "canonical_insight_members",
        ["build_id", "canonical_insight_id"],
        schema=schema,
    )
    op.create_index(
        "canonical_insight_members_insight_idx",
        "canonical_insight_members",
        ["insight_id", "build_id"],
        schema=schema,
    )
    op.create_table(
        "canonical_insight_id_history",
        sa.Column("build_id", sa.BigInteger(), nullable=False),
        sa.Column("old_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("new_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint(
            "build_id", "old_id", "new_id", name="canonical_insight_id_history_pkey"
        ),
        sa.ForeignKeyConstraint(
            ["build_id"],
            [f"{schema}.cluster_builds.build_id"],
            name="canonical_insight_id_history_build_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "kind IN ('merge', 'split')", name="canonical_insight_id_history_kind_check"
        ),
        schema=schema,
    )
    op.create_index(
        "canonical_insight_id_history_old_idx",
        "canonical_insight_id_history",
        ["old_id"],
        schema=schema,
    )


def downgrade() -> None:
    """Drops the four tables."""
    schema = context.config.attributes["plane"]
    op.drop_table("canonical_insight_id_history", schema=schema)
    op.drop_table("canonical_insight_members", schema=schema)
    op.drop_table("canonical_insights", schema=schema)
    op.drop_table("canonical_insight_ids", schema=schema)
