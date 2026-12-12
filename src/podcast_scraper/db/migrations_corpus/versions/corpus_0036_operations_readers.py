"""corpus: what the operations readers need from their rows (batch 3 item 46)

Revision ID: corpus_0036_operations_readers
Revises: corpus_0035_entity_type_counts
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB

revision = "corpus_0036_operations_readers"
down_revision = "corpus_0035_entity_type_counts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """The readers of ``corpus_incidents.jsonl`` and ``parked_episodes.json`` move to rows.

    - ``corpus_incidents.episode_idx``: a batch's rollup counts an episode that has no id by its
      index in the feed, which the JSONL line holds and the row did not.
    - ``parked_items.parked_at`` NULL: an episode counting failures below the threshold has a row
      too, as it has an entry in the file; ``parked_at`` is set when it is parked. No default, so a
      row is parked only when a writer says so.
    - ``processing_manifests``: an episode's manifest in one run directory, as its file is (a new
      run starts a new one), so a stage writes its block as one row change instead of rewriting a
      file it read.
    - ``run_item_outcomes_refused_idx``: the skip gate looks an episode's language refusal up by
      its id before every download; refusals are few, so the partial index is small.
    """
    schema = context.config.attributes["plane"]
    op.create_table(
        "processing_manifests",
        sa.Column("episode_id", sa.Text(), nullable=False),
        sa.Column("run_dir", sa.Text(), nullable=False),
        sa.Column("feed_id", sa.Text(), nullable=True),
        sa.Column("run_id", sa.Text(), nullable=True),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("stages", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("quality_flags", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column(
            "cost_usd_total", DOUBLE_PRECISION(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("pipeline_composition_version", sa.Text(), nullable=True),
        sa.Column("git_sha", sa.Text(), nullable=True),
        sa.Column("git_dirty", sa.Boolean(), nullable=True),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("episode_id", "run_dir", name="processing_manifests_pkey"),
        schema=schema,
    )
    op.create_index(
        "run_item_outcomes_refused_idx",
        "run_item_outcomes",
        [sa.text("(detail ->> 'episode_id')")],
        postgresql_where=sa.text("outcome = 'language_refused'"),
        schema=schema,
    )
    op.add_column(
        "corpus_incidents", sa.Column("episode_idx", sa.Integer(), nullable=True), schema=schema
    )
    op.alter_column(
        "parked_items",
        "parked_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=True,
        server_default=None,
        schema=schema,
    )


def downgrade() -> None:
    """Back to corpus_0035: counting rows (``parked_at`` NULL) are deleted, since the column takes
    no NULL again; the files still hold them. ``episode_idx`` and ``processing_manifests`` are
    dropped; the manifest files still hold what they held."""
    schema = context.config.attributes["plane"]
    op.drop_table("processing_manifests", schema=schema)
    op.drop_index("run_item_outcomes_refused_idx", table_name="run_item_outcomes", schema=schema)
    parked = sa.table("parked_items", sa.column("parked_at"), schema=schema)
    op.execute(parked.delete().where(parked.c.parked_at.is_(None)))
    op.alter_column(
        "parked_items",
        "parked_at",
        existing_type=sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.text("now()"),
        schema=schema,
    )
    op.drop_column("corpus_incidents", "episode_idx", schema=schema)
