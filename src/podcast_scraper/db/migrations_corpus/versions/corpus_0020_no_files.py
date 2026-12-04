"""corpus: the rows for every corpus file that had none, so no writer writes a file

Revision ID: corpus_0020_no_files
Revises: corpus_0019_item_nodes
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0020_no_files"
down_revision = "corpus_0019_item_nodes"
branch_labels = None
depends_on = None

_SIDECAR_KINDS = (
    "'speaker_diagnostics', 'asr', 'translation', 'context', 'turns', 'audioref', "
    "'audio_time_map'"
)
_VOICE_TYPES = "'person', 'cameo', 'commercial', 'unknown', 'unidentified'"


def _now() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    )


def upgrade() -> None:
    """The homes database gave each file with no row (docs/wip/no-files-verdicts.md, operator
    2026-11-28: no corpus file is written or read).

    ``item_sidecars``: an item's documents a stage reads whole (speaker diagnostics, ASR,
    translation, context, turns, audioref, its audio time map), one per item and kind.

    ``processing_stages`` gains ``item_id``, ``status`` and ``detail``: an item's processing
    manifest is its stage rows. ``ingestion_runs.summary`` and ``enrichment_runs.summary`` hold a
    run's manifest and metrics; ``jobs`` gains ``detail`` and ``finished_at``.

    ``corpus_incidents``, ``parked_items``, ``source_events``, ``search_queries`` and
    ``nli_scores`` replace their JSON and JSONL files. ``nli_scores`` is topic consensus's pair
    cache: one insight pair's cosine and contradiction per model, the pair keyed by the insights'
    natural ids as the cache is today.

    ``segments`` gains the fields Player reads per segment: the speaker label, the voice type,
    the speaker role and the segment's id in its source list.

    Nothing is backfilled: prod has no corpus rows before the cut-over's import, which writes them.
    """
    schema = context.config.attributes["plane"]
    op.create_table(
        "item_sidecars",
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("body", postgresql.JSONB(), nullable=False),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint("item_id", "kind", name="item_sidecars_pkey"),
        sa.ForeignKeyConstraint(
            ["item_id"],
            [f"{schema}.content_items.item_id"],
            name="item_sidecars_item_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(f"kind IN ({_SIDECAR_KINDS})", name="item_sidecars_kind_check"),
        schema=schema,
    )

    op.add_column(
        "processing_stages", sa.Column("item_id", sa.BigInteger(), nullable=True), schema=schema
    )
    op.add_column("processing_stages", sa.Column("status", sa.Text(), nullable=True), schema=schema)
    op.add_column(
        "processing_stages", sa.Column("detail", postgresql.JSONB(), nullable=True), schema=schema
    )
    op.create_foreign_key(
        "processing_stages_item_fkey",
        "processing_stages",
        "content_items",
        ["item_id"],
        ["item_id"],
        source_schema=schema,
        referent_schema=schema,
        ondelete="CASCADE",
    )
    op.create_index(
        "processing_stages_item_idx", "processing_stages", ["item_id", "stage"], schema=schema
    )
    for table in ("ingestion_runs", "enrichment_runs"):
        op.add_column(table, sa.Column("summary", postgresql.JSONB(), nullable=True), schema=schema)
    op.add_column("jobs", sa.Column("detail", postgresql.JSONB(), nullable=True), schema=schema)
    op.add_column(
        "jobs", sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True), schema=schema
    )

    op.create_table(
        "corpus_incidents",
        sa.Column("incident_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("run_id", sa.BigInteger(), nullable=True),
        sa.Column("scope", sa.Text(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=True),
        sa.Column("exception_type", sa.Text(), nullable=True),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("feed_url", sa.Text(), nullable=True),
        sa.Column("episode_id", sa.Text(), nullable=True),
        _now(),
        sa.ForeignKeyConstraint(
            ["run_id"],
            [f"{schema}.ingestion_runs.run_id"],
            name="corpus_incidents_run_fkey",
            ondelete="SET NULL",
        ),
        schema=schema,
    )
    op.create_index(
        "corpus_incidents_created_idx",
        "corpus_incidents",
        [sa.text("created_at DESC")],
        schema=schema,
    )
    op.create_index("corpus_incidents_run_idx", "corpus_incidents", ["run_id"], schema=schema)

    op.create_table(
        "parked_items",
        sa.Column("park_key", sa.Text(), primary_key=True),
        sa.Column("feed_url", sa.Text(), nullable=True),
        sa.Column("stage", sa.Text(), nullable=True),
        sa.Column(
            "failures", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")
        ),
        sa.Column(
            "parked_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
        schema=schema,
    )

    op.create_table(
        "source_events",
        sa.Column("event_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("source_id", sa.BigInteger(), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=True),
        sa.Column("event", postgresql.JSONB(), nullable=False),
        _now(),
        sa.ForeignKeyConstraint(
            ["source_id"],
            [f"{schema}.sources.source_id"],
            name="source_events_source_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            [f"{schema}.ingestion_runs.run_id"],
            name="source_events_run_fkey",
            ondelete="SET NULL",
        ),
        schema=schema,
    )
    op.create_index(
        "source_events_source_idx", "source_events", ["source_id", "created_at"], schema=schema
    )
    op.create_index("source_events_run_idx", "source_events", ["run_id"], schema=schema)

    op.create_table(
        "search_queries",
        sa.Column("query_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("query_type", sa.Text(), nullable=False),
        schema=schema,
    )
    op.create_index("search_queries_at_idx", "search_queries", ["at"], schema=schema)

    op.create_table(
        "nli_scores",
        sa.Column("insight_a", sa.Text(), nullable=False),
        sa.Column("insight_b", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("cosine", sa.REAL(), nullable=False),
        sa.Column("contradiction", sa.REAL(), nullable=True),
        _now(),
        sa.PrimaryKeyConstraint("insight_a", "insight_b", "model", name="nli_scores_pkey"),
        schema=schema,
    )

    op.add_column("segments", sa.Column("speaker_label", sa.Text(), nullable=True), schema=schema)
    op.add_column("segments", sa.Column("voice_type", sa.Text(), nullable=True), schema=schema)
    op.add_column("segments", sa.Column("speaker_role", sa.Text(), nullable=True), schema=schema)
    op.add_column(
        "segments", sa.Column("source_segment_id", sa.Text(), nullable=True), schema=schema
    )
    op.create_check_constraint(
        "segments_voice_type_check",
        "segments",
        f"voice_type IS NULL OR voice_type IN ({_VOICE_TYPES})",
        schema=schema,
    )
