"""corpus: a segment keeps its entry's diarization voice

Revision ID: corpus_0030_segment_voice_id
Revises: corpus_0029_cluster_member_key
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0030_segment_voice_id"
down_revision = "corpus_0029_cluster_member_key"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """``segments.voice_id``: the segments file's ``speaker`` (``SPEAKER_NN``) of the cut's anchor
    entry, as import-corpus and the nightly segment write store it (plan row 24). Nullable: a file
    with no diarization names none. On prod it runs at schema head on empty tables, before the
    import."""
    schema = context.config.attributes["plane"]
    op.add_column("segments", sa.Column("voice_id", sa.Text(), nullable=True), schema=schema)


def downgrade() -> None:
    """Drops the column."""
    schema = context.config.attributes["plane"]
    op.drop_column("segments", "voice_id", schema=schema)
