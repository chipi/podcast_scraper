"""corpus: a podcast transcript's word timings and an ad-free transcript's ad map (s-modules)

Revision ID: corpus_0023_podcast_word_timings
Revises: corpus_0022_run_job_status
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0023_podcast_word_timings"
down_revision = "corpus_0022_run_job_status"
branch_labels = None
depends_on = None


def _document_fkey(schema: str, name: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        ["item_id", "document_id"],
        [f"{schema}.documents.item_id", f"{schema}.documents.document_id"],
        name=name,
        ondelete="CASCADE",
    )


def upgrade() -> None:
    """Create ``podcast_word_timings`` and ``podcast_ad_maps``, one row per document.

    The import keeps a segment's text and times but not its words, and the ad-free base's ad map
    is a file. Diarization and the migrations that resync the ad-free cut read both from stored
    evidence, so they are rows before the corpus files are deleted (database's verdict,
    2026-11-29). ``words`` holds one list per entry of the source ``.segments.json``, in file
    order, each word ``[start_ms, end_ms, text, probability]``: it follows the file's entries,
    not the ``segments`` rows, because a cut does not keep one row per entry. They sit in the
    corpus history, as ``audio_fingerprints`` does for the podcast module.
    """
    schema = context.config.attributes["plane"]
    op.create_table(
        "podcast_word_timings",
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("words", postgresql.JSONB(), nullable=False),
        sa.PrimaryKeyConstraint("item_id", "document_id", name="podcast_word_timings_pkey"),
        _document_fkey(schema, "podcast_word_timings_document_fkey"),
        schema=schema,
    )
    op.create_table(
        "podcast_ad_maps",
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("body", postgresql.JSONB(), nullable=False),
        sa.PrimaryKeyConstraint("item_id", "document_id", name="podcast_ad_maps_pkey"),
        _document_fkey(schema, "podcast_ad_maps_document_fkey"),
        schema=schema,
    )
