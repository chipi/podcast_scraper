"""corpus: embeddings take the written index's two kinds

Revision ID: corpus_0041_written_kinds
Revises: corpus_0040_job_kind
"""

from alembic import context, op

revision = "corpus_0041_written_kinds"
down_revision = "corpus_0040_job_kind"
branch_labels = None
depends_on = None

_OLD_KINDS = (
    "'insight', 'quote', 'transcript', 'summary', 'summary_short', 'kg_topic', 'kg_entity', "
    "'episode_title', 'episode_description', 'storyline', 'news', 'topic_label'"
)
_KINDS = _OLD_KINDS + ", 'written', 'written_topic'"


def upgrade() -> None:
    """Allow ``written`` and ``written_topic`` in ``embeddings.kind`` (corpus_0019's list plus two).

    A written type's passages and topics are indexed in tables of their own
    (``search.written_index``, #2835 WP6b), and their vectors get kinds of their own: an older
    build's sweep owns only the kinds it knows, so it never deletes them. Expand-only (ADR-184):
    no row changes, and every kind an older writer stores is still allowed."""
    schema = context.config.attributes["plane"]
    op.drop_constraint("embeddings_kind_check", "embeddings", schema=schema, type_="check")
    op.create_check_constraint(
        "embeddings_kind_check", "embeddings", f"kind IN ({_KINDS})", schema=schema
    )


def downgrade() -> None:
    """Back to corpus_0019's list; refused while a row holds either written kind."""
    schema = context.config.attributes["plane"]
    op.drop_constraint("embeddings_kind_check", "embeddings", schema=schema, type_="check")
    op.create_check_constraint(
        "embeddings_kind_check", "embeddings", f"kind IN ({_OLD_KINDS})", schema=schema
    )
