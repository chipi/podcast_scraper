"""corpus: embeddings take the kind ``theme``

Revision ID: corpus_0051_theme_embeddings
Revises: corpus_0050_item_rollbacks
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0051_theme_embeddings"
# 0048 is held for the ontology branch, which chains after this one when it lands.
down_revision = "corpus_0050_item_rollbacks"
branch_labels = None
depends_on = None

#: corpus_0041's kinds, which the downgrade restores.
_OLD_KINDS = (
    "'insight', 'quote', 'transcript', 'summary', 'summary_short', 'kg_topic', 'kg_entity', "
    "'episode_title', 'episode_description', 'storyline', 'news', 'topic_label', 'written', "
    "'written_topic'"
)
_KINDS = _OLD_KINDS + ", 'theme'"


def upgrade() -> None:
    """Allow ``theme`` in ``embeddings.kind`` (batch 5): a coarse theme's text, embedded once
    through the same store as every other vector, so a text is never embedded twice. The storyline
    enricher writes these rows and deletes the ones it no longer builds; ``theme`` is not one of the
    search index's kinds (``two_tier_rows.BUILD_KINDS``), so the index's sweep never deletes them.

    Expand-only (ADR-184): no row changes, and every kind an older writer stores is still allowed.
    The check is replaced, not altered: one transaction, a scan of ``embeddings`` under its lock."""
    schema = context.config.attributes["plane"]
    op.drop_constraint("embeddings_kind_check", "embeddings", schema=schema, type_="check")
    op.create_check_constraint(
        "embeddings_kind_check", "embeddings", f"kind IN ({_KINDS})", schema=schema
    )


def downgrade() -> None:
    """Refuse while any row is a ``theme``: the old check cannot hold it, and deleting the rows
    would throw away vectors only another embedding run can make again. Otherwise restore
    corpus_0041's check."""
    schema = context.config.attributes["plane"]
    rows = sa.table("embeddings", sa.column("kind"), schema=schema)
    themes = (
        op.get_bind()
        .execute(sa.select(sa.func.count()).select_from(rows).where(rows.c.kind == "theme"))
        .scalar_one()
    )
    if themes:
        raise RuntimeError(
            f"corpus_0051 downgrade refused: {themes} embeddings row(s) are of kind theme; "
            "corpus_0041's kind check cannot hold them"
        )
    op.drop_constraint("embeddings_kind_check", "embeddings", schema=schema, type_="check")
    op.create_check_constraint(
        "embeddings_kind_check", "embeddings", f"kind IN ({_OLD_KINDS})", schema=schema
    )
