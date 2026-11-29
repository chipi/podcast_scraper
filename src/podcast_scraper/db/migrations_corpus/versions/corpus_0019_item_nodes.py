"""corpus: an item's KG nodes, the index build's fingerprints, and every index kind's embeddings

Revision ID: corpus_0019_item_nodes
Revises: corpus_0018_person_top_topics
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0019_item_nodes"
down_revision = "corpus_0018_person_top_topics"
branch_labels = None
depends_on = None

_OLD_KINDS = (
    "'insight', 'quote', 'transcript', 'summary', 'summary_short', 'kg_topic', 'kg_entity', "
    "'episode_title', 'episode_description'"
)
_KINDS = _OLD_KINDS + ", 'storyline', 'news', 'topic_label'"


def upgrade() -> None:
    """Three parts of moving the corpus off files (operator, 2026-11-28).

    ``item_nodes``: each node of an item's KG, with its index in the file's node list (the
    extractor's importance order, which an item's entity list keeps) and its own properties in
    that item (label, name, description: what the search index embeds). Every node has a row,
    with an edge or without one.

    ``index_fingerprints``: the search index build's last fingerprint per item or storyline
    and model, so an unchanged one is not indexed again (``search/episode_fingerprints.json``
    until now).

    ``embeddings.kind`` gains ``storyline``, ``news`` (an article paragraph) and ``topic_label`` (a
    topic's label alone, as the enrichers embed it; ``kg_topic`` is a node's text in one item).

    Nothing is backfilled: prod has no corpus rows before the cut-over's import, which writes them.
    """
    schema = context.config.attributes["plane"]
    op.create_table(
        "item_nodes",
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("entity_id", sa.BigInteger(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column(
            "props", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        sa.PrimaryKeyConstraint("item_id", "entity_id", name="item_nodes_pkey"),
        sa.ForeignKeyConstraint(
            ["item_id"],
            [f"{schema}.content_items.item_id"],
            name="item_nodes_item_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["entity_id"], [f"{schema}.entities.entity_id"], name="item_nodes_entity_fkey"
        ),
        sa.CheckConstraint("position >= 0", name="item_nodes_position_check"),
        schema=schema,
    )
    op.create_index("item_nodes_entity_idx", "item_nodes", ["entity_id", "item_id"], schema=schema)
    op.create_table(
        "index_fingerprints",
        sa.Column("scope", sa.Text(), nullable=False),
        sa.Column("object_id", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.Text(), nullable=False),
        sa.Column(
            "indexed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint("scope", "object_id", "model", name="index_fingerprints_pkey"),
        sa.CheckConstraint("scope IN ('item', 'storyline')", name="index_fingerprints_scope_check"),
        schema=schema,
    )
    op.drop_constraint("embeddings_kind_check", "embeddings", schema=schema, type_="check")
    op.create_check_constraint(
        "embeddings_kind_check", "embeddings", f"kind IN ({_KINDS})", schema=schema
    )
