"""corpus: an item's entities in its KG's order (item_entities.position, person_roles.position)

Revision ID: corpus_0019_entity_positions
Revises: corpus_0018_person_top_topics
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0019_entity_positions"
down_revision = "corpus_0018_person_top_topics"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``position`` to ``item_entities`` and ``person_roles``: the entity's node index in the
    item's KG, the extractor's importance order (strongest first), the same value on every row of
    one item and entity. Nullable and not backfilled: prod has no corpus rows before the cut-over's
    import, which writes it; a row with no KG node (the bridge's ``about``, news) keeps NULL."""
    schema = context.config.attributes["plane"]
    for table in ("item_entities", "person_roles"):
        op.add_column(table, sa.Column("position", sa.Integer(), nullable=True), schema=schema)
