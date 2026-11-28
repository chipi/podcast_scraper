"""corpus: a ranked person's top topics (persons/top's top_topics, CRFC-005 §5)

Revision ID: corpus_0018_person_top_topics
Revises: corpus_0017_insight_fields
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects.postgresql import ARRAY

revision = "corpus_0018_person_top_topics"
down_revision = "corpus_0017_insight_fields"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add ``person_rankings.top_topic_ids``: the person's three topics by the summed confidence
    of their quoted insights' ABOUT edges, as entity ids in rank order. Nullable and not
    backfilled: a projection build rewrites every row, so the next build fills it."""
    schema = context.config.attributes["plane"]
    op.add_column(
        "person_rankings",
        sa.Column("top_topic_ids", ARRAY(sa.BigInteger()), nullable=True),
        schema=schema,
    )
