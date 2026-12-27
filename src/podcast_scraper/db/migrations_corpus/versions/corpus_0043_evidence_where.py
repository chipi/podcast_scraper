"""corpus: a text evidence row says where in its document it falls

Revision ID: corpus_0043_evidence_where
Revises: corpus_0042_support_score
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0043_evidence_where"
down_revision = "corpus_0042_support_score"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add nullable ``evidence.section`` (TEXT, the heading of the part a quote falls in, such as a
    filing's "Item 1A") and ``evidence.page`` (INTEGER, the source document's page, at least 1),
    the optional page and section ADR-178 declares (#2829). Expand-only (ADR-184): no row changes;
    podcast and news evidence keep both null, and the GI writer fills them for a written item."""
    schema = context.config.attributes["plane"]
    op.add_column("evidence", sa.Column("section", sa.Text(), nullable=True), schema=schema)
    op.add_column("evidence", sa.Column("page", sa.Integer(), nullable=True), schema=schema)
    op.create_check_constraint(
        "evidence_page_check", "evidence", "page IS NULL OR page >= 1", schema=schema
    )


def downgrade() -> None:
    """Drop both columns; the sections and pages written since are lost."""
    schema = context.config.attributes["plane"]
    op.drop_constraint("evidence_page_check", "evidence", type_="check", schema=schema)
    op.drop_column("evidence", "page", schema=schema)
    op.drop_column("evidence", "section", schema=schema)
