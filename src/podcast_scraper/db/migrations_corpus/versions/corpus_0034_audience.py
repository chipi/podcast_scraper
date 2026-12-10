"""corpus: who sees a source's items, public or review (RFC-138, batch 3 item 4)

Revision ID: corpus_0034_audience
Revises: corpus_0033_reimport_storage
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0034_audience"
down_revision = "corpus_0033_reimport_storage"
branch_labels = None
depends_on = None

_TABLES = ("sources", "content_items")
#: ``schema.AUDIENCES``, copied: a migration does not import the current schema.
_CHECK = "audience IN ('public', 'review')"


def upgrade() -> None:
    """``audience`` on a source and, denormalised, on each item, so the visibility rule needs no
    join (RFC-138 §2, §3). The default is ``review``: a row written before the spec's sync reaches
    it is hidden, never shown. Every row that exists when this lands is set ``public`` in the same
    transaction, which is what every listener sees today: nothing a listener sees changes."""
    schema = context.config.attributes["plane"]
    for table in _TABLES:
        op.add_column(
            table,
            sa.Column("audience", sa.Text(), nullable=False, server_default=sa.text("'public'")),
            schema=schema,
        )
        op.alter_column(table, "audience", server_default=sa.text("'review'"), schema=schema)
        op.create_check_constraint(f"{table}_audience_check", table, _CHECK, schema=schema)


def downgrade() -> None:
    """Back to corpus_0033: no audience; every item is shown as it was before."""
    schema = context.config.attributes["plane"]
    for table in reversed(_TABLES):
        op.drop_constraint(f"{table}_audience_check", table, type_="check", schema=schema)
        op.drop_column(table, "audience", schema=schema)
