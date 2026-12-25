"""corpus: a document's kind is declared by its content type, so the rows do not restrict it

Revision ID: corpus_0039_document_kinds
Revises: corpus_0038_documents_retired
"""

from alembic import context, op

revision = "corpus_0039_document_kinds"
down_revision = "corpus_0038_documents_retired"
branch_labels = None
depends_on = None

_KINDS = "'transcript', 'article'"
_CHECKS = (
    ("documents", "documents_kind_check"),
    ("documents_retired", "documents_retired_kind_check"),
)


def upgrade() -> None:
    """Drop the kind CHECKs on ``documents`` (corpus_0004) and ``documents_retired`` (0038).

    A content type declares the document kinds its items use (``ContentType.document_kinds``,
    #2830, ADR-190), and the writers refuse any kind the item's type does not declare
    (``corpus_documents.declared_type``): a CHECK naming the two built-in kinds refused every
    kind an extension's type declares, as corpus_0025's content-type CHECKs did. Expand-only
    (ADR-184): no row changes, and a reader of the two built-in kinds reads what it did."""
    schema = context.config.attributes["plane"]
    for table, name in _CHECKS:
        op.drop_constraint(name, table, schema=schema, type_="check")


def downgrade() -> None:
    """Put the CHECKs back; refused while a row holds a kind outside the two."""
    schema = context.config.attributes["plane"]
    for table, name in reversed(_CHECKS):
        op.create_check_constraint(name, table, f"kind IN ({_KINDS})", schema=schema)
