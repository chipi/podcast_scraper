"""corpus: a content type is registered in code, so the rows do not restrict it

Revision ID: corpus_0025_content_types
Revises: corpus_0024_integrity
"""

from alembic import context, op

revision = "corpus_0025_content_types"
down_revision = "corpus_0024_integrity"
branch_labels = None
depends_on = None

_CONTENT_TYPES = "'podcast_episode', 'news_article'"
_CHECKS = (
    ("sources", "sources_content_type_check"),
    ("content_items", "content_items_content_type_check"),
)


def upgrade() -> None:
    """Drop the content-type CHECKs corpus_0024 put on ``sources`` and ``content_items``.

    A content type is added by an extension that registers it in code (ADR-177, ADR-181), not by a
    migration: a CHECK naming the two built-in types refused every registered one, among them the
    seam's own proof (``tests/integration/test_mixed_corpus_routes.py``, ``test_text_item``). Which
    types are served stays the content-type registry's rule (database, 2026-11-30).
    """
    schema = context.config.attributes["plane"]
    for table, name in _CHECKS:
        op.drop_constraint(name, table, schema=schema, type_="check")


def downgrade() -> None:
    """Restore the two CHECKs as corpus_0024 made them."""
    schema = context.config.attributes["plane"]
    for table, name in reversed(_CHECKS):
        op.create_check_constraint(
            name, table, f"content_type IN ({_CONTENT_TYPES})", schema=schema
        )
