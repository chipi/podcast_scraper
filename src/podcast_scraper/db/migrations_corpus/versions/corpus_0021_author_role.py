"""corpus: a news article's byline author is a person role

Revision ID: corpus_0021_author_role
Revises: corpus_0020_no_files
"""

from alembic import context, op

revision = "corpus_0021_author_role"
down_revision = "corpus_0020_no_files"
branch_labels = None
depends_on = None

_ROLES = "'host', 'guest', 'mentioned', 'author'"


def upgrade() -> None:
    """``person_roles.role`` gains ``author``: the news graph writes a byline author as a Person
    node with no role and a ``PARTICIPATES_IN`` edge carrying ``role: author``
    (``news/graph.py``), which ``news_items.item_kg`` reads. Without the role the import dropped
    that edge, and no row said who wrote an article (749 authors on harness-20261128).

    Nothing is backfilled: prod has no corpus rows before the cut-over's import, which writes them.
    """
    schema = context.config.attributes["plane"]
    op.drop_constraint("person_roles_role_check", "person_roles", schema=schema, type_="check")
    op.create_check_constraint(
        "person_roles_role_check", "person_roles", f"role IN ({_ROLES})", schema=schema
    )
