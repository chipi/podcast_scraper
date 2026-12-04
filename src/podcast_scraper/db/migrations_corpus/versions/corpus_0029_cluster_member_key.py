"""corpus: a cluster member has a primary key

Revision ID: corpus_0029_cluster_member_key
Revises: corpus_0028_bridge_sidecar
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0029_cluster_member_key"
down_revision = "corpus_0028_bridge_sidecar"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """``cluster_members.member_id``, a surrogate key (BY DEFAULT, as every corpus surrogate, so a
    rows migration's undo can put a deleted member back under its own id). A rows migration keys
    each receipt by the table's primary key, so 0066 (CADR-003's topic re-key) can rewrite a
    published build's members; ``entity_id`` and ``insight_id`` are exclusive and nullable, so no
    natural key would do (plan row 22). On prod it runs at schema head on empty tables, before
    the import."""
    schema = context.config.attributes["plane"]
    op.add_column(
        "cluster_members",
        sa.Column("member_id", sa.BigInteger(), sa.Identity(), nullable=False),
        schema=schema,
    )
    op.create_primary_key("cluster_members_pkey", "cluster_members", ["member_id"], schema=schema)


def downgrade() -> None:
    """Drops the key and its column."""
    schema = context.config.attributes["plane"]
    op.drop_constraint("cluster_members_pkey", "cluster_members", schema=schema, type_="primary")
    op.drop_column("cluster_members", "member_id", schema=schema)
