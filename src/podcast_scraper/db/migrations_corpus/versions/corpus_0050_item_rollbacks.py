"""corpus: an operator's rollback of a run or an episode is a flag on its item rows

Revision ID: corpus_0050_item_rollbacks
Revises: corpus_0049_job_missed
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0050_item_rollbacks"
down_revision = "corpus_0049_job_missed"
branch_labels = None
depends_on = None

#: corpus_0027's rule, which the downgrade restores.
_OLD_SERVED = "served = CASE WHEN NOT unusable AND NOT withheld AND text_kept THEN 1 ELSE 0 END"
_SERVED = (
    "served = CASE WHEN NOT unusable AND NOT withheld AND NOT rolled_back AND text_kept "
    "THEN 1 ELSE 0 END"
)


def upgrade() -> None:
    """``content_items.rolled_back`` (false for every row) joins the rule ``served`` follows, and
    two tables hold what an operator's rollback took (``item_rollbacks``) and each item's row
    before and after it (``item_rollback_items``), so an undo restores exactly that. Nothing
    reads a file for a rollback any more.

    Expand-only (ADR-184): no row changes and nothing is backfilled; with ``rolled_back`` false
    the new rule gives every row the ``served`` it has. The column is added with its constant
    default (no rewrite), and the check is replaced in one transaction, a scan of ``content_items``
    under its lock."""
    schema = context.config.attributes["plane"]
    op.add_column(
        "content_items",
        sa.Column("rolled_back", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        schema=schema,
    )
    op.drop_constraint("content_items_served_check", "content_items", type_="check", schema=schema)
    op.create_check_constraint(
        "content_items_served_check", "content_items", _SERVED, schema=schema
    )
    op.create_table(
        "item_rollbacks",
        sa.Column("rollback_id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("natural_id", sa.Text(), nullable=False),
        sa.Column("scope", sa.Text(), nullable=False),
        sa.Column("target", sa.Text(), nullable=False),
        sa.Column("feed", sa.Text(), nullable=True),
        sa.Column("actor_kind", sa.Text(), nullable=False),
        sa.Column("audit_id", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("undone_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("undone_by_kind", sa.Text(), nullable=True),
        sa.Column("undone_audit_id", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("rollback_id", name="item_rollbacks_pkey"),
        sa.UniqueConstraint("natural_id", name="item_rollbacks_natural_id_key"),
        sa.CheckConstraint("scope IN ('run', 'episode')", name="item_rollbacks_scope_check"),
        sa.CheckConstraint(
            "num_nulls(undone_at, undone_by_kind) IN (0, 2)", name="item_rollbacks_undone_check"
        ),
        schema=schema,
    )
    op.create_table(
        "item_rollback_items",
        sa.Column("rollback_id", sa.BigInteger(), nullable=False),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("open", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("held", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("before", postgresql.JSONB(), nullable=False),
        sa.Column("after", postgresql.JSONB(), nullable=False),
        sa.ForeignKeyConstraint(
            ["rollback_id"],
            [f"{schema}.item_rollbacks.rollback_id"],
            name="item_rollback_items_rollback_id_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["item_id"],
            [f"{schema}.content_items.item_id"],
            name="item_rollback_items_item_id_fkey",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("rollback_id", "item_id", name="item_rollback_items_pkey"),
        schema=schema,
    )
    op.create_index(
        "item_rollback_items_open_idx",
        "item_rollback_items",
        ["item_id"],
        unique=True,
        postgresql_where=sa.text("open AND NOT held"),
        schema=schema,
    )


def downgrade() -> None:
    """Refuse while any item is rolled back: corpus_0027's rule cannot hold it, and serving it
    again would undo an operator's rollback unseen. Otherwise drop both tables (the receipts of
    undone rollbacks go with them), put back corpus_0027's check and drop the column."""
    schema = context.config.attributes["plane"]
    items = sa.table("content_items", sa.column("rolled_back"), schema=schema)
    held = (
        op.get_bind()
        .execute(sa.select(sa.func.count()).select_from(items).where(items.c.rolled_back))
        .scalar_one()
    )
    if held:
        raise RuntimeError(
            f"corpus_0050 downgrade refused: {held} content_items row(s) are rolled back; "
            "corpus_0027's served rule cannot hold them"
        )
    op.drop_table("item_rollback_items", schema=schema)
    op.drop_table("item_rollbacks", schema=schema)
    op.drop_constraint("content_items_served_check", "content_items", type_="check", schema=schema)
    op.create_check_constraint(
        "content_items_served_check", "content_items", _OLD_SERVED, schema=schema
    )
    op.drop_column("content_items", "rolled_back", schema=schema)
