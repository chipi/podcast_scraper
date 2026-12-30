"""corpus: a person's word on what a name in a text means

Revision ID: corpus_0050_name_decisions
Revises: corpus_0049_item_facts
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0050_name_decisions"
down_revision = "corpus_0049_item_facts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create one empty table (expand-only, ADR-184). A row says that a name means a known thing
    or maker, or that it does not. It is withdrawn, never deleted."""
    schema = context.config.attributes["plane"]
    now = sa.func.now()
    op.create_table(
        "name_decisions",
        sa.Column("decision_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("name_key", sa.Text(), nullable=False),
        sa.Column("target", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("reviewer", sa.Text(), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False, server_default=now),
        sa.Column("withdrawn_by", sa.Text(), nullable=True),
        sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("kind IN ('same', 'different')", name="name_decisions_kind_check"),
        sa.CheckConstraint(
            "name_key <> '' AND target <> '' AND reviewer <> ''", name="name_decisions_said_check"
        ),
        sa.CheckConstraint(
            "(withdrawn_by IS NULL) = (withdrawn_at IS NULL)",
            name="name_decisions_withdrawn_check",
        ),
        schema=schema,
    )
    op.create_index(
        "name_decisions_standing_idx",
        "name_decisions",
        ["name_key", "target"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("withdrawn_at IS NULL"),
    )


def downgrade() -> None:
    """Refuse while a person's word is stored. Never run in production (ADR-169)."""
    schema = context.config.attributes["plane"]
    bind = op.get_bind()
    if "name_decisions" not in sa.inspect(bind).get_table_names(schema=schema):
        return
    stored = sa.table("name_decisions", schema=schema)
    rows = bind.execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
    if rows:
        raise RuntimeError(f"corpus_0050 downgrade refused: name_decisions holds {rows} row(s)")
    op.drop_table("name_decisions", schema=schema)
