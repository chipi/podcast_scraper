"""corpus: an operator's identity decisions

Revision ID: corpus_0047_identity_decisions
Revises: corpus_0046_identifier_claims
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0047_identity_decisions"
down_revision = "corpus_0046_identifier_claims"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``identity_decisions``: what an operator decided about written ids (RFC-146, I6),
    ``accept`` (the ids are one) or ``apart`` (two are two), with who, when and why, the held item
    it answered, and who withdrew it. A row is withdrawn, never deleted. ``ids`` are written ids,
    sorted, and reference no table: a decision outlives an id the corpus stops writing.

    Expand-only (ADR-184): one new, empty table; no existing row changes."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "identity_decisions",
        sa.Column(
            "decision_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("ids", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("reviewer", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "decided_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("held_id", sa.Text(), nullable=True),
        sa.Column("withdrawn_by", sa.Text(), nullable=True),
        sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("withdrawn_reason", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("decision_id", name="identity_decisions_pkey"),
        sa.CheckConstraint("kind IN ('accept', 'apart')", name="identity_decisions_kind_check"),
        sa.CheckConstraint(
            "cardinality(ids) >= 2 AND (kind <> 'apart' OR cardinality(ids) = 2)",
            name="identity_decisions_ids_check",
        ),
        sa.CheckConstraint(
            "reviewer <> '' AND reason <> ''", name="identity_decisions_stated_check"
        ),
        sa.CheckConstraint(
            "num_nulls(withdrawn_by, withdrawn_at, withdrawn_reason) IN (0, 3)",
            name="identity_decisions_withdrawn_check",
        ),
        schema=schema,
    )


def downgrade() -> None:
    """Refuse while any decision is stored, withdrawn ones included: it is the only record of what
    an operator decided. Otherwise drop the table."""
    schema = context.config.attributes["plane"]
    stored = sa.table("identity_decisions", sa.column("decision_id"), schema=schema)
    rows = op.get_bind().execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
    if rows:
        raise RuntimeError(
            f"corpus_0047 downgrade refused: identity_decisions holds {rows} row(s), the only "
            "record of what an operator decided"
        )
    op.drop_table("identity_decisions", schema=schema)
