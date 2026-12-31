"""corpus: facts read from an item's text, and what a person says of them

Revision ID: corpus_0049_item_facts
Revises: corpus_0048_reference_knowledge
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects.postgresql import JSONB

revision = "corpus_0049_item_facts"
down_revision = "corpus_0048_reference_knowledge"
branch_labels = None
depends_on = None

_TABLES = ("fact_decisions", "item_facts", "item_readings")


def upgrade() -> None:
    """Create three empty tables (expand-only, ADR-184; RFC-150 §3 and §4).

    ``item_readings`` is one row per document read by a method; ``item_facts`` what the reading
    found, with the place of its words. Both go with the document, and with a body that is
    replaced. ``fact_decisions`` is a person's word, by item and names, and outlives a reading."""
    schema = context.config.attributes["plane"]
    now = sa.func.now()
    op.create_table(
        "item_readings",
        sa.Column("reading_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("body_sha256", sa.Text(), nullable=False),
        sa.Column("method", sa.Text(), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True), nullable=False, server_default=now),
        sa.Column("counts", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.UniqueConstraint("item_id", "document_id", name="item_readings_item_document_key"),
        sa.ForeignKeyConstraint(
            ["item_id", "document_id"],
            [f"{schema}.documents.item_id", f"{schema}.documents.document_id"],
            name="item_readings_document_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "method <> '' AND body_sha256 ~ '^[0-9a-f]{64}$'", name="item_readings_said_check"
        ),
        schema=schema,
    )
    op.create_table(
        "item_facts",
        sa.Column("fact_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("from_text", sa.Text(), nullable=False),
        sa.Column("to_text", sa.Text(), nullable=False),
        sa.Column("from_key", sa.Text(), nullable=False),
        sa.Column("to_key", sa.Text(), nullable=False),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("start_seq", sa.Integer(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_seq", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("held", sa.Text(), nullable=True),
        sa.Column("verdict", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["item_id", "document_id"],
            [f"{schema}.item_readings.item_id", f"{schema}.item_readings.document_id"],
            name="item_facts_reading_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("type <> ''", name="item_facts_type_check"),
        sa.CheckConstraint("held IN ('now', 'past', 'ended')", name="item_facts_held_check"),
        sa.CheckConstraint(
            "verdict IN ('right', 'wrong', 'unsure')", name="item_facts_verdict_check"
        ),
        sa.CheckConstraint(
            "from_text <> '' AND to_text <> '' AND from_key <> '' AND to_key <> '' "
            "AND quote <> ''",
            name="item_facts_said_check",
        ),
        sa.CheckConstraint(
            "start_seq >= 0 AND start_offset >= 0 AND end_offset >= 0 "
            "AND (end_seq, end_offset) > (start_seq, start_offset)",
            name="item_facts_span_check",
        ),
        sa.CheckConstraint(
            "char_start >= 0 AND char_end > char_start", name="item_facts_char_check"
        ),
        schema=schema,
    )
    op.create_index(
        "item_facts_document_idx", "item_facts", ["item_id", "document_id"], schema=schema
    )
    op.create_table(
        "fact_decisions",
        sa.Column("decision_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("from_key", sa.Text(), nullable=False),
        sa.Column("to_key", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("reviewer", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False, server_default=now),
        sa.Column("withdrawn_by", sa.Text(), nullable=True),
        sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["item_id"],
            [f"{schema}.content_items.item_id"],
            name="fact_decisions_item_id_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("kind IN ('right', 'wrong')", name="fact_decisions_kind_check"),
        sa.CheckConstraint(
            "reviewer <> '' AND from_key <> '' AND to_key <> ''", name="fact_decisions_said_check"
        ),
        sa.CheckConstraint(
            "(withdrawn_by IS NULL) = (withdrawn_at IS NULL)",
            name="fact_decisions_withdrawn_check",
        ),
        schema=schema,
    )
    op.create_index(
        "fact_decisions_standing_idx",
        "fact_decisions",
        ["item_id", "type", "from_key", "to_key"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("withdrawn_at IS NULL"),
    )
    op.create_index("fact_decisions_item_idx", "fact_decisions", ["item_id"], schema=schema)


def downgrade() -> None:
    """Refuse while a person's word or a paid reading is stored. For development and rehearsal:
    production never runs a downgrade (ADR-169)."""
    schema = context.config.attributes["plane"]
    bind = op.get_bind()
    present = set(sa.inspect(bind).get_table_names(schema=schema))
    for name in ("fact_decisions", "item_readings"):
        if name in present:
            stored = sa.table(name, schema=schema)
            rows = bind.execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
            if rows:
                raise RuntimeError(f"corpus_0049 downgrade refused: {name} holds {rows} row(s)")
    for table in _TABLES:
        if table in present:
            op.drop_table(table, schema=schema)
