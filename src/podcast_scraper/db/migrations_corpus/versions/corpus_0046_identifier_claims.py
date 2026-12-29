"""corpus: the identifiers items state, and the identity build that wrote an identifier

Revision ID: corpus_0046_identifier_claims
Revises: corpus_0045_identity_evidence
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0046_identifier_claims"
down_revision = "corpus_0045_identity_evidence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``entity_identifier_claims``: per written entity, the ``(scheme, value)`` each item
    states for it (RFC-146, I4). ``entity_identifiers`` holds one identifier per scheme and one
    entity per identifier, so it cannot keep two written ids that state one identifier; this table
    keeps every claim and the identity build joins them.

    ``extension`` is the installed extension that registered the item's content type when the
    item was imported (reporting only; no key or join reads it), NULL for the platform's own
    types. A claim goes with its item and its entity (``ON DELETE CASCADE``). The
    primary key is the claim's identity (all but ``extension``) and serves the entity's foreign key;
    ``item_id`` is what a re-import replaces by, and ``(scheme, value)`` is what the build groups
    by. A scheme holds at most 128 UTF-8 bytes and a value 1,024, the import's own limits.

    ``entity_identifiers`` gains ``build_id``, the identity build that wrote the row, NULL for a row
    no build wrote. A build a row names cannot be deleted (``ON DELETE RESTRICT``).

    Expand-only (ADR-184): one new, empty table and one nullable column; nothing is backfilled,
    since no build has written an identifier before this. An item imported before this revision
    has claims once it is imported again."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "entity_identifier_claims",
        sa.Column("entity_id", sa.BigInteger(), nullable=False),
        sa.Column("scheme", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("extension", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["entity_id"], [f"{schema}.entities.entity_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["item_id"], [f"{schema}.content_items.item_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint(
            "entity_id", "scheme", "value", "item_id", name="entity_identifier_claims_pkey"
        ),
        sa.CheckConstraint(
            "scheme <> '' AND value <> ''", name="entity_identifier_claims_stated_check"
        ),
        sa.CheckConstraint(
            "octet_length(scheme) <= 128 AND octet_length(value) <= 1024",
            name="entity_identifier_claims_bytes_check",
        ),
        schema=schema,
    )
    op.create_index(
        "entity_identifier_claims_item_idx",
        "entity_identifier_claims",
        ["item_id"],
        schema=schema,
    )
    op.create_index(
        "entity_identifier_claims_identifier_idx",
        "entity_identifier_claims",
        ["scheme", "value"],
        schema=schema,
    )
    op.execute(
        f"ALTER TABLE {schema}.entity_identifier_claims "
        "SET (autovacuum_vacuum_scale_factor = 0.01, autovacuum_analyze_scale_factor = 0.005)"
    )

    op.add_column(
        "entity_identifiers",
        sa.Column("build_id", sa.BigInteger(), nullable=True),
        schema=schema,
    )
    op.create_foreign_key(
        "entity_identifiers_build_id_fkey",
        "entity_identifiers",
        "identity_builds",
        ["build_id"],
        ["build_id"],
        source_schema=schema,
        referent_schema=schema,
        ondelete="RESTRICT",
    )
    op.create_index(
        "entity_identifiers_build_idx", "entity_identifiers", ["build_id"], schema=schema
    )


def downgrade() -> None:
    """Refuse while any claim is stored, since a build may have joined written ids by it, and while
    any identifier names the build that wrote it, which the code before this revision would take
    for somebody else's. Otherwise drop the table and the column; a database that ran this revision
    before it had the column has none to drop."""
    schema = context.config.attributes["plane"]
    bind = op.get_bind()
    stored = sa.table("entity_identifier_claims", sa.column("item_id"), schema=schema)
    rows = bind.execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
    if rows:
        raise RuntimeError(
            f"corpus_0046 downgrade refused: entity_identifier_claims holds {rows} row(s), which "
            "identity builds may have joined and written identifiers from"
        )
    columns = sa.inspect(bind).get_columns("entity_identifiers", schema=schema)
    if any(column["name"] == "build_id" for column in columns):
        written = sa.table("entity_identifiers", sa.column("build_id"), schema=schema)
        rows = bind.execute(
            sa.select(sa.func.count(written.c.build_id)).select_from(written)
        ).scalar_one()
        if rows:
            raise RuntimeError(
                f"corpus_0046 downgrade refused: {rows} entity_identifiers row(s) were written "
                "by an identity build"
            )
        # The foreign key goes with its column.
        op.drop_column("entity_identifiers", "build_id", schema=schema)
    op.drop_table("entity_identifier_claims", schema=schema)
