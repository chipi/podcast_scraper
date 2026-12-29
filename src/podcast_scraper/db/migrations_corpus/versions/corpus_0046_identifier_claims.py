"""corpus: the identifiers items state, one claim per entity, identifier and item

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
    states for it (RFC-142, I4). ``entity_identifiers`` holds one identifier per scheme and one
    entity per identifier, so it cannot keep two written ids that state one identifier; this table
    keeps every claim and the identity build joins them.

    ``extension`` is the installed extension that registered the item's content type when the
    item was imported (reporting only; no key or join reads it), NULL for the platform's own
    types. A claim goes with its item and its entity (``ON DELETE CASCADE``). The
    primary key is the claim's identity (all but ``extension``) and serves the entity's foreign key;
    ``item_id`` is what a re-import replaces by, and ``(scheme, value)`` is what the build groups
    by.

    Expand-only (ADR-184): one new, empty table and nothing is backfilled. An item imported before
    this revision has claims once it is imported again."""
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


def downgrade() -> None:
    """Refuse while any claim is stored: a build may have joined written ids by it and written
    ``entity_identifiers`` rows from it, which the code before this revision would take for
    somebody else's. Otherwise drop the table."""
    schema = context.config.attributes["plane"]
    stored = sa.table("entity_identifier_claims", sa.column("item_id"), schema=schema)
    rows = op.get_bind().execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
    if rows:
        raise RuntimeError(
            f"corpus_0046 downgrade refused: entity_identifier_claims holds {rows} row(s), which "
            "identity builds may have joined and written identifiers from"
        )
    op.drop_table("entity_identifier_claims", schema=schema)
