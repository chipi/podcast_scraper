"""The asset inventory: software, places and areas, and the answers to their findings

One revision: the inventory has not been released, so its first shape is the one it has now.

Revision ID: assets_0001_inventory
Revises:
"""

import sqlalchemy as sa
from alembic import context, op

revision = "assets_0001_inventory"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = context.config.attributes["plane"]
    op.create_table(
        "assets_asset",
        sa.Column("asset_id", sa.BigInteger(), sa.Identity(always=True), primary_key=True),
        sa.Column("kind", sa.Text(), nullable=False, server_default="software"),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False, server_default=""),
        sa.Column("cpe", sa.Text(), nullable=False, server_default=""),
        sa.Column("purl", sa.Text(), nullable=False, server_default=""),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        sa.Column("country", sa.Text(), nullable=False, server_default=""),
        sa.Column("lat", sa.Float(), nullable=True),
        sa.Column("lon", sa.Float(), nullable=True),
        sa.Column("matched_id", sa.Text(), nullable=True),
        sa.Column("matched_how", sa.Text(), nullable=True),
        sa.Column("matched_by", sa.Text(), nullable=True),
        sa.Column("created_by", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("kind IN ('software', 'site', 'area')", name="assets_asset_kind_check"),
        sa.CheckConstraint(
            "(kind IN ('site', 'area')) = (btrim(country) <> '') AND (lat IS NULL) = (lon IS NULL) "
            "AND (lat IS NULL OR (kind = 'site' AND lat BETWEEN -90 AND 90 "
            "AND lon BETWEEN -180 AND 180))",
            name="assets_asset_place_check",
        ),
        sa.CheckConstraint("btrim(name) <> ''", name="assets_asset_name_check"),
        sa.CheckConstraint(
            "(matched_id IS NULL) = (matched_how IS NULL) "
            "AND (matched_how IS NULL OR matched_how IN ('identifier', 'picked'))",
            name="assets_asset_match_check",
        ),
        schema=schema,
    )
    op.create_table(
        "assets_status",
        sa.Column("asset_id", sa.BigInteger(), primary_key=True),
        sa.Column("subject_id", sa.Text(), primary_key=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("justification", sa.Text(), nullable=False, server_default=""),
        sa.Column("decided_by", sa.Text(), nullable=False),
        sa.Column(
            "decided_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(
            ["asset_id"], [f"{schema}.assets_asset.asset_id"], ondelete="CASCADE"
        ),
        sa.CheckConstraint(
            "status IN ('affected', 'not_affected', 'fixed', 'under_investigation')",
            name="assets_status_status_check",
        ),
        sa.CheckConstraint(
            "status <> 'not_affected' OR btrim(justification) <> ''",
            name="assets_status_reason_check",
        ),
        schema=schema,
    )


def downgrade() -> None:
    schema = context.config.attributes["plane"]
    op.drop_table("assets_status", schema=schema)
    op.drop_table("assets_asset", schema=schema)
