"""Places in the asset inventory: a country, and coordinates where a person has them

Revision ID: assets_0002_places
Revises: assets_0001_inventory
"""

import sqlalchemy as sa
from alembic import context, op

revision = "assets_0002_places"
down_revision = "assets_0001_inventory"
branch_labels = None
depends_on = None

_KIND = "assets_asset_kind_check"


def upgrade() -> None:
    schema = context.config.attributes["plane"]
    op.add_column(
        "assets_asset",
        sa.Column("country", sa.Text(), nullable=False, server_default=""),
        schema=schema,
    )
    op.add_column("assets_asset", sa.Column("lat", sa.Float(), nullable=True), schema=schema)
    op.add_column("assets_asset", sa.Column("lon", sa.Float(), nullable=True), schema=schema)
    op.drop_constraint(_KIND, "assets_asset", schema=schema)
    op.create_check_constraint(_KIND, "assets_asset", "kind IN ('software', 'site')", schema=schema)
    op.create_check_constraint(
        "assets_asset_place_check",
        "assets_asset",
        "(kind = 'site') = (btrim(country) <> '') AND (lat IS NULL) = (lon IS NULL) "
        "AND (lat IS NULL OR (kind = 'site' AND lat BETWEEN -90 AND 90 "
        "AND lon BETWEEN -180 AND 180))",
        schema=schema,
    )


def downgrade() -> None:
    schema = context.config.attributes["plane"]
    # A place cannot be kept by the schema before this one: it goes with the step back.
    held = sa.table("assets_asset", sa.column("kind"), schema=schema)
    op.execute(held.delete().where(held.c.kind == "site"))
    op.drop_constraint("assets_asset_place_check", "assets_asset", schema=schema)
    op.drop_constraint(_KIND, "assets_asset", schema=schema)
    op.create_check_constraint(_KIND, "assets_asset", "kind IN ('software')", schema=schema)
    for column in ("lon", "lat", "country"):
        op.drop_column("assets_asset", column, schema=schema)
