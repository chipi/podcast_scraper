"""plans (RFC-142 §3): ``users.plan`` and the one-row ``plan_policy``

Revision ID: 0004_plans
Revises: 0003_kernel_stores
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "0004_plans"
down_revision = "0003_kernel_stores"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the account's plan (every existing account premium) and the plan policy table."""
    schema = context.config.attributes["plane"]
    op.add_column(
        "users",
        sa.Column("plan", sa.Text(), nullable=False, server_default=sa.text("'premium'")),
        schema=schema,
    )
    op.create_check_constraint(
        "users_plan_check", "users", "plan IN ('free', 'premium')", schema=schema
    )
    op.create_table(
        "plan_policy",
        sa.Column("id", sa.SmallInteger(), primary_key=True, server_default=sa.text("1")),
        sa.Column(
            "free_features",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
        sa.Column("default_plan", sa.Text(), nullable=False, server_default=sa.text("'premium'")),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("id = 1", name="plan_policy_single_row"),
        sa.CheckConstraint(
            "default_plan IN ('free', 'premium')", name="plan_policy_default_plan_check"
        ),
        schema=schema,
    )


def downgrade() -> None:
    """Drop the policy table and the plan column; plans set by hand are lost."""
    schema = context.config.attributes["plane"]
    op.drop_table("plan_policy", schema=schema)
    op.drop_constraint("users_plan_check", "users", type_="check", schema=schema)
    op.drop_column("users", "plan", schema=schema)
