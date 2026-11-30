"""corpus: an enrichment run is one row, so enrichment_runs keeps no enricher id; a cluster
member keeps its place in the file

Revision ID: corpus_0026_enrichment_runs
Revises: corpus_0025_content_types
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0026_enrichment_runs"
down_revision = "corpus_0025_content_types"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Drop ``enrichment_runs.enricher_id``.

    A run is one row (``db.enrichment_runs``, database 2026-11-30): ``natural_id``
    ``enrichment_run:{run_id}`` and its whole summary, whose ``per_enricher`` names every enricher
    it ran. No single enricher id belongs to it, and nothing wrote or read the column.

    ``cluster_members.position`` is the member's index in its cluster's file list, as
    ``clusters.position`` is the cluster's (corpus_0024): the file's member order is a stored fact
    (a show's storyline anchor is its first matching member), not re-derived (database,
    2026-11-30). Nullable for the rows imported before it; the cut-over import fills every one,
    which check-corpus's ``cluster_member_positions`` checks.
    """
    schema = context.config.attributes["plane"]
    op.drop_column("enrichment_runs", "enricher_id", schema=schema)
    op.add_column(
        "cluster_members", sa.Column("position", sa.Integer(), nullable=True), schema=schema
    )


def downgrade() -> None:
    """Add the column back nullable: NOT NULL cannot come back over run rows, which have none."""
    schema = context.config.attributes["plane"]
    op.drop_column("cluster_members", "position", schema=schema)
    op.add_column(
        "enrichment_runs", sa.Column("enricher_id", sa.Text(), nullable=True), schema=schema
    )
