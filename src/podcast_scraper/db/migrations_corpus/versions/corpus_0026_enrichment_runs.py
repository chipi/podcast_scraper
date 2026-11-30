"""corpus: an enrichment run is one row, so enrichment_runs keeps no enricher id; an item's
bridge is a sidecar; a cluster member keeps its place in the file

Revision ID: corpus_0026_enrichment_runs
Revises: corpus_0025_content_types
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0026_enrichment_runs"
down_revision = "corpus_0025_content_types"
branch_labels = None
depends_on = None

#: ``item_sidecars.kind`` before and after this revision.
_SIDECAR_KINDS = (
    "'speaker_diagnostics', 'asr', 'translation', 'context', 'turns', 'audioref', "
    "'audio_time_map'"
)
_SIDECAR_KINDS_BRIDGE = _SIDECAR_KINDS + ", 'bridge'"


def _sidecar_kinds(schema: str, kinds: str) -> None:
    op.drop_constraint("item_sidecars_kind_check", "item_sidecars", schema=schema)
    op.create_check_constraint(
        "item_sidecars_kind_check", "item_sidecars", f"kind IN ({kinds})", schema=schema
    )


def upgrade() -> None:
    """Drop ``enrichment_runs.enricher_id``.

    A run is one row (``db.enrichment_runs``, database 2026-11-30): ``natural_id``
    ``enrichment_run:{run_id}`` and its whole summary, whose ``per_enricher`` names every enricher
    it ran. No single enricher id belongs to it, and nothing wrote or read the column.

    ``item_sidecars`` takes the kind ``bridge``: an episode's ``bridge.json`` whole, which the
    digest's and library's topic pills read (database, 2026-11-30: the bridge is stored evidence,
    and what listeners see does not change at the cut-over).

    ``cluster_members.position`` is the member's index in its cluster's file list, as
    ``clusters.position`` is the cluster's (corpus_0024): the file's member order is a stored fact
    (a show's storyline anchor is its first matching member), not re-derived (database,
    2026-11-30). Nullable for the rows imported before it; the cut-over import fills every one,
    which check-corpus's ``cluster_member_positions`` checks.
    """
    schema = context.config.attributes["plane"]
    op.drop_column("enrichment_runs", "enricher_id", schema=schema)
    _sidecar_kinds(schema, _SIDECAR_KINDS_BRIDGE)
    op.add_column(
        "cluster_members", sa.Column("position", sa.Integer(), nullable=True), schema=schema
    )


def downgrade() -> None:
    """Add the column back nullable: NOT NULL cannot come back over run rows, which have none.
    The kinds go back as corpus_0020 made them: Postgres refuses that while a bridge row is
    stored, and the downgrade deletes none."""
    schema = context.config.attributes["plane"]
    op.drop_column("cluster_members", "position", schema=schema)
    _sidecar_kinds(schema, _SIDECAR_KINDS)
    op.add_column(
        "enrichment_runs", sa.Column("enricher_id", sa.Text(), nullable=True), schema=schema
    )
