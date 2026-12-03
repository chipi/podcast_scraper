"""corpus: autovacuum on the re-imported tables, one redundant index out, decided names indexed

Revision ID: corpus_0033_reimport_storage
Revises: corpus_0032_canonical_insights
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0033_reimport_storage"
down_revision = "corpus_0032_canonical_insights"
branch_labels = None
depends_on = None

#: The tables an item's re-import deletes from and writes again, beside the edge tables that have
#: had CRFC-005 section 6's settings since corpus_0009 (database's review M2, 2026-12-03).
_REWRITTEN = (
    "insights",
    "search_chunks",
    "entities",
    "topic_relations",
    "item_nodes",
    "embeddings",
)
_SETTINGS = ("autovacuum_vacuum_scale_factor", "autovacuum_analyze_scale_factor")
#: ``schema.DECIDED_DISPLAY``, copied: a migration does not import the current schema.
_DECIDED_DISPLAY = "display_evidence <> '{}'::jsonb"


def upgrade() -> None:
    """- M2: the default scale factor (0.2) lets a table this size carry a fifth of its rows dead
      before a vacuum; the re-import rewrites these tables an item at a time.
    - M4: ``evidence_item_idx`` (item_id) is a prefix of ``evidence_document_idx`` (item_id,
      document_id), which serves the same reads and the foreign key.
    - R5: the decided display names of a build, the map ``graph._display_name`` reads once a
      statement: 355 rows of the published build's 73,748 on g66."""
    schema = context.config.attributes["plane"]
    for table in _REWRITTEN:
        op.execute(
            f"ALTER TABLE {schema}.{table} "
            "SET (autovacuum_vacuum_scale_factor = 0.01, autovacuum_analyze_scale_factor = 0.005)"
        )
    op.drop_index("evidence_item_idx", table_name="evidence", schema=schema)
    op.create_index(
        "identity_clusters_decided_idx",
        "identity_clusters",
        ["build_id"],
        schema=schema,
        postgresql_where=sa.text(_DECIDED_DISPLAY),
    )


def downgrade() -> None:
    """Back to corpus_0032: the defaults, the old index, no decided-names index."""
    schema = context.config.attributes["plane"]
    op.drop_index("identity_clusters_decided_idx", table_name="identity_clusters", schema=schema)
    op.create_index("evidence_item_idx", "evidence", ["item_id"], schema=schema)
    for table in _REWRITTEN:
        op.execute(f"ALTER TABLE {schema}.{table} RESET ({', '.join(_SETTINGS)})")
