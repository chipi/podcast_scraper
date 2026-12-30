"""corpus: an identity build keeps the evidence each extension stated to it

Revision ID: corpus_0045_identity_evidence
Revises: corpus_0044_job_skipped
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0045_identity_evidence"
down_revision = "corpus_0044_job_skipped"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create ``identity_build_evidence``: per identity build and extension, the validated evidence
    document the build used (RFC-146 section 7) and its sha256. The build's ``inputs`` keeps only
    the hashes; the document is what replays the build without the extension's data. A row goes
    with its build (``ON DELETE CASCADE``).

    Expand-only (ADR-184): one new, empty table; no existing row changes and nothing is backfilled,
    since no build has used evidence before this."""
    schema = context.config.attributes["plane"]
    op.create_table(
        "identity_build_evidence",
        sa.Column("build_id", sa.BigInteger(), nullable=False),
        sa.Column("extension", sa.Text(), nullable=False),
        sa.Column("document", postgresql.JSONB(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["build_id"], [f"{schema}.identity_builds.build_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("build_id", "extension", name="identity_build_evidence_pkey"),
        schema=schema,
    )


def downgrade() -> None:
    """Refuse while any build has stored evidence: it is the only copy of what that build used.
    Otherwise drop the table."""
    schema = context.config.attributes["plane"]
    stored = sa.table("identity_build_evidence", sa.column("build_id"), schema=schema)
    rows = op.get_bind().execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
    if rows:
        raise RuntimeError(
            f"corpus_0045 downgrade refused: identity_build_evidence holds {rows} row(s), the "
            "only copy of the evidence those builds used"
        )
    op.drop_table("identity_build_evidence", schema=schema)
