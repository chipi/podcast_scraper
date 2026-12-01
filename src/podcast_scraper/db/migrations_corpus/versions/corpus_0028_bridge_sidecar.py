"""corpus: an item's bridge identities are an item sidecar

Revision ID: corpus_0028_bridge_sidecar
Revises: corpus_0027_model_converges
"""

import sqlalchemy as sa
from alembic import context, op

revision = "corpus_0028_bridge_sidecar"
down_revision = "corpus_0027_model_converges"
branch_labels = None
depends_on = None

_KINDS = (
    "'speaker_diagnostics', 'asr', 'translation', 'context', 'turns', 'audioref', "
    "'audio_time_map'"
)


def _kind_check(kinds: str) -> None:
    schema = context.config.attributes["plane"]
    op.drop_constraint("item_sidecars_kind_check", "item_sidecars", schema=schema, type_="check")
    op.create_check_constraint(
        "item_sidecars_kind_check", "item_sidecars", f"kind IN ({kinds})", schema=schema
    )


def upgrade() -> None:
    """``item_sidecars.kind`` admits ``bridge``: an item's ``*.bridge.json`` identities and fuzzy
    merges, so Common's identity build reads rows, not files (plan row 22)."""
    _kind_check(_KINDS + ", 'bridge'")


def downgrade() -> None:
    """Drops the bridge sidecars, then the kind."""
    schema = context.config.attributes["plane"]
    sidecars = sa.table("item_sidecars", sa.column("kind"), schema=schema)
    op.execute(sidecars.delete().where(sidecars.c.kind == "bridge"))
    _kind_check(_KINDS)
