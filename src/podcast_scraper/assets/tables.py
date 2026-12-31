"""The asset inventory's tables: what an installation records as its own, and its answers.

App state of a plane, not corpus data: people edit it on screen. A catalogue entry is held by its
written id as text, since no key leads from a plane into the corpus.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    func,
    Identity,
    MetaData,
    Table,
    Text,
)

metadata = MetaData()

SOFTWARE = "software"
#: How an asset came to mean a catalogue entry: by its identifier, or a person picked it.
BY_IDENTIFIER, PICKED = "identifier", "picked"
#: A person's answer to a finding, in the words of VEX.
STATUSES = ("affected", "not_affected", "fixed", "under_investigation")

assets = Table(
    "assets_asset",
    metadata,
    Column("asset_id", BigInteger, Identity(always=True), primary_key=True),
    Column("kind", Text, nullable=False, server_default=SOFTWARE),
    Column("name", Text, nullable=False),
    Column("version", Text, nullable=False, server_default=""),
    # The product identifier as the person or the file gave it; empty when there is none.
    Column("cpe", Text, nullable=False, server_default=""),
    Column("note", Text, nullable=False, server_default=""),
    Column("matched_id", Text, nullable=True),
    Column("matched_how", Text, nullable=True),
    Column("matched_by", Text, nullable=True),
    Column("created_by", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("kind IN ('software')", name="assets_asset_kind_check"),
    CheckConstraint("btrim(name) <> ''", name="assets_asset_name_check"),
    CheckConstraint(
        "(matched_id IS NULL) = (matched_how IS NULL) "
        "AND (matched_how IS NULL OR matched_how IN ('identifier', 'picked'))",
        name="assets_asset_match_check",
    ),
)

statuses = Table(
    "assets_status",
    metadata,
    Column(
        "asset_id",
        BigInteger,
        ForeignKey("assets_asset.asset_id", ondelete="CASCADE"),
        primary_key=True,
    ),
    # The written id of what the finding is about: a vulnerability, an event.
    Column("subject_id", Text, primary_key=True),
    Column("status", Text, nullable=False),
    Column("justification", Text, nullable=False, server_default=""),
    Column("decided_by", Text, nullable=False),
    Column("decided_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(
        "status IN ('affected', 'not_affected', 'fixed', 'under_investigation')",
        name="assets_status_status_check",
    ),
    # "Not affected" says why: VEX asks a justification or an impact statement of it.
    CheckConstraint(
        "status <> 'not_affected' OR btrim(justification) <> ''",
        name="assets_status_reason_check",
    ),
)
