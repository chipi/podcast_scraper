"""corpus: the integrity the rows hold themselves, so no writer has to be right to keep it

Revision ID: corpus_0024_integrity
Revises: corpus_0023_podcast_word_timings
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0024_integrity"
down_revision = "corpus_0023_podcast_word_timings"
branch_labels = None
depends_on = None

_VOICE_TYPES = "'person', 'cameo', 'commercial', 'unknown', 'unidentified'"
_CONTENT_TYPES = "'podcast_episode', 'news_article'"
_DOCUMENT_CHANGE_KINDS = (
    "'created', 'retranscribed', 'repunctuated', 'translated', 'corrected', 'updated', 'withdraw'"
)
_ENTITY_TYPE_SCOPES = (
    "('person', 'person'), ('org', 'organisation'), ('topic', 'topic'), ('object', 'object')"
)
_ENRICHMENT_SCOPE = (
    "(scope = 'corpus' AND item_id IS NULL AND entity_id IS NULL) "
    "OR (scope = 'entity' AND item_id IS NULL AND entity_id IS NOT NULL) "
    "OR (scope = 'episode' AND entity_id IS NULL AND item_id IS NOT NULL)"
)

# (table, constraint name, expression): the rows' own rules, each held by the drill database's data.
_CHECKS = (
    ("item_entities", "item_entities_edge_props_check", "jsonb_typeof(edge_props) = 'array'"),
    (
        "item_entities",
        "item_entities_role_check",
        "role IN ('mentions', 'contributes_to', 'about')",
    ),
    ("entities", "entities_type_scope_check", f"(type, scope) IN ({_ENTITY_TYPE_SCOPES})"),
    ("content_items", "content_items_content_type_check", f"content_type IN ({_CONTENT_TYPES})"),
    ("sources", "sources_content_type_check", f"content_type IN ({_CONTENT_TYPES})"),
    (
        "documents",
        "documents_change_kind_check",
        f"change_kind IN ({_DOCUMENT_CHANGE_KINDS})",
    ),
    ("enrichment_outputs", "enrichment_outputs_scope_check", _ENRICHMENT_SCOPE),
    ("identity_clusters", "identity_clusters_cluster_id_check", "cluster_id = canonical_id"),
    (
        "insights",
        "insights_speaker_voice_type_check",
        f"speaker_voice_type IS NULL OR speaker_voice_type IN ({_VOICE_TYPES})",
    ),
)


def upgrade() -> None:
    """Move to the database the rules that only code kept (the readers' verdict, 2026-11-30).

    ``item_entities.edge_props`` holds each KG edge's ``properties`` as written, one element per
    edge of the (item, entity, role), in file order: a person can be both host and guest of one
    source, so a row can stand for two edges. A JSON array, checked.

    ``documents_series_root_key`` allows one served document per series (item, kind, variant): the
    one no row supersedes. The deferred constraint trigger on ``entities`` refuses a canonical
    chain at commit (a row's ``canonical_id`` must point at a row that is its own canonical) and
    refuses making a row non-canonical while others still point at it; deferred, so a merge can
    repoint a group in one transaction.

    The CHECKs name what the writers write: an item's role, an entity's type with its scope, a
    source's and item's content type, a document's change kind (``created`` for a series' first
    version, the later versions' kinds after it, and ``withdraw``), an enrichment output's scope
    with the nulls it implies, an identity cluster numbered by its canonical, an insight's voice
    type. ``sources.publisher_id`` references ``entities`` (deleting the entity clears it) and gains
    the index that FK needs; ``cluster_id_history.new_natural_id`` references ``cluster_ids``, with
    its index, as every foreign key has one.

    ``old_natural_id`` has no foreign key: an old id is a retired id by definition, so it is not in
    ``cluster_ids`` (420 of 420 rows on the drill database), and stays plain text.

    Nothing is backfilled: every constraint held on the prod-shaped drill database's data (0
    canonical chains, 0 duplicate series roots, 0 dangling ``publisher_id`` or ``new_natural_id``),
    and ``edge_props`` starts as ``[]`` for the import to fill.

    ``enrichment_outputs.position``, ``entity_pairs.position`` and ``clusters.position`` keep a
    per-entity output's, a pair's and a group's index in its file list: the order is the
    enricher's ranking, so a reader serves it, not a re-sort by a guessed key (a storyline's
    first-match sibling pick depends on it). A pair and a group always have one: rows written
    before are numbered in the order they were served then (a pair by its entities' natural ids,
    a group by its own, within its build and kind), so no reader's order changes; an entity output
    may still have none (NULL, read last).

    ``entity_pairs.score`` becomes double precision, so a pair's ``lift`` is kept there exactly
    and only there: a row written before with ``lift`` in ``detail`` takes it from there into
    ``score`` (``detail`` held the file's value; REAL had rounded the column's).
    """
    # ``schema`` is the plane's name from alembic's config, never input: B608 reads any SQL
    # f-string as injectable, hence its nosec on each statement here.
    schema = context.config.attributes["plane"]
    op.add_column(
        "item_entities",
        sa.Column(
            "edge_props",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        schema=schema,
    )
    for table in ("enrichment_outputs", "entity_pairs", "clusters"):
        op.add_column(table, sa.Column("position", sa.Integer(), nullable=True), schema=schema)
    op.execute(
        f"UPDATE {schema}.entity_pairs p SET position = n.position FROM ("  # nosec B608
        "SELECT p2.build_id, p2.a, p2.b, row_number() OVER ("
        "PARTITION BY p2.build_id ORDER BY ea.natural_id, eb.natural_id) - 1 AS position "
        f"FROM {schema}.entity_pairs p2 "
        f"JOIN {schema}.entities ea ON ea.entity_id = p2.a "
        f"JOIN {schema}.entities eb ON eb.entity_id = p2.b) n "
        "WHERE p.build_id = n.build_id AND p.a = n.a AND p.b = n.b"
    )
    op.execute(
        f"UPDATE {schema}.clusters c SET position = n.position FROM ("  # nosec B608
        "SELECT c2.build_id, c2.cluster_id, row_number() OVER ("
        "PARTITION BY c2.build_id, c2.kind ORDER BY i.natural_id) - 1 AS position "
        f"FROM {schema}.clusters c2 JOIN {schema}.cluster_ids i ON i.cluster_id = c2.cluster_id) n "
        "WHERE c.build_id = n.build_id AND c.cluster_id = n.cluster_id"
    )
    for table in ("entity_pairs", "clusters"):
        op.alter_column(table, "position", nullable=False, schema=schema)
    op.alter_column(
        "entity_pairs",
        "score",
        type_=postgresql.DOUBLE_PRECISION(),
        existing_nullable=False,
        schema=schema,
    )
    op.execute(
        f"UPDATE {schema}.entity_pairs "  # nosec B608
        "SET score = (detail->>'lift')::double precision, "
        "detail = detail - 'lift' WHERE enricher_id = 'topic_cooccurrence_corpus' "
        "AND jsonb_typeof(detail->'lift') = 'number'"
    )
    for table, name, expression in _CHECKS:
        op.create_check_constraint(name, table, expression, schema=schema)

    op.create_index(
        "documents_series_root_key",
        "documents",
        ["item_id", "kind", "variant"],
        unique=True,
        postgresql_where=sa.text("supersedes_id IS NULL"),
        schema=schema,
    )

    # Deferred, the trigger fires at commit with each change's row, which a later change in the
    # transaction may have undone or deleted: it checks the row as it is now.
    op.execute(
        f"CREATE FUNCTION {schema}.entities_canonical_is_canonical() "  # nosec B608
        "RETURNS trigger "
        "LANGUAGE plpgsql AS $$ "
        "DECLARE current bigint; target bigint; "
        "BEGIN "
        f"SELECT canonical_id INTO current FROM {schema}.entities "
        "WHERE entity_id = NEW.entity_id; "
        "IF NOT FOUND OR current = NEW.entity_id THEN RETURN NULL; END IF; "
        f"SELECT canonical_id INTO target FROM {schema}.entities WHERE entity_id = current; "
        "IF FOUND AND target <> current THEN "
        "RAISE EXCEPTION 'entity % points at %, which is not canonical (its canonical is %)', "
        "NEW.entity_id, current, target USING ERRCODE = 'integrity_constraint_violation'; "
        "END IF; "
        f"IF EXISTS (SELECT 1 FROM {schema}.entities WHERE canonical_id = NEW.entity_id "
        "AND entity_id <> NEW.entity_id) THEN "
        "RAISE EXCEPTION 'entity % is not canonical, but other entities still point at it', "
        "NEW.entity_id USING ERRCODE = 'integrity_constraint_violation'; "
        "END IF; "
        "RETURN NULL; "
        "END $$"
    )
    op.execute(
        f"CREATE CONSTRAINT TRIGGER entities_canonical_is_canonical "
        f"AFTER INSERT OR UPDATE OF canonical_id ON {schema}.entities "
        "DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
        f"EXECUTE FUNCTION {schema}.entities_canonical_is_canonical()"
    )

    op.create_foreign_key(
        "sources_publisher_fkey",
        "sources",
        "entities",
        ["publisher_id"],
        ["entity_id"],
        source_schema=schema,
        referent_schema=schema,
        ondelete="SET NULL",
    )
    op.create_index("sources_publisher_idx", "sources", ["publisher_id"], schema=schema)
    op.create_foreign_key(
        "cluster_id_history_new_natural_id_fkey",
        "cluster_id_history",
        "cluster_ids",
        ["new_natural_id"],
        ["natural_id"],
        source_schema=schema,
        referent_schema=schema,
    )
    op.create_index(
        "cluster_id_history_new_idx", "cluster_id_history", ["new_natural_id"], schema=schema
    )


def downgrade() -> None:
    """Drop what :func:`upgrade` added, in reverse order."""
    schema = context.config.attributes["plane"]
    op.drop_index("cluster_id_history_new_idx", table_name="cluster_id_history", schema=schema)
    op.drop_constraint(
        "cluster_id_history_new_natural_id_fkey",
        "cluster_id_history",
        schema=schema,
        type_="foreignkey",
    )
    op.drop_index("sources_publisher_idx", table_name="sources", schema=schema)
    op.drop_constraint("sources_publisher_fkey", "sources", schema=schema, type_="foreignkey")
    op.execute(f"DROP TRIGGER entities_canonical_is_canonical ON {schema}.entities")
    op.execute(f"DROP FUNCTION {schema}.entities_canonical_is_canonical()")
    op.drop_index("documents_series_root_key", table_name="documents", schema=schema)
    for table, name, _expression in reversed(_CHECKS):
        op.drop_constraint(name, table, schema=schema, type_="check")
    op.execute(
        f"UPDATE {schema}.entity_pairs "  # nosec B608
        "SET detail = detail || jsonb_build_object('lift', score) "
        "WHERE enricher_id = 'topic_cooccurrence_corpus'"
    )
    op.alter_column(
        "entity_pairs", "score", type_=sa.REAL(), existing_nullable=False, schema=schema
    )
    for table in ("clusters", "entity_pairs", "enrichment_outputs"):
        op.drop_column(table, "position", schema=schema)
    op.drop_column("item_entities", "edge_props", schema=schema)
