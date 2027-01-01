"""corpus: datasets with their releases, the things they state and the links between them

Revision ID: corpus_0048_reference_knowledge
Revises: corpus_0047_identity_decisions
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects.postgresql import JSONB

revision = "corpus_0048_reference_knowledge"
down_revision = "corpus_0047_identity_decisions"
branch_labels = None
depends_on = None

_NAME = "^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)?$"
_SHOW = "'yes', 'conditional', 'no', 'to_verify'"
_TABLES = (
    "knowledge_settings",
    "knowledge_reference_versions",
    "knowledge_reference",
    "knowledge_mapping_versions",
    "knowledge_mapping_terms",
    "knowledge_mappings",
    "knowledge_source_changes",
    "knowledge_sources",
    "ontology_known_pairs",
    "ontology_looks",
    "ontology_properties",
    "ontology_source_kinds",
    "ontology_rules",
    "ontology_questions",
    "ontology_relationship_types",
    "ontology_entity_types",
    "ontology_core_relationships",
    "ontology_core_types",
    "ontology_versions",
    "ontology_modules",
    "entity_same_checks",
    "entity_same_decisions",
    "entity_same",
    "assertions",
    "claims",
    "dataset_identifiers",
    "dataset_entities",
    "dataset_releases",
    "dataset_show_changes",
    "datasets",
)
_DISPLAY = ("show", "show_basis", "licence", "licence_url", "credit_text")
_STORAGE = "(autovacuum_vacuum_scale_factor = 0.01, autovacuum_analyze_scale_factor = 0.005)"


def _fields(row: str) -> str:
    """The display fields of the trigger's ``row`` as one jsonb."""
    return "jsonb_build_object(" + ", ".join(f"'{c}', {row}.{c}" for c in _DISPLAY) + ")"


def _ranged(table: str, schema: str) -> list:
    """What every statement of a dataset carries: whose it is and the releases that make it."""
    return [
        sa.ForeignKeyConstraint(
            ["dataset_pk", "first_ordinal"],
            [f"{schema}.dataset_releases.dataset_pk", f"{schema}.dataset_releases.ordinal"],
            name=f"{table}_first_fkey",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["dataset_pk", "until_ordinal"],
            [f"{schema}.dataset_releases.dataset_pk", f"{schema}.dataset_releases.ordinal"],
            name=f"{table}_until_fkey",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "until_ordinal IS NULL OR until_ordinal > first_ordinal", name=f"{table}_range_check"
        ),
    ]


def upgrade() -> None:
    """Create seven empty tables and one nullable column (expand-only, ADR-184).

    ``datasets`` is one row per data product, with what a read may show of it; ``dataset_releases``
    one row per state loaded; ``dataset_show_changes`` the log of who set the display fields: one
    trigger writes it, another refuses any other write. ``dataset_entities``,
    ``dataset_identifiers`` and ``assertions`` are a dataset's statements, each from the
    release that first made it (``first_ordinal``) to the first that no longer does
    (``until_ordinal``, NULL while current).
    ``claims`` holds one row per link, whoever states it.

    ``entities.entity_type`` is the registered type of an entity, NULL for every row of today. Its
    CHECK is on the form of the name: the names come from installed modules, which differ between
    deployments. Adding it reads ``entities`` once under the lock; the column is new and empty.

    The log has no foreign key: it outlives the dataset it is about. Every other foreign key is
    ``RESTRICT``: what a dataset stated is taken away by a command that knows the order, never by
    the delete of a row it stands on."""
    schema = context.config.attributes["plane"]
    now = sa.func.now()
    op.create_table(
        "datasets",
        sa.Column("dataset_pk", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("dataset_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("doi", sa.Text(), nullable=True),
        sa.Column("landing_url", sa.Text(), nullable=True),
        sa.Column("licence", sa.Text(), nullable=True),
        sa.Column("licence_url", sa.Text(), nullable=True),
        sa.Column("credit_text", sa.Text(), nullable=True),
        sa.Column("show", sa.Text(), nullable=False, server_default=sa.text("'to_verify'")),
        sa.Column("show_basis", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=now),
        sa.UniqueConstraint("provider", "dataset_id", name="datasets_provider_dataset_id_key"),
        sa.CheckConstraint(f"show IN ({_SHOW})", name="datasets_show_check"),
        sa.CheckConstraint(
            "show NOT IN ('yes', 'conditional') OR coalesce(credit_text, '') <> ''",
            name="datasets_credit_check",
        ),
        sa.CheckConstraint("provider <> '' AND dataset_id <> ''", name="datasets_named_check"),
        schema=schema,
    )
    op.create_table(
        "dataset_show_changes",
        sa.Column("change_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("dataset_id", sa.Text(), nullable=False),
        sa.Column("before", JSONB(), nullable=True),
        sa.Column("after", JSONB(), nullable=True),
        sa.Column("changed_by", sa.Text(), nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False, server_default=now),
        sa.CheckConstraint("changed_by <> ''", name="dataset_show_changes_by_check"),
        sa.CheckConstraint(
            "before IS NOT NULL OR after IS NOT NULL", name="dataset_show_changes_said_check"
        ),
        schema=schema,
    )
    op.create_index(
        "dataset_show_changes_dataset_idx",
        "dataset_show_changes",
        ["provider", "dataset_id"],
        schema=schema,
    )
    op.execute(
        f"CREATE FUNCTION {schema}.dataset_show_changes_refuse() RETURNS trigger "
        "LANGUAGE plpgsql AS $$ BEGIN "
        # Depth 1 is a statement on the log itself; the trigger on datasets inserts at depth 2.
        "IF TG_OP = 'INSERT' AND pg_trigger_depth() > 1 THEN RETURN NEW; END IF; "
        "RAISE EXCEPTION 'dataset_show_changes is a log: only its trigger writes it'; END $$"
    )
    op.execute(
        "CREATE TRIGGER dataset_show_changes_immutable BEFORE INSERT OR UPDATE OR DELETE "
        f"ON {schema}.dataset_show_changes FOR EACH ROW "
        f"EXECUTE FUNCTION {schema}.dataset_show_changes_refuse()"
    )
    # Written here and not by the caller, so that no write of these columns goes unlogged.
    op.execute(
        # Only names fixed in this file go into the text.
        f"CREATE FUNCTION {schema}.datasets_log_show() "  # nosec B608
        "RETURNS trigger LANGUAGE plpgsql AS $$ "
        "DECLARE was jsonb; became jsonb; BEGIN "
        f"IF TG_OP <> 'INSERT' THEN was := {_fields('OLD')}; END IF; "
        f"IF TG_OP <> 'DELETE' THEN became := {_fields('NEW')}; END IF; "
        f"INSERT INTO {schema}.dataset_show_changes "
        "(provider, dataset_id, before, after, changed_by) "
        "VALUES (coalesce(NEW.provider, OLD.provider), "
        "coalesce(NEW.dataset_id, OLD.dataset_id), was, became, "
        "coalesce(nullif(current_setting('podcast.changed_by', true), ''), current_user)); "
        "RETURN NULL; END $$"
    )
    op.execute(
        "CREATE TRIGGER datasets_log_show AFTER INSERT OR DELETE OR UPDATE OF "
        f"{', '.join(_DISPLAY)} ON {schema}.datasets "
        f"FOR EACH ROW EXECUTE FUNCTION {schema}.datasets_log_show()"
    )
    op.create_table(
        "dataset_releases",
        sa.Column("dataset_pk", sa.BigInteger(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retrieved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("mapping_version", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("ontology_version", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("counts", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.PrimaryKeyConstraint("dataset_pk", "ordinal", name="dataset_releases_pkey"),
        sa.ForeignKeyConstraint(
            ["dataset_pk"],
            [f"{schema}.datasets.dataset_pk"],
            name="dataset_releases_fkey",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "version <> '' AND sha256 ~ '^[0-9a-f]{64}$' AND size_bytes >= 0",
            name="dataset_releases_fetched_check",
        ),
        sa.CheckConstraint("ordinal >= 1", name="dataset_releases_ordinal_check"),
        sa.CheckConstraint(
            "state IN ('current', 'superseded')", name="dataset_releases_state_check"
        ),
        schema=schema,
    )
    op.create_index(
        "dataset_releases_current_idx",
        "dataset_releases",
        ["dataset_pk"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("state = 'current'"),
    )
    op.create_table(
        "dataset_entities",
        sa.Column("dataset_pk", sa.BigInteger(), nullable=False),
        sa.Column("external_key", sa.Text(), nullable=False),
        sa.Column("first_ordinal", sa.Integer(), nullable=False),
        sa.Column("until_ordinal", sa.Integer(), nullable=True),
        sa.Column("entity_id", sa.BigInteger(), nullable=False),
        sa.Column("entity_type", sa.Text(), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("retired", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("props", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.PrimaryKeyConstraint(
            "dataset_pk", "external_key", "first_ordinal", name="dataset_entities_pkey"
        ),
        *_ranged("dataset_entities", schema),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            [f"{schema}.entities.entity_id"],
            name="dataset_entities_entity_fkey",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(f"entity_type ~ '{_NAME}'", name="dataset_entities_entity_type_check"),
        sa.CheckConstraint(
            "octet_length(external_key) BETWEEN 1 AND 1024", name="dataset_entities_key_check"
        ),
        schema=schema,
    )
    op.create_index(
        "dataset_entities_current_idx",
        "dataset_entities",
        ["dataset_pk", "external_key"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("until_ordinal IS NULL"),
    )
    op.create_index("dataset_entities_entity_idx", "dataset_entities", ["entity_id"], schema=schema)
    op.create_table(
        "dataset_identifiers",
        sa.Column("dataset_pk", sa.BigInteger(), nullable=False),
        sa.Column("scheme", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column("first_ordinal", sa.Integer(), nullable=False),
        sa.Column("until_ordinal", sa.Integer(), nullable=True),
        sa.Column("entity_id", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint(
            "dataset_pk", "scheme", "value", "first_ordinal", name="dataset_identifiers_pkey"
        ),
        *_ranged("dataset_identifiers", schema),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            [f"{schema}.entities.entity_id"],
            name="dataset_identifiers_entity_fkey",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "octet_length(scheme) BETWEEN 1 AND 128 AND octet_length(value) BETWEEN 1 AND 1024",
            name="dataset_identifiers_bytes_check",
        ),
        schema=schema,
    )
    op.create_index(
        "dataset_identifiers_current_idx",
        "dataset_identifiers",
        ["scheme", "value", "dataset_pk"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("until_ordinal IS NULL"),
    )
    op.create_index(
        "dataset_identifiers_entity_idx", "dataset_identifiers", ["entity_id"], schema=schema
    )
    op.create_table(
        "claims",
        sa.Column("claim_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("from_id", sa.BigInteger(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("to_id", sa.BigInteger(), nullable=False),
        sa.UniqueConstraint("from_id", "type", "to_id", name="claims_from_type_to_key"),
        sa.ForeignKeyConstraint(
            ["from_id"],
            [f"{schema}.entities.entity_id"],
            name="claims_from_fkey",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["to_id"],
            [f"{schema}.entities.entity_id"],
            name="claims_to_fkey",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint("from_id <> to_id", name="claims_distinct_check"),
        sa.CheckConstraint(f"type ~ '{_NAME}'", name="claims_type_check"),
        schema=schema,
    )
    op.create_index("claims_to_type_idx", "claims", ["to_id", "type"], schema=schema)
    op.create_table(
        "assertions",
        sa.Column("dataset_pk", sa.BigInteger(), nullable=False),
        sa.Column("external_key", sa.Text(), nullable=False),
        sa.Column("first_ordinal", sa.Integer(), nullable=False),
        sa.Column("until_ordinal", sa.Integer(), nullable=True),
        sa.Column("claim_id", sa.BigInteger(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=True),
        sa.Column("valid_until", sa.Date(), nullable=True),
        sa.Column("props", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.PrimaryKeyConstraint(
            "dataset_pk", "external_key", "first_ordinal", name="assertions_pkey"
        ),
        *_ranged("assertions", schema),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            [f"{schema}.claims.claim_id"],
            name="assertions_claim_fkey",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "valid_from IS NULL OR valid_until IS NULL OR valid_from <= valid_until",
            name="assertions_valid_check",
        ),
        sa.CheckConstraint(
            "octet_length(external_key) BETWEEN 1 AND 4096", name="assertions_key_check"
        ),
        schema=schema,
    )
    op.create_index(
        "assertions_current_idx",
        "assertions",
        ["dataset_pk", "external_key"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("until_ordinal IS NULL"),
    )
    op.create_index("assertions_claim_idx", "assertions", ["claim_id"], schema=schema)
    for table in ("dataset_entities", "dataset_identifiers", "assertions"):
        for end in ("first", "until"):
            op.create_index(
                f"{table}_{end}_idx", table, ["dataset_pk", f"{end}_ordinal"], schema=schema
            )
    for table in ("dataset_entities", "dataset_identifiers", "claims", "assertions"):
        op.execute(f"ALTER TABLE {schema}.{table} SET {_STORAGE}")
    _same(schema)
    op.add_column("entities", sa.Column("entity_type", sa.Text(), nullable=True), schema=schema)
    op.create_check_constraint(
        "entities_entity_type_check", "entities", f"entity_type ~ '{_NAME}'", schema=schema
    )
    op.create_index(
        "entities_entity_type_idx",
        "entities",
        ["entity_type"],
        schema=schema,
        postgresql_where=sa.text("entity_type IS NOT NULL"),
    )
    # An item that wrote a dataset's id would serve the dataset's thing. The writers refuse it
    # (``corpus_entities.entity_row``); this holds for a statement that goes past them.
    op.execute(
        f"CREATE FUNCTION {schema}.entities_reference_id() RETURNS trigger "
        "LANGUAGE plpgsql AS $$ BEGIN "
        "IF current_setting('podcast.reference_load', true) = 'on' THEN RETURN NEW; END IF; "
        "RAISE EXCEPTION '% is an id only a dataset gives', NEW.natural_id "
        "USING ERRCODE = 'check_violation'; END $$"
    )
    op.execute(
        "CREATE TRIGGER entities_reference_id BEFORE INSERT OR UPDATE OF natural_id "
        f"ON {schema}.entities FOR EACH ROW WHEN (NEW.natural_id LIKE 'object:%:%') "
        f"EXECUTE FUNCTION {schema}.entities_reference_id()"
    )
    # Nor may a join make one thing of a dataset's and another: every reader that follows
    # ``canonical_id`` would carry the label across. It fires after ``entities_canonical_default``,
    # by name, which fills the column. A canonical inserted later in the same transaction is not
    # seen (its foreign key is deferred): no writer does that with a dataset's id.
    op.execute(
        # Only names fixed in this file go into the text.
        f"CREATE FUNCTION {schema}.entities_reference_alone() RETURNS trigger "  # nosec B608
        "LANGUAGE plpgsql AS $$ BEGIN "
        "IF NEW.natural_id LIKE 'object:%:%' OR EXISTS (SELECT 1 "
        f"FROM {schema}.entities c WHERE c.entity_id = NEW.canonical_id "
        "AND c.natural_id LIKE 'object:%:%') THEN "
        "RAISE EXCEPTION '% cannot be one with another thing: a dataset states one of them', "
        "NEW.natural_id USING ERRCODE = 'check_violation'; END IF; "
        "RETURN NEW; END $$"
    )
    op.execute(
        "CREATE TRIGGER entities_reference_alone BEFORE INSERT OR UPDATE OF canonical_id "
        f"ON {schema}.entities FOR EACH ROW WHEN (NEW.canonical_id <> NEW.entity_id) "
        f"EXECUTE FUNCTION {schema}.entities_reference_alone()"
    )


def _same(schema: str) -> None:
    """Which entities of different datasets are one: the outcome of the joining rules,
    replaced as a whole each time they run, and a person's decisions that the rules read. Both
    hold written ids and no foreign key: an entity that is undone and loaded again keeps its id,
    and a decision on it stands."""
    op.create_table(
        "entity_same",
        sa.Column("natural_id", sa.Text(), primary_key=True),
        sa.Column("shown", sa.Text(), nullable=False),
        sa.Column("reasons", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("rules", sa.Text(), nullable=False),
        sa.Column(
            "computed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        schema=schema,
    )
    op.create_index("entity_same_shown_idx", "entity_same", ["shown"], schema=schema)
    op.create_table(
        "entity_same_checks",
        sa.Column("a", sa.Text(), primary_key=True),
        sa.Column("b", sa.Text(), primary_key=True),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column("checker", sa.Text(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("read_hash", sa.Text(), nullable=False),
        sa.Column("why", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "asked_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "answer IN ('same', 'apart', 'cannot_tell')", name="entity_same_checks_answer_check"
        ),
        sa.CheckConstraint('a COLLATE "C" < b COLLATE "C"', name="entity_same_checks_order_check"),
        schema=schema,
    )
    op.create_table(
        "entity_same_decisions",
        sa.Column("decision_id", sa.BigInteger(), sa.Identity(always=True), primary_key=True),
        sa.Column("a", sa.Text(), nullable=False),
        sa.Column("b", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("reviewer", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "decided_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("withdrawn_by", sa.Text(), nullable=True),
        sa.CheckConstraint("kind IN ('same', 'apart')", name="entity_same_decisions_kind_check"),
        sa.CheckConstraint(
            'a COLLATE "C" < b COLLATE "C" AND reviewer <> \'\'',
            name="entity_same_decisions_said_check",
        ),
        schema=schema,
    )
    op.create_index(
        "entity_same_decisions_standing_idx",
        "entity_same_decisions",
        ["a", "b"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("withdrawn_at IS NULL"),
    )
    _ontology(schema)
    _sources(schema)
    _mappings(schema)
    _reference(schema)


def _reference(schema: str) -> None:
    """Reference lists that code reads by name, each whole, with every loaded version of each;
    and the settings of reference knowledge a person may change, each with who set it."""

    def columns() -> list:
        return [
            sa.Column("version", sa.Text(), nullable=False),
            sa.Column("sha256", sa.Text(), nullable=False),
            sa.Column("document", JSONB(), nullable=False),
            sa.Column("loaded_by", sa.Text(), nullable=False),
            sa.Column(
                "loaded_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
        ]

    op.create_table(
        "knowledge_settings",
        sa.Column("name", sa.Text(), primary_key=True),
        sa.Column("value", JSONB(), nullable=False),
        sa.Column("about", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("set_by", sa.Text(), nullable=False),
        sa.Column(
            "set_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("set_by <> ''", name="knowledge_settings_by_check"),
        schema=schema,
    )
    op.create_table(
        "knowledge_reference",
        sa.Column("name", sa.Text(), primary_key=True),
        *columns(),
        schema=schema,
    )
    op.create_table(
        "knowledge_reference_versions",
        sa.Column("name", sa.Text(), nullable=False),
        *columns(),
        sa.PrimaryKeyConstraint(
            "name", "version", "sha256", name="knowledge_reference_versions_pkey"
        ),
        schema=schema,
    )


def _mappings(schema: str) -> None:
    """How each source's words are read in the ontology's terms: a mapping per reader, its terms,
    and every loaded version whole. Filled by a load, not here."""

    def words(name: str, default: bool = False) -> sa.Column:
        if default:
            return sa.Column(name, sa.Text(), nullable=False, server_default=sa.text("''"))
        return sa.Column(name, sa.Text(), nullable=False)

    def loaded() -> list:
        return [
            words("loaded_by"),
            sa.Column(
                "loaded_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
        ]

    op.create_table(
        "knowledge_mappings",
        sa.Column("name", sa.Text(), primary_key=True),
        words("version"),
        words("about", True),
        words("sha256"),
        *loaded(),
        schema=schema,
    )
    op.create_table(
        "knowledge_mapping_terms",
        words("mapping"),
        words("kind"),
        words("term"),
        words("maps_to"),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("mapping", "kind", "term", name="knowledge_mapping_terms_pkey"),
        sa.ForeignKeyConstraint(
            ["mapping"],
            [f"{schema}.knowledge_mappings.name"],
            name="knowledge_mapping_terms_fkey",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "kind IN ('entity_type', 'relationship_type', 'reference', 'identifier_scheme', "
            "'word', 'states_entity_type', 'states_relationship_type', 'other_relationship')",
            name="knowledge_mapping_terms_kind_check",
        ),
        schema=schema,
    )
    op.create_table(
        "knowledge_mapping_versions",
        words("mapping"),
        words("version"),
        words("sha256"),
        sa.Column("document", JSONB(), nullable=False),
        *loaded(),
        sa.PrimaryKeyConstraint(
            "mapping", "version", "sha256", name="knowledge_mapping_versions_pkey"
        ),
        schema=schema,
    )


def _sources(schema: str) -> None:
    """The list of sources the platform keeps, and the log of every change to it. Filled by a
    load, not here: the list is the installation's."""

    def words(name: str, default: bool = False) -> sa.Column:
        if default:
            return sa.Column(name, sa.Text(), nullable=False, server_default=sa.text("''"))
        return sa.Column(name, sa.Text(), nullable=False)

    def flag(name: str, default: str) -> sa.Column:
        return sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.text(default))

    def changed() -> list:
        return [
            words("changed_by"),
            sa.Column(
                "changed_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
        ]

    op.create_table(
        "knowledge_sources",
        sa.Column("name", sa.Text(), primary_key=True),
        sa.Column("position", sa.Integer(), nullable=False),
        words("came_from"),
        flag("own", "false"),
        flag("enabled", "true"),
        sa.Column("enabled_by", sa.Text(), nullable=False, server_default=sa.text("'seed'")),
        words("reader"),
        words("url"),
        words("title"),
        words("credit"),
        words("licence"),
        words("licence_url", True),
        words("landing_url", True),
        words("provider"),
        words("dataset_id", True),
        words("dataset"),
        words("authority", True),
        sa.Column("asserts", JSONB(), nullable=True),
        words("covers", True),
        words("lacks", True),
        words("about", True),
        flag("refresh", "true"),
        flag("keeps", "false"),
        sa.Column("keep_days", sa.Integer(), nullable=True),
        sa.Column("matters_days", sa.Integer(), nullable=True),
        flag("show", "false"),
        sa.Column("headers", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("terms", JSONB(), nullable=True),
        words("seed_sha", True),
        *changed(),
        sa.CheckConstraint(
            "came_from IN ('shipped', 'file', 'person')", name="knowledge_sources_came_from_check"
        ),
        sa.CheckConstraint(
            "enabled_by IN ('seed', 'file', 'person')", name="knowledge_sources_enabled_by_check"
        ),
        sa.CheckConstraint(
            "authority IN ('', 'curator', 'self_report', 'own_records', 'attestation')",
            name="knowledge_sources_authority_check",
        ),
        sa.CheckConstraint("keep_days IS NULL OR keeps", name="knowledge_sources_keep_check"),
        sa.CheckConstraint("changed_by <> ''", name="knowledge_sources_by_check"),
        schema=schema,
    )
    op.create_index(
        "knowledge_sources_dataset_key",
        "knowledge_sources",
        ["provider", "dataset"],
        unique=True,
        schema=schema,
        postgresql_where=sa.text("enabled"),
    )
    op.create_table(
        "knowledge_source_changes",
        sa.Column("change_id", sa.BigInteger(), sa.Identity(), primary_key=True),
        words("name"),
        words("what"),
        sa.Column("before", JSONB(), nullable=True),
        sa.Column("after", JSONB(), nullable=True),
        *changed(),
        sa.CheckConstraint(
            "what IN ('added', 'changed', 'enabled', 'disabled', 'removed')",
            name="knowledge_source_changes_what_check",
        ),
        sa.CheckConstraint("changed_by <> ''", name="knowledge_source_changes_by_check"),
        schema=schema,
    )
    op.create_index(
        "knowledge_source_changes_name_idx", "knowledge_source_changes", ["name"], schema=schema
    )


def _ontology(schema: str) -> None:
    """The ontology as data: modules of types, every loaded version whole, the core, the entity
    types and relationship types, and the questions a module must answer. Filled by a load, not
    here: what the tables hold is the installation's, and a later version is loaded, not migrated.
    """

    def of_module(table: str) -> sa.ForeignKeyConstraint:
        return sa.ForeignKeyConstraint(
            ["module"],
            [f"{schema}.ontology_modules.name"],
            name=f"{table}_fkey",
            ondelete="CASCADE",
        )

    def flag(name: str) -> sa.Column:
        return sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.text("false"))

    def words(name: str, default: bool = False) -> sa.Column:
        if default:
            return sa.Column(name, sa.Text(), nullable=False, server_default=sa.text("''"))
        return sa.Column(name, sa.Text(), nullable=False)

    def listed(name: str) -> sa.Column:
        return sa.Column(name, JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb"))

    def loaded() -> list:
        return [
            words("loaded_by"),
            sa.Column(
                "loaded_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
        ]

    op.create_table(
        "ontology_modules",
        sa.Column("name", sa.Text(), primary_key=True),
        words("version"),
        words("title", True),
        words("about", True),
        words("sha256"),
        *loaded(),
        schema=schema,
    )
    op.create_table(
        "ontology_versions",
        words("module"),
        words("version"),
        words("sha256"),
        sa.Column("document", JSONB(), nullable=False),
        *loaded(),
        sa.PrimaryKeyConstraint("module", "version", "sha256", name="ontology_versions_pkey"),
        schema=schema,
    )
    op.create_table(
        "ontology_core_types",
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        words("definition"),
        flag("harmful"),
        of_module("ontology_core_types"),
        schema=schema,
    )
    op.create_table(
        "ontology_core_relationships",
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        listed("from_types"),
        listed("to_types"),
        flag("same_core_type"),
        words("harm_at", True),
        of_module("ontology_core_relationships"),
        sa.CheckConstraint(
            "harm_at IN ('', 'from', 'to')", name="ontology_core_relationships_harm_check"
        ),
        schema=schema,
    )
    op.create_table(
        "ontology_entity_types",
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        words("core"),
        words("label"),
        words("plural"),
        words("definition"),
        words("is_not"),
        words("same_when"),
        flag("is_kind"),
        flag("document"),
        flag("whole_name"),
        flag("joins_by_name"),
        words("family", True),
        listed("apart_where"),
        words("same_by_reading", True),
        listed("origins"),
        listed("examples"),
        listed("counter_examples"),
        words("note", True),
        of_module("ontology_entity_types"),
        sa.ForeignKeyConstraint(
            ["core"],
            [f"{schema}.ontology_core_types.name"],
            name="ontology_entity_types_core_fkey",
            deferrable=True,
            initially="DEFERRED",
        ),
        sa.CheckConstraint(f"name ~ '{_NAME}'", name="ontology_entity_types_name_check"),
        schema=schema,
    )
    op.create_table(
        "ontology_relationship_types",
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("core", sa.Text(), nullable=True),
        flag("inverse"),
        words("label"),
        words("inverse_label"),
        words("edge_class"),
        words("definition"),
        words("is_not"),
        listed("from_types"),
        listed("to_types"),
        listed("origins"),
        words("note", True),
        of_module("ontology_relationship_types"),
        sa.ForeignKeyConstraint(
            ["core"],
            [f"{schema}.ontology_core_relationships.name"],
            name="ontology_relationship_types_core_fkey",
            deferrable=True,
            initially="DEFERRED",
        ),
        sa.CheckConstraint(f"name ~ '{_NAME}'", name="ontology_relationship_types_name_check"),
        schema=schema,
    )
    op.create_table(
        "ontology_questions",
        words("module"),
        sa.Column("number", sa.Integer(), nullable=False),
        words("question"),
        sa.Column("closed", sa.Boolean(), nullable=False),
        words("test", True),
        words("gap", True),
        sa.PrimaryKeyConstraint("module", "number", name="ontology_questions_pkey"),
        of_module("ontology_questions"),
        schema=schema,
    )
    op.create_table(
        "ontology_rules",
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        words("definition"),
        words("says", True),
        sa.Column("steps", sa.Integer(), nullable=False, server_default=sa.text("1")),
        listed("levels"),
        of_module("ontology_rules"),
        sa.CheckConstraint("steps >= 1", name="ontology_rules_steps_check"),
        schema=schema,
    )
    op.create_table(
        "ontology_source_kinds",
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        words("label"),
        words("definition"),
        of_module("ontology_source_kinds"),
        schema=schema,
    )
    op.create_table(
        "ontology_properties",
        sa.Column("type", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        words("label"),
        words("kind"),
        sa.Column("definition", sa.Text(), nullable=False, server_default=""),
        sa.Column("used_for", sa.Text(), nullable=False, server_default=""),
        sa.Column("role", sa.Text(), nullable=False, server_default=""),
        of_module("ontology_properties"),
        schema=schema,
    )
    op.create_table(
        "ontology_looks",
        sa.Column("type", sa.Text(), primary_key=True),
        sa.Column("id_prefix", sa.Text(), primary_key=True, server_default=""),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        *(
            sa.Column(name, sa.Text(), nullable=False, server_default="")
            for name in ("colour", "border", "shape")
        ),
        sa.Column("size", sa.Integer(), nullable=False, server_default="0"),
        *(
            sa.Column(name, sa.Text(), nullable=False, server_default="")
            for name in (
                "icon",
                "icon_form",
                "icon_disc",
                "icon_media",
                "icon_data",
                "icon_sha",
                "icon_credit",
            )
        ),
        of_module("ontology_looks"),
        schema=schema,
    )
    op.create_table(
        "ontology_known_pairs",
        sa.Column("a", sa.Text(), primary_key=True),
        sa.Column("b", sa.Text(), primary_key=True),
        words("module"),
        sa.Column("position", sa.Integer(), nullable=False),
        words("kind"),
        words("why"),
        sa.CheckConstraint("kind IN ('same', 'apart')", name="ontology_known_pairs_kind_check"),
        of_module("ontology_known_pairs"),
        schema=schema,
    )
    for table, columns in (
        ("ontology_known_pairs", ("module",)),
        ("ontology_looks", ("module",)),
        ("ontology_properties", ("module",)),
        ("ontology_source_kinds", ("module",)),
        ("ontology_rules", ("module",)),
        ("ontology_core_types", ("module",)),
        ("ontology_core_relationships", ("module",)),
        ("ontology_entity_types", ("module", "core")),
        ("ontology_relationship_types", ("module", "core")),
    ):
        for column in columns:
            op.create_index(f"{table}_{column}_idx", table, [column], schema=schema)


def downgrade() -> None:
    """Refuse while any dataset is stored: its releases are the only record of what was known when.
    With none, the foreign keys leave the other tables empty but the log, which goes with them, and
    ``claims``, which is checked. It looks at what is there first, so one that stopped half way can
    be run again. For development and rehearsal: production never runs a downgrade (ADR-169)."""
    schema = context.config.attributes["plane"]
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    present = set(inspector.get_table_names(schema=schema))
    for name in sorted({"datasets", "claims", "entity_same_decisions"} & present):
        stored = sa.table(name, schema=schema)
        rows = bind.execute(sa.select(sa.func.count()).select_from(stored)).scalar_one()
        if rows:
            raise RuntimeError(f"corpus_0048 downgrade refused: {name} holds {rows} row(s)")
    if "ontology_modules" in present:
        # The shipped modules come back with a fill. One a person loaded is only here.
        modules = sa.table("ontology_modules", sa.column("loaded_by"), schema=schema)
        own = bind.execute(
            sa.select(sa.func.count())
            .select_from(modules)
            .where(modules.c.loaded_by != "the platform")
        ).scalar_one()
        if own:
            raise RuntimeError(
                f"corpus_0048 downgrade refused: ontology_modules holds {own} module(s) "
                "that a person loaded"
            )
    for held in (
        "knowledge_mappings",
        "knowledge_mapping_versions",
        "ontology_versions",
        "knowledge_reference_versions",
    ):
        # What a person loaded is only here, its earlier versions included.
        if held in present:
            loaded = sa.table(held, sa.column("loaded_by"), schema=schema)
            own = bind.execute(
                sa.select(sa.func.count())
                .select_from(loaded)
                .where(loaded.c.loaded_by != "the platform")
            ).scalar_one()
            if own:
                raise RuntimeError(
                    f"corpus_0048 downgrade refused: {held} holds {own} row(s) that a person "
                    "loaded"
                )
    if "knowledge_settings" in present:
        setting = sa.table("knowledge_settings", sa.column("set_by"), schema=schema)
        own = bind.execute(
            sa.select(sa.func.count())
            .select_from(setting)
            .where(setting.c.set_by != "the platform")
        ).scalar_one()
        if own:
            raise RuntimeError(
                f"corpus_0048 downgrade refused: knowledge_settings holds {own} value(s) that a "
                "person set"
            )
    if "knowledge_sources" in present:
        # The shipped list comes back with a fill. What a person wrote or changed is only here.
        listed = sa.table(
            "knowledge_sources",
            sa.column("own"),
            sa.column("came_from"),
            sa.column("enabled_by"),
            schema=schema,
        )
        own = bind.execute(
            sa.select(sa.func.count())
            .select_from(listed)
            .where(
                sa.or_(
                    listed.c.own,
                    listed.c.came_from == "person",
                    listed.c.enabled_by == "person",
                )
            )
        ).scalar_one()
        if own:
            raise RuntimeError(
                f"corpus_0048 downgrade refused: knowledge_sources holds {own} source(s) "
                "that a person wrote, changed, enabled or disabled"
            )
    columns = inspector.get_columns("entities", schema=schema)
    if any(column["name"] == "entity_type" for column in columns):
        kinds = sa.table("entities", sa.column("entity_type"), schema=schema)
        rows = bind.execute(
            sa.select(sa.func.count(kinds.c.entity_type)).select_from(kinds)
        ).scalar_one()
        if rows:
            raise RuntimeError(
                f"corpus_0048 downgrade refused: {rows} entities row(s) have an entity type"
            )
        op.drop_index("entities_entity_type_idx", table_name="entities", schema=schema)
        op.drop_constraint("entities_entity_type_check", "entities", type_="check", schema=schema)
        op.drop_column("entities", "entity_type", schema=schema)
    for table in _TABLES:
        if table in present:
            op.drop_table(table, schema=schema)
    op.execute(f"DROP TRIGGER IF EXISTS entities_reference_id ON {schema}.entities")
    op.execute(f"DROP FUNCTION IF EXISTS {schema}.entities_reference_id()")
    op.execute(f"DROP TRIGGER IF EXISTS entities_reference_alone ON {schema}.entities")
    op.execute(f"DROP FUNCTION IF EXISTS {schema}.entities_reference_alone()")
    op.execute(f"DROP FUNCTION IF EXISTS {schema}.dataset_show_changes_refuse()")
    op.execute(f"DROP FUNCTION IF EXISTS {schema}.datasets_log_show()")
