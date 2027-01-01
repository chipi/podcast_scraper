"""Kernel tables (ADR-169): defined WITHOUT a schema, mapped onto the plane at connection time.

Never add ``schema=`` to a ``metadata`` table: the engine's ``schema_translate_map={None: plane}``
and Alembic's per-plane run depend on every kernel table having none. The exceptions are the
``shared`` and ``corpus`` schemas at the end, each with its own metadata and its own history.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    false,
    ForeignKey,
    ForeignKeyConstraint,
    func,
    Identity,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    REAL,
    SmallInteger,
    Table,
    Text,
    text,
    true,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION, JSONB, UUID

metadata = MetaData()

users = Table(
    "users",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("email", Text, nullable=False, server_default=text("''")),
    Column("name", Text, nullable=False, server_default=text("''")),
    # NULL, not '': profiles older than the handle have none, and UNIQUE must not collide them.
    Column("username", Text, nullable=True),
    Column("image", Text, nullable=True),
    Column("provider", Text, nullable=False),
    Column("subject", Text, nullable=False),
    Column("disabled", Boolean, nullable=False, server_default=text("false")),
    Column("role", Text, nullable=False, server_default=text("'listener'")),
    Column("mcp_access", Boolean, nullable=False, server_default=text("true")),
    # NULL until backfilled at the next sign-in; UNIQUE, so one pseudonym is one account.
    Column("analytics_id", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("username", name="users_username_key"),
    UniqueConstraint("analytics_id", name="users_analytics_id_key"),
    CheckConstraint("role IN ('listener', 'creator', 'admin')", name="users_role_check"),
    UniqueConstraint("provider", "subject", name="users_provider_subject_key"),
)

# One row per revision a ``db upgrade`` applied; written by ``migrate.upgrade``, never by the app.
schema_history = Table(
    "schema_history",
    metadata,
    Column("id", Integer, Identity(), primary_key=True),
    Column("revision", Text, nullable=False),
    Column("applied_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("release", Text, nullable=True),
    # Which variable ``release`` came from: CL_RELEASE (the deploy) or PODCAST_RELEASE (image ref).
    Column("release_source", Text, nullable=True),
    Column("duration_ms", Integer, nullable=True),
)


def _user_fk() -> Column[str]:
    """``user_id`` naming an account; the row goes with the account (one cascade, #2273)."""
    return Column(
        "user_id",
        Text,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        primary_key=True,
    )


def _updated_at() -> Column[datetime]:
    return Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now())


# Who may sign in (#2190). At most one row; none means the env policy applies.
access_policy = Table(
    "access_policy",
    metadata,
    Column("id", SmallInteger, primary_key=True, server_default=text("1")),
    Column("mode", Text, nullable=False),
    Column("allowed_emails", ARRAY(Text), nullable=False, server_default=text("'{}'")),
    Column("allowed_domains", ARRAY(Text), nullable=False, server_default=text("'{}'")),
    _updated_at(),
    CheckConstraint("id = 1", name="access_policy_single_row"),
    CheckConstraint("mode IN ('allowlist', 'open')", name="access_policy_mode_check"),
)

# The consent matrix and schedules, as the store merges them onto its defaults (#1414). The
# unsubscribe handle is its own column so the one-click link is one indexed lookup.
comms = Table(
    "comms",
    metadata,
    _user_fk(),
    Column("settings", JSONB, nullable=False),
    Column("unsubscribe_ref", Text, nullable=True),
    _updated_at(),
    UniqueConstraint("unsubscribe_ref", name="comms_unsubscribe_ref_key"),
)

# Web-Push subscriptions, one per device (#1415). ``seq`` keeps the order the list had: a
# re-subscribe moves the endpoint to the end.
push_subscriptions = Table(
    "push_subscriptions",
    metadata,
    Column(
        "user_id",
        Text,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("endpoint", Text, primary_key=True),
    Column("subscription", JSONB, nullable=False),
    Column("seq", BigInteger, Identity(), nullable=False),
)

# The client's free-form preferences object (USERPREFS-1); the server never interprets it.
user_preferences = Table(
    "user_preferences",
    metadata,
    _user_fk(),
    Column("payload", JSONB, nullable=False),
    _updated_at(),
)

# Sign in with Apple's refresh token, kept only so deletion can revoke it.
apple_tokens = Table(
    "apple_tokens",
    metadata,
    _user_fk(),
    Column("refresh_token", Text, nullable=False),
    _updated_at(),
)

# Graph usage events (append-only). The account's events go with the account, as their file did;
# NULL is a signed-out session (the route's ``anon`` bucket, which is not an account).
graph_events = Table(
    "graph_events",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column(
        "user_id",
        Text,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=True,
    ),
    Column("event", JSONB, nullable=False),
    Index("graph_events_user_idx", "user_id", "id"),
)

# The delivery outbox (#1415, RFC-110 §2). No foreign key: a sign-in envelope is written before its
# account exists. ``user_id`` and ``recipient_email`` are copied out of the envelope so account
# deletion can match them.
outbox = Table(
    "outbox",
    metadata,
    Column("envelope_id", Text, primary_key=True),
    Column("envelope", JSONB, nullable=False),
    Column("channel", Text, nullable=True),
    Column("user_id", Text, nullable=True),
    Column("recipient_email", Text, nullable=True),
    Column("status", Text, nullable=False),
    Column("detail", Text, nullable=True),
    _updated_at(),
    CheckConstraint(
        "status IN ('pending', 'delivered', 'bounced', 'complaint', 'suppressed', 'failed')",
        name="outbox_status_check",
    ),
    Index(
        "outbox_pending_idx",
        "channel",
        "updated_at",
        postgresql_where=text("status = 'pending'"),
    ),
    Index("outbox_user_idx", "user_id"),
    Index("outbox_recipient_idx", "recipient_email"),
)

# Consumed magic-link token ids: each link signs in once (app_magic_link).
magic_link_used = Table(
    "magic_link_used",
    metadata,
    Column("token_id", Text, primary_key=True),
    Column("used_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# When a link was last sent to an address, keyed by a hash of it, never the address.
magic_link_requests = Table(
    "magic_link_requests",
    metadata,
    Column("email_hash", Text, primary_key=True),
    Column("requested_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# Operator and security events (#1071). No foreign key: the trail outlives the accounts it names.
audit_log = Table(
    "audit_log",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("ts", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("record", JSONB, nullable=False),
)


#: The ``shared`` schema: the few rows both planes read and write (the operator, 2026-11-05). Its
#: tables name their schema, so the planes' ``schema_translate_map`` leaves them alone.
SHARED_SCHEMA = "shared"
shared_metadata = MetaData(schema=SHARED_SCHEMA)

# Each client app's released version, set from the operator viewer and read by the phones through
# the player api (#2296: one value, not one per plane).
app_releases = Table(
    "app_releases",
    shared_metadata,
    Column("app", Text, primary_key=True),
    Column("version", Text, nullable=False),
    _updated_at(),
    CheckConstraint("app ~ '^[a-z][a-z0-9_]{0,31}$'", name="app_releases_app_check"),
    CheckConstraint(
        "version ~ '^[0-9]{1,4}(\\.[0-9]{1,4}){0,3}$'", name="app_releases_version_check"
    ),
)


#: The ``corpus`` schema: the platform's content tables, read by every plane and the pipeline
#: (ADR-184). Its tables name their schema, like ``shared``'s. ``schema_history`` is the kernel's
#: table definition, written there by ``migrate``.
CORPUS_SCHEMA = "corpus"
corpus_metadata = MetaData(schema=CORPUS_SCHEMA)


def _created_at() -> Column[datetime]:
    return Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now())


#: Who sees a source's items (RFC-138 §2): everyone, or ``admin`` accounts only.
AUDIENCES = ("public", "review")
AUDIENCE_CHECK = "audience IN ('public', 'review')"


def _audience() -> Column[str]:
    """corpus_0034: ``review`` by default, so a row written before the spec's sync reaches it is
    hidden, never shown (fail-closed)."""
    return Column("audience", Text, nullable=False, server_default=text("'review'"))


def _surrogate(name: str) -> Column[int]:
    return Column(name, BigInteger, Identity(), primary_key=True)


_VOICE_TYPES = "'person', 'cameo', 'commercial', 'unknown', 'unidentified'"
# corpus_writer.DOCUMENT_CHANGE_KINDS, copied: corpus_writer imports this module. A unit test
# holds the two equal.
_DOCUMENT_CHANGE_KINDS = (
    "'created', 'retranscribed', 'repunctuated', 'translated', 'corrected', 'updated', 'withdraw'"
)
_ENTITY_TYPES = "'person', 'org', 'topic', 'object'"
_SIDECAR_KINDS = (
    "'speaker_diagnostics', 'asr', 'translation', 'context', 'turns', 'audioref', "
    "'audio_time_map', 'bridge'"
)


# Which migration ran, its dry run included, and the rows it changed: the undo reads the receipts.
corpus_migrations = Table(
    "corpus_migrations",
    corpus_metadata,
    _surrogate("migration_id"),
    Column("natural_id", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    _created_at(),
    Column("to_version", Text, nullable=True),
    Column("last_run_id", BigInteger, ForeignKey("migration_runs.run_id"), nullable=True),
    UniqueConstraint("natural_id", name="corpus_migrations_natural_id_key"),
    # 'dry_run' is allowed and unused: a dry run is a migration_runs row (RFC-135 §2).
    CheckConstraint(
        "status IN ('dry_run', 'applied', 'undone')", name="corpus_migrations_status_check"
    ),
    Index("corpus_migrations_last_run_idx", "last_run_id"),
)

# Every attempt of a migration on rows: dry run, apply, undo, rerun (RFC-135 §2).
migration_runs = Table(
    "migration_runs",
    corpus_metadata,
    _surrogate("run_id"),
    Column("natural_id", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("code_digest", Text, nullable=True),
    Column("outcome_sha256", Text, nullable=True),
    Column("plan", JSONB, nullable=True),
    Column("result", JSONB, nullable=True),
    Column("started_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    CheckConstraint(
        "kind IN ('dry_run', 'apply', 'undo', 'rerun')", name="migration_runs_kind_check"
    ),
    CheckConstraint("status IN ('ok', 'refused', 'failed')", name="migration_runs_status_check"),
    Index("migration_runs_natural_idx", "natural_id", "run_id"),
)

migration_receipts = Table(
    "migration_receipts",
    corpus_metadata,
    _surrogate("receipt_id"),
    Column(
        "migration_id", BigInteger, ForeignKey("corpus_migrations.migration_id"), nullable=False
    ),
    Column("target_table", Text, nullable=False),
    Column("target_key", Text, nullable=False),
    Column("before", JSONB, nullable=True),
    Column("after", JSONB, nullable=True),
    _created_at(),
    Column("run_id", BigInteger, ForeignKey("migration_runs.run_id"), nullable=True),
    Column("seq", Integer, nullable=True),
    Index("migration_receipts_migration_idx", "migration_id"),
    Index("migration_receipts_run_idx", "run_id", "seq"),
)

corpus_meta = Table(
    "corpus_meta",
    corpus_metadata,
    Column("key", Text, primary_key=True),
    Column("value", JSONB, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# ``source_id``'s foreign key is added in corpus_0003, once ``sources`` exists.
ingestion_runs = Table(
    "ingestion_runs",
    corpus_metadata,
    _surrogate("run_id"),
    Column("natural_id", Text, nullable=False),
    Column(
        "source_id",
        BigInteger,
        ForeignKey("sources.source_id", name="ingestion_runs_source_id_fkey"),
        nullable=True,
    ),
    Column("status", Text, nullable=False, server_default=text("'running'")),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    _created_at(),
    Column("summary", JSONB, nullable=True),
    # corpus_0040: the data job kind of a jobs-worker attempt (RFC-141 §7); NULL is a pipeline run.
    Column("job_kind", Text, nullable=True),
    # corpus_0044: why a data job attempt ended ``skipped``.
    Column("end_reason", Text, nullable=True),
    UniqueConstraint("natural_id", name="ingestion_runs_natural_id_key"),
    # corpus_0022: ``stale`` is a run whose process died before it closed the row. corpus_0044:
    # ``skipped`` is a data job attempt that had nothing to do, and only one with a reason.
    CheckConstraint(
        "status IN ('running', 'succeeded', 'failed', 'stale', 'skipped')",
        name="ingestion_runs_status_check",
    ),
    CheckConstraint(
        "end_reason IS NULL OR char_length(end_reason) BETWEEN 1 AND 500",
        name="ingestion_runs_end_reason_check",
    ),
    CheckConstraint(
        "status <> 'skipped' OR (job_kind IS NOT NULL AND end_reason IS NOT NULL)",
        name="ingestion_runs_skipped_is_a_job",
    ),
    Index("ingestion_runs_created_idx", text("created_at DESC")),
    Index("ingestion_runs_source_idx", "source_id"),
    Index(
        "ingestion_runs_job_status_idx",
        "status",
        postgresql_where=text("job_kind IS NOT NULL"),
    ),
)

run_item_outcomes = Table(
    "run_item_outcomes",
    corpus_metadata,
    _surrogate("outcome_id"),
    Column(
        "run_id",
        BigInteger,
        ForeignKey("ingestion_runs.run_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "item_id",
        BigInteger,
        ForeignKey(
            "content_items.item_id", name="run_item_outcomes_item_id_fkey", ondelete="SET NULL"
        ),
        nullable=True,
    ),
    Column("outcome", Text, nullable=False),
    Column("detail", JSONB, nullable=True),
    _created_at(),
    Index("run_item_outcomes_run_idx", "run_id"),
    Index("run_item_outcomes_item_idx", "item_id"),
    # The skip gate's lookup of an episode's refusal, before its download (corpus_0036).
    Index(
        "run_item_outcomes_refused_idx",
        text("(detail ->> 'episode_id')"),
        postgresql_where=text("outcome = 'language_refused'"),
    ),
)

# What produced a row (stage, method version, model, prompt hash, git sha, run).
processing_stages = Table(
    "processing_stages",
    corpus_metadata,
    _surrogate("processing_stage_id"),
    Column("stage", Text, nullable=False),
    Column("method_version", Text, nullable=True),
    Column("model", Text, nullable=True),
    Column("prompt_hash", Text, nullable=True),
    Column("git_sha", Text, nullable=True),
    Column("run_id", BigInteger, ForeignKey("ingestion_runs.run_id"), nullable=True),
    _created_at(),
    # An item's processing manifest is its stage rows (corpus_0020).
    Column(
        "item_id",
        BigInteger,
        ForeignKey("content_items.item_id", name="processing_stages_item_fkey", ondelete="CASCADE"),
        nullable=True,
    ),
    Column("status", Text, nullable=True),
    Column("detail", JSONB, nullable=True),
    Index("processing_stages_run_idx", "run_id"),
    Index("processing_stages_item_idx", "item_id", "stage"),
)

enrichment_runs = Table(
    "enrichment_runs",
    corpus_metadata,
    _surrogate("enrichment_run_id"),
    Column("natural_id", Text, nullable=False),
    Column("status", Text, nullable=False, server_default=text("'running'")),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    _created_at(),
    Column("summary", JSONB, nullable=True),
    UniqueConstraint("natural_id", name="enrichment_runs_natural_id_key"),
    Index("enrichment_runs_created_idx", text("created_at DESC")),
)

# The job's cursor lives on its row, so a restarted job resumes from it.
jobs = Table(
    "jobs",
    corpus_metadata,
    _surrogate("job_id"),
    Column("natural_id", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("status", Text, nullable=False, server_default=text("'queued'")),
    Column("cursor", JSONB, nullable=True),
    _created_at(),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("detail", JSONB, nullable=True),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint("natural_id", name="jobs_natural_id_key"),
    # corpus_0022: the job registry's statuses (``server/jobs.py``).
    CheckConstraint(
        "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled', 'stale')",
        name="jobs_status_check",
    ),
    Index("jobs_created_idx", text("created_at DESC")),
)

# A writer re-checks its lease in every chunk: ``holder = :me AND expires_at > clock_timestamp()``
# (the wall clock: ``now()`` is the transaction's start).
job_leases = Table(
    "job_leases",
    corpus_metadata,
    _surrogate("lease_id"),
    Column("resource", Text, nullable=False),
    Column("mode", Text, nullable=False),
    Column("holder", Text, nullable=False),
    Column("job_id", BigInteger, ForeignKey("jobs.job_id", ondelete="CASCADE"), nullable=True),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("heartbeat_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    _created_at(),
    UniqueConstraint("resource", "holder", name="job_leases_resource_holder_key"),
    CheckConstraint("mode IN ('exclusive', 'shared')", name="job_leases_mode_check"),
    Index("job_leases_expires_idx", "expires_at"),
    Index("job_leases_job_idx", "job_id"),
)

assets = Table(
    "assets",
    corpus_metadata,
    _surrogate("asset_id"),
    Column("owner_kind", Text, nullable=False),
    Column("owner_id", BigInteger, nullable=False),
    Column("role", Text, nullable=False),
    Column("path", Text, nullable=False),
    Column("content_type", Text, nullable=False),
    # corpus_0027: the image's licence and attribution sidecar body.
    Column("attrs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    _created_at(),
    UniqueConstraint("owner_kind", "owner_id", "role", name="assets_owner_role_key"),
)

sources = Table(
    "sources",
    corpus_metadata,
    _surrogate("source_id"),
    Column("natural_id", Text, nullable=False),
    Column("raw_feed_id", Text, nullable=True),
    Column("content_type", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column(
        "publisher_id",
        BigInteger,
        ForeignKey("entities.entity_id", ondelete="SET NULL", name="sources_publisher_fkey"),
        nullable=True,
    ),
    Column("language", Text, nullable=True),
    Column("category", Text, nullable=True),
    Column("licence", Text, nullable=True),
    Column(
        "artwork_asset_id",
        BigInteger,
        ForeignKey("assets.asset_id", ondelete="SET NULL"),
        nullable=True,
    ),
    _created_at(),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # corpus_0010: the feed fields the catalog row reads that no column holds.
    Column("type_attrs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    _audience(),
    CheckConstraint(AUDIENCE_CHECK, name="sources_audience_check"),
    UniqueConstraint("natural_id", name="sources_natural_id_key"),
    UniqueConstraint("raw_feed_id", name="sources_raw_feed_id_key"),
    Index("sources_artwork_idx", "artwork_asset_id"),
    Index("sources_publisher_idx", "publisher_id"),
)


def _flag(name: str) -> Column[bool]:
    return Column(name, Boolean, nullable=False, server_default=text("false"))


def _flags() -> list[Column[bool]]:
    return [
        _flag(n)
        for n in ("has_transcript", "has_gi", "has_kg", "has_moments", "withheld", "unusable")
    ]


# ``served`` (0 not served, 1 served) replaces the read-time rule for the newest copy of an item; a
# superseded copy is not a row. It is the rule over three stored reasons (corpus_0027's CHECK):
# served iff not ``unusable``, not ``withheld`` and ``text_kept``.
content_items = Table(
    "content_items",
    corpus_metadata,
    _surrogate("item_id"),
    Column("natural_id", Text, nullable=False),
    Column("slug", Text, nullable=False),
    Column("source_id", BigInteger, ForeignKey("sources.source_id"), nullable=False),
    Column("external_item_id", Text, nullable=False),
    Column("content_type", Text, nullable=False),
    Column("editorial_type", Text, nullable=True),
    Column("title", Text, nullable=False),
    # Each time is nullable: unknown stays null, never a guess.
    Column("published_at", DateTime(timezone=True), nullable=True),
    Column("filed_at", DateTime(timezone=True), nullable=True),
    Column("period_start", DateTime(timezone=True), nullable=True),
    Column("period_end", DateTime(timezone=True), nullable=True),
    Column("observed_at", DateTime(timezone=True), nullable=True),
    Column("ingested_at", DateTime(timezone=True), nullable=True),
    Column("duration_s", Integer, nullable=True),
    Column("language", Text, nullable=True),
    Column("served", SmallInteger, nullable=False, server_default=text("1")),
    *_flags(),
    Column("text_kept", Boolean, nullable=False, server_default=true()),
    Column("type_attrs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    _created_at(),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # corpus_0008: the source columns this item states; the source row is merged from them.
    Column("source_attrs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    # corpus_0034: the source's audience, denormalised so the visibility rule needs no join.
    _audience(),
    CheckConstraint(AUDIENCE_CHECK, name="content_items_audience_check"),
    # corpus_0027: the episode's artwork, moved from the dropped item_cards; the assets importer
    # (row 14) links it.
    Column(
        "artwork_asset_id",
        BigInteger,
        ForeignKey("assets.asset_id", ondelete="SET NULL"),
        nullable=True,
    ),
    UniqueConstraint("natural_id", name="content_items_natural_id_key"),
    UniqueConstraint("slug", name="content_items_slug_key"),
    UniqueConstraint("source_id", "external_item_id", name="content_items_source_external_key"),
    CheckConstraint(
        "served = CASE WHEN NOT unusable AND NOT withheld AND text_kept THEN 1 ELSE 0 END",
        name="content_items_served_check",
    ),
    # No CHECK on content_type: an extension registers a type in code (ADR-177, ADR-181;
    # corpus_0025).
    Index("content_items_artwork_idx", "artwork_asset_id"),
    Index(
        "content_items_published_idx",
        text("published_at DESC"),
        "item_id",
        postgresql_where=text("served > 0"),
    ),
    Index(
        "content_items_source_published_idx",
        "source_id",
        text("published_at DESC"),
        postgresql_where=text("served > 0"),
    ),
    Index(
        "content_items_type_published_idx",
        "content_type",
        text("published_at DESC"),
        postgresql_where=text("served > 0"),
    ),
    Index(
        "content_items_title_trgm_idx",
        "title",
        postgresql_using="gin",
        postgresql_ops={"title": "gin_trgm_ops"},
    ),
)

# A document is one version of one kind and variant of an item; the served one is the one no row
# supersedes.
documents = Table(
    "documents",
    corpus_metadata,
    _surrogate("document_id"),
    Column(
        "item_id",
        BigInteger,
        ForeignKey("content_items.item_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("kind", Text, nullable=False),
    Column("variant", Text, nullable=False),
    Column("version", Integer, nullable=False, server_default=text("1")),
    Column("supersedes_id", BigInteger, nullable=True),
    Column("change_kind", Text, nullable=True),
    Column("body_sha256", Text, nullable=True),
    Column("fetched_at", DateTime(timezone=True), nullable=True),
    Column("extraction", Text, nullable=True),
    Column("extractor_version", Text, nullable=True),
    _created_at(),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint(
        "item_id", "kind", "variant", "version", name="documents_item_kind_variant_version_key"
    ),
    UniqueConstraint("supersedes_id", name="documents_supersedes_key"),
    UniqueConstraint("item_id", "document_id", name="documents_item_document_key"),
    UniqueConstraint(
        "item_id", "kind", "variant", "document_id", name="documents_series_document_key"
    ),
    ForeignKeyConstraint(
        ["item_id", "kind", "variant", "supersedes_id"],
        [
            "documents.item_id",
            "documents.kind",
            "documents.variant",
            "documents.document_id",
        ],
        name="documents_supersedes_fkey",
    ),
    CheckConstraint(
        "variant IN ('raw', 'cleaned', 'adfree', 'en')", name="documents_variant_check"
    ),
    CheckConstraint("version >= 1", name="documents_version_check"),
    CheckConstraint(
        f"change_kind IN ({_DOCUMENT_CHANGE_KINDS})", name="documents_change_kind_check"
    ),
    # One served document per series: the one no row supersedes.
    Index(
        "documents_series_root_key",
        "item_id",
        "kind",
        "variant",
        unique=True,
        postgresql_where=text("supersedes_id IS NULL"),
    ),
    Index("documents_supersedes_idx", "item_id", "kind", "variant", "supersedes_id"),
)

# An (item, kind, variant) a migration took away and no writer may write again (corpus_0038):
# the writers read it by its key before they write a document, so a stale file of the item cannot
# bring back what the migration deleted. One row per series; it follows its item.
documents_retired = Table(
    "documents_retired",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("variant", Text, nullable=False),
    Column("migration_id", BigInteger, nullable=False),
    Column("retired_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("item_id", "kind", "variant", name="documents_retired_pkey"),
    ForeignKeyConstraint(
        ["item_id"],
        ["content_items.item_id"],
        name="documents_retired_item_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["migration_id"],
        ["corpus_migrations.migration_id"],
        name="documents_retired_migration_fkey",
    ),
    CheckConstraint(
        "variant IN ('raw', 'cleaned', 'adfree', 'en')", name="documents_retired_variant_check"
    ),
    Index("documents_retired_migration_idx", "migration_id"),
)

_SCOPES = "'person', 'organisation', 'topic', 'object'"

# CRFC-005 section 6's autovacuum settings: on the edge tables since corpus_0009, and since
# corpus_0033 on every table an item's re-import rewrites (database's review M2, 2026-12-03).
_EDGE_STORAGE = {"autovacuum_vacuum_scale_factor": 0.01, "autovacuum_analyze_scale_factor": 0.005}

#: An identity cluster whose display name was decided. The partial index
#: ``identity_clusters_decided_idx`` and the decided-names map of ``graph._display_name`` are
#: written with this one text, so the planner can prove the map's scan is the index's (R5).
DECIDED_DISPLAY = "display_evidence <> '{}'::jsonb"

# Every written id is a row; ``canonical_id`` is the id its identity resolves to (itself for a
# canonical row, filled by the ``entities_canonical_default`` insert trigger that corpus_0005
# creates and the metadata cannot describe). Deferred, so a merge can repoint a group in one commit;
# the deferred ``entities_canonical_is_canonical`` trigger (corpus_0024) refuses a chain at commit.
entities = Table(
    "entities",
    corpus_metadata,
    _surrogate("entity_id"),
    Column("natural_id", Text, nullable=False),
    Column("type", Text, nullable=False),
    Column("label", Text, nullable=False),
    Column("normalized_label", Text, nullable=False),
    Column("canonical_id", BigInteger, nullable=False),
    # corpus_0027: set at insert by ``corpus_entities.entity_row`` (the one predicate each).
    # ``placeholder``: a person that is an unresolved diarization voice; ``filler``: a topic that is
    # conversational boilerplate.
    _flag("placeholder"),
    _flag("filler"),
    _created_at(),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # corpus_0048: the registered type of an entity a dataset states (``knowledge_types``), NULL for
    # every other row. Such a row is read through ``db.knowledge``, which asks the dataset's rule.
    Column("entity_type", Text, nullable=True),
    UniqueConstraint("natural_id", name="entities_natural_id_key"),
    ForeignKeyConstraint(
        ["canonical_id"],
        ["entities.entity_id"],
        name="entities_canonical_fkey",
        deferrable=True,
        initially="DEFERRED",
    ),
    CheckConstraint(f"type IN ({_ENTITY_TYPES})", name="entities_type_check"),
    CheckConstraint(
        r"entity_type ~ '^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)?$'", name="entities_entity_type_check"
    ),
    Index(
        "entities_entity_type_idx", "entity_type", postgresql_where=text("entity_type IS NOT NULL")
    ),
    Index("entities_canonical_idx", "canonical_id"),
    Index("entities_type_label_idx", "type", "normalized_label"),
    Index(
        "entities_label_trgm_idx",
        "normalized_label",
        postgresql_using="gin",
        postgresql_ops={"normalized_label": "gin_trgm_ops"},
    ),
    postgresql_with=_EDGE_STORAGE,
)

entity_identifiers = Table(
    "entity_identifiers",
    corpus_metadata,
    Column(
        "entity_id",
        BigInteger,
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("scheme", Text, nullable=False),
    Column("value", Text, nullable=False),
    # The identity build that wrote the row, or last kept it (RFC-146, I4); NULL for a row no build
    # wrote. A build a row names cannot be removed: the row would go, or pass for somebody else's.
    Column(
        "build_id",
        BigInteger,
        ForeignKey("identity_builds.build_id", ondelete="RESTRICT"),
        nullable=True,
    ),
    PrimaryKeyConstraint("entity_id", "scheme", name="entity_identifiers_pkey"),
    UniqueConstraint("scheme", "value", name="entity_identifiers_scheme_value_key"),
    Index("entity_identifiers_build_idx", "build_id"),
)

#: UTF-8 bytes an identifier claim's scheme and value may hold: the claim's key is a B-tree entry,
#: which Postgres refuses past about 2,700 bytes. The import drops a longer one and the table
#: refuses it (corpus_0046).
SCHEME_BYTES = 128
VALUE_BYTES = 1024

# Every identifier an item states for an entity (RFC-146, I4): ``entity_identifiers`` holds one
# entity per identifier, so two written ids stating one are kept here and joined by the identity
# build. ``extension`` is NULL for the platform's own content types. An item's re-import replaces
# its claims.
entity_identifier_claims = Table(
    "entity_identifier_claims",
    corpus_metadata,
    Column(
        "entity_id",
        BigInteger,
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("scheme", Text, nullable=False),
    Column("value", Text, nullable=False),
    Column(
        "item_id",
        BigInteger,
        ForeignKey("content_items.item_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("extension", Text, nullable=True),
    PrimaryKeyConstraint(
        "entity_id", "scheme", "value", "item_id", name="entity_identifier_claims_pkey"
    ),
    CheckConstraint("scheme <> '' AND value <> ''", name="entity_identifier_claims_stated_check"),
    CheckConstraint(
        f"octet_length(scheme) <= {SCHEME_BYTES} AND octet_length(value) <= {VALUE_BYTES}",
        name="entity_identifier_claims_bytes_check",
    ),
    Index("entity_identifier_claims_item_idx", "item_id"),
    Index("entity_identifier_claims_identifier_idx", "scheme", "value"),
    postgresql_with=_EDGE_STORAGE,
)

identity_builds = Table(
    "identity_builds",
    corpus_metadata,
    _surrogate("build_id"),
    Column("rule_version", Text, nullable=False),
    Column("inputs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("built_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("state", Text, nullable=False),
    Column("published_at", DateTime(timezone=True), nullable=True),
    CheckConstraint(
        "state IN ('built', 'published', 'retired', 'refused')", name="identity_builds_state_check"
    ),
    # One pointer to the served build; undo publishes the previous build again.
    Index(
        "identity_builds_one_published_idx",
        text("(true)"),
        unique=True,
        postgresql_where=text("state = 'published'"),
    ),
)

# The decision rows of an identity build: what was decided, on what basis, by whom.
identity_changes = Table(
    "identity_changes",
    corpus_metadata,
    Column(
        "decision_id",
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column(
        "build_id",
        BigInteger,
        ForeignKey("identity_builds.build_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("scope", Text, nullable=False),
    Column("action", Text, nullable=False),
    Column("subject_a", Text, nullable=False),
    Column("subject_b", Text, nullable=True),
    Column("basis", Text, nullable=False),
    Column("scorer", Text, nullable=True),
    Column("scorer_version", Text, nullable=True),
    Column("score", REAL, nullable=True),
    Column("evidence", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("decided_by", Text, nullable=False),
    Column("decided_at", DateTime(timezone=True), nullable=False),
    Column("status", Text, nullable=False, server_default=text("'accepted'")),
    CheckConstraint(f"scope IN ({_SCOPES})", name="identity_changes_scope_check"),
    CheckConstraint(
        "action IN ('merge', 'reject', 'confirm')", name="identity_changes_action_check"
    ),
    CheckConstraint("basis IN ('rule', 'scorer', 'human')", name="identity_changes_basis_check"),
    CheckConstraint("status IN ('accepted')", name="identity_changes_status_check"),
    Index("identity_changes_build_idx", "build_id"),
)

# ``cluster_id`` is assigned by the build, durable across builds while the canonical is unchanged.
identity_clusters = Table(
    "identity_clusters",
    corpus_metadata,
    Column(
        "build_id",
        BigInteger,
        ForeignKey("identity_builds.build_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("cluster_id", BigInteger, nullable=False),
    Column("scope", Text, nullable=False),
    Column("canonical_id", BigInteger, ForeignKey("entities.entity_id"), nullable=False),
    Column("display_name", Text, nullable=True),
    Column("display_evidence", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("member_count", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "cluster_id", name="identity_clusters_pkey"),
    UniqueConstraint(
        "build_id", "cluster_id", "scope", name="identity_clusters_build_cluster_scope_key"
    ),
    CheckConstraint(f"scope IN ({_SCOPES})", name="identity_clusters_scope_check"),
    CheckConstraint("member_count >= 1", name="identity_clusters_member_count_check"),
    CheckConstraint("cluster_id = canonical_id", name="identity_clusters_cluster_id_check"),
    Index("identity_clusters_canonical_idx", "canonical_id"),
    Index("identity_clusters_decided_idx", "build_id", postgresql_where=text(DECIDED_DISPLAY)),
)

# The evidence each extension stated to an identity build, as the build used it (RFC-146 §7).
identity_build_evidence = Table(
    "identity_build_evidence",
    corpus_metadata,
    Column(
        "build_id",
        BigInteger,
        ForeignKey("identity_builds.build_id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("extension", Text, nullable=False),
    Column("document", JSONB, nullable=False),
    Column("sha256", Text, nullable=False),
    PrimaryKeyConstraint("build_id", "extension", name="identity_build_evidence_pkey"),
)

# What an operator decided about written ids (RFC-146, I6): read by every rows build. A row is
# withdrawn, never deleted.
identity_decisions = Table(
    "identity_decisions",
    corpus_metadata,
    Column(
        "decision_id",
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    ),
    Column("kind", Text, nullable=False),
    Column("ids", ARRAY(Text), nullable=False),
    Column("reviewer", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("decided_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("held_id", Text, nullable=True),
    Column("withdrawn_by", Text, nullable=True),
    Column("withdrawn_at", DateTime(timezone=True), nullable=True),
    Column("withdrawn_reason", Text, nullable=True),
    CheckConstraint("kind IN ('accept', 'apart')", name="identity_decisions_kind_check"),
    CheckConstraint(
        "cardinality(ids) >= 2 AND (kind <> 'apart' OR cardinality(ids) = 2)",
        name="identity_decisions_ids_check",
    ),
    CheckConstraint("reviewer <> '' AND reason <> ''", name="identity_decisions_stated_check"),
    CheckConstraint(
        "num_nulls(withdrawn_by, withdrawn_at, withdrawn_reason) IN (0, 3)",
        name="identity_decisions_withdrawn_check",
    ),
)

identity_members = Table(
    "identity_members",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("cluster_id", BigInteger, nullable=False),
    Column("member_id", BigInteger, ForeignKey("entities.entity_id"), nullable=False),
    Column("scope", Text, nullable=False),
    Column(
        "decision_id",
        UUID(as_uuid=True),
        ForeignKey("identity_changes.decision_id", ondelete="SET NULL"),
        nullable=True,
    ),
    # One written id is in one cluster per build.
    PrimaryKeyConstraint("build_id", "member_id", name="identity_members_pkey"),
    ForeignKeyConstraint(
        ["build_id", "cluster_id", "scope"],
        ["identity_clusters.build_id", "identity_clusters.cluster_id", "identity_clusters.scope"],
        name="identity_members_cluster_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint(f"scope IN ({_SCOPES})", name="identity_members_scope_check"),
    Index("identity_members_member_idx", "member_id"),
    Index("identity_members_cluster_idx", "build_id", "cluster_id", "scope"),
    Index("identity_members_decision_idx", "decision_id"),
)

# Keyed by document, not variant, so an old version keeps the text its quotes were cut from. The
# sixteen hash partitions (segments_p00..p15) are made by corpus_0004, not listed in the metadata.
segments = Table(
    "segments",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("document_id", BigInteger, nullable=False),
    Column("seq", Integer, nullable=False),
    Column("start_ms", Integer, nullable=True),
    Column("end_ms", Integer, nullable=True),
    Column("speaker_id", BigInteger, nullable=True),
    Column("text", Text, nullable=False),
    # What Player shows per segment (corpus_0020): the voice's label and type, its role, and the
    # segment's id in its source list.
    Column("speaker_label", Text, nullable=True),
    Column("voice_type", Text, nullable=True),
    Column("speaker_role", Text, nullable=True),
    Column("source_segment_id", Text, nullable=True),
    # The diarization voice the file names for the segment's entry (its ``speaker``, SPEAKER_NN),
    # so a label's voices read from rows as from the file (corpus_0030).
    Column("voice_id", Text, nullable=True),
    PrimaryKeyConstraint("item_id", "document_id", "seq", name="segments_pkey"),
    ForeignKeyConstraint(
        ["item_id", "document_id"],
        ["documents.item_id", "documents.document_id"],
        name="segments_document_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["speaker_id"], ["entities.entity_id"], name="segments_speaker_fkey", ondelete="SET NULL"
    ),
    CheckConstraint(
        "start_ms IS NULL OR end_ms IS NULL OR end_ms >= start_ms", name="segments_span_check"
    ),
    CheckConstraint(
        f"voice_type IS NULL OR voice_type IN ({_VOICE_TYPES})", name="segments_voice_type_check"
    ),
    Index("segments_speaker_idx", "speaker_id"),
    # The commercial segments a quote of the same document covers (corpus_0037).
    Index(
        "segments_commercial_idx",
        "item_id",
        "document_id",
        "seq",
        postgresql_where=text("voice_type = 'commercial'"),
    ),
    postgresql_partition_by="HASH (item_id)",
)

# A transcript span the search index cut by tokens, so it can cross voices: ``speakers`` holds
# every speaker of its range. Offsets are characters into the cuts of ``document_cut``.
search_chunks = Table(
    "search_chunks",
    corpus_metadata,
    _surrogate("chunk_id"),
    Column("natural_id", Text, nullable=False),
    Column("item_id", BigInteger, nullable=False),
    Column("document_id", BigInteger, nullable=False),
    Column("start_seq", Integer, nullable=False),
    Column("start_offset", Integer, nullable=False),
    Column("end_seq", Integer, nullable=False),
    Column("end_offset", Integer, nullable=False),
    Column("speakers", ARRAY(BigInteger), nullable=False, server_default=text("'{}'::bigint[]")),
    _created_at(),
    UniqueConstraint("natural_id", name="search_chunks_natural_id_key"),
    ForeignKeyConstraint(
        ["item_id", "document_id"],
        ["documents.item_id", "documents.document_id"],
        name="search_chunks_document_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint(
        "start_seq >= 0 AND start_offset >= 0 AND end_offset >= 0",
        name="search_chunks_bounds_check",
    ),
    CheckConstraint(
        "(end_seq, end_offset) > (start_seq, start_offset)", name="search_chunks_span_check"
    ),
    Index("search_chunks_document_idx", "item_id", "document_id", "start_seq"),
    Index("search_chunks_speakers_idx", "speakers", postgresql_using="gin"),
    postgresql_with=_EDGE_STORAGE,
)

_EMBEDDING_KINDS = (
    "'insight', 'quote', 'transcript', 'summary', 'summary_short', 'kg_topic', 'kg_entity', "
    "'episode_title', 'episode_description', 'storyline', 'news', 'topic_label', 'written', "
    "'written_topic'"
)

# Keyed by the object's natural id (most kinds have no table yet); ``text_hash`` lets a re-index
# embed only what changed. ``vector`` is real[] until E09 chooses its type. The search index build
# owns every row of ``search.two_tier_rows.BUILD_KINDS`` for its model, and its sweep deletes those
# no served item has: no other writer stores those kinds.
embeddings = Table(
    "embeddings",
    corpus_metadata,
    Column("kind", Text, nullable=False),
    Column("object_id", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("text_hash", Text, nullable=False),
    Column("dims", SmallInteger, nullable=False),
    Column("vector", ARRAY(REAL), nullable=False),
    _created_at(),
    PrimaryKeyConstraint("kind", "object_id", "model", name="embeddings_pkey"),
    CheckConstraint(f"kind IN ({_EMBEDDING_KINDS})", name="embeddings_kind_check"),
    CheckConstraint(
        "dims >= 1 AND array_ndims(vector) = 1 AND cardinality(vector) = dims",
        name="embeddings_dims_check",
    ),
    Index("embeddings_model_idx", "model"),
    postgresql_with=_EDGE_STORAGE,
)

# The search index build's last fingerprint per indexed object and model (corpus_0019): an object
# whose fingerprint from rows equals it is not indexed again. ``scope`` 'item' is a content item's
# natural id, 'storyline' a storyline's.
index_fingerprints = Table(
    "index_fingerprints",
    corpus_metadata,
    Column("scope", Text, nullable=False),
    Column("object_id", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("fingerprint", Text, nullable=False),
    Column("indexed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("scope", "object_id", "model", name="index_fingerprints_pkey"),
    CheckConstraint("scope IN ('item', 'storyline')", name="index_fingerprints_scope_check"),
)

# An item's document a stage reads whole, one per item and kind (corpus_0020): what its JSON
# sidecar file held.
item_sidecars = Table(
    "item_sidecars",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("body", JSONB, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("item_id", "kind", name="item_sidecars_pkey"),
    ForeignKeyConstraint(
        ["item_id"], ["content_items.item_id"], name="item_sidecars_item_fkey", ondelete="CASCADE"
    ),
    CheckConstraint(f"kind IN ({_SIDECAR_KINDS})", name="item_sidecars_kind_check"),
)

# A run's or an item's failure as ``corpus_incidents.jsonl`` held it (corpus_0020).
corpus_incidents = Table(
    "corpus_incidents",
    corpus_metadata,
    _surrogate("incident_id"),
    Column(
        "run_id",
        BigInteger,
        ForeignKey("ingestion_runs.run_id", name="corpus_incidents_run_fkey", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("scope", Text, nullable=False),
    Column("category", Text, nullable=False),
    Column("stage", Text, nullable=True),
    Column("exception_type", Text, nullable=True),
    Column("message", Text, nullable=True),
    Column("feed_url", Text, nullable=True),
    Column("episode_id", Text, nullable=True),
    _created_at(),
    # What a batch's rollup counts an episode with no id by (corpus_0036).
    Column("episode_idx", Integer, nullable=True),
    Index("corpus_incidents_created_idx", text("created_at DESC")),
    Index("corpus_incidents_run_idx", "run_id"),
)

# An item parked after repeated failures, until it is released (``parked_episodes.json``).
parked_items = Table(
    "parked_items",
    corpus_metadata,
    Column("park_key", Text, primary_key=True),
    Column("feed_url", Text, nullable=True),
    Column("stage", Text, nullable=True),
    Column("failures", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    # NULL while the item is counting failures below the threshold (corpus_0036).
    Column("parked_at", DateTime(timezone=True), nullable=True),
    Column("released_at", DateTime(timezone=True), nullable=True),
)

# An episode's processing manifest in one run directory, ``<transcript-base>.manifest.json``
# (corpus_0036): its block per stage and the roll-ups over them. A new run starts a new manifest, as
# it starts a new file. ``processing_stages`` keeps each run's blocks.
processing_manifests = Table(
    "processing_manifests",
    corpus_metadata,
    Column("episode_id", Text, primary_key=True),
    # The run directory's name, which the file's path holds.
    Column("run_dir", Text, primary_key=True),
    Column("feed_id", Text, nullable=True),
    Column("run_id", Text, nullable=True),
    Column("schema_version", Integer, nullable=False),
    Column("stages", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("quality_flags", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("cost_usd_total", DOUBLE_PRECISION, nullable=False, server_default=text("0")),
    Column("pipeline_composition_version", Text, nullable=True),
    Column("git_sha", Text, nullable=True),
    Column("git_dirty", Boolean, nullable=True),
    Column("generated_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

# A source's events, which ``show_metadata`` reads (``show_events/*.jsonl``).
source_events = Table(
    "source_events",
    corpus_metadata,
    _surrogate("event_id"),
    Column(
        "source_id",
        BigInteger,
        ForeignKey("sources.source_id", name="source_events_source_fkey", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "run_id",
        BigInteger,
        ForeignKey("ingestion_runs.run_id", name="source_events_run_fkey", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("event", JSONB, nullable=False),
    _created_at(),
    Index("source_events_source_idx", "source_id", "created_at"),
    Index("source_events_run_idx", "run_id"),
)

# One search, its time and type only (``search/query_log.jsonl``).
search_queries = Table(
    "search_queries",
    corpus_metadata,
    _surrogate("query_id"),
    Column("at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("query_type", Text, nullable=False),
    Index("search_queries_at_idx", "at"),
)

# Topic consensus's pair cache (``topic_consensus.pairs_cache.json``): one insight pair's cosine
# and contradiction per model, the pair keyed by the insights' natural ids as the cache keys it.
# A null contradiction is a pair that never reached NLI.
nli_scores = Table(
    "nli_scores",
    corpus_metadata,
    Column("insight_a", Text, nullable=False),
    Column("insight_b", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("cosine", REAL, nullable=False),
    Column("contradiction", REAL, nullable=True),
    _created_at(),
    PrimaryKeyConstraint("insight_a", "insight_b", "model", name="nli_scores_pkey"),
)

# One row (id 1), bumped last in every content transaction (DECISIONS rule 7); corpus_0007 seeds it.
corpus_revision = Table(
    "corpus_revision",
    corpus_metadata,
    Column("id", SmallInteger, primary_key=True, server_default=text("1")),
    Column("revision", BigInteger, nullable=False, server_default=text("0")),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("id = 1", name="corpus_revision_one_row_check"),
    CheckConstraint("revision >= 0", name="corpus_revision_revision_check"),
)

# CRFC-005 3.4: an item's insights (of one document version), the quotes that support them, and the
# entity edges. The edge tables carry the autovacuum settings of section 6 (``_EDGE_STORAGE``).
_INSIGHT_TYPES = "'claim', 'recommendation', 'observation', 'question', 'unknown'"
_MENTION_KINDS = "'ABOUT', 'MENTIONS_PERSON', 'MENTIONS_ORG', 'MENTIONS_OBJECT'"
_PERSON_ROLES = "'host', 'guest', 'mentioned', 'author'"
_ROUTING_TAGS = "'surface', 'connect', 'drop'"

insights = Table(
    "insights",
    corpus_metadata,
    _surrogate("insight_id"),
    Column("natural_id", Text, nullable=False),
    Column("item_id", BigInteger, nullable=False),
    Column("document_id", BigInteger, nullable=False),
    Column("insight_type", Text, nullable=False),
    Column("rank", Integer, nullable=False),
    Column("salience", REAL, nullable=True),
    Column("routing_tag", Text, nullable=False),
    Column("surfaceable", Boolean, nullable=True),
    Column("grounded", Boolean, nullable=True),
    Column("tier", SmallInteger, nullable=True),
    Column("grounding_confidence", REAL, nullable=True),
    Column("position_hint", REAL, nullable=True),
    Column("text_origin", Text, nullable=False),
    Column("visible", Boolean, nullable=False, server_default=true()),
    Column("text", Text, nullable=False),
    # corpus_0017: the GI view's own fields, filled by the GI writers.
    Column("confidence", REAL, nullable=True),
    Column("speaker_voice_type", Text, nullable=True),
    UniqueConstraint("natural_id", name="insights_natural_id_key"),
    ForeignKeyConstraint(
        ["item_id", "document_id"],
        ["documents.item_id", "documents.document_id"],
        name="insights_document_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint(f"insight_type IN ({_INSIGHT_TYPES})", name="insights_type_check"),
    CheckConstraint("text_origin IN ('authored')", name="insights_text_origin_check"),
    CheckConstraint("rank >= 0", name="insights_rank_check"),
    CheckConstraint(
        f"speaker_voice_type IS NULL OR speaker_voice_type IN ({_VOICE_TYPES})",
        name="insights_speaker_voice_type_check",
    ),
    CheckConstraint(f"routing_tag IN ({_ROUTING_TAGS})", name="insights_routing_tag_check"),
    CheckConstraint("tier IS NULL OR tier BETWEEN 0 AND 3", name="insights_tier_check"),
    CheckConstraint(
        "(grounding_confidence IS NULL OR grounding_confidence BETWEEN 0 AND 1) "
        "AND (position_hint IS NULL OR position_hint BETWEEN 0 AND 1)",
        name="insights_unit_check",
    ),
    Index("insights_item_rank_idx", "item_id", "rank"),
    Index("insights_document_idx", "item_id", "document_id"),
    postgresql_with=_EDGE_STORAGE,
)

evidence = Table(
    "evidence",
    corpus_metadata,
    _surrogate("evidence_id"),
    Column("natural_id", Text, nullable=False),
    Column("item_id", BigInteger, nullable=False),
    Column("document_id", BigInteger, nullable=False),
    Column("speaker_id", BigInteger, nullable=True),
    Column("start_seq", Integer, nullable=False),
    Column("start_offset", Integer, nullable=False),
    Column("end_seq", Integer, nullable=False),
    Column("end_offset", Integer, nullable=False),
    Column("start_ms", Integer, nullable=True),
    Column("end_ms", Integer, nullable=True),
    Column("text", Text, nullable=False),
    # corpus_0017: the quote's span in its body (the one its segment range names) and the
    # source language of a translated quote.
    Column("translated_from", Text, nullable=True),
    Column("char_start", Integer, nullable=True),
    Column("char_end", Integer, nullable=True),
    # corpus_0043: where in a long written document the quote falls (ADR-178); null for podcast
    # and news evidence.
    Column("section", Text, nullable=True),
    Column("page", Integer, nullable=True),
    UniqueConstraint("natural_id", name="evidence_natural_id_key"),
    ForeignKeyConstraint(
        ["item_id", "document_id"],
        ["documents.item_id", "documents.document_id"],
        name="evidence_document_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["speaker_id"], ["entities.entity_id"], name="evidence_speaker_fkey", ondelete="SET NULL"
    ),
    CheckConstraint(
        "start_seq >= 0 AND start_offset >= 0 AND end_offset >= 0", name="evidence_bounds_check"
    ),
    CheckConstraint(
        "(end_seq, end_offset) > (start_seq, start_offset)", name="evidence_span_check"
    ),
    CheckConstraint(
        "(start_ms IS NULL) = (end_ms IS NULL) "
        "AND (start_ms IS NULL OR (start_ms >= 0 AND end_ms >= start_ms))",
        name="evidence_ms_check",
    ),
    CheckConstraint(
        "(char_start IS NULL) = (char_end IS NULL) "
        "AND (char_start IS NULL OR (char_start >= 0 AND char_end > char_start))",
        name="evidence_char_check",
    ),
    Index("evidence_document_idx", "item_id", "document_id"),
    Index(
        "evidence_speaker_idx",
        "speaker_id",
        "item_id",
        postgresql_where=text("speaker_id IS NOT NULL"),
    ),
    postgresql_with=_EDGE_STORAGE,
)

insight_support = Table(
    "insight_support",
    corpus_metadata,
    Column("insight_id", BigInteger, nullable=False),
    Column("evidence_id", BigInteger, nullable=False),
    Column("ord", Integer, nullable=False),
    # corpus_0042: the quote's support score GI wrote on its SUPPORTED_BY edge (batch 4 item A7);
    # NULL until the backfill (m0089) or a writer that carries it fills the row.
    Column("nli_score", REAL, nullable=True),
    PrimaryKeyConstraint("insight_id", "evidence_id", name="insight_support_pkey"),
    ForeignKeyConstraint(
        ["insight_id"],
        ["insights.insight_id"],
        name="insight_support_insight_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["evidence_id"],
        ["evidence.evidence_id"],
        name="insight_support_evidence_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("ord >= 0", name="insight_support_ord_check"),
    Index("insight_support_evidence_idx", "evidence_id"),
    postgresql_with=_EDGE_STORAGE,
)

insight_mentions = Table(
    "insight_mentions",
    corpus_metadata,
    Column("insight_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("item_id", BigInteger, nullable=False),
    Column("rank", Integer, nullable=False),
    # The ABOUT edge's confidence (persons/top ranks a person's topics by its sum); null until the
    # GI writers fill it (corpus_0016).
    Column("confidence", REAL, nullable=True),
    PrimaryKeyConstraint("insight_id", "kind", "entity_id", name="insight_mentions_pkey"),
    ForeignKeyConstraint(
        ["insight_id"],
        ["insights.insight_id"],
        name="insight_mentions_insight_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["entity_id"], ["entities.entity_id"], name="insight_mentions_entity_fkey"
    ),
    ForeignKeyConstraint(
        ["item_id"],
        ["content_items.item_id"],
        name="insight_mentions_item_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint(f"kind IN ({_MENTION_KINDS})", name="insight_mentions_kind_check"),
    CheckConstraint("rank >= 0", name="insight_mentions_rank_check"),
    Index(
        "insight_mentions_entity_rank_idx",
        "entity_id",
        "kind",
        "rank",
        "insight_id",
        postgresql_include=["item_id"],
    ),
    Index("insight_mentions_item_idx", "item_id"),
    postgresql_with=_EDGE_STORAGE,
)

insight_attribution = Table(
    "insight_attribution",
    corpus_metadata,
    Column("insight_id", BigInteger, nullable=False),
    Column("person_id", BigInteger, nullable=False),
    Column("item_id", BigInteger, nullable=False),
    PrimaryKeyConstraint("insight_id", "person_id", name="insight_attribution_pkey"),
    ForeignKeyConstraint(
        ["insight_id"],
        ["insights.insight_id"],
        name="insight_attribution_insight_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["person_id"], ["entities.entity_id"], name="insight_attribution_person_fkey"
    ),
    ForeignKeyConstraint(
        ["item_id"],
        ["content_items.item_id"],
        name="insight_attribution_item_fkey",
        ondelete="CASCADE",
    ),
    Index("insight_attribution_person_idx", "person_id", "item_id"),
    Index("insight_attribution_item_idx", "item_id"),
    postgresql_with=_EDGE_STORAGE,
)

# ``published_at`` and ``content_type`` are copied from the item so an entity's newest items, of
# every type or of one, are an index range; the item's writer keeps them equal.
item_entities = Table(
    "item_entities",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("role", Text, nullable=False),
    Column("published_at", DateTime(timezone=True), nullable=True),
    Column("content_type", Text, nullable=False),
    # Each KG edge's ``properties`` as written, one element per edge of this (item, entity, role),
    # in file order: a person can be both host and guest of one source.
    Column("edge_props", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    PrimaryKeyConstraint("item_id", "entity_id", "role", name="item_entities_pkey"),
    CheckConstraint(
        "role IN ('mentions', 'contributes_to', 'about')", name="item_entities_role_check"
    ),
    CheckConstraint("jsonb_typeof(edge_props) = 'array'", name="item_entities_edge_props_check"),
    ForeignKeyConstraint(
        ["item_id"], ["content_items.item_id"], name="item_entities_item_fkey", ondelete="CASCADE"
    ),
    ForeignKeyConstraint(["entity_id"], ["entities.entity_id"], name="item_entities_entity_fkey"),
    Index("item_entities_entity_published_idx", "entity_id", text("published_at DESC"), "item_id"),
    Index(
        "item_entities_entity_type_published_idx",
        "entity_id",
        "content_type",
        text("published_at DESC"),
        "item_id",
    ),
    postgresql_with=_EDGE_STORAGE,
)

# Each node of an item's KG (corpus_0019): its index in the file's node list, the extractor's
# importance order (strongest first), and the node's own properties as the file has them (its label,
# name and description in this item, which the search index embeds). Every node has a row, with an
# edge or without one.
item_nodes = Table(
    "item_nodes",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("position", Integer, nullable=False),
    Column("props", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    PrimaryKeyConstraint("item_id", "entity_id", name="item_nodes_pkey"),
    ForeignKeyConstraint(
        ["item_id"], ["content_items.item_id"], name="item_nodes_item_fkey", ondelete="CASCADE"
    ),
    ForeignKeyConstraint(["entity_id"], ["entities.entity_id"], name="item_nodes_entity_fkey"),
    CheckConstraint("position >= 0", name="item_nodes_position_check"),
    Index("item_nodes_entity_idx", "entity_id", "item_id"),
    postgresql_with=_EDGE_STORAGE,
)

person_roles = Table(
    "person_roles",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("person_id", BigInteger, nullable=False),
    Column("role", Text, nullable=False),
    PrimaryKeyConstraint("item_id", "person_id", "role", name="person_roles_pkey"),
    ForeignKeyConstraint(
        ["item_id"], ["content_items.item_id"], name="person_roles_item_fkey", ondelete="CASCADE"
    ),
    ForeignKeyConstraint(["person_id"], ["entities.entity_id"], name="person_roles_person_fkey"),
    CheckConstraint(f"role IN ({_PERSON_ROLES})", name="person_roles_role_check"),
    Index("person_roles_person_idx", "person_id", "item_id"),
)

# A projections build's rows (corpus_0016): ``build_id`` is a ``projection_builds`` row, and
# the rows go with their build.
topic_relations = Table(
    "topic_relations",
    corpus_metadata,
    Column("topic_a", BigInteger, nullable=False),
    Column("topic_b", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("weight", REAL, nullable=False),
    Column("build_id", BigInteger, nullable=False),
    PrimaryKeyConstraint("build_id", "topic_a", "topic_b", "kind", name="topic_relations_pkey"),
    ForeignKeyConstraint(["topic_a"], ["entities.entity_id"], name="topic_relations_topic_a_fkey"),
    ForeignKeyConstraint(["topic_b"], ["entities.entity_id"], name="topic_relations_topic_b_fkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["projection_builds.build_id"],
        name="topic_relations_build_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("topic_a <> topic_b", name="topic_relations_distinct_check"),
    Index("topic_relations_a_idx", "topic_a", "kind", text("weight DESC"), "topic_b"),
    Index("topic_relations_b_idx", "topic_b", "kind", text("weight DESC"), "topic_a"),
    postgresql_with=_EDGE_STORAGE,
)

# The audio dedup gate's index (#1656), one row per digest a source's episode was transcribed from
# (operator, 2026-11-26: a corpus table, not a file beside the rows). ``identity`` is the episode's
# GUID, else its media URL, as the gate keys it; ``item_id`` is that item when it is a row.
# ``duplicates`` are the identities the gate skipped as copies of it, which the nightly's
# ``episode_selection=unprocessed`` must not offer again.
audio_fingerprints = Table(
    "audio_fingerprints",
    corpus_metadata,
    Column("source_id", BigInteger, nullable=False),
    Column("digest", Text, nullable=False),
    Column("identity", Text, nullable=False),
    Column("item_id", BigInteger, nullable=True),
    Column("episode_title", Text, nullable=True),
    Column("transcript_path", Text, nullable=True),
    Column("recorded_at", DateTime(timezone=True), nullable=True),
    Column("duplicates", ARRAY(Text), nullable=False, server_default=text("'{}'::text[]")),
    PrimaryKeyConstraint("source_id", "digest", name="audio_fingerprints_pkey"),
    ForeignKeyConstraint(
        ["source_id"],
        ["sources.source_id"],
        name="audio_fingerprints_source_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["item_id"],
        ["content_items.item_id"],
        name="audio_fingerprints_item_fkey",
        ondelete="SET NULL",
    ),
    CheckConstraint("digest ~ '^[0-9a-f]{64}$'", name="audio_fingerprints_digest_check"),
    Index("audio_fingerprints_item_idx", "item_id"),
)


def _document_fkey(name: str) -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        ["item_id", "document_id"],
        ["documents.item_id", "documents.document_id"],
        name=name,
        ondelete="CASCADE",
    )


# corpus_0023: a raw podcast transcript's word timings, one list per entry of its
# ``.segments.json`` in file order (a cut does not keep one ``segments`` row per entry), each word
# ``[start_ms, end_ms, text, probability]``.
podcast_word_timings = Table(
    "podcast_word_timings",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("document_id", BigInteger, nullable=False),
    Column("words", JSONB, nullable=False),
    PrimaryKeyConstraint("item_id", "document_id", name="podcast_word_timings_pkey"),
    _document_fkey("podcast_word_timings_document_fkey"),
)

# corpus_0023: an ad-free transcript's ad map (``<base>.adfree.admap.json``), as written.
podcast_ad_maps = Table(
    "podcast_ad_maps",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("document_id", BigInteger, nullable=False),
    Column("body", JSONB, nullable=False),
    PrimaryKeyConstraint("item_id", "document_id", name="podcast_ad_maps_pkey"),
    _document_fkey("podcast_ad_maps_document_fkey"),
)

# The news re-check (CRFC-006 Part B, G7). A source's window in days; a source with no row has a
# window of 0 and is never re-checked, which is how W9 ships dark.
news_recheck_sources = Table(
    "news_recheck_sources",
    corpus_metadata,
    Column("source_id", BigInteger, nullable=False),
    Column("window_days", Integer, nullable=False, server_default=text("0")),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("source_id", name="news_recheck_sources_pkey"),
    ForeignKeyConstraint(
        ["source_id"],
        ["sources.source_id"],
        name="news_recheck_sources_source_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("window_days >= 0", name="news_recheck_sources_window_check"),
)

# One item's re-check state (``news.recheck.RecheckState``) and the validators its page last sent.
# ``done`` and a null ``next_due_at`` go together.
news_recheck = Table(
    "news_recheck",
    corpus_metadata,
    Column("item_id", BigInteger, nullable=False),
    Column("first_fetched_at", DateTime(timezone=True), nullable=False),
    Column("checks_done", Integer, nullable=False, server_default=text("0")),
    Column("next_due_at", DateTime(timezone=True), nullable=True),
    Column("last_status", Text, nullable=True),
    Column("gone_in_a_row", Integer, nullable=False, server_default=text("0")),
    Column("done", Boolean, nullable=False, server_default=text("false")),
    Column("etag", Text, nullable=True),
    Column("last_modified", Text, nullable=True),
    Column("last_checked_at", DateTime(timezone=True), nullable=True),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("item_id", name="news_recheck_pkey"),
    ForeignKeyConstraint(
        ["item_id"],
        ["content_items.item_id"],
        name="news_recheck_item_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("checks_done >= 0 AND gone_in_a_row >= 0", name="news_recheck_counts_check"),
    CheckConstraint("done = (next_due_at IS NULL)", name="news_recheck_due_check"),
    Index("news_recheck_due_idx", "next_due_at", postgresql_where=text("NOT done")),
)

_GROUP_KINDS = "'theme', 'storyline', 'super_theme', 'insight'"
_BUILD_STATES = "'built', 'published', 'retired', 'refused'"

# The clustering build (CRFC-005 §3.7): groups are written under a build and published by pointer
# swap; undo publishes the previous build. ``registry_state`` is the storyline registry's durable
# state the clustering reads back whole (candidates, together, retired, the seed).
cluster_builds = Table(
    "cluster_builds",
    corpus_metadata,
    _surrogate("build_id"),
    Column("rule_version", Text, nullable=False),
    Column("inputs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("min_link_weight", Integer, nullable=True),
    Column("registry_state", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("stats", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("built_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("state", Text, nullable=False),
    Column("published_at", DateTime(timezone=True), nullable=True),
    CheckConstraint(f"state IN ({_BUILD_STATES})", name="cluster_builds_state_check"),
    Index(
        "cluster_builds_one_published_idx",
        text("(true)"),
        unique=True,
        postgresql_where=text("state = 'published'"),
    ),
)

# One durable id per group natural id (``tc:``, ``thc:``, ``sth:``, ``ic:``), allocated once and
# never reused for another group (DECISIONS rule 8).
cluster_ids = Table(
    "cluster_ids",
    corpus_metadata,
    _surrogate("cluster_id"),
    Column("kind", Text, nullable=False),
    Column("natural_id", Text, nullable=False),
    UniqueConstraint("natural_id", name="cluster_ids_natural_id_key"),
    CheckConstraint(f"kind IN ({_GROUP_KINDS})", name="cluster_ids_kind_check"),
)

clusters = Table(
    "clusters",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("cluster_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("label", Text, nullable=False),
    # The group's index in its file list (super-themes: first appearance among the storylines)
    # (corpus_0024).
    Column("position", Integer, nullable=False),
    Column("parent_id", BigInteger, nullable=True),
    Column("member_count", Integer, nullable=True),
    Column("anchor_entity_id", BigInteger, nullable=True),
    Column("state", Text, nullable=True),
    Column("aliases", ARRAY(Text), nullable=False, server_default=text("'{}'::text[]")),
    Column("created_at", DateTime(timezone=True), nullable=True),
    Column("last_active_at", DateTime(timezone=True), nullable=True),
    Column("detail", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    PrimaryKeyConstraint("build_id", "cluster_id", name="clusters_pkey"),
    ForeignKeyConstraint(
        ["build_id"], ["cluster_builds.build_id"], name="clusters_build_fkey", ondelete="CASCADE"
    ),
    ForeignKeyConstraint(["cluster_id"], ["cluster_ids.cluster_id"], name="clusters_cluster_fkey"),
    ForeignKeyConstraint(
        ["build_id", "parent_id"],
        ["clusters.build_id", "clusters.cluster_id"],
        name="clusters_parent_fkey",
    ),
    ForeignKeyConstraint(
        ["anchor_entity_id"], ["entities.entity_id"], name="clusters_anchor_entity_fkey"
    ),
    CheckConstraint(f"kind IN ({_GROUP_KINDS})", name="clusters_kind_check"),
    CheckConstraint("state IS NULL OR state IN ('active', 'quiet')", name="clusters_state_check"),
    Index("clusters_cluster_idx", "cluster_id"),
    Index("clusters_build_kind_idx", "build_id", "kind"),
    Index("clusters_parent_idx", "build_id", "parent_id"),
    Index("clusters_anchor_entity_idx", "anchor_entity_id"),
)

# A group's members: topics (as written) for themes and storylines, insights for insight
# clusters. Episode lists are not stored: ``item_entities`` gives them.
cluster_members = Table(
    "cluster_members",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("cluster_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=True),
    Column("insight_id", BigInteger, nullable=True),
    Column("strength", REAL, nullable=True),
    Column("lift_to_cluster", REAL, nullable=True),
    Column("is_anchor", Boolean, nullable=False, server_default=text("false")),
    # The member's index in its cluster's file list (corpus_0026), as clusters.position is the
    # cluster's.
    Column("position", Integer, nullable=True),
    # corpus_0029: the key a rows migration's receipts need (0066 re-keys topic members); last,
    # where the migration's ADD COLUMN puts it.
    _surrogate("member_id"),
    ForeignKeyConstraint(
        ["build_id", "cluster_id"],
        ["clusters.build_id", "clusters.cluster_id"],
        name="cluster_members_cluster_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(["entity_id"], ["entities.entity_id"], name="cluster_members_entity_fkey"),
    ForeignKeyConstraint(
        ["insight_id"],
        ["insights.insight_id"],
        name="cluster_members_insight_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint(
        "(entity_id IS NULL) <> (insight_id IS NULL)", name="cluster_members_one_member_check"
    ),
    Index("cluster_members_cluster_idx", "build_id", "cluster_id"),
    Index("cluster_members_entity_idx", "entity_id"),
    Index("cluster_members_insight_idx", "insight_id"),
    Index(
        "cluster_members_entity_key",
        "build_id",
        "cluster_id",
        "entity_id",
        unique=True,
        postgresql_where=text("entity_id IS NOT NULL"),
    ),
    Index(
        "cluster_members_insight_key",
        "build_id",
        "cluster_id",
        "insight_id",
        unique=True,
        postgresql_where=text("insight_id IS NOT NULL"),
    ),
)

cluster_id_history = Table(
    "cluster_id_history",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("old_natural_id", Text, nullable=False),
    Column("new_natural_id", Text, nullable=True),
    Column("change", Text, nullable=False),
    PrimaryKeyConstraint("build_id", "old_natural_id", name="cluster_id_history_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["cluster_builds.build_id"],
        name="cluster_id_history_build_fkey",
        ondelete="CASCADE",
    ),
    # No foreign key on ``old_natural_id``: an old id is a retired id, not in ``cluster_ids``.
    ForeignKeyConstraint(
        ["new_natural_id"],
        ["cluster_ids.natural_id"],
        name="cluster_id_history_new_natural_id_fkey",
    ),
    CheckConstraint(
        "(change = 'successor') = (new_natural_id IS NOT NULL) AND change IN ('successor', 'gone')",
        name="cluster_id_history_change_check",
    ),
    Index("cluster_id_history_new_idx", "new_natural_id"),
)

# One row per clustering run's changes (today's clustering_history.jsonl and its backfill).
cluster_events = Table(
    "cluster_events",
    corpus_metadata,
    _surrogate("event_id"),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("kind", Text, nullable=False),
    Column("changes", JSONB, nullable=False),
    Column("source", Text, nullable=True),
    Index("cluster_events_kind_at_idx", "kind", "at"),
)

# The storyline registry's history seeds (corpus_0031; today's
# enrichments/storyline_registry.seed.json): written by the seed command, taken by the next
# storyline run, which records the build it published. A seed is pending while neither
# ``taken_at`` nor ``withdrawn_at`` is set; ``taken_at`` keeps it taken after its build is pruned
# (``publish_groupings`` deletes retired builds but the newest, so the foreign key sets null).
cluster_registry_seeds = Table(
    "cluster_registry_seeds",
    corpus_metadata,
    Column("seed_id", Text, nullable=False),
    Column("registry", JSONB, nullable=False),
    Column("written_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("taken_build_id", BigInteger, nullable=True),
    Column("taken_at", DateTime(timezone=True), nullable=True),
    Column("withdrawn_at", DateTime(timezone=True), nullable=True),
    PrimaryKeyConstraint("seed_id", name="cluster_registry_seeds_pkey"),
    ForeignKeyConstraint(
        ["taken_build_id"],
        ["cluster_builds.build_id"],
        name="cluster_registry_seeds_build_fkey",
        ondelete="SET NULL",
    ),
    CheckConstraint(
        "taken_at IS NULL OR withdrawn_at IS NULL", name="cluster_registry_seeds_state_check"
    ),
    CheckConstraint(
        "taken_build_id IS NULL OR taken_at IS NOT NULL",
        name="cluster_registry_seeds_taken_check",
    ),
    Index("cluster_registry_seeds_build_idx", "taken_build_id"),
)

# Canonical insights (corpus_0032, CRFC-007 §3.4): the same statement across episodes, published
# in the groupings transaction under the cluster build's id. A canonical's UUIDv7 is unique in
# ``canonical_insight_ids`` and per build in ``canonical_insights``: two builds are kept.
canonical_insight_ids = Table(
    "canonical_insight_ids",
    corpus_metadata,
    _surrogate("canonical_insight_id"),
    Column("natural_id", UUID(as_uuid=False), nullable=False),
    UniqueConstraint("natural_id", name="canonical_insight_ids_natural_id_key"),
)

canonical_insights = Table(
    "canonical_insights",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("canonical_insight_id", BigInteger, nullable=False),
    Column("representative_insight_id", BigInteger, nullable=False),
    Column("insight_type", Text, nullable=True),
    Column("member_count", Integer, nullable=False),
    Column("item_count", Integer, nullable=False),
    Column("speaker_count", Integer, nullable=False),
    Column("publisher_count", Integer, nullable=False),
    Column("first_published_at", DateTime(timezone=True), nullable=True),
    Column("last_published_at", DateTime(timezone=True), nullable=True),
    PrimaryKeyConstraint("build_id", "canonical_insight_id", name="canonical_insights_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["cluster_builds.build_id"],
        name="canonical_insights_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["canonical_insight_id"],
        ["canonical_insight_ids.canonical_insight_id"],
        name="canonical_insights_id_fkey",
    ),
    ForeignKeyConstraint(
        ["representative_insight_id"],
        ["insights.insight_id"],
        name="canonical_insights_representative_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("member_count >= 2", name="canonical_insights_members_check"),
    Index("canonical_insights_recent_idx", "build_id", text("last_published_at DESC")),
    Index("canonical_insights_id_idx", "canonical_insight_id"),
    Index("canonical_insights_representative_idx", "representative_insight_id"),
)

canonical_insight_members = Table(
    "canonical_insight_members",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("insight_id", BigInteger, nullable=False),
    Column("canonical_insight_id", BigInteger, nullable=False),
    Column("similarity", REAL, nullable=True),
    PrimaryKeyConstraint("build_id", "insight_id", name="canonical_insight_members_pkey"),
    ForeignKeyConstraint(
        ["build_id", "canonical_insight_id"],
        ["canonical_insights.build_id", "canonical_insights.canonical_insight_id"],
        name="canonical_insight_members_canonical_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["insight_id"],
        ["insights.insight_id"],
        name="canonical_insight_members_insight_fkey",
        ondelete="CASCADE",
    ),
    Index("canonical_insight_members_canonical_idx", "build_id", "canonical_insight_id"),
    Index("canonical_insight_members_insight_idx", "insight_id", "build_id"),
)

canonical_insight_id_history = Table(
    "canonical_insight_id_history",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("old_id", UUID(as_uuid=False), nullable=False),
    Column("new_id", UUID(as_uuid=False), nullable=False),
    Column("kind", Text, nullable=False),
    PrimaryKeyConstraint("build_id", "old_id", "new_id", name="canonical_insight_id_history_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["cluster_builds.build_id"],
        name="canonical_insight_id_history_build_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("kind IN ('merge', 'split')", name="canonical_insight_id_history_kind_check"),
    Index("canonical_insight_id_history_old_idx", "old_id"),
)

# The weight between two groups of one kind (CRFC-004 §1), written by the clustering build.
cluster_links = Table(
    "cluster_links",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("a", BigInteger, nullable=False),
    Column("b", BigInteger, nullable=False),
    Column("weight", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "kind", "a", "b", name="cluster_links_pkey"),
    ForeignKeyConstraint(
        ["build_id", "a"],
        ["clusters.build_id", "clusters.cluster_id"],
        name="cluster_links_a_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["build_id", "b"],
        ["clusters.build_id", "clusters.cluster_id"],
        name="cluster_links_b_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("a < b", name="cluster_links_order_check"),
    Index("cluster_links_a_idx", "build_id", "a"),
    Index("cluster_links_b_idx", "build_id", "b"),
)

# One build per enricher run; one published build per enricher.
enrichment_builds = Table(
    "enrichment_builds",
    corpus_metadata,
    _surrogate("build_id"),
    Column("enricher_id", Text, nullable=False),
    Column("enricher_version", Text, nullable=True),
    Column("computed_at", DateTime(timezone=True), nullable=True),
    Column("built_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("state", Text, nullable=False),
    Column("published_at", DateTime(timezone=True), nullable=True),
    CheckConstraint(f"state IN ({_BUILD_STATES})", name="enrichment_builds_state_check"),
    Index(
        "enrichment_builds_one_published_idx",
        "enricher_id",
        unique=True,
        postgresql_where=text("state = 'published'"),
    ),
)

# An enricher's output read whole: per item, per entity, or for the corpus (both null).
enrichment_outputs = Table(
    "enrichment_outputs",
    corpus_metadata,
    _surrogate("output_id"),
    Column("build_id", BigInteger, nullable=False),
    Column("enricher_id", Text, nullable=False),
    Column("scope", Text, nullable=False),
    Column("item_id", BigInteger, nullable=True),
    Column("entity_id", BigInteger, nullable=True),
    Column("output", JSONB, nullable=False),
    # A per-entity output's index in its envelope list; NULL for a corpus or episode row and for
    # a row written before corpus_0024.
    Column("position", Integer, nullable=True),
    ForeignKeyConstraint(
        ["build_id"],
        ["enrichment_builds.build_id"],
        name="enrichment_outputs_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["item_id"],
        ["content_items.item_id"],
        name="enrichment_outputs_item_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["entity_id"], ["entities.entity_id"], name="enrichment_outputs_entity_fkey"
    ),
    CheckConstraint(
        "(scope = 'corpus' AND item_id IS NULL AND entity_id IS NULL) "
        "OR (scope = 'entity' AND item_id IS NULL AND entity_id IS NOT NULL) "
        "OR (scope = 'episode' AND entity_id IS NULL AND item_id IS NOT NULL)",
        name="enrichment_outputs_scope_check",
    ),
    UniqueConstraint(
        "build_id",
        "scope",
        "item_id",
        "entity_id",
        name="enrichment_outputs_key",
        postgresql_nulls_not_distinct=True,
    ),
    Index("enrichment_outputs_lookup_idx", "enricher_id", "scope", "item_id"),
    Index("enrichment_outputs_item_idx", "item_id"),
    Index("enrichment_outputs_entity_idx", "entity_id"),
)

# A score between two entities (topic similarity, guest co-appearance, topic co-occurrence).
entity_pairs = Table(
    "entity_pairs",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("enricher_id", Text, nullable=False),
    Column("a", BigInteger, nullable=False),
    Column("b", BigInteger, nullable=False),
    # Double precision: a lift is kept here exactly, and only here (corpus_0024).
    Column("score", DOUBLE_PRECISION, nullable=False),
    Column("detail", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    # The pair's index in the envelope's ``pairs`` (corpus_0024).
    Column("position", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "a", "b", name="entity_pairs_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["enrichment_builds.build_id"],
        name="entity_pairs_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(["a"], ["entities.entity_id"], name="entity_pairs_a_fkey"),
    ForeignKeyConstraint(["b"], ["entities.entity_id"], name="entity_pairs_b_fkey"),
    CheckConstraint("a <> b", name="entity_pairs_distinct_check"),
    Index("entity_pairs_a_idx", "a", "enricher_id"),
    Index("entity_pairs_b_idx", "b", "enricher_id"),
)

# One build of the projections after each batch; its published build is the graph's
# ``graph_build_id``, which graph caches and ETags key on (CRFC-005 §5).
projection_builds = Table(
    "projection_builds",
    corpus_metadata,
    _surrogate("build_id"),
    Column("inputs", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("stats", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("built_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("state", Text, nullable=False),
    Column("published_at", DateTime(timezone=True), nullable=True),
    CheckConstraint(f"state IN ({_BUILD_STATES})", name="projection_builds_state_check"),
    Index(
        "projection_builds_one_published_idx",
        text("(true)"),
        unique=True,
        postgresql_where=text("state = 'published'"),
    ),
)
# A canonical entity's shown items and visible insights, and whether it is an umbrella topic (on 0.9
# of the shown KG items, ``intents.umbrella``'s rule; set by the build, corpus_0027).
entity_item_counts = Table(
    "entity_item_counts",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("items", Integer, nullable=False),
    Column("insights", Integer, nullable=False),
    _flag("umbrella"),
    PrimaryKeyConstraint("build_id", "entity_id", name="entity_item_counts_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["projection_builds.build_id"],
        name="entity_item_counts_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["entity_id"], ["entities.entity_id"], name="entity_item_counts_entity_fkey"
    ),
    Index("entity_item_counts_entity_idx", "entity_id"),
)
# The same counts split by the type of the item they are on (``content_items.content_type``; an
# insight counts under its item's type): per build and entity, the sums over the types are the
# entity_item_counts row's items and insights (RFC-139 §1, corpus_0035). An umbrella with no items
# has no row here.
entity_type_counts = Table(
    "entity_type_counts",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("content_type", Text, nullable=False),
    Column("items", Integer, nullable=False),
    Column("insights", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "entity_id", "content_type", name="entity_type_counts_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["projection_builds.build_id"],
        name="entity_type_counts_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["entity_id"], ["entities.entity_id"], name="entity_type_counts_entity_fkey"
    ),
    Index("entity_type_counts_entity_idx", "entity_id"),
)
# The same per ISO week (the Monday, UTC), which replaces temporal_velocity's file.
entity_weeks = Table(
    "entity_weeks",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("kind", Text, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("week", Date, nullable=False),
    Column("items", Integer, nullable=False),
    Column("insights", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "entity_id", "week", name="entity_weeks_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["projection_builds.build_id"],
        name="entity_weeks_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(["entity_id"], ["entities.entity_id"], name="entity_weeks_entity_fkey"),
    CheckConstraint("extract(isodow from week) = 1", name="entity_weeks_monday_check"),
    Index("entity_weeks_kind_week_idx", "build_id", "kind", "week"),
    Index("entity_weeks_entity_idx", "entity_id"),
)
# A group's reach: the distinct shown items of its members' canonical entities (AP-34). Its own
# table, so a published cluster build is never written after publishing.
cluster_reach = Table(
    "cluster_reach",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("cluster_build_id", BigInteger, nullable=False),
    Column("cluster_id", BigInteger, nullable=False),
    Column("reach", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "cluster_id", name="cluster_reach_pkey"),
    ForeignKeyConstraint(
        ["build_id"],
        ["projection_builds.build_id"],
        name="cluster_reach_build_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["cluster_build_id", "cluster_id"],
        ["clusters.build_id", "clusters.cluster_id"],
        name="cluster_reach_cluster_fkey",
        ondelete="CASCADE",
    ),
    Index("cluster_reach_cluster_idx", "cluster_build_id", "cluster_id"),
)


def _projection_build_fk(table: str) -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        ["build_id"],
        ["projection_builds.build_id"],
        name=f"{table}_build_fkey",
        ondelete="CASCADE",
    )


# persons/top (CRFC-005 §5, corpus_0016): per canonical person, the distinct current insights on
# shown items that a quote the person spoke supports, the items they are on, and the rank
# (insights descending, then the person's natural id).
person_rankings = Table(
    "person_rankings",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("entity_id", BigInteger, nullable=False),
    Column("items", Integer, nullable=False),
    Column("insights", Integer, nullable=False),
    Column("rank", Integer, nullable=False),
    # The three topics by summed ABOUT confidence of the quoted insights, in rank order
    # (corpus_0018); NULL until a projection build writes the row.
    Column("top_topic_ids", ARRAY(BigInteger), nullable=True),
    PrimaryKeyConstraint("build_id", "entity_id", name="person_rankings_pkey"),
    _projection_build_fk("person_rankings"),
    ForeignKeyConstraint(
        ["entity_id"], ["entities.entity_id"], name="person_rankings_entity_id_fkey"
    ),
    UniqueConstraint("build_id", "rank", name="person_rankings_rank_key"),
    Index("person_rankings_entity_idx", "entity_id"),
)
# A topic's perspectives (CRFC-005 §5, corpus_0016): per canonical topic and speaker, the counts
# and the rank; the takes themselves are read per request for the speakers shown.
topic_speakers = Table(
    "topic_speakers",
    corpus_metadata,
    Column("build_id", BigInteger, nullable=False),
    Column("topic_id", BigInteger, nullable=False),
    Column("person_id", BigInteger, nullable=False),
    Column("items", Integer, nullable=False),
    Column("insights", Integer, nullable=False),
    Column("rank", Integer, nullable=False),
    PrimaryKeyConstraint("build_id", "topic_id", "person_id", name="topic_speakers_pkey"),
    _projection_build_fk("topic_speakers"),
    ForeignKeyConstraint(["topic_id"], ["entities.entity_id"], name="topic_speakers_topic_id_fkey"),
    ForeignKeyConstraint(
        ["person_id"], ["entities.entity_id"], name="topic_speakers_person_id_fkey"
    ),
    UniqueConstraint("build_id", "topic_id", "rank", name="topic_speakers_rank_key"),
    Index("topic_speakers_topic_idx", "topic_id"),
    Index("topic_speakers_person_idx", "person_id"),
)

# --- reference knowledge (corpus_0048): what datasets state, release by release ---------------

#: A registered kind's or link type's name (``knowledge_types.NAME_PATTERN``, copied: that module
#: is the registry, this one the tables; a unit test holds the two equal).
_TYPE_NAME = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)?$"

# One row per data product. ``show`` says what a read may display of it, ``to_verify`` until an
# operator sets it; ``dataset_show_changes`` keeps every change.
datasets = Table(
    "datasets",
    corpus_metadata,
    _surrogate("dataset_pk"),
    Column("provider", Text, nullable=False),
    Column("dataset_id", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("doi", Text, nullable=True),
    Column("landing_url", Text, nullable=True),
    Column("licence", Text, nullable=True),
    Column("licence_url", Text, nullable=True),
    Column("credit_text", Text, nullable=True),
    Column("show", Text, nullable=False, server_default=text("'to_verify'")),
    Column("show_basis", Text, nullable=True),
    _created_at(),
    UniqueConstraint("provider", "dataset_id", name="datasets_provider_dataset_id_key"),
    CheckConstraint(
        "show IN ('yes', 'conditional', 'no', 'to_verify')", name="datasets_show_check"
    ),
    CheckConstraint(
        "show NOT IN ('yes', 'conditional') OR coalesce(credit_text, '') <> ''",
        name="datasets_credit_check",
    ),
    CheckConstraint("provider <> '' AND dataset_id <> ''", name="datasets_named_check"),
)

# Who set a dataset's display fields, one row per write. The ``datasets_log_show`` trigger writes
# it, taking who from the setting ``podcast.changed_by``, and another refuses any other write. No
# foreign key: the log outlives its dataset.
dataset_show_changes = Table(
    "dataset_show_changes",
    corpus_metadata,
    _surrogate("change_id"),
    Column("provider", Text, nullable=False),
    Column("dataset_id", Text, nullable=False),
    Column("before", JSONB, nullable=True),
    Column("after", JSONB, nullable=True),
    Column("changed_by", Text, nullable=False),
    Column("changed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("changed_by <> ''", name="dataset_show_changes_by_check"),
    CheckConstraint(
        "before IS NOT NULL OR after IS NOT NULL", name="dataset_show_changes_said_check"
    ),
    Index("dataset_show_changes_dataset_idx", "provider", "dataset_id"),
)

# One published state of a dataset, as loaded; ``ordinal`` counts them from 1.
dataset_releases = Table(
    "dataset_releases",
    corpus_metadata,
    Column("dataset_pk", BigInteger, nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("version", Text, nullable=False),
    Column("released_at", DateTime(timezone=True), nullable=True),
    Column("retrieved_at", DateTime(timezone=True), nullable=False),
    Column("source_url", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("size_bytes", BigInteger, nullable=False),
    Column("state", Text, nullable=False),
    # Which mapping read the file and under which ontology: a change of either is not a change by
    # the publisher.
    Column("mapping_version", Text, nullable=False, server_default=text("''")),
    Column("ontology_version", Text, nullable=False, server_default=text("''")),
    Column("counts", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    PrimaryKeyConstraint("dataset_pk", "ordinal", name="dataset_releases_pkey"),
    ForeignKeyConstraint(
        ["dataset_pk"], ["datasets.dataset_pk"], name="dataset_releases_fkey", ondelete="RESTRICT"
    ),
    CheckConstraint("ordinal >= 1", name="dataset_releases_ordinal_check"),
    CheckConstraint(
        "version <> '' AND sha256 ~ '^[0-9a-f]{64}$' AND size_bytes >= 0",
        name="dataset_releases_fetched_check",
    ),
    CheckConstraint("state IN ('current', 'superseded')", name="dataset_releases_state_check"),
    Index(
        "dataset_releases_current_idx",
        "dataset_pk",
        unique=True,
        postgresql_where=text("state = 'current'"),
    ),
)


def _of_releases(table: str) -> tuple[Any, ...]:
    """The keys and the check of a dataset's statement, which holds from the release that first
    made it (``first_ordinal``) to the first that no longer does (``until_ordinal``)."""
    release = ["dataset_releases.dataset_pk", "dataset_releases.ordinal"]
    return (
        ForeignKeyConstraint(
            ["dataset_pk", "first_ordinal"],
            release,
            name=f"{table}_first_fkey",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["dataset_pk", "until_ordinal"],
            release,
            name=f"{table}_until_fkey",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "until_ordinal IS NULL OR until_ordinal > first_ordinal", name=f"{table}_range_check"
        ),
        Index(f"{table}_first_idx", "dataset_pk", "first_ordinal"),
        Index(f"{table}_until_idx", "dataset_pk", "until_ordinal"),
    )


# What a dataset says of a thing. ``retired``: the publisher keeps it and says not to use it.
dataset_entities = Table(
    "dataset_entities",
    corpus_metadata,
    Column("dataset_pk", BigInteger, nullable=False),
    Column("external_key", Text, nullable=False),
    Column("first_ordinal", Integer, nullable=False),
    Column("until_ordinal", Integer, nullable=True),
    Column("entity_id", BigInteger, nullable=False),
    Column("entity_type", Text, nullable=False),
    Column("label", Text, nullable=False),
    Column("retired", Boolean, nullable=False, server_default=false()),
    Column("props", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    PrimaryKeyConstraint(
        "dataset_pk", "external_key", "first_ordinal", name="dataset_entities_pkey"
    ),
    *_of_releases("dataset_entities"),
    ForeignKeyConstraint(
        ["entity_id"],
        ["entities.entity_id"],
        name="dataset_entities_entity_fkey",
        ondelete="RESTRICT",
    ),
    CheckConstraint(f"entity_type ~ '{_TYPE_NAME}'", name="dataset_entities_entity_type_check"),
    CheckConstraint(
        "octet_length(external_key) BETWEEN 1 AND 1024", name="dataset_entities_key_check"
    ),
    Index(
        "dataset_entities_current_idx",
        "dataset_pk",
        "external_key",
        unique=True,
        postgresql_where=text("until_ordinal IS NULL"),
    ),
    Index("dataset_entities_entity_idx", "entity_id"),
    postgresql_with=_EDGE_STORAGE,
)

# The public numbers a dataset gives a thing (a technique's, a weakness's). Not in
# ``entity_identifiers``: the identity build reads every row there that no build wrote.
dataset_identifiers = Table(
    "dataset_identifiers",
    corpus_metadata,
    Column("dataset_pk", BigInteger, nullable=False),
    Column("scheme", Text, nullable=False),
    Column("value", Text, nullable=False),
    Column("first_ordinal", Integer, nullable=False),
    Column("until_ordinal", Integer, nullable=True),
    Column("entity_id", BigInteger, nullable=False),
    PrimaryKeyConstraint(
        "dataset_pk", "scheme", "value", "first_ordinal", name="dataset_identifiers_pkey"
    ),
    *_of_releases("dataset_identifiers"),
    ForeignKeyConstraint(
        ["entity_id"],
        ["entities.entity_id"],
        name="dataset_identifiers_entity_fkey",
        ondelete="RESTRICT",
    ),
    CheckConstraint(
        "octet_length(scheme) BETWEEN 1 AND 128 AND octet_length(value) BETWEEN 1 AND 1024",
        name="dataset_identifiers_bytes_check",
    ),
    Index(
        "dataset_identifiers_current_idx",
        "scheme",
        "value",
        "dataset_pk",
        unique=True,
        postgresql_where=text("until_ordinal IS NULL"),
    ),
    Index("dataset_identifiers_entity_idx", "entity_id"),
    postgresql_with=_EDGE_STORAGE,
)

# One row per link between two things, whoever states it. Its statements say where it comes from.
claims = Table(
    "claims",
    corpus_metadata,
    _surrogate("claim_id"),
    Column("from_id", BigInteger, nullable=False),
    Column("type", Text, nullable=False),
    Column("to_id", BigInteger, nullable=False),
    UniqueConstraint("from_id", "type", "to_id", name="claims_from_type_to_key"),
    ForeignKeyConstraint(
        ["from_id"], ["entities.entity_id"], name="claims_from_fkey", ondelete="RESTRICT"
    ),
    ForeignKeyConstraint(
        ["to_id"], ["entities.entity_id"], name="claims_to_fkey", ondelete="RESTRICT"
    ),
    CheckConstraint("from_id <> to_id", name="claims_distinct_check"),
    CheckConstraint(f"type ~ '{_TYPE_NAME}'", name="claims_type_check"),
    Index("claims_to_type_idx", "to_id", "type"),
    postgresql_with=_EDGE_STORAGE,
)

# A dataset's statement of a link. ``valid_from`` and ``valid_until`` are when it was true in the
# world, set only when the dataset says so; the releases are when the dataset said it.
assertions = Table(
    "assertions",
    corpus_metadata,
    Column("dataset_pk", BigInteger, nullable=False),
    Column("external_key", Text, nullable=False),
    Column("first_ordinal", Integer, nullable=False),
    Column("until_ordinal", Integer, nullable=True),
    Column("claim_id", BigInteger, nullable=False),
    Column("valid_from", Date, nullable=True),
    Column("valid_until", Date, nullable=True),
    Column("props", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    PrimaryKeyConstraint("dataset_pk", "external_key", "first_ordinal", name="assertions_pkey"),
    *_of_releases("assertions"),
    ForeignKeyConstraint(
        ["claim_id"], ["claims.claim_id"], name="assertions_claim_fkey", ondelete="RESTRICT"
    ),
    CheckConstraint(
        "valid_from IS NULL OR valid_until IS NULL OR valid_from <= valid_until",
        name="assertions_valid_check",
    ),
    CheckConstraint("octet_length(external_key) BETWEEN 1 AND 4096", name="assertions_key_check"),
    Index(
        "assertions_current_idx",
        "dataset_pk",
        "external_key",
        unique=True,
        postgresql_where=text("until_ordinal IS NULL"),
    ),
    Index("assertions_claim_idx", "claim_id"),
    postgresql_with=_EDGE_STORAGE,
)

# Which entities of different datasets are one: the joining rules' outcome, replaced as a
# whole each time they run. Written ids and no foreign key: an entity undone and loaded again
# keeps its id.
entity_same = Table(
    "entity_same",
    corpus_metadata,
    Column("natural_id", Text, primary_key=True),
    Column("shown", Text, nullable=False),
    Column("reasons", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("rules", Text, nullable=False),
    Column("computed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Index("entity_same_shown_idx", "shown"),
)

# The list of sources the platform keeps: where each dataset is fetched from, which reader reads
# it, on what ground it may assert, what its publisher allows. What the platform reads; filled from
# the shipped list and a deployment's own file, and changed by a person. A key is never here: a
# header names it as ``${VARIABLE}``.
knowledge_sources = Table(
    "knowledge_sources",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    # The order they are read in: one whose relationships lead to another's entities is after it.
    Column("position", Integer, nullable=False),
    Column("came_from", Text, nullable=False),
    # A person changed it: a fill leaves it as it is.
    Column("own", Boolean, nullable=False, server_default=text("false")),
    Column("enabled", Boolean, nullable=False, server_default=text("true")),
    Column("enabled_by", Text, nullable=False, server_default=text("'seed'")),
    Column("reader", Text, nullable=False),
    Column("url", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("credit", Text, nullable=False),
    Column("licence", Text, nullable=False),
    Column("licence_url", Text, nullable=False, server_default=text("''")),
    Column("landing_url", Text, nullable=False, server_default=text("''")),
    Column("provider", Text, nullable=False),
    Column("dataset_id", Text, nullable=False, server_default=text("''")),
    # ``dataset_id``, or the name where it is empty: the dataset the source stands for.
    Column("dataset", Text, nullable=False),
    Column("authority", Text, nullable=False, server_default=text("''")),
    Column("asserts", JSONB(none_as_null=True), nullable=True),
    Column("covers", Text, nullable=False, server_default=text("''")),
    Column("lacks", Text, nullable=False, server_default=text("''")),
    Column("about", Text, nullable=False, server_default=text("''")),
    Column("refresh", Boolean, nullable=False, server_default=text("true")),
    Column("keeps", Boolean, nullable=False, server_default=text("false")),
    Column("keep_days", Integer, nullable=True),
    Column("matters_days", Integer, nullable=True),
    Column("show", Boolean, nullable=False, server_default=text("false")),
    Column("headers", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("terms", JSONB(none_as_null=True), nullable=True),
    # Of the seed's entry it was filled from, so that a changed entry is told from an unchanged one.
    Column("seed_sha", Text, nullable=False, server_default=text("''")),
    Column("changed_by", Text, nullable=False),
    Column("changed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # Two enabled sources never stand for one dataset. A disabled one holds no claim to its own.
    Index(
        "knowledge_sources_dataset_key",
        "provider",
        "dataset",
        unique=True,
        postgresql_where=text("enabled"),
    ),
    CheckConstraint(
        "came_from IN ('shipped', 'file', 'person')", name="knowledge_sources_came_from_check"
    ),
    CheckConstraint(
        "enabled_by IN ('seed', 'file', 'person')", name="knowledge_sources_enabled_by_check"
    ),
    CheckConstraint(
        "authority IN ('', 'curator', 'self_report', 'own_records', 'attestation')",
        name="knowledge_sources_authority_check",
    ),
    CheckConstraint("keep_days IS NULL OR keeps", name="knowledge_sources_keep_check"),
    CheckConstraint("changed_by <> ''", name="knowledge_sources_by_check"),
)

# Every change to the list: who added, changed, enabled, disabled or removed a source, and when.
knowledge_source_changes = Table(
    "knowledge_source_changes",
    corpus_metadata,
    _surrogate("change_id"),
    Column("name", Text, nullable=False),
    Column("what", Text, nullable=False),
    Column("before", JSONB(none_as_null=True), nullable=True),
    Column("after", JSONB(none_as_null=True), nullable=True),
    Column("changed_by", Text, nullable=False),
    Column("changed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(
        "what IN ('added', 'changed', 'enabled', 'disabled', 'removed')",
        name="knowledge_source_changes_what_check",
    ),
    CheckConstraint("changed_by <> ''", name="knowledge_source_changes_by_check"),
    Index("knowledge_source_changes_name_idx", "name"),
)

# The settings of reference knowledge a person may change, each with its value and who set it.
# Which settings there are, their kind and bounds, the code declares; the value is read here.
knowledge_settings = Table(
    "knowledge_settings",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("value", JSONB, nullable=False),
    Column("about", Text, nullable=False, server_default=text("''")),
    Column("set_by", Text, nullable=False),
    Column("set_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("set_by <> ''", name="knowledge_settings_by_check"),
)

# Reference lists that code reads by name: the countries and their names, the outlines of
# countries, the answers a vertical is expected to give. One row per list, its content whole.
knowledge_reference = Table(
    "knowledge_reference",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("version", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("document", JSONB, nullable=False),
    Column("loaded_by", Text, nullable=False),
    Column("loaded_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# Every version of a reference list that was loaded, whole.
knowledge_reference_versions = Table(
    "knowledge_reference_versions",
    corpus_metadata,
    Column("name", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("document", JSONB, nullable=False),
    Column("loaded_by", Text, nullable=False),
    Column("loaded_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("name", "version", "sha256", name="knowledge_reference_versions_pkey"),
)

# How each source's own words are read in the ontology's terms: one mapping per reader, as data.
# What the platform reads; seeded from each module's ``mappings.yaml`` and loaded by a person.
knowledge_mappings = Table(
    "knowledge_mappings",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("version", Text, nullable=False),
    Column("about", Text, nullable=False, server_default=text("''")),
    Column("sha256", Text, nullable=False),
    Column("loaded_by", Text, nullable=False),
    Column("loaded_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# One term of a mapping: a word of the source and what it is in the ontology's terms, or a type
# the reader may state.
knowledge_mapping_terms = Table(
    "knowledge_mapping_terms",
    corpus_metadata,
    Column("mapping", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("term", Text, nullable=False),
    Column("maps_to", Text, nullable=False),
    Column("position", Integer, nullable=False),
    PrimaryKeyConstraint("mapping", "kind", "term", name="knowledge_mapping_terms_pkey"),
    ForeignKeyConstraint(
        ["mapping"],
        ["knowledge_mappings.name"],
        name="knowledge_mapping_terms_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint(
        "kind IN ('entity_type', 'relationship_type', 'reference', 'identifier_scheme', 'word', "
        "'states_entity_type', 'states_relationship_type', 'other_relationship')",
        name="knowledge_mapping_terms_kind_check",
    ),
)

# Every version of a mapping that was loaded, whole: a release names the version it was read with.
knowledge_mapping_versions = Table(
    "knowledge_mapping_versions",
    corpus_metadata,
    Column("mapping", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("document", JSONB, nullable=False),
    Column("loaded_by", Text, nullable=False),
    Column("loaded_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("mapping", "version", "sha256", name="knowledge_mapping_versions_pkey"),
)

# The ontology: modules of types, as data. What the platform reads; seeded from the files of
# ``podcast_scraper.ontology`` and loaded by a person for a module of their own.
ontology_modules = Table(
    "ontology_modules",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("version", Text, nullable=False),
    Column("title", Text, nullable=False, server_default=text("''")),
    Column("about", Text, nullable=False, server_default=text("''")),
    Column("sha256", Text, nullable=False),
    Column("loaded_by", Text, nullable=False),
    Column("loaded_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# Every version of a module that was loaded, whole: what a release was read under can be looked up.
ontology_versions = Table(
    "ontology_versions",
    corpus_metadata,
    Column("module", Text, nullable=False),
    Column("version", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Column("document", JSONB, nullable=False),
    Column("loaded_by", Text, nullable=False),
    Column("loaded_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("module", "version", "sha256", name="ontology_versions_pkey"),
)

ontology_core_types = Table(
    "ontology_core_types",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    # Where the module's text lists it: the order a person wrote and reads it in.
    Column("position", Integer, nullable=False),
    Column("definition", Text, nullable=False),
    Column("harmful", Boolean, nullable=False, server_default=text("false")),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_core_types_fkey", ondelete="CASCADE"
    ),
    Index("ontology_core_types_module_idx", "module"),
)

ontology_core_relationships = Table(
    "ontology_core_relationships",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    # Where the module's text lists it: the order a person wrote and reads it in.
    Column("position", Integer, nullable=False),
    Column("from_types", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("to_types", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("same_core_type", Boolean, nullable=False, server_default=text("false")),
    Column("harm_at", Text, nullable=False, server_default=text("''")),
    ForeignKeyConstraint(
        ["module"],
        ["ontology_modules.name"],
        name="ontology_core_relationships_fkey",
        ondelete="CASCADE",
    ),
    CheckConstraint("harm_at IN ('', 'from', 'to')", name="ontology_core_relationships_harm_check"),
    Index("ontology_core_relationships_module_idx", "module"),
)

ontology_entity_types = Table(
    "ontology_entity_types",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    # Where the module's text lists it: the order a person wrote and reads it in.
    Column("position", Integer, nullable=False),
    Column("core", Text, nullable=False),
    Column("label", Text, nullable=False),
    Column("plural", Text, nullable=False),
    Column("definition", Text, nullable=False),
    Column("is_not", Text, nullable=False),
    Column("same_when", Text, nullable=False),
    Column("is_kind", Boolean, nullable=False, server_default=text("false")),
    Column("document", Boolean, nullable=False, server_default=text("false")),
    Column("whole_name", Boolean, nullable=False, server_default=text("false")),
    Column("joins_by_name", Boolean, nullable=False, server_default=text("false")),
    Column("family", Text, nullable=False, server_default=text("''")),
    Column("apart_where", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("same_by_reading", Text, nullable=False, server_default=text("''")),
    Column("origins", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("examples", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("counter_examples", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("note", Text, nullable=False, server_default=text("''")),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_entity_types_fkey", ondelete="CASCADE"
    ),
    ForeignKeyConstraint(
        ["core"],
        ["ontology_core_types.name"],
        name="ontology_entity_types_core_fkey",
        deferrable=True,
        initially="DEFERRED",
    ),
    CheckConstraint(f"name ~ '{_TYPE_NAME}'", name="ontology_entity_types_name_check"),
    Index("ontology_entity_types_module_idx", "module"),
    Index("ontology_entity_types_core_idx", "core"),
)

ontology_relationship_types = Table(
    "ontology_relationship_types",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    # Where the module's text lists it: the order a person wrote and reads it in.
    Column("position", Integer, nullable=False),
    Column("core", Text, nullable=True),
    Column("inverse", Boolean, nullable=False, server_default=text("false")),
    Column("label", Text, nullable=False),
    Column("inverse_label", Text, nullable=False),
    Column("edge_class", Text, nullable=False),
    Column("definition", Text, nullable=False),
    Column("is_not", Text, nullable=False),
    Column("from_types", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("to_types", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("origins", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("note", Text, nullable=False, server_default=text("''")),
    ForeignKeyConstraint(
        ["module"],
        ["ontology_modules.name"],
        name="ontology_relationship_types_fkey",
        ondelete="CASCADE",
    ),
    ForeignKeyConstraint(
        ["core"],
        ["ontology_core_relationships.name"],
        name="ontology_relationship_types_core_fkey",
        deferrable=True,
        initially="DEFERRED",
    ),
    CheckConstraint(f"name ~ '{_TYPE_NAME}'", name="ontology_relationship_types_name_check"),
    Index("ontology_relationship_types_module_idx", "module"),
    Index("ontology_relationship_types_core_idx", "core"),
)

# The kinds of source that content comes from, each brought by the module whose content type
# names it: a podcast, a news outlet, a publisher of analyses.
ontology_source_kinds = Table(
    "ontology_source_kinds",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    Column("position", Integer, nullable=False),
    Column("label", Text, nullable=False),
    Column("definition", Text, nullable=False),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_source_kinds_fkey", ondelete="CASCADE"
    ),
    Index("ontology_source_kinds_module_idx", "module"),
)

# The properties a module declares for its types: what a source may say of an entity or of a
# relationship, with the words and the kind of value a surface shows it by. ``type`` is empty for
# a property of the core, which any type may carry.
ontology_properties = Table(
    "ontology_properties",
    corpus_metadata,
    Column("type", Text, primary_key=True),
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    Column("position", Integer, nullable=False),
    Column("label", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("definition", Text, nullable=False, server_default=""),
    Column("used_for", Text, nullable=False, server_default=""),
    Column("role", Text, nullable=False, server_default=""),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_properties_fkey", ondelete="CASCADE"
    ),
    Index("ontology_properties_module_idx", "module"),
)

# How the entities of a type are drawn, as its module declares it: a colour, a shape, a size and
# an icon, whose file is held here in base64. With ``id_prefix`` it is the look of the entities
# whose id begins so, for a source that has types of its own with an icon each.
ontology_looks = Table(
    "ontology_looks",
    corpus_metadata,
    Column("type", Text, primary_key=True),
    Column("id_prefix", Text, primary_key=True, server_default=""),
    Column("module", Text, nullable=False),
    Column("position", Integer, nullable=False),
    Column("colour", Text, nullable=False, server_default=""),
    Column("border", Text, nullable=False, server_default=""),
    Column("shape", Text, nullable=False, server_default=""),
    Column("size", Integer, nullable=False, server_default="0"),
    Column("icon", Text, nullable=False, server_default=""),
    Column("icon_form", Text, nullable=False, server_default=""),
    Column("icon_disc", Text, nullable=False, server_default=""),
    Column("icon_media", Text, nullable=False, server_default=""),
    Column("icon_data", Text, nullable=False, server_default=""),
    Column("icon_sha", Text, nullable=False, server_default=""),
    Column("icon_credit", Text, nullable=False, server_default=""),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_looks_fkey", ondelete="CASCADE"
    ),
    Index("ontology_looks_module_idx", "module"),
)

# The rules of inference a module declares: what each derives, in which words, and its levels with
# the core relationship each follows. The code that works a rule out reads these.
ontology_rules = Table(
    "ontology_rules",
    corpus_metadata,
    Column("name", Text, primary_key=True),
    Column("module", Text, nullable=False),
    Column("position", Integer, nullable=False),
    Column("definition", Text, nullable=False),
    Column("says", Text, nullable=False, server_default=text("''")),
    Column("steps", Integer, nullable=False, server_default=text("1")),
    Column("levels", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_rules_fkey", ondelete="CASCADE"
    ),
    CheckConstraint("steps >= 1", name="ontology_rules_steps_check"),
    Index("ontology_rules_module_idx", "module"),
)

# The questions a module must answer from what its sources state, each proven by a test or open.
ontology_questions = Table(
    "ontology_questions",
    corpus_metadata,
    Column("module", Text, nullable=False),
    Column("number", Integer, nullable=False),
    Column("question", Text, nullable=False),
    Column("closed", Boolean, nullable=False),
    Column("test", Text, nullable=False, server_default=text("''")),
    Column("gap", Text, nullable=False, server_default=text("''")),
    PrimaryKeyConstraint("module", "number", name="ontology_questions_pkey"),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_questions_fkey", ondelete="CASCADE"
    ),
)

# The pairs of entities a module knows to be one or two, by their ids: what reading the
# catalogues settled once. The joining rules read them.
ontology_known_pairs = Table(
    "ontology_known_pairs",
    corpus_metadata,
    Column("a", Text, primary_key=True),
    Column("b", Text, primary_key=True),
    Column("module", Text, nullable=False),
    Column("position", Integer, nullable=False),
    Column("kind", Text, nullable=False),
    Column("why", Text, nullable=False),
    CheckConstraint("kind IN ('same', 'apart')", name="ontology_known_pairs_kind_check"),
    ForeignKeyConstraint(
        ["module"], ["ontology_modules.name"], name="ontology_known_pairs_fkey", ondelete="CASCADE"
    ),
    Index("ontology_known_pairs_module_idx", "module"),
)

# What a checker answered when it was asked whether two proposed entities are one: the answer,
# its reason, which checker and which question, and a hash of what it read, so that a pair is
# asked again only when something it read has changed. Written ids and no foreign key, as the
# joins are. A person's decision stands above it.
entity_same_checks = Table(
    "entity_same_checks",
    corpus_metadata,
    Column("a", Text, primary_key=True),
    Column("b", Text, primary_key=True),
    Column("answer", Text, nullable=False),
    Column("reason", Text, nullable=False, server_default=text("''")),
    Column("checker", Text, nullable=False),
    Column("question", Text, nullable=False),
    Column("read_hash", Text, nullable=False),
    # Why the rules proposed the pair: put to the checker again in the same words.
    Column("why", Text, nullable=False, server_default=text("''")),
    Column("asked_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(
        "answer IN ('same', 'apart', 'cannot_tell')", name="entity_same_checks_answer_check"
    ),
    CheckConstraint('a COLLATE "C" < b COLLATE "C"', name="entity_same_checks_order_check"),
)

# A person's word that two entities are the same or are to be kept apart, which the rules read.
entity_same_decisions = Table(
    "entity_same_decisions",
    corpus_metadata,
    Column("decision_id", BigInteger, Identity(always=True), primary_key=True),
    Column("a", Text, nullable=False),
    Column("b", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("reviewer", Text, nullable=False),
    Column("reason", Text, nullable=True),
    Column("decided_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("withdrawn_at", DateTime(timezone=True), nullable=True),
    Column("withdrawn_by", Text, nullable=True),
    CheckConstraint("kind IN ('same', 'apart')", name="entity_same_decisions_kind_check"),
    CheckConstraint(
        'a COLLATE "C" < b COLLATE "C" AND reviewer <> \'\'',
        name="entity_same_decisions_said_check",
    ),
    Index(
        "entity_same_decisions_standing_idx",
        "a",
        "b",
        unique=True,
        postgresql_where=text("withdrawn_at IS NULL"),
    ),
)
