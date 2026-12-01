"""corpus: the model converges: a fact is stored once, and a rule is held by the database

Revision ID: corpus_0027_model_converges
Revises: corpus_0026_enrichment_runs
"""

import json

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "corpus_0027_model_converges"
down_revision = "corpus_0026_enrichment_runs"
branch_labels = None
depends_on = None

_ENTITY_TYPES = "'person', 'org', 'topic', 'object'"
_SCOPES = {"person": "person", "org": "organisation", "topic": "topic", "object": "object"}
_ENTITY_TYPE_SCOPES = (
    "('person', 'person'), ('org', 'organisation'), ('topic', 'topic'), ('object', 'object')"
)
_SERVED_RULE = "served = CASE WHEN NOT unusable AND NOT withheld AND text_kept THEN 1 ELSE 0 END"
#: ``type_attrs`` keys that repeated another key of the same item, and the key they repeated.
_TWINS = (
    ("episode_description", "description"),
    ("episode_image_url", "image_url"),
    ("episode_licence_json", "licence"),
)


def _sql(statement: str, **params: object) -> sa.engine.CursorResult:  # type: ignore[type-arg]
    """Run ``statement`` and return its result; offline (``db upgrade --sql``) it is emitted, and
    there is no result."""
    if context.is_offline_mode():
        op.execute(sa.text(statement).bindparams(**params))
        return None  # type: ignore[return-value]
    return op.get_bind().execute(sa.text(statement), params)


def _backfill_entity_flags(schema: str) -> tuple[int, int]:
    """``placeholder`` and ``filler`` from the one predicate each, in Python: a predicate over an
    id and a label is not expressible in SQL without a second copy of its patterns."""
    from podcast_scraper.graph_id_utils import is_unresolved_speaker_placeholder
    from podcast_scraper.kg.filters import is_filler_topic

    placeholders: list[int] = []
    fillers: list[int] = []
    rows = _sql(
        f"SELECT entity_id, natural_id, type, label FROM {schema}.entities "  # nosec B608
        "WHERE type IN ('person', 'topic')"
    )
    for entity_id, natural_id, kind, label in rows:
        if kind == "person" and is_unresolved_speaker_placeholder(natural_id, label):
            placeholders.append(entity_id)
        elif kind == "topic" and is_filler_topic(label, natural_id):
            fillers.append(entity_id)
    for column, ids in (("placeholder", placeholders), ("filler", fillers)):
        for start in range(0, len(ids), 10_000):
            _sql(
                f"UPDATE {schema}.entities SET {column} = true "  # nosec B608
                "WHERE entity_id = ANY(:ids)",
                ids=ids[start : start + 10_000],
            )
    return len(placeholders), len(fillers)


def _backfill_text_kept(schema: str) -> int:
    """``text_kept`` from ``news_items._text_kept`` over the stored text status and class, one
    evaluation per distinct pair; true for every other type."""
    from podcast_scraper.news_items import _text_kept

    changed = 0
    pairs = _sql(
        "SELECT DISTINCT type_attrs->>'text_status', type_attrs->>'item_class' "  # nosec B608
        f"FROM {schema}.content_items WHERE content_type = 'news_article'"
    ).all()
    for status, item_class in pairs:
        own = {
            key: value
            for key, value in (("text_status", status), ("item_class", item_class))
            if value
        }
        if _text_kept({"news_article": own}):
            continue
        changed += _sql(
            f"UPDATE {schema}.content_items SET text_kept = false "  # nosec B608
            "WHERE content_type = 'news_article' "
            "AND type_attrs->>'text_status' IS NOT DISTINCT FROM :status "
            "AND type_attrs->>'item_class' IS NOT DISTINCT FROM :item_class",
            status=status or None,
            item_class=item_class or None,
        ).rowcount
    return changed


def _assert_served_rule(schema: str) -> None:
    violating = (
        _sql(
            f"SELECT natural_id FROM {schema}.content_items "  # nosec B608
            f"WHERE NOT ({_SERVED_RULE}) ORDER BY natural_id LIMIT 5"
        )
        .scalars()
        .all()
    )
    if violating:
        raise RuntimeError(
            "corpus_0027: rows still violate 'served iff not unusable, not withheld and text "
            f"kept', so the CHECK is not added; first: {', '.join(violating)}"
        )


def _spelled(schema: str) -> int:
    return int(
        _sql(
            f"SELECT count(*) FROM {schema}.item_nodes "  # nosec B608
            "WHERE props ?| ARRAY['name', 'label']"
        ).scalar_one()
    )


def _assert_node_props(schema: str, spelled: int) -> None:
    """No node keeps ``role`` or ``slug``, no ``name`` repeats its ``label``, and no node lost its
    last spelling (the nodes with a ``name`` or a ``label`` are the same count as before)."""
    left = _sql(
        f"SELECT count(*) FILTER (WHERE props ?| ARRAY['role', 'slug']), "  # nosec B608
        "count(*) FILTER (WHERE props ? 'name' AND props ? 'label' "
        "AND props->>'name' = props->>'label') "
        f"FROM {schema}.item_nodes"
    ).one()
    if any(left) or _spelled(schema) != spelled:
        raise RuntimeError(
            f"corpus_0027: item_nodes still has {left[0]} nodes with a role or slug and "
            f"{left[1]} whose name repeats their label, or lost a spelling "
            f"({_spelled(schema)} of {spelled} left)"
        )


def upgrade() -> None:
    """Store each fact once, and let the database hold the rules that only code held.

    ``entities.placeholder`` and ``filler``: a person that is an unresolved diarization voice
    (``graph_id_utils.is_unresolved_speaker_placeholder``) and a topic that is conversational
    boilerplate (``kg.filters.is_filler_topic``), each set at insert by ``entity_row`` and
    backfilled here from the same predicates. ``entities.scope`` (the type decides it) and
    ``entities.flags`` (nothing wrote or read it) go; ``(type, scope)``'s CHECK becomes the
    type's.

    ``content_items.text_kept`` is the third reason an item is not served, beside ``unusable`` and
    ``withheld`` (``news_items._text_kept``: a video page never, a teaser only with a kept class;
    true for every other type), and ``served`` is held to them by a CHECK: served is 1 exactly when
    the item is not unusable, not withheld and its text is kept (value 2 was written nowhere). The
    column is backfilled from the stored ``text_status`` and ``item_class`` and the rule is asserted
    over every row before the constraint is added; one row that still violates fails the migration.
    ``served`` defaults to 1, the rule's value for an item with no reason.

    ``entity_item_counts.umbrella``: one boolean per canonical topic, set by the projections build
    through ``projections.umbrella_rule`` (0.9 of the shown KG items, floor 20); the published
    build's rows are set here by the same rule.

    ``assets.attrs``: the licence and attribution sidecar body of an image, which the assets
    importer stores beside the file's row (nullable-free, ``{}`` for an asset with none).

    Dropped, each a copy of a fact another row holds (the readers are switched in the same
    change): ``item_cards`` (the item and its source hold every column; ``has_*`` are the item's;
    ``artwork_asset_id`` moves to ``content_items``; ``lede``, the capped ``summary_bullets`` and
    ``top_topics`` are pure functions of the item's stored summary, read by nothing);
    the ``type_attrs`` twins ``episode_description``, ``episode_image_url`` and
    ``episode_licence_json`` (``description``, ``image_url`` and ``licence`` hold them, filled from
    the twin where a row had only the twin) and the item-level ``feed_image_local_relpath`` (the
    item's ``source_attrs`` holds it: 3,588 of 3,588 drill items);
    ``item_nodes.props`` ``role`` (``person_roles``), ``slug`` (the written id's tail) and ``name``
    where it repeats ``label`` (the node's ``label`` is the item's own spelling, which differs from
    the entity's on 1,049 drill nodes, so it stays; so does a ``name`` that differs from it, 25
    nodes, or that has no ``label`` beside it); the insight clusters' ``detail`` keys
    ``canonical_insight`` (the group's ``label``) and ``episode_count`` (a count over its members);
    and the mirrored half of ``topic_similarity``'s ``entity_pairs`` (the pair is stored once, a
    before b, as the other enrichers' are).

    Offline (``db upgrade --sql``) only the DDL and the set-based updates are emitted: the Python
    backfills (the entity flags, ``text_kept``) and the assertions need a live run.

    Not dropped: ``identity_clusters.member_count`` and ``canonical_id``, ``insights.surfaceable``
    and ``insight_mentions.confidence`` (Common's writers still write them, and its identity code
    reads the first two), ``clusters.detail`` ``member_items`` (the news lists have no other
    source).
    """
    schema = context.config.attributes["plane"]

    for column in ("placeholder", "filler"):
        op.add_column(
            "entities",
            sa.Column(column, sa.Boolean(), nullable=False, server_default=sa.text("false")),
            schema=schema,
        )
    if not context.is_offline_mode():
        _backfill_entity_flags(schema)
    op.drop_constraint("entities_type_scope_check", "entities", schema=schema, type_="check")
    op.drop_column("entities", "scope", schema=schema)
    op.drop_column("entities", "flags", schema=schema)
    op.create_check_constraint(
        "entities_type_check", "entities", f"type IN ({_ENTITY_TYPES})", schema=schema
    )

    op.add_column(
        "content_items",
        sa.Column("text_kept", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        schema=schema,
    )
    if not context.is_offline_mode():
        _backfill_text_kept(schema)
        _assert_served_rule(schema)
    op.drop_constraint("content_items_served_check", "content_items", schema=schema, type_="check")
    op.create_check_constraint(
        "content_items_served_check", "content_items", _SERVED_RULE, schema=schema
    )
    op.alter_column("content_items", "served", server_default=sa.text("1"), schema=schema)

    op.add_column(
        "entity_item_counts",
        sa.Column("umbrella", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        schema=schema,
    )
    from podcast_scraper.db.projections import UMBRELLA_MIN_ITEMS, UMBRELLA_SHARE

    _sql(
        f"WITH kg AS (SELECT item_id FROM {schema}.content_items "  # nosec B608
        "WHERE served > 0 AND NOT withheld AND has_kg AND content_type = 'podcast_episode'), "
        "total AS (SELECT count(*) AS n FROM kg), "
        "umbrella AS (SELECT m.canonical_id "
        f"FROM {schema}.item_nodes n JOIN kg ON kg.item_id = n.item_id "
        f"JOIN {schema}.entities m ON m.entity_id = n.entity_id "
        "WHERE m.type = 'topic' AND (SELECT n FROM total) >= :floor "
        "GROUP BY m.canonical_id "
        "HAVING count(DISTINCT n.item_id) >= ceil(:share * (SELECT n FROM total))) "
        f"UPDATE {schema}.entity_item_counts c SET umbrella = true "
        f"FROM umbrella u, {schema}.projection_builds b "
        "WHERE b.state = 'published' AND c.build_id = b.build_id AND c.entity_id = u.canonical_id",
        floor=UMBRELLA_MIN_ITEMS,
        share=UMBRELLA_SHARE,
    )

    op.add_column(
        "assets",
        sa.Column(
            "attrs", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        schema=schema,
    )
    op.add_column(
        "content_items",
        sa.Column("artwork_asset_id", sa.BigInteger(), nullable=True),
        schema=schema,
    )
    op.create_foreign_key(
        "content_items_artwork_asset_id_fkey",
        "content_items",
        "assets",
        ["artwork_asset_id"],
        ["asset_id"],
        source_schema=schema,
        referent_schema=schema,
        ondelete="SET NULL",
    )
    op.create_index(
        "content_items_artwork_idx", "content_items", ["artwork_asset_id"], schema=schema
    )
    _sql(
        f"UPDATE {schema}.content_items i SET artwork_asset_id = c.artwork_asset_id "  # nosec B608
        f"FROM {schema}.item_cards c WHERE c.item_id = i.item_id AND c.artwork_asset_id IS NOT NULL"
    )
    op.drop_table("item_cards", schema=schema)

    _sql(
        f"UPDATE {schema}.content_items SET type_attrs = "  # nosec B608
        "jsonb_strip_nulls(jsonb_build_object("
        "'description', type_attrs->'episode_description', "
        "'image_url', type_attrs->'episode_image_url', "
        "'licence', (type_attrs->>'episode_licence_json')::jsonb)) || type_attrs "
        "- 'episode_description' - 'episode_image_url' - 'episode_licence_json' "
        "- 'feed_image_local_relpath' "
        "WHERE type_attrs ?| ARRAY['episode_description', 'episode_image_url', "
        "'episode_licence_json', 'feed_image_local_relpath']"
    )

    spelled = 0 if context.is_offline_mode() else _spelled(schema)
    _sql(
        f"UPDATE {schema}.item_nodes SET props = props - 'role' - 'slug' "  # nosec B608
        "WHERE props ?| ARRAY['role', 'slug']"
    )
    _sql(
        f"UPDATE {schema}.item_nodes SET props = props - 'name' "  # nosec B608
        "WHERE props ? 'label' AND props->>'name' = props->>'label'"
    )
    if not context.is_offline_mode():
        _assert_node_props(schema, spelled)
    _sql(
        f"UPDATE {schema}.clusters "  # nosec B608
        "SET detail = detail - 'canonical_insight' - 'episode_count' "
        "WHERE kind = 'insight' AND detail ?| ARRAY['canonical_insight', 'episode_count']"
    )
    _sql(
        f"DELETE FROM {schema}.entity_pairs p USING {schema}.entity_pairs q "  # nosec B608
        "WHERE p.enricher_id = 'topic_similarity' AND q.build_id = p.build_id "
        "AND q.a = p.b AND q.b = p.a AND p.a > p.b"
    )


def downgrade() -> None:
    """Restore the columns and the tables.

    Offline (``db upgrade --sql``) only the DDL and the set-based updates are emitted: the
    ``episode_licence_json`` rebuild needs a live run.

    Where the fact is derivable it is derived: ``entities.scope`` from the type; ``item_nodes``
    ``slug`` from the written id, ``role`` (``host`` or ``guest`` from ``person_roles``, else
    ``mentioned``, on every non-topic node that has a ``label``) and ``name`` from ``label``; the
    twin ``type_attrs`` keys from their keys, ``episode_licence_json`` as
    ``json.dumps(sort_keys=True)`` and the item-level ``feed_image_local_relpath`` from
    ``source_attrs``;
    ``item_cards`` for each served podcast episode from the item and its source, with ``lede``
    null and ``top_topics`` empty (they came from files); an insight cluster's
    ``canonical_insight`` from its ``label`` and ``episode_count`` as the count of distinct items of
    its members (the stored number differed from that count on 700 of 9,039 clusters).

    Not restored, because nothing keeps it: ``entities.flags`` is ``{}`` (nothing wrote it); a
    ``served`` value 2; the mirrored half of ``topic_similarity``'s pairs (a pair that was in only
    one topic's list would be invented, so none is); and a node's ``name`` where it had none beside
    a ``label``.
    """
    schema = context.config.attributes["plane"]

    _sql(
        f"UPDATE {schema}.clusters c SET detail = c.detail || jsonb_build_object("  # nosec B608
        "'canonical_insight', c.label, 'episode_count', ("
        "SELECT count(DISTINCT i.item_id) "
        f"FROM {schema}.cluster_members m JOIN {schema}.insights i ON i.insight_id = m.insight_id "
        "WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id)) "
        "WHERE c.kind = 'insight'"
    )
    _sql(
        f"UPDATE {schema}.item_nodes n SET props = n.props "  # nosec B608
        "|| CASE WHEN e.type = 'topic' THEN jsonb_build_object("
        "'slug', split_part(e.natural_id, ':', 2)) ELSE '{}'::jsonb END "
        "|| CASE WHEN e.type <> 'topic' AND n.props ? 'label' AND NOT n.props ? 'name' "
        "THEN jsonb_build_object('name', n.props->'label') ELSE '{}'::jsonb END "
        "|| CASE WHEN e.type <> 'topic' AND n.props ? 'label' THEN jsonb_build_object("
        "'role', COALESCE((SELECT r.role "
        f"FROM {schema}.person_roles r WHERE r.item_id = n.item_id AND r.person_id = n.entity_id "
        "AND r.role IN ('host', 'guest') AND e.type = 'person' "
        "ORDER BY r.role LIMIT 1), 'mentioned')) ELSE '{}'::jsonb END "
        f"FROM {schema}.entities e WHERE e.entity_id = n.entity_id"
    )

    for twin, key in _TWINS[:2]:
        _sql(
            f"UPDATE {schema}.content_items SET type_attrs = "  # nosec B608
            f"type_attrs || jsonb_build_object('{twin}', type_attrs->'{key}') "
            f"WHERE type_attrs ? '{key}'"
        )
    licences = (
        []
        if context.is_offline_mode()
        else _sql(
            f"SELECT item_id, type_attrs->'licence' FROM {schema}.content_items "  # nosec B608
            "WHERE jsonb_typeof(type_attrs->'licence') = 'object'"
        ).all()
    )
    for item_id, licence in licences:
        _sql(
            f"UPDATE {schema}.content_items SET type_attrs = type_attrs || "  # nosec B608
            "jsonb_build_object('episode_licence_json', CAST(:text AS text)) "
            "WHERE item_id = :item_id",
            text=json.dumps(licence, ensure_ascii=False, sort_keys=True),
            item_id=item_id,
        )
    _sql(
        f"UPDATE {schema}.content_items i SET type_attrs = i.type_attrs || "  # nosec B608
        "jsonb_build_object('feed_image_local_relpath', "
        "i.source_attrs->'type_attrs'->'feed_image_local_relpath') "
        "WHERE i.source_attrs->'type_attrs' ? 'feed_image_local_relpath' "
        "AND i.content_type = 'podcast_episode'"
    )

    op.create_table(
        "item_cards",
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("source_title", sa.Text(), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_s", sa.Integer(), nullable=True),
        sa.Column("artwork_asset_id", sa.BigInteger(), nullable=True),
        sa.Column("lede", sa.Text(), nullable=True),
        sa.Column(
            "summary_bullets",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "top_topics", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")
        ),
        *(
            sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.text("false"))
            for name in (
                "has_transcript",
                "has_gi",
                "has_kg",
                "has_moments",
                "withheld",
                "unusable",
            )
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint("item_id", name="item_cards_pkey"),
        sa.ForeignKeyConstraint(
            ["item_id"],
            [f"{schema}.content_items.item_id"],
            name="item_cards_item_id_fkey",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["artwork_asset_id"],
            [f"{schema}.assets.asset_id"],
            name="item_cards_artwork_asset_id_fkey",
            ondelete="SET NULL",
        ),
        schema=schema,
    )
    op.create_index("item_cards_artwork_idx", "item_cards", ["artwork_asset_id"], schema=schema)
    _sql(
        f"INSERT INTO {schema}.item_cards "  # nosec B608
        "(item_id, title, source_title, published_at, duration_s, artwork_asset_id, "
        "summary_bullets, has_transcript, has_gi, has_kg, has_moments, withheld, "
        "unusable) SELECT i.item_id, i.title, s.title, i.published_at, i.duration_s, "
        "i.artwork_asset_id, "
        "COALESCE(i.type_attrs->'summary_bullets', '[]'::jsonb), i.has_transcript, i.has_gi, "
        "i.has_kg, i.has_moments, i.withheld, i.unusable "
        f"FROM {schema}.content_items i JOIN {schema}.sources s ON s.source_id = i.source_id "
        "WHERE i.content_type = 'podcast_episode' AND NOT i.unusable"
    )

    op.drop_column("assets", "attrs", schema=schema)
    op.drop_index("content_items_artwork_idx", "content_items", schema=schema)
    op.drop_constraint(
        "content_items_artwork_asset_id_fkey", "content_items", schema=schema, type_="foreignkey"
    )
    op.drop_column("content_items", "artwork_asset_id", schema=schema)

    op.drop_column("entity_item_counts", "umbrella", schema=schema)

    op.drop_constraint("content_items_served_check", "content_items", schema=schema, type_="check")
    op.create_check_constraint(
        "content_items_served_check", "content_items", "served IN (0, 1, 2)", schema=schema
    )
    op.alter_column("content_items", "served", server_default=sa.text("0"), schema=schema)
    op.drop_column("content_items", "text_kept", schema=schema)

    op.drop_constraint("entities_type_check", "entities", schema=schema, type_="check")
    op.add_column("entities", sa.Column("scope", sa.Text(), nullable=True), schema=schema)
    op.add_column(
        "entities",
        sa.Column(
            "flags", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        schema=schema,
    )
    for kind, scope in _SCOPES.items():
        _sql(
            f"UPDATE {schema}.entities SET scope = :scope WHERE type = :kind",  # nosec B608
            scope=scope,
            kind=kind,
        )
    op.create_check_constraint(
        "entities_type_scope_check",
        "entities",
        f"(type, scope) IN ({_ENTITY_TYPE_SCOPES})",
        schema=schema,
    )
    op.drop_column("entities", "filler", schema=schema)
    op.drop_column("entities", "placeholder", schema=schema)
