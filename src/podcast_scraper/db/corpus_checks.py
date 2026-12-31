"""The corpus consistency checks behind ``podcast_scraper db check-corpus`` (CRFC-005 §3.2/§3.4).

One assertion per invariant, as data: a name, why it holds, and a query that returns the offending
rows as one text column, ``id``. A consistent corpus returns no row from any of them. The
``present_`` checks ask that something exists at all (``corpus_completeness``'s gate, as rows): each
returns one row naming the gap when nothing is found, so an empty corpus fails them. Adding a check
is adding one entry to :data:`CHECKS`. A rule only Python states (a predicate over a label, as
``entities.placeholder`` is) is a check with a function that returns the offending ids instead of a
query.

Ids inside JSON and arrays are natural ids and entity ids no foreign key covers; those are the
class migration 0061 dropped 34,889 rows over. ``run_checks`` runs every query on one snapshot and
never writes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import corpus_metadata, entities

#: Examples printed per failing check.
EXAMPLES = 5


@dataclass(frozen=True)
class Check:
    """One invariant: its name, why it holds, and the query for its violations."""

    name: str
    why: str
    #: Offending rows, one text column named ``id``; distinct per offender. Empty when
    #: :attr:`offenders` finds them.
    sql: str
    #: The query's bind parameters, read when it runs: facts that live in code, not in rows.
    params: Optional[Callable[[], Mapping[str, Any]]] = None
    #: The offending ids, for a rule that is a Python predicate, not a query.
    offenders: Optional[Callable[[Connection], Iterable[str]]] = None
    #: Run first on the connection: raises :class:`CheckRefused` when the check cannot give a
    #: meaningful answer here (a fact it reads from code is the wrong one for these rows).
    guard: Optional[Callable[[Connection], None]] = None


class CheckRefused(RuntimeError):
    """A check that refuses to run, with the reason; the CLI prints it and exits 1."""


@dataclass(frozen=True)
class CheckResult:
    """What one check found: the violation count, up to ``EXAMPLES`` ids, the seconds it took."""

    name: str
    count: int
    examples: tuple[str, ...]
    seconds: float

    @property
    def passed(self) -> bool:
        """Whether the check found no violation."""
        return self.count == 0


def _points_at_a_datasets_thing() -> str:
    """Each row outside the reference tables that holds an entity a dataset states, by a foreign key
    or by one of the columns that hold entities without one: ``<entity> <table>.<column>``. It does
    not look inside JSON (an enrichment's output, a cluster's detail)."""
    own = {"dataset_entities", "dataset_identifiers", "claims"}
    held = sorted(
        (table.name, fk.parent.name)
        for table in corpus_metadata.sorted_tables
        for fk in table.foreign_keys
        if fk.column.table is entities and table.name not in own
    )
    parts = [
        f"SELECT e.natural_id || ' {table}.{column}' AS id "  # nosec B608 - names of the schema
        f"FROM stated e JOIN corpus.{table} r ON r.{column} = e.entity_id"
        + (" AND r.entity_id <> e.entity_id" if table == "entities" else "")
        for table, column in held
    ]
    loose = (
        ("search_chunks", "speakers", "r.speakers @> ARRAY[e.entity_id]"),
        ("person_rankings", "top_topic_ids", "e.entity_id = ANY(r.top_topic_ids)"),
        ("assets", "owner_id", "r.owner_kind = 'entity' AND r.owner_id = e.entity_id"),
        ("identity_decisions", "ids", "e.natural_id = ANY(r.ids)"),
        ("clusters", "aliases", "e.natural_id = ANY(r.aliases)"),
    )
    parts += [
        f"SELECT e.natural_id || ' {table}.{column}' "  # nosec B608 - as above
        f"FROM stated e JOIN corpus.{table} r ON {holds}"
        for table, column, holds in loose
    ]
    return (  # Only names of the schema go into the text.
        "WITH stated AS MATERIALIZED (SELECT DISTINCT e.entity_id, e.natural_id "  # nosec B608
        "FROM corpus.dataset_entities t JOIN corpus.entities e ON e.entity_id = t.entity_id) "
        + " UNION ".join(parts)
    )


_POINTS_AT_A_DATASETS_THING = _points_at_a_datasets_thing()

CHECKS: tuple[Check, ...] = (
    Check(
        "canonical_no_chain",
        "an entity's canonical is itself a canonical (canonical_id points at a row whose "
        "canonical_id is itself), so one hop resolves it",
        """
        SELECT e.natural_id AS id
        FROM corpus.entities e
        JOIN corpus.entities c ON c.entity_id = e.canonical_id
        WHERE c.canonical_id <> c.entity_id
        """,
    ),
    Check(
        "canonical_target_same_type",
        "an entity's canonical is of the same type",
        """
        SELECT e.natural_id AS id
        FROM corpus.entities e
        JOIN corpus.entities c ON c.entity_id = e.canonical_id
        WHERE c.type <> e.type
        """,
    ),
    Check(
        "one_served_document",
        "an item's document series (kind, variant) has at most one row no other row supersedes",
        """
        SELECT i.natural_id || ' ' || d.kind || '/' || d.variant AS id
        FROM (
            SELECT item_id, kind, variant
            FROM corpus.documents
            WHERE supersedes_id IS NULL
            GROUP BY item_id, kind, variant
            HAVING count(*) > 1
        ) d
        JOIN corpus.content_items i ON i.item_id = d.item_id
        """,
    ),
    Check(
        "attribution_on_canonical",
        "an insight is attributed to a canonical person, never an alias",
        """
        SELECT DISTINCT e.natural_id AS id
        FROM corpus.insight_attribution a
        JOIN corpus.entities e ON e.entity_id = a.person_id
        WHERE e.canonical_id <> e.entity_id
        """,
    ),
    Check(
        "about_on_canonical",
        "an item is 'about' a canonical entity, never an alias",
        """
        SELECT DISTINCT e.natural_id AS id
        FROM corpus.item_entities ie
        JOIN corpus.entities e ON e.entity_id = ie.entity_id
        WHERE ie.role = 'about' AND e.canonical_id <> e.entity_id
        """,
    ),
    Check(
        "item_entities_copies",
        "item_entities.published_at and content_type equal their item's",
        """
        SELECT DISTINCT i.natural_id AS id
        FROM corpus.item_entities ie
        JOIN corpus.content_items i ON i.item_id = ie.item_id
        WHERE ie.published_at IS DISTINCT FROM i.published_at
           OR ie.content_type <> i.content_type
        """,
    ),
    Check(
        "cluster_member_count",
        "in the published cluster build, clusters.member_count equals the number of its "
        "cluster_members rows",
        """
        SELECT k.natural_id || ' build ' || c.build_id AS id
        FROM corpus.clusters c
        JOIN corpus.cluster_ids k ON k.cluster_id = c.cluster_id
        JOIN corpus.cluster_builds b ON b.build_id = c.build_id AND b.state = 'published'
        WHERE c.member_count IS DISTINCT FROM (
            SELECT count(*) FROM corpus.cluster_members m
            WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id
        )
        """,
    ),
    Check(
        "canonical_insight_members_served",
        "a member of a canonical insight in the published cluster build is an insight "
        "graph.insight_shown shows (plan row 27: the publish refuses any other). An item withheld "
        "after the build fails it until the next build",
        "",
        offenders=lambda conn: _canonical_member_offenders(conn),
    ),
    Check(
        "canonical_insight_one_per_insight",
        "in the published cluster build an insight is in at most one canonical insight "
        "(canonical_insight_members' key holds it; this keeps it if the key changes)",
        """
        SELECT i.natural_id || ' build ' || m.build_id AS id
        FROM corpus.canonical_insight_members m
        JOIN corpus.cluster_builds b ON b.build_id = m.build_id AND b.state = 'published'
        JOIN corpus.insights i ON i.insight_id = m.insight_id
        GROUP BY i.natural_id, m.build_id
        HAVING count(DISTINCT m.canonical_insight_id) > 1
        """,
    ),
    Check(
        "canonical_insight_counts",
        "in the published cluster build a canonical insight's member_count and item_count are "
        "its members' and their distinct items' counts",
        """
        SELECT k.natural_id::text || ' build ' || c.build_id AS id
        FROM corpus.canonical_insights c
        JOIN corpus.canonical_insight_ids k ON k.canonical_insight_id = c.canonical_insight_id
        JOIN corpus.cluster_builds b ON b.build_id = c.build_id AND b.state = 'published'
        LEFT JOIN LATERAL (
            SELECT count(*) AS members, count(DISTINCT i.item_id) AS items
            FROM corpus.canonical_insight_members m
            JOIN corpus.insights i ON i.insight_id = m.insight_id
            WHERE m.build_id = c.build_id AND m.canonical_insight_id = c.canonical_insight_id
        ) n ON true
        WHERE c.member_count <> n.members OR c.item_count <> n.items
        """,
    ),
    Check(
        "canonical_insight_representative",
        "in the published cluster build a canonical insight's representative is one of its "
        "members",
        """
        SELECT k.natural_id::text || ' build ' || c.build_id AS id
        FROM corpus.canonical_insights c
        JOIN corpus.canonical_insight_ids k ON k.canonical_insight_id = c.canonical_insight_id
        JOIN corpus.cluster_builds b ON b.build_id = c.build_id AND b.state = 'published'
        WHERE NOT EXISTS (
            SELECT 1 FROM corpus.canonical_insight_members m
            WHERE m.build_id = c.build_id AND m.canonical_insight_id = c.canonical_insight_id
              AND m.insight_id = c.representative_insight_id
        )
        """,
    ),
    Check(
        "enrichment_json_ids",
        "the entity and item ids inside enrichment_outputs.output (person_id, org_id, topic_id, "
        "person_a_id, person_b_id, member_ids; episode_id, item_id) each name a row",
        """
        -- The keys importers.corpus_enrichments reads: episode_id / item_id name an episode
        -- output's item, person_id / org_id / topic_id key the per-entity outputs, person_a_id /
        -- person_b_id / member_ids are the entity ids of the pair and community lists.
        SELECT DISTINCT o.enricher_id || ' ' || r.kind || ' ' || r.v AS id
        FROM corpus.enrichment_outputs o
        CROSS JOIN LATERAL (
            SELECT 'entity' AS kind, jsonb_path_query(o.output, p::jsonpath) #>> '{}' AS v
            FROM unnest(ARRAY['$.**.person_id', '$.**.org_id', '$.**.topic_id',
                              '$.**.person_a_id', '$.**.person_b_id',
                              '$.**.member_ids[*]']) p
            UNION ALL
            SELECT 'item', jsonb_path_query(o.output, p::jsonpath) #>> '{}'
            FROM unnest(ARRAY['$.**.episode_id', '$.**.item_id']) p
        ) r
        WHERE r.v IS NOT NULL
          AND NOT EXISTS (
            SELECT 1 FROM corpus.entities e WHERE r.kind = 'entity' AND e.natural_id = r.v
            UNION ALL
            SELECT 1 FROM corpus.content_items i WHERE r.kind = 'item' AND i.natural_id = r.v
          )
        """,
    ),
    Check(
        "cluster_detail_ids",
        "in the published cluster build, clusters.detail member_items: each topic key is an "
        "entity, each episode_ids and "
        "news_item_ids element is a served content item",
        """
        SELECT DISTINCT 'topic ' || t.key AS id
        FROM corpus.clusters c
        JOIN corpus.cluster_builds b ON b.build_id = c.build_id AND b.state = 'published'
        CROSS JOIN LATERAL jsonb_object_keys(
            CASE WHEN jsonb_typeof(c.detail -> 'member_items') = 'object'
                 THEN c.detail -> 'member_items' ELSE '{}'::jsonb END
        ) AS t(key)
        WHERE NOT EXISTS (SELECT 1 FROM corpus.entities e WHERE e.natural_id = t.key)
        UNION
        SELECT DISTINCT 'item ' || x.v
        FROM corpus.clusters c
        JOIN corpus.cluster_builds b ON b.build_id = c.build_id AND b.state = 'published'
        CROSS JOIN LATERAL (
            SELECT jsonb_path_query(c.detail, p::jsonpath) #>> '{}' AS v
            FROM unnest(ARRAY['$.member_items.*.episode_ids[*]',
                              '$.member_items.*.news_item_ids[*]']) p
        ) x
        WHERE NOT EXISTS (
            SELECT 1 FROM corpus.content_items i WHERE i.natural_id = x.v AND i.served > 0
        )
        """,
    ),
    Check(
        "array_entity_ids",
        "the entity ids in search_chunks.speakers and person_rankings.top_topic_ids each name a "
        "row",
        """
        SELECT DISTINCT 'search_chunks ' || c.natural_id || ' entity ' || s AS id
        FROM corpus.search_chunks c
        CROSS JOIN LATERAL unnest(c.speakers) s
        WHERE NOT EXISTS (SELECT 1 FROM corpus.entities e WHERE e.entity_id = s)
        UNION ALL
        SELECT DISTINCT 'person_rankings build ' || r.build_id || ' entity ' || r.entity_id
               || ' topic ' || t
        FROM corpus.person_rankings r
        CROSS JOIN LATERAL unnest(r.top_topic_ids) t
        WHERE NOT EXISTS (SELECT 1 FROM corpus.entities e WHERE e.entity_id = t)
        """,
    ),
    Check(
        "natural_id_refs",
        "embeddings.object_id and index_fingerprints.object_id name a row of the table their "
        "kind or scope keys to (a storyline's is 'storyline:' and its cluster's natural id, as "
        "the groupings writer keys it; a translated episode's source title or description is its "
        "natural id and '#original', two_tier_rows.embedding_key, on an item that keeps that "
        "original in type_attrs), and nli_scores.insight_a / "
        "insight_b name an insight",
        """
        SELECT 'embeddings ' || m.kind || ' ' || m.object_id AS id
        FROM corpus.embeddings m
        WHERE (m.kind = 'insight' AND NOT EXISTS (
                SELECT 1 FROM corpus.insights x WHERE x.natural_id = m.object_id))
           OR (m.kind = 'quote' AND NOT EXISTS (
                SELECT 1 FROM corpus.evidence x WHERE x.natural_id = m.object_id))
           OR (m.kind = 'transcript' AND NOT EXISTS (
                SELECT 1 FROM corpus.search_chunks x WHERE x.natural_id = m.object_id))
           OR (m.kind IN ('summary_short', 'episode_title', 'episode_description')
               AND NOT EXISTS (
                SELECT 1 FROM corpus.content_items x
                WHERE x.natural_id = regexp_replace(m.object_id, '#original$', '')
                  AND (m.object_id NOT LIKE '%#original'
                       OR coalesce(x.type_attrs ->> (CASE m.kind
                              WHEN 'episode_title' THEN 'title_original'
                              WHEN 'episode_description' THEN 'description_original'
                           END), '') <> '')))
           OR (m.kind = 'summary' AND NOT EXISTS (
                SELECT 1 FROM corpus.content_items x
                WHERE x.natural_id = substring(m.object_id FROM '^(.*)#[^#]*$')))
           OR (m.kind IN ('kg_topic', 'kg_entity') AND (
                NOT EXISTS (SELECT 1 FROM corpus.content_items x
                            WHERE x.natural_id = substring(m.object_id FROM '^(.*)#[^#]*$'))
                OR NOT EXISTS (SELECT 1 FROM corpus.entities x
                               WHERE x.natural_id = substring(m.object_id FROM '#([^#]*)$'))))
           OR (m.kind = 'storyline' AND NOT EXISTS (
                SELECT 1 FROM corpus.cluster_ids x
                WHERE 'storyline:' || x.natural_id = m.object_id))
        UNION ALL
        SELECT 'index_fingerprints ' || f.scope || ' ' || f.object_id
        FROM corpus.index_fingerprints f
        WHERE (f.scope = 'item' AND NOT EXISTS (
                SELECT 1 FROM corpus.content_items x WHERE x.natural_id = f.object_id))
           OR (f.scope = 'storyline' AND NOT EXISTS (
                SELECT 1 FROM corpus.cluster_ids x
                WHERE 'storyline:' || x.natural_id = f.object_id))
        UNION ALL
        SELECT 'nli_scores ' || n.insight_a || ' ' || n.insight_b
        FROM corpus.nli_scores n
        WHERE NOT EXISTS (SELECT 1 FROM corpus.insights x WHERE x.natural_id = n.insight_a)
           OR NOT EXISTS (SELECT 1 FROM corpus.insights x WHERE x.natural_id = n.insight_b)
        """,
    ),
    Check(
        "item_flags",
        "the flags a writer sets by one predicate agree with it: entities.placeholder and filler "
        "(graph_id_utils and kg.filters, on the entity's id and label), content_items.text_kept "
        "(news_items._text_kept, on the stored text status and class), and a podcast item's "
        "has_transcript, has_gi and has_kg with the rows they summarise (a served transcript "
        "document, an insight, a KG node)",
        "",
        offenders=lambda conn: _item_flag_offenders(conn),
    ),
    Check(
        "index_is_the_served_items",
        "the search index's item fingerprints name exactly the served podcast items: the rows "
        "build writes one for each item it indexes and withdraws an item no longer served, so a "
        "served item with none is missing from search and an unserved one with one is still in "
        "it (plan row 22 search M5)",
        """
        SELECT 'not indexed ' || i.natural_id AS id
        FROM corpus.content_items i
        WHERE i.content_type = 'podcast_episode' AND i.served = 1
          AND NOT EXISTS (
            SELECT 1 FROM corpus.index_fingerprints f
            WHERE f.scope = 'item' AND f.object_id = i.natural_id)
        UNION
        SELECT 'indexed, not served ' || i.natural_id
        FROM corpus.index_fingerprints f
        JOIN corpus.content_items i ON i.natural_id = f.object_id
        WHERE f.scope = 'item' AND NOT (i.content_type = 'podcast_episode' AND i.served = 1)
        """,
    ),
    Check(
        "served_bridge_has_its_sidecar",
        "a served item whose type_attrs.has_bridge says a bridge file sits beside its metadata "
        "has its bridge sidecar: the import and the nightly sync write one from that file (plan "
        "row 22)",
        """
        SELECT i.natural_id AS id
        FROM corpus.content_items i
        WHERE i.served = 1 AND i.type_attrs @> '{"has_bridge": true}'
          AND NOT EXISTS (
            SELECT 1 FROM corpus.item_sidecars s
            WHERE s.item_id = i.item_id AND s.kind = 'bridge')
        """,
    ),
    Check(
        "transcript_has_chunks",
        "a served podcast item with a transcript has search_chunks rows: search hydrates a "
        "transcript hit from them and drops it without (plan row 22 search H1, M5)",
        """
        SELECT i.natural_id AS id
        FROM corpus.content_items i
        WHERE i.content_type = 'podcast_episode' AND i.served = 1 AND i.has_transcript
          AND NOT EXISTS (SELECT 1 FROM corpus.search_chunks c WHERE c.item_id = i.item_id)
        """,
    ),
    Check(
        "gi_labelled_segments_unnamed_for_a_shared_canonical",
        "a labelled segment with no speaker and no voice type is not the voice of one person the "
        "item's evidence names under two ids: when two or more evidence speakers of the item "
        "answer to the segment's label (stored label or id slug, compared by `db.labels`, the GI "
        "writer's own rule) and they share one canonical, the segment is that person's (a fresh "
        "twin the GI write could not name before the identity publish)",
        "",
        offenders=lambda conn: _twin_label_offenders(conn),
    ),
    Check(
        "served_vs_flags",
        "content_items.served is 1 exactly when the item is not unusable, not withheld and its "
        "text is kept (the rule corpus_0027's CHECK holds)",
        """
        SELECT natural_id AS id
        FROM corpus.content_items
        WHERE served IS DISTINCT FROM (
            CASE WHEN NOT unusable AND NOT withheld AND text_kept THEN 1 ELSE 0 END)
        """,
    ),
    Check(
        "evidence_ms",
        "a quote's start_ms and end_ms equal the stored milliseconds of the segments it starts "
        "and ends in (segments.start_ms, end_ms: document_cut.seconds_to_ms of the same seconds). "
        "The seconds themselves are stored nowhere (evidence and segments keep only "
        "milliseconds), so the segments' are the only stored form to compare with",
        """
        SELECT e.natural_id AS id
        FROM corpus.evidence e
        JOIN corpus.segments s
          ON s.item_id = e.item_id AND s.document_id = e.document_id AND s.seq = e.start_seq
        JOIN corpus.segments t
          ON t.item_id = e.item_id AND t.document_id = e.document_id AND t.seq = e.end_seq
        WHERE e.start_ms IS NOT NULL
          AND ((s.start_ms IS NOT NULL AND e.start_ms <> s.start_ms)
            OR (t.end_ms IS NOT NULL AND e.end_ms <> t.end_ms))
        """,
    ),
    Check(
        "one_published_build",
        "cluster_builds, identity_builds and projection_builds have at most one published build, "
        "enrichment_builds at most one per enricher_id",
        """
        SELECT 'cluster_builds' AS id
        FROM corpus.cluster_builds WHERE state = 'published' HAVING count(*) > 1
        UNION ALL
        SELECT 'identity_builds'
        FROM corpus.identity_builds WHERE state = 'published' HAVING count(*) > 1
        UNION ALL
        SELECT 'projection_builds'
        FROM corpus.projection_builds WHERE state = 'published' HAVING count(*) > 1
        UNION ALL
        SELECT 'enrichment_builds ' || enricher_id
        FROM corpus.enrichment_builds WHERE state = 'published'
        GROUP BY enricher_id HAVING count(*) > 1
        """,
    ),
    Check(
        "news_publisher_ids",
        "a news item's type_attrs.publisher_id names a publisher of the shipped registry "
        "(publishers.load_registry): the served item's publisher is looked up by it",
        """
        SELECT x.natural_id || ' ' || (x.type_attrs->>'publisher_id') AS id
        FROM corpus.content_items x
        WHERE x.content_type = 'news_article'
          AND x.type_attrs ? 'publisher_id'
          AND NOT ((x.type_attrs->>'publisher_id') = ANY(CAST(:publisher_ids AS text[])))
        """,
        params=lambda: {"publisher_ids": _registry_ids()},
        guard=lambda conn: _refuse_example_registry(conn),
    ),
    Check(
        "cluster_member_positions",
        "in a published grouping build every cluster member has its place in the file "
        "(cluster_members.position, corpus_0026), unique within its cluster: the members are "
        "served in that order",
        """
        SELECT i.natural_id || ' ' || coalesce(m.position::text, 'NULL') AS id
        FROM corpus.cluster_members m
        JOIN corpus.cluster_builds b ON b.build_id = m.build_id AND b.state = 'published'
        JOIN corpus.cluster_ids i ON i.cluster_id = m.cluster_id
        WHERE m.position IS NULL
           OR EXISTS (
               SELECT 1 FROM corpus.cluster_members o
               WHERE o.build_id = m.build_id AND o.cluster_id = m.cluster_id
                 AND o.position = m.position
                 AND (o.entity_id, o.insight_id) IS DISTINCT FROM (m.entity_id, m.insight_id)
           )
        """,
    ),
    Check(
        "news_mineable_only_false",
        "a news item's type_attrs holds mineable only as false (absent means mineable, the "
        "file rule): the search index leaves out exactly the items the source does not let us "
        "mine",
        """
        SELECT natural_id AS id
        FROM corpus.content_items
        WHERE type_attrs ? 'mineable' AND type_attrs -> 'mineable' <> 'false'::jsonb
        """,
    ),
    Check(
        "insight_grounded_is_quoted",
        "an insight is grounded exactly when it has a supporting quote (NULL is neither): "
        "the visibility rule (graph.insight_shown, plan row 22) asks for both, so a writer "
        "that sets one without the other hides or shows an insight it did not mean to",
        """
        SELECT i.natural_id AS id
        FROM corpus.insights i
        WHERE i.grounded IS DISTINCT FROM EXISTS (
            SELECT 1 FROM corpus.insight_support s WHERE s.insight_id = i.insight_id
        )
        """,
    ),
    Check(
        "attribution_is_first_speaker",
        "a shown insight's insight_attribution row is its first named quote's speaker "
        "(graph.first_speaker, plan row 22 H1): no row missing, none naming another person, none "
        "where no quote names one",
        "",
        offenders=lambda conn: _attribution_offenders(conn),
    ),
    Check(
        "json_entity_ids",
        "the entity ids no foreign key covers name a row: corpus_meta interest_index's keys, "
        "and any string shaped like an entity id (person:, org:, topic:) inside "
        "item_entities.edge_props or item_sidecars.body (plan row 22, seam review M7). Not "
        "identity_changes.subject_a / subject_b: that is the history of merges, and an id that no "
        "longer exists is what it records (Player's user-state rekeying reads them); no table "
        "keeps a moved id to check them against (entity_identifiers holds none). Nor "
        "interest_index's values: metadata file paths, which no row holds. Nor a bridge "
        "sidecar's identities[*].aliases and fuzzy_merges: they name the ids the bridge folded "
        "into an identity, which by design are not rows",
        """
        SELECT 'interest_index ' || k AS id
        FROM corpus.corpus_meta m
        CROSS JOIN LATERAL jsonb_object_keys(
            CASE WHEN jsonb_typeof(m.value) = 'object' THEN m.value ELSE '{}'::jsonb END
        ) AS k
        WHERE m.key = 'interest_index'
          AND NOT EXISTS (SELECT 1 FROM corpus.entities e WHERE e.natural_id = k)
        UNION
        SELECT 'item_entities ' || i.natural_id || ' ' || (v #>> '{}')
        FROM corpus.item_entities ie
        JOIN corpus.content_items i ON i.item_id = ie.item_id
        CROSS JOIN LATERAL jsonb_path_query(ie.edge_props, CAST(:entity_like AS jsonpath)) v
        WHERE NOT EXISTS (SELECT 1 FROM corpus.entities e WHERE e.natural_id = v #>> '{}')
        UNION
        SELECT 'item_sidecars ' || i.natural_id || ' ' || x.kind || ' ' || (v #>> '{}')
        FROM corpus.item_sidecars x
        JOIN corpus.content_items i ON i.item_id = x.item_id
        CROSS JOIN LATERAL (
            SELECT CASE WHEN x.kind = 'bridge' AND jsonb_typeof(x.body) = 'object' THEN
                (x.body - 'fuzzy_merges')
                || CASE WHEN jsonb_typeof(x.body -> 'identities') = 'array' THEN
                    jsonb_build_object('identities', (
                        SELECT COALESCE(jsonb_agg(CASE WHEN jsonb_typeof(e) = 'object'
                                                       THEN e - 'aliases' ELSE e END),
                                        '[]'::jsonb)
                        FROM jsonb_array_elements(x.body -> 'identities') e))
                   ELSE '{}'::jsonb END
            ELSE x.body END AS body
        ) c
        CROSS JOIN LATERAL jsonb_path_query(c.body, CAST(:entity_like AS jsonpath)) v
        WHERE NOT EXISTS (SELECT 1 FROM corpus.entities e WHERE e.natural_id = v #>> '{}')
        """,
        params=lambda: {"entity_like": ENTITY_LIKE},
    ),
    Check(
        "present_insights",
        "a served podcast item has insights: with none, every insight surface is empty "
        "(corpus_completeness's gi.json count, as rows)",
        """
        SELECT 'no served podcast item with insights' AS id
        WHERE NOT EXISTS (
            SELECT 1 FROM corpus.content_items
            WHERE content_type = 'podcast_episode' AND served = 1 AND has_gi)
        """,
    ),
    Check(
        "present_typed_mentions",
        "each typed mention kind (MENTIONS_PERSON, MENTIONS_ORG, MENTIONS_OBJECT) has an "
        "insight_mentions row: the entity tools traverse them (corpus_completeness's HARD stage "
        "of the relational edges, #1497)",
        """
        SELECT 'no ' || k.kind || ' row' AS id
        FROM unnest(ARRAY['MENTIONS_PERSON', 'MENTIONS_ORG', 'MENTIONS_OBJECT']) AS k(kind)
        WHERE NOT EXISTS (SELECT 1 FROM corpus.insight_mentions m WHERE m.kind = k.kind)
        """,
    ),
    Check(
        "present_enrichment_build",
        "a published enrichment build has an output: the enrichment signals read them "
        "(corpus_completeness's enrichments dir, as rows)",
        """
        SELECT 'no published enrichment build with an output' AS id
        WHERE NOT EXISTS (
            SELECT 1 FROM corpus.enrichment_outputs o
            JOIN corpus.enrichment_builds b ON b.build_id = o.build_id AND b.state = 'published')
        """,
    ),
    Check(
        "present_theme_build",
        "when an installed extension offers themes (groupings.available), the published cluster "
        "build has a theme: the themes surface serves them (corpus_completeness's "
        "topic_clusters.json, as rows). With no extension nothing builds themes, so none is asked "
        "for (ADR-168)",
        """
        SELECT 'no theme in a published cluster build' AS id
        WHERE CAST(:themes_expected AS boolean)
          AND NOT EXISTS (
            SELECT 1 FROM corpus.clusters c
            JOIN corpus.cluster_builds b ON b.build_id = c.build_id AND b.state = 'published'
            WHERE c.kind = 'theme')
        """,
        params=lambda: {"themes_expected": _themes_expected()},
    ),
    Check(
        "present_speakers",
        "a quote names its speaker: the person tools read evidence.speaker_id "
        "(corpus_completeness's SPOKEN_BY stage, here a failure: a corpus with no speaker at all "
        "is broken, not merely undiarized)",
        """
        SELECT 'no quote with a speaker' AS id
        WHERE NOT EXISTS (SELECT 1 FROM corpus.evidence WHERE speaker_id IS NOT NULL)
        """,
    ),
    Check(
        "segment_voice_ids",
        "a served transcript's segment cut from an entry that names a speaker label also holds "
        "the entry's diarization voice (segments.voice_id, the file's speaker), so a label's "
        "voices read from rows as from the file. The rows cannot say whether the file named a "
        "voice; a label stands for it: of snapshot-prod-20261128's 7,403,922 entries, none has a "
        "label and no voice (250,072 have a voice and no label, which this does not see)",
        """
        SELECT DISTINCT i.natural_id || ' ' || d.variant AS id
        FROM corpus.segments s
        JOIN corpus.documents d ON d.item_id = s.item_id AND d.document_id = s.document_id
        JOIN corpus.content_items i ON i.item_id = s.item_id
        WHERE i.served = 1 AND d.kind = 'transcript'
          AND s.source_segment_id IS NOT NULL AND s.speaker_label IS NOT NULL
          AND s.voice_id IS NULL
          AND NOT EXISTS (
            SELECT 1 FROM corpus.documents n
            WHERE n.item_id = d.item_id AND n.supersedes_id = d.document_id
          )
        """,
    ),
    Check(
        "cleaned_documents_stay_deleted",
        "once migration 0084 is applied, none of its listed items has a cleaned transcript "
        "document: a sync or an import from an old file writes one back, naming labels the "
        "migration deleted the document for",
        "",
        offenders=lambda conn: _cleaned_documents_back(conn),
    ),
    Check(
        "retired_series_have_no_document",
        "a series a migration retired (``documents_retired``) has no document: a writer that "
        "skips the marker, or a row written around it, brings back what the migration deleted",
        """
        SELECT i.natural_id || ' ' || r.kind || ' ' || r.variant AS id
        FROM corpus.documents_retired r
        JOIN corpus.content_items i ON i.item_id = r.item_id
        WHERE EXISTS (
          SELECT 1 FROM corpus.documents d
          WHERE d.item_id = r.item_id AND d.kind = r.kind AND d.variant = r.variant
        )
        """,
    ),
    Check(
        "document_kinds_declared",
        "a document's kind is one its item's installed type declares (ContentType.document_kinds, "
        "ADR-190): the writers refuse any other, and the rows no longer do (corpus_0039), so a "
        "raw INSERT that bypasses declared_type shows here",
        """
        SELECT DISTINCT i.natural_id || ' ' || i.content_type || ' ' || d.kind AS id
        FROM corpus.documents d
        JOIN corpus.content_items i ON i.item_id = d.item_id
        WHERE NOT ((i.content_type || ' ' || d.kind) = ANY(CAST(:declared AS text[])))
        """,
        params=lambda: {"declared": _declared_kinds()},
    ),
    Check(
        "declared_types",
        "a current thing's kind and a current link's type are ones an installed module declares "
        "(knowledge_types): the writers refuse any other, and the rows only check the form",
        """
        SELECT DISTINCT 'entity type ' || t.entity_type AS id
        FROM corpus.dataset_entities t
        WHERE t.until_ordinal IS NULL AND NOT (t.entity_type = ANY(CAST(:kinds AS text[])))
        UNION
        SELECT DISTINCT 'link ' || l.type
        FROM corpus.claims l
        WHERE NOT (l.type = ANY(CAST(:links AS text[])))
        """,
        params=lambda: _declared_types(),
    ),
    Check(
        "kinds_disagree",
        "datasets that state one thing give it one kind; where they differ, the one loaded first "
        "is shown",
        """
        SELECT e.natural_id || ' ' || string_agg(
            DISTINCT t.entity_type || ' (' || d.provider || '/' || d.dataset_id || ')', ', '
        ) AS id
        FROM corpus.dataset_entities t
        JOIN corpus.datasets d ON d.dataset_pk = t.dataset_pk
        JOIN corpus.entities e ON e.entity_id = t.entity_id
        WHERE t.until_ordinal IS NULL
        GROUP BY e.natural_id
        HAVING count(DISTINCT t.entity_type) > 1
        """,
    ),
    Check(
        "dataset_things_stand_alone",
        "nothing but the reference tables points at a thing a dataset states: an item, an asset, a "
        "group or an alias that did would let a reader give it out past the dataset's rule",
        _POINTS_AT_A_DATASETS_THING,
    ),
)

#: A JSON path to every string shaped like an entity's written id, at any depth.
ENTITY_LIKE = '$.** ? (@.type() == "string" && @ like_regex "^(person|org|topic):")'

NAMES = tuple(c.name for c in CHECKS)


def _declared_kinds() -> list[str]:
    """``'<content type> <kind>'`` for every kind an installed type declares."""
    from podcast_scraper.content_types import registry

    return sorted(f"{n} {k}" for n, t in registry()[0].items() for k in t.document_kinds)


def _declared_types() -> dict[str, list[str]]:
    """The kinds and the link types the installed modules declare."""
    from podcast_scraper.knowledge_types import registry

    found = registry()
    return {"kinds": sorted(found.entity_types), "links": sorted(found.relationship_types)}


def _themes_expected() -> bool:
    from podcast_scraper.search import groupings

    return groupings.available()


def _registry_ids() -> list[str]:
    from podcast_scraper.publishers import load_registry

    return [p.id for p in load_registry().publishers]


def _refuse_example_registry(conn: Connection) -> None:
    """Refuse ``news_publisher_ids`` when the registry loaded is the shipped example one (or empty)
    and the corpus has news items with a publisher id: every real item would fail against made-up
    ``org:example-*`` publishers, thousands of false findings for a missing environment variable."""
    from podcast_scraper.publishers import ENV_PATH, registry_path

    ids = _registry_ids()
    if ids and not all(i.startswith("org:example-") for i in ids):
        return
    found = conn.execute(
        text(
            "SELECT EXISTS (SELECT 1 FROM corpus.content_items "
            "WHERE content_type = 'news_article' AND type_attrs ? 'publisher_id')"
        )
    ).scalar_one()
    if found:
        raise CheckRefused(
            f"news_publisher_ids: the publisher registry loaded ({registry_path()}) holds "
            f"{len(ids)} publisher(s), none of them a real one (the shipped example registry), "
            f"and the corpus has news items with a publisher_id. Set {ENV_PATH} to the registry "
            "the corpus is served with and run the check again."
        )


def _cleaned_documents_back(conn: Connection) -> list[str]:
    """``<natural id> cleaned`` of each item migration 0084 lists that has a cleaned transcript
    document, while 0084 reads ``applied``; nothing before the apply (the documents are there by
    design) and nothing after an undo (it restored them). The list is the migration's shipped
    one."""
    from podcast_scraper.upgrade.migrations.m0084_cleaned_documents_deleted import (
        load_list,
        MIGRATION_ID,
    )

    applied = conn.execute(
        text("SELECT 1 FROM corpus.corpus_migrations WHERE natural_id = :m AND status = 'applied'"),
        {"m": MIGRATION_ID},
    ).first()
    if applied is None:
        return []
    return [
        f"{row.natural_id} cleaned"
        for row in conn.execute(
            text(
                "SELECT DISTINCT i.natural_id FROM corpus.content_items i "
                "JOIN corpus.documents d ON d.item_id = i.item_id "
                "AND d.kind = 'transcript' AND d.variant = 'cleaned' "
                "WHERE i.natural_id = ANY(:items)"
            ),
            {"items": sorted(load_list())},
        )
    ]


def _attribution_offenders(conn: Connection) -> list[str]:
    """The shown insights whose stored attribution is not :func:`graph.first_speaker` (see
    ``attribution_is_first_speaker``): the rule's own quotes and order, read for every insight in
    one pass (:func:`graph.first_speakers`), so the check cannot drift from it."""
    from sqlalchemy import and_, select

    from podcast_scraper.db.graph import first_speakers, insight_shown

    # An operator check reads every served insight, a show in review included.
    from podcast_scraper.db.schema import insight_attribution, insights
    from podcast_scraper.db.viewer import Viewer

    i, a, f = insights.alias("i"), insight_attribution.alias("a"), first_speakers()
    found = conn.execute(
        select(i.c.natural_id)
        .select_from(
            i.outerjoin(a, a.c.insight_id == i.c.insight_id).outerjoin(
                f, f.c.insight_id == i.c.insight_id
            )
        )
        .where(
            and_(
                insight_shown(i, viewer=Viewer.ADMIN), a.c.person_id.is_distinct_from(f.c.person_id)
            )
        )
    ).scalars()
    return [str(n) for n in found]


def _canonical_member_offenders(conn: Connection) -> list[str]:
    """The published build's canonical members :func:`graph.insight_shown` does not show (see
    ``canonical_insight_members_served``): the rule's own expression, as the publish applies it."""
    from sqlalchemy import and_, not_, select

    from podcast_scraper.db.graph import insight_shown

    # An operator check reads every served insight, a show in review included.
    from podcast_scraper.db.schema import canonical_insight_members, cluster_builds, insights
    from podcast_scraper.db.viewer import Viewer

    i, m, b = insights.alias("i"), canonical_insight_members.alias("m"), cluster_builds.alias("b")
    found = conn.execute(
        select(i.c.natural_id)
        .select_from(
            m.join(b, and_(b.c.build_id == m.c.build_id, b.c.state == "published")).join(
                i, i.c.insight_id == m.c.insight_id
            )
        )
        .where(not_(insight_shown(i, viewer=Viewer.ADMIN)))
    ).scalars()
    return [str(n) for n in found]


def _twin_label_offenders(conn: Connection) -> list[str]:
    """``<item natural id> <label>`` of each unnamed labelled segment group a shared canonical
    names (see ``gi_labelled_segments_unnamed_for_a_shared_canonical``): the labels and the
    evidence speakers are read, and compared in Python by ``db.labels.twin_canonical``."""
    from podcast_scraper.db.labels import twin_canonical

    unnamed = conn.execute(
        text(
            "SELECT DISTINCT g.item_id, i.natural_id, g.speaker_label FROM corpus.segments g "
            "JOIN corpus.content_items i ON i.item_id = g.item_id "
            "WHERE g.speaker_id IS NULL AND g.voice_type IS NULL AND g.speaker_label IS NOT NULL"
        )
    ).all()
    if not unnamed:
        return []
    items = sorted({r.item_id for r in unnamed})
    speakers: dict[int, list[tuple[int, str, str, int]]] = {}
    for item_id, entity_id, natural_id, label, canonical in conn.execute(
        text(
            "SELECT DISTINCT v.item_id, e.entity_id, e.natural_id, e.label, e.canonical_id "
            "FROM corpus.evidence v JOIN corpus.entities e ON e.entity_id = v.speaker_id "
            "WHERE v.item_id = ANY(:items)"
        ),
        {"items": items},
    ):
        speakers.setdefault(item_id, []).append((entity_id, natural_id, label, canonical))
    return [
        f"{r.natural_id} {r.speaker_label}"
        for r in unnamed
        if twin_canonical(r.speaker_label, speakers.get(r.item_id, ())) is not None
    ]


def _item_flag_offenders(conn: Connection) -> list[str]:
    """The ids of the rows whose stored flag disagrees with its rule (see ``item_flags``)."""
    from podcast_scraper.graph_id_utils import is_unresolved_speaker_placeholder
    from podcast_scraper.kg.filters import is_filler_topic
    from podcast_scraper.news_items import _text_kept

    found: list[str] = []
    # A topic's filler is decided on the plain slug of the node that inserted it (CADR-003,
    # ``corpus_entities.entity_row``), which ``item_nodes`` stores only where it is not the id's
    # tail. The inserting item is not recorded, but its node carries the entity's label: the flag
    # must be what one of the nodes with that label gives (a node with no stored slug gives the
    # id's), or the id's when no item_nodes row has the label.
    for row in conn.execute(
        text(
            "SELECT e.natural_id, e.type, e.label, e.placeholder, e.filler, "
            "ARRAY(SELECT DISTINCT coalesce(n.props->>'slug', e.natural_id) "
            "FROM corpus.item_nodes n WHERE n.entity_id = e.entity_id "
            "AND coalesce(n.props->>'label', n.props->>'name') = e.label) AS slugs "
            "FROM corpus.entities e "
            "WHERE e.type IN ('person', 'topic') OR e.placeholder OR e.filler"
        )
    ):
        placeholder = row.type == "person" and is_unresolved_speaker_placeholder(
            row.natural_id, row.label
        )
        fillers = {
            row.type == "topic" and is_filler_topic(row.label, s)
            for s in (row.slugs or [row.natural_id])
        }
        if row.placeholder != placeholder or row.filler not in fillers:
            found.append(f"{row.natural_id} placeholder/filler")
    for row in conn.execute(
        text(
            "SELECT natural_id, text_kept, type_attrs->>'text_status' AS status, "
            "type_attrs->>'item_class' AS item_class FROM corpus.content_items "
            "WHERE content_type = 'news_article'"
        )
    ):
        own = {"text_status": row.status, "item_class": row.item_class}
        if row.text_kept != _text_kept({"news_article": {k: v for k, v in own.items() if v}}):
            found.append(f"{row.natural_id} text_kept")
    found.extend(f"{row.natural_id} {row.flag}" for row in conn.execute(text("""
                SELECT i.natural_id, f.flag
                FROM corpus.content_items i
                CROSS JOIN LATERAL (VALUES
                    ('has_transcript', i.has_transcript, EXISTS (
                        SELECT 1 FROM corpus.documents d
                        WHERE d.item_id = i.item_id AND d.kind = 'transcript'
                          AND d.supersedes_id IS NULL)),
                    ('has_gi', i.has_gi, EXISTS (
                        SELECT 1 FROM corpus.insights x WHERE x.item_id = i.item_id)),
                    ('has_kg', i.has_kg, EXISTS (
                        SELECT 1 FROM corpus.item_nodes n WHERE n.item_id = i.item_id))
                ) AS f(flag, stored, derived)
                WHERE i.content_type = 'podcast_episode' AND f.stored <> f.derived
                """)))
    return found


def select_checks(only: Sequence[str] | None) -> list[Check]:
    """``CHECKS`` in their order, or the named subset; a ``ValueError`` names an unknown one."""
    if not only:
        return list(CHECKS)
    unknown = [n for n in only if n not in NAMES]
    if unknown:
        raise ValueError(f"unknown check {', '.join(unknown)}; checks: {', '.join(NAMES)}")
    return [c for c in CHECKS if c.name in only]


def run_check(conn: Connection, check: Check) -> CheckResult:
    """Run one check's query on ``conn``: how many rows violate it, the first ``EXAMPLES`` of
    their ids by id, and the seconds it took."""
    started = time.monotonic()
    if check.guard is not None:
        check.guard(conn)
    if check.offenders is not None:
        ids = sorted(set(check.offenders(conn)))
        return CheckResult(check.name, len(ids), tuple(ids[:EXAMPLES]), time.monotonic() - started)
    rows = conn.execute(
        text(
            f"SELECT q.id, count(*) OVER () AS n FROM ({check.sql}) q "  # nosec B608
            f"ORDER BY q.id LIMIT {EXAMPLES}"
        ),
        dict(check.params()) if check.params else {},
    ).all()
    return CheckResult(
        check.name,
        int(rows[0].n) if rows else 0,
        tuple(str(r.id) for r in rows),
        time.monotonic() - started,
    )


def run_on_corpus_db(checks: Iterable[Check]) -> list[CheckResult]:
    """:func:`run_checks` on the corpus database the environment names (``CorpusSettings``), as
    corpus_ro reads (plan row 22 H4: the plane roles hold nothing in the corpus), with no statement
    timeout: a check reads whole tables."""
    from sqlalchemy import create_engine

    from podcast_scraper.db.engines import unbounded_connect_args
    from podcast_scraper.db.settings import CorpusSettings, normalize_url

    engine = create_engine(
        normalize_url(CorpusSettings.from_env().url),
        connect_args=unbounded_connect_args(read_only=True),
    )
    try:
        with engine.connect() as conn:
            return run_checks(conn, checks)
    finally:
        engine.dispose()


def run_checks(conn: Connection, checks: Iterable[Check]) -> list[CheckResult]:
    """Every check on ``conn``, in one read-only repeatable-read transaction: one snapshot, no write
    possible. ``conn`` must not have begun a transaction."""
    conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
    return [run_check(conn, c) for c in checks]
