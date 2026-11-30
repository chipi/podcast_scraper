"""The corpus consistency checks behind ``podcast_scraper db check-corpus`` (CRFC-005 §3.2/§3.4).

One assertion per invariant, as data: a name, why it holds, and a query that returns the offending
rows as one text column, ``id``. A consistent corpus returns no row from any of them. Adding a check
is adding one entry to :data:`CHECKS`.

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

#: Examples printed per failing check.
EXAMPLES = 5


@dataclass(frozen=True)
class Check:
    """One invariant: its name, why it holds, and the query for its violations."""

    name: str
    why: str
    #: Offending rows, one text column named ``id``; distinct per offender.
    sql: str
    #: The query's bind parameters, read when it runs: facts that live in code, not in rows.
    params: Optional[Callable[[], Mapping[str, Any]]] = None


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
        "item_cards_copies",
        "item_cards columns copied from the item (title, published_at, duration_s, has_gi, "
        "has_kg, has_moments, withheld, unusable) and from its source (source_title) equal them",
        """
        SELECT i.natural_id AS id
        FROM corpus.item_cards c
        JOIN corpus.content_items i ON i.item_id = c.item_id
        JOIN corpus.sources s ON s.source_id = i.source_id
        WHERE c.title <> i.title
           OR c.source_title <> s.title
           OR c.published_at IS DISTINCT FROM i.published_at
           OR c.duration_s IS DISTINCT FROM i.duration_s
           OR c.has_gi <> i.has_gi
           OR c.has_kg <> i.has_kg
           OR c.has_moments <> i.has_moments
           OR c.withheld <> i.withheld
           OR c.unusable <> i.unusable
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
        "kind or scope keys to, and nli_scores.insight_a / insight_b name an insight",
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
                SELECT 1 FROM corpus.content_items x WHERE x.natural_id = m.object_id))
           OR (m.kind = 'summary' AND NOT EXISTS (
                SELECT 1 FROM corpus.content_items x
                WHERE x.natural_id = substring(m.object_id FROM '^(.*)#[^#]*$')))
           OR (m.kind IN ('kg_topic', 'kg_entity') AND (
                NOT EXISTS (SELECT 1 FROM corpus.content_items x
                            WHERE x.natural_id = substring(m.object_id FROM '^(.*)#[^#]*$'))
                OR NOT EXISTS (SELECT 1 FROM corpus.entities x
                               WHERE x.natural_id = substring(m.object_id FROM '#([^#]*)$'))))
           OR (m.kind = 'storyline' AND NOT EXISTS (
                SELECT 1 FROM corpus.cluster_ids x WHERE x.natural_id = m.object_id))
        UNION ALL
        SELECT 'index_fingerprints ' || f.scope || ' ' || f.object_id
        FROM corpus.index_fingerprints f
        WHERE (f.scope = 'item' AND NOT EXISTS (
                SELECT 1 FROM corpus.content_items x WHERE x.natural_id = f.object_id))
           OR (f.scope = 'storyline' AND NOT EXISTS (
                SELECT 1 FROM corpus.cluster_ids x WHERE x.natural_id = f.object_id))
        UNION ALL
        SELECT 'nli_scores ' || n.insight_a || ' ' || n.insight_b
        FROM corpus.nli_scores n
        WHERE NOT EXISTS (SELECT 1 FROM corpus.insights x WHERE x.natural_id = n.insight_a)
           OR NOT EXISTS (SELECT 1 FROM corpus.insights x WHERE x.natural_id = n.insight_b)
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
)

NAMES = tuple(c.name for c in CHECKS)


def _registry_ids() -> list[str]:
    from podcast_scraper.publishers import load_registry

    return [p.id for p in load_registry().publishers]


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


def run_checks(conn: Connection, checks: Iterable[Check]) -> list[CheckResult]:
    """Every check on ``conn``, in one read-only repeatable-read transaction: one snapshot, no write
    possible. ``conn`` must not have begun a transaction."""
    conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
    return [run_check(conn, c) for c in checks]
