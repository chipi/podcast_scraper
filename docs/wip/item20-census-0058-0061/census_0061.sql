-- Item 20 census, 0061's problem on rows: derived outputs that name ids not served (0061 record
-- §1: enrichment outputs, insight clusters, search index rows; and the projections). Published
-- builds only (each table's build_id parent: enrichment_builds, cluster_builds, projection_builds).
-- An item is served when content_items.served = 1. An entity is served when a served item names it
-- (item_entities, item_nodes, insight_mentions, insight_attribution, or a quote's speaker_id). An insight or a
-- quote is served when its item is. Per output: rows naming an unserved id ("unserved"), rows
-- naming an id with no row ("no_row"), all rows ("total"). Read-only: one read-only transaction,
-- the served-entity set a psql variable each query interpolates.
\timing on
begin transaction read only;

\set se '(select distinct entity_id from ( select ie.entity_id from corpus.item_entities ie join corpus.content_items c using (item_id) where c.served = 1 union all select n.entity_id from corpus.item_nodes n join corpus.content_items c using (item_id) where c.served = 1 union all select m.entity_id from corpus.insight_mentions m join corpus.content_items c using (item_id) where c.served = 1 union all select a.person_id from corpus.insight_attribution a join corpus.content_items c using (item_id) where c.served = 1 union all select e.speaker_id from corpus.evidence e join corpus.content_items c using (item_id) where c.served = 1 and e.speaker_id is not null ) x)'
/* The set above, laid out:
    select distinct entity_id from (
        select ie.entity_id from corpus.item_entities ie
            join corpus.content_items c using (item_id) where c.served = 1
        union all select m.entity_id from corpus.insight_mentions m
            join corpus.content_items c using (item_id) where c.served = 1
        union all select a.person_id from corpus.insight_attribution a
            join corpus.content_items c using (item_id) where c.served = 1
        union all select e.speaker_id from corpus.evidence e
            join corpus.content_items c using (item_id) where c.served = 1 and e.speaker_id is not null
    ) x
*/

-- 1. Enrichment outputs, per enricher, by the item or entity each row names.
with se as materialized :se
select 'enrichment_outputs:' || o.enricher_id || case when o.item_id is not null then ' (item)' else ' (entity)' end as output,
       count(*) filter (where o.item_id is not null and c.served = 0
                        or o.entity_id is not null and en.entity_id is not null and s.entity_id is null) as unserved,
       count(*) filter (where o.item_id is not null and c.item_id is null
                        or o.entity_id is not null and en.entity_id is null) as no_row,
       count(*) as total
from corpus.enrichment_outputs o
join corpus.enrichment_builds b on b.build_id = o.build_id and b.state = 'published'
left join corpus.content_items c on c.item_id = o.item_id
left join corpus.entities en on en.entity_id = o.entity_id
left join se s on s.entity_id = o.entity_id
group by 1 order by 1;

-- 2. Entity pairs (enrichers' pair outputs).
with se as materialized :se
select 'entity_pairs:' || p.enricher_id as output,
       count(*) filter (where sa.entity_id is null or sb.entity_id is null) as unserved_either,
       count(*) as total
from corpus.entity_pairs p
join corpus.enrichment_builds b on b.build_id = p.build_id and b.state = 'published'
left join se sa on sa.entity_id = p.a
left join se sb on sb.entity_id = p.b
group by 1 order by 1;

-- 3. Insight clusters and topic clusters (the published cluster build).
with se as materialized :se
select 'cluster_members:' || cl.kind || case when m.insight_id is not null then ' (insight)' else ' (entity)' end as output,
       count(*) filter (where m.insight_id is not null and c.served = 0
                        or m.entity_id is not null and s.entity_id is null) as unserved,
       count(*) filter (where m.insight_id is not null and i.insight_id is null) as no_row,
       count(*) as total
from corpus.cluster_members m
join corpus.cluster_builds b on b.build_id = m.build_id and b.state = 'published'
join corpus.clusters cl on cl.build_id = m.build_id and cl.cluster_id = m.cluster_id
left join corpus.insights i on i.insight_id = m.insight_id
left join corpus.content_items c on c.item_id = i.item_id
left join se s on s.entity_id = m.entity_id
group by 1 order by 1;

select 'canonical_insight_members' as output,
       count(*) filter (where c.served = 0) as unserved,
       count(*) filter (where i.insight_id is null) as no_row,
       count(*) as total
from corpus.canonical_insight_members m
join corpus.cluster_builds b on b.build_id = m.build_id and b.state = 'published'
left join corpus.insights i on i.insight_id = m.insight_id
left join corpus.content_items c on c.item_id = i.item_id;

-- 4. The search index: chunks, embeddings (by the item behind each object), item fingerprints.
select 'search_chunks' as output,
       count(*) filter (where c.served = 0) as unserved,
       count(*) filter (where c.item_id is null) as no_row,
       count(*) as total
from corpus.search_chunks k left join corpus.content_items c on c.item_id = k.item_id;

select 'embeddings:' || e.kind as output,
       count(*) filter (where c.served = 0) as unserved,
       count(*) filter (where c.item_id is null) as no_row,
       count(*) as total
from corpus.embeddings e
left join corpus.insights i on e.kind = 'insight' and i.natural_id = e.object_id
left join corpus.evidence q on e.kind = 'quote' and q.natural_id = e.object_id
left join corpus.search_chunks k on e.kind = 'transcript' and k.natural_id = e.object_id
left join corpus.content_items c on c.item_id = coalesce(i.item_id, q.item_id, k.item_id)
    or (e.kind not in ('insight', 'quote', 'transcript')
        and c.natural_id = split_part(e.object_id, '#', 1))
where e.kind <> 'storyline'
group by 1 order by 1;

select 'index_fingerprints:item' as output,
       count(*) filter (where c.served = 0) as unserved,
       count(*) filter (where c.item_id is null) as no_row,
       count(*) as total
from corpus.index_fingerprints f left join corpus.content_items c on c.natural_id = f.object_id
where f.scope = 'item';

-- 5. Projections (the published projection build), by the entities each row names.
with se as materialized :se,
pb as (select build_id from corpus.projection_builds where state = 'published')
select output, count(*) filter (where unserved) as unserved, count(*) as total from (
    select 'entity_item_counts' as output, s.entity_id is null as unserved
        from corpus.entity_item_counts x left join se s using (entity_id) where x.build_id in (select build_id from pb)
    union all select 'entity_weeks', s.entity_id is null
        from corpus.entity_weeks x left join se s using (entity_id) where x.build_id in (select build_id from pb)
    union all select 'person_rankings', s.entity_id is null
        from corpus.person_rankings x left join se s using (entity_id) where x.build_id in (select build_id from pb)
    union all select 'topic_speakers', st.entity_id is null or sp.entity_id is null
        from corpus.topic_speakers x left join se st on st.entity_id = x.topic_id
        left join se sp on sp.entity_id = x.person_id where x.build_id in (select build_id from pb)
    union all select 'topic_relations', sa.entity_id is null or sb.entity_id is null
        from corpus.topic_relations x left join se sa on sa.entity_id = x.topic_a
        left join se sb on sb.entity_id = x.topic_b where x.build_id in (select build_id from pb)
) r group by 1 order by 1;

-- 6. entity_type_counts is written by 0070 (corpus_0035), so it is absent on the 12-11 dump: last,
-- on its own, where its error ends nothing else.
with se as materialized :se,
pb as (select build_id from corpus.projection_builds where state = 'published')
select 'entity_type_counts' as output, count(*) filter (where s.entity_id is null) as unserved, count(*) as total
from corpus.entity_type_counts x left join se s using (entity_id) where x.build_id in (select build_id from pb);

rollback;
