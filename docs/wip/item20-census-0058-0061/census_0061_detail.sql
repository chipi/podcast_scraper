-- Behind census_0061.sql's non-zero rows. Read-only.
\set se '(select distinct entity_id from ( select ie.entity_id from corpus.item_entities ie join corpus.content_items c using (item_id) where c.served = 1 union all select n.entity_id from corpus.item_nodes n join corpus.content_items c using (item_id) where c.served = 1 union all select m.entity_id from corpus.insight_mentions m join corpus.content_items c using (item_id) where c.served = 1 union all select a.person_id from corpus.insight_attribution a join corpus.content_items c using (item_id) where c.served = 1 union all select e.speaker_id from corpus.evidence e join corpus.content_items c using (item_id) where c.served = 1 and e.speaker_id is not null ) x)'
begin transaction read only;

-- a. Quote embeddings with no evidence row: does a migration's receipt name that quote?
with orphan as (
    select e.object_id from corpus.embeddings e
    left join corpus.evidence q on q.natural_id = e.object_id
    where e.kind = 'quote' and q.evidence_id is null
)
select 'a. orphan quote embeddings' as what, count(*) as n,
       count(*) filter (where exists (
           select 1 from corpus.migration_receipts r
           where r.target_table = 'evidence' and r.before ->> 'natural_id' = o.object_id
             and coalesce(r.after ->> 'natural_id', '') <> o.object_id)) as removed_or_renamed_by_a_receipt,
       min(o.object_id) as example
from orphan o;

with orphan as (
    select e.object_id from corpus.embeddings e
    left join corpus.evidence q on q.natural_id = e.object_id
    where e.kind = 'quote' and q.evidence_id is null
)
select 'a. by migration' as what, m.natural_id as migration,
       -- A delete's receipt stores after as a JSON null, which SQL "is null" never matches.
       case when jsonb_typeof(r.after) = 'null' then 'row removed' else 'natural_id changed' end as how,
       count(distinct o.object_id) as quotes
from orphan o
join corpus.migration_receipts r
    on r.target_table = 'evidence' and r.before ->> 'natural_id' = o.object_id
join corpus.corpus_migrations m on m.migration_id = r.migration_id
group by 2, 3 order by 2, 3;

-- b. Enrichment outputs and projections that name an entity no served item names.
with se as materialized :se
select 'b. enrichment_outputs:' || o.enricher_id as what, en.natural_id, en.label, en.type
from corpus.enrichment_outputs o
join corpus.enrichment_builds b on b.build_id = o.build_id and b.state = 'published'
join corpus.entities en on en.entity_id = o.entity_id
left join se s on s.entity_id = o.entity_id
where s.entity_id is null
order by 2;

with se as materialized :se,
pb as (select build_id from corpus.projection_builds where state = 'published')
select distinct 'b. projections' as what, en.natural_id, en.label, en.type,
       (select count(*) from corpus.item_entities ie where ie.entity_id = en.entity_id) as item_rows_any
from corpus.entity_item_counts x
join pb using (build_id)
join corpus.entities en on en.entity_id = x.entity_id
left join se s on s.entity_id = x.entity_id
where s.entity_id is null;

rollback;
