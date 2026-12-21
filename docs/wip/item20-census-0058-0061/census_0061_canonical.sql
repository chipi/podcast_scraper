-- The six entities census_0061_detail.sql names: is each the canonical of an entity a served item
-- names (an identity merge), so its outputs reach a served person after all? Read-only.
\set se '(select distinct entity_id from ( select ie.entity_id from corpus.item_entities ie join corpus.content_items c using (item_id) where c.served = 1 union all select n.entity_id from corpus.item_nodes n join corpus.content_items c using (item_id) where c.served = 1 union all select m.entity_id from corpus.insight_mentions m join corpus.content_items c using (item_id) where c.served = 1 union all select a.person_id from corpus.insight_attribution a join corpus.content_items c using (item_id) where c.served = 1 union all select e.speaker_id from corpus.evidence e join corpus.content_items c using (item_id) where c.served = 1 and e.speaker_id is not null ) x)'
begin transaction read only;

with se as materialized :se
select en.natural_id, en.canonical_id = en.entity_id as is_own_canonical, en.placeholder,
       (select count(*) from corpus.entities m where m.canonical_id = en.entity_id and m.entity_id <> en.entity_id) as members,
       (select count(*) from corpus.entities m join se s on s.entity_id = m.entity_id
         where m.canonical_id = en.entity_id) as served_members,
       (select count(*) from corpus.item_entities ie join corpus.content_items c using (item_id)
         where ie.entity_id = en.entity_id and c.served = 0) as unserved_item_rows
from corpus.entities en
where en.natural_id in ('person:alexander-altmann', 'person:city-hall', 'person:fanny-braun',
                        'person:negin-farsad', 'person:owen-zidar', 'person:anant-nageswaram')
order by 1;

rollback;
