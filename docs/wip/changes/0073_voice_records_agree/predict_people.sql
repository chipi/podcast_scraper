-- 0073's prediction, people part: the listed items' records and person rows as stored, to read
-- what 0072's per-voice writer changes (its rules, 0072 §3). Read only.
begin read only;
select ci.item_id, jsonb_path_query_array(ci.type_attrs->'speakers', '$[*] ? (@.voices != null).name') new_shape_names,
  (select jsonb_agg(e->>'name') from jsonb_array_elements(ci.type_attrs->'speakers') e) names,
  (select bool_or(e ? 'voices') from jsonb_array_elements(ci.type_attrs->'speakers') e) new_shape
from corpus.content_items ci where ci.item_id in (35, 2863, 3481, 1148, 2893, 1403, 3687) order by 1;
select pr.item_id, e.label, pr.role from corpus.person_roles pr join corpus.entities e on e.entity_id = pr.person_id
where pr.item_id in (35, 2863, 3481, 1148, 2893, 1403, 3687) order by 1, 2;
select ie.item_id, e.label, ie.role from corpus.item_entities ie join corpus.entities e on e.entity_id = ie.entity_id
where ie.item_id in (35, 2863, 3481, 1148, 2893, 1403, 3687) and e.type = 'person' order by 1, 2, 3;
rollback;
