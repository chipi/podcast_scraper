-- Class M (raw labelled with a name, no speakers entry holds the voice): is the name in the
-- speakers record under another voice, without voices, or absent? Rolled back; temp tables only.
\i docs/wip/changes/0073_voice_records_agree/cls_build.sql
create temp table m as select item_id, voice, rlabels[1] label, named, vtype from cls
  where pname is null and rn is not null and cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_';
select case
  when sp is null then 'name not in speakers'
  when not sp ? 'voices' then 'name in speakers, entry predates voices and placed (old shape)'
  when jsonb_array_length(sp->'voices') = 0 then 'name in speakers, no voices, placed=' || (sp->>'placed')
  else 'name in speakers under other voices' end k, count(*), count(distinct m.item_id)
from m left join lateral (
  select s sp from corpus.content_items ci, jsonb_array_elements(ci.type_attrs->'speakers') s
  where ci.item_id = m.item_id and s->>'name' = m.label limit 1) x on true
group by 1 order by 2 desc;
select (ci.type_attrs->'speakers'->0 ? 'voices') has_voices, count(*) from corpus.content_items ci
  where ci.served = 1 and ci.content_type = 'podcast_episode' and jsonb_array_length(ci.type_attrs->'speakers') > 0 group by 1;
rollback;
