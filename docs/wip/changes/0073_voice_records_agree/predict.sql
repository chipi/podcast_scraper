-- 0073's prediction on m0068_measure, independent of the migration's code: restate its rules in
-- SQL over the dump and count what they write. Rolled back; temp tables only.
begin;
create temp table listed(ep text, voice text, old text, new text) on commit drop;
insert into listed values
  ('urn:bbc:podcast:m0032qlc', 'SPEAKER_03', 'Wiz', null),
  ('1_2766026', 'SPEAKER_02', 'World Economic Forum', null),
  ('https://feedhost.fm/cefd570ee736', 'SPEAKER_06', 'JPMorgan Chase', null),
  ('6eb845ef-3075-4858-9dbf-4dda8eca28fd', 'SPEAKER_01', 'David Clark)', 'David Clark'),
  ('cf679038-5568-486d-9d41-d083486d42ce', 'SPEAKER_01', 'Chris Orenay', 'Chris Odinet'),
  ('c9a0b23a-bca8-11f1-963d-9ba4b3b6b413', 'SPEAKER_01', 'William Dalrymple', 'William Dalrymple'),
  ('substack:post:194810752', 'SPEAKER_03', null, null);
create temp table lv on commit drop as
select ci.item_id, l.* from listed l join corpus.content_items ci on ci.natural_id = l.ep and ci.served = 1;
-- Served raw/adfree segments, and their state after: listed voices take the list's name (an
-- unnamed one its voice id, typed unknown; a named one untyped), then the rule.
create temp table sg on commit drop as
select s.item_id, s.document_id, d.variant, s.seq, s.voice_id, s.speaker_label lab0,
  s.voice_type typ0, lv.voice is not null listed, lv.new
from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.variant in ('raw', 'adfree') and d.supersedes_id is null
join corpus.content_items ci on ci.item_id = d.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode'
left join lv on lv.item_id = s.item_id and lv.voice = s.voice_id
where s.voice_id is not null;
alter table sg add column lab1 text, add column typ1 text;
update sg set lab1 = case when listed then new else lab0 end,
  typ1 = case when listed then (case when new is null then 'unknown' end) else typ0 end;
update sg set lab1 = coalesce(lab1, voice_id),
  typ1 = case when coalesce(lab1, voice_id) = voice_id then coalesce(typ1, 'unknown') else typ1 end;
\echo segments
select variant, count(*) filter (where listed) listed_voice_rows,
  count(*) filter (where not listed and lab0 is null) rule_label_to_voice,
  count(*) filter (where not listed and lab0 = voice_id and typ0 is null) rule_typed_unknown,
  count(*) filter (where lab0 is distinct from lab1 or typ0 is distinct from typ1) rows_changed_net,
  count(*) filter (where lab1 <> voice_id and typ1 is not null) after_named_typed,
  count(*) filter (where lab1 is null) after_null_label
from sg group by 1 order by 1;
-- Diagnostics after: each voice with segments (raw, else adfree) states its name and type.
create temp table st on commit drop as
with pick as (
  select item_id, voice_id, case when bool_or(variant = 'raw') then 'raw' else 'adfree' end v
  from sg group by 1, 2)
select sg.item_id, sg.voice_id voice,
  case when bool_and(lab1 = sg.voice_id) then null when count(distinct lab1) = 1 then min(lab1) end nm,
  case when bool_and(lab1 = sg.voice_id) then (case when count(distinct typ1) = 1 then min(typ1) end)
       when count(distinct lab1) = 1 then 'person' end ty
from sg join pick p on p.item_id = sg.item_id and p.voice_id = sg.voice_id and p.v = sg.variant
group by 1, 2;
create temp table dg on commit drop as
select c.item_id, v->>'voice' voice, v->>'resolved_name' nm, (v->>'named')::boolean named, v->>'voice_type' ty
from corpus.item_sidecars c join corpus.content_items ci on ci.item_id = c.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode'
cross join jsonb_array_elements(c.body->'voices') v where c.kind = 'speaker_diagnostics';
\echo diagnostics
select count(*) voices_changed, count(distinct dg.item_id) files_changed,
  count(*) filter (where st.ty = 'person' and dg.ty <> 'person') to_person,
  count(*) filter (where st.ty <> 'person' and dg.ty = 'person') from_person,
  count(*) filter (where dg.ty = 'unknown' and st.ty = 'commercial') unknown_to_commercial,
  count(*) filter (where st.ty is null) voices_left_disagreeing_segments
from dg join st using (item_id, voice)
where st.ty is not null and (
  (st.nm is not null and (lower(dg.nm) is distinct from lower(st.nm) or not dg.named or dg.ty is distinct from 'person'))
  or (st.nm is null and (dg.named or dg.nm is distinct from dg.voice or dg.ty is distinct from st.ty)));
\echo diagnostics voices whose name changes and type does not
select dg.item_id, dg.voice, dg.nm, st.nm, dg.ty from dg join st using (item_id, voice)
where st.ty is not null and dg.ty is not distinct from st.ty and (
  (st.nm is not null and (lower(dg.nm) is distinct from lower(st.nm) or not dg.named))
  or (st.nm is null and (dg.named or dg.nm is distinct from dg.voice)));
\copy (select dg.item_id, dg.voice, dg.nm, dg.named, dg.ty, st.nm, st.ty from dg join st using (item_id, voice) where st.ty is not null and (dg.ty is distinct from st.ty or (st.nm is not null and (lower(dg.nm) is distinct from lower(st.nm) or not dg.named)) or (st.nm is null and (dg.named or dg.nm is distinct from dg.voice))) order by 1, 2) to 'docs/wip/changes/0073_voice_records_agree/diagnostics_voices.tsv' with (format csv, delimiter E'\t', header)
select dg.ty || ' -> ' || st.ty k, count(*) from dg join st using (item_id, voice)
where st.ty is not null and dg.ty is distinct from st.ty group by 1 order by 2 desc;
rollback;
