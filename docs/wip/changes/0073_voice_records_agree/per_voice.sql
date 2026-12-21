-- 0073: the voices whose name surfaces the per-voice writer must write: (i) a named raw label
-- with a typed segment in raw or adfree; (ii) a new-shape speaker record that does not place the
-- voice's segment name (or places a name the segments do not carry). Rolled back; temp only.
\i docs/wip/changes/0073_voice_records_agree/cls_build.sql
create temp table typed as
select distinct d.item_id, s.voice_id voice from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null and d.variant in ('raw', 'adfree')
join corpus.content_items ci on ci.item_id = d.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode'
where s.speaker_label is not null and s.speaker_label <> s.voice_id and s.voice_type is not null;
create temp table newshape as select item_id from corpus.content_items
  where served = 1 and content_type = 'podcast_episode'
  and exists (select 1 from jsonb_array_elements(type_attrs->'speakers') e where e ? 'voices');
select 'i typed named' cls, c.item_id, ci.natural_id, c.voice, c.rlabels, c.rtypes, c.atypes,
  c.pname, (select entity_id from corpus.entities where natural_id = 'person:' || lower(regexp_replace(c.rlabels[1], '[^A-Za-z0-9]+', '-', 'g'))) ent
from cls c join typed t using (item_id, voice) join corpus.content_items ci using (item_id)
union all
select 'ii record', c.item_id, ci.natural_id, c.voice, c.rlabels, c.rtypes, c.atypes, c.pname, null
from cls c join newshape n using (item_id) join corpus.content_items ci using (item_id)
where c.rn is not null and (
  (c.placed and c.rlabels is distinct from array[c.pname])
  or (c.pname is null and cardinality(c.rlabels) = 1 and c.rlabels[1] <> c.voice))
order by 1, 2;
rollback;
