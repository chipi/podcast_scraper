-- 0073's prediction, chunks part (adfree): in the 5 items whose listed voice changes name, chunks
-- whose speakers change (a listed voice's segment speaker_id changes: the old person to the new
-- one, or to none) and chunks with a boundary offset past a rewritten prefix in its segment.
-- Read only.
begin read only;
with lv(item_id, voice, old, new_ent) as (values
  (35, 'SPEAKER_03', 'Wiz', null::bigint), (2863, 'SPEAKER_02', 'World Economic Forum', null),
  (3481, 'SPEAKER_06', 'JPMorgan Chase', null), (1148, 'SPEAKER_01', 'David Clark)', 27618),
  (2893, 'SPEAKER_01', 'Chris Orenay', -1)),
seg as (
  select s.item_id, s.document_id, s.seq, s.speaker_id, lv.new_ent, lv.old, s.text
  from lv join corpus.documents d on d.item_id = lv.item_id and d.kind = 'transcript'
    and d.variant = 'adfree' and d.supersedes_id is null
  join corpus.segments s on s.document_id = d.document_id and s.voice_id = lv.voice)
select k.item_id,
  count(*) filter (where exists (select 1 from seg where seg.document_id = k.document_id
    and seg.seq between k.start_seq and k.end_seq and seg.speaker_id is distinct from seg.new_ent
    and seg.speaker_id is not null)) speakers_may_change,
  count(*) filter (where exists (select 1 from seg where seg.document_id = k.document_id
    and ((seg.seq = k.start_seq and k.start_offset > 0) or (seg.seq = k.end_seq))
    and (seg.text like seg.old || ':%' or position(E'\n' || seg.old || ':' in seg.text) > 0))) offsets_may_move,
  count(*) chunks
from corpus.search_chunks k where k.item_id in (select item_id from lv) group by 1 order by 1;
rollback;
