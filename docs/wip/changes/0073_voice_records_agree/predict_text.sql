-- 0073's prediction, text part: the listed voices whose name changes have their turn prefix
-- ("Name:" at the text start or after a newline) rewritten. Per item and variant: segments whose
-- text changes, and evidence on adfree past such a prefix in the same segment or after it. Read only.
begin read only;
with lv(item_id, voice, old) as (values
  (35, 'SPEAKER_03', 'Wiz'), (2863, 'SPEAKER_02', 'World Economic Forum'),
  (3481, 'SPEAKER_06', 'JPMorgan Chase'), (1148, 'SPEAKER_01', 'David Clark)'),
  (2893, 'SPEAKER_01', 'Chris Orenay')),
hit as (
  select d.item_id, d.variant, d.document_id, s.seq
  from lv join corpus.documents d on d.item_id = lv.item_id and d.kind = 'transcript'
    and d.supersedes_id is null
  join corpus.segments s on s.document_id = d.document_id
  where (s.voice_id = lv.voice or d.variant = 'cleaned')
    and (s.text like lv.old || ':%' or position(E'\n' || lv.old || ':' in s.text) > 0))
select h.item_id, h.variant, count(*) segments_rewritten,
  (select count(*) from corpus.evidence e where e.document_id = h.document_id
     and e.end_seq >= min(h.seq)) evidence_at_or_after_first
from hit h group by h.item_id, h.variant, h.document_id order by 1, 2;
rollback;
