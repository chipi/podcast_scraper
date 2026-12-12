-- Evidence for the reviewer verdict on two names 0057 sent to review: "David Clark)" and
-- "Chris Orenay". Per voice: the episode, its feed title, description, the speaker record, the
-- diagnostics voice, and the voice's first segments (raw). Read only.
begin;
create temp view v as
select distinct d.item_id, s.voice_id, s.speaker_label from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null and d.variant = 'raw'
where s.speaker_label in ('David Clark)', 'Chris Orenay');
\x on
select v.item_id, v.voice_id, v.speaker_label, ci.title, src.title feed, ci.published_at::date,
  left(ci.type_attrs->>'description', 1500) description, ci.type_attrs->'speakers' speakers,
  (select x from corpus.item_sidecars c, jsonb_array_elements(c.body->'voices') x
   where c.item_id = v.item_id and c.kind = 'speaker_diagnostics' and x->>'voice' = v.voice_id) diag
from v join corpus.content_items ci using (item_id) join corpus.sources src using (source_id);
\x off
select v.speaker_label, s.seq, s.start_ms, s.speaker_label lab, left(s.text, 300) from v
join corpus.documents d on d.item_id = v.item_id and d.kind = 'transcript' and d.supersedes_id is null
  and d.variant = 'raw'
join corpus.segments s on s.document_id = d.document_id
where s.seq < 40 order by 1, 2;
rollback;
