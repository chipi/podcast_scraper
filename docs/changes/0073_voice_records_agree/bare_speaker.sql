-- 0073 §3: transcript bodies whose turn prefix is a bare "SPEAKER:" (no voice id), by variant,
-- with the labels their segments carry. Read only.
begin read only;
select d.variant, count(distinct d.document_id) documents, count(distinct d.item_id) items,
  count(*) segments,
  count(*) filter (where s.speaker_label is null) null_label,
  count(*) filter (where s.speaker_label ~ '^SPEAKER_') voice_id_label,
  count(*) filter (where s.speaker_label !~ '^SPEAKER_') named_label
from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null
join corpus.content_items ci on ci.item_id = d.item_id and ci.served = 1
where s.text ~ '(^|\n)SPEAKER:'
group by 1;
select d.item_id, ci.title, d.variant, count(*) from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null
join corpus.content_items ci on ci.item_id = d.item_id and ci.served = 1
where s.text ~ '(^|\n)SPEAKER:' group by 1, 2, 3 order by 1, 3;
rollback;
