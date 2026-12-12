-- 0073 §3: does a null-label segment's text name its voice by the voice id at a turn start (so the
-- label fix changes no text)? A turn prefix is "<label>:" after a newline or at the text start.
-- Read only.
begin read only;
select d.variant,
  count(*) null_label_segments,
  count(*) filter (where s.text ~ ('(^|\n)' || s.voice_id || ':')) prefix_voice_id,
  count(*) filter (where s.text ~ '(^|\n)[^\n:]{1,60}:' and s.text !~ ('(^|\n)' || s.voice_id || ':')) other_prefix,
  count(*) filter (where s.text !~ '(^|\n)[^\n:]{1,60}:') no_prefix
from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null and d.variant in ('raw', 'adfree')
join corpus.content_items ci on ci.item_id = d.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode'
where s.voice_id is not null and s.speaker_label is null
group by 1;
\echo other_prefix samples
select d.variant, s.document_id, s.seq, s.voice_id, left(s.text, 120) from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null and d.variant in ('raw', 'adfree')
where s.voice_id is not null and s.speaker_label is null
  and s.text ~ '(^|\n)[^\n:]{1,60}:' and s.text !~ ('(^|\n)' || s.voice_id || ':') limit 8;
rollback;
