-- 0073: segment rows per class, and what search_chunks.speakers holds where labels are null.
-- Rolled back; temp tables only.
\i docs/wip/changes/0073_voice_records_agree/cls_build.sql
\echo segment rows by change (served, current raw and adfree)
select d.variant,
  count(*) filter (where s.speaker_label is null) null_label_to_voice_id,
  count(*) filter (where s.speaker_label is not null and s.speaker_label = s.voice_id
                   and s.voice_type is null) raw_label_no_type_to_unknown,
  count(*) filter (where s.speaker_label is not null and s.speaker_label <> s.voice_id
                   and s.speaker_label !~ '^SPEAKER_' and s.voice_type is not null) named_typed
from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null and d.variant in ('raw', 'adfree')
join corpus.content_items ci on ci.item_id = d.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode'
where s.voice_id is not null
group by 1;
\echo chunk speakers over null-label segments (adfree): sample
select k.document_id, k.start_seq, k.end_seq, k.speakers,
  (select array_agg(distinct coalesce(s.speaker_label, '<null>:' || s.voice_id)) from corpus.segments s
   where s.document_id = k.document_id and s.seq between k.start_seq and k.end_seq) seg_labels
from corpus.search_chunks k
where exists (select 1 from corpus.segments s where s.document_id = k.document_id
  and s.seq between k.start_seq and k.end_seq and s.speaker_label is null and s.voice_id is not null)
limit 5;
\echo insights whose voice type the segment type rule would change (adfree first quote)
select i.speaker_voice_type, count(*) from corpus.insights i
where i.speaker_voice_type is not null group by 1 order by 2 desc;
rollback;
