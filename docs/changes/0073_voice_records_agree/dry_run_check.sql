-- 0073 step 6: the two counts the dry run did not match in §4, recounted. Read only.
begin read only;
\echo segments of the unnamed listed voices (raw + adfree): the per-voice writer leaves them NULL, the rule labels them
select count(*) from corpus.segments s join corpus.documents d on d.document_id = s.document_id
  and d.kind = 'transcript' and d.variant in ('raw', 'adfree') and d.supersedes_id is null
where (s.item_id, s.voice_id) in ((35, 'SPEAKER_03'), (2863, 'SPEAKER_02'), (3481, 'SPEAKER_06'), (3687, 'SPEAKER_03'));
\echo chunks holding a listed voice segment whose speaker_id differs from its after-state
\echo (named: its entity, Chris Odinet new; unnamed: none), including a NULL before
with lv(item_id, voice, after) as (values
  (35, 'SPEAKER_03', null::bigint), (2863, 'SPEAKER_02', null), (3481, 'SPEAKER_06', null),
  (1148, 'SPEAKER_01', 27618), (2893, 'SPEAKER_01', -1), (1403, 'SPEAKER_01', 32304),
  (3687, 'SPEAKER_03', null))
select k.item_id, count(distinct k.chunk_id) from corpus.search_chunks k
join corpus.segments s on s.document_id = k.document_id and s.seq between k.start_seq and k.end_seq
join lv on lv.item_id = s.item_id and lv.voice = s.voice_id
where s.speaker_id is distinct from lv.after group by 1 order by 1;
rollback;
