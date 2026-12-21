-- 0073, database's question 2026-12-12: where two voices of one served document carried one name,
-- a turn's "Name: " prefix is only on its first segment, so a later segment of the OTHER voice in
-- that turn shows under the first voice's name in the joined text once the two names differ.
-- Item 74 first (ingestion's example), then the count over every served adfree transcript.
\echo item 74, the segments around each voice change with no prefix
with s as (
  select d.item_id, s.seq, s.voice_id, s.speaker_label, left(s.text, 60) as head,
         s.text ~ '^\s*[^:\n]{1,80}:\s' as has_prefix,
         lag(s.voice_id) over (partition by s.document_id order by s.seq) as prev_voice,
         lag(s.speaker_label) over (partition by s.document_id order by s.seq) as prev_label
  from corpus.segments s join corpus.documents d on d.document_id = s.document_id
  where d.item_id = 74 and d.variant = 'adfree')
select seq, voice_id, speaker_label, prev_voice, prev_label, has_prefix, head
from s where voice_id is distinct from prev_voice and not has_prefix
order by seq limit 12;

\echo every served adfree transcript: a voice change with no prefix where the labels now differ
with s as (
  select d.item_id, s.document_id, s.seq, s.voice_id, s.speaker_label,
         s.text ~ '^\s*[^:\n]{1,80}:\s' as has_prefix,
         lag(s.voice_id) over (partition by s.document_id order by s.seq) as prev_voice,
         lag(s.speaker_label) over (partition by s.document_id order by s.seq) as prev_label
  from corpus.segments s
  join corpus.documents d on d.document_id = s.document_id and d.variant = 'adfree'
  join corpus.content_items c on c.item_id = d.item_id and c.served = 1)
select count(*) as boundaries, count(distinct item_id) as items
from s
where prev_voice is not null and voice_id is distinct from prev_voice and not has_prefix
  and speaker_label is distinct from prev_label;
