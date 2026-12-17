-- The items behind census_0058.sql's classes a and b: per item, its source, the start voice's
-- type and the count of quotes. Read-only.
set default_transaction_read_only = on;

select ci.natural_id, src.natural_id as source,
       case when s.voice_type is not null and s.speaker_id is null then 'a_typed:' || s.voice_type
            else 'b_other_person' end as cls,
       count(*) as quotes
from corpus.evidence e
join corpus.content_items ci on ci.item_id = e.item_id
join corpus.sources src on src.source_id = ci.source_id
join corpus.segments s
    on s.item_id = e.item_id and s.document_id = e.document_id and s.seq = e.start_seq
where e.speaker_id is not null
  and ((s.voice_type is not null and s.speaker_id is null)
       or (s.speaker_id is not null and s.speaker_id <> e.speaker_id))
group by 1, 2, 3 order by 1, 3;
