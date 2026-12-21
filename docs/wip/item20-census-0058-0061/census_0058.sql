-- Item 20 census, 0058's problem on rows: a quote (corpus.evidence) whose speaker disagrees with
-- the voice of its start segment (0058 record §1: the writer types the voice at the quote's start
-- from the stored segments; a typed voice gets no person, a person voice gets speaker_id).
-- The start segment is segments(item_id, document_id, seq = start_seq). Read-only.
set default_transaction_read_only = on;

with q as (
    select e.evidence_id, e.item_id, e.speaker_id as quote_person, ci.served = 1 as served,
           s.seq is not null as has_start, s.voice_type, s.speaker_id as voice_person
    from corpus.evidence e
    join corpus.content_items ci on ci.item_id = e.item_id
    left join corpus.segments s
        on s.item_id = e.item_id and s.document_id = e.document_id and s.seq = e.start_seq
),
c as (
    select *,
        case
            when not has_start then 'x_no_start_segment'
            when voice_type is not null and voice_person is null and quote_person is not null
                then 'a_person_on_a_typed_voice'
            when voice_person is not null and quote_person is not null
                 and quote_person <> voice_person then 'b_other_person_than_the_voice'
            when voice_person is not null and quote_person is null then 'c_person_voice_uncredited'
            when voice_type is null and voice_person is null then 'u_voice_label_unresolved'
            else 'ok'
        end as cls
    from q
)
select cls,
       count(*) filter (where served)                    as quotes_served,
       count(distinct item_id) filter (where served)     as items_served,
       count(*)                                          as quotes_all,
       count(distinct item_id)                           as items_all
from c group by cls order by cls;
