-- 0075: served podcast insights whose first quote (insight_support.ord, then evidence id) has no
-- segment row at its start_seq. predict.sql (left join, coalesce to 'unknown') and the migration
-- (label and type None, so no type) would disagree on such a row; this counts them.
with fq as (
  select distinct on (s.insight_id) s.insight_id, e.document_id, e.start_seq
  from corpus.insight_support s
  join corpus.evidence e using (evidence_id)
  order by s.insight_id, s.ord, s.evidence_id)
select count(*) as quoted_insights,
       count(*) filter (where seg.seq is null) as quoted_with_no_segment
from corpus.insights i
join corpus.content_items c on c.item_id = i.item_id and c.served = 1 and c.content_type = 'podcast_episode'
join fq on fq.insight_id = i.insight_id
left join corpus.segments seg on seg.document_id = fq.document_id and seg.seq = fq.start_seq;
