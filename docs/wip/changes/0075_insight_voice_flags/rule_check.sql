-- 0075 §5 condition 3: where predict.sql's restatement (label NULL or equal to voice_id ->
-- coalesce(type, 'unknown')) and the writer's own (gi/pipeline.py _voice_type_for_char_range:
-- the segment's type, else 'unknown' for a raw label - speaker_NN or unknown_guest_N, the
-- is_raw_speaker_label regexes - else none) differ, over each served podcast insight's first
-- quote segment. Read only.
begin read only;
with fq as (
  select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq
  from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id
  join corpus.insights i on i.insight_id = su.insight_id
  join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
    and ci.content_type = 'podcast_episode'
  order by su.insight_id, su.ord, e.evidence_id),
s as (
  select fq.insight_id, g.speaker_label lab, g.voice_id, g.voice_type,
    case when g.speaker_label is not null and g.speaker_label <> coalesce(g.voice_id, '') then g.voice_type
         else coalesce(g.voice_type, 'unknown') end mine,
    case when g.voice_type is not null then g.voice_type
         when g.speaker_label ~* '^\s*speaker[\s_\-]*\d+\s*$'
           or g.speaker_label ~* '^\s*unknown[\s_\-]*guest[\s_\-]*\d+\s*$' then 'unknown' end writer
  from fq join corpus.segments g on g.document_id = fq.document_id and g.seq = fq.start_seq)
select case when lab is null then 'label null'
            when lab = coalesce(voice_id, '') then 'label = voice_id'
            when writer = 'unknown' and voice_type is null then 'raw label <> voice_id'
            else 'named' end shape,
  coalesce(mine, '-') mine, coalesce(writer, '-') writer, count(*)
from s where mine is distinct from writer group by 1, 2, 3 order by 4 desc;
with fq as (
  select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq
  from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id
  join corpus.insights i on i.insight_id = su.insight_id
  join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
    and ci.content_type = 'podcast_episode'
  order by su.insight_id, su.ord, e.evidence_id),
s as (
  select fq.insight_id, g.speaker_label lab, g.voice_id, g.voice_type,
    case when g.speaker_label is not null and g.speaker_label <> coalesce(g.voice_id, '') then g.voice_type
         else coalesce(g.voice_type, 'unknown') end mine,
    case when g.voice_type is not null then g.voice_type
         when g.speaker_label ~* '^\s*speaker[\s_\-]*\d+\s*$'
           or g.speaker_label ~* '^\s*unknown[\s_\-]*guest[\s_\-]*\d+\s*$' then 'unknown' end writer
  from fq join corpus.segments g on g.document_id = fq.document_id and g.seq = fq.start_seq)
select count(*) first_quote_segments, count(*) filter (where voice_type is null) untyped,
  count(*) filter (where lab is null) label_null,
  count(*) filter (where lab = coalesce(voice_id, '')) label_is_voice,
  count(*) filter (where mine is distinct from writer) differ
from s;
rollback;
