-- 0075 census (rebuild of withdrawn 0060) on a rows database: each served podcast insight's voice
-- flags against what the GI writer stamps from its first supporting quote (by ord, then evidence
-- id): `speaker_voice_type` the quote's adfree segment type (none for a named voice; `unknown` for
-- an untyped voice-id or null label), `surfaceable` false when that type is commercial, unknown or
-- unidentified. Read only. First run on m0068_measure, before 0073; the gating run is after 0074.
begin read only;
with ins as (
  select i.insight_id, i.item_id, i.speaker_voice_type ty0, i.surfaceable sf0, i.grounded, i.tier
  from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
    and ci.content_type = 'podcast_episode'),
fq as (
  select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq
  from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id
  join ins on ins.insight_id = su.insight_id
  order by su.insight_id, su.ord, e.evidence_id),
w as (
  select ins.*, fq.insight_id is not null quoted, s.speaker_label lab, s.voice_id,
    case when fq.insight_id is null then null
         when s.speaker_label is not null and s.speaker_label <> coalesce(s.voice_id, '') then s.voice_type
         else coalesce(s.voice_type, 'unknown') end ty1
  from ins left join fq using (insight_id)
  left join corpus.segments s on s.document_id = fq.document_id and s.seq = fq.start_seq)
select case when not quoted then 'no quote' else 'quoted' end q,
  coalesce(ty0, '-') || ' -> ' || coalesce(ty1, '-') k,
  count(*) insights,
  count(*) filter (where coalesce(ty1 in ('commercial', 'unknown', 'unidentified'), false) <> coalesce(sf0 is false, false)) surfaceable_differs
from w where ty0 is distinct from ty1 or (coalesce(ty1 in ('commercial', 'unknown', 'unidentified'), false) <> coalesce(sf0 is false, false))
group by 1, 2 order by 1, 3 desc;
select count(*) served_insights,
  count(*) filter (where i.speaker_voice_type is null) untyped
from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode';
\echo disagreements by ingest day from 2026-12-01: ingested_at is the pipeline day, created_at the insert
\echo (2026-12-08 for every episode the cut-over imported)
with ins as (
  select i.insight_id, i.item_id, i.speaker_voice_type ty0, i.surfaceable sf0,
    ci.ingested_at::date ingested, ci.created_at::date created
  from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
    and ci.content_type = 'podcast_episode' and ci.ingested_at >= '2026-12-01'),
fq as (
  select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq
  from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id
  join ins on ins.insight_id = su.insight_id
  order by su.insight_id, su.ord, e.evidence_id),
w as (
  select ins.*, case when fq.insight_id is null then null
    when s.speaker_label is not null and s.speaker_label <> coalesce(s.voice_id, '') then s.voice_type
    else coalesce(s.voice_type, 'unknown') end ty1
  from ins left join fq using (insight_id)
  left join corpus.segments s on s.document_id = fq.document_id and s.seq = fq.start_seq)
select ingested, min(created) created, count(*) insights, count(distinct item_id) episodes,
  count(*) filter (where ty0 is distinct from ty1
    or coalesce(ty1 in ('commercial', 'unknown', 'unidentified'), false) <> coalesce(sf0 is false, false)) disagreeing
from w group by 1 order by 1;
rollback;
