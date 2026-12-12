-- predict.sql up to its view (read by effects.sql). 0075 §4 prediction, independent of the migration's code: per served podcast insight, the
-- writer's flags from its first quote (census.sql's rule) and the routing_tag and salience Common's
-- _apply_route_and_tag gives them (tier <= 0 drop; shown and tier >= 2 surface; else connect;
-- salience min(1, tier/3*0.7 + 0.2 grounded + 0.1 shown), 4 places; shown = surfaceable not false;
-- only for an insight with a tier). Counts the rows that change and how. Rolled back.
begin; -- temp view only; rolled back
create temp view w as
with ins as (
  select i.insight_id, i.item_id, i.speaker_voice_type ty0, i.surfaceable sf0, i.grounded,
    i.tier, i.routing_tag rt0, i.salience sal0
  from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
    and ci.content_type = 'podcast_episode'),
fq as (
  select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq
  from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id
  join ins on ins.insight_id = su.insight_id
  order by su.insight_id, su.ord, e.evidence_id),
t as (
  select ins.*, fq.insight_id is not null quoted,
    case when fq.insight_id is null then null
         when s.speaker_label is not null and s.speaker_label <> coalesce(s.voice_id, '') then s.voice_type
         else coalesce(s.voice_type, 'unknown') end ty1
  from ins left join fq using (insight_id)
  left join corpus.segments s on s.document_id = fq.document_id and s.seq = fq.start_seq),
f as (
  select t.*, case when ty1 in ('commercial', 'unknown', 'unidentified') then false end sf1
  from t),
r as (
  select f.*,
    case when tier is null then rt0
         when tier <= 0 then 'drop' when sf1 is distinct from false and tier >= 2 then 'surface'
         else 'connect' end rt1,
    case when tier is null then round(sal0::numeric, 4)
         else round(least(1.0, (tier / 3.0) * 0.7 + (case when grounded then 0.2 else 0 end)
           + (case when sf1 is distinct from false then 0.1 else 0 end))::numeric, 4) end sal1
  from f)
select * from r;
