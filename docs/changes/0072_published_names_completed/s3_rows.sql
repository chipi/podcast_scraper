-- S3 over rows (CORPUS_CHANGE_METHOD.md §3, provisional): hidden `unidentified` insights whose
-- first quote's raw voice holds at least 30% of the episode's talk (diagnostics talk_time_s; the
-- denominator includes ad voices). The voice is found by the first quote's segment, never by a name.
-- Also: which of 0072's 15 shown-again insights (insight_trades.tsv) are in S3 today.
begin read only;
with fq as (
  select i.insight_id, i.item_id, i.surfaceable, i.speaker_voice_type vt,
    (select s.voice_id from corpus.insight_support sp join corpus.evidence e on e.evidence_id=sp.evidence_id
       join corpus.segments s on s.item_id=i.item_id and s.document_id=e.document_id and s.seq=e.start_seq
       where sp.insight_id=i.insight_id order by sp.ord limit 1) voice
  from corpus.insights i join corpus.content_items c on c.item_id=i.item_id
  where c.served=1 and c.content_type='podcast_episode' and i.surfaceable is false and i.speaker_voice_type='unidentified'),
talk as (
  select sc.item_id, v->>'voice' voice, (v->>'talk_time_s')::float t,
         sum((v->>'talk_time_s')::float) over (partition by sc.item_id) total
  from corpus.item_sidecars sc, jsonb_array_elements(sc.body->'voices') v where sc.kind='speaker_diagnostics'),
s3 as (
  select fq.* from fq join talk on talk.item_id=fq.item_id and talk.voice=fq.voice
  where talk.total > 0 and talk.t / talk.total >= 0.30)
select 'S3 hidden unidentified on a voice >= 30% of talk' k, count(*)::text v from s3
union all select 'S3 population gap: first quote voice not found in diagnostics', count(*)::text
  from fq where not exists (select 1 from talk where talk.item_id=fq.item_id and talk.voice=fq.voice)
union all select 'of the 15 shown-again insights, in S3 today', count(*)::text from s3 where insight_id in (IDS);
rollback;
