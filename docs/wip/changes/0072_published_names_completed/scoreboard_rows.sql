-- The method's gating rows (CORPUS_CHANGE_METHOD.md §3) restated over rows, for a rows migration.
-- Provisional: the committed scoreboard (Common stages/quality/corpus_scoreboard.py) reads GI files
-- only. Population: insights of served podcast episodes. Read only.
begin read only;
with ins as (
  select i.insight_id, i.surfaceable, i.speaker_voice_type vt,
    (select s.speaker_label is not null and s.speaker_label <> coalesce(s.voice_id, '')
       from corpus.insight_support sp join corpus.evidence e on e.evidence_id=sp.evidence_id
       join corpus.segments s on s.item_id=i.item_id and s.document_id=e.document_id and s.seq=e.start_seq
       where sp.insight_id=i.insight_id order by sp.ord limit 1) first_quote_named
  from corpus.insights i join corpus.content_items c on c.item_id=i.item_id
  where c.served=1 and c.content_type='podcast_episode')
select 'insights (population)' k, count(*)::text v from ins
union all select 'S1 hidden, type unknown', count(*)::text from ins where surfaceable is false and vt='unknown'
union all select 'S1n named first quote, hidden as unknown/unidentified', count(*)::text from ins
  where first_quote_named and surfaceable is false and vt in ('unknown','unidentified')
union all select 'S1c contradictions (must be 0)', count(*)::text from ins
  where ((vt is null or vt='person') and surfaceable is false) or (vt='unknown' and surfaceable is not false)
union all select 'S2 hidden, '||coalesce(vt,'<none>'), count(*)::text from ins where surfaceable is false group by vt
union all select 'S12 quotes whose body slice is not their text', count(*)::text
  from (select s.document_id, string_agg(s.text, '' order by s.seq) body from corpus.segments s
        where s.document_id in (select distinct document_id from corpus.evidence) group by 1) b
  join corpus.evidence e on e.document_id=b.document_id
  join corpus.content_items c on c.item_id=e.item_id and c.served=1
  where e.char_start is not null and e.text <> substr(b.body, e.char_start + 1, e.char_end - e.char_start)
order by 1;
rollback;
