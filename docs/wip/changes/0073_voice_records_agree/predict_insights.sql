-- 0073's prediction, insights part: insights whose first supporting quote (by ord, then evidence
-- id) starts on a listed voice's adfree segment, by stored type and surfaceability. Read only.
begin read only;
with lv(item_id, voice, new) as (values
  (35, 'SPEAKER_03', null), (2863, 'SPEAKER_02', null), (3481, 'SPEAKER_06', null),
  (1148, 'SPEAKER_01', 'David Clark'), (2893, 'SPEAKER_01', 'Chris Odinet'),
  (1403, 'SPEAKER_01', 'William Dalrymple'), (3687, 'SPEAKER_03', null)),
first_q as (
  select distinct on (su.insight_id) su.insight_id, e.document_id, e.start_seq, e.item_id, e.speaker_id
  from corpus.insight_support su join corpus.evidence e on e.evidence_id = su.evidence_id
  where e.item_id in (select item_id from lv)
  order by su.insight_id, su.ord, e.evidence_id)
select lv.item_id, lv.voice, coalesce(lv.new, '(unnamed)') new, i.speaker_voice_type,
  i.surfaceable, count(*), min(i.insight_id), max(i.insight_id)
from first_q f join corpus.insights i on i.insight_id = f.insight_id
join corpus.segments s on s.item_id = f.item_id and s.document_id = f.document_id and s.seq = f.start_seq
join lv on lv.item_id = s.item_id and lv.voice = s.voice_id
group by 1, 2, 3, 4, 5 order by 1, 2;
\echo entities of the new names
select n, (select entity_id from corpus.entities where natural_id = n)
from (values ('person:david-clark'), ('person:chris-odinet'), ('person:william-dalrymple')) v(n);
rollback;
