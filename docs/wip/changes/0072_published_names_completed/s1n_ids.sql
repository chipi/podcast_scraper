-- S1n's insights by id on m0068_measure, with scoreboard_rows.sql's definition: hidden as unknown or
-- unidentified while the first quote's segment carries a name. Read only.
begin read only;
with ins as (
  select i.insight_id, i.item_id, i.surfaceable, i.speaker_voice_type vt, f.speaker_label lbl, f.voice_id vid
  from corpus.insights i join corpus.content_items c on c.item_id=i.item_id
  left join lateral (select s.speaker_label, s.voice_id from corpus.insight_support sp
      join corpus.evidence e on e.evidence_id=sp.evidence_id
      join corpus.segments s on s.item_id=i.item_id and s.document_id=e.document_id and s.seq=e.start_seq
      where sp.insight_id=i.insight_id order by sp.ord limit 1) f on true
  where c.served=1 and c.content_type='podcast_episode')
select c.natural_id episode, ins.vid voice, ins.lbl label, ins.vt, ins.insight_id
from ins join corpus.content_items c on c.item_id=ins.item_id
where ins.lbl is not null and ins.lbl <> coalesce(ins.vid, '') and ins.surfaceable is false
  and ins.vt in ('unknown', 'unidentified')
order by 1, 5;
rollback;
