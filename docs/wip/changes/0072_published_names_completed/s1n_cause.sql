-- S1n's 7 (c9a0b23a): the episode is not in 0049's list; its voices' segment state on m0068_measure.
begin read only;
select s.voice_id, s.speaker_label, s.voice_type, s.speaker_id is null no_speaker_id, count(*) raw_segments
from corpus.content_items c
join corpus.documents d on d.item_id=c.item_id and d.kind='transcript' and d.variant='raw' and d.supersedes_id is null
join corpus.segments s on s.document_id=d.document_id
where c.natural_id='c9a0b23a-bca8-11f1-963d-9ba4b3b6b413'
group by 1, 2, 3, 4 order by 1;
select insight_id, speaker_voice_type, surfaceable, routing_tag from corpus.insights
where insight_id in (63251, 63252, 63253, 63254, 63255, 63256, 63258) order by 1;
rollback;
