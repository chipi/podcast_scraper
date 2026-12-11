-- cf679038's two listed voices (0064 counted them; 0072 does not): their stored state on m0068_measure.
begin read only;
select s.voice_id, s.speaker_label, s.voice_type, count(*) raw_segments
from corpus.content_items c
join corpus.documents d on d.item_id=c.item_id and d.kind='transcript' and d.variant='raw' and d.supersedes_id is null
join corpus.segments s on s.document_id=d.document_id
where c.natural_id='cf679038-5568-486d-9d41-d083486d42ce' and s.voice_id in ('SPEAKER_00', 'SPEAKER_01')
group by 1, 2, 3 order by 1;
rollback;
