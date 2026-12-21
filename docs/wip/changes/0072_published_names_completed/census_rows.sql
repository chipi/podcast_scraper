-- Corpus-wide facts §3 and Not covered state, on m0068_measure. Read only.
begin read only;
-- Every evidence row and every search chunk is on the adfree variant.
select 'evidence by variant' k, d.variant, count(*) from corpus.evidence e
  join corpus.documents d on d.document_id=e.document_id group by 1, 2
union all
select 'search_chunks by variant', d.variant, count(*) from corpus.search_chunks k
  join corpus.documents d on d.document_id=k.document_id group by 1, 2
order by 1, 2;
-- Named raw segments without a type or a person link (the GI writer's rule), corpus-wide.
select count(*) segments, count(distinct d.item_id) items from corpus.segments s
  join corpus.documents d on d.document_id=s.document_id and d.kind='transcript' and d.variant='raw'
  and d.supersedes_id is null
where s.speaker_label is not null and s.speaker_label <> coalesce(s.voice_id, '')
  and s.voice_type is null and s.speaker_id is null;
rollback;
