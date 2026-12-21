begin read only;
with it as (select item_id from corpus.content_items where natural_id='1444846f-6c88-4173-8163-51bcc1004c10')
select 'item_entities', e.label, e.entity_id, ie.role, left(ie.edge_props::text,120) from corpus.item_entities ie join corpus.entities e on e.entity_id=ie.entity_id, it where ie.item_id=it.item_id and e.entity_id in (35493,27426)
union all select 'item_nodes', e.label, e.entity_id, null, left(n.props::text,160) from corpus.item_nodes n join corpus.entities e on e.entity_id=n.entity_id, it where n.item_id=it.item_id and e.entity_id in (35493,27426)
union all select 'person_roles', e.label, e.entity_id, pr.role, null from corpus.person_roles pr join corpus.entities e on e.entity_id=pr.person_id, it where pr.item_id=it.item_id
union all select 'evidence speakers', e.label, e.entity_id, count(*)::text, null from corpus.evidence ev join corpus.entities e on e.entity_id=ev.speaker_id, it where ev.item_id=it.item_id group by e.label, e.entity_id
union all select 'segments by voice', s.speaker_label, s.speaker_id, s.voice_id||' '||coalesce(s.speaker_role,'-'), count(*)::text from corpus.segments s join corpus.documents d on d.document_id=s.document_id and d.variant='raw', it where d.item_id=it.item_id group by s.speaker_label, s.speaker_id, s.voice_id, s.speaker_role;
rollback;
