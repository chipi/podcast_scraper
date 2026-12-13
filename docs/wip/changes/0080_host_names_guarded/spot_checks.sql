-- 0080's step-8 spot checks, read-only, on a copy with 0080 applied (c0080_dry). psql -f spot_checks.sql
set transaction read only;
\echo '1. item 280 SPEAKER_01: labels by variant, turn prefixes, quote speakers'
select d.variant, s.speaker_label, s.voice_type, count(*) as segs,
       sum((s.text ~ '(^|\n)Tom Holland:')::int) as tom_prefix,
       sum((s.text ~ '(^|\n)Dominic Sandbrook:')::int) as dominic_prefix
from corpus.segments s join corpus.documents d using (item_id, document_id)
where s.item_id=280 and s.voice_id='SPEAKER_01' and d.supersedes_id is null group by 1, 2, 3 order by 1;
select x.label as quote_speaker, count(*) from corpus.evidence e
join corpus.segments s on s.item_id=e.item_id and s.document_id=e.document_id and s.seq=e.start_seq
left join corpus.entities x on x.entity_id=e.speaker_id
where e.item_id=280 and s.voice_id='SPEAKER_01' group by 1;
\echo '2. item 1641 (swap): raw labels of SPEAKER_02/03; cleaned prefixes by label'
select s.voice_id, s.speaker_label, count(*) from corpus.segments s join corpus.documents d using (item_id, document_id)
where s.item_id=1641 and d.variant='raw' and d.supersedes_id is null and s.voice_id in ('SPEAKER_02','SPEAKER_03')
group by 1, 2 order by 1;
select m[1] as cleaned_prefix, count(*) from corpus.segments s join corpus.documents d using (item_id, document_id),
  regexp_matches(s.text, '(?:^|\n)([^\n:]{1,60}):', 'g') as m
where s.item_id=1641 and d.variant='cleaned' and d.supersedes_id is null group by 1 order by 2 desc limit 6;
\echo '3. item 3216 SPEAKER_04: label/type; Jeremy Au role; insights first quoted on it'
select d.variant, s.speaker_label, s.voice_type, count(*) from corpus.segments s join corpus.documents d using (item_id, document_id)
where s.item_id=3216 and s.voice_id='SPEAKER_04' and d.variant in ('raw','adfree') and d.supersedes_id is null group by 1, 2, 3;
select e.label, pr.role from corpus.person_roles pr join corpus.entities e on e.entity_id=pr.person_id
where pr.item_id=3216 and e.label='Jeremy Au';
select i.speaker_voice_type, i.surfaceable, count(*) from corpus.insights i
join lateral (select sp.evidence_id from corpus.insight_support sp where sp.insight_id=i.insight_id order by sp.ord limit 1) f on true
join corpus.evidence e on e.evidence_id=f.evidence_id
join corpus.segments s on s.item_id=e.item_id and s.document_id=e.document_id and s.seq=e.start_seq
where i.item_id=3216 and s.voice_id='SPEAKER_04' group by 1, 2;
\echo '4. item 2312: SPEAKER_04/05/09 labels and roles; David Gelles person role and edge'
select s.voice_id, s.speaker_label, s.speaker_role, count(*) from corpus.segments s join corpus.documents d using (item_id, document_id)
where s.item_id=2312 and d.variant='raw' and d.supersedes_id is null and s.voice_id in ('SPEAKER_04','SPEAKER_05','SPEAKER_09')
group by 1, 2, 3 order by 1;
select e.label, pr.role from corpus.person_roles pr join corpus.entities e on e.entity_id=pr.person_id
where pr.item_id=2312 and e.label in ('David Gelles','Michael Barbaro') order by 1;
select e.label, ie.edge_props from corpus.item_entities ie join corpus.entities e on e.entity_id=ie.entity_id
where ie.item_id=2312 and ie.role='contributes_to' and e.label in ('David Gelles','Michael Barbaro') order by 1;
\echo '5. item 282: Tom Holland node, role, edge; Dominic Sandbrook (known host) role and edge'
select e.label, (select string_agg(role, ',') from corpus.person_roles where item_id=282 and person_id=e.entity_id) as roles,
       exists(select 1 from corpus.item_nodes where item_id=282 and entity_id=e.entity_id) as node,
       exists(select 1 from corpus.item_entities where item_id=282 and entity_id=e.entity_id and role='contributes_to') as contributes
from corpus.entities e where e.label in ('Tom Holland','Dominic Sandbrook') and e.type='person' order by 1;
