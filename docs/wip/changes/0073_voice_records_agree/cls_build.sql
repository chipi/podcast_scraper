begin;
create temp table seg as
select d.item_id, d.variant, s.voice_id voice,
       count(*) n, count(*) filter (where s.speaker_label is null) null_label,
       array_agg(distinct s.speaker_label) filter (where s.speaker_label is not null) labels,
       array_agg(distinct coalesce(s.voice_type, '-')) types
from corpus.segments s
join corpus.documents d on d.document_id = s.document_id and d.kind = 'transcript'
  and d.supersedes_id is null
join corpus.content_items ci on ci.item_id = d.item_id and ci.content_type = 'podcast_episode'
  and ci.served = 1
where s.voice_id is not null
group by 1, 2, 3;
create temp table diag as
select c.item_id, v->>'voice' voice, v->>'resolved_name' name, (v->>'named')::boolean named,
       v->>'voice_type' vtype
from corpus.item_sidecars c
join corpus.content_items ci on ci.item_id = c.item_id and ci.served = 1
  and ci.content_type = 'podcast_episode'
cross join jsonb_array_elements(c.body->'voices') v
where c.kind = 'speaker_diagnostics';
create temp table placed as
select ci.item_id, vv voice, sp->>'name' name, (sp->>'placed')::boolean placed
from corpus.content_items ci
cross join jsonb_array_elements(ci.type_attrs->'speakers') sp
cross join jsonb_array_elements_text(sp->'voices') vv
where ci.served = 1 and ci.content_type = 'podcast_episode';
select 'served episodes' k, count(*) from corpus.content_items
  where served = 1 and content_type = 'podcast_episode'
union all select 'segment voices by variant: ' || variant, count(*) from seg group by variant
union all select 'diagnostics voices', count(*) from diag
union all select 'placed voices', count(*) from placed
union all select 'voices in two speaker entries', count(*) from (select item_id, voice from placed group by 1, 2 having count(*) > 1) t
union all select 'diagnostics voices listed twice', count(*) from (select item_id, voice from diag group by 1, 2 having count(*) > 1) t;
-- The voice key across records.
create temp table v as
select item_id, voice from diag union select item_id, voice from seg
union select item_id, voice from placed;
create temp table cls as
select v.item_id, v.voice,
  d.voice is not null has_diag, d.name dname, d.named, d.vtype,
  r.labels rlabels, r.types rtypes, r.null_label rnull, r.n rn,
  a.labels alabels, a.types atypes, a.null_label anull, a.n an,
  c.labels clabels, c.types ctypes,
  p.name pname, p.placed
from v
left join diag d using (item_id, voice)
left join seg r on r.item_id = v.item_id and r.voice = v.voice and r.variant = 'raw'
left join seg a on a.item_id = v.item_id and a.voice = v.voice and a.variant = 'adfree'
left join seg c on c.item_id = v.item_id and c.voice = v.voice and c.variant = 'cleaned'
left join placed p on p.item_id = v.item_id and p.voice = v.voice;
