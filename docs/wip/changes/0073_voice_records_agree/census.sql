-- 0073 census on m0068_measure (prod's 2026-12-11 dump): per (served podcast episode, voice), do
-- the voice's records on rows agree? 0057's invariant restated over rows: the speaker_diagnostics
-- sidecar's voices[] (name, type), the segments of each current transcript variant (label, type)
-- and the placed type_attrs.speakers entry (name). Writes only temp tables; rolled back.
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
\echo '-- checks (voices / episodes)'
select k, count(*) voices, count(distinct item_id) episodes from (
  select item_id, 'A no diagnostics voice' k from cls where not has_diag
  union all select item_id, 'B diagnostics voice, no segments in any variant' from cls
    where has_diag and rn is null and an is null
  union all select item_id, 'C raw and adfree labels differ' from cls
    where rn is not null and an is not null and rlabels is distinct from alabels
  union all select item_id, 'D raw and adfree types differ' from cls
    where rn is not null and an is not null and rtypes is distinct from atypes
  union all select item_id, 'E more than one label in a variant' from cls
    where cardinality(rlabels) > 1 or cardinality(alabels) > 1
  union all select item_id, 'F more than one type in a variant' from cls
    where cardinality(rtypes) > 1 or cardinality(atypes) > 1
  union all select item_id, 'G null labels in raw' from cls where rnull > 0
  union all select item_id, 'H diagnostics named, raw label is not that name' from cls
    where named and rn is not null and rlabels is distinct from array[dname]
  union all select item_id, 'I diagnostics type <> raw segment type' from cls
    where rn is not null and vtype is not null and rtypes is distinct from array[case when vtype = 'person' then '-' else vtype end]
  union all select item_id, 'J named voice typed non-person (diagnostics)' from cls
    where named and vtype <> 'person'
  union all select item_id, 'K unnamed voice typed person (diagnostics)' from cls
    where named is false and vtype = 'person'
  union all select item_id, 'L placed name <> raw label' from cls
    where placed and rn is not null and rlabels is distinct from array[pname]
  union all select item_id, 'M raw labelled with a name, no placed entry' from cls
    where pname is null and rn is not null and cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_'
  union all select item_id, 'N raw segment typed (non-null) yet labelled with a name' from cls
    where rn is not null and rtypes <> array['-'] and cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_'
) x group by k order by k;
\echo '-- organisation labels (0057 unnamed three)'
select item_id, voice, dname, vtype, rlabels, rtypes, pname from cls
where dname in ('Wiz', 'World Economic Forum', 'JPMorgan Chase')
   or 'Wiz' = any(rlabels) or 'World Economic Forum' = any(rlabels) or 'JPMorgan Chase' = any(rlabels);
\copy (select * from cls) to 'docs/wip/changes/0073_voice_records_agree/cls.tsv' with (format csv, delimiter E'\t', header)
rollback;
