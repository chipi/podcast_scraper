-- Samples per census class, to read what each disagreement is. Rolled back; temp tables only.
\i docs/wip/changes/0073_voice_records_agree/cls_build.sql
\echo M
select item_id, voice, dname, named, vtype, rlabels, rtypes, pname, placed from cls
  where pname is null and rn is not null and cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_' limit 6;
select ci.item_id, ci.type_attrs->'speakers' from corpus.content_items ci where item_id in (
  select item_id from cls where pname is null and rn is not null and cardinality(rlabels) = 1
  and rlabels[1] !~ '^SPEAKER_' limit 1);
\echo M by diagnostics source/type
select named, vtype, count(*) from cls
  where pname is null and rn is not null and cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_' group by 1, 2 order by 3 desc;
\echo C
select item_id, voice, rlabels, alabels, rtypes, atypes, rn, an from cls
  where rn is not null and an is not null and rlabels is distinct from alabels limit 8;
\echo L N
select item_id, voice, dname, vtype, rlabels, rtypes, pname from cls
  where (placed and rn is not null and rlabels is distinct from array[pname])
  or (rn is not null and rtypes <> array['-'] and cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_');
\echo J K I G by pattern
select named, vtype, rtypes, (rnull > 0) has_null, (cardinality(rlabels) = 1 and rlabels[1] !~ '^SPEAKER_') raw_named, count(*)
  from cls where has_diag and rn is not null group by 1, 2, 3, 4, 5 order by 6 desc;
rollback;
