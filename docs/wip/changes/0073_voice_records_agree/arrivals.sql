-- 0073: cause A's classes (diagnostics type against the roster rule over the name) by when the
-- episode was ingested: are new episodes still arriving with them? Rolled back; temp only.
\i docs/wip/changes/0073_voice_records_agree/cls_build.sql
select date_trunc('month', ci.ingested_at)::date ingest_month, count(distinct c.item_id) episodes,
  count(*) voices,
  count(*) filter (where c.named and c.vtype <> 'person') named_non_person,
  count(*) filter (where c.named is false and c.vtype = 'person') unnamed_person
from cls c join corpus.content_items ci using (item_id) where c.has_diag
group by 1 order by 1;
select ci.ingested_at::date, ci.item_id, c.voice, c.dname, c.named, c.vtype, c.rlabels, c.rtypes
from cls c join corpus.content_items ci using (item_id)
where c.has_diag and ci.ingested_at >= '2026-11-28'
  and ((c.named and c.vtype <> 'person') or (c.named is false and c.vtype = 'person'))
order by 1 desc limit 10;
\echo episodes ingested after the cut-over import (2026-12-09 on)
select count(distinct c.item_id) episodes, count(*) voices,
  count(*) filter (where c.named and c.vtype <> 'person') named_non_person,
  count(*) filter (where c.named is false and c.vtype = 'person') unnamed_person
from cls c join corpus.content_items ci using (item_id)
where c.has_diag and ci.ingested_at >= '2026-12-09';
rollback;
