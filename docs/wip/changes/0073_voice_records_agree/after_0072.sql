-- 0073 on top of 0072 (ingestion's lock-rehearsal finding, 2026-12-12): run 23 (0073's dry run)
-- predates run 24 (0072's apply); run 25 is 0073's apply after 0072. How many of run 25's segment
-- labels set to the voice id are segments 0072 left with a NULL label (its unnamed voices)?
\echo runs 23-25
select run_id, natural_id, kind, status, started_at, result->>'receipts' as receipts
from corpus.migration_runs where run_id between 23 and 25 order by run_id;

\echo run 25 receipts by table
select target_table, count(*) from corpus.migration_receipts where run_id = 25
group by 1 order by 2 desc;

\echo run 25 segment labels set to the voice id, split by whether run 24 (0072) set them to NULL
with r25 as (
  select target_key from corpus.migration_receipts
  where run_id = 25 and target_table = 'segments'
    and (before->>'speaker_label') is null and (after->>'speaker_label') is not null),
r24 as (
  select target_key from corpus.migration_receipts
  where run_id = 24 and target_table = 'segments'
    and (before->>'speaker_label') is not null and (after->>'speaker_label') is null)
select count(*) as labelled_by_0073,
       count(*) filter (where r24.target_key is not null) as of_them_unnamed_by_0072,
       count(*) filter (where r24.target_key is null) as of_them_null_before_the_chain
from r25 left join r24 using (target_key);
