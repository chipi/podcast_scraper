-- CUT-W2 undo (corpus cut-over runbook, Common docs/recipes/corpus-cutover.md section 12): removes
-- the context rows cw2_backfill.sql inserted, from the receipt its apply wrote.
--   psql -v ON_ERROR_STOP=1 -v work_dir=DIR -v apply=false -f cw2_undo.sql   (dry run)
--   psql -v ON_ERROR_STOP=1 -v work_dir=DIR -v apply=true  -f cw2_undo.sql
--
-- Undo of cw2_backfill.sql run with apply=true: deletes the context rows its receipt names, only
-- where the body is still the one inserted (md5 of body::text), and asserts the count.
--   psql -v ON_ERROR_STOP=1 -v work_dir=/work -v apply=false|true -f cw2_undo.sql
\if :{?apply}
\else
  \set apply false
\endif
\set receipt_file :work_dir '/cw2_receipt.json'
\set receipt `cat :'receipt_file'`
BEGIN;
CREATE TEMP TABLE cw2_undo AS
SELECT * FROM jsonb_to_recordset(:'receipt'::jsonb) AS r(item_id bigint, natural_id text, body_md5 text);
WITH del AS (
  DELETE FROM corpus.item_sidecars s USING cw2_undo u
  WHERE s.item_id = u.item_id AND s.kind = 'context' AND md5(s.body::text) = u.body_md5
  RETURNING s.item_id)
SELECT count(*) AS deleted, (SELECT count(*) FROM cw2_undo) AS in_receipt FROM del \gset cw2_
\echo deleted :cw2_deleted of :cw2_in_receipt in the receipt
SELECT (:cw2_deleted = :cw2_in_receipt) AS all_deleted \gset cw2_
\if :cw2_all_deleted
\else
  \echo CW2 undo: a receipt row was not deleted (its body changed since, or it is gone); rolling back
  ROLLBACK;
  \quit 3
\endif
\if :apply
  COMMIT;
  \echo CW2 undo: COMMITTED
\else
  ROLLBACK;
  \echo CW2 undo: DRY RUN, ROLLED BACK
\endif
