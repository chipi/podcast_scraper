-- CUT-W2 (corpus cut-over runbook, Common docs/recipes/corpus-cutover.md section 12, before the
-- corpus files are deleted): backfill the `context` sidecar rows the nightly over rows did not
-- write before #2747.
--
-- Dry run, then apply, from a host where the corpus files are readable:
--   psql -v ON_ERROR_STOP=1 -v corpus_root=/app/output -v work_dir=DIR -v apply=false -f cw2_backfill.sql
--   psql -v ON_ERROR_STOP=1 -v corpus_root=/app/output -v work_dir=DIR -v apply=true  -f cw2_backfill.sql
-- Keep DIR/cw2_receipt.json from the apply: cw2_undo.sql reads it.
--
-- CUT-W2: the `context` sidecar rows of episodes whose `.context.json` is on disk and whose
-- item_sidecars row of kind 'context' is missing (#2747's cause: the digest was written after the
-- episode's rows sync). Rung 2, from stored evidence: the files beside each metadata file. It
-- inserts only where the row is missing and never changes an existing row. As the importer does
-- (podcast_modules.import_item_sidecars / _store_sidecars): a missing file writes nothing, and a
-- file that is not JSON or holds what JSONB cannot (NaN, \u0000) is skipped and reported.
--
-- psql runs where the corpus files are readable. Variables:
--   corpus_root   the corpus directory the metadata_relative_path values are relative to
--   work_dir      a writable directory for cw2_plan.sql and cw2_receipt.json
--   apply         false (default): the dry run, rolled back; true: committed
--   psql -v ON_ERROR_STOP=1 -v corpus_root=/app/output -v work_dir=/work -v apply=false -f cw2_backfill.sql
\if :{?apply}
\else
  \set apply false
\endif
\set plan_file :work_dir '/cw2_plan.sql'
\set receipt_file :work_dir '/cw2_receipt.json'

\echo == 1. read only: the candidates (a metadata path, no context row)
CREATE TEMP TABLE cw2_candidates AS
SELECT c.item_id, c.natural_id, c.served,
       regexp_replace(c.type_attrs->>'metadata_relative_path', '\.metadata\.json$', '.context.json') AS context_relpath
FROM corpus.content_items c
WHERE c.type_attrs->>'metadata_relative_path' LIKE '%.metadata.json'
  AND NOT EXISTS (SELECT 1 FROM corpus.item_sidecars s WHERE s.item_id = c.item_id AND s.kind = 'context');
SELECT item_id, natural_id, served, context_relpath FROM cw2_candidates ORDER BY item_id;
DO $$ BEGIN IF EXISTS (SELECT 1 FROM cw2_candidates WHERE context_relpath LIKE '%\\%') THEN RAISE EXCEPTION 'CW2: a path with a backslash; psql would read it as an escape'; END IF; END $$;

\echo == 2. the plan: read each file (client side; the path goes through the environment, never the shell line)
CREATE TEMP TABLE cw2_files (item_id bigint PRIMARY KEY, path text NOT NULL, present boolean NOT NULL, body_text text);
\pset format unaligned
\pset tuples_only on
\o :plan_file
SELECT format(E'\\setenv CW2_PATH %s\n\\set cw2_present `test -f "$CW2_PATH" && echo t || echo f`\n\\set cw2_body `cat "$CW2_PATH" 2>/dev/null || true`\nINSERT INTO cw2_files VALUES (%s, %L, :''cw2_present''::boolean, :''cw2_body'');',
              '''' || replace(:'corpus_root' || '/' || context_relpath, '''', '''''') || '''', item_id, :'corpus_root' || '/' || context_relpath)
FROM cw2_candidates ORDER BY item_id;
\o
\pset tuples_only off
\pset format aligned

BEGIN;
\i :plan_file

\echo == 3. what each file is
SELECT f.item_id, c.natural_id,
       CASE WHEN NOT f.present THEN 'missing_file'
            WHEN NOT pg_input_is_valid(f.body_text, 'jsonb') THEN 'not_storable_json'
            ELSE 'to_insert' END AS outcome,
       length(f.body_text) AS bytes, md5(f.body_text) AS file_md5
FROM cw2_files f JOIN cw2_candidates c USING (item_id) ORDER BY f.item_id;

\echo == 4. the insert: only where the row is still missing
CREATE TEMP TABLE cw2_done (item_id bigint PRIMARY KEY, body_md5 text NOT NULL);
WITH ins AS (
  INSERT INTO corpus.item_sidecars (item_id, kind, body)
  SELECT f.item_id, 'context', f.body_text::jsonb FROM cw2_files f
  WHERE f.present AND pg_input_is_valid(f.body_text, 'jsonb')
    AND NOT EXISTS (SELECT 1 FROM corpus.item_sidecars s WHERE s.item_id = f.item_id AND s.kind = 'context')
  ON CONFLICT (item_id, kind) DO NOTHING
  RETURNING item_id, md5(body::text) AS body_md5)
INSERT INTO cw2_done SELECT item_id, body_md5 FROM ins;
SELECT d.item_id, c.natural_id, d.body_md5 FROM cw2_done d JOIN cw2_candidates c USING (item_id) ORDER BY 1;

\echo == 5. asserts
DO $$
BEGIN
  -- every readable JSON file now has its row, equal to the file
  IF EXISTS (SELECT 1 FROM cw2_files f
             WHERE f.present AND pg_input_is_valid(f.body_text, 'jsonb')
               AND NOT EXISTS (SELECT 1 FROM corpus.item_sidecars s
                               WHERE s.item_id = f.item_id AND s.kind = 'context' AND s.body = f.body_text::jsonb))
  THEN RAISE EXCEPTION 'CW2: a readable context file has no equal context row';
  END IF;
  -- no row was written from a missing or unstorable file
  IF EXISTS (SELECT 1 FROM cw2_done d JOIN cw2_files f USING (item_id)
             WHERE NOT f.present OR NOT pg_input_is_valid(f.body_text, 'jsonb'))
  THEN RAISE EXCEPTION 'CW2: a row was written from a missing or unstorable file';
  END IF;
  -- only context rows of candidates were written, nothing else moved
  IF (SELECT count(*) FROM cw2_done d WHERE NOT EXISTS (SELECT 1 FROM cw2_candidates c WHERE c.item_id = d.item_id)) > 0
  THEN RAISE EXCEPTION 'CW2: a row outside the candidates';
  END IF;
END $$;
SELECT (SELECT count(*) FROM cw2_candidates) AS candidates,
       (SELECT count(*) FROM cw2_done) AS inserted,
       (SELECT count(*) FROM cw2_files WHERE NOT present) AS missing_file,
       (SELECT count(*) FROM cw2_files WHERE present AND NOT pg_input_is_valid(body_text, 'jsonb')) AS not_storable,
       (SELECT count(*) FROM corpus.item_sidecars WHERE kind = 'context') AS context_rows_now;

\echo == 6. the receipt (the undo deletes exactly these rows, and only while each body is unchanged)
\pset format unaligned
\pset tuples_only on
\o :receipt_file
SELECT coalesce(jsonb_agg(jsonb_build_object('item_id', d.item_id, 'natural_id', c.natural_id, 'body_md5', d.body_md5,
                                              'applied', :'apply') ORDER BY d.item_id), '[]'::jsonb)
FROM cw2_done d JOIN cw2_candidates c USING (item_id);
\o
\pset tuples_only off
\pset format aligned

\if :apply
  COMMIT;
  \echo CW2: COMMITTED
\else
  ROLLBACK;
  \echo CW2: DRY RUN, ROLLED BACK
\endif
