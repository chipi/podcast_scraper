-- 0068 condition 2 (record section 11): after the first nightly following the apply, every
-- search doc of a podcast item the apply wrote holds the embedding of the row's text now.
-- Read-only, as corpus_ro:
--   psql "$CORPUS_RO_URL" -v run=<the apply's migration run id> -f search_after_nightly.sql
-- The items come from that run's receipts, so the check needs no file. Docs (search/two_tier_rows.py
-- 115-131): one `summary` doc per bullet, `<natural id>#b<i>` from 0, and one `summary_short` doc
-- keyed by the natural id. text_hash is the sha256 of the doc's text (db/embeddings.py:35).
-- Pass: `current` equals `docs`. On prod's 2026-12-11 snapshot that was 227 docs over 26 items.
BEGIN READ ONLY;
WITH applied AS (
  SELECT DISTINCT (r.target_key::jsonb ->> 0)::bigint AS item_id
  FROM corpus.migration_receipts r
  WHERE r.run_id = :'run'::bigint AND r.target_table = 'content_items'
), items AS (
  SELECT i.natural_id, i.type_attrs
  FROM corpus.content_items i JOIN applied a ON a.item_id = i.item_id
  WHERE i.content_type = 'podcast_episode'
), docs AS (
  SELECT 'summary' AS kind, it.natural_id || '#b' || (b.ord - 1) AS object_id,
         encode(sha256(convert_to(b.txt, 'UTF8')), 'hex') AS want
  FROM items it, jsonb_array_elements_text(it.type_attrs -> 'summary_bullets')
       WITH ORDINALITY AS b(txt, ord)
  UNION ALL
  SELECT 'summary_short', it.natural_id,
         encode(sha256(convert_to(it.type_attrs ->> 'summary_short', 'UTF8')), 'hex')
  FROM items it WHERE it.type_attrs ? 'summary_short'
)
SELECT (SELECT count(*) FROM items) AS items,
       count(*) AS docs,
       count(e.object_id) AS with_row,
       count(*) FILTER (WHERE e.text_hash = d.want) AS current
FROM docs d LEFT JOIN corpus.embeddings e ON e.kind = d.kind AND e.object_id = d.object_id;
-- The docs that do not hold their row's text, named (empty on a pass).
WITH applied AS (
  SELECT DISTINCT (r.target_key::jsonb ->> 0)::bigint AS item_id
  FROM corpus.migration_receipts r
  WHERE r.run_id = :'run'::bigint AND r.target_table = 'content_items'
), items AS (
  SELECT i.natural_id, i.type_attrs
  FROM corpus.content_items i JOIN applied a ON a.item_id = i.item_id
  WHERE i.content_type = 'podcast_episode'
), docs AS (
  SELECT 'summary' AS kind, it.natural_id || '#b' || (b.ord - 1) AS object_id,
         encode(sha256(convert_to(b.txt, 'UTF8')), 'hex') AS want
  FROM items it, jsonb_array_elements_text(it.type_attrs -> 'summary_bullets')
       WITH ORDINALITY AS b(txt, ord)
  UNION ALL
  SELECT 'summary_short', it.natural_id,
         encode(sha256(convert_to(it.type_attrs ->> 'summary_short', 'UTF8')), 'hex')
  FROM items it WHERE it.type_attrs ? 'summary_short'
)
SELECT d.kind, d.object_id, CASE WHEN e.object_id IS NULL THEN 'no row' ELSE 'stale' END AS why
FROM docs d LEFT JOIN corpus.embeddings e ON e.kind = d.kind AND e.object_id = d.object_id
WHERE e.text_hash IS DISTINCT FROM d.want
ORDER BY 1, 2;
ROLLBACK;
