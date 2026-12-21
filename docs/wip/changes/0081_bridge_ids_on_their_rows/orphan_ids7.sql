\set ON_ERROR_STOP 1
BEGIN READ ONLY;
\echo == (1) every path in the two bodies whose string value is an old or a new id
WITH RECURSIVE w(item_id, path, v) AS (
  SELECT item_id, ARRAY[]::text[], body FROM corpus.item_sidecars WHERE kind = 'bridge' AND item_id IN (2559, 2565)
  UNION ALL
  SELECT w.item_id, w.path || c.k, c.v FROM w
  CROSS JOIN LATERAL (
    SELECT key AS k, value AS v FROM jsonb_each(CASE WHEN jsonb_typeof(w.v) = 'object' THEN w.v ELSE '{}'::jsonb END)
    UNION ALL
    SELECT (ord - 1)::text, value FROM jsonb_array_elements(CASE WHEN jsonb_typeof(w.v) = 'array' THEN w.v ELSE '[]'::jsonb END) WITH ORDINALITY a(value, ord)
  ) c
)
SELECT item_id, array_to_string(path, '.') AS path, v #>> '{}' AS value FROM w
WHERE jsonb_typeof(v) = 'string'
  AND v #>> '{}' IN ('topic:k-rt-sorunu', 'topic:merasimi-rifat-te', 'topic:kurt-sorunu', 'topic:merasimi-tesrifat', 'topic:tesrifat-merasimi')
ORDER BY 1, 2;
\echo == (1b) old ids as object keys anywhere in the two bodies (text search)
SELECT item_id, (body::text LIKE '%"topic:k-rt-sorunu"%') AS k_rt, (body::text LIKE '%"topic:merasimi-rifat-te"%') AS rifat,
       (length(body::text) - length(replace(body::text, 'k-rt-sorunu', ''))) / length('k-rt-sorunu') AS n_krt,
       (length(body::text) - length(replace(body::text, 'merasimi-rifat-te', ''))) / length('merasimi-rifat-te') AS n_rifat
FROM corpus.item_sidecars WHERE kind = 'bridge' AND item_id IN (2559, 2565);
\echo == (2) collisions: the new id as another entry id or alias in the same body
SELECT x.item_id, e ->> 'id' AS id, e -> 'aliases' AS aliases, ord
FROM corpus.item_sidecars x CROSS JOIN LATERAL jsonb_array_elements(x.body -> 'identities') WITH ORDINALITY t(e, ord)
WHERE x.kind = 'bridge' AND x.item_id IN (2559, 2565)
  AND (e ->> 'id' IN ('topic:kurt-sorunu', 'topic:merasimi-tesrifat')
       OR e -> 'aliases' ?| ARRAY['topic:kurt-sorunu', 'topic:merasimi-tesrifat']);
\echo == (6) identities[] order: position of the entry, neighbours, and whether the array is sorted by id
SELECT x.item_id, jsonb_array_length(x.body -> 'identities') AS n,
  (SELECT ord FROM jsonb_array_elements(x.body -> 'identities') WITH ORDINALITY t(e, ord) WHERE e ->> 'id' IN ('topic:k-rt-sorunu', 'topic:merasimi-rifat-te')) AS pos,
  (SELECT array_agg(e ->> 'id' ORDER BY ord) FROM jsonb_array_elements(x.body -> 'identities') WITH ORDINALITY t(e, ord)) =
  (SELECT array_agg(e ->> 'id' ORDER BY e ->> 'id' COLLATE "C") FROM jsonb_array_elements(x.body -> 'identities') t(e)) AS sorted_c
FROM corpus.item_sidecars x WHERE x.kind = 'bridge' AND x.item_id IN (2559, 2565);
\echo == (6b) the ids around each entry, in stored order
SELECT x.item_id, ord, e ->> 'id' AS id FROM corpus.item_sidecars x
CROSS JOIN LATERAL jsonb_array_elements(x.body -> 'identities') WITH ORDINALITY t(e, ord)
WHERE x.kind = 'bridge' AND x.item_id IN (2559, 2565) AND e ->> 'id' LIKE 'topic:%'
ORDER BY 1, 2;
\echo == (6c) bridge bodies over the corpus whose identities are not sorted by id (C collation)
SELECT count(*) FILTER (WHERE NOT s) AS unsorted, count(*) AS total FROM (
  SELECT (SELECT coalesce(array_agg(e ->> 'id' ORDER BY ord), '{}') FROM jsonb_array_elements(x.body -> 'identities') WITH ORDINALITY t(e, ord)) =
         (SELECT coalesce(array_agg(e ->> 'id' ORDER BY e ->> 'id' COLLATE "C"), '{}') FROM jsonb_array_elements(x.body -> 'identities') t(e)) AS s
  FROM corpus.item_sidecars x WHERE x.kind = 'bridge' AND jsonb_typeof(x.body -> 'identities') = 'array') q;
\echo == (3) entries with no row, by prefix, corpus-wide
SELECT split_part(e ->> 'id', ':', 1) AS prefix, count(*)
FROM corpus.item_sidecars x CROSS JOIN LATERAL jsonb_array_elements(
  CASE WHEN jsonb_typeof(x.body -> 'identities') = 'array' THEN x.body -> 'identities' ELSE '[]'::jsonb END) e
WHERE x.kind = 'bridge' AND NOT EXISTS (SELECT 1 FROM corpus.entities r WHERE r.natural_id = e ->> 'id')
GROUP BY 1;
\echo == (8) the two items
SELECT item_id, served, updated_at FROM corpus.content_items WHERE item_id IN (2559, 2565);
\echo == the top-level keys of the two bodies
SELECT item_id, (SELECT array_agg(k ORDER BY k) FROM jsonb_object_keys(body) k) FROM corpus.item_sidecars WHERE kind = 'bridge' AND item_id IN (2559, 2565);
ROLLBACK;
