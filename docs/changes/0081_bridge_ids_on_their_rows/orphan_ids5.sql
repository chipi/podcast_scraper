\set ON_ERROR_STOP 1
BEGIN READ ONLY;
\echo == every bridge identities[] entry whose id names no entities row
SELECT i.item_id, i.served, e ->> 'id' AS id, e ->> 'display_name' AS display_name, e -> 'aliases' AS aliases,
       (SELECT count(*) FROM jsonb_array_elements_text(coalesce(e -> 'aliases', '[]'::jsonb)) a
        WHERE EXISTS (SELECT 1 FROM corpus.entities r WHERE r.natural_id = a)) AS aliases_with_row
FROM corpus.item_sidecars x
JOIN corpus.content_items i ON i.item_id = x.item_id
CROSS JOIN LATERAL jsonb_array_elements(
  CASE WHEN jsonb_typeof(x.body -> 'identities') = 'array' THEN x.body -> 'identities' ELSE '[]'::jsonb END) e
WHERE x.kind = 'bridge'
  AND NOT EXISTS (SELECT 1 FROM corpus.entities r WHERE r.natural_id = e ->> 'id')
ORDER BY 1;
\echo == the alias rows, normalized_label
SELECT natural_id, normalized_label, label FROM corpus.entities WHERE natural_id IN ('topic:merasimi-tesrifat', 'topic:kurt-sorunu');
\echo == bridge sidecars in all
SELECT count(*) FROM corpus.item_sidecars WHERE kind = 'bridge';
ROLLBACK;
