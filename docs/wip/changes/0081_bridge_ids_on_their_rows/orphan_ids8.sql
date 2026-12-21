\set ON_ERROR_STOP 1
BEGIN READ ONLY;
\echo == sidecars of any kind, any item, whose body names either old id
SELECT kind, item_id, (length(body::text) - length(replace(body::text, 'k-rt-sorunu', ''))) / 11 AS n_krt,
       (length(body::text) - length(replace(body::text, 'merasimi-rifat-te', ''))) / 17 AS n_rifat
FROM corpus.item_sidecars
WHERE body::text LIKE '%k-rt-sorunu%' OR body::text LIKE '%merasimi-rifat-te%'
ORDER BY 1, 2;
\echo == item_nodes of the two items naming either old id in props
SELECT item_id, entity_id, left(props::text, 160) FROM corpus.item_nodes
WHERE item_id IN (2559, 2565) AND (props::text LIKE '%k-rt-sorunu%' OR props::text LIKE '%merasimi-rifat-te%');
\echo == entities rows of either new id: canonical, entity_id
SELECT entity_id, natural_id, canonical_id, type, label FROM corpus.entities WHERE natural_id IN ('topic:kurt-sorunu', 'topic:merasimi-tesrifat');
\echo == embeddings keyed by either old id
SELECT kind, object_id FROM corpus.embeddings WHERE object_id IN ('topic:k-rt-sorunu', 'topic:merasimi-rifat-te');
\echo == the two fuzzy_merges entries in full
SELECT item_id, body -> 'fuzzy_merges' FROM corpus.item_sidecars WHERE kind = 'bridge' AND item_id IN (2559, 2565);
\echo == the two identity entries in full
SELECT x.item_id, e FROM corpus.item_sidecars x CROSS JOIN LATERAL jsonb_array_elements(x.body -> 'identities') e
WHERE x.kind = 'bridge' AND x.item_id IN (2559, 2565) AND e ->> 'id' IN ('topic:k-rt-sorunu', 'topic:merasimi-rifat-te');
ROLLBACK;
