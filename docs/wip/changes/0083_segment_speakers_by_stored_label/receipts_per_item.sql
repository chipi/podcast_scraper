-- 0083's receipts per item and the documents written, after an apply (read-only).
-- Every receipt's before image carries item_id (a content_items row is the item itself).
WITH r AS (
    SELECT target_table,
        (before ->> 'item_id')::bigint AS item_id,
        (before ->> 'document_id')::bigint AS document_id
    FROM corpus.migration_receipts mr
    JOIN corpus.corpus_migrations m ON m.migration_id = mr.migration_id
    WHERE m.natural_id = '0083_segment_speakers_by_stored_label'
        -- The last run only: an undone run keeps its receipts.
        AND mr.run_id = (SELECT max(run_id) FROM corpus.migration_receipts x
            WHERE x.migration_id = m.migration_id)
)
SELECT item_id, count(*) AS receipts,
    count(*) FILTER (WHERE target_table = 'segments') AS segments,
    count(*) FILTER (WHERE target_table = 'search_chunks') AS chunks,
    count(DISTINCT document_id) FILTER (WHERE target_table = 'segments') AS documents
FROM r GROUP BY item_id ORDER BY item_id;
