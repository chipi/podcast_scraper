-- 0084 section 2: cleaned documents corpus-wide, and who is keyed to them. Read-only.
-- Output 1: kind | cleaned documents | their segments
-- Output 2: rows keyed to ANY cleaned document, by table (evidence, insights, search_chunks, podcast_ad_maps, podcast_word_timings)
-- Output 3: transcript items with a cleaned document / with none / served transcript items with a raw but no cleaned document
SELECT d.kind, count(DISTINCT d.document_id) AS documents, count(s.seq) AS segments
FROM corpus.documents d
LEFT JOIN corpus.segments s ON s.item_id = d.item_id AND s.document_id = d.document_id
WHERE d.variant = 'cleaned'
GROUP BY 1 ORDER BY 1;

SELECT 'evidence' AS t, count(*) FROM corpus.evidence x JOIN corpus.documents d USING (item_id, document_id) WHERE d.variant = 'cleaned'
UNION ALL SELECT 'insights', count(*) FROM corpus.insights x JOIN corpus.documents d USING (item_id, document_id) WHERE d.variant = 'cleaned'
UNION ALL SELECT 'search_chunks', count(*) FROM corpus.search_chunks x JOIN corpus.documents d USING (item_id, document_id) WHERE d.variant = 'cleaned'
UNION ALL SELECT 'podcast_ad_maps', count(*) FROM corpus.podcast_ad_maps x JOIN corpus.documents d USING (item_id, document_id) WHERE d.variant = 'cleaned'
UNION ALL SELECT 'podcast_word_timings', count(*) FROM corpus.podcast_word_timings x JOIN corpus.documents d USING (item_id, document_id) WHERE d.variant = 'cleaned';

SELECT count(DISTINCT r.item_id) FILTER (WHERE c.document_id IS NOT NULL) AS items_with_cleaned,
       count(DISTINCT r.item_id) FILTER (WHERE c.document_id IS NULL) AS items_without_cleaned
FROM corpus.documents r
LEFT JOIN corpus.documents c ON c.item_id = r.item_id AND c.kind = 'transcript' AND c.variant = 'cleaned'
WHERE r.kind = 'transcript' AND r.variant = 'raw';
