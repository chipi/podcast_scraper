WITH seg AS (
  SELECT s.item_id, s.speaker_label, s.speaker_id
  FROM corpus.segments s
  JOIN corpus.documents d ON d.item_id = s.item_id AND d.document_id = s.document_id
  JOIN corpus.content_items i ON i.item_id = s.item_id
  WHERE i.served = 1 AND d.kind = 'transcript' AND s.speaker_label IS NOT NULL
    AND NOT EXISTS (SELECT 1 FROM corpus.documents n
                    WHERE n.item_id = d.item_id AND n.supersedes_id = d.document_id)
), ev AS (
  SELECT DISTINCT v.item_id, v.speaker_id, e.label
  FROM corpus.evidence v
  JOIN corpus.entities e ON e.entity_id = v.speaker_id AND e.type = 'person'
  JOIN corpus.content_items i ON i.item_id = v.item_id AND i.served = 1
)
SELECT 'A_label_present_all_null' AS check_name, count(DISTINCT ev.item_id) AS items
FROM ev
WHERE EXISTS (SELECT 1 FROM seg s WHERE s.item_id = ev.item_id AND s.speaker_label = ev.label)
  AND NOT EXISTS (SELECT 1 FROM seg s WHERE s.item_id = ev.item_id AND s.speaker_label = ev.label
                  AND s.speaker_id IS NOT NULL)
UNION ALL
SELECT 'B_stale_spelling_candidate', count(DISTINCT ev.item_id)
FROM ev
WHERE NOT EXISTS (SELECT 1 FROM seg s WHERE s.item_id = ev.item_id
                  AND (s.speaker_id = ev.speaker_id OR s.speaker_label = ev.label))
  AND EXISTS (SELECT 1 FROM seg s WHERE s.item_id = ev.item_id
              AND s.speaker_label !~ '^SPEAKER(_[0-9]+)?$'
              AND NOT EXISTS (SELECT 1 FROM ev e2 WHERE e2.item_id = s.item_id AND e2.label = s.speaker_label));
