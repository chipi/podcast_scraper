-- Per hand_confirmed or canonical_twin entry: the listed entity's evidence spans in the item (for a
-- twin, every evidence speaker resolving to the listed canonical), and how many touch a segment
-- whose label is not the listed one. The guard: spans >= 1 and touching_other = 0.
SET default_transaction_read_only = on;
WITH listed(item_id, label, ent, basis) AS (
  VALUES (1046,'Tatiana Teixeira',25145::bigint,'hand_confirmed'),
         (3513,'Dr Carla Mitchell',80949::bigint,'hand_confirmed'),
         (3684,'swyx',88835::bigint,'hand_confirmed'),
         (2780,'Yushan',66889::bigint,'canonical_twin'),
         (3581,'Amanda Aronczyk',84980::bigint,'canonical_twin'),
         (3609,'Jeff Guo',84981::bigint,'canonical_twin')),
spans AS (
  SELECT l.item_id, l.label, v.evidence_id, v.document_id, v.start_seq, v.end_seq
  FROM listed l
  JOIN corpus.evidence v ON v.item_id = l.item_id
  JOIN corpus.entities e ON e.entity_id = v.speaker_id
  WHERE e.entity_id = l.ent OR e.canonical_id = l.ent)
SELECT l.item_id, l.basis,
       count(DISTINCT s.evidence_id) AS spans,
       count(DISTINCT s.evidence_id) FILTER (WHERE EXISTS (
         SELECT 1 FROM corpus.segments g
         WHERE g.item_id = s.item_id AND g.document_id = s.document_id
           AND g.seq BETWEEN s.start_seq AND s.end_seq
           AND g.speaker_label IS DISTINCT FROM l.label)) AS touching_other
FROM listed l LEFT JOIN spans s ON s.item_id = l.item_id AND s.label = l.label
GROUP BY 1, 2 ORDER BY 1;
