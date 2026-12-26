WITH listed(item_id, label, ent) AS (
  VALUES (1019,'David Tizzard',24275::bigint),(1961,'João Jaroszynski Silva',47423::bigint),(1046,'Tatiana Teixeira',25145::bigint),(3513,'Dr Carla Mitchell',80949::bigint),(3684,'swyx',88835::bigint),(2780,'Yushan',66889::bigint),(3581,'Amanda Aronczyk',84980::bigint),(3609,'Jeff Guo',84981::bigint)),
newseg AS (
  SELECT s.item_id, s.document_id, s.seq,
         COALESCE(s.speaker_id, CASE WHEN s.speaker_label=l.label AND s.voice_type IS NULL THEN l.ent END) AS sid
  FROM corpus.segments s LEFT JOIN listed l ON l.item_id=s.item_id
  WHERE s.item_id IN (1019,1961,1046,3513,3684,2780,3581,3609)),
pred AS (
  SELECT c.chunk_id, c.item_id, c.document_id, c.speakers AS old,
         COALESCE((SELECT array_agg(DISTINCT n.sid ORDER BY n.sid) FROM newseg n
           WHERE n.item_id=c.item_id AND n.document_id=c.document_id
             AND n.seq BETWEEN c.start_seq AND c.end_seq AND n.sid IS NOT NULL), '{}') AS new
  FROM corpus.search_chunks c WHERE c.item_id IN (1019,1961,1046,3513,3684,2780,3581,3609))
SELECT item_id, (cardinality(old)=0) AS was_empty, (old <@ new) AS superset, count(*) FROM pred WHERE old IS DISTINCT FROM new GROUP BY 1,2,3 ORDER BY 1,2,3;
