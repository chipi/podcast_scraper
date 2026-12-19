-- Items whose GI evidence names two or more person entities whose stored labels are equal
-- once lowercased and stripped of punctuation, and how many involve an `unresolved-*` placeholder.
SET default_transaction_read_only = on;
WITH ev AS (
  SELECT DISTINCT v.item_id, e.entity_id, e.natural_id, e.label, e.canonical_id,
         lower(regexp_replace(e.label, '[^[:alnum:]]+', '', 'g')) AS norm
  FROM corpus.evidence v JOIN corpus.entities e ON e.entity_id = v.speaker_id
  WHERE e.type = 'person'
), grp AS (
  SELECT item_id, norm, count(*) AS ents,
         count(*) FILTER (WHERE natural_id LIKE 'person:unresolved-%') AS unresolved,
         count(DISTINCT canonical_id) AS canonicals,
         bool_or(entity_id <> canonical_id) AS has_alias,
         string_agg(natural_id || '=' || label || '->' || canonical_id, ' ; ' ORDER BY natural_id) AS who
  FROM ev GROUP BY item_id, norm HAVING count(*) > 1
)
SELECT item_id, ents, unresolved, canonicals, has_alias, who FROM grp ORDER BY item_id;
