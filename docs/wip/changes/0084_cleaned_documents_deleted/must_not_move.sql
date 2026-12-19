-- 0084 section 4 (step-5 rows): what the delete must leave alone. Read-only; ids, flags, counts only.
-- Output 1: the 36 listed items: count | has_transcript true | served = 1 | withheld | unusable
-- Output 2: the two unlisted items with cleaned prefixes (0072's census, 14 prefixes): natural id | item_id | cleaned document_id | version | segments | updated_at
-- Output 3: corpus_revision (one row): revision
-- Output 4: index staleness input (intents.index_source_state): newest updated_at of a served podcast item | how many served podcast items carry it | the newest updated_at among the 36 | served podcast items
WITH listed(natural_id) AS (
  VALUES ('08d037ad-6238-44db-b44e-3e0667902a9b'),('0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789'),('1294ea90-59b0-4b49-b54d-e93d748b53c5'),('1_2721875'),('2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff'),('3657644a-8430-4141-a2a8-fea14b7ea956'),('3d7a255c-b75d-11f1-82d0-eb0132a6fe0b'),('3e537123-f463-4ed2-bbea-daf5665ea07f'),('4f95e928-160b-11f0-aa3f-274526c9c1b6'),('5e9b28ec-515c-11f1-9c25-0f0b6a95800b'),('6c7b60ec-d660-4c3f-8ad5-d5dd5619e159'),('6e09d5ae-4028-499d-9606-734aadb982d4'),('6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b'),('7cada47a-7f40-497a-ae75-5ffcac63a634'),('7ce140c9-7e6e-4311-93e3-0ada83baecc2'),('8476d0dc-a726-11f1-86e6-bbc25e1787ef'),('893b7961-1ef9-48a1-9f99-060cfcf41a04'),('8b2dad70-e056-4c97-8148-bd268403a413'),('994123ec-c395-11f1-b01e-fff03490a570'),('a17b5dc0-ec22-11f0-b110-bf9afc804d86'),('aebd96be-c44a-11f1-80a0-ef65a15b8484'),('b7fc46a8-85fc-11f1-93fb-87bf05fbd91c'),('c89d8533-9397-49b1-9849-0bc560b5a443'),('e43e3788-5d55-4e10-94a9-e5df4c166a68'),('e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f'),('e621b736-97e3-11f1-8a28-2368c4b59a1d'),('e74f9244-8901-47fb-a189-dcaeb92c0547'),('e8457907-7885-4f02-bcb4-f2a213d743cf'),('e8c277d7-54d2-4aba-9ac6-e923037c4b61'),('substack:post:167052986'),('substack:post:212802973'),('tag:soundcloud,2010:tracks/2178767775'),('urn:bbc:podcast:m002qth3'),('urn:bbc:podcast:m002v19c'),('urn:bbc:podcast:m002wkhq'),('urn:bbc:podcast:m002xgz1'))
SELECT count(*) AS items, count(*) FILTER (WHERE ci.has_transcript) AS has_transcript,
       count(*) FILTER (WHERE ci.served = 1) AS served,
       count(*) FILTER (WHERE ci.withheld) AS withheld, count(*) FILTER (WHERE ci.unusable) AS unusable
FROM listed l JOIN corpus.content_items ci ON ci.natural_id = l.natural_id;

SELECT ci.natural_id, ci.item_id, d.document_id, d.version,
       (SELECT count(*) FROM corpus.segments s WHERE s.item_id = d.item_id AND s.document_id = d.document_id) AS segments,
       ci.updated_at
FROM corpus.content_items ci
JOIN corpus.documents d ON d.item_id = ci.item_id AND d.kind = 'transcript' AND d.variant = 'cleaned'
WHERE ci.natural_id IN ('38c1d164-cc01-11f1-b260-1f602f3533d5', 'substack:post:174609513')
ORDER BY ci.natural_id;

SELECT revision FROM corpus.corpus_revision;

WITH listed(natural_id) AS (
  VALUES ('08d037ad-6238-44db-b44e-3e0667902a9b'),('0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789'),('1294ea90-59b0-4b49-b54d-e93d748b53c5'),('1_2721875'),('2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff'),('3657644a-8430-4141-a2a8-fea14b7ea956'),('3d7a255c-b75d-11f1-82d0-eb0132a6fe0b'),('3e537123-f463-4ed2-bbea-daf5665ea07f'),('4f95e928-160b-11f0-aa3f-274526c9c1b6'),('5e9b28ec-515c-11f1-9c25-0f0b6a95800b'),('6c7b60ec-d660-4c3f-8ad5-d5dd5619e159'),('6e09d5ae-4028-499d-9606-734aadb982d4'),('6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b'),('7cada47a-7f40-497a-ae75-5ffcac63a634'),('7ce140c9-7e6e-4311-93e3-0ada83baecc2'),('8476d0dc-a726-11f1-86e6-bbc25e1787ef'),('893b7961-1ef9-48a1-9f99-060cfcf41a04'),('8b2dad70-e056-4c97-8148-bd268403a413'),('994123ec-c395-11f1-b01e-fff03490a570'),('a17b5dc0-ec22-11f0-b110-bf9afc804d86'),('aebd96be-c44a-11f1-80a0-ef65a15b8484'),('b7fc46a8-85fc-11f1-93fb-87bf05fbd91c'),('c89d8533-9397-49b1-9849-0bc560b5a443'),('e43e3788-5d55-4e10-94a9-e5df4c166a68'),('e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f'),('e621b736-97e3-11f1-8a28-2368c4b59a1d'),('e74f9244-8901-47fb-a189-dcaeb92c0547'),('e8457907-7885-4f02-bcb4-f2a213d743cf'),('e8c277d7-54d2-4aba-9ac6-e923037c4b61'),('substack:post:167052986'),('substack:post:212802973'),('tag:soundcloud,2010:tracks/2178767775'),('urn:bbc:podcast:m002qth3'),('urn:bbc:podcast:m002v19c'),('urn:bbc:podcast:m002wkhq'),('urn:bbc:podcast:m002xgz1')),
podcast AS (SELECT * FROM corpus.content_items WHERE content_type = 'podcast_episode' AND served = 1)
SELECT (SELECT max(updated_at) FROM podcast) AS newest,
       (SELECT count(*) FROM podcast WHERE updated_at = (SELECT max(updated_at) FROM podcast)) AS items_at_newest,
       (SELECT max(p.updated_at) FROM podcast p JOIN listed l ON l.natural_id = p.natural_id) AS newest_of_the_36,
       (SELECT count(*) FROM podcast) AS served_podcast_items;
