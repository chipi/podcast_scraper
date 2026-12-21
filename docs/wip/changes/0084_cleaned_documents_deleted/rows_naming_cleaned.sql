-- 0084 section 3: does any stored row of the 36 items other than documents and segments name a
-- cleaned document? A text match on 'cleaned' in the JSON bodies; counts only, no body is printed.
-- Output 1: sidecar kind | sidecars of the 36 items | of them whose body mentions 'cleaned'
-- Output 2: content_items of the 36 whose type_attrs or source_attrs mention 'cleaned'
-- Output 3: corpus-wide, the same text match on every sidecar kind (context: kinds that can name it)
-- Output 4: GI nodes: insights/evidence rows of the 36 items by the variant of their document
WITH listed(natural_id) AS (
  VALUES ('08d037ad-6238-44db-b44e-3e0667902a9b'),('0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789'),('1294ea90-59b0-4b49-b54d-e93d748b53c5'),('1_2721875'),('2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff'),('3657644a-8430-4141-a2a8-fea14b7ea956'),('3d7a255c-b75d-11f1-82d0-eb0132a6fe0b'),('3e537123-f463-4ed2-bbea-daf5665ea07f'),('4f95e928-160b-11f0-aa3f-274526c9c1b6'),('5e9b28ec-515c-11f1-9c25-0f0b6a95800b'),('6c7b60ec-d660-4c3f-8ad5-d5dd5619e159'),('6e09d5ae-4028-499d-9606-734aadb982d4'),('6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b'),('7cada47a-7f40-497a-ae75-5ffcac63a634'),('7ce140c9-7e6e-4311-93e3-0ada83baecc2'),('8476d0dc-a726-11f1-86e6-bbc25e1787ef'),('893b7961-1ef9-48a1-9f99-060cfcf41a04'),('8b2dad70-e056-4c97-8148-bd268403a413'),('994123ec-c395-11f1-b01e-fff03490a570'),('a17b5dc0-ec22-11f0-b110-bf9afc804d86'),('aebd96be-c44a-11f1-80a0-ef65a15b8484'),('b7fc46a8-85fc-11f1-93fb-87bf05fbd91c'),('c89d8533-9397-49b1-9849-0bc560b5a443'),('e43e3788-5d55-4e10-94a9-e5df4c166a68'),('e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f'),('e621b736-97e3-11f1-8a28-2368c4b59a1d'),('e74f9244-8901-47fb-a189-dcaeb92c0547'),('e8457907-7885-4f02-bcb4-f2a213d743cf'),('e8c277d7-54d2-4aba-9ac6-e923037c4b61'),('substack:post:167052986'),('substack:post:212802973'),('tag:soundcloud,2010:tracks/2178767775'),('urn:bbc:podcast:m002qth3'),('urn:bbc:podcast:m002v19c'),('urn:bbc:podcast:m002wkhq'),('urn:bbc:podcast:m002xgz1'))
SELECT s.kind, count(*) AS sidecars, count(*) FILTER (WHERE s.body::text ILIKE '%cleaned%') AS naming_cleaned
FROM listed l
JOIN corpus.content_items ci ON ci.natural_id = l.natural_id
JOIN corpus.item_sidecars s ON s.item_id = ci.item_id
GROUP BY 1 ORDER BY 1;

WITH listed(natural_id) AS (
  VALUES ('08d037ad-6238-44db-b44e-3e0667902a9b'),('0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789'),('1294ea90-59b0-4b49-b54d-e93d748b53c5'),('1_2721875'),('2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff'),('3657644a-8430-4141-a2a8-fea14b7ea956'),('3d7a255c-b75d-11f1-82d0-eb0132a6fe0b'),('3e537123-f463-4ed2-bbea-daf5665ea07f'),('4f95e928-160b-11f0-aa3f-274526c9c1b6'),('5e9b28ec-515c-11f1-9c25-0f0b6a95800b'),('6c7b60ec-d660-4c3f-8ad5-d5dd5619e159'),('6e09d5ae-4028-499d-9606-734aadb982d4'),('6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b'),('7cada47a-7f40-497a-ae75-5ffcac63a634'),('7ce140c9-7e6e-4311-93e3-0ada83baecc2'),('8476d0dc-a726-11f1-86e6-bbc25e1787ef'),('893b7961-1ef9-48a1-9f99-060cfcf41a04'),('8b2dad70-e056-4c97-8148-bd268403a413'),('994123ec-c395-11f1-b01e-fff03490a570'),('a17b5dc0-ec22-11f0-b110-bf9afc804d86'),('aebd96be-c44a-11f1-80a0-ef65a15b8484'),('b7fc46a8-85fc-11f1-93fb-87bf05fbd91c'),('c89d8533-9397-49b1-9849-0bc560b5a443'),('e43e3788-5d55-4e10-94a9-e5df4c166a68'),('e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f'),('e621b736-97e3-11f1-8a28-2368c4b59a1d'),('e74f9244-8901-47fb-a189-dcaeb92c0547'),('e8457907-7885-4f02-bcb4-f2a213d743cf'),('e8c277d7-54d2-4aba-9ac6-e923037c4b61'),('substack:post:167052986'),('substack:post:212802973'),('tag:soundcloud,2010:tracks/2178767775'),('urn:bbc:podcast:m002qth3'),('urn:bbc:podcast:m002v19c'),('urn:bbc:podcast:m002wkhq'),('urn:bbc:podcast:m002xgz1'))
SELECT count(*) AS items_with_cleaned_in_attrs
FROM listed l
JOIN corpus.content_items ci ON ci.natural_id = l.natural_id
WHERE ci.type_attrs::text ILIKE '%cleaned%' OR ci.source_attrs::text ILIKE '%cleaned%';

SELECT s.kind, count(*) AS sidecars, count(*) FILTER (WHERE s.body::text ILIKE '%cleaned%') AS naming_cleaned
FROM corpus.item_sidecars s
GROUP BY 1 ORDER BY 1;

WITH listed(natural_id) AS (
  VALUES ('08d037ad-6238-44db-b44e-3e0667902a9b'),('0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789'),('1294ea90-59b0-4b49-b54d-e93d748b53c5'),('1_2721875'),('2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff'),('3657644a-8430-4141-a2a8-fea14b7ea956'),('3d7a255c-b75d-11f1-82d0-eb0132a6fe0b'),('3e537123-f463-4ed2-bbea-daf5665ea07f'),('4f95e928-160b-11f0-aa3f-274526c9c1b6'),('5e9b28ec-515c-11f1-9c25-0f0b6a95800b'),('6c7b60ec-d660-4c3f-8ad5-d5dd5619e159'),('6e09d5ae-4028-499d-9606-734aadb982d4'),('6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b'),('7cada47a-7f40-497a-ae75-5ffcac63a634'),('7ce140c9-7e6e-4311-93e3-0ada83baecc2'),('8476d0dc-a726-11f1-86e6-bbc25e1787ef'),('893b7961-1ef9-48a1-9f99-060cfcf41a04'),('8b2dad70-e056-4c97-8148-bd268403a413'),('994123ec-c395-11f1-b01e-fff03490a570'),('a17b5dc0-ec22-11f0-b110-bf9afc804d86'),('aebd96be-c44a-11f1-80a0-ef65a15b8484'),('b7fc46a8-85fc-11f1-93fb-87bf05fbd91c'),('c89d8533-9397-49b1-9849-0bc560b5a443'),('e43e3788-5d55-4e10-94a9-e5df4c166a68'),('e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f'),('e621b736-97e3-11f1-8a28-2368c4b59a1d'),('e74f9244-8901-47fb-a189-dcaeb92c0547'),('e8457907-7885-4f02-bcb4-f2a213d743cf'),('e8c277d7-54d2-4aba-9ac6-e923037c4b61'),('substack:post:167052986'),('substack:post:212802973'),('tag:soundcloud,2010:tracks/2178767775'),('urn:bbc:podcast:m002qth3'),('urn:bbc:podcast:m002v19c'),('urn:bbc:podcast:m002wkhq'),('urn:bbc:podcast:m002xgz1'))
SELECT 'evidence' AS t, d.variant, count(*) FROM listed l
JOIN corpus.content_items ci ON ci.natural_id = l.natural_id
JOIN corpus.evidence x ON x.item_id = ci.item_id
JOIN corpus.documents d ON d.item_id = x.item_id AND d.document_id = x.document_id GROUP BY 2
UNION ALL
SELECT 'insights', d.variant, count(*) FROM listed l
JOIN corpus.content_items ci ON ci.natural_id = l.natural_id
JOIN corpus.insights x ON x.item_id = ci.item_id
JOIN corpus.documents d ON d.item_id = x.item_id AND d.document_id = x.document_id GROUP BY 2
ORDER BY 1, 2;
