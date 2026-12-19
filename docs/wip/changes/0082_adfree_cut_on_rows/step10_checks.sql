-- 0082's step-10 checks: the step-8 reviewer's spot checks S1-S14, read-only, run on rhx with the
-- read-only role after the apply (S14's twin before it). S13 and S15 need a writable clone and are
-- not SQL here. Each check gives its expected result as a comment; any mismatch is NO-GO.
--
-- "R" below is this common table expression, put in front of the SELECT it names:
--
--   WITH r AS (SELECT * FROM corpus.migration_receipts
--     WHERE migration_id = (SELECT migration_id FROM corpus.corpus_migrations
--                           WHERE natural_id = '0082_adfree_cut_on_rows')
--       AND run_id = (SELECT max(x.run_id) FROM corpus.migration_receipts x
--                     WHERE x.migration_id = (SELECT migration_id FROM corpus.corpus_migrations
--                                             WHERE natural_id = '0082_adfree_cut_on_rows'))),
--   d AS (SELECT DISTINCT (before->>'document_id')::bigint AS document_id,
--                (before->>'item_id')::bigint AS item_id, (before->>'version')::int AS v0
--         FROM r WHERE target_table = 'documents')

-- S1 (§4 check 1). Expect 0|0. Before the apply it is 7|7 (facts_rows.out).
SELECT (SELECT count(*) FROM corpus.evidence
        WHERE evidence_id IN (98271,98272,98273,98274,98275,86302,46768)) AS ev,
       (SELECT count(*) FROM corpus.insight_support
        WHERE evidence_id IN (98271,98272,98273,98274,98275,86302,46768)) AS sup;

-- S2 (§4 check 2). Expect every column 0.
SELECT (SELECT count(*) FROM corpus.insights
        WHERE insight_id IN (50115,50116,50117,44153,23767)) AS ins,
       (SELECT count(*) FROM corpus.insight_support
        WHERE insight_id IN (50115,50116,50117,44153,23767)) AS sup,
       (SELECT count(*) FROM corpus.insight_attribution
        WHERE insight_id IN (50115,50116,50117,44153,23767)) AS att,
       (SELECT count(*) FROM corpus.insight_mentions
        WHERE insight_id IN (50115,50116,50117,44153,23767)) AS men,
       (SELECT count(*) FROM corpus.cluster_members
        WHERE insight_id IN (50115,50116,50117,44153,23767)) AS cm;

-- S3 (§4 check 3). Expect 6 rows: (22,4846,2,2) (22,22140,1,1) (22,26678,1,1)
-- (23,4846,2,2) (23,22140,1,1) (23,26678,1,1).
SELECT c.build_id, c.cluster_id, c.member_count,
       (SELECT count(*) FROM corpus.cluster_members m
        WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id) AS members
FROM corpus.clusters c
WHERE c.build_id IN (22, 23) AND c.cluster_id IN (22140, 26678, 4846) ORDER BY 1, 2;
-- S3, global. Expect 20834|0.
SELECT count(*),
       count(*) FILTER (WHERE member_count IS DISTINCT FROM
         (SELECT count(*) FROM corpus.cluster_members m
          WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id))
FROM corpus.clusters c;

-- S4 (check 6, receipts by kind), with R. Expect: totals = the 15 EXPECTED_RECEIPTS values;
-- deletes: segments 173284 (2796 + 170488), evidence 7, insights 5, insight_support 7,
-- insight_attribution 4, insight_mentions 51, cluster_members 6, item_nodes 76, item_entities 76,
-- search_chunks 2, all others 0 (arithmetic from apply_counts, not a prior measure); inserts:
-- segments 170488, all others 0; sql_null_after 0 everywhere (non-zero means the JSON-null
-- premise is wrong and verify_rows' deleted-row check must be re-read).
-- R SELECT target_table, count(*) AS total,
--   count(*) FILTER (WHERE jsonb_typeof(after) = 'null') AS deletes,
--   count(*) FILTER (WHERE jsonb_typeof(before) = 'null') AS inserts,
--   count(*) FILTER (WHERE after IS NULL) AS sql_null_after
-- FROM r GROUP BY 1 ORDER BY 1;

-- S5 (check 6, receipted keys), with R. Expect evidence {46768,86302,98271,98272,98273,98274,98275}
-- and insights {23767,44153,50115,50116,50117}.
-- R SELECT target_table, array_agg((before->>CASE target_table WHEN 'evidence' THEN 'evidence_id'
--   ELSE 'insight_id' END)::bigint ORDER BY 1) FROM r
-- WHERE target_table IN ('evidence','insights') AND jsonb_typeof(after) = 'null' GROUP BY 1;

-- S6 (documents), with R. Expect 263 in each column. Keep item_id in the join (partition pruning).
-- R SELECT count(*) AS docs,
--   count(*) FILTER (WHERE x.version = d.v0 + 1 AND x.change_kind = 'corrected') AS bumped,
--   count(*) FILTER (WHERE x.body_sha256 = encode(sha256(convert_to((SELECT string_agg(s.text, ''
--     ORDER BY s.seq) FROM corpus.segments s
--     WHERE s.item_id = d.item_id AND s.document_id = d.document_id), 'UTF8')), 'hex')) AS sha_ok,
--   count(*) FILTER (WHERE (SELECT min(seq) = 0 AND max(seq) = count(*) - 1 FROM corpus.segments s
--     WHERE s.item_id = d.item_id AND s.document_id = d.document_id)) AS seq_dense
-- FROM d JOIN corpus.documents x USING (document_id);

-- S7 (sizes), with R. Expect 226600 (229396 - 2796) and 9916 (9918 - 2).
-- R SELECT (SELECT count(*) FROM corpus.segments s JOIN d USING (item_id, document_id)) AS segs,
--   (SELECT count(*) FROM corpus.search_chunks k JOIN d USING (item_id, document_id)) AS chunks;

-- S8 (evidence slices; heavy, run per batch), with R. Expect n = ok, no NULL char_start.
-- R SELECT count(*) AS n, count(*) FILTER (WHERE substr(b.body, e.char_start + 1,
--   e.char_end - e.char_start) = e.text) AS ok
-- FROM d JOIN LATERAL (SELECT string_agg(text, '' ORDER BY seq) AS body FROM corpus.segments s
--   WHERE s.item_id = d.item_id AND s.document_id = d.document_id) b ON true
-- JOIN corpus.evidence e ON e.item_id = d.item_id AND e.document_id = d.document_id;

-- S9 (nothing outside the 263 touched), with R. Expect 0 rows. Not COALESCE(before, after):
-- before is a JSON null, not SQL NULL, on an insert.
-- R SELECT target_table, count(*) FROM r
-- WHERE target_table IN ('segments','evidence','search_chunks','podcast_ad_maps')
--   AND (CASE WHEN jsonb_typeof(before) = 'object' THEN before ELSE after END ->> 'document_id')::bigint
--       NOT IN (SELECT document_id FROM d) GROUP BY 1;
-- Then, with <run_id> the apply's run id. Expect 0, if nothing else ran after the apply.
SELECT count(*) FROM corpus.documents
WHERE updated_at >= (SELECT min(created_at) FROM corpus.migration_receipts WHERE run_id = <run_id>)
  AND document_id NOT IN (SELECT document_id FROM d);

-- S10 (ledger and revision). Expect 'applied', then 2237 (2236 + 1) if nothing else wrote.
SELECT status FROM corpus.corpus_migrations WHERE natural_id = '0082_adfree_cut_on_rows';
SELECT revision FROM corpus.corpus_revision;

-- S11 (idempotence). Not SQL: re-run scripts/measure/m0082/list_from_rows.py read-only with the
-- Common of the list. Expect listed 0, dropped_segments 0, kg_removed 0, served 3958,
-- unchanged 3958. A second apply is refused with "applied already".

-- S12 (§10; the reviewer's finding 8). Expect 5 (the embeddings stay until the index step).
SELECT count(*) FROM corpus.embeddings WHERE kind = 'insight' AND object_id IN
  ('insight:42801da59b200c7f','insight:1c844ecf98505f35','insight:05b5642414f70c3d',
   'insight:7660c30528d544fd','insight:fc54e5425257c6a7');
-- nli_scores is keyed by insight natural id with no foreign key. Result unknown: record it. A
-- non-zero count is an orphaned cache row, not a defect of the apply.
SELECT count(*) FROM corpus.nli_scores WHERE
  insight_a IN ('insight:42801da59b200c7f','insight:1c844ecf98505f35','insight:05b5642414f70c3d',
                'insight:7660c30528d544fd','insight:fc54e5425257c6a7')
  OR insight_b IN ('insight:42801da59b200c7f','insight:1c844ecf98505f35','insight:05b5642414f70c3d',
                   'insight:7660c30528d544fd','insight:fc54e5425257c6a7');

-- S13: §4 checks 4 and 5 need a seeded clone; the fixture tests cover the three refusals. Run it
-- at prod scale only if the operator wants it.

-- S14 (before-apply twin). Run S1, S2 and S3 before the apply too. Expect 7|7, the 5 insights
-- with 7 support rows, and clusters 2,2,3 in both builds (rhx still the state facts_rows.out
-- measured).

-- S15 (check 6, undo restore): needs a writable rhx clone with before and after digests.
