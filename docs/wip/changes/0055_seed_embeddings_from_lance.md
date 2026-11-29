---
id: 0055_seed_embeddings_from_lance
class: full
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/migrations/m0055_seed_embeddings_from_lance.py
  - src/podcast_scraper/upgrade/rows.py
  - src/podcast_scraper/upgrade/cli_handlers.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0055_seed_embeddings_from_lance — the vectors already in the LanceDB index, as `embeddings` rows

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class.

Why full (database, 2026-11-29): the rows gate (`rows.gate_report`) measures any migration that
writes a row as full, and changing that rule is a decision about the method for every migration
on rows, not about this one. The operator's rule for corpus changes already asks for an outcome
table, an independent reviewer and the operator's go, so the full path adds no step here.

## 1. Intake

- nf-w-public-search (#2681): the index is built from rows, and every vector goes through
  `db.embeddings.get_or_embed`, so the first build on prod embeds every text again.
- Database's option (b), 2026-11-29: seed `embeddings` from the vectors the current index holds.
- #2680: the receipts projection for `embeddings` (kind, object_id, model, text_hash, dims).
- The model: prod's `index_meta.json` names `sentence-transformers/all-MiniLM-L6-v2`, dim 384,
  which is `DEFAULT_EMBEDDING_MODEL` (config.py). Prod's environment override is not checked.
- The first gate run (database, 2026-11-29, code 27e0b33, Common b0c439a without
  `index_rows_from_rows`): 251,757 rows seeded over 3,610 items, verify ok, `gating_moves` {}.
  It is not the measurement: without Common's hook the build makes no insight or quote documents,
  so the seed could not match them. #2698 makes the build refuse that configuration.

## 2. Outcome and baseline

The outcome is embedding work the first rows build on prod does not do. There is no scoreboard
number for it; `gating_moves` must stay {}.

Baseline, the index copy in snapshot-prod-20261129
(`/work/closelistening/snapshots/gate-0055/extract/corpus/search/lance_index`), counted with
lancedb over every row of every table:

| table | rows | by doc_type |
| --- | ---: | --- |
| segments | 124,916 | (no doc_type column) |
| insights | 161,053 | (no doc_type column) |
| aux | 440,002 | quote 312,973; kg_entity 51,224; kg_topic 35,859; summary 29,002; episode_title 3,610; episode_description 3,610; summary_short 3,609; storyline 115 |
| news | 35,271 | (no doc_type column) |
| news_aux | 9,517 | kg_topic 9,517 |

Podcast rows the seed can match, storylines left out: 725,856. Of these, 474,026 (insights
161,053 and quotes 312,973) come only from Common's `index_rows_from_rows` hook.

## 3. Diagnosis by loss

Embedding work lost to the first rows build, by what it re-embeds without the seed:

1. Quotes, 312,973 (aux).
2. Insights, 161,053.
3. Segments, 124,916.
4. KG entities and topics, 87,083 (aux).
5. Summaries, titles and descriptions, 39,831 (aux).
6. News, 44,788, which the seed does not reach (it reads served `podcast_episode` items only).
7. Storylines, 115, which the build embeds from the corpus files.

## 4. Prediction

Dated: 2026-11-29, on snapshot-prod-20261129, gate code 7159971 with Common e6b6918.

- **Seeded:** the gate's `rows_changed_by_table` is `{"embeddings": N}`. N is at most 725,856, and
  at least 251,757 (the first run's count, every kind that does not need the hook). N equals
  `apply_counts.seeded`.
- **Not seeded:** `stored_already` 0 (the copy has no `embeddings` rows before the seed).
  `text_differs`, `not_in_index` and `no_vector_kind` are reported as measured. Their sum with
  `seeded` is the number of documents the rows build makes for the 3,610 served podcast items.
- **The first unhooked run, reproduced:** of the kinds that do not need the hook, 251,757 of 251,830
  index rows were seeded, and 73 were not. The prediction is that those 73 are counted in
  `text_differs` or `not_in_index` (the 11 stale kg_topic rows database counted are among them).
- **Left for the first build:** news 44,788 index rows and storylines 115, plus the podcast
  documents counted as not seeded.
- **Must not move:** `gating_moves` {}. No table but `embeddings` written
  (`rows_changed_by_table` has one key). Verify ok. The undo on the copy deletes N rows and
  leaves 0 seeded rows.
- **Population:** reached, the 3,610 served podcast items. Not reached: the served `news_article`
  items, storylines, unserved items.

## 5. Acceptance

_TODO_: a fresh reviewer reads section 4 before the gate report is read, and adds rows or writes
"complete".

## 6. Build

- The migration: `upgrade/migrations/m0055_seed_embeddings_from_lance.py`, registered in
  `upgrade/registry.py` (the gate runs only a registered migration).
- `rows.gate_report` copies `RowResult.counts` into the report as `apply_counts` (database's ask,
  2026-11-29).
- Scenario tests: `tests/integration/upgrade/test_m0055_seed_embeddings.py`, on a fixture index
  built by the rows build. A seed of an index whose rows match inserts one row per embedded
  document, and a later build embeds nothing. A changed text, an existing key, a document absent
  from the index and a non-English chunk are each skipped and counted. A run without
  `--search-index` is refused. The undo deletes what it seeded.

## 7. Measure

_TODO_: the gate report `0055_seed_embeddings_from_lance.gate.json`, from database's run on
snapshot-prod-20261129 with Common e6b6918, and the undo on the copy.

## 8. Verdict

_TODO_

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_: the run names the index copy's path and the snapshot id it was measured against
(database's review, 2026-11-29); the cut-over runbook checks that Common's entry point registers
`index_rows_from_rows` before the rows build (and #2698 makes the build refuse otherwise).

## Not covered

- Run time and transaction size on prod: one transaction for every item; not measured.
- Storylines are not seeded: the build embeds them from the corpus files (115 in the index).
- News is not seeded: the first build on prod embeds the served `news_article` documents again
  (44,788 rows in the copy's `news` and `news_aux` tables).
- Prod's own index may differ from the snapshot's copy if it was rebuilt after the snapshot; the
  run must seed from the copy the gate measured, or be measured again.
