---
id: 0055_seed_embeddings_from_lance
class: full
status: landed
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
  `index_rows_from_rows`): 251,757 rows seeded over 3,610 items, verify "no verification defined", `gating_moves` {}.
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

Of the 725,856, 602 are stale: rows the file build left that no document has now, so nothing
seeds them and nothing counts them. 29 are of the kinds without the hook (section 7) and 573 of
the hook's kinds, insight 286 and quote 287. 725,856 = 725,210 seeded + 44 `text_differs` + 602
stale (the fable review's re-derivation over all 3,610 served items, 2026-11-30).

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
  (`rows_changed_by_table` has one key). The undo is predicted below.
- **Population:** reached, the 3,610 served podcast items. Not reached: the served `news_article`
  items, storylines, unserved items.

Restated after step 5 with every row it added (the counts by kind come from the seed's own
`apply_counts`, `seeded: <kind>`, `not_in_index: <kind>`, `text_differs: <kind>`):

- **By kind, seeded at most the index's rows of that kind:** transcript 124,916; insight 161,053;
  quote 312,973; kg_entity 51,224; kg_topic 35,859; summary 29,002; episode_title 3,610;
  episode_description 3,610; summary_short 3,609; storyline 0.
- **The hook's kinds are matched:** `seeded: insight` + `seeded: quote` at least 470,000 of the
  474,026 index rows. If their ids differ from the ones the file build wrote, every one is
  `not_in_index`, and this row fails.
- **The kinds without the hook reproduce the first run exactly:** seeded over transcript,
  kg_entity, kg_topic, summary, episode_title, episode_description and summary_short is 251,757,
  and their `text_differs` + `not_in_index` is 73. The assumption: 7159971 makes the same documents
  for these kinds as 27e0b33 did, over the same 3,610 served items.
- **Model and dims:** every seeded row has model `sentence-transformers/all-MiniLM-L6-v2` and
  dims 384, one distinct pair. The seed refuses a vector whose length is not the index's
  `embed_dim`, and an index whose `index_meta.json` has no `embed_dim` (fable review, 2026-11-30:
  without it the length went unchecked).
- **An index of another corpus:** valid, it matches nothing, and an apply that seeded 0 would
  commit and then block the real run as "applied already". The seed refuses when it seeds nothing
  of the vectors the table lacks (`seeded` + `text_differs` + `not_in_index` > 0 and `seeded` 0).
  A table that already holds every vector seeds 0 and is not refused (fable review, 2026-11-30).
- **Verify is no check:** the migration defines no `verify_rows`, so the report says
  `"no verification defined"`. The check is step 7's SQL: `count(*)` on `corpus.embeddings` equals
  N, and the rows whose model or dims differ from the pair above are 0.
- **The sum:** seeded + stored_already + text_differs + not_in_index is the number of distinct
  keys over the items. `duplicate_key` counts a second document of an item with the same key, and
  `no_vector_kind` counts the non-English transcript chunks (the index has no `segment_nonen` table,
  so none of them can be seeded). The apply completes: a document type with no kind would raise.
- **The report's own keys:** `computed_class` "full"; `why` is the one line "N row(s) of
  embeddings written", with no "gating number moved" line.
- **The undo on the copy:** receipts N, restored N, kept 0, items 0 (an `embeddings` row has no
  item), the corpus revision bumped, and `count(*)` on `corpus.embeddings` 0 after it.
- **A second apply on the copy:** seeded 0, stored_already N, text_differs, not_in_index and
  no_vector_kind as the first run's, nothing written, `computed_class` "light".
- **Without Common's hook:** the seed refuses ("index_rows_from_rows") when the corpus has GI rows,
  and writes nothing (database, 2026-11-29).

**Revision R1 prediction** (after the measurement on 0526a14a at 08:34:35Z; the fable review's
findings 1 and 2, section 8):

Dated: 2026-11-30T09:07, on snapshot-prod-20261129, for the re-gate of the commit holding R1 with
Common 6c7c8fc on the same clean clone. It amends the 09:05 version: database's rule for the second
refusal replaces mine, which refused a healthy run where every match was stored already and a few
items were not in the index.

- **The change:** two refusals.
  - An index whose `index_meta.json` has no `embed_dim` is refused (the length check was skipped
    without it).
  - An index that matches nothing is refused: keys were walked and `seeded` + `stored_already` is
    0. A table holding every vector passes (`stored_already` > 0), even with some items not in
    the index. An empty corpus walks no key and passes.
  - Nothing else in the seed or the verify changes.
- **Neither refusal fires on the snapshot:** its `index_meta.json` has `embed_dim` 384, and the
  measured seed is 725,210.
- **Every number equals the 0526a14a report:**
  - 3,610 served items;
  - seeded 725,210 (one row per distinct key, split by kind as section 7's table);
  - `text_differs` 44 (transcript 36, kg_entity 8);
  - `not_in_index`, `stored_already`, `duplicate_key` and `no_vector_kind` 0;
  - rows_changed 725,210; gating_moves `{}`; computed_class full; plan_sha256 901e580ddd45;
  - verify ok with the same message, "… and 384 dims".
- **Only three report keys move:** code.sha, code_digest and measured_at.
- **Not reached:** the 602 stale index rows (section 2) and news, as before.
- **Let through, known:** a partly full table (`stored_already` > 0) with a wrong index commits an
  empty apply and blocks the real run, because a stored key is counted before the index is looked
  at. That is not prod's first run (`stored_already` 0). The recovery is `undo_migration`, which
  records "undone" with no receipts, after which a re-apply runs. An empty corpus commits an empty
  apply too.

The order was wrong, and this states it. The builder edited the migration at about 08:55Z,
before this prediction, with a script whose command named the file only as an argument. The
change gate's edit hook did not see it. The hook refused the next command that named the file,
for want of this prediction and an acceptance. Nothing was committed, formatted or pushed before
both were written.

**Revision R2 prediction** (a change to `upgrade/rows.py`, which is in 0055's import closure, after
the measurement on 01cad3e4 at 13:20Z; found by ingestion, confirmed by database, 2026-11-30):

Dated: 2026-11-30T14:28, on snapshot-prod-20261129, for the re-gate of the readers PR (b) that
holds it, with the Common pin of that re-gate.

- **The change:** `rows._pk` raises `RowsRefused("rows migrations need a primary key; <table> has
  none")` for a table with no primary key. Before, `_pk` was `[]` there, a key `{}` passed
  `_key_values` (`set() == set()`), and `_where` built `and_()` with no condition, so one
  `Rows.update` or `Rows.delete` reached every row. Every `Rows` path names a row through `_pk`
  (`get`, `update`, `insert`, `delete`, the receipt and the undo's restore), so each now refuses
  such a table before any statement runs.
- **What it can reach:** one corpus table has no primary key, `cluster_members`. No registered
  migration names it (the 13 under `upgrade/migrations/`, by a scan of their source), and 0055
  writes only `embeddings`, whose key is `(kind, object_id, model)`.
- **Every number of the 0055 gate stays as on 01cad3e4:** seeded 725,210; `text_differs` 44
  (transcript 36, kg_entity 8); `not_in_index`, `stored_already`, `duplicate_key` and
  `no_vector_kind` 0; rows_changed 725,210 all in `embeddings`; gating_moves `{}`; plan_sha256
  901e580ddd45; verify ending "384 dims". Only code.sha, code_digest and measured_at move.
- **The test, red before the change:** `test_a_table_without_a_primary_key_is_refused_and_no_row_changes`
  seeds two `cluster_members` rows. Before the change, `Rows.update("cluster_members", {}, …)`
  read both as one row (`MultipleResultsFound`); after it, update, delete and get are refused and
  every corpus row is unchanged.
- **Not covered:** a future migration that needs to write `cluster_members` row by row; it would be
  refused and has to give the table a key first. CADR-003 re-publishes a copied cluster build
  instead (database, 2026-11-30).

**Revision R3 prediction** (registering P2.0's migration 0063 in `upgrade/registry.py` and
`cli_handlers.py`, which 0055's open record lists, after the measurement of 2026-12-01T02:52;
operator, 2026-12-01, answered in the database session: "Allow now"):

Dated: 2026-12-01T08:40, on snapshot-prod-20261129, for the re-gate of the P2.0 public PR that
holds it, with the Common pin of that re-gate.

- **The change:** `registry.py` gains one import and one list entry, `m0063` (a rows migration
  writing `sources.type_attrs.feed_podcast_ns`, `content_items.type_attrs` and `source_attrs`,
  with receipts and undo), after `SeedEmbeddingsFromLanceMigration()`, at `to_version` 2.8.13.
  2.8.12 is left for Common's 0062, a record on pr-126 with no module yet (Common's last module is
  0061 at 2.8.11); Common takes no id 0063. The version P2.0 built, 2.8.6, collides with Common's
  0056 and is not this revision. `cli_handlers.py` gains `upgrade feed-snapshot --out DIR
  [--timeout N]` and `upgrade run --database --feed-snapshot DIR`, passed into `options` beside
  `search_index`; `_cmd_run_rows`'s selection is unchanged.
- **What it can reach in 0055:** 0063 writes columns 0055's plan reads, `content_items.type_attrs`
  (0055's documents take `description`, `summary_short` and `summary_bullets` from it,
  rows_source.py 216-256) and the joined `sources` row, but it is not applied where 0055 is
  measured or first applied. The rows runner applies `pending[0]` by id (cli_handlers.py 567-569)
  and does not read `--to`, and `prepare_regime` requires prod's applied set to equal 0055's
  `applied_before`, `[]` (rows.py 594-600). The files runner holds no rows migration at any `--to`
  (runner.py 79-81). `options` enter neither 0055's plan nor its report.
- **Every number of the 0055 gate stays as on ff12b84b (#2725):** seeded 725,210; `text_differs`
  44 (transcript 36, kg_entity 8); `not_in_index`, `stored_already`, `duplicate_key` and
  `no_vector_kind` 0; rows_changed 725,210 all in `embeddings`; gating_moves `{}`; `plan_sha256`
  901e580ddd45; verify ending "384 dims". `code.sha`, `code_digest` (registry.py is in the import
  closure, and m0063 joins it through registry.py) and `measured_at` move; cli_handlers.py is not
  in the closure.
- **The tests:** none new for 0055. `test_registry_is_sorted_by_id` and
  `test_to_version_is_non_decreasing_across_registry` hold with 0063 at 2.8.13; the latter goes red
  if Common gives 0062 anything above 2.8.13.
- **Not covered:** 0055's final outcome is re-measured anyway on a database imported after the
  file migrations (dry rehearsal, 2026-12-01: 5 items differ, exactly the 5 episodes 0054
  renames). That is a separate revision, R4, after Common #126 merges; R3 does not claim it.

**Revision R5 prediction** (plan row 22, public PR `fix/insight-visibility-and-search`; R4 stays
the re-measure after Common #126). Database asked for it before the push, 2026-12-01.

Dated: 2026-12-01T15:30, measured on podcast_test_rehearsal_dry_1201 against the gate's index
(`snapshots/gate-0055/extract/corpus/search/lance_index`, built from snapshot-prod-20261129's files),
code at row 22's head 1573e4e50 against its base a0e400e72. Script: the kg kinds of
`_served_item_docs`, both versions of `rows_source._kg_rows` on every served podcast item, each
key classified as the seed classifies it (`/work/closelistening/public/docs/wip/`
`measure_0055_kg.py` and its output `measure_0055_kg.out`; not committed).

- **The change:** none in 0055's `touches`. Through its import closure (`search/rows_source.py`,
  `search/two_tier_rows.py`, `db/graph.py`, `db/intents.py`) two things move its documents:
  - a KG document names the canonical entity (row 22 M1): its id is `kg_<kind>:<scope>:<canonical
    natural id>`, its embedding key `<item>#<canonical natural id>`, its text the item's own node's
    (the first member in the KG file's node order). Two members of one group in an item are one
    document, the first in node order; the others are gone, not duplicates;
  - an insight is shown only grounded and quoted (row 22 A), so fewer insight documents exist.
- **The fold:** 22,039 keys of the 3,610 items move from an alias to its canonical and become 21,925
  keys; 114 are folded away (two members of one group in one item). `duplicate_key` stays 0: the
  fold is done before the key, so 0055 never sees a second document with one key and refuses nothing.
- **Which vector a moved key takes:** the gate index's row with the canonical's id in that item, when
  the item's KG file had the canonical's own node and that row's text is the first member's text;
  else none (`not_in_index` or `text_differs`) and the first rows build embeds it.
- **Expected kg counts on the dry DB, before → after:**
  - kg_entity: seeded 51,195 → 49,689; `not_in_index` 4 → 1,334; `text_differs` 8 → 70;
  - kg_topic: seeded 35,847 → 15,252; `not_in_index` 0 → 20,595; `text_differs` 0 → 0;
  - kg seeded 87,042 → 64,941 (−22,101); kg left for the first build 12 → 21,999.
- **Insight and quote, not measured through the seed:** Common's `index_rows_from_rows` is not
  installed in public's environment, so I could not run its documents. On the dry DB the shown rule
  takes the served podcast items' insights 160,687 → 157,860 (−2,827) and quotes 312,686 → 312,629
  (−57, against the base's `_quote_ok`). If the hook reads `intents.item_insights`, `seeded: insight`
  falls by at most 2,827 and `seeded: quote` by at most 57; the removed documents are walked by no
  key, so no count names them, and their index rows are left to the build's sweep.
- **Every other kind unchanged:** transcript, summary, episode_title, episode_description and
  summary_short documents are made by code row 22 did not change in their text or key
  (`_chunked_documents` is a refactor of `_docs`, the same documents).
- **Must not move:** `gating_moves` {}; only `embeddings` written; the undo as R1.
- **Moves:** seeded, `not_in_index` and `text_differs` as above; `plan_sha256`, code.sha,
  code_digest, measured_at.
- **Not covered:** the numbers on snapshot-prod-20261129 (the gate's database), which I did not
  measure; the insight and quote kinds through Common's hook (above); the cost of the first build's
  ~22,000 extra embeddings (local MiniLM, not measured).
- **Against the gate on 45b9bd019** (podcast_test_gate0055, report `0055-gate-2730-45b9bd01.json`):
  kg_topic seeded 15,252 and `not_in_index` 20,595 exact; kg_entity `text_differs` 70 exact;
  kg_entity seeded 49,693 (R5 49,689, +4) and `not_in_index` 1,331 (R5 1,334, −3). The script
  above made per key and run at 6789ebe41's src on both databases (EXIT=0 each) reproduces both
  sets of totals exactly. Its key diff is 4 keys only on the gate DB and 3 only on the dry DB, all
  persons in the 4 items Common's 0054 renames (its record, lines 26-28). The dry DB was imported
  after 0054's file renames, the gate DB from snapshot-prod-20261129's files without them, and the
  gate index was built from the pre-0054 files:
  - only on the gate DB, each `seeded`:
    `01a1f60c-1b1f-7366-a794-20e0b0bcdc8a#person:unresolved-christina-01a1f60c-1b1f-7366-a794-20e0b0bcdc8a`,
    `https://feedhost.fm/0bd4e0c4b520`,
    `https://feedhost.fm/d9e40d2855d8`,
    `7c624127-5f6f-42b8-974e-ca4e131a19a1#person:iryna-krasnoshtan`;
  - only on the dry DB, each `not_in_index`:
    `01a1f60c-1b1f-7366-a794-20e0b0bcdc8a#person:cristina-cordova`,
    `https://feedhost.fm/05e11b916dde`, `https://feedhost.fm/11393f1735da`;
  - 7c624127 has no dry-only key, checked: `person:adam-reichert`'s canonical is
    `person:adam-reichardt` in both databases, so on the dry DB its 0054 node (adam-reichardt) and
    its adam-reichert node are one document, key
    `7c624127-5f6f-42b8-974e-ca4e131a19a1#person:adam-reichardt` (`not_in_index` on both);
  - prod runs 0055 after 0054, so prod has the dry DB's shape, and the 3 new names are embedded by
    the index build.

**Revision R6 prediction** (plan row 24, public branch `feat/rows-nightly-and-plan-stability`
from e63cd4e3a; R4 stays the re-measure after Common #126). Database's order, 2026-12-02: a rows
plan must not depend on when the corpus was imported.

Dated: 2026-12-02T03:55, code at e63cd4e3a, no gate run yet.

- **The change, in `upgrade/rows.py` only:**
  - an input's hash (`Rows._read`) leaves out `write_set(table)`: the columns whose server default
    is a clock (`now()`, `current_timestamp` and the like) or that have an `onupdate`, read from the
    schema module. Dry0066's measure (database, 2026-12-02): content_items 1804 differed only in
    `created_at`/`updated_at` between gate0063's DB and dry0066's;
  - a row's plan name (the `inputs` keys, the names under `written_sha256`, and the `meta` of a row
    with no item) is `<table>:["<natural_id>"]` where the table has a one-column unique constraint
    on `natural_id`; else the primary key, as now;
  - receipts are unchanged: whole rows, keyed by the primary key, so undo is untouched.
- **What it does to 0055:** none of its numbers. Its only `ctx.rows` call is the insert at
  m0055:199; it reads no row through `ctx.rows`, so every plan row's `inputs` is `{}` before and
  after. It writes `embeddings` only, which has no `natural_id`, so the written names and
  `written_sha256` are unchanged; `meta` is the item's natural id already (`Rows.plan`).
- **Must not move:** `plan`, `plan_sha256` (b5180c59b392 in the shipped outcome), `apply_counts`,
  `rows_changed_by_table` (`{"embeddings": …}` only), `gating_moves` {}, `verify`, the undo.
- **Moves:** `code.sha`, `code_digest` (rows.py is in the closure), `measured_at`.
- **Evidence before the edit:** `test_two_imports_of_one_corpus_give_equal_plans_for_0055` (new,
  tests/integration/upgrade/test_rows_plan_stable.py) passed at e63cd4e3a while the read-every-row
  and 0063 cases failed: 0055's plan was already equal across two imports.
- **Not covered:** the gate on snapshot-prod-20261129 is not re-run for this prediction yet. Two
  imports that drew other surrogate ids still give other plans: a table with no `natural_id` (an
  `item_id`-keyed one) is still named by its primary key, and every hashed row still holds its
  surrogate columns (`item_id`, `source_id`). 0055 reads no row; 0063 reads `sources` and
  `content_items`, both named by `natural_id` but hashed with their ids; Common's 0066 reads
  `item_nodes` and other `item_id`-keyed tables. The test's two databases are fresh, so their ids
  are equal. The write set reads declared defaults only, so it cannot see a column an importer
  stamps with the clock itself and that has no server default: `cluster_builds.published_at`
  (importers/corpus_groupings.py:480), `enrichment_builds.published_at` (importers/
  corpus_enrichments.py:277, 400), `projection_builds.published_at` (projections.py:579, a Python
  `now`); nor `identity_changes.decision_id` (`gen_random_uuid()`, a surrogate drawn at write). Two
  imports differ in all four; 0055 reads none of them; whether Common's 0066 reads `cluster_builds`
  or `enrichment_builds` I did not check. (Added from R6's acceptance row 5.)

**Revision R7 prediction** (plan row 24 items 1 widened and 9, same branch). Database's orders,
2026-12-02: a plan must not depend on where prod's sequences stand (a retried import, a rehearsal);
and a rows-regime plan row carries `inputs_sha256` in place of the per-key `inputs` map (0066's plan
is 39,990,296 bytes, almost all of it `inputs`).

Dated: 2026-12-02T05:58, code at 7848c6422 (R6 at 9af952f41), no gate run yet. (First written
07:25, the local clock's time and not UTC; corrected before the acceptance.)

- **Item 1, in `upgrade/rows.py`:**
  - a referenced row is named by its natural key: `natural_id` where its table has that unique
    key; else its first unique constraint whose values are all set and that holds neither its own
    serial key nor a column referencing its own table; else its primary key when that has no serial
    column; else the sha256 of its content (the build tables). Every foreign-key column in a name or
    key is replaced by the referenced row's natural key, through the schema's foreign keys and a
    declared `REFERENCES` for the two integer references with none (`assets.owner_id` by
    `owner_kind`, `identity_clusters.cluster_id` = an entity);
  - a hashed input leaves out the row's own serial key, the write set, and every foreign-key column,
    and holds instead each foreign key's referenced natural key;
  - the write set adds random defaults (`gen_random_uuid()`, so `identity_changes.decision_id`) and
    a declared `IMPORT_STAMPED` (the four build tables' `published_at`);
  - a plan name of a table with no `natural_id` and a primary key with no serial column renders as
    before when no key column is a foreign key: `<table>:[<key values in key order>]`;
  - receipts are unchanged: whole rows, keyed by the primary key.
- **Item 9, in `upgrade/rows.py` and `upgrade/outcome_hook.py`:**
  - `Rows.plan()` gives `{meta, counts, inputs_sha256, written_sha256}`; `inputs_sha256` is `_sha`
    (canonical JSON, rows.py:236-238) of the sorted per-key map that was `inputs`;
  - the gate report adds `plan_inputs` (`{meta: per-key map}`), which `build_outcome.py` does not
    copy, so the shipped outcome holds the hashes only; `rows_gate` writes it beside the report as
    `<report>.inputs.json` (ignored by git) and not into the tracked `.gate.json` (acceptance R7
    row 1);
  - the apply's plan diff stays per plan row (`fields` now names `inputs_sha256`); a stop prints,
    for each differing row, the per-key map it computed; `_inputs_only` treats `inputs_sha256` as
    it treats `inputs` (the file regime keeps `inputs`).
- **What it does to 0055:**
  - item 1, none of its numbers. Its one `ctx.rows` call inserts into `embeddings`
    (m0055:199-211), whose key `(kind, object_id, model)` is text, holds no foreign key and no
    serial column, so every written name renders byte for byte as now and `written_sha256` is
    unchanged. It reads nothing through `ctx.rows`, so each per-key map stays `{}`;
  - item 9, the format: each of the 3,610 plan rows loses `"inputs": {}` and gains
    `"inputs_sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"` (the
    sha256 of `{}`); `meta`, `counts` and `written_sha256` are equal row for row.
- **Must not move:** the plan's 3,610 `meta` values, every row's `counts` and `written_sha256`,
  `apply_counts`, `rows_changed` 703,109, `rows_changed_by_table` `{"embeddings": 703109}`,
  `gating_moves` {}, `verify`, the undo.
- **Moves:** `plan` by the format change above only, so `plan_sha256` goes from
  b5180c59b392bb79… to exactly b521446d290c487516048759f1522f5d94264add8d772b4ac144c39c4d409f83
  (computed by applying the format change to the shipped outcome's plan: scratchpad
  `predict_0055_plan.py`, which also recomputes the shipped b5180c59b392bb79… from the file);
  `code.sha`, `code_digest`, `measured_at`.
- **Evidence before the edit:** at 7848c6422 with the test's second database's corpus sequences
  advanced by 1,000 before its import, `test_two_imports_of_one_corpus_give_equal_plans_for_0055`
  passed while the read-every-row and 0063 cases failed (pytest on
  tests/integration/upgrade/test_rows_plan_stable.py: "5 failed, 3 passed"; the 0063 diff is
  `documents:[1]` against `documents:[1002]` and other input hashes).
- **Not covered:** the gate is not re-run for this prediction yet. A surrogate id inside a JSON
  column (none is known to me; I did not grep the JSONB columns' contents) is hashed as written.
  A table whose name falls to the content hash is named by its whole content, so two rows with the
  same content share a name. 0063's plan moves (it hashes `sources` and `content_items`, whose
  `source_id` and `artwork_asset_id` now resolve): its re-gate and outcome rebuild are its own
  record's, not this one's. A plan row whose inputs differ now says only that it differs at the
  outcome; which key differs is in the gate's local `.gate.inputs.json` and the stop's printout,
  not in git.

**Revision R8 prediction** (database's review pass 2, R6, 2026-12-03, option B). 0055 wrote
702,992 receipts on g66 (`g66_6b548ef`, read-only: scratchpad `g66_receipts.sql`, 2026-12-03
13:27Z, "0055_seed_embeddings_from_lance | 702992 | 286 MB"), one per vector, 286 MB of rows
(pg_column_size) plus three indexes
(pkey 41 MB, `migration_receipts_run_idx` 57 MB, `migration_receipts_migration_idx` 12 MB), from
about 3,600 items. Database's ruling: one receipt per item per insert-only projected table, with
RFC-135 §2 and §4 amended in the same commit.

Dated: 2026-12-03T13:23, code at 45297c246, no gate run yet. (First written at 13:19 as
"13:25", a time no clock gave; the session transcript records that edit at 13:19:30Z. A first
reviewer accepted it with ten rows at 13:21Z; the block "Added from R8's acceptance" below folds
those rows in and was written at 13:23, so the acceptance in section 5 is a second, fresh review
of this text.)

- **The change, in `upgrade/rows.py` and RFC-135:**
  - an insert into a `PROJECTED_RECEIPTS` table (`embeddings` only) is counted in the plan as now
    (`writes`, `written`, `by_table` and `receipts` per row, in `_receipt`), but its receipt is
    held: one receipt per plan row per table, `before` null, `after` the list of the rows'
    projections in insert order, `target_key` `{"plan":"<plan key>"}`. A held receipt is written
    when the next projected insert names another plan row, and by `Rows.flush()`, which the runner
    calls when `apply_rows` returns, before the plan, the surfaces and `verify_rows`;
  - `seq` numbers receipt rows (a new `receipt_rows` counter); `receipts` keeps counting changed
    rows, the number every report calls `receipts` or `rows_changed`;
  - the undo expands a list receipt and judges each member by today's rule for a projected row:
    absent is restored, equal to its projection is deleted, anything else is kept and named by its
    key, `embeddings ["<kind>","<object_id>","<model>"]` as now. A per-row receipt written before
    the change undoes as now.
- **What it does to 0055:** m0055 inserts item by item (the loop at m0055:174-211, `item=` on
  each insert), so an item's vectors are contiguous and each plan row gets exactly one receipt.
- **Must not move:** `plan`, `plan_sha256` (5fc2196f886d… in the shipped outcome), `apply_counts`
  (seeded 700,145, not_in_index 21,926, text_differs 106, the rest 0), `rows_changed` 700,145,
  `rows_changed_by_table` `{"embeddings": 700145}`, `gating_moves` {}, `applied_before` [],
  `computed_class` full, `verify` ok ending "384 dims". `gate_report` takes `rows_changed` from
  `result["receipts"]` and `rows_changed_by_table` from `result["receipts_by_table"]`
  (rows.py:1155-1169), both still per row.
- **Moves:**
  - receipt rows written by one 0055 apply: 700,145 → 3,610, one per plan row;
  - the undo: `restored` 700,145 and `kept` 0 as before; its result's `receipts` (receipt rows
    read) 700,145 → 3,610;
  - the run result gains `receipt_rows` (3,610); the gate report does not copy it;
  - `code.sha`, `code_digest` (rows.py is in the closure), `measured_at`.
- **Not predicted in integers:** `migration_receipts`' size after the apply (heap and the three
  indexes). It is measured on `podcast_test_r6`, a clone of `podcast_test_gate0055`, with the
  receipts that run adds counted apart from the 1,450,420 an earlier, undone run left there.
- **Evidence before the edit:** the shipped outcome
  (`src/podcast_scraper/upgrade/outcomes/0055_seed_embeddings_from_lance.json`, read by scratchpad
  `outcome_count.py`): "plan_rows 3610 writing 3610 sum 700145", plan_sha256
  5fc2196f886dcb029fdaf82c58b60b7885c45f20f68dfb6f17c706663a69ecac. No test or gate run. RFC-135 lines 126-129 (a receipt per `ctx.rows` call),
  224-233 (the undo locks each row and compares it with `after`) and 362 (the census) are the
  contract this amends.
- **Not covered:** no code deletes receipts (grep of src, scripts and tests for a delete on
  `migration_receipts`: none), so an undone run's receipts stay; this change does not touch them.
  The census test RFC-135 line 362 names does not exist in the tests (grep for "census" in tests:
  no match in upgrade tests); this revision adds it. Common's row migrations were not read for
  inserts into `embeddings`; in this repo only m0055 inserts there (grep of
  `src/podcast_scraper/upgrade/migrations`). A migration that interleaves inserts of two plan rows
  into `embeddings` gets one receipt per run of contiguous inserts, more than one per plan row.
- **Added from R8's acceptance (rows 1 to 10):**
  - measured, not only predicted, on `podcast_test_r6` after a real apply: `SELECT count(*),
    sum(jsonb_array_length(after)) FROM corpus.migration_receipts WHERE run_id = <the apply's run>`
    gives exactly 3,610 and 700,145; the undo's `restored` 700,145, `kept` 0, `receipts` 3,610. The
    1,450,420 receipts an earlier, undone run left (`corpus_migrations` id 8) stay in that
    database and are not predicted;
  - the undo branches on `isinstance(r.after, list)`, never on `target_key`'s shape; a per-row
    receipt written before the change still undoes as now (the existing tests);
  - order: any receipt of another table first writes the held one, so `seq` follows the order of
    the writes; a test inserts into `embeddings`, then updates another table, and undoes both;
  - `result["receipts"]` is changed rows on an apply and receipt rows on an undo
    (cli_handlers.py:536 prints 700,145 for 0055's apply and 3,610 for its undo); the undo's
    `restored`, `kept` and `kept_keys` count rows (list members);
  - `Rows.flush()` runs when `apply_rows` returns and before `rows.plan()`, in a dry run too; an
    exception before it rolls the transaction back with nothing held written;
  - tests: the census (every row that differs after a test migration is in exactly one receipt,
    list members counted); a list receipt of at least three members (one `item=`) undone whole,
    which a mutant that skips one member fails; one list receipt mixing an absent member
    (restored), an equal one (deleted) and a rewritten one (kept, named by key); a `RowsRefused`
    after a held insert leaves no receipt; `test_an_embeddings_receipt_keeps_the_key_and_text_hash_
    not_the_vector` reads `after` as a list;
  - Common's row migrations change nothing unless they insert into `embeddings`
    (`_refuse_projected` allows only inserts there); RFC-136's "one receipt per row" is about
    another table and is not amended;
  - RFC-135 is amended at lines 125-129, 224-233 and 362, and the `Rows` docstring (rows.py:500)
    with it, and states (database's ruling, 2026-12-03) that an undone run's receipts stay as the
    audit trail and nothing reads them after the undo. Only `code.sha`, `code_digest` and
    `measured_at` move in the gate report.

## 5. Acceptance

Fresh reviewer (advisor, 2026-11-29, minutes 5). It read sections 1 to 4, the migration and
`rows.gate_report`, and no gate report. All its rows are added to section 4 above:

1. The split by kind, with a floor for insights and quotes, a ceiling for each kind, and storyline 0.
2. One model and dims pair over the seeded rows. The seed did not check dims, so it now refuses a
   vector whose length is not the index's `embed_dim`.
3. Verify is vacuous ("no verification defined", rows.py); a real check is named for step 7.
4. The sum counts distinct keys. A second document with the same key was dropped silently, and is
   now counted as `duplicate_key`.
5. The undo as `undo_migration` reports it.
6. A second apply.
7. The report keys `gate_report` derives.
8. The 73 as an exact split over the kinds that need no hook.

Spot checks for step 8:

- one transcript row: the index row's text, its sha256 against the receipt's `text_hash`, and a
  re-embedding with all-MiniLM-L6-v2 against the stored vector;
- one insight and one quote: the object id is the node's `source_id`, and a node shared by two
  items would abort the run on the key;
- one summary (`natural_id#b…`) and one kg_entity (`natural_id#…`);
- one of the 73 misses: the index row exists with a different text, and nothing was written for it;
- `SELECT DISTINCT model, dims` on the copy after the apply, against the model prod's rows build
  passes (config and its env override), not only `index_meta.json`.

Corrections it found, made above: "verify ok" claimed a check that does not exist; the sum
missed the dedupe; the undo prediction lacked `kept`.

Not read by the reviewer: `rows_source._docs` for the hook's id scheme, and where the rows build's
`model_id` comes from on prod.

MISSED: the code changes made from rows 2 and 4, and the refusal without the hook, were first
written to the tree before this section was filled, by a script the change-gate hook did not see.
The review had returned by then; the record had not yet said so.

**Revision R1 acceptance** (fresh reviewer: advisor, 2026-11-30, about 2 minutes. It read
sections 1 to 5, the R1 diff, m0055 lines 100-279 and rows.py 473-515 and 662-840, and no gate
report.)

Dated: 2026-11-30T09:08

ACCEPTANCE R1: ACCEPT WITH ROWS. The rows, for the re-gate of the commit holding R1
(snapshot-prod-20261129, Common 6c7c8fc):

1. The report's `code.sha` is the R1 commit, `code.dirty` false, gate EXIT 0, and no RowsRefused
   in the run.
2. `apply_counts`:
   - seeded 725,210;
   - `text_differs` 44 (transcript 36, kg_entity 8);
   - `not_in_index`, `stored_already`, `duplicate_key` and `no_vector_kind` 0;
   - 3,610 items in `apply_message`;
   - the `seeded: <kind>` split identical to the 0526a14a report.
3. `rows_changed` 725,210; `rows_changed_by_table` exactly `{"embeddings": 725210}`;
   `gating_moves` {}; `computed_class` "full"; `plan_sha256` 901e580ddd45.
4. `verify.ok` true, its message ending "model sentence-transformers/all-MiniLM-L6-v2 and 384 dims".
5. A JSON diff of the R1 report against the 0526a14a one changes only `code.sha`, `code_digest` and
   `measured_at`, the plan included.
6. The commit's tests pass, by name, with the existing dims-mismatch refusal test:
   - `test_an_index_without_embed_dim_is_refused_and_nothing_seeded`;
   - `test_an_index_that_holds_none_of_the_served_vectors_is_refused_not_applied`;
   - `test_a_seed_on_a_table_already_holding_every_vector_is_not_refused`;
   - `test_the_undo_leaves_a_row_that_was_there_before_the_seed`.
7. Prod runbook condition, not a gate number: the prod apply is accepted only if its seeded count
   is within item drift of 725,210.
   - The refusal catches only a total miss.
   - An index that matches partly (an older copy of this corpus's index) commits the rows it
     matched and blocks the real index as "applied already" until `undo_migration`.
   - Those rows are still valid (text equality), so this is a recovery cost, not corruption.

Its judgement:

- No false refusal on prod.
- A table holding every vector is not refused.
- A refusal rolls back the ledger's "applied" row, and the ledger records the run as "refused"
  (rows.py:683, 751-771, 482-499).

Its findings, not blocking:

- The dims message interpolates the raw `dims`. Fixed: it uses `self._dims`.
- A non-integer `embed_dim` raised ValueError, recorded as "failed". Fixed: it is refused.
- Out of R1's scope, before R1: no code check that `index_meta.embedding_model` is the model
  prod's rows build uses. Condition 3 covers it.

**The reviewer's second report**, against the amended rule (section 4, 09:07):

Dated: 2026-11-30T09:09

ACCEPTANCE R1: ACCEPT WITH ROWS. Its integers are right and complete: both refusals only raise, so
no count, receipt or plan entry moves. Rows added to those above:

1. The committed refusal is the 09:07 rule, and its message names the walked counts.
2. Row 6's tests include `test_a_full_table_with_an_item_the_index_lacks_is_not_refused`. The
   wrong-index test's second seed proves the refusal leaves no "applied already" block.
3. `make ci-fast` exits 0 on the commit holding R1.
4. The let-through is stated in section 4: a partly full table with a wrong index, and the empty
   corpus. Its recovery is `undo_migration` (rows.py 922-956). A later tightening, not in R1:
   count the stored keys the index also holds, and refuse when that is 0 too.

**Revision R2 acceptance** (fresh reviewer: advisor, 2026-11-30, about 10 minutes. It read the
record's sections 1 to 5, rows.py 80-410, 500-530 and 660-999, the new test with its fixtures,
m0055 185-215 and its imports, and outcome_hook.py 231-259; it ran a SQLAlchemy compile check and
the no-primary-key enumeration, not the test.)

Dated: 2026-11-30T14:32

ACCEPTANCE R2: ACCEPT WITH ROWS. The prediction's integers are right: the change adds one raise on
a table with no primary key, and the only such table is `cluster_members` (62 corpus tables);
`embeddings` keeps `['kind', 'object_id', 'model']`, so every `_pk` call 0055 reaches returns what
it returned on 01cad3e4, and no count, receipt, plan row or `plan_sha256` moves. `code_digest`
does move, as m0055 imports `..rows`. m0055 writes only `ctx.rows.insert("embeddings", …)`, and no
module under `upgrade/migrations/` names `cluster_members`. A `RowsRefused` inside `_apply_in`
rolls the transaction back, the ledger's "applied" row included, and is recorded as refused. One
sentence of the prediction is false: `Rows.insert` reads `t.primary_key.columns` itself and runs
its INSERT before `_row_name` reaches `_pk`, so an insert into such a table failed after the
statement (rolled back, recorded `failed`), not before it. Rows:

1. `Rows.insert` refuses before its INSERT: it takes its key columns from `_pk(t)`, or the sentence
   is narrowed. Either way the test adds an insert into `cluster_members` to its refused writes and
   still ends with every corpus row unchanged.
2. The commit holding R2 changes `upgrade/rows.py` and `tests/unit/podcast_scraper/upgrade/test_rows.py`
   and nothing else under `src/`; anything else in the same PR is outside this acceptance.
3. The test is shown red at the parent commit and green at the R2 commit, by name, with the command
   and its PASS/FAIL line in section 7.
4. The gate report of the PR holding R2 differs from 01cad3e4's only in `code.sha`, `code_digest`
   and `measured_at`, and `rows_changed_by_table` is exactly `{"embeddings": 725210}`.
5. `make ci-fast` exits 0 on the R2 commit.

Its findings, not blocking:

- `test_rows.py`'s `items` fixture inserts a source with `content_type="podcast"`, which
  corpus_0024's `sources_content_type_check` refuses; whoever merges second owns it.
- `RowsRefused`'s docstring lists three causes; the dims, no-match and no-key refusals are not
  among them.
- `undo_migration` now raises from `_pk` for a receipt naming a table without a key; with row 1
  such a receipt cannot exist, so it is unreachable.
- `gate_report` has no `RowsRefused` handler; unchanged by R2 and not reachable for `embeddings`.

**Revision R3 acceptance** (fresh reviewer: advisor, 2026-12-01, about 12 minutes. It read the draft, the record's sections 1 to 5 with R1's and R2's acceptances, and on origin/feat/corpus-database-release (d292d0e0): registry.py whole, m0055 whole, outcome_hook.py whole, rows.py 560-640, 680-735 and 801-860, cli_handlers.py 270-335, 376-452, 495-616 and 656-657, runner.py 60-110, change_gate.py 171-420, corpus_change_gate.py (grep), rows_source.py 195-300 and its imports, config/corpus_change_gate.json, test_registry_consistency.py, test_change_gate.py 345-353, test_end_to_end.py 80-100, the shipped outcome's top-level keys; on Common: the to_version of every migration module on origin/pr-126 and origin/feat/corpus-database-release, index_rows_db.py's selects, and the header of 0062's record. It computed 0055's import closure on a `git archive` of the release tip (543 modules, digest 914cdf72ae75, equal to the shipped outcome's) and ran no gate, test or database query. Its draft-correction row 1 is applied in the prediction above.)

Dated: 2026-12-01T08:42

ACCEPTANCE R3: ACCEPT WITH ROWS. Registering 0063 cannot move a 0055 gate number, because 0063 is not applied where 0055 is measured or first applied. The gate selects by id (`scripts/measure/corpus_change_gate.py:244`), `applied_before` is the copy's rows ledger (`rows.py:811, 839`; `[]` in the shipped outcome), and the plan is 0055's own apply over rows 0063 has not written; on prod `_cmd_run_rows` applies `pending[0]` sorted by id (`cli_handlers.py:567-569`, `registry.get_migrations` sorts by id) and `prepare_regime` requires prod's applied set to equal `applied_before` `[]` (`rows.py:594-600`), so 0063 cannot run before 0055. registry.py is in 0055's closure (`upgrade/__init__.py:27`), cli_handlers.py is not, so `code_digest` moves and `plan_sha256` does not. Rows:

1. (Applied before commit) Section 4's R3 text names the read set, the 2.8.12 reservation, the `pending[0]` mechanism and the two property tests.
2. The PR's diff to `upgrade/registry.py` is one import and one list entry for m0063 (and its comment); to `upgrade/cli_handlers.py` only the `feed-snapshot` subcommand, the `--feed-snapshot` option and its passthrough into `options`; `_cmd_run_rows`'s selection and the `search_index` passthrough (581-582) unchanged; no other file under `src/podcast_scraper/upgrade/` but m0063's own module and 0063's outcome. Anything else in the PR is outside this acceptance.
3. The gate report of the PR holding R3 is measured on its final head (m0063 and everything it imports join 0055's closure through registry.py, so any later edit to 0063's code re-stales 0055), code dirty false, and differs from the ff12b84b report only in `code.sha`, `code_digest` and `measured_at`: `applied_before` `[]`, `rows_changed_by_table` exactly `{"embeddings": 725210}`, `plan_sha256` 901e580ddd45, seeded 725,210, `text_differs` 44 (transcript 36, kg_entity 8), `not_in_index`, `stored_already`, `duplicate_key`, `no_vector_kind` 0, verify ending "384 dims". The outcome is rebuilt from it and its sha256 named in section 8's Outcome paragraph.
4. 0063's `to_version` is 2.8.13 with a registry comment that 2.8.12 is left for Common's 0062; the convention (Common 0062 = 2.8.12, Common takes no id 0063) is written into 0055's record and told to ingestion for the 0062 record. `test_registry_is_sorted_by_id` and `test_to_version_is_non_decreasing_across_registry` pass by name.
5. The same PR carries 0063's record at `docs/wip/changes/0063_<the migration's exact id>.md`, its `.gate.json`, its shipped outcome with the sha256 named in step 8, scoreboards/plan_sha256/episode_deltas equal to its gate report and a GO verdict, or CI is red (`test_every_registered_migration_under_the_regime_is_allowed_to_land`). That test and `make ci-fast` exit 0 on the R3 commit, by name.
6. 0063's record (not 0055's) states which keys of `content_items.type_attrs` 0063 writes and that `description`, `summary_short` and `summary_bullets` are not among them; if they are, 0055's R4 re-measure must account for changed documents and the later rows build re-embeds those keys. 0055's section 10 names the prod order: 0055 applied before 0063.
7. registry.py and cli_handlers.py are content code and 0055 lists both under `touches` and is measured, so `check_edit` needs sections 4 and 5 each with a `Dated:` later than 2026-12-01T02:52 before the edit.

Its findings, not blocking:

- The release tip d292d0e0's closure digest equals the shipped outcome's (914cdf72ae75): the commits since ff12b84b do not touch the closure.
- The closure is 543 modules on the tip; section 6 says 529 and 531, older counts.
- 0063's own outcome will need `applied_before == ["0055_seed_embeddings_from_lance"]`, i.e. gated on a copy with 0055 applied; after both apply, a rows build re-embeds any document whose `type_attrs` text 0063 changed. 0063's record, not this one.

**Revision R6 acceptance** (fresh reviewer: advisor, 2026-12-02, about 15 minutes. It read the record's sections 1 to 5 with the R6 prediction and the section 8 Outcome paragraph, rows.py 100-420, 619-635, 668-723 and 801-846, m0055 whole, tests/integration/upgrade/test_rows_plan_stable.py whole, schema.py's `embeddings` table (905-922) and, by grep, every `natural_id` UniqueConstraint, `server_default`, `onupdate` and DateTime column, corpus_0005_entities.py 60-82, corpus_0024_integrity.py 150-182 and 215-225, importers/corpus_groupings.py 470-485 and 323-324, importers/corpus_enrichments.py 270-280, projections.py 575-585, and the shipped outcome's plan through a script over `upgrade/outcomes/0055_seed_embeddings_from_lance.json`; it ran one read-only catalog query (information_schema.triggers, pg_trigger, information_schema.columns) against five migrated databases in another worktree's test-db container, and no test, gate, import or write.)

Dated: 2026-12-02T04:00

ACCEPTANCE R6: ACCEPT WITH ROWS. The prediction's integers for 0055 are right. 0055's only `ctx.rows` call is `ctx.rows.insert("embeddings", {...}, item=item.item_id)` (m0055:199-211); `_served_item_docs` (m0055:91-95), `_stored` (59-67) and `verify_rows` (239-258) read through `conn`, never `ctx.rows`, so `Rows._read` (rows.py:257-266) and its `_sha`/`write_set` never run for 0055 and `reads` stays `{}` (the shipped outcome: 3,610 plan entries, 0 with a non-empty `inputs`). `Rows.insert` (297-310) reads the after state through `_state`, not `_read`, and calls `_receipt(t, key, None, state, item)`; `_receipt` (380-404) names the plan row through `_meta` with an int `item`, which returns `item_id:<n>` (167-174) before any fallback, and appends `_row_name` to `written`; `_plan_name`'s natural-id branch cannot fire for `embeddings`, which has no `natural_id` column and no UniqueConstraint at all (schema.py:905-922: pk `(kind, object_id, model)`, two CheckConstraints, one Index). Receipts keep `target_key` from `_key_values` (400) and the projected state (401-402, `PROJECTED_RECEIPTS` 183-185), untouched. `plan()` (346-378) maps `item_id:` keys to natural ids and hashes `written`; the shipped plan's 3,610 `meta` values are bare natural ids (0 with an `item_id:` prefix, 0 of the `table:[…]` form), `counts` sum to 703,109 all in `embeddings`, `plan_sha256` b5180c59b392bb79…. `gate_report` (801-846) takes `apply_counts` from the migration's own `counts` (m0055:156-167, 226-229), `rows_changed`/`rows_changed_by_table` from the `Rows` counters (388-389), `verify` from `verify_rows` (718-721) and `gating_moves` from the scoreboard; none touches a changed function. `code_digest` moves (m0055:32 imports `..rows`). So `plan`, `plan_sha256`, `apply_counts`, `rows_changed_by_table`, `gating_moves`, `verify` and the undo cannot move, provided rows 2 and 3 hold. Rows:

1. The new write-set test is red as written and must be fixed before the commit: `assert triggers == []` (test_rows_plan_stable.py:222) meets two triggers every migrated database carries on `corpus.entities`: `entities_canonical_default` (corpus_0005_entities.py:75; no later revision drops it, by grep of `migrations_corpus/versions/`) and the constraint trigger `entities_canonical_is_canonical` (corpus_0024_integrity.py:179, dropped only in its downgrade, line 222). Observed read-only on five migrated test databases: `information_schema.triggers` returns three rows on `entities` (INSERT for canonical_default; INSERT and UPDATE for is_canonical). Neither stamps a clock (one sets `canonical_id := entity_id`, the other only raises), so narrow the assertion to triggers whose function source names a clock function, or allow-list these two by `trigger_name` with the reason, and say which in section 6. Not a 0055 number; a condition because the prediction cites this test as the change's evidence.
2. Invariants the implementation must keep, each checked by the re-gate in row 5: `_plan_name`'s fallback is byte-equal to `_row_name` (same `json.dumps(..., separators=(",", ":"), default=str)`, rows.py:156-159); the `item` path of `_meta` (173-174) and `plan()`'s `meta(k)` (362-365) still give the bare natural id, not `content_items:["…"]`; `_seen` (263-264, 307) and `target_key` (400) stay primary-key based; `write_set` is evaluated only in `_read` (or at least never raises for any corpus table: the new test walks every table through it).
3. The re-gate of the commit holding R6: on snapshot-prod-20261129 (`podcast_test_gate0055`) with the current Common pin, final head, `code.dirty` false, EXIT 0, no RowsRefused; against the d7897647b report (sha256 07173362cd66…) it differs only in `code.sha`, `code_digest` and `measured_at`; `plan_sha256` b5180c59b392; `rows_changed_by_table` exactly `{"embeddings": 703109}`; `gating_moves` {}; `applied_before` []; verify ending "384 dims"; the outcome rebuilt from it and its sha256 named in section 8.
4. Section 7 carries, by name with command and PASS/FAIL line: `test_two_imports_of_one_corpus_give_equal_plans_for_any_row_read` and `..._for_0063` red at e63cd4e3a (the prediction claims it without output) and green at the R6 commit; `..._for_0055` green at both; `test_an_input_is_named_by_its_natural_key_where_its_table_has_one` and `test_the_write_set_is_every_column_the_database_stamps_on_write` green at the R6 commit; `make ci-fast` EXIT 0 on it.
5. (Applied before the edit, in section 4's R6 Not covered.) "Not covered" adds what the write set cannot see, since it reads declared defaults only: columns an importer stamps with the server clock explicitly and that have no server default, `cluster_builds.published_at` (schema.py:1475; importers/corpus_groupings.py:480 `published_at=func.now()`), `enrichment_builds.published_at` (schema.py:1667; importers/corpus_enrichments.py:277 and 400) and `projection_builds.published_at` (schema.py:1762; projections.py:579 passes a Python `now`); and `identity_changes.decision_id`, `server_default=text("gen_random_uuid()")` (schema.py:739-744), a surrogate drawn at import. Two imports differ in all four; 0055 reads none of them; whether Common's 0066 reads `cluster_builds` or `enrichment_builds` I did not check.
6. The commit changes `upgrade/rows.py`, the new test and this record; anything else in the PR is outside this acceptance, and any other file in 0055's import closure the PR changes is covered only by row 3's re-gate on the final head.

Its findings, not blocking:

- `_plan_name` runs once per receipt, 703,109 times on the gate (rows.py:393 with the change); a per-call scan of `table.constraints` adds to a gate already at about 30 minutes (section 7). Cache the one-column-natural-id lookup per table name.
- The test's ILIKE list (test_rows_plan_stable.py:203-207) omits `localtimestamp`, which the `write_set` spec includes; harmless today (every clock default in schema.py is `func.now()`, via `_created_at()`/`_updated_at()` at 88 and 248), but the two lists should be one.
- `information_schema.triggers` has one row per event, so a trigger on `INSERT OR UPDATE` appears twice; an allow-list belongs on `trigger_name`, or use `pg_trigger` with `NOT tgisinternal`.
- The `_ITEM` comment (rows.py:162-164) and `_meta`'s docstring (170-171) describe the primary-key fallback; they need the natural-id rule.
- The prediction's "Dry0066's measure: content_items 1804 differed only in created_at/updated_at" is outside this repo and not verified by me.
- I ran no test and no gate: the claim that 0055's numbers cannot move rests on the code reading above and holds only if rows 2 and 3 do.

**Revision R7 acceptance** (fresh reviewer: advisor, 2026-12-02, about 12 minutes. It read the record's sections 1 to 5 (lines 1-640), rows.py 100-480, 680-770, 860-910, outcome_hook.py 240-360 and 400-600, build_outcome.py whole, m0055 whole, schema.py 85-95 and 900-925, corpus_change_gate.py 170-260 and 320-345, change_gate.py 340-380, plan_diff_ro.py 25-45, test_plan_and_write_checks.py 1-60, test_rows_plan_stable.py 185-245 and its uncommitted diff, test_rows.py's uncommitted diff, test_m0055_seed_embeddings.py (grep); grepped scripts/, src/ and tests/ for `inputs`, `inputs_sha256`, `plan_inputs`, `plan_sha256` and `["plan"]`; ran predict_0055_plan.py and an inspect script over /work/t/0055-gate-2730-d7897647.json and the shipped outcome (both EXIT=0), `git ls-files` and `git diff --stat`; no test, gate or database query. Its row 1 is applied in the prediction above: `plan_inputs` goes to a git-ignored `.gate.inputs.json`, not the tracked `.gate.json`.)

Dated: 2026-12-02T06:10

ACCEPTANCE R7: ACCEPT WITH ROWS

The prediction's integers for 0055 are right and the number b521446d290c487516048759f1522f5d94264add8d772b4ac144c39c4d409f83 is reproduced: I ran scratchpad/predict_0055_plan.py (EXIT=0): it recomputes the shipped b5180c59b392bb79… from the outcome's plan with the gate's own formula (rows.py:908 `hashlib.sha256(json.dumps(plan, sort_keys=True).encode())`), finds 0 of 3,610 rows with a non-empty `inputs`, gives `_sha({})` = 44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a, and the renamed rows hash to b521446d…; `_sha` (rows.py:236-238) and any `json.dumps` of `{}` serialize the same two bytes, so the per-row value is independent of separators. The d7897647 report (/work/t/0055-gate-2730-d7897647.json; my inspect script, EXIT=0) has plan rows keyed exactly {counts, inputs, meta, written_sha256}, plan == the shipped outcome's plan, plan_sha256 b5180c59…, rows_changed 703109, rows_changed_by_table {"embeddings": 703109}, gating_moves {}, applied_before [], verify ok ending "384 dims", apply_counts seeded 703109 / not_in_index 21926 / text_differs 106 / stored_already, duplicate_key, no_vector_kind 0, metas 0 with `item_id:` prefix and 0 of `table:[` form. Item 1 cannot move a 0055 name: m0055's only `ctx.rows` call is `insert("embeddings", …, item=item.item_id)` (m0055:199-211); `_served_item_docs`, `_stored` and `verify_rows` read through `conn`; `Rows.insert` (rows.py:359-372) never calls `_read`, so `reads` stays `{}`; `_receipt` (443-456) names the row through `_meta` with an int item → `item_id:<n>` (231-233) and `_plan_name` (178-183) → `_row_name` (157-160) because `embeddings` (schema.py:908-925) has pk (kind, object_id, model) all Text, no ForeignKey, no UniqueConstraint, no Identity/serial; `plan()` (408-441) resolves `item_id:` to the bare natural id. Item 9's consumers: `plan_diff` (outcome_hook.py:279-294) compares whole row dicts, so `fields` becomes ["inputs_sha256"]; `_inputs_only` (349-351) and `episode_plan`'s `"inputs" not in r` check (274-275, file regime via `dry_run_report`) are the only `inputs` readers in src/; `plan_diff_ro.py` (scripts/measure, 33-35) is file-regime only; `build_outcome.py:61-77` copies named keys only, so `plan_inputs` is not shipped; `change_gate.py:362` compares `plan_sha256` between the committed .gate.json and the outcome. `rows_gate` (corpus_change_gate.py:193-204) writes gate_report's whole dict to `--out`, and docs/wip/changes/0055_seed_embeddings_from_lance.gate.json is tracked (`git ls-files`, 826 KB, code d7897647, plan rows keyed with `inputs`).

1. The "not in git" sentence in R7's Not covered is false: the records-dir gate report (`config/corpus_change_gate.json` records_dir docs/wip/changes; the 0055 .gate.json is tracked) receives every gate_report key through `report.update`/`out.write_text` (corpus_change_gate.py:199-204), so `plan_inputs` goes into git with each rows migration's .gate.json. For 0055 that is 3,610 empty maps (harmless); for 0066 it would put the ~40 MB map back in git. Either strip `plan_inputs` in `rows_gate` before writing (and write it to a sibling local file), or correct the sentence and accept the size for 0066's record. Not a 0055 number.
2. Three tests the prediction cites as evidence read `row["inputs"]` from `Rows.plan()` and go red (KeyError) under item 9: tests/integration/upgrade/test_rows_plan_stable.py:197, 206, 236 (`..._for_any_row_read`, `..._for_0063`, `test_an_input_is_named_by_its_natural_key_where_its_table_has_one`). They must read the per-key map from `gate_report(...)["plan_inputs"]` or `Rows.reads` before the commit; `..._for_0055` (asserts `counts` and `a == b`) is unaffected. The uncommitted test_rows.py diff already moves to `plan_inputs` and `fields == ["inputs_sha256"]`.
3. b521446d… holds only if each rows-regime plan row's keys are exactly {counts, inputs_sha256, meta, written_sha256} (the `inputs` key removed, not kept beside the hash; the uncommitted test_rows.py:351-353 asserts this), the key is spelled `inputs_sha256`, and rows.py:908 keeps `json.dumps(plan, sort_keys=True)` with default separators. `plan_inputs` must be keyed by the resolved `meta` (natural id), matching the uncommitted test at test_rows.py:355 and 626.
4. Item-1 invariants the re-gate checks: `_plan_name(embeddings, key, state)` renders byte-equal to today's `_row_name` (`embeddings:` + `json.dumps([kind, object_id, model], separators=(",", ":"), default=str)`), whichever branch of the new rule it takes (a PrimaryKeyConstraint is not a UniqueConstraint; if the implementer's "first unique constraint" scan nonetheless matches the pk, the values and order are the same); `_meta` with an int `item` still returns `item_id:<n>` and `plan()` still maps it to the bare natural id. A changed rendering (column names in the name, a dict form) moves every row's `written_sha256` and the plan_sha256 lands elsewhere than b521446d….
5. `_inputs_only` must accept `fields == ["inputs_sha256"]` and still accept `["inputs"]`; one function serves both `rows._measure` (rows.py:721) and `outcome_hook.measure` (568). `episode_plan`'s check at outcome_hook.py:274-275 stays on `inputs` (file regime), and test_outcome_hook.py's file-regime cases (`_row(..., fields=("inputs",))`, line 233) stay green. `PlanStopped` (rows.py:100-105) gains the `inputs` attribute the uncommitted test_rows.py:630 reads; the stop prints `<plan name> <sha>` per key (test_rows.py:632).
6. The re-gate of the commit holding R7: snapshot-prod-20261129 (`podcast_test_gate0055`), current Common pin, final head, `code.dirty` false, EXIT 0, no RowsRefused; against the d7897647 report the `plan` differs only by `"inputs": {}` → `"inputs_sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"` on each of the 3,610 rows (meta, counts, written_sha256 equal row for row); `plan_sha256` b521446d290c487516048759f1522f5d94264add8d772b4ac144c39c4d409f83; `plan_inputs` 3,610 keys, every value `{}`; `rows_changed` 703109; `rows_changed_by_table` exactly `{"embeddings": 703109}`; `apply_counts` seeded 703109, not_in_index 21926, text_differs 106, stored_already/duplicate_key/no_vector_kind 0; `gating_moves` {}; `applied_before` []; `computed_class` full; verify ok ending "384 dims"; only `code.sha`, `code_digest`, `measured_at`, `plan`, `plan_sha256` and the new `plan_inputs` differ. The outcome is rebuilt from it and its sha256 named in section 8; the .gate.json committed is that run's.
7. Section 7 carries, by name with command and PASS/FAIL line, the R7 tests green at the R7 commit: the two new/changed test_rows.py cases, the three test_rows_plan_stable.py cases of row 2 and `..._for_0055`, `test_the_write_set_is_every_column_the_database_stamps_on_write` (references `rows_mod.RANDOM` and `rows_mod.IMPORT_STAMPED`, neither in rows.py at 7848c6422: grep EXIT=1), and `make ci-fast` EXIT 0.

Not checked: I ran no test and no gate; I did not read Common's modules or whether anything outside this repo reads `migration_runs.plan` (test_m0055_seed_embeddings.py:124-133 reads only `meta` and `counts`); a grep of docs/rfcs, docs/guides, docs/adrs for `inputs` returned nothing and I did not re-run it at the repo root; I did not verify the test_rows_plan_stable.py HELD list or the sequence-advance fixture.

**Revision R8 acceptance** (fresh reviewer: sonnet `reviewer`, 2026-12-03, about 2 minutes by `date -u`, 13:24 to 13:26. It read this record 380-490 and grep hits, CORPUS_CHANGE_METHOD.md (grep, lines 222 and 301), rows.py 439-720, 990-1135, 1140-1180 and 1214-1345, m0055 127-260, cli_handlers.py 520-545, schema.py 300-330 and 920-938, the corpus_0002 migration 40-75, RFC-135 111-166, 218-242 and 352-368, test_rows.py 1160-1200 and 1275-1330 plus greps, and the shipped outcome and the tracked .gate.json with jq. It ran jq and grep only: no test, gate or database. A first reviewer, at 13:19 to 13:21, gave ten rows on the text before the block "Added from R8's acceptance"; those rows are that block. Its row 9 is applied in section 4: the g66 figures are re-measured there by a named read-only query (the heap is 296 MB, the indexes 41, 57 and 12 MB). This sentence and that source line were added after the acceptance; they change no prediction.)

Dated: 2026-12-03T13:26

ACCEPTANCE R8b: ACCEPT WITH ROWS

The must-not-move numbers hold. The shipped outcome has 3,610 plan rows, each with `counts.embeddings`; they sum to 700,145, the largest is 615 members, plan_sha256 is 5fc2196f886dcb02…, computed_class is "full" and applied_before is []. `rows_changed`, `apply_counts`, `verify` and `gating_moves` are not in the outcome; they come from the tracked gate.json: rows_changed 700145, by_table {"embeddings":700145}, seeded 700145, not_in_index 21926, text_differs 106, gating_moves {}, verify ok ending "384 dims", code.sha 767b5580b. The block should say it reads them from the gate report. None of them move under the change. `_receipt` still counts `receipts`, `by_table`, `writes` and `written` per row at insert time, and gate_report reads only those (rows.py:1155-1169). `plan()` reads `reads`, `writes` and `written`, which do not change. m0055 inserts item by item with `item=` (m0055:174-211), so each item's inserts are contiguous and one receipt per plan row gives 3,610. The embeddings primary key is (kind, object_id, model), and the projection holds all three. I found no code path that deletes receipts. I could not check the 1,450,420 receipts the earlier undone run left: they are in a database I did not open. The hazards are covered: seq order, flush in a dry run, exceptions (the whole transaction rolls back), old per-row receipts (branch on `isinstance(after, list)`), interleaved inserts (stated as more than one receipt per plan row), and the census test.

What is missing from "Moves" and from the build's conditions:

- `RunOutcome.receipts` and the emitted `corpus_migration.run` event (rows.py:833, 1334-1337) carry `result["receipts"]` for an undo. For 0055 that falls from 700,145 to 3,610, and `upgrade undo --json` and the migration_runs result move with it. The block names only the print at cli_handlers.py:536.
- `undo_migration` line 1292 does `(r.before or r.after or {}).get("item_id")`. With a list `after`, this raises AttributeError, and the block does not name the line. For embeddings, `items` and `item_ids` are empty today and must stay empty.
- RFC-135 §2 lines 153-155 ("`target_key` is the row's primary key", "`before` and `after` are the whole row") are not among the amended lines (125-129, 224-233, 362), although the ruling amends §2. Lines 123 and 128 ("appends a receipt") are covered only if 125-129 is read to include them.
- "702,992 receipts on g66" matches no number I read (700,145, 703,109, 725,210). It is context only, and the block gives no source for it.

The Not covered is mostly honest. What it leaves out is the existing tests that will break and be rewritten. It names `test_an_embeddings_receipt_keeps_the_key_and_text_hash_not_the_vector`. It does not name `test_a_seed_is_undone...` or `test_undo_keeps_a_seeded_row...`, which pin `restored`, `kept` and the `kept_keys` string format. `SeedEmbeddings` inserts with `item=None`, so each row is its own plan row and gets a list of one.

1. Undo, items: replace line 1292 so that a list `after` never calls `.get`. A test asserts that 0055's undo still gives `items` 0 and `item_ids` [].
2. Undo, keys: a member's key is rebuilt in primary-key order (kind, object_id, model). `kept_keys` keeps the exact format `embeddings ["episode_title","item:2","m"]` (compact JSON, as `_key_values` makes it). The existing test at test_rows.py:1194 pins this and must pass unchanged.
3. Undo, counts: add to Moves the undo's `RunOutcome.receipts` (3,610), the emitted event's `receipts` field and the `--json` payload. The apply side stays at 700,145. Name the asymmetry in the RFC text: an apply counts changed rows, an undo counts receipt rows.
4. Plan-row identity: the held receipt is keyed by the same meta key `_receipt` computes. Test an `item=None` insert (its own plan row, a list of one) and an A, B, A interleaving (two receipts for A; the undo restores all of them).
5. Mixed members: the list-receipt test of absent, equal and rewritten members also asserts the totals `restored`, `kept` and `kept_keys`. The 3-member mutant test fails if any member is skipped.
6. The gate report's apply counts, plan and plan_sha256 are asserted equal to the tracked gate.json, with no keys added. Only `code.sha`, `code_digest` and `measured_at` differ. `receipt_rows` must not reach `gate_report`'s dict.
7. Measure on `podcast_test_r6` as the block says: the count and the sum of `jsonb_array_length` per run_id (3,610 and 700,145), then the undo (`restored` 700,145, `kept` 0). Add that the undo reads the `migration_receipts` rows in descending `seq`, and that `seq` is dense over receipt rows.
8. Amend RFC-135 §2 lines 153-155 along with the other lines, and state there the list-receipt shape and the ruling that an undone run's receipts stay.
9. Give a source for "702,992 on g66" or drop it.

Not checked: I ran no tests and opened no database. I read test_rows_plan_stable.py and test_db_corpus.py only through grep hits; both touch `migration_receipts` and `seq`. I did not read RFC-136, Common's migrations, or this record outside section 4 and the grep hits. I did not check the g66 and `podcast_test_r6` counts, the memory held lists use beyond the 615-member maximum, or whether `_after_commit` surfaces read receipts. I ran no secrets scanner.

## 6. Build

- The migration: `upgrade/migrations/m0055_seed_embeddings_from_lance.py`, registered in
  `upgrade/registry.py` (the gate runs only a registered migration).
- `rows.gate_report` copies `RowResult.counts` into the report as `apply_counts` (database's ask,
  2026-11-29).
- Scenario tests: `tests/integration/upgrade/test_m0055_seed_embeddings.py`, on a fixture index
  built by the rows build. A seed of an index whose rows match inserts one row per distinct key,
  counted by kind, and a later build embeds nothing. A changed text, an existing key, a document
  absent from the index and a non-English chunk are each skipped and counted. A run without
  `--search-index` is refused, and so is a vector whose length is not the index's `embed_dim`,
  an index without `embed_dim`, and an index that seeds none of the vectors the table lacks; a
  table that holds every vector already is not. A corpus with GI rows and no provider of
  `index_rows_from_rows` is refused, with nothing written. The undo deletes what it seeded and
  leaves a row that was there before the seed (no receipt).
- The refusal without the hook is the build's own check (`two_tier_rows.missing_insight_rows_hook`,
  from #2698), not a second one.
- **The plan is per item** (database's design, 2026-11-29). The second gate's report on 068b24f25 was
  157,035,833 bytes, 125,124,804 of them the plan: one entry per row, 725,210 entries, because
  `corpus.embeddings` has no `item_id` column for `Rows` to group by. Neither the gate report nor
  the shipped outcome (which `build_outcome.py` copies the plan into, and prod's apply diffs) could
  go in git. Now:
  - `Rows.insert`, `update` and `delete` take an `item` (a `content_items.item_id`), the plan item
    for a table with no `item_id`; 0055 passes the item it walks.
  - Every plan entry carries `written_sha256`, the sha256 of the sorted keys of the rows written
    under it, so an item with the same counts but other rows differs in `written_sha256` alone and
    stops the apply. The field was first named `keys`; gitleaks' generic-api-key matched every
    entry of the third gate's report (3,604 findings, all `"keys": "<sha256>"`), so it was renamed
    and the gate run again (see section 7).
  - Tests: `test_rows.py` (planned under the named item; same counts, other keys, stopped, nothing
    written), `test_m0055_seed_embeddings.py` (one plan entry per served item, summing to the
    seeded rows).
  - Both `rows.py` and `outcome_hook.py` are in 0055's 529-module import closure, and the per-row
    plan is gone, so the code digest and `plan_sha256` both move: the gate runs again.

## 7. Measure

**First measurement, before the verify existed.** database's gate on 09e380304 with Common
6c7c8fc, on `podcast_test_gate0055` (snapshot-prod-20261129 imported): EXIT 0 in 22m20s
(20:39:05Z to 21:01:25Z). Report
`/work/closelistening/snapshots/gate-0055/gate-0055-report-6c7c8fc.json`: code dirty false,
code_digest 28c1b193fb83, plan_sha256 3da3a1efca29. It is not the shipped report: its verify was
"no verification defined", and the head it measured has no `verify_rows`. The gate runs again on
the head that has one.

Against section 4:

| Row | Predicted | Measured | |
| --- | --- | --- | --- |
| Seeded, N | 251,757 to 725,856 | 725,210 | held |
| Per kind, at most the index's rows | transcript 124,916; insight 161,053; quote 312,973; kg_entity 51,224; kg_topic 35,859; summary 29,002; episode_title 3,610; episode_description 3,610; summary_short 3,609; storyline 0 | transcript 124,880; insight 160,767; quote 312,686; kg_entity 51,199; kg_topic 35,847; summary 29,002; episode_title 3,610; episode_description 3,610; summary_short 3,609; storyline 0 | held |
| Insight + quote | at least 470,000 | 473,453 | held |
| Kinds without the hook, seeded | 251,757 exactly | 251,757 | held |
| Their text_differs + not_in_index | 73 | 44 (text_differs: transcript 36, kg_entity 8; not_in_index 0) | missed |
| stored_already, duplicate_key | 0, 0 | 0, 0 | held |
| no_vector_kind | the non-English chunks | 0 | held (every served item is English) |
| Only `embeddings` written | one table | `{"embeddings": 725210}` | held |
| gating_moves | {} | {} | held |
| computed_class | full | full | held |
| `why` | one line | two: "725210 row(s) of embeddings written", "no row scoreboard registered: gated on the plan only" | missed |
| Rate | none predicted | 1.85 ms a row (1,340 s over 725,210 rows), against 5 to 25 ms before the `ANALYZE` | |

The misses:

- **73 against 44.** 73 was the index's rows of the kinds without the hook (251,830) less those
  seeded. But `not_in_index` counts a document absent from the index, not an index row the build no
  longer makes. So 29 index rows (251,830 − 251,757 − 44) are counted nowhere: rows the file build
  left that no document has now. The hook's kinds have 573 more (insight 286, quote 287; section
  2). The prediction conflated the two. Those are the stale rows a rows
  build prunes (`two_tier_rows._prune_exactly`); database's after-build count measures them.
- **`why`.** No row scoreboard is registered, so the gate says it is gated on the plan only. That is
  why database asked for a verify (the next run's `verify` carries the checks).

**Second measurement, with the verify** (database's gate on 068b24f25, 21:10:22Z to 21:37:05Z, EXIT
0): the same counts as the first, row for row, and `verify` ok. plan_sha256 3da3a1efca29 was the
first run's, so the verify changed nothing in the apply. Its report was 157,035,833 bytes, of
which the per-row plan was 125,124,804, too big for git. So the plan became per item (section 6).

**Third measurement, per-item plan, not shipped.** database's gate on 199349b51 with Common 6c7c8fc,
on `podcast_test_gate0055` (snapshot-prod-20261129, embeddings and receipts at 0 to start). EXIT 0
in 24m28s (21:55:54Z to 22:20:22Z). The secrets scan refused its report (the `keys` field name,
section 6), so the field was renamed and the gate runs again on the new head. Its numbers:

- 790,215 bytes; code dirty false; code_digest d3061f43270b, which equals `change_gate.current_digest`
  on that tree; plan_sha256 66aaee9b0257.
- plan: 3,610 entries, one per served item.
- Every count in the table above holds unchanged: seeded 725,210 and the same per kind;
  `text_differs` 44 (transcript 36, kg_entity 8); `not_in_index`, `stored_already`,
  `duplicate_key` and `no_vector_kind` 0; rows_changed_by_table `{"embeddings": 725210}`;
  gating_moves `{}`; computed_class full.
- verify ok: "725210 seeded rows present, each a document the build makes, with its text's hash,
  model sentence-transformers/all-MiniLM-L6-v2 and 384 dims".

**The shipped measurement** (`0055_seed_embeddings_from_lance.gate.json`): database's gate on
3a525cc59 with Common 6c7c8fc, on the same clean clone. EXIT 0 in 29m53s (22:28:25Z to 22:58:18Z),
under a machine load of about 38 on 32 cores.

- 826,315 bytes; code dirty false; code_digest e41689e0b8d2, which equals
  `change_gate.current_digest` on the committed tree; plan_sha256 901e580ddd45. The secrets scan
  passes on it.
- plan: 3,610 entries, each with `counts`, `inputs`, `meta` and `written_sha256`; no `keys`.
- Every count equals the third measurement's: seeded 725,210; `text_differs` 44 (transcript 36,
  kg_entity 8); `not_in_index`, `stored_already`, `duplicate_key` and `no_vector_kind` 0;
  rows_changed 725,210; gating_moves `{}`; computed_class full.
- verify ok, with the same message.

**Re-gated on the rebased branch** (database, Common 6c7c8fc, the same clean clone). Merging
the release branch's later work into 0055's import closure (531 files under
`outcome_hook.module_closure`, most of `server/` and `db/`) moved the code digest, so the landing
test refused the outcome as stale. Twice:

- on 434a4f87, rebased onto 99114e949: EXIT 0, 07:21:31Z to 07:41:30Z, code_digest 4037e8ce32f2;
- on 0526a14a, rebased onto 13c88fdb after #2704 and #2707 merged: EXIT 0, 08:09:56Z to
  08:34:35Z, code_digest 629f054d5dc8, which equals `change_gate.current_digest` on that tree.

Each report against the 3a525cc59 one differs in exactly three keys: code.sha, code_digest and
measured_at. plan_sha256 is 901e580ddd45 in all three, and every count is equal.

**Re-gated on revision R1** (the fable review's findings 1 and 2; sections 4 and 5): 124472e2,
EXIT 0, 09:10:07Z to 09:42:24Z, code_digest ae22d4472881, code dirty false. Against the 0526a14a
report it differs in the same three keys only. plan_sha256 901e580ddd45, seeded 725,210,
`text_differs` 44 (transcript 36, kg_entity 8), `stored_already` and `not_in_index` 0, verify
ending "384 dims", and no refusal. That is every R1 acceptance row a report answers (database
and builder, 2026-11-30). The shipped `0055_seed_embeddings_from_lance.gate.json` is now the
124472e2 report.

Derived-surface census: `embeddings` is the only table written. What derives from it is the next
rows build, which embeds nothing for a seeded key
(`test_a_seed_stores_every_vector_the_index_holds_and_the_next_build_embeds_nothing`). The LanceDB
index, `index_fingerprints` and every file are untouched. database, 2026-11-29: the only reader of
`corpus.embeddings` is `db/embeddings.get_or_embed`, called by the rows build
(`search/two_tier_rows.py`); Common at 6c7c8fc does not import `podcast_scraper.db.embeddings`.

**The apply, the second apply and the undo** (database, on `podcast_test_gate0055` after the gate,
public 3a525cc59 with Common 6c7c8fc, through `rows.run_migration` and `undo_migration`,
`/work/t/undo0055.py`; EXIT 0 at 23:35:06Z after 36m48s). The gate rolls its own apply back, so
this one is committed first.

- Before: embeddings 0, receipts 0, ledger `[]`, pending True.
- Apply (run 8): receipts 725,210; seeded 725,210, stored_already 0, text_differs 44,
  not_in_index 0, no_vector_kind 0, duplicate_key 0; verify ok with the same message. After:
  embeddings 725,210, ledger `[('applied', 8)]`, pending False.
- Second apply: `RowsRefused: 0055_seed_embeddings_from_lance is applied already`. After:
  embeddings 725,210, receipts 725,210, ledger `[('applied', 8)]`. Nothing written. **This differs
  from section 4's prediction** ("seeded 0, stored_already N, … `computed_class` light"): the rows
  runner refuses an applied migration outright, so the second run never reached the seed and
  produced no counts. "Nothing written" holds; the predicted counts were never produced.
- Undo (run 10): restored 725,210, kept 0. After: embeddings 0, ledger `[('undone', 10)]`,
  pending True, so the migration reads pending again. The receipts are kept, not deleted:
  `[(8, 'apply', 725210)]`; the undo is the ledger's `undone` row.
- A second committed cycle at 434a4f87 (database, on the same clone, 2026-11-30, while it
  waited to re-gate): apply (run 13) wrote 725,210 embeddings and receipts; the second apply
  (run 14) was refused "applied already"; the undo (run 15) returned embeddings to 0 with the
  ledger reading undone, pending True. Receipts kept; last_run_id 15. The undo was not needed
  before the re-gate: the gate is a rolled-back dry run.
- `upgrade verify` was not run: it covers the file runner only (`cli_handlers._cmd_verify`); the
  pending state above is the rows ledger's `DbStateStore.applied_migration_ids()`.

**`make ci-fast` on the committed tree** (4bc9aaeba, the gate report and this section's code; the
later commits touch this record only): `1 failed, 11577 passed, 86 skipped` in 4m15s. The one
failure is `test_every_registered_migration_under_the_regime_is_allowed_to_land`, refusing on
"step 8: not done" (its placeholder) and the missing GO: the landing test this record turns green.
Log: `/work/closelistening/.pytest-tmp/ci-fast-0055-4bc9aaeb.log`.

Not measured: the stale kg_topic count after a rows build, and the embedding work the build saves.
The 44 `text_differs` documents are counted per kind; the per-item plan does not name them, so
reading them needs a query over the clone.

**Builder: GO.** Deciding numbers: every count the prediction states holds on the shipped gate
(seeded 725,210, the same per kind; every refusal count 0; text_differs 44 as predicted after the
first measurement); verify ok; the plan is per item (3,610 entries) and the report passes the
secrets scan; the second apply writes nothing; the undo restores 725,210 and the ledger reads
pending again. Not deciding but open: the stale kg_topic count and the saved embedding work are
unmeasured, and the 44 text_differs documents are counted, not read.

**Revision R2, its test** (acceptance row 3), 2026-11-30. The test seeds two `cluster_members`
rows and asks `Rows` to update, delete, get and insert by the key `{}`.

- At the parent, 441f89108, with the R2 commit's `test_rows.py` (a detached worktree):
  `pytest tests/unit/podcast_scraper/upgrade/test_rows.py -k
  test_a_table_without_a_primary_key_is_refused_and_no_row_changes` gives `1 failed`, with
  `sqlalchemy.exc.MultipleResultsFound: Multiple rows were found when one or none was required`
  (the `{}` key read both rows).
- At the R2 commit, 4984bb749: `pytest tests/unit/podcast_scraper/upgrade/test_rows.py` gives
  `62 passed`.

Rows 2, 4 and 5 are for the readers PR's re-gate and CI: the R2 commit changes `upgrade/rows.py`,
`test_rows.py` and this record only.

## 8. Verdict

Verdict read 2026-11-30 by a fresh agent (reviewer, Sonnet; not the builder, not a step-5
reader), launched with the inputs as file paths (the record, the gate report, the ci-fast log,
the method's §4a), ran nothing over the corpus and queried no database. Its header's minutes were
first written `~3`; asked for a whole number only, it restated the line as below.

Review budget: minutes 5, tokens 40000

The harness measured the read at 39 s and 43,782 tokens (44,017 with the one-line restatement):
over the 40,000-token budget by 3,782, under the minutes budget.

```text
REVIEW 0055_seed_embeddings_from_lance  2026-11-30  commit acda543e0  reviewer sonnet (fresh)  minutes 3
INPUTS READ: the record (all); the gate report (top-level keys, applied_before/kind/snapshot/verdicts_sha256/rows_changed, plan entries 1-2 of 3,610); the ci-fast log (tail); CORPUS_CHANGE_METHOD.md lines 251-346; git log/diff --stat 3a525cc59..acda543e0 (names only). Not read: the migration source and the tests.
PREDICTION vs GATE: 11 predicted rows (section 7's table has 12, its Rate row has no prediction), 9 equal; differs: text_differs + not_in_index 73 / 44 (36 transcript, 8 kg_entity; not_in_index 0) / cause in record (73 conflated index rows the build no longer makes with documents missing from the index; 29 inferred, not measured) / accepted; why one line / two lines (the second "no row scoreboard registered: gated on the plan only") / cause in record / accepted. Undo prediction answered in part (restored 725,210, kept 0, embeddings 0; the revision bump and "items 0" not recorded). Second apply: refused as applied already, not the predicted light run; the record did not mark it as a difference (accepted as stronger evidence of nothing written).
REQUIRED ITEMS: segment per verdict n/a (no voices, no frozen list or verdicts file; verdicts_sha256 null); refusals 0 (the two refusal paths tested by scenario tests not read); code clean 3a525cc59 (dirty false; code_digest e41689e0b8d2 equals section 7; 3a525cc59..acda543e0 touches the gate.json and the record only); undo recorded; second apply recorded (a refusal); census vs gate suffixes equal (embeddings only); not-covered present; ci-fast log attached (4bc9aaeba, 1 failed, 11577 passed, 86 skipped)
AFTER-STATE READ: 0 voices; the after-state is the verify message, the apply on the copy and the undo; spot checks 1 of 5 pass (model/dims, by the verify message). Not answered by a named artefact: the transcript row (hash and re-embedding), the insight/quote source_id check, the summary/kg_entity id forms, one of the 44 misses.
OPEN CALLS: prod's model override unchecked (section 10 does not list it); the 29 stale index rows inferred and the stale kg_topic count unmeasured; run time on prod (29m53s and 36m48s here; the 20-minute estimate is stale); the 44 text_differs documents counted, not read; section 10 TODO; ci-fast ran on 4bc9aaeba, not acda543e0 (later commits touch the record only, the diff stat agrees).
DOUBTED NUMBER: none
VERDICT: GO WITH CONDITIONS  Every count in the prediction either holds or has a written, accepted cause, and the undo and the (refused) second apply are recorded; the deciding gaps are the five unanswered step-5 spot checks and the unchecked prod model.
```

The reviewer also judged the ci-fast failure the expected refusal (step 8 TODO, no GO), not a
defect. Its conditions, each answered:

1. The second apply refused, not run light, recorded as a difference from section 4: **done**
   (section 7).
2. An artefact for each unanswered step-5 spot check (transcript hash, insight/quote source_id,
   summary/kg_entity ids, one of the 44), or the operator accepts them as not covered: **open,
   the operator's**. No named artefact answers them today.
3. Prod's embedding model and its environment override checked against `index_meta.json` before
   the prod apply: **open, added to section 10**.
4. Section 10 completed, and the stale 20-minute estimate corrected in Not covered: the estimate
   **done** (Not covered); section 10 **open, before the prod apply** (no prod step tonight,
   operator 2026-11-29).

Verdict: GO WITH CONDITIONS

- **Condition 2:** the five step-5 spot checks each answered by a named artefact, or accepted by the operator as not covered, before the prod apply.
- **Condition 3:** prod's embedding model and override checked against `index_meta.json` before the prod apply.
- **Condition 4:** section 10 done before the prod apply.

**Second review** (the fable advisor at 8736f70cc, via database, 2026-11-30): APPROVE, no blocking
finding.

- It re-derived the gate over all 3,610 served items: 725,856 = 725,210 + 44 + 602, every count
  equal to the three reports.
- It re-embedded one index row per doc type with the repo's loader: cos 1.0, max abs difference
  0.0. That is a named check for condition 2's re-embedding spot check.
- It read the 44 `text_differs`: 8 respelled kg_entity names and 36 transcript chunks of two
  items.
- Its findings, each fixed:
  - an index of another corpus seeding 0 and blocking the real run (refused, with a test);
  - an index without `embed_dim` (refused, with a test);
  - the 573 stale rows of the hook's kinds (section 2);
  - the second committed cycle at 434a4f87 (section 7);
  - a test pinning that the undo leaves a row that was there before the seed.
- The first two change the migration, so it was re-gated on the commit holding them.

**Outcome (2026-12-07, the CUT-EN1b re-measure, public #2750 at bf34633ea):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at bf34633ea (clean tree, 20:26:21Z; code digest 1a4f5b59f2414d98 (`1a4f5b59f2414d98977f886fe3becf5ab4d9a530d8a1b0c83d4109f305f31910`); public main df6d1b23e + #2750 (CUT-EN1b: a run builds each item's GI and KG once, for both fingerprints; executor.py, staleness.py, corpus_delta.py), which change the closure, not the migration; run with Common fa38f79's src; report sha256 bf0905e08d5083d37578d389e27cfcbd3392413f2acf395eab102346fc1f3c13, run by the database session on podcast_test_b1_g55, a TEMPLATE clone of podcast_test_rm_g55 (the untouched state of the 0e9116a6f gate: podcast_test_rehearsal_rm before 0055), rolled back). Against the 0e9116a6f report 4 of 38 keys differ: clone, code.sha, code_digest, measured_at. The plan is unchanged: plan_sha256 f8fbf88ddd2a29b7bd74a8465fcf897700ed61e4b436ff6ae46b1927a952ee92, 3,610 items, 700,024 seeded, class full, gating_moves {}, verify ok. `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 109be017d63601e8a6d0a5e0f7c3395593a2412295ac6c64351a6b524ad1e203. It replaces outcome f430adb4 (2026-12-07, 0e9116a6f).

**Outcome, superseded (2026-12-07, the CUT-EN1 and CUT-W2 re-measure, public main at 0e9116a6f):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at 0e9116a6f (clean tree, 16:25:18Z; code digest f058c99f9eb26e87 (`f058c99f9eb26e87cdfa224ef8566ffbbcb3705f40f791cc8355369f38e92723`); public main 58ebc97fd + #2747 (the context digest written before the episode's rows sync) + #2748 (the enrichment staleness scan off the loop, each input read once a run), which change the closure, not the migration; run with Common fa38f79's src (Common main 287d141 has the same src); report sha256 6a50ea5646cb1611b4ae52f058e63cabc48af7e941082cec3a2268a1f752213c, run by the database session on podcast_test_rm_g55, a TEMPLATE clone of podcast_test_rehearsal_rm, rolled back). The gate base is the cut-over's own sequence on snapshot-prod-20261129 at this code (`/work/t/rehearsal.sh` STOP_AFTER=7, the file migrations on the code their outcomes were measured on). Against the 12-06 report 4 of 38 keys differ: clone, code.sha, code_digest, measured_at. The plan is unchanged: plan_sha256 f8fbf88ddd2a29b7bd74a8465fcf897700ed61e4b436ff6ae46b1927a952ee92, 3,610 items, 700,024 seeded, class full, gating_moves {}, verify ok. `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome f430adb4f846f8be691064c57beaeec2e06c53bc45f94a51b9c91b9313cecebe. It replaces outcome 59e19253 (2026-12-06).

**Outcome, superseded (2026-12-06, the final train, release/train-t at e22a63958):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at e22a63958 (clean tree, 19:41:27Z; code digest d4fd3288e62da6f6 (`d4fd3288e62da6f651c8ac8f2afd403e113b067f709f1ddb0feaf271d242020a`); public main 8f59e8351 + #2739 (under rows a re-sync replaces only what its run wrote) + #2738 (search rows on the plane engine), which change the import closure, not the migration; run with Common train C fdbf934; report sha256 19bd321d53bb869b412f15391b94f312a4a2dda5250b41f3722e29a6385ac2e7, run by the database session on podcast_test_fin_g55, a TEMPLATE clone of podcast_test_rehearsal_final, rolled back). The gate base is the cut-over's own sequence on snapshot-prod-20261129 at this code (`/work/t/rehearsal.sh` STOP_AFTER=7 with C fdbf934, whose 0054 and 0056 outcomes were re-measured on C + T). Against the 12-04 report 4 of 38 keys differ: clone, code.sha, code_digest, measured_at. The plan is unchanged: plan_sha256 f8fbf88ddd2a29b7bd74a8465fcf897700ed61e4b436ff6ae46b1927a952ee92, 3,610 items, 700,024 seeded, class full, gating_moves {}, verify ok. `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 59e19253a3e00fed089ff889dd9af61d23426b159d6e2e8d579bbfeda5271059. It replaces outcome 8935ceaa (2026-12-04).

**Outcome, superseded (2026-12-04, the E06 ceremony, feat/corpus-database-release at f3eaf57ff):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at f3eaf57ff (clean tree, 10:44:50Z; code digest 509dcea354874... (`509dcea3548742deb906e233ee22f8aded93a4296588fca91d09ffd8fd22779d`); the frozen code of rehearsal loop 3; run with Common 68f7d10; report sha256 c1d6daaecdb4899e496b71c74899dbda178cdb981f91f7f03bf2f18bd9015a05, run by the database session on podcast_test_cer_g55, a TEMPLATE clone of podcast_test_rehearsal_cer, rolled back). The gate base is new: the cut-over's own sequence on snapshot-prod-20261129 at this code (`/work/t/rehearsal.sh` STOP_AFTER=7: the file migrations 0054 and 0056, the schema, import-corpus, import-intelligence, build-projections, import-assets), where every earlier gate base was imported without 0054 and 0056 (operator, 2026-12-03: every gate base is re-imported by the final code). Against the a9bc8d3b4 report the plan moved: plan_sha256 5fc2196f886d → f8fbf88ddd2a29b7bd74a8465fcf897700ed61e4b436ff6ae46b1927a952ee92 (still 3,610 items), seeded 700,145 → 700,024: transcript 124,880 → 124,767 (113 more `text_differs`, 36 → 149) and kg_entity 49,693 → 49,685 (not_in_index 1,331 → 1,338). Per item, database 2026-12-04: 9 plan entries differ, each with the same inputs_sha256. Five are 0054's five plan-difference episodes (Scaling Linear's GTM 314 → 266, Serbia Faces a New Future 138 → 124, Count Binface 152 → 120, Ambassador Femi Fani-Kayode 145 → 134, BN Edge 144 → 132), whose files 0054 rewrote on this base; four lose one kg_entity vector each (three Iain McGilchrist episodes, The economic sense of fighting malaria), the iain/ian-mcgilchrist identity-ledger spelling rehearsal loop 1 met on its older gate base. The database session accepts the new plan on that cause: it is the plan prod computes after its own 0054 and 0056. Not checked: a vector-id-level comparison of the 121. Rows changed only in `embeddings` (700,024), `gating_moves` {}, `applied_before` [], computed_class full, verify ok ("700024 seeded rows present, each a document the build makes"): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 8935ceaa1b5e344f8608bdef9df7c3e4ddc8fcdbd268f8aec8df2820776e9c44. It replaces outcome 6f7a466a (a9bc8d3b4) below, made stale by the loop's commits and the new base.

**Outcome, superseded (2026-12-03, the L3 review fixes, feat/corpus-database-release at a9bc8d3b4):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at a9bc8d3b4 (clean tree, 15:29:52Z; code digest 64f97485f2f727ab; the 18 review commits dcbee94b3..a9bc8d3b4 (R1 to R15, M2 to M4), which change the import closure, not the migration; run with Common d144f47, the release head; report sha256 d9db44b910e87efd00a0e9baf9866c586f2cbccf118b2400066b5bc06261fc71, run by the database session on podcast_test_gate0055, rolled back): against the 767b5580b report only code.sha, code_digest and measured_at differ. plan_sha256 5fc2196f886d, rows changed only in `embeddings` (700,145), not_in_index 21,926, `gating_moves` {}, `applied_before` [], computed_class full, verify ok ("700145 seeded rows present, each a document the build makes"): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 6f7a466adcf8eafdd3a7e2c5cff2079485c0053c3abc8757842c3893654f19ed. It replaces outcome 77b29316 (767b5580b) below, made stale by those commits; a9bc8d3b4 went red in CI on it. A first re-gate at a9bc8d3b4 ran with Common d3bdb36 and is void (database, 2026-12-03).

**Outcome, superseded (2026-12-02, PR #2735, `catalog_items_of`, final head):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at 767b5580b (clean tree, 22:39:59Z; code digest 6cb943a36225073f; PR #2735's `intents.catalog_items_of`, which changes the import closure, not the migration; run with Common 62f4c2c; report sha256 54116fbc07ff1227888690ffaf310b06af49f4e372dc805043cc5b675070265a, run by the database session, regate2735): against the b5eb1f267 report only code.sha, code_digest and measured_at differ. plan_sha256 5fc2196f886d, rows changed only in `embeddings` (700,145), not_in_index 21,926, `gating_moves` {}, `applied_before` [], computed_class full, verify ok: `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 77b293165bb590a8254162c3117be7a2094634930b9c48a65d11e3d7e1fc8296. It replaces outcome 7e1d258d (b5eb1f267) below, made stale by that commit.

**Outcome, superseded (2026-12-02, PR #2734, plan rows 27-49, final head):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at b5eb1f267 (clean tree, 21:26:18Z; code digest e8135d0234d6e283; PR #2734's commits in the import closure; run with Common 62f4c2c, where every earlier gate of this migration ran with Common d3bdb36; report sha256 932379be0691d0ab14df18e73a9b039e1f25dd7e1e2f61e52e5e6a411a8b1acc, run by the database session, regate-2734): against the c78b86e32 report the plan moved, plan_sha256 b521446d290c → 5fc2196f886dcb029fdaf82c58b60b7885c45f20f68dfb6f17c706663a69ecac (still 3,610 items), and the seeded vectors 703,109 → 700,145: insight 160,767 → 157,860 and quote 312,686 → 312,629, 2,964 fewer, every other apply count equal (not_in_index 21,926, text_differs 106, stored_already, duplicate_key and no_vector_kind 0). The cause is Common 34065ca ("the rows build of the search index shows only what a surface may show"), in 62f4c2c (#126's merge) and not in d3bdb36: its `index_rows_from_rows` keeps only the insights and quotes `_insight_ok` / `_quote_ok` let a surface show, and this migration seeds the documents that build makes, so the 2,964 it no longer seeds are all unshown. 157,860 is the shown insight count the database session measured on the rows graph at Common 1909eb7. The database session accepted the new plan on that cause. Per-item check, database 2026-12-02: 677 items lost vectors, 2,964 in all. On every one, the loss equals that item's insights failing `_insight_ok` plus its quotes failing `_quote_ok` on podcast_test_gate0055 (0 mismatches). The 2 other items with unshown rows (99 rows) are not in the 0055 plan. Still not checked: a vector-id-level comparison; this check compares per-item counts. Rows changed only in `embeddings` (700,145), `gating_moves` {}, `applied_before` [], computed_class full, verify ok ("700145 seeded rows present, each a document the build makes"): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 7e1d258d214a4cde63b2559b0ed9140798af0e86cc3965be2af95cedc3187201. It replaces outcome 88ba6675 (c78b86e32) below, made stale by those commits and by the Common change.

**Outcome, superseded (2026-12-02, plan row 37, final head):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at c78b86e32 (clean tree, 15:20:36Z; code digest b817720366141719; plan row 37's health commits, `db/health_probe.py`, `health_contract.py` and `server/`, which change the import closure, not the migration; report sha256 1b8ec08705021f94b1e4a51cc1ef22796b999f58861efdf86e563f2750687f8b, run by the database session, regate-2733b): against the 15f9536ec report only code.sha, code_digest and measured_at differ. plan_sha256 b521446d290c, rows changed only in `embeddings` (703,109), `gating_moves` {}, `applied_before` [], computed_class full, verify ok: `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 88ba667528a8135493d5734f3427d24708557d411764f2bff4b8fb3271cf2867. It replaces outcome 08436844 (15f9536ec) below, made stale by those commits.

**Outcome, superseded (2026-12-02, plan row 31, final head):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at 15f9536ec (clean tree, 12:36:47Z; code digest 22d3cf0febeac2e9, the same on eb236676c, its rebase onto 4fb4fab13; plan row 31's intent chunking, `COLLATE "C"` and enrichers' GI commits, which change the import closure, not the migration; report sha256 116f77c24e03f30fd95deb9a0a1c81a84655bf3bb6dbac3b5c68136cd85815a2, run by the database session, regate-r31b): against the 9df22c2cf report only code.sha, code_digest and measured_at differ. plan_sha256 b521446d290c, rows changed only in `embeddings` (703,109), not_in_index 21,926, text_differs 106, `gating_moves` {}, `applied_before` [], computed_class full, verify ok: `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 084368448257978eab1f6e04424a6340006227abb55f2015ed92fd9b615fba63. It replaces outcome faf9bfc5 (9df22c2cf) below, made stale by those commits.

**Outcome, superseded (2026-12-02, plan row 24, final head):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at 9df22c2cf (clean tree, 11:30:39Z; code digest a6f8970080e35d38; plan row 24's commits, R7's plan naming and per-row input hashing among them, and items 10 and 11 with the seed `--replace`, which change the import closure; report sha256 a3576ad744cb90e22403c9229431f550fab7bb4f2b079cca35819609b05b9571, run by the database session, regate-r24): against the d7897647b report only code.sha, code_digest, measured_at, plan and plan_sha256 differ. The plan changes as R7's acceptance row 6 predicts: plan_sha256 b5180c59b392 → b521446d290c487516048759f1522f5d94264add8d772b4ac144c39c4d409f83, and the report has no `plan_inputs` key. Every apply count is equal: rows changed only in `embeddings` (703,109), not_in_index 21,926, text_differs 106, stored_already, duplicate_key and no_vector_kind 0; `gating_moves` {}, `applied_before` [], computed_class full, verify ok ending "384 dims". `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome faf9bfc5a54d146c5926b0f41f86cbd3ae336d88b51364ed726d5f5c994ec40b. It replaces outcome f48c13ec (d7897647b) below, made stale by those commits.

**Outcome, superseded (2026-12-02, #2730, final head):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at d7897647b (clean tree, 02:45:08Z; code digest 1b58270882083b65; #2730, row 22's corpus_search catalog fill commit, which changes the import closure, not the migration; the later commits 8c71692f8 and f2ce7b27c leave the digest at 1b58270882083b65; report sha256 07173362cd66043fe51f2baae735a71c44992099e4a987dc6800abd4795e5652; against the ade6f3a2e report only code.sha, code_digest and measured_at differ: rows changed only in `embeddings` (703,109), plan_sha256 b5180c59b392): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome f48c13ec654bc6ce98c57ba0c40340aaf64b72671d55bc8c98f7af95fc7adb0e. It replaces outcome 01a0670d (ade6f3a2e) below, made stale by that commit.

**Outcome, superseded (2026-12-02, #2730):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at ade6f3a2e (clean tree, 01:08:37Z; code digest 0d1bd75142b5; #2730, row 22's bridge sidecar import, graph-session canonical ids and news has_bridge commits, which change the import closure, not the migration; report sha256 855a5e24cfff4dd3265e3d141e4ee070bf56fe78068029943f6d07866f5b5888; against the ee5401f54 report only code.sha, code_digest and measured_at differ: rows changed only in `embeddings` (703,109), plan_sha256 b5180c59b392): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome 01a0670ddff5df05af177a22021d3853d0ad1d91ac74f9cb6ec03b5fa7f1e4e9. It replaces outcome f2112a6d (ee5401f54) below, made stale by those commits.

**Outcome, superseded (2026-12-02, #2730):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at ee5401f54 (clean tree, 00:44:22Z; code digest f8d6f01e33fe; #2730, row 22's kg_index spellings, corpus_0029 and label-fetch commits, which change the import closure, not the migration; report sha256 917258f786845d363ed321ec3a0624d183750b7c536d0eb7e4bdb42aea7e3a98; against the 6918b2a32 report only code.sha, code_digest and measured_at differ: rows changed only in `embeddings` (703,109), plan_sha256 b5180c59b392): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome f2112a6df7cfc1eedfd6eebdf961143ba4201c97028b3dd9067ff0a49c14b9f3. It replaces outcome b69ddffa (6918b2a32) below, made stale by those commits.

**Outcome, superseded (2026-12-01, #2730):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at 6918b2a32 (clean tree, 21:03:03Z; code digest 9a2f626f2632; #2730, row 22's fixtures and corpus-graph label commits, which change the import closure, not the migration; on snapshot-prod-20261129, rows changed only in `embeddings` (703,109), plan_sha256 b5180c59b392, the plan of the 891115e4c report): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome b69ddffac217669398aeca143cd86e51da6a209c712be49936843d3d1111d706. It replaces outcome b12c4ee9 (2291d4bd) below, made stale by #2730's code changes.

**Outcome, superseded (2026-12-01):** `scripts/measure/build_outcome.py --migration 0055_seed_embeddings_from_lance` on the gate report measured at 2291d4bd (clean tree, 11:11:07Z; #2729, Podcasting 2.0 with 0063 registered, revision R3, which changes the import closure through registry.py, not the migration; against #2728's 5fdd44b5 report only code.sha, code_digest (6aa4fead251d) and measured_at differ: `applied_before` [], rows changed only in `embeddings` (725,210), every number and the plan equal to the 124472e2 report of revision R1, as R3's acceptance row 3 requires): `upgrade/outcomes/0055_seed_embeddings_from_lance.json`, outcome b12c4ee93137973917c96e0202d0b1363003804f51b0cf04e9972629691147d4. It replaces outcomes 9b62f8dc (5fdd44b5), b78b77e5 (ff12b84b), 41ce3cc6 (3a525cc59), 7a8bfac6 (0526a14a), cbaa801c (124472e2), 13020449 (01cad3e4), 094a421b (dad747e2), ee056a27 (c1e2e6b6), 007df59c (856f55dd), 2031adb0 (b71129ea), a84270ab (61dd1405), c1f7988b (57bc42a3), ef84b417 (e5151aa7) and 93c03496 (050dfea8), each made stale by a later code change. Until 0055 is applied on prod and recorded landed, every merge into its import closure carries a re-gate like this one (operator, 2026-11-30).
`make ci-fast` on 5aa9fbb1c, the commit holding the first outcome: `MAKE_EXIT=0`, `11578 passed, 86 skipped` (log `/work/closelistening/.pytest-tmp/ci-fast-0055-5aa9fbb1.log`).

## 9. Operator review

**Operator, 2026-11-30:** go on step 8's open conditions. Given in the operator's session and
relayed by database, then confirmed by the operator in this session ("Yes, record my go").

- Condition 2: the five step-5 spot checks without a named artefact are accepted as not covered.
- Conditions 3 and 4 stay checks before the apply. They are prod's embedding model and its
  override against `index_meta.json`, and section 10.
- The prod apply is a separate act in prod's session, not part of this landing.
- LanceDB stays a declared on-disk index for now; search gets a closer look at the next deploy.

**Operator, 2026-12-01:** 0063's registration edits `registry.py` and `cli_handlers.py` while
this record is open ("Allow now", given to database and confirmed by the operator in the Player
session: "I approve registration of 063"). 0055's re-gate on the Podcasting 2.0 head covers it.

Operator accepted: 2026-12-07 the MISSED line of section 5 (the code changes from rows 2 and 4,
and the refusal without the hook, written to the tree before this section was filled, by a
script the change-gate hook did not see). Given in chat to database's question (cut-over
condition R55-11), with the R1 acceptance read and the final re-gate since.

## 10. Before apply / deploy

The conditions set before the run: the run names the index copy's path and the snapshot id it was
measured against (database's review, 2026-11-29); the cut-over runbook checks that Common's entry point registers
`index_rows_from_rows` before the rows build (and #2698 makes the build refuse otherwise); and
`SELECT tableowner FROM pg_tables WHERE schemaname='corpus' AND tablename='embeddings'` returns
`migrator`, so the run's `ANALYZE` is allowed (database, 2026-11-29); and prod's embedding model,
with any environment override of `DEFAULT_EMBEDDING_MODEL`, equals the `index_meta.json` model the
seed copies (step 8, condition 3), or every seeded row is one the build never reads.

Prod order with 0063 (R3, row 6; 2026-12-01): 0055 is applied before 0063. The rows runner
applies `pending[0]` by id, and 0063's outcome names `applied_before`
`["0055_seed_embeddings_from_lance"]`.

The apply, from prod's logs (the database session, 2026-12-09). Pass 1, seeded from gate-0055's
index copy, stopped at the hook: 71 items differ, all in `counts` and `written_sha256`. The accept
gives each a cause: 55 from `scripts/cutover/build_accept_0055.py` (new runs, the 0054 and 0056
receipts, the 12-01/12-02 ledger respells) and 16 by hand. For 15 of the 16, one KG entity key
(two for iono 1734531) is not in the index, because the index holds its 11-29 canonical. The 16th,
2412ef76, seeds one more and has no key missing, and its hand cause says so.

Applied on prod: 2026-12-08 16:47:17Z to 17:37:29Z, release 706b770, migration run 3 ok, 698,566
receipts.
Operator go: 2026-12-08 16:46:57Z
Outcome sha256: 109be017d63601e8a6d0a5e0f7c3395593a2412295ac6c64351a6b524ad1e203
Accept sha256: 0d932a2b62df3ff1e52bd4fc3e49a0a64c13a6afad061d87f6da10d2a0248249
Module sha256: 3e2a3cac0c61d9052aa0e8760eb757a629c3f1a00cae8ed87219eca74f1ab093

The module hash is `m0055_seed_embeddings_from_lance.py` in the tree, unchanged since c62e1e4fd,
the public ref of the release's Common (1cf46a9).

## 11. After apply

The cut-over's after-measures, which cover every migration it applied (the database session,
2026-12-09). Nothing else was measured per migration.

- check-corpus after step 8 (2026-12-08 23:58:15Z): FAIL only on `json_entity_ids` 2 (the blogger
  bridges); `check_corpus_accepted` ACCEPTED_EXIT=0 (the operator's 2026-12-04 accept). Every other
  check PASS, including `index_is_the_served_items` and `cluster_member_count`.
- The step-9 stale count: 0 of 3,779 for all four gated enrichers (2026-12-09 06:33-06:36Z).
- This migration's embeddings in the index: `index-two-tier` `stale_vectors_deleted` 7,385, equal
  to the rehearsal's.
- CIL parity: not measured yet (running off-box on the X3, 2026-12-09).

## Not covered

- Run time and transaction size on prod: one transaction for every item. The gate on 7159971 was
  quadratic and database stopped it after 40 minutes. The receipt's lookup used
  `embeddings_model_idx` on a table analyzed while empty, at 5 to 25 ms a row. `Rows.insert` now
  runs `ANALYZE` on the table it fills at 1k, 16k and 128k rows, then every 128k. Measured with
  the fix on database's machine: the shipped gate 29m53s (under a load of about 38 on 32 cores) and
  the committed apply on the copy 36m48s for 725,210 rows. Prod's own time is not measured.
- The `ANALYZE` needs the `MAINTAIN` privilege on `corpus.embeddings` (or ownership). Without it,
  `Rows` refuses at the first `ANALYZE` instead of running quadratic. By design `migrator` owns it:
  infra's `infra/postgres/roles.sql:61` creates schema `corpus` with `AUTHORIZATION migrator`, the
  only role the migrate step uses (database, 2026-11-29). The live prod database's owner is not
  checked; section 10's pre-apply step does.
- Storylines are not seeded: the build embeds them from the corpus files (115 in the index).
- News is not seeded: the first build on prod embeds the served `news_article` documents again
  (44,788 rows in the copy's `news` and `news_aux` tables).
- Prod's own index may differ from the snapshot's copy if it was rebuilt after the snapshot; the
  run must seed from the copy the gate measured, or be measured again.

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `docs/wip/changes/0055_seed_embeddings_from_lance.gate.json`: sha256 `22f6e30d246c726854c90f47d47b5b275cfdabec74aa503f4664f3ad6ef2d8bc`.
- `src/podcast_scraper/upgrade/outcomes/0055_seed_embeddings_from_lance.json`: sha256 `f06dfa15027989c7faf0cb2850204f37f63b7bf756a8b159ec35c244db3aed1e`.
