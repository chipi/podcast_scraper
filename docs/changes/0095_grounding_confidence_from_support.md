---
id: 0095_grounding_confidence_from_support
class: full
status: open
issue: batch 4, after A7 (0089)
touches:
  - src/podcast_scraper/upgrade/migrations/m0095_grounding_confidence_from_support.py
  - tests/integration/upgrade/test_m0095_grounding_confidence_from_support.py
  - src/podcast_scraper/upgrade/registry.py
  - tests/unit/upgrade/test_batch3_registry_order.py
  - docs/guides/CORPUS_UPGRADE.md
---

# 0095: each insight's grounding_confidence is the best score of the support rows it has now

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Bars: eval-data `projects/batch4/BARS_0095.md`, registered 2026-12-26 (9b040bb2) before §4 and any
code. They are copied into §4b unchanged.

## 1. Intake

- **The ask:** the operator, in Eval's chat on 2026-12-26 (relayed by Database): set the stale
  `grounding_confidence` values to the max `nli_score` of each insight's current support rows,
  from 0089's stored scores, with no model call. Scope 70, on the operator's go in Eval's chat.
  It runs after 0089 in the prod order and gates on a clone with 0089 applied.
- **Where it was found:** 0089's §2. On `rhx_clone_rebuild4`, `max(score) ==
  grounding_confidence` holds on 173,785 insights and misses on 69 (eval-data 4593afe2). 0089
  left the column unmoved on purpose.
- **What the column means:**
  - Common's GI writer stores, on a grounded insight, the best `nli_score` among its
    `SUPPORTED_BY` edges. An ungrounded insight, or one with no score, has none
    (`stages/gi/fields.py:100-127`, `gi_as_v4.py:206-207`, on Common 0bd35ca0).
  - Rows: `insights.grounding_confidence`. Since 0089, each `insight_support` row holds its
    quote's score in `nli_score`.
- **Who reads it, in this repo (7be94419a + docs):**
  - the GI file rebuilt from rows writes it on the insight node (`db/artifacts_from_rows.py:424`);
  - the graph (`db/graph.py:1912`) and the API's insight model (`server/schemas.py:480`);
  - explore's `min_confidence` filter, for grounded insights only (`db/intents_explore.py:206`);
  - the search index's insight rows carry it in their payload (`search/rows_source.py:226`,
    `search/indexer.py:501`). The fingerprint does not hash it, so an incremental index run
    does not refresh it.
- **The band:** Common's `stages/gi/grounding_bands.py` (band table v1, `band()`) maps the value to
  high, moderate, low or insufficient. This repo does not import it.

## 2. Outcome and baseline

The outcome: every grounded insight with a scored support row has `grounding_confidence` equal to
the max `nli_score` of its current `insight_support` rows, and no ungrounded insight has one.
Nothing else changes.

Eval's derivation on `g89`, read-only, with each support row's score as 0089 writes it, from the
prod GI copy outside `upgrade-backups` (`BARS_0095.md`, not re-run by me):

- **69 grounded insights** store a value above the best score of the support rows they have now.
  In each, the stored value is the score of a quote whose support row a later migration removed.
  The new values lie in 0.75 to 0.95, and every one is lower than the stored one.
- **1 ungrounded insight** (`grounded` false, 0 support rows), `insight:0e8824891d9e34d8`,
  stores a value. Common's writer gives it none.
- Every other insight with a value already holds the best of its rows' scores.

My baseline on a clone with 0089 applied for real is still to come (Database is arranging the
clone). Until it exists, the 70 are Eval's count on `g89`, where 0089 was measured and rolled back.

**Update, 2026-12-26:** the clone is `g90` (a copy of `g89` with 0089 applied as run 134), and my
read of it is §4's table. The step-7 gate runs on `g90`, and its counts must equal §4's.

**Correction, 2026-12-26 (Database):** the gate runs on `g95`, which is `g90` with 0091 to 0094
applied, as prod's order runs them before 0095. Whether 0091 to 0094 write `insight_support`,
`evidence` or `grounding_confidence` is not checked. Before the gate, the same read-only read is
run on `g95` and compared with §4's table and the frozen list by id. Either this section records
that `g95` equals `g90` on every row, or §4 gets a dated revision with `g95`'s numbers.

**Result, 2026-12-26 (the read of `g95`):** on the 70, `g95` equals `g90`. The same read
(`r95_g95.py`, `r95_list_g95.py`, scratchpad; `corpus_ro`, read-only) gives every count in §4's
table unchanged, and its per-insight output equals `g90`'s in every category, by id and value. For
the 70 ids, value before, value after, bands, index row, GI file count and file floor are equal to
the frozen list's (70 ids each, 0 rows differ). Six tables differ in row count, because 0091 to 0094
wrote them; none of them is `insights` or `insight_support`. So §4's ledger baselines move, in the
dated revision at the end of §4.

## 3. Diagnosis by loss

One cause: `grounding_confidence` is written once, by the GI writer, from the edges of that run.
The row migrations that later removed support rows (0089's §7 names 0085, 0087 and 0088 as the
candidates for the 7 rows it found missing; which removed each of the 69's quotes is not traced)
did not recompute it. So the value outlives the quote it came from. The 1 ungrounded value has no
traced cause.

The build:

1. **m0095, on rows, from stored evidence only:** for each insight, the max `nli_score` of its
   `insight_support` rows (0089's column). A grounded insight whose stored value differs from that
   max gets the max. An ungrounded insight with a value gets NULL. Dry run as a rolled-back
   transaction, verify by SQL assertions (bar 3's rule over every insight), undo from the
   receipts, under the `migrator` role. It refuses to run unless 0089 is applied.
2. **Derived surfaces (bar 4):** the band of each changed insight, before and after, by Common's
   band table v1. The search index's insight rows for the 70 carry the old value in their payload
   and their fingerprint does not move, so the affected rows get a targeted update (ladder rung 3)
   and are listed. No rebuild.

Open, for §4:

- **A grounded insight with support rows but no scored row:** the rule has no max to give. Eval's
  derivation found none on `g89`; m0095 leaves any such value unchanged and counts it.
- **The writer:** Common's writer takes a GI file's stored property before the edges
  (`fields.py:123-127`). If a re-sync rebuilt an insight's rows from its GI file, the old value
  would come back. Whether a re-sync can restore a removed support row and its value together is
  not checked; that is the writer's question for Ingestion.
- **The 1 ungrounded insight:** how it came to store a value is not traced.

Not this change: whether the 69's quotes were removed rightly, which is the earlier migrations'
record, and prod's own count, which comes from the prod session on the operator's go there.

## 4. Prediction

Dated: 2026-12-26T14:17Z

Before any code, on `g90`: a copy of `g89` (0085, 0087 and 0088 applied, corpus
schema 0042), with 0089 applied for real as run 134 (Database, 2026-12-26 12:50Z). My read, as
`corpus_ro` in a read-only transaction (`r95_g90.py`, scratchpad), from the stored rows alone:

| On `g90` | Count |
| --- | ---: |
| `insights` rows | 177,077 |
| with a `grounding_confidence` | 173,852 |
| `insight_support` rows | 344,566 |
| `insight_support` rows with `nli_score` NULL | 0 |
| grounded, value equal to the max of its rows' `nli_score` | 173,782 |
| grounded, value above that max (to lower) | 69 |
| grounded, value below that max | 0 |
| ungrounded, with a value (to empty): `insight:0e8824891d9e34d8` | 1 |
| grounded, value, no support row | 0 |
| grounded, value, support rows but none scored | 0 |
| grounded, no value, a scored support row | 0 |

Both columns are `real`, so equality is exact. Eval's read of `g90` gives the same 69, 1, 0 and
173,852 (Database's relay, 2026-12-26), and the same scope as at 9b040bb2. Open point (a) of §3 is
answered: 0.

**The apply, predicted:**

- `insights`: 70 rows change, in `grounding_confidence` only. 69 get the max of their rows'
  `nli_score`, each lower than before, new values from 0.75 to 0.95. 1 gets NULL. 70 receipts.
- **After:** 173,851 insights with a value, every grounded one equal to its rows' max, and 0
  ungrounded with a value (bar 3's rule over all 177,077).
- **Must not move:** every other column of `insights`, `grounded` included; `insight_support`,
  `nli_score` included; every other table except the receipts, by digest; 177,077 `insights`
  rows.
- **Second apply:** writes nothing.
- **Undo:** the 70 values back exactly, every digest equal to before.

**Derived surfaces, predicted:**

- **The band** (Common's `band()`, band table v1, at the table's default floor; `r95_bands.py`,
  scratchpad). For the 69:

  | Before | After | Insights |
  | --- | --- | ---: |
  | high | moderate | 33 |
  | high | low | 5 |
  | moderate | low | 5 |
  | high | high | 19 |
  | moderate | moderate | 7 |

  43 of the 69 change band (33 + 5 + 5); 26 keep it. With the ungrounded one, which goes from low
  to `insufficient`, 44 of the 70. (Corrected at the second step-5 read: this line first said "44
  of the 69".) The files' floors are checked in the rows added below.
- **The search index:** an insight's index row carries the value in its payload, and the
  fingerprint does not hash it (§1). Predicted: 69 index rows get a targeted update with the new
  value; the ungrounded insight has no index row (rows added below). (Corrected at the second
  step-5 read: this line first said 70 rows, 1 with the key removed.)
- **Served reads** (§1's list): each reads the column at request time, so they change with it.
  Nothing is stored from them.

**Rows added by the step-5 read (2026-12-26),** from the same read of `g90` (`r95_list.py`,
`r95_floor.py`, scratchpad):

- **The frozen list:** `0095_grounding_confidence_from_support.list.json`, beside this record. For
  each of the 70: its id, the value before, the predicted value after (NULL for the ungrounded
  one), its band before and after by its own file's floor, whether it has a search-index row, and
  its GI file's `grounding_nli_min`. Bar 1 matches by id against this list.
- **The band, by each file's floor:** 61 of the 70 are in a GI file that sets `grounding_nli_min`,
  all at 0.75; the other 9 set none, and band table v1's floor when absent is also 0.75
  (`grounding_bands.v1.json`). So the band table above holds with the files' own floors. Each cell's
  ids are in the list. The 19 high-to-high and 7 moderate-to-moderate insights keep their band,
  but their value still falls. The ungrounded one goes from low (0.75) to insufficient.
- **The search index:** Common's `index_rows_from_rows` makes one insight row per insight that
  public's `insight_shown` passes (admin view) and that has text. 69 of the 70 have one, and the
  ungrounded insight has none (it has no supporting quote). Predicted: 69 index rows get the new
  value by a targeted update, and no other row moves, including the rows of the other 177,007
  insights.
- **Explore's `min_confidence`:** there is no default; with none given, nothing is filtered.
  Population: the 69 grounded insights; dropped means kept before (`before >= t`) and not after
  (`after < t`), as Postgres compares them. The column is `real` and the threshold binds as
  `double`, so a stored 0.90 widens to 0.8999999762 and is below 0.90 (measured on `g90` with
  explore's own expression, `r95_bind.py`: at 0.90 it keeps 34 of the 69's current values, the
  `double` reading's count, against 57 by a `real` reading). At 0.90, 25 drop out; at 0.80, 10.
  Per id: `explore_dropped_at` in the list. (Corrected at the third step-5 read: this line first
  said 38 at 0.90, counted by the bands without the comparison's types.)
- **Must not move, by name:** g90's 87 corpus tables with their row counts are in the list
  (`tables_on_g90`). Every one keeps its digest except `insights` (the 70 values) and
  `migration_receipts`, which gains exactly 70 rows (2,462,630 to 2,462,700). In `insights`,
  every column other than `grounding_confidence` keeps its value on all 177,077 rows. The GI
  file rebuilt from rows changes only on the 70 insights' nodes.
- **Bar 3's artefact:** m0095's `verify_rows`, an SQL assertion over all 177,077 insights (every
  grounded insight with a scored support row holds the max, and no ungrounded insight holds a
  value), run in the apply's transaction and read in the gate report.
- **Bar 6's artefacts:** `tests/integration/upgrade/test_m0095_grounding_confidence_from_support.py`,
  red before the module, and the step-8 `make ci-fast` log. Tests by name:
  `test_a_stale_value_gets_the_max_of_its_rows`, `test_an_ungrounded_value_is_emptied`,
  `test_a_value_that_holds_the_max_is_not_written`, `test_verify_refuses_a_value_off_the_rule`,
  `test_undo_restores_the_values`, `test_a_second_apply_is_refused`,
  `test_it_refuses_without_0089_applied`.

**Rows added by the second step-5 read (2026-12-26):**

- **The index half of bar 4:** a step-7 check reads the 69 changed insights' index rows by id
  after the targeted update. Predicted: 0 of 69 whose payload value differs from the list's
  `after`; the ungrounded insight still has no row; the rows of the other 177,007 insights
  unchanged. On the clone the builder runs the rung-3 update. On prod it is a run step after the
  apply, named in the handover (§10). m0095 itself writes rows only.
- **The run ledger:** `migration_runs` gains 1 row per run (57 on `g90`), and `migration_receipts`
  gains 70. No other table gains a row. `corpus_revision` moves by 1 (`upgrade/rows.py`,
  `bump_corpus_revision`).
- **Bar 1 by id:** the 70 insight ids in the apply's receipts equal the frozen list's ids, as sets
  (70 = 69 + 1).

**Rows added by the third step-5 read (2026-12-26):**

- **Must not move, the exceptions by name:** `insights` (the 70 values), `migration_receipts`
  (+70), `migration_runs` (+1) and `corpus_revision` (its one row's `revision` +1). Every other of
  the 87 tables keeps its digest; a third table moving fails the check.
- **Bar 1 by value:** for each of the 70 ids, the receipt's after-value equals the list's `after`
  exactly (`real` equality; NULL for `insight:0e8824891d9e34d8`). Population 70, mismatches 0.
- **Bar 4's band half:** a step-7 check lists each changed insight's band before and after from
  the served value at its file's floor; its 70 pairs equal the list's `band_before` and
  `band_after`: 44 change band (43 of the 69, and the ungrounded one) and 26 keep it.
- **The GI file rebuilt from rows:** a step-7 check rebuilds it from rows for each of the 70's
  items, before and after the apply, and diffs them. Predicted: 70 insight nodes change (69 in
  `grounding_confidence`, 1 losing it), 0 other nodes or edges change.
- **Undo and the index:** m0095's undo restores the rows only. After the undo, the same rung-3
  update runs again for the 69, and a check reads them by id: 0 of 69 whose payload differs from
  the list's `before`.
- **Bar 6's red artefact:** the commit that adds the 7 named tests precedes the module's commit,
  and §6 records that run's failures (ImportError on the module) before the module exists.

**Rows added by the fourth step-5 read (2026-12-26):**

- **Derived views and enrichers:** 0 stored surfaces besides the search index read the value. No
  SQL or materialized view covers `insights` (none in `db/migrations_corpus/versions`); the
  projections builder does not read it (`db/projections.py`); no in-transaction or after-commit
  surface is registered in this repo (`upgrade/rows.py:69-72`, empty). Common's readers
  (`cil_rows.py:359`, `perspectives.py:29`, `gi_view.py:242`, `cil_queries.py:1399`) read it at
  request time and store nothing.
- **The gate fields for bars 1 and 2:** `rows_changed_by_table` in the step-7 gate report, with
  `insights` 70 and every other table 0 (the gate's apply rolls back, so the ledger rows are read
  in the check's real apply, below).
- **Bar 5's end state after the undo,** from `upgrade/rows.py:1361-1466`:
  - `insights`: the 70 values as before.
  - `migration_receipts`: the undo keeps the apply's 70 and writes none, so 2,462,700.
  - `migration_runs`: +1 for the apply and +1 for the undo, so 59.
  - `corpus_revision`: +1 for the apply and +1 for the undo.
  - The projections: the undo drops every projections build and builds one again
    (`_drop_projection_builds`, since no receipt names a projection table). So the 7 projection
    tables and `projection_builds` differ by digest, as on 0089. Predicted equal by content,
    because the builder does not read the value.

  So bar 5's "every digest equal to before" holds for `insights` and the other tables, not for
  these four groups. Whether that meets bar 5 is for the step-8 reviewer and Eval, as on 0087 and
  0089.
- **Bar 1's integers:** of the 69, `after < before` on 69, and `after` in [0.75, 0.95] on 69 (0
  outside); min 0.75, max 0.95 (`r95_ints.py`).
- **Served reads:** a step-7 check reads one changed id through the graph (`db/graph.py:1912`) and
  through the API's insight model (`server/schemas.py:480`), each against the list's `after`:
  population 1 per surface, 0 mismatches.

**Step-8 spot checks added by the step-5 read:**

1. `insight:0e8824891d9e34d8` is NULL after, and its `grounded` is still false.
2. One of the 5 high-to-low insights: the value after equals the max of its current `nli_score`
   rows, read by id. Also one of the 19 high-to-high insights, whose value still changed.
3. m0095 refuses to run on a clone without 0089 applied
   (`test_it_refuses_without_0089_applied`).
4. The receipts' 70 ids equal the frozen list's ids.
5. One of the 177,007 untouched insights: grounded, its value equal to the max, no receipt, its
   row unchanged.
6. The undo: `insights` and every table outside the undo's own exceptions (below) equal to
   before by digest; the second apply refused, with 0 receipts. (Corrected at the fourth step-5
   read: this line first said all 87 digests equal, which the undo's ledger rows and projection
   rebuild make false.)
7. One changed insight's search-index payload value, read by id, equals the list's `after`.
8. One of the 26 band-keeping insights whose value changed: its value moved, its band did not;
   and `verify_rows`' count of off-rule insights over all 177,077 is 0.
9. After the dry run, all 87 table digests equal to before.
10. One of the 177,007 untouched insights that has an index row: its payload, read by id,
    unchanged.

**Not predicted:** prod's count (12 more GI files there, so more rows after 0089); the writer's
re-sync question (§3 (b)); how the ungrounded value arose (§3 (c)).

**Revision for `g95` (2026-12-26):**

Dated: 2026-12-26T21:30Z

The gate clone is `g95`: `g90` with 0091 to 0094 applied (§2). My read of `g95` (§2's result)
leaves every number about the 70 as above: the table's counts, the frozen list's rows, the bands,
the 69 index rows, explore's 25 at 0.90 and 10 at 0.80 (they follow from the values alone), and
the 177,077 and 177,007 insights. What moves are the absolute ledger baselines, which were `g90`'s.
The list now holds `g95`'s 87 table counts too (`tables_on_g95`); every row above that names
`tables_on_g90` as the baseline reads `tables_on_g95` for the gate.

| Table | On `g90` | On `g95` |
| --- | ---: | ---: |
| `corpus_migrations` | 23 | 27 |
| `insight_attribution` | 135,402 | 136,413 |
| `item_entities` | 180,615 | 180,618 |
| `migration_receipts` | 2,462,630 | 2,514,916 |
| `migration_runs` | 57 | 61 |
| `person_roles` | 37,532 | 37,533 |

The other 81 tables have equal counts on both. So, on `g95`:

- **Must not move:** `migration_receipts` gains exactly 70 rows, 2,514,916 to 2,514,986.
- **The run ledger:** `migration_runs` is 61 before, 62 after the apply.
- **Bar 5's end state after the undo:** `migration_receipts` 2,514,986, `migration_runs` 63.
  `corpus_revision` is +1 for the apply and +1 for the undo, as above.

Not read: `g95`'s `corpus_revision` value and the 87 digests; the gate reads both before and
after, so the rows above state them as moves, not values.

**Who reads the index payload's value (2026-12-26, Database's ask, for the cost of leaving the
69 index rows stale).** The index stores it as the `insights` table's `confidence` column
(`two_tier_indexer.py:733`, `_grounding_confidence`; 0.0 when absent). Readers in this repo, by
`grep -rn confidence src/podcast_scraper/search src/podcast_scraper/server`:

- **Ranking:** none. No search or fusion path reads `confidence`.
- **Filters:** none. The viewer's min-confidence chip is a downstream build's
  (`SearchFilterBar.test.ts:75`), and `explore`'s `min_confidence` reads the `insights` row, not the
  index (`intents_explore.py:208`).
- **Display:** the briefing pack's `confidence_p50`, the median of its insight hits' `confidence`
  above 0 (`context_pack.py:150-153`), served by `/api` search's briefing route
  (`server/routes/search.py:533`) and by `compare` (`compare.py:149`, `208-215`), whose summary
  sentence says which side "shows higher confidence".

So a stale payload moves only a briefing pack's or a comparison's p50, when one of the 69 is among
its hits. Common's readers of the index are not checked here.

### 4b. Eval's bars, copied unchanged (eval-data 9b040bb2, `projects/batch4/BARS_0095.md`)

1. **Exact:** the 69 get the max `nli_score` of their current `insight_support` rows, and the 1 gets NULL. No other
   insight row changes. Each is matched by id to eval's list, and any count off by one fails.
2. **Must not move:** every other column of `insights` (`grounded` included); `insight_support`, `nli_score`
   included; every other table except the receipts, by digest. The insight row count stays the same.
3. **The rule holds after:** every grounded insight with a scored support row has `grounding_confidence` equal to the
   max; no ungrounded insight has one.
4. **Derived surfaces:** the grounding band (`grounding_bands.py`) and anything served by it are listed per changed
   insight, before and after. The search index reads `grounding_confidence`, so its affected rows are refreshed
   (ladder rung 3) and listed, or the record shows that none is affected.
5. **Undo:** restores the 70 values exactly, with every digest equal to before.
6. **Tests red then green**, written before the module.

### Revision: `registry.py` registers 0096

Dated: 2026-12-27T20:47Z

Measured on 2026-12-27T01:22Z; this record's `touches` lists `registry.py` (the standing rule,
0089's record), and batch 5 registers 0096 after 0095 (0068's record, revision 6, has the line,
the integers and the landing count).

- **What moves for 0095:** its code digest, as for every registered migration (`upgrade.registry`
  is in the import closure). Its outcome is already stale (measured on `1c598573bb03`, the tree's
  is `a77b8b971b17` before the edit), so the landing check's line for 0095 stays "the outcome is
  stale", with a new tree digest. It is rebuilt with batch 5's outcomes, as at batch 4's landing
  (0085's record, the 2026-12-27 outcome note).
- **What does not:** 0095's selection, rule, counts and index step. Its plan and inputs do not
  name 0096, and 0096 runs after it in registry order, so 0095's §4 and §7 numbers stand.

## 5. Acceptance

**First read, 2026-12-26** (a fresh step-5 agent, 4 minutes, at 7523d4dbf):

```text
REVIEW 0095_grounding_confidence_from_support  2026-12-26  commit 7523d4dbf  reviewer fresh step-5 agent  minutes 4
Rows to add to the prediction:
1. Split the "insight_support rows, nli_score NULL" row into two rows.
2. The frozen list of the 70 ids as an artefact, each with its before and predicted after value.
3. The band moves by id per before/after cell, the unchanged-band cells included.
4. Whether any of the 70 files sets grounding_nli_min: a yes/no row with the count.
5. Search index: an integer for index rows per changed insight; the other 177,007 do not move;
   whether the ungrounded one has an index row.
6. Must not move by table name with row counts; insights' other columns; receipts exactly +70;
   the GI file from rows for unchanged insights.
7. Explore's min_confidence: the count of the 70 crossing the default, or state the default.
8. Named artefacts for bars 3 and 6.
Spot checks: the ungrounded one NULL and still not grounded; one high-to-low and one high-to-high
by id; m0095 refuses without 0089.
```

(Condensed from the reviewer's 10 lines; every row is kept.) All 8 rows and the 3 spot checks are
added to §4 above; none is removed. Not "complete", so **step 5 is not done**: no content code
until a read answers "complete".

**Second read, 2026-12-26** (a new fresh step-5 agent, 4 minutes, at a61690dbc):

```text
REVIEW 0095_grounding_confidence_from_support  2026-12-26  commit a61690dbc  reviewer fresh step-5 agent (second read)  minutes 4
Rows the prediction still lacks:
1. The band cells sum to 43 changes (33+5+5), not 44; fix and name the population.
2. The index line says 70 rows, 1 with the key removed; the ungrounded one has no row, so 69.
3. No artefact answers the index half of bar 4; name the check and who runs rung 3.
4. §2 says the clone baseline is still to come; g90 exists. Name the step-7 clone.
5. Name any run or ledger table that gains a row, with its +N.
6. Bar 1: the receipts' 70 ids equal the list's ids, as sets.
Spot checks: receipts' ids equal the list's; one untouched insight unchanged; undo with all 87
digests equal and the second apply at 0 receipts; one index payload by id against `after`.
```

(Condensed; every row is kept.) Rows 1 and 2 corrected two numbers of mine in §4; each correction
is marked where it stands. Rows 3 to 6 and the 4 spot checks are added. Not "complete": **step 5
is not done**.

**Third read, 2026-12-26** (a new fresh step-5 agent, 4 minutes, at fcdf97db6):

```text
REVIEW 0095_grounding_confidence_from_support  2026-12-26  commit fcdf97db6  reviewer fresh step-5 agent (third read)  minutes 4
Rows the prediction still lacks:
1. Name migration_runs (+1) and corpus_revision (+1) as the only other must-not-move exceptions.
2. Bar 1 by value: each receipt's after equals the list's after; population 70, mismatches 0.
3. Bar 4's band half: a step-7 artefact whose 70 pairs equal the list's bands.
4. The GI file from rows: a named check, 70 nodes changed and 0 others.
5. Explore's counts: the population and the comparison rule, the 0.90 boundary on a real column.
6. Undo: what happens to the 69 index rows; the check and the integer.
7. Bar 6's red artefact.
Spot checks: one of the band-keeping insights whose value changed, and verify_rows' off-rule count
0; after the dry run, the 87 digests equal.
```

(Condensed; every row is kept.) Row 5 found my explore count wrong: measured on `g90`, the
threshold binds as `double`, so 25 drop at 0.90, not 38; corrected and marked in §4. The read's
"43 changed, 27 kept" counted the ungrounded one as keeping its band; it moves low to
insufficient, so §4 says 44 and 26 of the 70. Rows 1 to 7 and the 2 spot checks are added. Not
"complete": **step 5 is not done**. A fourth read is the operator's call.

The operator chose a fourth read (2026-12-26, my chat).

**Fourth read, 2026-12-26** (a new fresh step-5 agent, 4 minutes, at 5a6300c56):

```text
REVIEW 0095_grounding_confidence_from_support  2026-12-26  commit 5a6300c56  reviewer fresh step-5 agent (fourth read, prediction)  minutes 4
Rows the prediction still lacks:
1. Derived views and enrichers that read grounding_confidence: an integer, and what happens to each.
2. The gate fields that answer bars 1 and 2.
3. Bar 5 after undo: the end state of migration_receipts, migration_runs and corpus_revision;
   spot check 6's "all 87 digests equal" conflicts with receipts kept.
4. Bar 1's integers: after < before on the 69; after in [0.75, 0.95] on the 69.
5. Served reads: a check reading one changed id through the graph or the API.
Spot check: one untouched insight with an index row, its payload unchanged.
```

(Condensed; every row is kept.) Row 3 found spot check 6 wrong; corrected and marked. All 5 rows
and the spot check are added. Not "complete": **step 5 is not done**.

MISSED: no step-5 read answered "complete"; four reads added 8, 6, 7 and 5 rows, every one kept.

Operator accepted: 2026-12-26 step 5 closed after four reads with all their rows added; the build
starts (my chat).

**Revision (registers 0096)'s acceptance:**

Dated: 2026-12-27T20:50Z

The same reader and pass as 0068's "Revision 6's acceptance" (the Ingestion session, about 15
minutes): accept. Its digest moves; its line stays "the outcome is stale" (seen at a77b8b971b17
before, and at 91939240516a on a copy with the edit); its §4 and §7 numbers do not depend on 0096.

## 6. Build

- **Module:** `src/podcast_scraper/upgrade/migrations/m0095_grounding_confidence_from_support.py`
  (`GroundingConfidenceFromSupportMigration`, to_version 2.8.45), registered after m0089. It
  refuses, with a `ValueError`, unless the ledger has 0089 `applied`. One SQL read gives each
  insight's stored value, `grounded`, and its support rows' max `nli_score` and scored count. A
  grounded insight whose value differs from the max gets the max; an ungrounded insight with a
  value gets NULL; a grounded insight with no scored row is left and counted (`unscored_left`).
  It writes through `ctx.rows.update`, one receipt per insight. `verify_rows` is §4's rule over
  every insight, in one SQL query.
- **Tests:** `tests/integration/upgrade/test_m0095_grounding_confidence_from_support.py`, the 7
  named in §4. The fixture is one episode with a stale grounded insight (0.9, rows 0.8 and 0.7), a
  grounded one that holds its max (0.6), an ungrounded one with a value (0.75) and a grounded one
  with neither. 0089 is applied to it for real, from a GI file.
- **Red, then green (bar 6):** before the module existed the file failed collection,
  "ImportError: cannot import name 'm0095_grounding_confidence_from_support'"
  (`scratchpad red95.log`). With the module: "7 passed". The tests could not be committed ahead of
  the module, as §4 named: the commit hook refuses a test file that fails collection. So bar 6's
  artefact is the recorded red run, not the commit order. (Corrected from §4's third-read row.)
- **Mutants:** 5 of 5 killed (`scratchpad m95_mutants.py`): the 0089 check removed, the
  ungrounded value kept, an equal value written, verify blind to ungrounded values, lowered and
  raised swapped.

**`touches` widened, 2026-12-26 (the standing rule, 0089's record).** `upgrade/registry.py`,
`tests/unit/upgrade/test_batch3_registry_order.py` and `docs/guides/CORPUS_UPGRADE.md` join this
record's `touches` from 0089's, because registering m0095 needs them. The order-test line has the
operator's go (2026-12-26, my chat).

## 7. Measure

**The gate (2026-12-26, Database).** `scripts/measure/corpus_change_gate.py` on `g95` (`g90` with
0091 to 0094 applied; 27 migrations in `applied_before`) at b182d6573 (clean tree), rolled back:
exit 0 in 3.0 s, `computed_class: full`, `rows_changed` 70, only `insights`, `gating_moves` {},
verify ok ("every insight holds its support rows' best score, or none when ungrounded"),
`code_digest` `3f8f8f295e29…`. The clone was reached as `migrator` with no password in the URL
(libpq's pgpass). The report is `0095_grounding_confidence_from_support.gate.json` (sha256
`c51eb5c24e04…`).

**Measured against §4:**

| Count | Measured | §4 | Difference |
| --- | ---: | ---: | ---: |
| `lowered` | 69 | 69 | 0 |
| `raised` | 0 | 0 | 0 |
| `emptied` | 1 | 1 | 0 |
| `unscored_left` | 0 | 0 | 0 |
| `rows_changed` | 70 | 70 | 0 |
| `rows_changed_by_table.insights` | 70 | 70 | 0 |
| other tables in `rows_changed_by_table` | 0 | 0 | 0 |

The gate rolls back, so it reads no receipt ids, ledger rows, index rows or undo. Those are the
apply-and-undo check's, below.

**The final re-gate (2026-12-27 01:22:57Z, Database).** The same gate on `g95` at a58452017
(clean tree; the rung-3 entry point 4e4f38eee and 0091 to 0094's records in), rolled back: exit 0,
`rows_changed` 70, only `insights`, the same counts, `gating_moves` {}, verify ok, `code_digest`
`1c598573bb03…`. Against the report it replaces, only `code`, `code_digest` and `measured_at`
differ. It is the record's gate report now (sha256 `ecef75df4162…`); it replaces `c51eb5c24e04…`.
The tests-only fix after it (12030e60f) is outside the digest, which hashes the migration's
import closure in the package and its list file (`outcome_hook.py:231-260`).

**The rows half: dry run, apply, second apply and undo on `g95` (2026-12-26, Public).** At
ebb3c4e2b's tree (0095's code as gated), as `migrator` through libpq's pgpass
(`check95.py`, scratchpad; output `check95/check95.json`). 83 tables digested by content
(the 87 less the 4 ledger tables), 419 s a pass:

| Check | Measured | §4 |
| --- | --- | --- |
| dry run: counts | lowered 69, raised 0, emptied 1, unscored_left 0 | same |
| dry run: tables moved | none | none (spot check 9) |
| apply (run 146): status, receipts | ok, 70 | 70 |
| apply: verify | ok, 0 off the rule over all 177,077 (spot check 8) | 0 |
| apply: tables moved | `insights` only; its other columns equal | `insights` only |
| receipts: tables | `insights` only | same |
| receipts: ids against the list | equal as sets, 70 (spot check 4) | 70 = 69 + 1 |
| receipts: before and after values against the list | 0 of 70 differ | 0 |
| stored values after, against the list's `after` | 70 of 70 equal | 70 |
| `migration_receipts` | 2,514,916 to 2,514,986 | +70 |
| `corpus_revision` | 2,254 to 2,255 | +1 |
| second apply | refused, `RowsRefused`, "is applied already", 0 receipts | refused |
| undo (run 148): status, receipts | ok, 70 | 70 restored |
| after the undo: values against the list's `before` | 70 of 70 equal | 70 |
| after the undo: tables differing from before | the 7 projection tables and `projection_builds` | the same 8 (§4, bar 5) |
| after the undo: `migration_receipts`, `corpus_revision` | 2,514,986; 2,256 | 2,514,986; +2 |

**One count differs from §4: `migration_runs`.** It went 61 before, 62 after the dry run, 63
after the apply, 64 after the refused second apply and 65 after the undo. §4 predicted 62 after
the apply and 63 after the undo, counting only the apply and the undo. The dry run and the
refused second apply each write a run row too. The apply's and the undo's own rows are +1 each,
as §4 says; the 2 more are the check's own extra runs. Nothing else in §4's ledger rows differs.

Operator accepted: 2026-12-27 `migration_runs` +4 against §4's +2, the dry run's and the refused
second apply's run rows as the cause (my chat).

Operator accepted: 2026-12-27 the 7 projection tables and `projection_builds` differing by digest
after the undo, the undo's rebuild as the cause, with the projections control below (0095's apply
and undo move none of the 7 by content) (my chat).

Operator accepted: 2026-12-27 bar 6's red artefact as the recorded red run (`red95.log`,
ImportError on the module) in place of §4's test commit before the module's, because the commit
hook refuses a test file that cannot be collected (§6) (my chat).

**The spot checks answered by the same run:**

1. `insight:0e8824891d9e34d8` is NULL after the apply, `grounded` still false. Pass.
2. A high-to-low insight, `insight:37ae0e7dd6b5199c`: 0.75 after, the max of its rows 0.75. A
   high-to-high one, `insight:00411ebdcada2a99`: 0.91 after (0.94 before), the max 0.91. Pass.
3. The refusal without 0089: by `test_it_refuses_without_0089_applied` (§6), not on the clone.
4. Receipts' ids equal the list's. Pass.
5. An untouched insight, `insight:0001bee64c3baac1`: grounded, 0.80, its rows' max 0.80, not in
   the list and so with no receipt. Pass.
6. The undo: `insights` and every table outside the 8 projection tables equal to before by
   digest; the second apply refused with 0 receipts. Pass.
7. An index payload, read by id: not measured (the index half, below).
8. Over all 177,077, `verify_rows` finds 0 off the rule. The band-keeping insight is covered by
   item 2's high-to-high one. Pass.
9. After the dry run, no table moved. Pass.

Spot check 10 also reads an index row (below).

**The projections control (2026-12-27 00:47Z, Public).** On `g95` after Ingestion's 0094 runs
(0094 re-applied as run 151), as `migrator` (`control95.py`, scratchpad; output
`control95/control95.json`). Each build's 7 tables compared by content with `build_id` left out,
as 0089's control:

| Step | Builds | Tables equal |
| --- | --- | --- |
| a fresh build on the same data | 37 against 38 | 5 of 7; `person_rankings` and `topic_speakers` differ |
| 0095 applied (run 152), then a build | 38 against 39 | 7 of 7 |
| 0095's undo (run 153), and its rebuild | 39 against 40 | 7 of 7 |

So 0095's apply and undo move no projection, and the 8 tables that differ after check95's undo
differ by rebuild alone, as on 0089. The first row's 2 tables differ before 0095 was applied, so
they are not 0095's. Why they differ (Ingestion, 2026-12-27, from the code and `g95`'s build
times): an undo drops every projections build and builds one from the undone rows
(`upgrade/rows.py:1398`, `1453-1457`), and an apply builds none. Build 37 was built during 0094's
undo (run 150, 00:34:44Z), and 0094's re-apply (run 151) built nothing, so 37 showed the rows
without 0094. The 2 tables are 0094's change to the projections, recorded in 0094's §8. Build 40,
at 0095's undo, is the first on `g95` with 0094 applied. `g95` ends with 0095 undone.

**The reads while applied (2026-12-27, Public; the step-8 reviewer's C1).** A second apply and
undo on `g95` (apply run 155, undo run 156, both ok, 70 receipts), as `migrator`, with the reads
made while 0095 was applied (`check96.py`, scratchpad; output `check96/check96.json`). The reads
alone were tried first as `corpus_ro` (Infra's own pgpass file), with no write:

| §4 row | Measured | §4 |
| --- | --- | --- |
| bar 4's band half: (band before, band after) per insight at its file's floor, Common's `band()` | 70 of 70 equal the list's pairs; 44 change band | 70 equal; 44 change, 26 keep |
| bar 1's integers: `after < before` on the 69 | 69 | 69 |
| bar 1's integers: the 69's after range | [0.75, 0.95] | [0.75, 0.95] |
| the GI artifact rebuilt from rows (`gi_artifacts_from_rows`, admin, all insights), the 47 items' before against after | 70 insight nodes differ, all 70 in the list and only in `grounding_confidence`; 0 other nodes or edges, 0 items with any other change | 70 nodes, 0 others |
| the same, after the undo against before | 47 of 47 items equal | equal |
| a served read through the graph (`graph.slice_items`, the node built at `db/graph.py:1912`), `insight:00411ebdcada2a99` | 0.94 before, 0.91 after; the list's `after` 0.91 | the list's `after` |
| explore's bound at 0.80: of the 69, kept before and not after | 10, the same ids as the list's `explore_dropped_at` | 10 |
| explore's bound at 0.90 | 38 (57 kept before, 19 after) | 25 |

The API's insight model (`server/schemas.py:480`) is built from the GI artifact the row above
rebuilds (`server/app_moments.py:275`, through an extension's `insights_from_gi`), so its input is
measured; the model itself is not built here, because its builder is the extension's.

MISSED: one changed id read through the API's insight model (`server/schemas.py:480`) against the
list's `after` (§4's served reads, population 1).

Operator accepted: 2026-12-27 the API model's read as not measured, with its input, the GI
artifact rebuilt from rows, measured above; the model's builder is an extension's, which does not
load here (my chat).

**Explore at 0.90 differs from §4: 38, not 25.** §4's 25 and the list's `explore_dropped_at` at
0.90 were counted with the threshold bound as `double`, as explore bound it on `g90` (§4: "a stored
0.90 widens to 0.8999999762 and is below 0.90"). The code under this gate carries A43's fix,
which casts the bound to `real` (`db/intents_explore.py:216-219`), so a stored 0.90 now passes a
0.90 bound. Measured with the shipped expression: 57 of the 69 kept at 0.90 before (§4's "57 by a
`real` reading"), 19 after, so 38 drop out. At 0.80 the two readings agree, and the 10 equal the
list by id.

Operator accepted: 2026-12-27 explore's 38 at 0.90 against §4's 25, A43's `real` bound as the
cause; the list's `explore_dropped_at` stays the `double` reading it was frozen with (my chat).

**The items, for §10 (`0095_grounding_confidence_from_support.index_items.json`).** The same read
gives each of the 70 insights' item, as `outcome_hook.plan_key` (the sha256 of the item's natural
id, never the id). The 70 are in 47 items. The 69 with an index row are in 46 of them. The
ungrounded `insight:0e8824891d9e34d8` is the only changed insight of its item, so its item is the
47th. It had no index row before (the list's `index_row` false) and has no supporting quote, so it
emits none after; whether its item's index rows are untouched is not read, since the index half is
not measured on the clone. §10 re-indexes all 47. m0095 does not read this file, so the code digest
does not move.

**The index half on the clone: not measured.** §4 promised that on the clone the builder runs the
rung-3 update for the 69 index rows and reads their payloads by id, after the apply and after the
undo. No entry point for that existed (the fingerprint does not hash the value, and the only way
to make a build re-index a chosen item was the private `_forget_fingerprints`), and `g95` has no
LanceDB index built from it; a full build is hours long (after-0049's index on prod: 40 min and
5,148 MiB on 8 cores). I wrote §4's row without checking that a tool existed.

MISSED: the index rows of the 69, read by id after the rung-3 update on the clone, after the apply
and after the undo (§4, the second and third step-5 reads' index rows, and spot checks 7 and 10).

Operator accepted: 2026-12-26 the clone's index half as not measured, for the reason above, with
the entry point built and tested instead (Database's chat, option (a); and my chat, "Rows half,
MISSED").

The entry point is `index --reindex-items FILE` (`search/cli_handlers.py`), over
`two_tier_rows.forget_item_fingerprints`, at 4e4f38eee. Its tests, on a fixture LanceDB index
(`tests/integration/search/test_reindex_named_items.py`): the named item's insight row takes the
new value with no new embedding, the other item's rows are byte-equal, a second run writes the same
rows, a build without forgetting keeps the old value, and a name that is no item is refused with
nothing forgotten. Red first: 3 of 4 failed on the missing function, and the fourth (the stale
value) passed. 5 of 5 mutants killed. §10 names it as the prod run step.

## 8. Verdict

**`make ci-fast` on 640ae19a4** (the tests' type fix on e60180cef; `scratchpad cifast_0095b.log`):
format-check, lint, lint-markdown, check-doc-structure, llms-txt-check, type, security,
complexity, deadcode, docstrings, spelling, check-test-policy, quality-metrics-ci and
profile-drift-check passed. test-fast gave "1 failed, 15496 passed, 87 skipped". The one failure
is the landing check, `test_every_registered_migration_under_the_regime_is_allowed_to_land`. On
that tree it listed 6 refusals, because 640ae19a4 does not hold 0091 to 0094's verdicts
(7ec3669c2). Run alone on 12030e60f, it lists only 0095's step 8. The stages after test-fast did
not run (`set -e`). A run of `ci-fast` before it, on a58452017, stopped at type on 3 mypy errors in
the two new test files, which 12030e60f fixes. A green `make ci-fast` on the landing sha is
owed (C4 below).

The two reviews were launched with no stated budget. Their own runs, from the session's records:
the first 59 s and 60,727 tokens, the second 48 s and 55,713 tokens. Each reported "about 4" and
"about 5" minutes by its own count.

1. **First verdict: GO WITH CONDITIONS** (a fresh step-8 reviewer, 2026-12-27, at c1e2baba5). Its
   conditions, and what was done:
   - **C1** the band pairs, the GI-from-rows diff, the served reads, bar 1's range and explore's
     counts, measured or MISSED. Met: measured on `g95` (§7, the reads while applied), except the
     API model's read, MISSED and accepted; explore's 38 at 0.90 accepted.
   - **C2** operator lines for `migration_runs`, the 8 projection tables and bar 6's red run.
     Met: §7, 2026-12-27.
   - **C3** §10, the prod run step. Met: §10.
   - **C4** a green `make ci-fast` on the landing sha. Owed.
   - **C5** the outcome after the verdict, from the gate report `ecef75df4162…`. Below.
2. **Second verdict: GO WITH CONDITIONS** (a new fresh step-8 reviewer, 2026-12-27, at
   ceacc8d95). It found §7 faithful to the three raw outputs (no mismatch), C2 met, and C1 and C3
   met but for the gaps below. Its conditions, and what was done:
   - **C1** the API model's read, measured or MISSED with an operator line. Met: MISSED and
     accepted (§7).
   - **C2** a prod check that the apply's receipt ids equal the list's 70. Met: §10 step 2, and
     step 1 names the outcome hook's plan diff, which stops an apply whose items differ.
   - **C3** the read-back's tool. Met: §10 step 5,
     `0095_grounding_confidence_from_support/readback.py`, tested on a fixture index
     (`test_readback.py`, red first on the missing module, then 5 passed).
   - **C4** the nightly rule, and N < 47 with the missing items re-indexed anyway. Met: §10 step 4.
     My first §10 said a smaller N meant items the run would not re-index. That was wrong: an item
     with no stored fingerprint is re-indexed, as every incremental run does.
   - **C5** the landing sha's `make ci-fast`, then the outcome. As the first review's C4 and C5.

Verdict: GO WITH CONDITIONS

- **C1** The band pairs, the GI-from-rows diff, the served reads, bar 1's range and explore's counts. Met: §7, measured on `g95` 2026-12-27; the API model's read MISSED and accepted; explore's 38 at 0.90 accepted.
- **C2** Operator lines for `migration_runs`, the 8 projection tables and bar 6's red run. Met: §7, 2026-12-27.
- **C3** §10's prod run step: the items derived on prod and compared, the receipts by id, `--reindex-items` under the nightly guards with the N cases, and the read-back by `readback.py`. Met: §10.
- **C4** A full green `make ci-fast` on the landing sha. Owed: Database, before landing. Met (Database, 2026-12-27, at a81bb4209 on public/b4-land-0095, with the test database): `make ci-fast` exit 0 (`=== ci-fast DONE 2026-12-27 09:12:14 ===`; mypy `Success: no issues found in 2419 source files`; tests 15,497, 2,081, 105 and 33 passed; docs and build exit 0). The security audit printed `SECURITY AUDIT FAILED - reported, NOT blocking (local run)` for the shared venv's filelock 4.2.11, lxml-html-clean 0.4.6 and transformers 5.13.1, which pyproject's floors already exclude; CI resolves them fresh. Its own file run alone on the same tree: 7 passed.
- **C5** The outcome built from the gate report `ecef75df4162…` after this verdict. Met: below.

**Outcome (2026-12-27):** built from the gate on `g95` at a58452017 (clean tree; `code_digest`
`1c598573bb03…`) by `scripts/measure/build_outcome.py`:
`src/podcast_scraper/upgrade/outcomes/0095_grounding_confidence_from_support.json`, outcome
ac7aac0315d8270653fd3afd9ec9b173cea8d72dd2814b79ea5a51bd5f990a28, rebuilt 2026-12-27 once C4 was met (it replaces 602aa281).

**Outcome (2026-12-27, after 0093's added-edge KG node fix):** 89de924fb (0093 writes an added edge's KG node before the edge; measured at 13c3839ba) changes a module in the digest closure that every migration shares. The gate on `g95` (`g90` with 0091 to 0094 applied) at 13c3839ba (clean tree), rolled back: `computed_class: full`, `rows_changed` 70, `gating_moves` {}, `code_digest` `d47dc7f0cc0a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 9d48325f1f0c621e8cecc4c0e72b572090bc6d42aa803b9aa17475d33247b72a. It replaces outcome ac7aac03.

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate on `g95` (`g90` with 0091 to 0094 applied) at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 70, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 2646832d31a5c6d410c53c992d459ba82fafaaaf5931307c06897a814ad0104f. It replaces outcome 9d48325f.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate on `g95` (`g90` with 0091 to 0094 applied) at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 70, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 0fe344784c4c886c85a2949e0b45d7c334a34169ebb5159190181a499a1ed729. It replaces outcome 2646832d.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `content_types.py`, `upgrade/registry.py`). The gate on `g95` (`g90` with 0091 to 0094 applied) at c04764011 (clean tree), rolled back: `computed_class: full`, `rows_changed` 70, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 68afd196309083f916c82a875743c8449fc84958ad50cd48c7708702763607f5. It replaces outcome 0fe34478.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

The prod apply runs alone, after 0094, on the operator's go in prod's chat. After it, one run step
updates the search index's rows of the changed insights (ladder rung 3). The clone did not measure
that step (§7, MISSED), so prod is the first place the index half is read.

1. **Apply.** `upgrade run` with 0095 alone pending. The outcome hook compares prod's per-item
   plan with the clone's first and stops with exit 4 on any difference (the corpus-migration
   skill), so an insight that changes on prod and not on the clone, or the other way round, stops
   the run before it writes. Expected: 70 receipts, `lowered` 69, `emptied` 1, verify ok.
2. **The receipts, compared by id.** Read-only, after the apply: the `insights` receipts of the
   apply's run, joined to `insights` by `insight_id` for their `natural_id`. Their set must equal
   the list's 70 ids, and each receipt's after-value the list's `after` (as `real`). Any
   difference stops here, before the index step: the migration's owner decides on m0095's undo.
3. **The items, derived on prod and compared.** Read-only: the items of the 70 insight ids
   (`insights` joined to `content_items` on `item_id`, their `natural_id`). Hash each with
   `outcome_hook.plan_key` and compare the set with `index_items.json`'s 47 `items`. Any difference
   stops the step: the clone is a 2026-12-18 dump and prod has had nightlies since, so an item can
   have moved. The plain ids go to a file on the box, one per line, never into this repo.
4. **The index step.** `python -m podcast_scraper.cli index --output-dir <corpus> --reindex-items
   <that file>` (4e4f38eee), as its own one-off in the nightly's index shape and with its guards
   (the corpus-migration skill's index steps: `docker run --memory 6g --memory-swap 8g`): outside
   the nightly window, with the nightly paused and no other index or pipeline run up, so no other
   build writes the index at the same time. It does not run inside `pipeline-llm` under that
   container's 2560m no-swap cap (Infra, 2026-12-27): the incremental run walks every served item
   whatever items are named (every document's metadata, about 550 MiB on rhx, then the news build
   and the sweep), so its memory is close to a nightly incremental index's, and whether it fits
   2560m is not measured (operator, 2026-12-27, my chat: no measurement, its own one-off on the
   operator's go in prod's chat). It forgets the 47 items'
   fingerprints, then runs the incremental index, which re-indexes those items from their rows with
   no new embedding. It also re-indexes any other item whose stored fingerprint differs from its
   rows', as every incremental run does. Its log line is `forgot N fingerprint(s) of 47 named
   item(s)`:
   - N = 47: as expected.
   - 0 < N < 47: the other items had no fingerprint for the build's model. The run re-indexes them
     anyway (no stored fingerprint is a difference), so this alone is not a failure; step 5 decides.
     Send the log to the owner with step 5's result.
   - N = 0: no item has a fingerprint for the configured model, so the build's model is not the
     index's, and the run would re-index every item. The flag runs before the index, so stop the
     command at that log line if it can be stopped, and in any case send the log to the owner
     before anything else runs.
5. **The read-back.** `env PYTHONPATH=<image src> python
   docs/changes/0095_grounding_confidence_from_support/readback.py <index dir>
   docs/changes/0095_grounding_confidence_from_support.list.json after` (tested on a fixture index,
   `test_readback.py`). It reads the index's `insights` table by each row's `source_id` (the
   insight's natural id). Expected: `READBACK PASS: population 69, mismatches 0, missing 0,
   unexpected 0`. "unexpected 0" means the ungrounded `insight:0e8824891d9e34d8` has no row. Any
   other line stops here, and the owner reads its JSON.
6. **The undo, if needed.** m0095's undo restores the 70 values from the receipts. Then steps 3 to
   5 again, with step 5's last argument `before`.

Not checked by these steps: index rows of insights outside the 70 in the 47 items. Their payloads
come from their own rows, which 0095 does not write. Also not checked: how long the index step
takes on prod.

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

_TODO_
