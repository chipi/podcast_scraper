---
id: 0070_entity_type_counts
class: full
status: landed
issue: none (the operator opens issues; batch 3, database's queue, 2026-12-11)
touches:
  - src/podcast_scraper/upgrade/migrations/m0070_entity_type_counts.py
  - src/podcast_scraper/upgrade/registry.py
  - src/podcast_scraper/db/projections.py
  - src/podcast_scraper/db/schema.py
  - src/podcast_scraper/db/migrations_corpus/versions/corpus_0035_entity_type_counts.py
---

# 0070: an entity's counts per source type

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class.

Why full: the rows gate counts any migration that writes a row as full (0063's record, "Why
full"). This one inserts rows into a projection table and no content table, and is expected to
move no gating number.

Number and version: id `0070_entity_type_counts`, `to_version` 2.8.20, the number database
reserved (0071's record: "2.8.19 and 2.8.20 are reserved for 0069 and 0070").

**Registry entry at the lock, after 0068** (database, 2026-12-12 (local date; the UTC day was 2026-12-11)). The code ships to batch-3/public
without its entry in `upgrade/registry.py`: 0068's measured record lists that file, and the gate
refuses an edit to it until 0068's record is re-dated. The entry goes in at the lock, after 0068,
so the registry's order is 0068, 0070, 0071, 0072 (RFC-139 §Rollout: "0068, 0070, 0071, 0072 to
0076").

## 1. Intake

- **The requirement.** RFC-139 §1: counts are per source type, never one mixed count; a page says
  "12 episodes · 30 articles". The table as built does not hold that shape: `entity_item_counts`
  is keyed `(build_id, entity_id)` with one `items` count across types (`db/schema.py`, written
  by `projections._write_counts`). RFC-139 §Rollout names this change: "A corpus migration for
  counts per type ... the source type in `entity_item_counts`' key (or a new table), the projection
  build writing it".
- **The design, decided by database.** A new table `entity_type_counts`, `(build_id, entity_id,
  content_type, items, insights)`, primary key `(build_id, entity_id, content_type)`, a cascading
  foreign key to `projection_builds` and one to `entities`, an index on `entity_id`; created by
  `corpus_0035_entity_type_counts`.
  - **Why a new table, not the type in `entity_item_counts`' key.** `entity_item_counts.umbrella`
    is a flag per entity (the topic is on nine tenths of the KG items, across types), so it has no
    meaning on a row per type, and its readers (`db/graph.py`, `db/intents.py`) read one row per
    entity. A key change would move both readers and the flag. A table beside it leaves
    `entity_item_counts` and its readers as they are, and the cards that need the split read the
    new table.
  - **One definition.** `projections._reached` gains a `by_type` option, so the totals and the
    per-type counts come from one rule. An item has one type and an insight one item, so per
    `(build, entity)` the types sum to `entity_item_counts.items` and `.insights`. An umbrella
    row with no items has no type rows.
  - **The type** is `content_items.content_type` of the item an appearance is on, and of the
    item an insight is on; not `item_entities.content_type`, which holds a family name
    (`podcast`).
- **The projection build** writes the table (`_write_type_counts`, viewer public) and counts it in
  its stats under `entity_type_counts`.
- **The migration** (`0070_entity_type_counts`, rows) gives the published build, made before the
  table existed, its rows from the same function (`projections.type_counts`), through
  `ctx.rows` (receipts). Insert only: a row already there is counted unchanged and never updated.
  `verify_rows` checks the sums against `entity_item_counts` and that no type row names an entity
  without a counts row.
- **Not here.** The readers of `entity_item_counts` that RFC-139 moves to the per-type counts (the
  card's `counts` map) are Public's own work and are not in this change; no reader reads the new
  table yet.

## 2. Outcome and baseline

- **Outcome.** The published build has a type row for every `(entity, content_type)` the entity is
  on, and for each entity the rows sum to its `entity_item_counts` row.
- **Baseline.** c0070_dry, a template copy of c0069_base (prod's 2026-12-11 clone; c0069_base itself
  untouched), with corpus_0035 applied, read in a READ ONLY transaction by
  `scratchpad/c0070/baseline.py`:
  - `entity_type_counts`: 0 rows; the table exists and is empty.
  - Published build 9 (inputs: corpus revision 692; the copy's corpus is at revision 698).
  - `entity_item_counts` of build 9: 97,593 rows, 97,572 with items, 21 with 0 items and some
    insights, 0 with neither, 0 umbrellas; sums 147,386 items and 1,715,857 insights.
  - Items by type and audience: news_article public 3,032 (2,769 served, 263 not), podcast_episode
    public 3,844 (3,842 served, 2 not); no item in review.

## 3. Diagnosis by loss

Not started.

## 4. Prediction

Dated: 2026-12-11T23:40Z

(Corrected 2026-12-14. I first wrote "2026-12-12", the local date. The commit that added it,
f9e854253, is 2026-12-12 00:40 +0100, which is 2026-12-11 23:40 UTC, and the gate reads stamps
as UTC. So the stamp was later than its commit. 23:40Z is that commit's time. This session's
transcript holds no write of this text with the record's path, so the time it was written is not
known; it was no later than the commit.)

**Snapshot.** c0070_dry, above. The integers come from
`scratchpad/c0070/baseline.py`, `off.py` and `fresh_build.py`, which read with the build's own
function. Prod's counts are not predicted here: they come from section 7's gate on a fresh dump.

**The build is stale on this snapshot.** The published build 9 was made at corpus revision 692 and
the corpus is at 698. Six entities differ between the live rows and build 9's counts: 2323
(org:workos), 79989, 80358 (org:madlanga-commission), 82097, 484379 and 484757. 484379 and 484757
are now merged under 2323 and 80358 (`canonical_id`), where build 9 counts them as entities of
their own (1 item each); 79989 and 82097 differ by 3 items. The cause of those two was not
traced. Totals are equal (147,386
items, 1,715,857 insights), the per-entity rows are not. The type rows come from the live rows
and the build's counts are the older ones, so with the code as first written 0070 on build 9
would have failed its verify (6 entities whose type rows do not sum to their counts row) and
rolled back (derived from `off.py`'s comparison; the run was not made on build 9, which the fresh
build then retired). **Since 2026-12-12 (local date; the UTC day was 2026-12-11) (database's decision) 0070 refuses a published build that
is not current before it writes anything**: its `inputs` must equal `projections.inputs_now`, the
inputs a build made now would record. On this snapshot build 9 would be refused (`corpus_revision
692 -> 698`) with "build the projections first" (derived from its inputs; not run, build 9 is
retired on c0070_dry and that copy is dropped). Building the projections first (`build-projections`, a
deterministic step, no LLM) publishes a build at revision 698.

**On a current build** (build 10, made with the new code on the copy, its type rows then removed to
leave the state the code before 0035 makes):

| count | predicted |
| --- | --- |
| `entity_item_counts` rows of the published build | 97,592 |
| inserted | 101,652 |
| unchanged | 0 |
| entities | 97,592 |
| rows_podcast_episode | 60,325 |
| rows_news_article | 41,327 |
| receipts | 101,652, all `entity_type_counts` |

- Items over the type rows: podcast_episode 92,487, news_article 54,899, total 147,386 = the counts
  rows' sum. Insights: podcast_episode 1,715,857, news_article 0 (no article carries an insight on
  the snapshot), total 1,715,857 = the counts rows' sum.
- 21 entities with 0 items and some insights have type rows (under podcast_episode); no entity has
  a counts row with neither.
- The build with the new code wrote 101,652 type rows, the same number, so the migration and the
  build agree on this snapshot.
- **What must not move.** `entity_item_counts` (every row and the umbrella flag), `entity_weeks`,
  every content table; no gating scoreboard number (no scoreboard reads the table). The regime's
  own rows move: one run, one ledger row, the revision bump.

### Revision: `registry.py` registers 0082

Dated: 2026-12-19T17:07Z

`upgrade/registry.py` is a path this record lists, so registering 0082 is a revision of it (0068's
record, revision 5, carries the change). `registry.py` gains the import
`m0082_adfree_cut_on_rows.AdfreeCutOnRowsMigration` and one entry after
`BridgeIdsOnTheirRowsMigration()`; no other line.

- **This migration's module, list and plan do not change:** no line of its file, its list or its
  plan inputs is touched, and its behaviour is not (the registry only names classes).
- **Its code digest does change.** `upgrade.registry` is in every migration's import closure here
  (`outcome_hook.module_closure`: 597 modules, `podcast_scraper.upgrade.registry` among them), so
  any edit to `registry.py` moves the one digest they share (now `23d5efcd5d88`, the same for
  0068 and 0070 to 0081). Its shipped outcome (code digest `2caccc7b…`) is already stale against
  the tree (`23d5efcd5d88`) and stays so; it is rebuilt on the chain
  at the lock (run sheet §2 item 3), as revision 4 of 0068's record already says.
- **Must not move:** this record's gate integers, the order of the registered ids.

## 5. Acceptance

Not started.

### Acceptance of the `registry.py` revision

Dated: 2026-12-19T17:10Z

One fresh reader (sonnet reviewer, `Review budget: 8 minutes`) read this revision and 0068's,
0071's, 0072's, 0073's and 0075's in one pass: "RECORD 0070: accept". It confirmed the stored
outcome's digest `2caccc7b` and that `upgrade.registry` is in the closure (the chain is the
parent package `podcast_scraper.upgrade`, whose `__init__.py:30` imports it under
`TYPE_CHECKING`, which `outcome_hook._imports` counts). Its note: this record's line 26 (the code
ships without its entry until the lock) is history, not contradicted.

## 6. Build

- The scenario tests, written first and seen failing (import errors for the missing table and
  module):
  - `tests/unit/podcast_scraper/db/test_db_projections.py`: an entity on an episode and an article
    has a row per type that sum to its counts row; an item in review or unserved counts under no
    type; an insight counts under its item's type, with no item edge; every entity's types sum to
    its counts row.
  - `tests/unit/podcast_scraper/db/test_db_entity_type_counts.py`: the table's keys; the
    downgrade drops it and the upgrade makes it again.
  - `tests/integration/upgrade/test_m0070_entity_type_counts.py`: the migration inserts exactly
    the build's rows and verify passes; undo removes them; a second apply is refused and writes
    nothing; a build the new code made gets nothing written; only the missing rows are inserted;
    no published build writes nothing; only the published build is written; a corrupted sum and a
    stray row fail verify; a counts row that disagrees fails the run and rolls it back.
  - Added 2026-12-12 (local date; the UTC day was 2026-12-11), seen failing first (`DID NOT RAISE RowsRefused`), in the same file: a
    published build behind the corpus is refused before anything is written, with "build the
    projections first", and no receipt; a build made after the corpus moved is current again and
    the run writes its rows.
- `corpus_0035_entity_type_counts` creates the table (and drops it on downgrade). The repo's
  migrations hold no GRANT statements (the plane roles get table privileges outside the
  revisions), so it adds none.
- `projections._reached(by_type=True)`, `projections.type_counts`, `_write_type_counts`, and the
  key `entity_type_counts` in the build's stats.
- `projections.inputs_now`: the inputs dict `build_in` records, factored out so 0070 compares the
  published build's `inputs` with the same definition.
- `upgrade/migrations/m0070_entity_type_counts.py`; not registered yet (registry entry at the lock,
  after 0068, above). It raises `RowsRefused` when the published build's `inputs` are not
  `inputs_now`, naming each input that moved.
- Tests (2026-12-12 (local date; the UTC day was 2026-12-11), on the dev engine's Postgres): the m0070 file, `test_db_projections.py`,
  `test_db_entity_type_counts.py` and `test_db_corpus.py` -> `202 passed`;
  `test_rows_plan_stable.py`, `test_registry_consistency.py` and `upgrade/test_rows.py` ->
  `93 passed`.
- The dry run on c0070_dry, build 10 as above (`scratchpad/c0070/dry_run.py`, 68.6 s through
  `run_migration(dry_run=True)` as the migrator engine): status ok, receipts 101,652 (all
  `entity_type_counts`), inserted 101,652, unchanged 0, entities 97,592, rows_podcast_episode
  60,325, rows_news_article 41,327, verify ok (97,571 entities with items, 101,652 type rows).
  Every number equals section 4's. It is a rehearsal of the code on a current build, not the gate:
  the clone gate, its `.gate.json` and the steps after 6 are not done.

## 7. Measure

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068 applied. Projection build 24 was published by `db
build-projections` right before.

- The gate report, `0070_entity_type_counts.gate.json`, was measured 11:04:28Z at
  `rehearsal/batch-3-lock` 8401d35b4 on a clean tree, in a transaction rolled back on rhx itself.
  - Class `light`, `rows_changed` 0.
  - inserted 0, unchanged 117,421 (podcast_episode 61,938, news_article 55,483), entities
    112,440.
  - Verify ok: "build 24: 112419 entity(ies) with items and 117421 type row(s)".
  - `applied_before`: 0055, 0063, 0066, 0068.
- This measures §10's expectation, inserted 0 on prod's data. §4's 101,652 inserts were the
  stripped build on c0070_dry, not prod's number.
- **A stall on the first attempt.** A first gate, started seconds after build 24 published, ran
  0070's verify query 15 minutes on CPU and was cancelled. The query alone then took 0.13 s, and
  the re-run gate 6 s.
  - The believed cause: no planner statistics for the new `build_id` before autoanalyze ran
    (10:26:21 and 10:26:23Z). It was not proven, because the cancelled session's plan cannot be
    read.
  - The fix is in the build: #2793 ANALYZEs its seven tables before it publishes (red first). The
    run sheet's §3.2 checks `analyzed 7`.
  - The gate above ran on that code.

## 8. Verdict

A fresh reader (sonnet reviewer, launched by Public, about 2 minutes and 66k tokens; launched
without a budget line) read this record, the module, its tests, the gate report of 10:42Z on
7ff3f2642 (the same integers as the 11:04Z report above) and run sheet §3.2.

- Its findings:
  - the gate equals §10 and §3.2;
  - a record class `full` against a measured `light` passes landing, because `full` is the
    stricter side;
  - `applied_before` is right;
  - `14 passed` on the module's tests;
  - the refusal "build the projections first" is tested;
  - the undo was tested only where every row was inserted.
- It judged the stale-statistics risk real at the lock.

Verdict: GO WITH CONDITIONS

- **C1** An ANALYZE between the build and 0070 in run sheet §3.2 (met 2026-12-19: the build's own
  analyze, with the run sheet's check of `analyzed 7`, and a manual ANALYZE for older code).
- **C2** The build analyzes its tables itself (met: #2793, 7e7d4a4e1).
- **C3** An undo test with the build's own rows beside the inserted ones (met:
  `test_undo_beside_the_builds_own_rows_removes_only_the_inserted_one`; `15 passed`).
- **C4** This record filled, the gate report committed, the outcome built, and §10 and §3.2 on the
  measured numbers (this commit).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 applied, then projection build 24 published with `analyzed 7`) from the lock at 47eb0887f
(clean tree), 23:20:13Z, rolled back: class `light`, `rows_changed` 0, `plan_sha256` `4f53cda1…`
and verify ("build 24: 112419 entity(ies) with items and 117421 type row(s)") all equal to §7;
`code_digest` `ac154a04…`. `upgrade/outcomes/0070_entity_type_counts.json`, outcome
9dfd875e132bce12e6811bee10ae426a78f0795b0e09aa93c659736548126d24. It replaces outcome ce81fd60.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0070_entity_type_counts` on the gate report of §7.
`upgrade/outcomes/0070_entity_type_counts.json`, outcome
ce81fd602c0bffd004538b329d034de9bbdf43801acfc2a7b43c9ee2fe991e45. It is rebuilt at the lock from
the gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at ef10d4bae (clean trees), 2026-12-20T15:41:10Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 0, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0070_entity_type_counts.json`, outcome 98d8a20fc495b327315095b81ac4f0ea0465c3ceb5c74e7f2f65c7818a9555af. It replaces outcome 9dfd875e.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at e207075ee (clean trees), 2026-12-21T09:34:45Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 0, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0070_entity_type_counts.json`, outcome b02510ad02e4a94c6b81b9b3817411abb8601702aeb6acea039f6abfe7c5ca16. It replaces outcome 98d8a20f.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 18f5c4899 (clean trees), 2026-12-21T15:14:39Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 0, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0070_entity_type_counts.json`, outcome 2e79f37f99dc1eb17252eeadfede4d261ef81265132157138c3d351e0678e4da. It replaces outcome b02510ad.

## 9. Operator review

Not started.

## 10. Before apply / deploy

- **Run order at the lock** (database, 2026-12-12 (local date; the UTC day was 2026-12-11)): the projection build (`build-projections`),
  then 0070. 0070 refuses a published build that is not current, so the build must come after
  the last write to served content and to the identity and cluster builds before 0070 runs.
- The registry entry after 0068 goes in at the lock (above).
- **Prod's expectation** (database, 2026-12-12): on prod, after the projection build on the
  deployed code, m0070 is expected to insert 0. That build writes `entity_type_counts` itself
  (`db/projections.py:328`, `:700`), and m0070 counts a row already there as unchanged
  (`m0070_entity_type_counts.py:70-72`; test
  `test_a_build_the_new_code_made_has_every_row_and_nothing_is_written`).
  - §4's 101,652 inserts were measured with the type rows removed from a build, so they are not
    prod's number.
  - Its verify still proves the invariant on prod's published build. 0070 stays in the chain as
    that guarantee.
  - Measured on rhx (prod's 2026-12-18 data, prod's order, §7): inserted 0, unchanged 117,421,
    entities 112,440, verify ok. The lock re-gates on the fresh dump.

The rest: not started.

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 08:22:46Z to 08:23:08Z, release b87eef2, migration run 17 ok, verify ok, 0 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: 2e79f37f99dc1eb17252eeadfede4d261ef81265132157138c3d351e0678e4da
Module sha256: 97107fc3cc9354978f763ab94dec6ac811b07726ef2d1e4e2a3902da7409db9f

## 11. After apply / deploy

On prod on 2026-12-22: the apply run ok and its verify_rows ok (migration_runs.result.verify), and the shipped outcome sha256 equals the one the run was stamped with.

The lock's after-measures on prod, 2026-12-22 (the run sheet; prod's values, relayed by the database
session):

- **Identity step (run sheet 3.12c), 13:47:47Z to 14:08:52Z:** build 16 published, 119,949
  clusters, 132 canonicals moved, twin repairs 0, `write_plan` 115.5 s, total 1,257.5 s;
  projections build 33. The dry build had counted 110 moves; the other 22 are members created
  after build 8, and each one's live canonical equals the dry build's target.
- **Section 4 step 1, the incremental index, 14:51:19Z to 16:38:16Z:** exit 0, peak memory 2.73
  GiB of 6 GiB. An earlier start at 14:20:51Z exited 2 on a command-line flag and wrote nothing.
  `check-corpus` PASS 37 of 37, `natural_id_refs` PASS.
- **Section 4 step 2:** the feeds spec 33ea4273; `enrich` 16:41:09Z to 16:53:01Z, status ok,
  566.6 s (`insight_density` and `insight_sentiment` 662 of 662, `guest_coappearance` and
  `grounding_rate` 1 of 1); projections build 34; `corpus_revision` 2874; `config_hosts_feeds` 1.
  A dry identity build after it: 0 moves, rolled back. The identity step after it: inputs
  unchanged, build 16 stays, twin repairs 0.
- **Run sheet 3.13 spot checks:** pass on build 16. Two wrong merges are known (squire with
  square; one canonical of kominers) and are batch 4's item 68.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

## 12. Retrospective

Not started.

## Not covered

- On prod's data the insert path writes nothing. It is covered by the tests and by c0070_dry's
  dry run (§6) only.
- The refusal is tested for a moved corpus revision. A moved identity or cluster build id, which
  `inputs_now` also compares, is not tested.
- The stall's cause (stale statistics) is believed, not proven.
