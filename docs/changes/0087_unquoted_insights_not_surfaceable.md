---
id: 0087_unquoted_insights_not_surfaceable
class: full
status: open
issue: batch 4 items 26 and 25, audit C10 gap 2
touches:
  - src/podcast_scraper/upgrade/migrations/m0087_unquoted_insights_not_surfaceable.py
  - src/podcast_scraper/upgrade/outcome_hook.py
  - src/podcast_scraper/upgrade/rows.py
---

# 0087 — a stored insight with no supporting quote is not surfaceable, as the writer now writes it

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is
filled before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it
counts only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

## 1. Intake

- Common's change `ungrounded_insight_not_surfaceable` (batch 4 items 26 and 25, on
  batch-4/common): the GI writer stamps `surfaceable: false` on an insight left with no quote, and
  `_apply_route_and_tag` routes it `connect` (tier 1 to 3) or `drop` (tier 0). Its §4 "Not
  covered": "The stored 3,085 keep `routing_tag: surface`. Nothing shows them; a later reader that
  trusts `routing_tag` without `insight_shown` would."
- Eval's audit C10 (eval-data 0da479e8, `projects/item26/NOT_COVERED_OWNERS.md`, gap 2): the stored
  3,085 need a rows corpus change from stored evidence, owner Database, on the operator's go.
- Operator, 2026-12-24 (Database's chat): fix it.
- Public `m0075_insight_voice_flags` left no-quote insights' flags as stored (operator 2026-12-12:
  the writer would have shown them again). The writer now hides them, so that reason is gone.
- Public `m0072.route_and_tag` is Common `_apply_route_and_tag` for stored rows (a NULL
  `surfaceable` reads as shown).
- Readers: `db/graph.py` `insight_shown` needs `grounded IS TRUE` and a current supporting quote,
  so no display path returns these rows (Common's record §2, Eval C10 items 5 to 7). Search: 62 of
  them have an `insight` embedding, dropped at query time by `_visible_insights` (Eval C10 item 6).

## 2. Outcome and baseline

Outcome: every served podcast insight with no `insight_support` row stores the writer's flags:
`surfaceable` false, and `routing_tag` and `salience` from `route_and_tag(tier, grounded, False)`.

Baseline on `rhx_clone_rebuild4`, read-only as `corpus_ro`, 2026-12-24T13:35Z, by the script
`0087_unquoted_insights_not_surfaceable/baseline.py` (served podcast insights, by grounded,
quoted, routing_tag, surfaceable, tier: count, items, salience min and max):

| grounded | quoted | routing | surfaceable | tier | insights | items | salience |
| --- | --- | --- | --- | --- | --- | --- | --- |
| false | false | connect | false | 2 | 15 | 12 | 0.4667 |
| false | false | connect | false | 3 | 81 | 46 | 0.7 |
| false | false | drop | NULL | 0 | 45 | 2 | 0.1 |
| false | false | **surface** | NULL | 2 | **1,592** | 304 | 0.5667 |
| false | false | **surface** | NULL | 3 | **1,493** | 543 | 0.8 to 1.0 |
| true | true | connect | false | 2 | 2,913 | 560 | 0.6667 |
| true | true | connect | false | 3 | 37,152 | 1,789 | 0.9 |
| true | true | drop | NULL | 0 | 35 | 1 | 0.3 |
| true | true | surface | NULL | 2 | 6,888 | 1,238 | 0.7667 |
| true | true | surface | NULL | 3 | 126,865 | 3,721 | 1.0 |

Unquoted with `surfaceable` not false: 3,130 insights in 734 items (3,085 `surface` in 732 items,
and the 45 `drop`). No grounded insight lacks a quote.

## 3. Diagnosis by loss

One cause: rows written before Common's writer fix. With no quote, the old writer stamped no
`surfaceable`, and `_apply_route_and_tag` read the absent flag as shown and routed tier 2 and 3 to
`surface` (Common's record §3). Nothing is lost to a listener today; the risk is a reader that
trusts `routing_tag`.

## 4. Prediction

Dated: 2026-12-24T13:41Z

On `rhx_clone_rebuild4`:

- insights_read 3,226 (every served unquoted insight); insights_changed **3,130**, in **734**
  items.
- routing_changed **3,085**: `surface` to `connect` (1,592 tier 2, 1,493 tier 3).
- surfaceable_changed **3,130**: NULL to false.
- salience: tier 2 0.5667 to 0.4667 (1,592); tier 3 0.8 to 0.7 (1,492) and 1.0 to 0.7 (1); the 45
  tier 0 `drop` 0.1 to 0.0, routing unchanged.
- The 96 unquoted `connect` rows: unchanged (already the writer's).

Must not move: every quoted insight (173,853 rows) in every column; every unquoted insight's
`speaker_voice_type`, `rank`, `tier`, `grounded`, `visible`, `document_id`, text and ids; the
`insight_support`, `evidence`, `insight_attribution` and `insight_mentions` rows; every other
table except the receipts; the insights row count. `rank` is not recomputed: the changed rows are never shown, so the order among shown
insights is the same.

Derived surfaces:

- Enrichment: the item input fingerprint hashes the GI document, which carries `salience`,
  `routing_tag` and `surfaceable` (`artifacts_from_rows._GI_INSIGHT_PROPS`), so the 734 items'
  enrichments go stale. After the apply, the enrichers re-run for those 734 items only (ladder
  rung 4), and every enrichment output of the 734 then carries the new input fingerprint. Outputs:
  `is_surfaceable_insight` now excludes the changed rows; which enrichers' values move is measured
  in §7, not predicted.
- Search: the 62 `insight` embedding rows of these insights carry no routing or `surfaceable` (to
  confirm in §7); query time already drops them. No search-index change.
- Enrichers' input set: `db/graph.py:497-504` `insight_current` (visible, not `drop`, a current
  document) reads no quote and no `surfaceable`, so the 3,085 stay in the enrichers' input after
  `surface` to `connect`, and the 45 `drop` stay out. `is_surfaceable_insight`
  (`enrichers/_loaders.py:195`) has no production caller in `src` (its callers are tests), so no
  enricher value is predicted to move; §7 measures it. The 734 items go stale through the
  fingerprint either way.
- Views and served API, read and gated: `intents.py:1822` and `:4700` (`attributed` from
  `routing_tag`), the column lists at `:1241` and `:1434`, `insights_from_gi` at `:3378`. Every
  path is behind `insight_shown`; SQL assertion: `insight_shown` is false for all 3,130 rows,
  before and after.
- `m0075_insight_voice_flags.py:58-63`: its "no-quote insights keep their stored flags" clause is
  superseded by 0087 (the reason, that the writer would show them, is gone). Its `verify_rows`
  stays green after 0087 (it skips unquoted rows); 0087 does not count m0075's verify as its own,
  and no later re-run of m0075 changes unquoted rows.

### 4b. Revision: the plan names an episode by its GUID's sha256

Dated: 2026-12-24T23:03Z

Operator, 2026-12-24 (Database's chat): a shipped outcome and its gate report hold no episode GUID
(real publisher ids and feed URLs; Public's names tests fail on them). Change:
`outcome_hook.plan_key(guid) = "sha256:" + sha256(str(guid)).hexdigest()`; the rows plan
(`Rows._metas`, so `plan()` and `plan_inputs()`) and the row scoreboard's per-item keys name each
item by it, on the clone and on prod alike.

Predicted on a re-run of the gate on `rhx_clone_rebuild4`: `rows_changed` 3130, `rows_changed_by_table`
and every `apply_counts` entry equal to the report at HEAD; the 734 plan rows equal to HEAD's except
`meta`, which is `plan_key` of HEAD's `meta` (so `plan_sha256` differs too); `episode_deltas` and the scoreboards stay empty (no row
scoreboard is registered); only `code`, `code_digest`, `measured_at` (and `plan_sha256`) otherwise differ. `plan_diff`
over a clone plan and a prod plan from the same GUIDs is empty. Not changed: the file regime's
`episode_plan` (its `meta` is a corpus path, not a GUID).

## 5. Acceptance

### 5b. Revision (§4b), read by a fresh agent

Dated: 2026-12-24T23:03Z

Read by a sonnet reviewer (`Review budget: minutes 5, tokens 40000`; about 1 minute, code read only,
no gate or test run). The core of §4b holds; its rows, taken into §4b: `plan_sha256` differs too
(added). Bars for the rebuilt report, each checked in §7 or §8: (1) `rows_changed` 3130,
`rows_changed_by_table` and every `apply_counts` entry equal to HEAD's; (2) 734 plan rows, every
`meta` `sha256:<64 hex>`, equal to `plan_key` of HEAD's metas, `counts`, `inputs_sha256` and
`written_sha256` equal per row; (3) `episode_deltas`, both scoreboards and `gating_moves` empty,
`computed_class` and `verify` equal; (4) only `code`, `code_digest`, `measured_at`, `plan_sha256`
differ; (5) no `http` and no GUID-shaped meta in the report or the outcome; (6) the unit tests for
`plan_diff` over equal GUIDs and for the scoreboard keys. Not covered: a shipped rows outcome whose
migration prod has not applied still holds raw metas and would stop at its plan diff until it is
rebuilt; the git-ignored `.gate.inputs.json` sidecar and `PlanStopped`'s printed input keys still
hold the rows' own natural ids under each hashed item.

Read 2026-12-24 by a fresh agent (sonnet reviewer, `Review budget: minutes 5, tokens 40000`;
about 5 minutes and 35k tokens, its estimate). Not complete; its rows, each taken into §4:

1. The quoted total was 174,853; the table sums to 173,853. Fixed.
2. "Must not move" did not name `visible`, `document_id`, and the support, evidence, attribution
   and mention rows. Added.
3. m0075's no-quote clause goes stale. Added.
4. `insight_current` keeps the 3,085 in the enrichers' input; `is_surfaceable_insight` has no
   production caller, so "now excludes the changed rows" was wrong. Rewritten.
5. The readers of the changed columns, gated by `insight_shown`. Added, with the SQL assertion.

Spot checks for §8:

- The one tier 3 ungrounded row stored at salience 1.0 (above route_and_tag's 0.8 for it): shown,
  and it ends at 0.7.
- `insight_attribution` rows of the 3,130: the same count before and after.
- The insights row count, and `rank` and `visible` for every row: identical before and after.

## 5a. Eval registration (2026-12-24)

Registered by the eval session before any source is written. §4's integers were derived again by eval, independently
of §2's baseline script. The derivation is eval's own script, `projects/item26/register_0087.py` at 52dd10bb:
read-only on `rhx_clone_rebuild4` as `corpus_ro`, every podcast insight with no `insight_support` row, routed by
`m0072.route_and_tag(tier, grounded, False)`. It gives 3,226 unquoted, 3,130 changed in 734 items, 3,085 routing
changes, and the four salience moves of §4 exactly (45 at 0.1 to 0.0; 1,592 at 0.5667 to 0.4667; 1,492 at 0.8 to 0.7;
1 at 1.0 to 0.7). The 96 unchanged are all `connect`, and no unquoted insight is grounded. All 3,130 are on served items:
the 2 unserved podcast items hold no insights. 173,853 insights are quoted.

### Bars (set before the build, not moved after it is measured)

1. **Exact counts** on the clone's dry run (a rolled-back transaction): insights changed 3,130 in 734 items; routing
   3,085 `surface` to `connect` (1,592 tier 2, 1,493 tier 3); `surfaceable` NULL to false 3,130; and salience exactly as
   above. Any count off by one fails.
2. **Must not move** (SQL assertions, before against after in the same transaction):
   - every quoted insight in every column;
   - every unquoted insight's columns other than `routing_tag`, `salience` and `surfaceable`;
   - the insights row count;
   - the `insight_support`, `evidence`, `insight_attribution` and `insight_mentions` rows;
   - every other table except the receipts.
3. **Hidden before and after:** `insight_shown` is false for all 3,130 rows, before and after.
4. **Undo:** applying the undo from the receipts restores every changed column of the 3,130, checked by the same
   assertions as bar 2 against the pre-apply state.
5. **Derived surfaces:**
   - after the apply, the enrichers re-run for the 734 items only, and every enrichment output of those items carries the
     new input fingerprint;
   - outputs of the other items are byte-identical;
   - the 62 `insight` embedding rows are unchanged.
6. **Tests red then green** for the migration's plan and verify, as §6 names them.

Operator accepted: 2026-12-24 bar 4 as passed in substance (the insights table is restored on all 177,079 rows; the
generic undo leaves 1 projection build where there were 2, build 31, equal to the clone's published build 25 in all 7
tables by row count and md5). Asked and answered in the eval chat.

Operator accepted: 2026-12-24 the §4 prediction miss of 732 stale items, not 734 (the 2 hold only `drop` insights, which
are outside the enrichment input). Bar 5 holds: all 734 current after the re-run, the other 3,224 byte-identical. Asked and
answered in the eval chat.

### Not covered by these bars

- Prod's rows: counted by the prod session before the apply.
- Which enrichers' values move for the 734 items: measured in §7, not barred, as §4 says.
- Rows written after Common's writer fix is deployed: new-writer rows, not counted.

## 6. Build

- Module: `src/podcast_scraper/upgrade/migrations/m0087_unquoted_insights_not_surfaceable.py`
  (`UnquotedInsightsNotSurfaceableMigration`), registered after `CleanedDocumentsDeletedMigration()` in
  `upgrade/registry.py` by the local commit 7ebd326a2 ("held, not pushed").
- Tests, 10:
  - `tests/unit/podcast_scraper/upgrade/test_m0087_unquoted_insights_not_surfaceable.py`:
    `test_a_tier_3_surface_row_becomes_connect_and_not_surfaceable`,
    `test_a_tier_2_surface_row_becomes_connect`,
    `test_a_tier_0_row_stays_drop_and_loses_the_shown_weight`,
    `test_a_row_already_the_writers_does_not_differ`,
    `test_a_row_stored_above_the_rule_differs`,
    `test_a_row_with_no_integer_tier_keeps_its_routing_and_salience`.
  - `tests/integration/upgrade/test_m0087_unquoted_insights_not_surfaceable.py`:
    `test_each_unquoted_insight_takes_the_writers_flags`,
    `test_after_the_apply_the_rule_holds_and_a_second_apply_is_refused`,
    `test_verify_fails_and_names_the_unquoted_insights_that_differ`,
    `test_a_dry_run_writes_nothing_and_undo_restores_every_insight`.
- Bar 6, run 2026-12-24 at 7ebd326a2 (logs in the session scratchpad `run2/`):
  - red (module deleted in a scratch worktree): both files fail at collection, `ModuleNotFoundError: No
    module named 'podcast_scraper.upgrade.migrations.m0087_unquoted_insights_not_surfaceable'` and an
    `ImportError` on the integration file; `red.log`.
  - green (test database): `10 passed, 1 warning in 2.00s`; `green.log`.
  - mutants, both killed, the file restored and checked by sha256; `mutants.log`: "quoted rows included"
    (the `where not exists (...)` clause dropped from `_UNQUOTED`): 3 failed, 7 passed; "surfaceable read as
    stored" (`target()` keeps `r.surfaceable`): 5 failed, 5 passed.

## 7. Measure

Measured 2026-12-24 on the throwaway database `g87` (a copy with 0084 as its last applied migration; 177,079
insights), as `migrator`, with the registration commit `b34a828bd` ("held, not pushed") on public
`batch-4/public` at 380cd2f40. The measuring scripts are not in this repository (they load the private shared package by path); Database holds them unchanged with the logs. Logs under the session scratchpad
(`.../scratchpad/`): `before.log`, `gate.log`, `dry.log`, `apply.log`, `after.log`, `undo.log`,
`afterundo.log`, `enrich_dry_734.log`, `enrich_ep_734.log`, `enrich_ep_undo.log`, `enrich_ep_undo2.log`,
`enrich_corpus_after.log`, and the `run/` directory (every measure as JSON).

Commands (all from the worktree root; the URL is built in-process from rhx's secret file and never printed):

| Step | Command | Result |
| --- | --- | --- |
| before | `measure.py before <run>` | 34.9 s; baseline table equal to §2; 177,079 insights |
| gate | `run_0087.py gate <run>` (calls `corpus_change_gate.rows_gate`, as `--database-url` does; the URL stays off argv) | `computed_class: full`, 3,130 rows of `insights` written, verify ok, 7.0 s; "no row scoreboard registered: gated on the plan only" (the gate script registers none), so `gating_moves` is `{}` |
| dry run | `run_0087.py dry <run>` | run 90, ok, 3,130 receipts, 734 items, verify ok, 4.8 s; a first dry run ran before it (its printer failed after the run was recorded) |
| apply | `run_0087.py apply <run>` | run 91, ok, 3,130 receipts, 734 items, verify ok, 3.8 s, revision bumped |
| undo | `run_0087.py undo <run>` | run 92, ok, 3,130 receipts restored, 51.5 s |

`measure.py` and the dry run: a measure taken after the dry run equals the one before it in every number (the
dry run is rolled back).

### Counts against §4 (apply and dry run give the same)

| number | predicted | measured |
| --- | --- | --- |
| insights_read | 3,226 | 3,226 |
| insights_changed | 3,130 | 3,130 |
| routing_changed | 3,085 | 3,085 |
| surfaceable_changed | 3,130 | 3,130 |
| items | 734 | 734 |
| verify | ok | ok: "every served unquoted insight is stored not surfaceable" |
| receipts by table | `insights` only | `insights`: 3,130 |

Salience of the 3,130, before to after: tier 0 `drop` 0.1 to 0.0 (45); tier 2 `surface` 0.5667 to `connect` 0.4667
(1,592); tier 3 `surface` 0.8 to `connect` 0.7 (1,492) and 1.0 to 0.7 (1). The 1.0 row is insight_id **165491**
(`insight:0e8824891d9e34d8`, tier 3, ungrounded): now 0.7, `connect`, `surfaceable` false. Every one of the 3,130 has
`surfaceable` false after.

### Bars of §5a (before, after the apply)

| bar | result | number |
| --- | --- | --- |
| 1. exact counts | PASS | the table above, no count off |
| 2. quoted insights unchanged | PASS | 173,853 rows, full-row md5 `b16419d9...` before and after |
| 2. must-not-move columns of all insights (insight_id, rank, visible, speaker_voice_type, tier, grounded, document_id, text) | PASS | 177,079 rows, md5 `57f5339b...` before and after |
| 2. insights row count | PASS | 177,079 before and after |
| 2. `insight_support`, `evidence`, `insight_attribution`, `insight_mentions` | PASS | rows and md5 of every row equal: 344,573 / 344,573 / 135,403 / 1,802,082 |
| 2. attribution of the 3,130; mentions of the 3,130 | PASS | 0 and 0 attribution rows (no change possible); mentions 32,057 before and after |
| 2. every other table except the receipts | not measured | see Not covered |
| 3. `insight_shown` false for all 3,130, before and after | PASS | shown count 0 of 3,130 for viewer ADMIN and for PUBLIC, before and after (`db.graph.insight_shown`) |
| 4. undo restores the pre-apply state | PASS | after the undo, the full-row md5 of all 177,079 insights is `4a0ac821...`, the before value; quoted, unquoted and must-not-move hashes, the four tables, the embeddings and the current fingerprints of the 734 all equal `before` |
| 5. the 62 `insight` embeddings | PASS | 62 rows (join `embeddings.object_id = insights.natural_id`, `kind = 'insight'`), md5 `58bf8e0a...` before and after; 105 insight embeddings belong to all 3,226 unquoted insights |
| 5. every enrichment output of the 734 carries the new input fingerprint | PASS, with a finding on the count | see below |
| 5. every other item's outputs byte-identical | PASS | below |
| 6. tests red then green | not run here | this measure ran the migration, not its tests |

### Derived surfaces: enrichment

The migration alone moved no enrichment row (`enrichment_outputs` md5 over 20,106 published rows equal before and after
the apply). The input fingerprint (`staleness.item_input_fingerprint`) of the 734 items:

- **732 changed, 2 did not.** The two (`0d6108b3-8435-4010-9141-b48f0145a86f`, `774dd005-8b31-4ba1-9549-b474011e8753`)
  hold only tier 0 `drop` rows, and the GI document for the enrichers leaves `drop` rows out. §4 said the 734
  items go stale; **it is 732**. The two stay current.
- On `g87` before the migration 140 of the 734 were already stale (stored fingerprint not equal to the current one):
  an earlier change, not 0087. 594 were current and 592 of those went stale through 0087.
- `enrich --dry-run`, whole corpus, after the apply: `insight_density` and `insight_sentiment` stale 1,249 of 3,958
  (`inputs_changed`); the 6 corpus-scope enrichers "not gated, a run redoes it whole"; `person_web` and `org_web`
  `full_pass=3958`.

Re-run for the 734 only: the enrichment CLI has no item filter (`--only` selects enrichers), and its staleness gate
would take all 1,249. `enrich_g87.py` with `ONLY_ITEMS` limits the episode bundles the run walks to the 734; the
publish carries every other item's output over (`db.enrichment_rows._carried`). Command: `enrich_g87.py <empty dir>
--profile prod_dgx_full --only insight_density,insight_sentiment`. The first attempt failed at the publish
(`too many connections for role "migrator"`: the role's limit is 2; nothing published); the pools are 1 with no
overflow in the script. Result, run `ecd10a18`: status ok, 275.6 s, 732 items x 2 enrichers re-run, builds
`insight_density` 118 and `insight_sentiment` 117 published (wall time 5m34).

- every one of the 734 items carries the current input fingerprint in both enrichers' stored inputs map: 734 of 734;
- every other item: stored fingerprint unchanged 3,224 of 3,224; output md5 unchanged 3,224 of 3,224, for both
  enrichers; the 8 other enrichers' published outputs unchanged (not re-run);
- **values that moved for the 734: `insight_density` 56 and `insight_sentiment` 56 of 734 outputs.** All 56 are items
  that were stale before 0087 (140 pre-stale items; 56 of them have outputs that differ from the stored ones).
  Undo control below shows 0087 itself moves none.

### Undo, then the enrichers again

After the undo the insights table equals the before state (bar 4). The enrichment outputs the apply had written stay
(an undo restores `insights` only), and the current fingerprints return to the before values, so the stored ones
read stale again: `enrich --dry-run` for the 734 says `stale=732 of 734` for both enrichers. Re-run for the 734:
run `3ab29452`, 417.8 s, `insight_density` 730 ok and 2 hard timeouts (5 s, a loaded machine), `insight_sentiment`
732 ok, status failed; the 2 timed-out items re-run alone (run `ab547a4d`, 35.5 s, status ok). After that:

- the 734 carry the current fingerprint again, 734 of 734, and the other 3,224 are unchanged;
- **the outputs of the 734 after the undo re-run equal the after-apply re-run's, field by field: 0 outputs differ**
  (`fields_diff.py afterenrich undoenrich`, `insight_density` and `insight_sentiment`, 734 each);
- **against the original "before" they are not byte-equal either: the same 56 and 56 differ.** So the 56 come from
  the staleness 0087 did not cause, and 0087 changes **no enricher value**: `is_surfaceable_insight` has no production
  caller and `insight_current` reads neither `surfaceable` nor a quote, as §4 said. Only the input fingerprint moves.

### Side findings of the measure

- `corpus-only` run for the corpus and entity enrichers, run `b2a0a6e3`: five of six corpus enrichers failed
  (`database (corpus_ro) is not reachable`: the 2-connection limit under child processes), and `temporal_velocity`
  ran and published build 119 at **version 1.6.0, where `g87`'s published build was 1.4.0** (Common's enrichers
  newer than the copy's): 288 entity outputs changed, 5,051 added, 5,631 removed, and the corpus output (its `now`).
  This is the version, not 0087, and it is not part of the 734-item re-run. `person_web` and `org_web` (network) were
  not run.
- The identity-ledger refresh after each run failed (exit 4, "feed_config_hosts: no feeds.spec..." under the empty
  corpus dir): environment of the scratch dir, after the enrichment's publish.
- Each enrichment run also published a projections build (26 to 29) on `g87`.
- Enricher code: Common's extensions loaded by path from `/work/closelistening/wt-db-common/src` (nothing
  installed; `use_extensions`), at 9a67b72e when read; the worktree has since moved (380ad10f), so the code that
  ran is not pinned by this record.

Timings: gate 7.0 s, dry run 4.8 s, apply 3.8 s, undo 51.5 s, each measure about 35 s, enrichment re-run for the 734
275.6 s (after the apply) and 417.8 s + 35.5 s (after the undo). `pg_stat_activity` showed 0 autovacuum workers on `g87`
before the first read; it was not read again before each timing.

**builder's GO or NO-GO: GO.** Deciding numbers: `insights_changed` 3,130 in 734 items as predicted (routing 3,085,
`surfaceable` 3,130), the quoted insights' md5 identical before and after, `insight_shown` true for 0 of the 3,130
before and after, and the undo returns all 177,079 insights to the before md5. Findings that do not change the verdict:
732 items stale, not 734; 0087 moves no enricher value.

### Not covered by this measure

- Prod's rows (a copy of rhx's clone, not prod).
- Bar 6, the migration's unit tests red then green: not run here.
- Every table other than the insights, the four named tables, the embeddings and the enrichment outputs: not hashed
  before and after the apply (the receipts say `insights` only: 3,130).
- Corpus-scope and entity-scope enrichers after the apply: not re-run (the run failed, above); whether any of them
  reads `routing_tag` or `salience` is not measured. `person_web` and `org_web`: not run.
- Search-index and `corpus_checks` results (`db check-corpus`): not run.
- Whether the served API output changes: not called; only `insight_shown` was evaluated.
- The 140 pre-stale items' staleness: cause not traced.

### Added by Database after the measure (2026-12-24)

- Bar 6, from the build: the unit and integration tests were red first (`ModuleNotFoundError` before the module
  existed) and green after (10 passed); the mutants "quoted rows included" (3 failed) and "surfaceable read as
  stored" (7 failed) were killed. Commit 691f512f4's message; not re-run on `g87`.
- Correction to §4 and to the line above: `is_surfaceable_insight` HAS production callers, in Common:
  `insight_density.py:116-129` and `insight_sentiment.py:92`. Neither can move on 0087: density counts an
  insight only with a quote id (`:129`), and sentiment also requires `insight_shown` (`:92`), which needs a quote;
  every insight 0087 changes has none. The measure agrees: after-apply and after-undo outputs of the 734 are equal.
- The corpus and entity enrichers, read in code, not run: `git grep -E "routing_tag|salience|surfaceable"` over
  Common's enrichers finds only the two above, `org_web.py:97` (an unrelated reason string) and a comment in
  `topic_consensus.py:320` (it orders by insight id, not salience). No other enricher reads the three columns.
- Correction, 2026-12-24 (second measure, below): the mutant "surfaceable read as stored" failed **5** tests,
  not 7 as written above; "quoted rows included" failed 3, as written.

### Second measure (bars 2, 4 and 6 in full), 2026-12-24

Code: public `batch-4/public` plus the local registration commit 7ebd326a2, gate report `code.dirty: false`
(`computed_class: full`, 3,130 rows of `insights`). Database `g87`, as `migrator` (pool 1, no overflow), with 0
autovacuum workers before the apply and before the undo. Starting state: 0087 undone (run 92). Scripts and logs
under the scratchpad `run2/`: `measure2.py`, `cmp2.py`, `projcmp.py`, `m2_before.json`, `m2_after.json`,
`m2_afterundo.json`, `apply.log`, `undo.log`, `cmp2.log`, `projcmp.log`. Hash of a table: row count, and md5 over the
string_agg of the md5 of each row's `to_jsonb(row)::text`, ordered by the primary key (two levels, because one string
over `embeddings` passes 1 GB). All 165 base tables of the schemas `corpus`, `operator`, `player` and `shared` are
hashed; `corpus.segments` (the partitioned parent) is counted, and its rows are hashed through its 16 partitions.
Plus the md5 of every insight as `to_jsonb(i) - routing_tag - salience - surfaceable`, ordered by `insight_id`.

Steps: before, apply (run 94: ok, 3,130 receipts, 734 items, verify ok, 3.2 s), after, undo (run 95: ok, 3,130
receipts restored, 42.2 s), afterundo. Each measure took 121 to 131 s.

**Before against after the apply: 5 of 165 tables differ.**

| table | before | after | |
| --- | --- | --- | --- |
| `corpus.insights` | 177,079 rows | 177,079 rows | 3,130 rows changed (full-row md5 differs); 0 rows differ outside the three columns |
| `corpus.migration_receipts` | 1,405,575 | 1,408,705 | +3,130 |
| `corpus.migration_runs` | 43 | 44 | run 94 |
| `corpus.corpus_migrations` | 20 | 20 | content changed |
| `corpus.corpus_revision` | 1 | 1 | content changed (bumped) |

No other table differs after the apply, projection tables included (the apply published no projections build).
The insights md5 without the three flags is `3ef0726d08eeffca5f31a932161275eb` before, after and after the undo.

**Before against after the undo: bar 4 is FAIL as written.** The insights table is restored (full-row md5
`372c466e0d1159c5dfeef8d96a6bd904`, the before value; 0 of 177,079 rows differ). But bar 4 and the measure's
expectation were "every table except the receipts and run bookkeeping equals before", and 8 tables differ besides
the bookkeeping (`migration_receipts` 1,405,575 to 1,408,705, `migration_runs` 43 to 45, `corpus_migrations`,
`corpus_revision`):

| table | before | after the undo |
| --- | --- | --- |
| `projection_builds` | 2 | 1 (build 31) |
| `cluster_reach` | 20,834 | 10,417 |
| `entity_item_counts` | 224,658 | 112,329 |
| `entity_type_counts` | 234,618 | 117,309 |
| `entity_weeks` | 299,846 | 149,923 |
| `person_rankings` | 5,664 | 2,832 |
| `topic_relations` | 699,518 | 349,759 |
| `topic_speakers` | 132,220 | 66,110 |

Why: the generic row undo drops every projections build and builds one again in its own transaction
(`upgrade/rows.py:1387` `_drop_projection_builds`, `:1445` `projections.build_in`). It dropped g87's 2 builds and built
1 (build 31, published 15:29:10, `inputs` `{corpus_revision: 2246, cluster_build_id: 23, identity_build_id: 11}`). That
is the framework's undo, not 0087 code. The bar is not changed here.

Content of build 31 against `rhx_clone_rebuild4`'s published build 25 (`projection_builds`: 24 retired, published
2026-12-21 15:13:20, revision 2221; 25 published, 2026-12-21 16:17:23, revision 2236), read as `corpus_ro`, read
only; `build_id` left out (no table has a timestamp column), md5 over the rows' text, ordered by it
(`projcmp.log`). EQUAL in all 7, in row count and md5:

| table | rows | md5 |
| --- | --- | --- |
| `cluster_reach` | 10,417 | `036bf2ec6b41fc954759b4e097784441` |
| `entity_item_counts` | 112,329 | `96030eadbbd31dd328a539f33abd4fb2` |
| `entity_type_counts` | 117,309 | `1a4eae970a3f3ff29bafcc8838aad082` |
| `entity_weeks` | 149,923 | `c86755b7c2fd3d4fe36763c8a655f927` |
| `person_rankings` | 2,832 | `1a77bc8ffe8ca615cc1654f3d992659d` |
| `topic_relations` | 349,759 | `bf376eef34f2cf158cddfb023aa77520` |
| `topic_speakers` | 66,110 | `9d49dc51478cd20ef52b37ca132a91c5` |

Bar 2: PASS for the apply (only `insights` in the three columns, and the receipts, run and ledger rows and the
revision, differ). Bar 6: PASS (§6).

Not covered by the second measure:

- The retired build 24 of `rhx_clone_rebuild4`, and the 2 projections builds dropped from `g87` (their ids are not
  recorded; whether either equalled build 25 is not measured).
- The projection after the apply is stale against the bumped `corpus_revision` (the apply publishes no build); whether
  anything reads it stale is not measured.
- The `stats` column of `projection_builds`.
- Prod; the enrichment, the search index and the served API after the second apply.
- `g87` ends with 0087 undone but with 1 projections build (31) in place of 2.

Operator accepted: 2026-12-24 bar 4's projection rebuild by the generic row undo (the 8 projection tables
differ in builds and ids; the content equals the published build).

Operator accepted: 2026-12-24 the first measure's 732-against-734 miss (§4 said 734 items go stale; 732 do,
the two drop-only items never change fingerprint).

Operator accepted: 2026-12-24 on prod, the enrichers re-run through the normal enrich command, which takes every
stale item (on `g87`, 1,249: the 734 and the items stale before 0087), not a one-off script limited to the 734.

## 8. Verdict

Two fresh reviewers (sonnet), 2026-12-24.

The first, on §7's first measure: **NO-GO**. Bar 2's "every other table" and bar 6 were not
measured, and the must-not-move hash left 7 columns out. The second measure (§6, §7) answers all three.

The second, on both measures and the three `Operator accepted:` lines (review budget 10 minutes and
60k tokens; it used about 45k): **GO**. Per bar: 1 PASS, the salience splits read after the apply and
not inside the dry run; 2 PASS, compared across measures rather than in the apply's transaction (the
in-transaction check is `verify_rows`); 3 PASS; 4 FAIL-ACCEPTED; 5 PASS; 6 PASS, a weak red (module
absent) offset by the two killed mutants. Its open findings, for §10:

- Medium: the prod runbook. Done below.
- Low to medium: the projections census (which projection reads `insights`). The apply publishes no
  build and changes no projection table (`cmp2.log`); after it the published build is stale against
  the bumped `corpus_revision` until the next build.
- Low: the enricher code that ran on `g87` is not pinned (Common moved during the measure).

Gate report: re-run at the registration commit 62853987b on `g87` (rolled back, 4.2 s):
`computed_class: full`, 3,130 rows of `insights`, `dirty: false`, `code_digest`
`d71117332081171e68d045275ba1cb5141330aa62bf49ac35daf0cdff4c36fb9`, which equals
`outcome_hook.migration_digest(UnquotedInsightsNotSurfaceableMigration())` on this tree. The first
gate report (at 7ebd326a2) carried another digest, because the code 0087 imports moved on the branch
since then, so it was not used. The report is beside this record as
`0087_unquoted_insights_not_surfaceable.gate.json`.

Verdict: GO

**Outcome (2026-12-24):** the gate on `g87` (a copy of `rhx_clone_rebuild4`) at the registration commit 62853987b (clean tree), rolled back: `rows_changed` 3130, `code_digest` `d71117332081…`. `src/podcast_scraper/upgrade/outcomes/0087_unquoted_insights_not_surfaceable.json`, outcome 480e1caa6012ef73e233797df0f1e872a25dd797822c6797c1194d49c68fcaba.

**Outcome (2026-12-24, after the build_wait revert):** the revert changes modules in 0087's code digest closure (perf_cache, server.app, server.routes.search, server.build_wait), so the outcome was rebuilt. The gate on `rhx_clone_rebuild4` at 32deba206 (clean tree), rolled back, 7.4 s: `computed_class: full`, `rows_changed` 3130, `code_digest` `4ccecc6a0fc1…`. Outcome ebeb5add20e0e256ac1b0a69035356c3d494b5fafe8d379f7c557e6eade856a6. It replaces outcome 480e1caa.

**Outcome (2026-12-24, after registering 0085): the registry is in the digest closure.** Registering 0085 moved 0087's code digest, so the outcome was rebuilt (Public, on Database's yes). The gate on `rhx_clone_rebuild4` at b8c523629 (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `code_digest` `bee2c990c112…`. Outcome 179c00b51e610f0bc4496083c4e41c57c8645d86dbe2a5a0fd9c13a1dbb8733a. It replaces outcome ebeb5add.

**Outcome (2026-12-24, after Ingestion's index-memory cuts): search modules are in the digest closure.** The cuts (7d37f240d, b3929aa35) change `search.news_index`, `search.two_tier_indexer` and `search.two_tier_rows`, so the outcome was rebuilt. The gate on `rhx_clone_rebuild4` at b3929aa35 (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `code_digest` `6b4507aa1ce0…`. Outcome 0b5480bf692da75cd1f91d2c5b89237578fd264c34fd85985c3129e8126c0487. It replaces outcome 179c00b5. It still records the clone without 0085 applied; prod's outcome comes from `g87b`.

**Outcome (2026-12-24, plan keys hashed):** the plan's episode GUIDs are now their sha256 (operator, 2026-12-24; `outcome_hook.plan_key`, commit 548cbca9b), so the outcome was rebuilt. The gate on `rhx_clone_rebuild4` at 548cbca9b (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `code_digest` `a91c19c4112d…`. Against the report it replaces, `rows_changed`, `rows_changed_by_table` and all 4 `apply_counts` are equal, and the 734 plan rows are equal with each `meta` the sha256 of the old one (§5b bars 1 to 5 met); only `code`, `code_digest`, `measured_at`, `plan` and `plan_sha256` differ. Outcome bf6a4bfd0abb2feb143aec3ec8552af97d7c2fb34614a26a8b43b761596dfa37. It replaces outcome 0b5480bf.

**Outcome (2026-12-25, the outcome prod applies: 0085 applied first).** Prod applies 0085 before 0087 (registry order), and the hook requires prod's applied set to equal the outcome's, so the outcome is now measured on `g87b`, a copy of `rhx_clone_rebuild4` with 0085 applied (run 96, ok, 16,625 receipts). The gate at 2c04ae660 (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `code_digest` `a91c19c4112d…`, `applied_before` 20 (ending `0085_asr_loops_cut`), snapshot `prod-pg-20261218T203156Z-2661f7e219c6` (the earlier 0087 reports recorded the clone's name there). Against the report it replaces: the same 734 items and every count equal; 30 items differ in `inputs_sha256` only, all 30 among 0085's 134 items (0085 rewrites their `content_items` rows). Outcome 5d036555344d6bd82a6d8685a024462761132029fd9c0c1cd85a1f7272b06241. It replaces outcome bf6a4bfd.

**Outcome (2026-12-25, after the keyed reads and 1.12/1.13):** Public's keyed KG reads (A1), the segment window filter, cached_feeds, and Ingestion's 1.12 and 1.13 change modules in the digest closure. The gate on `g87b` (0085 applied) at 68de33e29 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome e58a7a8bb3126d431981deff0761e2f95c1520bd48cfb32c15b4e198f38facbe. It replaces outcome 5d036555.

**Outcome (2026-12-25, after item 82, Q13 and WP1-3):** item 82's Clip text (schemas.py), Q13's kg.schema.json and Config.ner_model, and WP1-3's ContentType declaration (ADR-190) change modules in the digest closure. The gate on `g87b` (0085 applied) at a7bd849fb (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 1c15f62efaed4f0afe39cc3cfb867fbfb10f46821006dec56c7fd6b5274249a5. It replaces outcome e58a7a8b.

**Outcome (2026-12-25, after #195 (A15) and A13):** #195's counted stage reserves (the provider base, the retired character budgets) and A13's refusal of a conflicting mode and model change modules in the digest closure. The gate on `g87b` (0085 applied) at 5f298ea01 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 421395b65b961dc14ee95ab8554ba4f28bf0bb034929578428887bc95df2843c. It replaces outcome 1c15f62e.

**Outcome (2026-12-25, after build_wait's restore):** build_wait's restore (perf_cache's Flight and yielding, the build-wait middleware in app.py) change modules in the digest closure. The gate on `g87b` (0085 applied) at 9a2002792 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome f038411c1ad2b81e509d8cf61402865a9cb1b393dead7823dde5d0d112a320e4. It replaces outcome 421395b6.

**Outcome (2026-12-25, after A4's upload timing):** A4's per-copy timing changes utils/storage_backend.py, a module in the digest closure. The gate on `g87b` (0085 applied) at c6a8a25fb (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome e1e875b58be5e181d3ee4d7e9df4cd93dc151dd303d4b2b14fd16f732e83ac97. It replaces outcome f038411c.

**Outcome (2026-12-26, after 0088, the src comments and A9 WP6a):** 0088's registration, Ingestion's src comments (886508964) and A9 WP6a's index seam (a81e2de37) change modules in the digest closure. The gate on `g87b` (0085 applied) at c3e497d72 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `f80199306c85…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome ae8d3559fbeaf124ab486f2311d8609066e78068e9dadaa845248e7e3991ec10. It replaces outcome e1e875b5.

**Outcome (2026-12-26, after the docstrings):** four missing docstrings (7e7ccdd06; make docstrings was red at 1f4c7a71d) change modules in the digest closure. The gate on `g87b` (0085 applied) at 7e7ccdd06 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `f9aac8d0bd52…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 1cb51c895b2ecba7f48eef5c3deed314e674fac2c5d1cdf71c8f29c0cea3200d. It replaces outcome ae8d3559.

**Outcome (2026-12-26, after A33):** A33's sync path for a written type (44f564ce3, db/corpus_writer.py) changes a module in the digest closure. The gate on `g87b` (0085 applied) at 44f564ce3 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `3bb069e54893…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 583094854ed2ed25cf802276c3784ffe36c564a655f93e588e8150b0a537ffec. It replaces outcome 1cb51c89.

**Outcome (2026-12-26, after A9 WP6b):** A9 WP6b (9d38764c6, 189e2da50: the written index and corpus_0041_written_kinds) changes modules in the digest closure. The gate on `g87b` (0085 applied) at 189e2da50 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `45b78055bcc7…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 37d334bb2b636b5a9a0d547f22bb0c2d6fd62170025a5e16ad782c8282894786. It replaces outcome 58309485.

**Outcome (2026-12-26, after A9 WP6c and A34):** A9 WP6c (03ccbfe58, the written search) and A34 (830a0807f, the sign-in link's app_state) change modules in the digest closure. The gate on `g87b` (0085 applied) at 830a0807f (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `48da38758115…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome d6a97fa19af998c0834d868c3bae55962e44cb496363db9b3f43f4d767f0d0ef. It replaces outcome 37d334bb.

**Outcome (2026-12-26, after the warm timeout fix, PX-2.10 and item 73):** 40c9d1ce4 (the GI map reads two columns), 643738c2b (topic_perspective_takes in FETCHes) and 2fe5a175d (item 73, the board summarizer's reads in FETCHes) change modules in the digest closure. The gate on `g87b` (0085 applied) at 2fe5a175d (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `0a2776a4c311…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 5446318ffe09e5245457a8b2dbdc3ba14ef46c7a150881fc5ab6936dbe40b139. It replaces outcome d6a97fa1.

**Outcome (2026-12-26, after PX-1.1's kg_nodes_from_rows):** e3b6bd116 (kg_nodes_from_rows, an item's KG nodes of some kinds, sharing kg_artifacts_from_rows' node statement) changes a module in the digest closure. The gate on `g87b` (0085 applied) at e3b6bd116 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `5fca8c9ec03d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 96d25e4ef8fcca0fe4b5a5aef6c69ddec9c0e44c2114329ab3778ef1786bb29e. It replaces outcome 5446318f.

**Outcome (2026-12-26, after row 1's cheaper KG index build):** 5ef057bb1 (the KG index build reads the news nodes and bylines alone, and caches its pure checks) changes modules in the digest closure; 62548e0ad adds its cache to the cache contract, test only. The gate on `g87b` (0085 applied) at 62548e0ad (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `c8280464248c…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 010d522dc2980c4952d4dd61dae3704e5bc1837363002f5e841b96c3b225c1ac. It replaces outcome 96d25e4e.

**Outcome (2026-12-26, after A6, the date_unverified flag):** c5e243886 (A6: an insight whose year its shown quotes contradict is served with date_unverified) changes modules in the digest closure. The gate on `g87b` (0085 applied) at 2bf7c2db4 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `481de056a809…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome f372c40459a89e957784ba627daa4e003bfcd966714e9e9fcd1fc7cdc155f89e. It replaces outcome 010d522d.

**Outcome (2026-12-26, at A7's landing, with A19 and A23's KG nodes fix):** A7 (54b724f90, 7be94419a: corpus_0042 and m0089), A19 (b05d6bc0e: new runs write no summary.short_summary) and A23's eb8b41acf (the news items' KG nodes read in FETCHes) change modules in the digest closure. The gate on `g87b` (0085 applied) at eb8b41acf (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `2068a7eb0602…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 7256c0dffe6d6dfdb01fc878cbd429c0a73eb09b88a19dea783769a55c18f5b4. It replaces outcome f372c404.

**Outcome (2026-12-27, at batch 4's landing, with 0091-0095):** 4e4f38eee (`index --reindex-items`, search/two_tier_rows.py and search/cli_handlers.py) and 0091-0095's registrations change modules in the digest closure. The gate on `g87b` (0085 applied) at a58452017 (clean tree), rolled back: `rows_changed` 3130, `applied_before` 20, `code_digest` `1c598573bb03…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ, and `clone` lost its password mask: the gate connects through Infra's pgpass file. Outcome 6f0786a2b9f8b67db06e6aae578fb3fe74fbfdb6d2f8424c1ac6a28cc2e41b30. It replaces outcome 7256c0df.

**Outcome (2026-12-27, after 0093's added-edge KG node fix):** 89de924fb (0093 writes an added edge's KG node before the edge; measured at 13c3839ba) changes a module in the digest closure that every migration shares. The gate on `g87b` (0085 applied) at 13c3839ba (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `gating_moves` {}, `code_digest` `d47dc7f0cc0a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome de135ab8e6121f529511300e987e859ed9d7f776102ba3030aafd2fd18bf45ce. It replaces outcome 6f0786a2.

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate on `g87b` (0085 applied) at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome ff0828afffae929635dd9a7a41c50f9a59ead5fc0979f25b51f185873df6d307. It replaces outcome de135ab8.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate on `g87b` (0085 applied) at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome fc8480de64f4bfd05dd22bfb7c5a5f940d61c624e0b96b7d987ba0747f2558f8. It replaces outcome ff0828af.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `content_types.py`, `upgrade/registry.py`). The gate on `g87b` (0085 applied) at c04764011 (clean tree), rolled back: `computed_class: full`, `rows_changed` 3130, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 30b0e0fa254ec59fa2582de3f66889677c366b6ca5b085951a417e58a99f8f0d. It replaces outcome fc8480de.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

0087 is registered. It is applied on prod at a release, as 0084 was (release b87eef2, migration
run 65), on the operator's go given in the acting session's chat.

1. Before the deploy, the prod session counts prod's rows with §2's baseline query, read-only. If they
   differ from §2, the prod session writes down the prod numbers before the apply and compares the
   apply's counts against them, not against the clone's.
2. The apply runs as `migrator`. Its counts and verify go into §11, against
   step 1's numbers.
3. After the apply: the normal `enrich` command, as accepted, over every stale item. Nothing measured
   what this run moves on prod: 0087 moves no enricher value (§7), but on `g87` the same command also
   refreshed items stale before 0087 (56 values in each of the two insight enrichers). A corpus-scope
   run also published `temporal_velocity` at Common's newer version (§7 side findings). §11 records
   that run's outputs as a separate change, not as 0087's.
4. Connections: the migrator role allows 2 connections on rhx. Prod's limit is not checked; the prod
   session reads it before step 3.
5. The projections rebuild at the release's next build; §11 notes the build id.

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Prod's rows: counted by the prod session when it is back, before the apply.
- Rows written between Common's writer fix and its deploy are new-writer rows and are not counted
  here.
