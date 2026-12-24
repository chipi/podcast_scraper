---
id: 0087_unquoted_insights_not_surfaceable
class: full
status: open
issue: batch 4 items 26 and 25, audit C10 gap 2
touches:
  - src/podcast_scraper/upgrade/migrations/m0087_unquoted_insights_not_surfaceable.py
---

# 0087 — a stored insight with no supporting quote is not surfaceable, as the writer now writes it

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is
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

## 5. Acceptance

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

### Not covered by these bars

- Prod's rows: counted by the prod session before the apply.
- Which enrichers' values move for the 734 items: measured in §7, not barred, as §4 says.
- Rows written after Common's writer fix is deployed: new-writer rows, not counted.

## 6. Build

_TODO_

## 7. Measure

_TODO_

## 8. Verdict

_TODO_

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Prod's rows: counted by the prod session when it is back, before the apply.
- Rows written between Common's writer fix and its deploy are new-writer rows and are not counted
  here.
