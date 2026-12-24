---
id: 0075_insight_voice_flags
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 20, database's queue, 2026-12-12)
touches:
  - src/podcast_scraper/upgrade/migrations/m0075_insight_voice_flags.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0075: every served insight's voice flags are what the writer stamps from its quotes (rebuild of withdrawn 0060)

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class. Every
section is filled before the step after it starts.

Number and version: id `0075_insight_voice_flags`, `to_version` 2.8.25 (database, 2026-12-12:
"ingestion's quotes rebuild (0059's) is now 0074, 2.8.24, and your insight-flags rebuild (0060's)
is now 0075, 2.8.25, and its final measurement runs after 0074 on the clone"). Batch 3 item 20,
option (a). The work files are in [0075_insight_voice_flags/](0075_insight_voice_flags/).

## 1. Intake

- **What 0060 was.** Common's 0060 (`docs/wip/changes/0060_insight_voice_flags.md` on
  batch-3/common, withdrawn 2026-12-10, never applied on prod): every served insight's speaker and
  voice flags are what the GI writer stamps from its quotes. Its §1, restated: `speaker_voice_type`
  is the voice type under the first grounded quote (`gi/pipeline.py` `_voice_flags_for_insight`,
  :1367, through `_voice_type_for_char_range`); `surfaceable: False` when that type is in
  `VOICE_TYPE_NOT_SURFACEABLE` (commercial, unknown, unidentified; :892, :1165); `routing_tag` and
  `salience` follow `surfaceable` and `tier` (`_apply_route_and_tag`, :2220); an insight with no
  grounded quote has no voice type.
- **Order.** 0059 (now ingestion's 0074) removes and trims quotes and leaves the insights' fields
  read from them as they were; 0059 §1 rule 3: "0060 owns the voice flags". 0073 (2.8.23) changes
  segment types and, through 0072's per-voice writer, the flags of insights first quoted on its 7
  listed voices. So 0075 measures after 0073 and 0074 on a clone.
- **On rows** there is no insight `speaker` column: who said an insight is `insight_attribution`,
  derived from the quotes' `speaker_id` (`db/corpus_attribution.py`), not from the flags. 0060's
  `speaker` half has no rows counterpart; to confirm in §3 that no reader takes an insight's
  speaker from the flags.

## 2. Outcome and baseline

Wanted: on every served podcast insight, `speaker_voice_type`, `surfaceable`, `routing_tag` and
`salience` are what the writer stamps from its first supporting quote's segment.

First census, on m0068_measure before 0073 and 0074 (`census.sql`, `census_m0068.out`, 4 s;
not the baseline, which is the clone after 0074): 171,691 served insights, 133,904 untyped.
Disagreeing with the rule:

| Stored to the writer's | Insights | `surfaceable` differs |
| --- | ---: | ---: |
| untyped to `unknown` (quoted) | 516 | 516 |
| untyped to `unidentified` | 120 | 120 |
| `commercial` to none (quoted, a named voice) | 38 | 38 |
| `commercial` to none (no quote) | 53 | 53 |
| `commercial` to `unidentified` / `unknown` | 9 / 6 | 0 |
| `unknown` to `unidentified` | 6 | 0 |
| `commercial` / `unknown` / untyped to `cameo` | 4 / 1 / 1 | 4 / 1 / 0 |

0060's own baseline (harness-20261128 with 0056-0059, files) had untyped to `unknown` 516,
untyped to `unidentified` 121, `commercial` to none 91.

By ingest day (`ingested_at`, the pipeline's day; `created_at` is 2026-12-08 for every episode
the cut-over imported), from 2026-12-01: 1 disagreeing insight on 12-05 and 1 on 12-06; 0 of
2,171 insights (47 episodes) on 12-10 and 0 of 780 (16 episodes) on 12-11. No live cause shows
after the cut-over: 0075 repairs older rows. 63 episodes is a small sample; the reading is "none
seen", not a proof that the writer cannot produce one.

## 3. Diagnosis

- **Readers of the flags on rows** (grep of `src/podcast_scraper` for `speaker_voice_type` and
  `surfaceable`, migrations and schema left out):
  - `db/intents.py:1485` `_attribute`: an insight GI routed `connect` (stored `surfaceable` false)
    is unattributed on the served episode;
  - `db/intents.py:1460` `_fallback_ok`: an unattributed insight is shown as the fallback only when
    its type is not `commercial` and its tier is at least `TIER_USEFUL`;
  - `enrichment/enrichers/_loaders.py:195`: the enrichers read only insights whose `surfaceable`
    is not false;
  - `db/artifacts_from_rows.py:354-359` and `grounded_insights_view.py:37`: the GI artifact
    restated from rows carries both fields.
  So a wrong flag changes what a listener is shown and what the enrichers read. `insight_attribution`
  (`db/corpus_attribution.py`) reads neither flag: it derives from the quotes' `speaker_id`. 0060's
  `speaker` half has no column on rows, so 0075 writes the flags only.
- **The rule on rows**, as the writer stamps it (0060 §1): the first supporting quote by `ord`, then
  evidence id (the order `db.graph.first_speakers` uses); its adfree segment's `voice_type` when the
  segment's label is a name is that type as stored (the writer reads it), else the segment's type,
  `unknown` when untyped; `surfaceable` false for commercial, unknown, unidentified, else NULL (a
  named or shown voice, as 0072 writes it); `routing_tag` and `salience` from 0072's `route_and_tag`
  (Common `_apply_route_and_tag`); no quote, no type (the writer's; 0075 under the operator's C1
  leaves a no-quote insight as stored, §5).
- **Causes** (0060 §1, unchanged on rows): m0038 set an insight's type and surfaceability from its
  first quote at the time, and later label and type changes (m0012, m0016, m0025; 0057's classes)
  moved the segments without the insights; m0048 ungrounded the ad-only insights and left a
  `commercial` type on 53 of them with no quote now. None after the cut-over (§2's by-day count).
- **After 0073** (applied on the chain clone): the rule's segment pass types untyped voice-id labels
  `unknown`, which the writer's reading already gave them, so it moves no insight by itself; 0073's
  per-voice writer moves 30 (23 hidden, Dalrymple's 7 shown). 0074 (quotes) then changes first
  quotes; the baseline is the clone after 0074.

## 4. Prediction

Dated: 2026-12-12T01:25

Baseline: the chain clone `c0073_dry` (m0068_measure, prod's 2026-12-11 dump) with 0072, 0073
and ingestion's 0074 applied (`migration_runs`: 0074 apply ok 2026-12-12 00:57:48). The census
after 0074 (`census_chain0074.out`): 824 insights disagree with the rule, 798 of them in
`surfaceable`; 0074's 105 newly ungrounded insights add the no-quote `unknown` 42 and
`unidentified` 1 and the quoted `unknown`/`unidentified` to none rows.

Prediction under the writer's rule, superseded by the C1 amendment below (`predict.sql` before C1,
kept as `predict_writer_rule.sql`,
SQL independent of the migration's code; `predict_chain0074_writer_rule.out`;
`max_parallel_workers_per_gather=0`, which ingestion's 0074 run needed against the container's
64 MB `/dev/shm`):

| What | Predicted |
| --- | ---: |
| served podcast insights read | 171,691 |
| insights changed | 825 |
| `speaker_voice_type` changed | 824 |
| `surfaceable` changed | 798 |
| hidden (NULL to false) / shown again (false to NULL) | 649 / 149 |
| `routing_tag` changed (surface to connect / connect to surface) | 798 (649 / 149) |
| `salience` changed | 799 |
| of those, with no flag change (stale before, m0068_measure's 1 as well) | 1 |
| items | 150 |

No served insight has a NULL tier, and none has `surfaceable` true (38,005 false, 133,686 NULL),
so the comparison of NULL with true does not arise. A first run of `predict.sql` counted 47,671
salience changes with no flag change: its CASE took `real` from the stored column, so the
recomputed value was a float compared with a rounded numeric. Rounding both sides fixed it, and the
same run on m0068_measure (47,185 before the fix) now agrees with `routing.sql`'s 1.

Acceptance rows: the dry run's counts equal the table above (`insights_changed` 825,
`type_changed` 824, `surfaceable_changed` 798, items 150) and its verify passes; after the
apply the census finds no disagreement and a second apply is refused ("applied already", the
framework's guard); undo restores every receipt and the census returns to
`census_chain0074.out`.

**Amended under C1** (Dated: 2026-12-12T02:40; the operator's ruling in §5): an insight with no
quote keeps its stored flags, so `predict.sql` leaves type, `surfaceable`, routing and salience as
stored for it (the writer's-rule run is kept as `predict_chain0074_writer_rule.out`). The new
prediction (`predict_chain0074.out`): 171,691 read; 728 changed; type 728; `surfaceable` 702 (649
hidden, 53 shown again, every one quoted); routing 702 (649 surface to connect, 53 connect to
surface); salience 702; items 116. Acceptance rows as above with these numbers, except that the
census after the apply keeps the 96 no-quote rows (3 classes), which C1 leaves by design.
Salience changes with no flag change: 0 (the 1 before C1 was a no-quote insight).

A quoted insight whose first quote has no segment row would split the two sides (`predict.sql`
types it `unknown`, the migration gives none): `quoted_no_segment.sql` counts 0 of 168,521
quoted served insights on the chain clone (`quoted_no_segment_chain0074.out`). A fresh reader of
the C1 revision (2026-12-12) found this and the stale text fixed here; its verdict was ACCEPT WITH
CONDITIONS, each closed in this revision.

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

Dated: 2026-12-12T01:25

A fresh reviewer (sonnet, read-only, 2026-12-12) on §1-§4 and the work files: **ACCEPT WITH
CONDITIONS**. Its findings, each checked here:

1. **The rule is the writer's.** Common `gi/pipeline.py` `_voice_type_for_char_range` (:897-924)
   gives the segment's `voice_type`, else `unknown` for a raw label (`is_raw_speaker_label`:
   `speaker_NN`, `unknown_guest_N`), else none; `_voice_flags_for_insight` (:1369-1388) gives no
   type without a quote, and the stamp (:1163-1168) sets `surfaceable` false only for a type in
   `VOICE_TYPE_NOT_SURFACEABLE`, leaving it unset otherwise. `predict.sql` restates "raw label" as
   "label NULL or equal to `voice_id`"; `rule_check.sql` compares both restatements over every
   served insight's first-quote segment on the chain clone (`rule_check_chain0074.out`): 168,521
   segments, 129,734 untyped, 0 with a NULL label, 38,787 labelled their voice id (all typed), and
   **0 where the two differ**. The migration uses the writer's own test (`is_raw_speaker_label`).
2. **The 149 shown again are 96 with no quote and 53 with one.** The 96 (`effects_chain0074.out`):
   53 items, none grounded, all tier 2 or 3, stored `commercial`, `unknown` or `unidentified`;
   the writer leaves an insight with no quote shown (`surfaceable` unset), so the rule shows them.
   Serving still hides them (`graph.insight_shown`: grounded and quoted), but the enrichers read
   insights whose `surfaceable` is not false (`enrichment/enrichers/_loaders.py:195`), so they
   would newly read these 96. This is withdrawn 0060's condition 1 again (its 54 of 106).
3. **Episodes** (`effects_chain0074.out`; "shown" is grounded and quoted, "attributed" is routing
   alone): 4 items lose every shown `surface`-routed insight and headline the fallback instead
   (`intents.mark_surfaced`: unattributed, not commercial, tier 2 or more): 1e51656a-7e3c-11f0-…
   "How Agentic AI is Transforming The Startup Landscape" (7 to 0, fallback 7),
   a17b5dc0-ec22-11f0-… "NVIDIA's Jensen Huang on Reasoning Models" (2 to 0, fallback 41),
   a8d8d4d4-3143-11f0-… "AI is Making Enterprise Search Relevant" (6 to 0, fallback 6), and
   urn:bbc:podcast:m002wt1v "The Welsh Marches" (4 to 0, fallback 9). None gains its first. Of the
   649 hidden, 19 are still headlined by the fallback.
4. **No `speaker` on rows:** 0060's speaker half and its condition 6 (the speaker display and the
   ingest invariant) are out of scope (§3).

**Conditions before apply** (the build and the dry run proceed):

- **C1, the operator:** accept the 96 no-quote insights shown again (read by the enrichers, not by
  a listener), or rule that an insight with no quote keeps `surfaceable` false, a rule change
  that needs a new prediction. Recorded as a line `Operator accepted: <date> ...`.
- **C2, the operator:** accept the 649 hidden and the 4 episodes above that headline the fallback
  instead.

Operator accepted: 2026-12-12, in the session (asked directly, not relayed). C1: keep the no-quote
insights hidden (the rule change: an insight with no quote keeps its stored flags; re-predicted in
§4 and re-measured in §7). C2: accept.

Not covered here: search-index rows (`search_chunks` carry no flag), ranks (0075 writes none),
the GI artifact restated from rows (`artifacts_from_rows.py:354-359`, which follows the columns).

### Acceptance of the `registry.py` revision

Dated: 2026-12-19T17:10Z

One fresh reader (sonnet reviewer, `Review budget: 8 minutes`) read this revision and 0068's,
0070's, 0071's, 0072's and 0073's in one pass: "RECORD 0075: accept". It confirmed the stored
outcome's digest `2caccc7b` and the closure claim (the parent package's `__init__.py:30`, a
`TYPE_CHECKING` import that `outcome_hook._imports` counts). Its note: line 281 ("registration
after 0074 at the lock") is earlier history; line 229 was already updated.

## 6. Build

- `src/podcast_scraper/upgrade/migrations/m0075_insight_voice_flags.py`: `flags` (the writer's rule:
  the segment's type, else `unknown` for `is_raw_speaker_label`, else none; `surfaceable` false
  for commercial, unknown, unidentified), `target` (nothing for an insight with no quote, C1; else
  the flags plus `route_and_tag`'s routing and salience for an insight with a tier), `differs` (salience to 4 places: the column is
  REAL); `InsightVoiceFlagsMigration.apply_rows` restamps each served podcast insight that differs,
  one receipt per row; `verify_rows` re-reads every served insight and fails on any that differs.
  Registered in `registry.py` after 0073 at the lock (rehearsal/batch-3-lock 188ca3b00; this line
  said "not registered yet" until 2026-12-19).
- Tests first: `tests/unit/podcast_scraper/upgrade/test_m0075_insight_voice_flags.py` (7: the rule
  per segment shape, no quote left as stored, routing and salience, the 4-place comparison) and
  `tests/integration/upgrade/test_m0075_insight_voice_flags.py` (3: each class takes the writer's
  flags, a no-quote insight and an already-right one are left; after the apply the rule holds and a second apply is
  refused; a dry run writes nothing and undo restores every insight row exactly).
- **Dry run** on the chain clone (`dry_run_0075.py`, rolled back, `dry_run_0075.out`, 9.0 s):
  status ok, 825 receipts, 150 items, `insights_read` 171,691, `insights_changed` 825,
  `type_changed` 824, `surfaceable_changed` 798, verify ok ("every served insight's flags follow
  its first quote"). Every predicted integer of §4 that the migration counts is equal. That run
  was before C1; the C1 build is measured in §7.

## 7. Measure

On `c0075_meas`, a TEMPLATE copy of the chain clone (0072, 0073 and 0074 applied; never prod),
dropped after (`measure_0075.sh`, `run_0075.py`, `measure_0075.out`, EXIT 0, 2026-12-12), the C1
build (the writer's-rule build measured the same way before C1: 825, 824, 798, 150, census after 0
rows, undo 825 of 825):

| Acceptance row | Measured |
| --- | --- |
| census before | the 14 classes of `census_chain0074.out`, row for row |
| apply | status ok, 728 receipts, 116 items, `insights_changed` 728, `type_changed` 728, `surfaceable_changed` 702, verify ok, 8.1 s |
| census after the apply | 3 rows: the 96 no-quote insights (53 commercial, 42 unknown, 1 unidentified), left by C1; no quoted insight disagrees |
| a second apply | refused: "0075_insight_voice_flags is applied already" |
| undo | status ok, 728 restored, 0 kept, 116 items, 0.3 s |
| census after the undo | identical to the census before (`diff` empty) |

Not measured: a prod dump newer than 2026-12-11 (the lock's measurement re-runs the chain on the
fresh dump).

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068 and 0070-0074 applied in registry order (0074 is Common's).

- The gate report, `0075_insight_voice_flags.gate.json`, was measured 12:25:58Z at
  `rehearsal/batch-3-lock` a4859fc8c on a clean tree, in a transaction rolled back on rhx itself.
  - `rows_changed` 728, all `insights`; `insights_changed` 728, `type_changed` 728,
    `surfaceable_changed` 702, `insights_read` 177,084; verify ok, "every served insight's flags
    follow its first quote".
  - `applied_before`: 0055, 0063, 0066, 0068, 0070, 0071, 0072, 0073, 0074.
- Equal to the chain clone's apply above and to run sheet §3.7 (728 receipts; 702 surfaceable).
  The gate's plan has 116 entries (items); it does not report the 649 / 53 split of the 702, and
  the 96-row census after the apply was not re-run on rhx.
- `insights_read` is 177,084 against §4's 171,691 (+5,393): rhx is prod's 2026-12-18 dump, the
  prediction ran on 2026-12-11's. The changed counts are identical: none of the week's new
  insights differs from the rule. Why (the writer setting the same flags) is inferred from §3,
  not checked on rhx.

## 8. Verdict

Built and measured under the operator's C1 and C2: every predicted integer matched, verify passed,
and undo was exact. Ready for step 7 at the lock: registration (`registry.py`) after 0074, and the
measurement on the fresh dump with the chain applied first.

A fresh reader (sonnet reviewer, launched by Public, 2 minutes, 71k tokens, 2026-12-19) read
this record, the gate report of §7, the work files, the migration, the registry, run sheet §3.7
and §4, and the method's step 8.

- Its findings:
  - every gate count equals §4, §7's clone apply and §3.7, but `insights_read` (+5,393, not
    explained in §7 then);
  - `applied_before` equals the sorted registry with Common's 0066 and 0074;
  - `10 passed` on the module's 7 unit and 3 integration tests;
  - undo and a second apply are tested and were run on the clone, not on rhx;
  - no test drove `verify_rows` to False;
  - §8 had no `Verdict:` line, and §6 still said "not registered yet".

Verdict: GO WITH CONDITIONS

- **C1** A `Verdict:` line here and §6's registration sentence fixed (met: this commit).
- **C2** §7 says why `insights_read` is 177,084 (met: a newer dump, identical changed counts).
- **C3** A test for a failing verify (met:
  `test_verify_fails_and_names_the_insights_whose_flags_differ`; `11 passed, 1 warning in 1.53s`
  with the test DB). It was not shown failing against a mutant: the change gate refuses an edit
  of the measured module, so the mutant was not made.
- **C4** The checks log for the committed tree: changed-file gates (`make gates-changed`) and the
  module's tests, quoted in the commit; the whole-repo `make ci-fast` is not run on this machine
  (the X3 rule: changed-file gates only) and is left to CI.

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0074 applied, 0074 from Common 24c327ba) from the lock at dfc029f00 (clean tree),
23:42:33Z, rolled back: class `full`, `rows_changed` 728, `plan_sha256` `19623a10…` and verify,
every key equal to §7's report but the code, digest, time, clone and snapshot; `code_digest`
`ac154a04…`. `upgrade/outcomes/0075_insight_voice_flags.json`, outcome
d346183af8bb66c8de3447063604fedc94da5f5d271b54cede81cbe48a62ca05. It replaces outcome c53f9b60.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0075_insight_voice_flags` on the gate report of §7. `upgrade/outcomes/0075_insight_voice_flags.json`,
outcome c53f9b605ece9ed31bfa6c8ebecf67a67e10c91866d430c03c5eb913aa2d1fcf. It is rebuilt at the lock from the gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at ca31ad242 (clean trees), 2026-12-20T15:57:08Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 728, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0075_insight_voice_flags.json`, outcome f559508803f0430d07a445c4bc9eddcbac8116811062cd9c8b8cb14bb0361c27. It replaces outcome d346183a.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at b0a4dae7d (clean trees), 2026-12-21T09:52:25Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 728, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0075_insight_voice_flags.json`, outcome 1c318b5f3ba178fb6431fec32d81c1c6e73e3c4000d45f82bb6e0dfe0058b087. It replaces outcome f5595088.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 4b1b4be63 (clean trees), 2026-12-21T15:31:03Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 728, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0075_insight_voice_flags.json`, outcome e472063cd2d5804e1d42dc31f1b6b44ba0a60cd4225ded61b14986677d8883be. It replaces outcome 1c318b5f.

## 10. Before apply / deploy

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 08:59:19Z to 09:00:07Z, release b87eef2, migration run 32 ok, verify ok, 728 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: e472063cd2d5804e1d42dc31f1b6b44ba0a60cd4225ded61b14986677d8883be
Module sha256: 2656bee226000cba4651f0efcfbd8dbb7df0c60bee6b779e86758686d6937264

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

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `src/podcast_scraper/upgrade/outcomes/0075_insight_voice_flags.json`: sha256 `550487850c9a0ae897d61990a58880a0ab8144b6fdea8a79caffb5b1a3b19f48`.
