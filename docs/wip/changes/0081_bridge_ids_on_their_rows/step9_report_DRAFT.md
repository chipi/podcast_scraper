# 0081 step 9 report: DRAFT for the operator

**Status: draft, written 2026-12-16 by Public at database's request. It is not the operator's
review.** Step 9 is the operator's read, at the batch 3 lock. Nothing below ran on prod: every
number is from the clone `c_mv_81` (prod's 2026-12-11 dump with 0068 and 0070 to 0080 applied).
Step 10 (prod's own read-only plan, diffed against the clone's) has not run.

Record: [0081_bridge_ids_on_their_rows.md](../0081_bridge_ids_on_their_rows.md). Template:
CORPUS_CHANGE_METHOD.md §5.

## Before you read the table: three gaps

1. **No gating scoreboard number was measured.** The gate says "no row scoreboard registered:
   gated on the plan only". §5 rejects a row with no measured value, so the S-rows below do not
   pass the template as written. Your call: accept plan-only gating for this change, or require
   a row scoreboard first.
   - **Why plan-only gating is sound here** (database, 2026-12-16): both items are served = 0,
     and every scoreboard number reads the served corpus. So no served scoreboard number can move
     from these two rows. The identity build reads served > 0 bridges only, and its input digest
     was measured equal.
   - **What keeps that true on prod:** step 10 checks on the 12-15 dump (or the lock's dump) that
     items 2559 and 2565 are still served = 0 (step 8's condition 3). If either is served there,
     the reasoning above fails and the apply stops.
2. **§8 is now filled** (2026-12-16), from the two readers' reports, which are kept verbatim beside
   the record (`review_step8.txt`, `review_rev1_step5.txt`). Step 8 (original build): ACCEPT
   WITH CONDITIONS. Its condition 1 is met by Revision 1. Conditions 2 to 4 are step-10 and
   lock-time checks, not yet run. Revision 1: ACCEPT WITH CONDITIONS, all four met. Database's
   closing check on 716e73736 (black OK, `EXPECTED` present) was re-run by Public on 2026-12-16
   and holds.
3. **`make ci-fast` was not run as one target.** Its targets are mapped to the green CI run on
   716e73736 (record §8: "Python application" run 49673034303, every job success, 2 skipped).
   0081's code and tests are unchanged since then. The two targets with no CI job on this branch
   (`check-doc-structure`, `llms-txt-check`) were run on 6de4306e8, both EXIT=0. Not run anywhere:
   e2e in ci-fast's `fast` mode (CI's `test-e2e` runs `multi_episode`, a superset by marker).

## The table

```text
OUTCOME (snapshot: prod 2026-12-11 dump, clone c_mv_81)    before → after   predicted   pass?
OWN json_entity_ids failures (db check-corpus)             2 → 0            2 → 0       yes
OWN bridge sidecars / entries rewritten                    — → 2 / 2        2 / 2       yes
OWN entries refused, collisions                            — → 0, 0         0, 0        yes
OWN receipts (item_sidecars, content_items)                0 → 2, 2         2, 2        yes
OWN other check-corpus checks (34 run)                     natural_id_refs 363 → 363, no new failure
                                                                            the same    yes
OWN identity build's bridge input digest                   d9206d1b…fd665 → the same
                                                                            unchanged   yes
OWN counts: entities 141,708; item_entities 155,859; insight_mentions 1,747,650; identity builds 3,
    changes 47,047; entity_identifiers 0; item_nodes 153,962; embeddings 769,937
                                                           equal before and after
                                                                            unchanged   yes
OWN a second apply                                         refused ("applied already")
                                                                            writes 0    yes
S1n named but hidden                    not measured (no row scoreboard)   unchanged   not shown
S1  hidden by our defect                not measured                       unchanged   not shown
S1c consistency (must be 0)             not measured                       unchanged   not shown
S12 quotes off their text               not measured                       unchanged   not shown
S7  gold (insights)                     not measured                       no effect   not shown
S6  gold regressions                    not measured                       no effect   not shown
S2  all hidden, by type                 not measured                       unchanged   not shown
S3  principal unidentified              not measured                       unchanged   not shown
S9  unattributed talk share             not measured                       unchanged   not shown
S10a / S10b zero-visible-insight episodes  not measured                    unchanged   not shown
S11 non-person names on shown insights  not measured                       unchanged   not shown
S4  named quotes share                  not measured                       unchanged   not shown
S5  episodes with no named voice        prod /metrics only, not read       unchanged   not shown
S8  undecidable                         not measured                       unchanged   not shown
```

What changes, in one line each:

- Item 2559: the entry `topic:k-rt-sorunu` becomes `topic:kurt-sorunu`, with the old id moved into
  its aliases. Position 23 in `identities`.
- Item 2565: the entry `topic:merasimi-rifat-te` becomes `topic:merasimi-tesrifat`, with the old id
  moved into its aliases. Position 24.
- `fuzzy_merges[0].gi_id` keeps the old id in both bodies (database's ruling, 2026-12-15).
- The two items' `updated_at` is stamped through the rows layer, with a receipt.
- Both items are served = 0.

## Mechanics

**POPULATION:** reached 2 bridge sidecars of 6,871; not reached 6,869, every entry of which names a
row (`orphan_ids5.sql`). Clone vs prod plan diff: **not run**. That is step 10, with spot check (g):
infra's drill named the second id `topic:k-rt-s`, the clone has `topic:k-rt-sorunu`, and a
different id or a third row stops the apply.

**COMMANDS:**

- `db check-corpus` (and `--only json_entity_ids`): the before and after sets, `measure_0081.out`.
- `orphan_ids5.sql`, `orphan_ids7.sql`, `orphan_ids8.sql`: read-only transactions beside the
  record.
- Gate: `rows.gate_report`. Class full; plan 2 entries; `plan_sha256` c1c4cc52…5506;
  `code_digest` c7d122ef… (Revision 1).
- Measure driver and script: in Public's session scratchpad (`~/.cache/ptg/m/0081/`), not in the
  repo. ADR-170's guard refuses Common's path in a public file.

**UNDO:** `undo_migration` restored 4 of 4 receipts. The sidecars, the two items' rows
(`updated_at` included), the other items' stamps, `entities`, the orphan count and the bridge
digest all equal the before-state. The migration reads `undone`; apply again gives the same
after-state as the first apply. Undo refuses when a rewritten body changed after the apply
(test).

**DERIVED SURFACES:**

- Identity build: reads served bridges only; digest measured equal.
- Enrichers: served items only (record §3).
- Studio viewer: rows mode answers 404 for a served = 0 bridge (`rows_artifacts.artifact`).
- Search index, views, projections: no reader of bridge sidecars found (grep, not exhaustive). No
  refresh step.

**PATHS EXERCISED:**

- Apply: 2 entries taken.
- Refusal, as a negative control on the clone: 2 refused (a label mismatch, and not its own
  canonical). Nothing was written.
- Second apply refused; undo; reapply.
- Tests: 22 in `tests/integration/upgrade/test_m0081_bridge_ids_on_their_rows.py`. They cover eight
  refusal conditions, the list check, verify's independence, the constants and the `gi_id` rewrite.
  The `gi_id` test's red is shown against a mutant only (`mutant_gi_id.out`): verify already
  refused that change.

**READ:** no voice, name, role or insight changes, so there are no per-voice excerpts. Step 5's
reader: ACCEPT WITH CONDITIONS, nine conditions, each folded in (§5). Revision 1's reader: ACCEPT
WITH CONDITIONS (2026-12-15T23:15:16Z), its four conditions met. Step 8's reader (2026-12-15T23:07Z):
ACCEPT WITH CONDITIONS. It found every row of §7 equal to §4, and red-first weak. Its condition 1
is met by Revision 1; conditions 2 to 4 are step-10 and lock-time checks (record §8,
`review_step8.txt`).

## NOT COVERED / NOT VERIFIED

- **Prod:** nothing ran on prod. Step 10's read-only plan and its diff against the clone's are the
  next prod step, on your go in prod's chat.
- **The 12-15 dump's ids:** infra's drill gave `topic:k-rt-s`. Not read; spot check (g) at step 10.
  If prod's dump holds that id, verify's constants fail and the apply stops.
- **Gating numbers:** none measured (gap 1). "Unchanged" rests on the population being
  served = 0.
- **`verify_all`:** not run. 0078 to 0081 are not registered, so the registry's verify does not
  reach them. Registration is planned for the lock (run sheet §2: 0081 at `to_version` 2.8.31).
- **ci-fast:** mapped to CI, not run as one target; `fast`-mode e2e not run (gap 3). Step 8's conditions 2 to 4 are not yet run: they belong to step 10
  and the lock.
- **Common:** step 7 ran 0080 on Common `review/fixes` (d8bcc0e) and 0081 on `batch-3/common`
  117c662. The lock runs on whatever Common it pins.
- **File mode:** whether either item's bridge file exists on a disk a file-mode reader walks is
  not checked. The files keep the old ids by design (record §3). In file mode the Studio route reads
  the file with no served filter.
- **`cil_parity.py:817-920`** (Common) calls the bridge id helpers. Its source of bridges is not
  traced.
- **Search index and views:** "no reader" is from a grep that is not exhaustive.
- **Load and machine:** one clone on one machine. The measure set
  `max_parallel_workers_per_gather=0`, which changes plans, not results.

## CORRECTIONS SENT

- The first prediction (2026-12-15T22:08Z: 2 receipts, no `content_items` row) is superseded by
  22:18Z (4 receipts).
- §4's "Stamp" line ("calls `stamp_item`") is superseded by Revision 1: the stamp is written
  through `ctx.rows`, with a receipt. Database's decision, recorded in §5.
- Step 7's `code_digest` 64de5eef… is superseded by c7d122ef… (Revision 1). `plan_sha256` is
  unchanged.
