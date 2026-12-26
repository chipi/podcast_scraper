---
id: 0095_grounding_confidence_from_support
class: full
status: open
issue: batch 4, after A7 (0089)
touches:
  - src/podcast_scraper/upgrade/migrations/m0095_grounding_confidence_from_support.py
---

# 0095: each insight's grounding_confidence is the best score of the support rows it has now

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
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

_TODO_

## 5. Acceptance

_TODO_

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

_TODO_
