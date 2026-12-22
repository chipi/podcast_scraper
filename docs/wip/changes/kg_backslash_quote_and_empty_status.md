---
id: kg_backslash_quote_and_empty_status
class: full
status: open
issue: batch 4 backlog item 41
touches:
  - src/podcast_scraper/kg/llm_extract.py
  - src/podcast_scraper/workflow/metadata_generation.py
---

# kg_backslash_quote_and_empty_status: a KG reply with a `\'` escape is read, and an empty KG says "empty"

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

This is a pipeline change for new runs. It writes no stored rows or files, and it has no migration.

## 1. Intake

- Backlog item 41 (batch 4 list, rehearsal 2026-12-20, rehearsal item 8201): a complete but
  malformed KG reply (finish_reason "stop", an invalid `\'` escape) fails `json.loads` twice. The
  stage then ends "ok" with no Topic or Entity nodes. The same path exists at d4033b373, so the
  defect predates batch 3.
- #193d (d43f15bd0, `parse_kg_reply`, `salvage_kg_reply` at `kg/llm_extract.py:838`) salvages
  only replies cut at their budget (finish_reason "length"). Its docstring says a complete but
  malformed reply "is not salvaged (the caller's own path, as before)".
- `parse_kg_graph_response` (`kg/llm_extract.py:721`) tries `json.loads` on the fence-stripped
  reply, then on the last `{...}` block. Each failure logs `_warn_kg_reply_not_json`, which shows
  120 characters each side of the break (`_KG_DECODE_CONTEXT_CHARS`, `:698`).
- An empty result becomes `model_version = "provider:extraction_failed"` (`kg/pipeline.py:489`)
  and a `kg_extraction_failed` show event (`:480-486`). `kg.io.is_failed_extraction` recognises it.
- The KG stage block (`workflow/metadata_generation.py:4265-4286`, in
  `_write_downstream_manifest_blocks`) is `stage_block(ran=True, ...)` with no status. So
  `operations_rows.record_stage` (`db/operations_rows.py:312`) stores status "ok". The GI block
  already flags its own empty case (`gi_all_gated`, `:4242`).
- `processing_stages.status` is free text: there is no check constraint (corpus_0020 added the
  column). I found no reader that branches on its values in Public or Common (`git grep`, at
  813901e9c and Common 634839034).

## 2. Outcome and baseline

The outcome is KG replies parsed that are lost today, and stage status that tells an empty KG
from a real one.

Baseline, rehearsal corpus (`/work/infra/rhx`, read-only):

- The rehearsal job logs (6 files under `corpus/.viewer/jobs`) hold 4 `kg: reply is not valid
  JSON` warnings, all on 2026-12-20 in run 6286a913, on one feed:
  - 2 are `Invalid \escape` (21:46:53, 21:52:42). The break is at `'Com\'è?'` inside a description
    string.
  - 2 are `Expecting value` (21:46:21, 21:52:22). Both are a description value written without its
    opening quote, once as `: A historic…` and once as `: \"A famous…`.
- `kg_extraction_failed` show events under `corpus/feeds/**/show_events/*.jsonl`: 13 in 12 files.
  - Only the 2 of 2026-12-20 record `finish_reason`, and both say "stop" (the field was added in
    batch 3).
  - Their times match the two `Invalid \escape` warnings, so each episode's final reply is the
    `\'` one. The earlier `Expecting value` reply 32 s and 20 s before it is the first attempt.
  - The other 11 (2026-10-03 to 2026-12-14) carry no reply shape. What failed in them is unknown.

## 3. Diagnosis by loss

- **`\'` inside a string (2 of 2 final replies with a recorded shape).** JSON has no `\'` escape.
  Reading it as `'` is what the model meant: the text around it is a quoted phrase in single
  quotes.
- **A value without its opening quote (2 first attempts).** Repairing that means inventing where a
  string starts. It is not repaired here; the retry is the existing answer.
- Not knowable from the logs: whether the two final replies have a second flaw after the
  240-character window. The full replies are not stored.

## 4. Prediction

Dated: 2026-12-22T00:09Z

Change:

1. In `parse_kg_graph_response`, after both `json.loads` attempts fail with `Invalid \escape`, it
   rewrites every `\'` that sits inside a JSON string (string-aware scan, so an escaped backslash
   `\\` followed by `'` is left alone) to `'`, then parses once more. Nothing else is rewritten. The
   count goes to the outcome as `escapes_repaired`, and a WARNING names it.
2. `KnowledgeGraphMetadata` gains `extraction_failed: bool = False`, set from
   `kg.io.is_failed_extraction(kg_payload)`. When it is true, the KG stage block gets
   `status: "empty"` and the episode gets the quality flag `kg_extraction_failed`.

Predicted on the fixtures (`tests/unit/podcast_scraper/kg/test_kg_reply_invalid_escape.py`, 9
tests; 4 red at 813901e9c for the right reasons, 5 green guards):

- a reply in the logged `\'` shape parses: 4 topics and 2 entities, the phrase read as `'Com'è?'`,
  `escapes_repaired` 1;
- a valid reply holding `\\'` is byte-identical and `escapes_repaired` stays 0;
- `\'` outside a string and an unquoted value still give None;
- an extracted KG's block has no `status`; a failed one has "empty" and the flag.

Predicted in production:

- Every reply that parses today parses to the same result, because the repair runs only after
  both existing parses fail.
- A reply that fails for any reason other than `\'` still fails.
- Of the 2 rehearsal events, each recovers if its final reply has no other flaw. That is 0, 1
  or 2, and it is unknown which; the next runs' WARNING lines and the `escapes_repaired` outcome
  count it.
- From the first run after deploy, the KG status of every episode whose extraction produced
  nothing is "empty", not "ok". On the rehearsal corpus that would have been 2 rows.

Must not move:

- GI, summary and the other stage blocks;
- KGs that parse today;
- `kg_extraction_failed` events;
- the #193d salvage path for "length" replies.

Not covered:

- **Stored KGs are not touched.** Existing empty KGs keep their "ok" status rows. Correcting them
  is the operator's call under the stored-evidence rules, and this record does not propose it.
- **Kept graphs are not covered.** A re-run that keeps the previous graph
  (`previous_artifact_to_keep`) is not marked "empty", because a graph is there.

## 5. Acceptance

_TODO_

## 6. Build

Tests first: `tests/unit/podcast_scraper/kg/test_kg_reply_invalid_escape.py` (written
2026-12-22, red at 813901e9c: 4 failed, 5 passed). No source change until §5.

_TODO_

## 7. Measure

### 7a. Eval registration (measure, bars, evidence check) - 2026-12-22

Written by the eval role before §5 is read. No model call, no DGX, no prod read was used. §1-§4
are untouched; the two notes below flag what in §4 does not hold together.

**What "register" means here.** Neither `docs/wip/changes/README.md` nor
`docs/guides/CORPUS_CHANGE_METHOD.md` defines a registration step or an eval role. The method
gives step 4 (prediction, integers) to the builder and step 5 to a fresh agent. So eval
registers what the method leaves open for a pipeline-only change: the measure, the bars, and
the evidence check. The prediction in §4 stays ingestion's.

**Evidence check (read-only, `/work/infra/rhx/corpus`).**

- `.viewer/jobs/*.log`: 6 files, 4 lines `kg: reply is not valid JSON`, all in run 6286a913, the
  rehearsal feed, source id 106, 2026-12-20: 21:46:21 and 21:52:22 `Expecting value`; 21:46:53
  and 21:52:42 `Invalid \escape`. Matches §2. I read the error kind and the time only, not the
  reply excerpts.
- `feeds/**/show_events/*.jsonl`: 13 `kg_extraction_failed` lines in 12 files. Matches §2. Only the
  two with `ts` 2026-12-20T21:46:53 and T21:52:42 carry `finish_reason`, both "stop"; their `ts`
  equal the two `Invalid \escape` warnings to the second. Matches §2.
- Tests at 1fa263ce4 (this branch), `pytest tests/unit/podcast_scraper/kg/test_kg_reply_invalid_escape.py`:
  `4 failed, 5 passed`. The 4 red are the four named in §4's change list (the repair, the
  outcome, the "empty" block, the metadata field). Matches §4.
- Not checked: the full replies (not stored, per §3), what failed in the 11 older events, and
  `d4033b373` (§1 says the path predates batch 3).

**Notes on §4 (not edits).**

- Note 1, a contradiction: "Must not move" lists `kg_extraction_failed` events, while the
  prediction says each of the 2 rehearsal events recovers if its reply has no other flaw. A
  recovered reply emits no event. The bar below reads the events by cause, not as a fixed count.
- Note 2: "that would have been 2 rows" ("empty" status) holds only if neither of the 2 recovers.
  Recovered, it is 0, 1 or 2 fewer. The two predictions are one population: events = recovered
  failures removed, "empty" rows = events remaining.

**Measure and bars.** All on the first prod run after deploy, and every later run, from stored
evidence (job logs, show events, stage rows); the denominator is the episodes that ran the KG
stage in that run, taken at measure time.

| # | Measure | Bar |
| --- | --- | --- |
| K1 | Parse identity: old vs new `parse_kg_graph_response` over replies that parse at 813901e9c | 0 differences. Zero-call check: the existing parse fixtures plus a differential test over `json.dumps` of generated payloads (nested, with `\\`, `"`, `'`, unicode), to be added at §6. I found no stored raw KG replies in `data/runs` (one KG run directory read: `run.json` and `scores/` only), so a stored-reply replay is not available |
| K2 | `Invalid \escape` warnings with no `escapes_repaired` after them, per run | 0 where the reply holds a `\'`; any other cause is out of scope and stays failed |
| K3 | `escapes_repaired` > 0 episodes vs `kg_extraction_failed` episodes, per run | each repaired episode has no `kg_extraction_failed` event and a non-empty KG (topics + entities > 0) |
| K4 | Stage status "empty" rows vs `kg_extraction_failed` events in the same run | equal, 1:1 by episode id; a kept-graph re-run is excluded on both sides |
| K5 | Status "ok" with 0 Topic and 0 Entity nodes | 0 from the first run after deploy |
| K6 | Unquoted-value replies (`Expecting value`) | still fail, still retried; count is reported, no bar |
| K7 | GI, summary and other stage blocks, and KGs that parse today (node and edge counts) | unchanged on a same-input re-run; a re-run needs the DGX, so it is not asked here: K1 stands in |

Bars K1, K4 and K5 are hard. K2 and K3 are met when the set is empty of `\'` cases, so a run that
meets no `\'` reply proves nothing: it is reported "not exercised", not passed. The rate of `\'`
replies is 2 of 2 final-failed replies with a recorded shape, in one run on one feed, so the
expected count per run is small and unknown.

_TODO: results after build._

## 8. Verdict

_TODO_
