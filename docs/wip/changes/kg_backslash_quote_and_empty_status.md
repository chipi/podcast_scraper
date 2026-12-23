---
id: kg_backslash_quote_and_empty_status
class: full
status: open
issue: batch 4 backlog item 41
touches:
  - src/podcast_scraper/kg/llm_extract.py
  - src/podcast_scraper/workflow/metadata_generation.py
  - src/podcast_scraper/workflow/processing_manifest.py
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
  column). I found no reader that branches on its values in this repository or the installed
  extensions (`git grep`, this repository at 813901e9c).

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

1. In `parse_kg_graph_response`, when the parse that decides failure raised `Invalid \escape`, it
   rewrites every `\'` that sits inside a JSON string to `'`, then parses once more.
   - The deciding parse is the brace-block retry when that runs, so a fenced or prose-prefixed
     reply whose first error is "Expecting value" is covered.
   - The scan is string-aware: an escaped backslash `\\` followed by `'` is left alone, and `\'`
     outside a string is left alone.
   - Nothing else is rewritten (`\d`, `\_` and other invalid escapes stay).
   - A WARNING names the count. If the re-parse still fails, its error is logged and the count is
     not reported.

   The count reaches the outcome as `escapes_repaired` through an internal helper that returns
   `(parsed, repaired)`; `parse_kg_reply` always sets the key, 0 when nothing was repaired. Only
   `salvaged` is read downstream (`kg/pipeline.py:455`) and the show event carries provider and
   finish_reason, so `escapes_repaired` is not persisted: the WARNING line is the only durable
   count.
2. `KnowledgeGraphMetadata` gains `extraction_failed: bool = False`, built by a new helper
   `_kg_metadata_from_payload(payload, kg_path=, output_dir=)` called at
   `metadata_generation.py:5070` from `kg.io.is_failed_extraction(kg_payload)`. That is true for
   both `provider:extraction_failed` and `no_extractor` (`kg/io.py:13`). When it is true:
   - the KG stage block gets `status: "empty"`, set on the dict that `stage_block(ran=True, …)`
     returns. `stage_block` has a `status` only through `error_class`, which means "failed".
   - The flag `kg_extraction_failed` is added, and joins `QUALITY_FLAGS`
     (`processing_manifest.py:77`).

   When it is false, `update_stage` gets `drop_flags=("kg_extraction_failed",)`, as
   `episode_processor.py:4218` does for its flag, so a good re-run clears a stale flag. The
   kept-graph path (`kg_payload = _kg_kept`) has `extraction_failed` False and so no "empty".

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
  or 2, and it is unknown which. The next runs' WARNING lines count it; `escapes_repaired` lives
  only in the in-call outcome.
- A reply cut at its budget (finish_reason "length") that holds a `\'` before the cut is salvaged
  after the change, where today the salvage's re-parse fails on the escape
  (`kg/llm_extract.py:906-916`). This moves the #193d path for that shape only. How many: unknown,
  because no logged reply has that shape.
- The one retry after an unusable reply (`providers/openai/openai_provider.py`, `_attempt` and the
  `parsed is None` branch, about `:1849-1857`) is skipped when the first reply is repaired, which
  saves one LLM call. On the 2 rehearsal events: 0 saved, because the repairable reply was the
  retry each time.
- The disk-derived issue `ISSUE_KG_FAILED` (`workflow/show_metadata.py:119`, `:151`) falls with the
  events, by the number recovered.
- The `no_extractor` case (a misconfiguration; no prod run has it) also gets "empty" and the flag.
- From the first run after deploy, the KG status of every episode whose extraction produced
  nothing is "empty", not "ok". On the rehearsal corpus that is 2 minus the number recovered: 0,
  1 or 2 rows (corrected 2026-12-22 after Eval's note 2; the first draft said 2).
- `kg_extraction_failed` events fall by the number recovered, because a recovered reply emits no
  event: the 2 rehearsal events become 0, 1 or 2. Every reply that still fails emits its event as
  today (corrected after Eval's note 1; the first draft listed the events as must-not-move).

Must not move:

- GI, summary and the other stage blocks;
- KGs that parse today;
- the event of every reply that still fails;
- the #193d salvage path for "length" replies with no `\'`;
- `show_metadata`'s issues for kept graphs;
- `parse_kg_reply`'s output on every reply that parses today (byte-identical).

Not covered:

- **Stored KGs are not touched.** Existing empty KGs keep their "ok" status rows. Correcting them
  is the operator's call under the stored-evidence rules, and this record does not propose it.
- **Kept graphs are not covered.** A re-run that keeps the previous graph
  (`previous_artifact_to_keep`) is not marked "empty", because a graph is there.

## 5. Acceptance

Read 2026-12-22 by a fresh agent (sonnet reviewer, `Review budget: minutes 5, tokens ~30k`):
"ACCEPTANCE: rows to add". Its rows are added to §4 above:

- the "length" plus `\'` move;
- the `escapes_repaired` plumbing and what persists;
- the events and `ISSUE_KG_FAILED` falling;
- the flag vocabulary and drop path;
- `no_extractor`;
- how "empty" is set;
- the retry call.

Eval's two notes (27673a2d2) are the same as two of these.

Its test gaps go into §6's tests before any source change:

- a reply holding both a legitimate `\\'` and a bad `\'`, and one holding `\\\'`;
- a bad `\'` inside a string next to one outside a string;
- `\d` and `\_` unrepaired;
- a fenced reply and a prose-prefixed reply;
- a repair that still fails (no count, error logged);
- a "length" reply holding `\'`;
- a failed run, then a good run, leaving no flag and no "empty";
- the kept-graph path;
- `no_extractor`.

Spot checks for step 8, from the same read:

- a real `build_artifact` on a failed reply: the manifest status, the flag and the
  `processing_stages` row all agree;
- `parse_kg_reply` byte-identical on a sample of replies that parse today;
- a `git grep` for status readers in this repository, the installed extensions and the dashboard
  before "empty" ships;
- the 2 rehearsal events replayed, recovered 0, 1 or 2 reported.

## 6. Build

Tests first: `tests/unit/podcast_scraper/kg/test_kg_reply_invalid_escape.py` (written
2026-12-22). First draft at 813901e9c: "4 failed, 5 passed". After the §5 rows: "15 failed,
7 passed". The 15 red: the repair cases, the always-present `escapes_repaired`, the "length"
salvage, the "empty" status, the field, the flag vocabulary and the builder. The 7 green are guards
that hold today and must still hold: the logged shape fails `json.loads`, `\'` outside a string
and `\d`/`\_` stay unparsed, an unquoted value stays unparsed, an extracted KG has no status, and a
good re-run leaves no flag. That last one becomes meaningful only once "empty" exists. No source
change until Eval registers.

Source, written after Eval's registration stood (c91afabeb), 2026-12-22:

- `kg/llm_extract.py`:
  - `_decode_kg_reply` parses the reply, then its trailing `{...}` block. It logs the deciding error
    as before (`kg: reply is not valid JSON`). Only when that error is `Invalid \escape` does
    `_read_backslash_quotes` read each `\'` inside a string as `'`, keeping every other escape pair
    as written, and parse once more.
  - `_parse_kg_graph` returns the graph and that count. `parse_kg_graph_response` keeps its
    signature.
  - `parse_kg_reply` runs the repair on the whole reply and on the #193d closed text. It sets
    `outcome["escapes_repaired"]` on every call.
- `workflow/metadata_generation.py`: `KnowledgeGraphMetadata.extraction_failed` (excluded from
  the stored metadata), set by `_kg_metadata_from_payload` from `kg.io.is_failed_extraction`. When
  it is true, the KG stage block gets status "empty" and the `kg_extraction_failed` flag. Otherwise
  the flag is dropped.
- `workflow/processing_manifest.py`: `kg_extraction_failed` joins `QUALITY_FLAGS`.

The WARNING text it ships, which K2, K3 and K9 match (logger `podcast_scraper.kg.llm_extract`).
Since batch 4 item 6.2 (operator's go, 2026-12-23) the repair reads every backslash inside a
string that starts no JSON escape, not only `\'`: `\'` reads as `'`, any other (`\d`, `\_`, TLA+'s
`\in`, `/\`) stays a backslash. It uses the reader every reply parser shares
(`utils/json_parsing.read_stray_backslashes`). Prod lost a summary to TLA+'s `\in` on 2026-12-23,
and KG replies have the same exposure. The lines are now:

- repaired: `kg: reply held <n> backslash(es) inside strings that start no JSON escape; read them
  as text and parsed it`, on one line
- repair failed: `kg: reply is still not valid JSON after the escape repair (<n> backslash(es) read
  as text): <json error> (pos=<n>)`, on one line

Until 2026-12-23 they read `kg: reply held <n> invalid \' escape(s) inside strings; read them as '
and parsed it` and `... after the escape repair (<n> \' read as '): ...`; a measure over logs from
before the change matches those. Neither line is written when json stopped on another error first,
or when no such backslash sits inside a string. The count in the second line counts only
backslashes inside strings. Eval's K2, K3 and K9 matchers (§7a) are registered against the old
text, so they need Eval to re-register them against these lines; `\d`/`\_` now parse.

Tests:

- At c91afabeb's source, `test_kg_reply_invalid_escape.py` gives "16 failed, 7 passed". After the
  mutants below, two tests were changed or added, so the counts differ from the 15/7 above. The
  outside-string test now also pins the failure line's count (red today). The new test is a reply
  json stops on before its `\'`, with no repair line (a guard, green today).
- With the source: "23 passed".
- All nine files that name a changed symbol: `test_metadata_corpus_sync.py`, seven kg unit files and
  `test_processing_manifest.py`. Result: "225 passed" (2026-12-22).
- `test_kg_reply_cut.py`'s four exact-outcome asserts gain `"escapes_repaired": 0`, as §4 said.

Mutants (`replay-proven-fix` `mutate.py`, `--precheck py_compile`, over
`test_kg_reply_invalid_escape.py` and `test_kg_reply_cut.py`). Each file was restored with a
matching sha256, and each mutant was killed by the test named:

| Mutant | Killed by |
| --- | --- |
| M1 `\d` repaired too | `test_other_invalid_escapes_are_not_repaired[\d]` |
| M2 the count never rises | the 7 repair tests |
| M3 not string-aware | `test_a_backslash_quote_outside_a_string_is_left_alone` |
| M4 the other escape pairs lose their backslash | the two escaped-backslash tests |
| M5 the outcome count is always 0 | `test_the_outcome_says_the_escape_was_repaired` |
| M6 the salvage branch skips the repair | `test_a_reply_cut_at_its_budget_with_a_bad_escape_is_salvaged` |
| M7 the status stays "ok" | `test_a_kg_with_nothing_extracted_is_empty_not_ok` |
| M8 the flag is never dropped | `test_a_good_rerun_clears_the_flag_and_the_empty_status` |
| M9 `extraction_failed` always false | `test_the_metadata_is_built_from_the_payload[*-True]` |
| M10 the repair runs on any error | `test_a_reply_failing_before_its_bad_escape_is_not_repaired` |

M3 and M10 first survived. Neither changes what is parsed: a `\'` outside a string is invalid JSON
either way, and an earlier error survives the repair. Each changes only the WARNING lines K2 and K3
count: M3 the failure line's count, M10 a false failure line. The two test changes above kill them.

Not covered:

- No real reply. Every reply is synthetic in the logged shape, and the two rehearsal replies were
  not replayed (that needs the model).
- No run through the pipeline. The status and flag are tested on the manifest builder and the
  metadata builder, not on a pipeline run.
- Stored metadata is not checked beyond the `exclude=True` field: no read of a stored
  `kg` block after this change.

## 7. Measure

### 7a. Eval registration (measure, bars, evidence check) - 2026-12-22

Written by the eval role before §5 is read. No model call, no DGX, no prod read was used. §1-§4
are untouched; the two notes below flag what in §4 does not hold together.

**What "register" means here.** Neither `docs/guides/CORPUS_CHANGE_RECORDS.md` nor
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
| K2 | `Invalid \escape` warnings with no repair WARNING (the §4 count line) after them in the same call, per run, from the job logs | 0 where the reply holds a `\'`; any other cause is out of scope and stays failed |
| K3 | Episodes with a repair WARNING vs `kg_extraction_failed` episodes, per run, from the job logs and show events | each repaired episode has no `kg_extraction_failed` event and a non-empty KG (topics + entities > 0) |
| K4 | Stage status "empty" rows vs extractions that `kg.io.is_failed_extraction` marks failed, in the same run | equal, 1:1 by episode id; failed = `kg_extraction_failed` events plus `no_extractor` payloads (the latter emit no event); a kept-graph re-run is excluded on both sides |
| K5 | Status "ok" with 0 Topic and 0 Entity nodes | 0 from the first run after deploy |
| K6 | Unquoted-value replies (`Expecting value`) | still fail, still retried; count is reported, no bar |
| K7 | GI, summary and other stage blocks, and KGs that parse today (node and edge counts) | unchanged on a same-input re-run; a re-run needs the DGX, so it is not asked here: K1 stands in |
| K8 | Quality flag `kg_extraction_failed` vs "empty" rows | same episode set in the run; an episode whose later run extracts a graph has no flag (unit test of the `drop_flags` path, zero calls) |
| K9 | "length" replies (finish_reason length) salvaged by #193d | with no `\'`: byte-identical salvage on the existing #193d fixtures (hard, zero calls); with a `\'` before the cut: now salvaged, count reported per run from the repair WARNING plus finish_reason, no bar |
| K10 | The one retry after an unusable reply | retries per run reported; fewer only by first replies repaired; no bar (0 saved on the 2 rehearsal events) |

`escapes_repaired` is not persisted (§4), so K2 and K3 read the repair WARNING line, which is the
only durable count; the measure must match the exact WARNING text §6 ships, so §6 records it.

Bars K1, K4, K5, K8 and K9's no-`\'` half are hard. K2 and K3 are met when the set is empty of `\'` cases, so a run that
meets no `\'` reply proves nothing: it is reported "not exercised", not passed. The rate of `\'`
replies is 2 of 2 final-failed replies with a recorded shape, in one run on one feed, so the
expected count per run is small and unknown.

**Re-registered 2026-12-23 (eval), before any measure, on batch 4 item 6.2** (f10db2140, the
operator's go). The repair now reads every backslash inside a string that starts no JSON escape,
through the shared `read_stray_backslashes`, not only `\'`. So the WARNING lines §6 ships changed,
and the population the bars name widens from `\'` to any such backslash. The matchers, on logger
`podcast_scraper.kg.llm_extract`, read from batch-4/public `kg/llm_extract.py`:

- repair line: `kg: reply held (\d+) backslash\(es\) inside strings that start no JSON escape; read
  them as text and parsed it`
- repair-failed line: `kg: reply is still not valid JSON after the escape repair \((\d+)
  backslash\(es\) read as text\): (.+) \(pos=(\d+)\)`
- the deciding error, unchanged: `kg: reply is not valid JSON: Invalid \\escape`

The bars read:

- **K2:** `Invalid \escape` warnings followed by neither the repair line nor the repair-failed line
  in the same call: 0. Repair-failed lines are counted and listed with their error; any cause other
  than the backslash is out of scope and stays failed.
- **K3:** each episode with a repair line has no `kg_extraction_failed` event and a non-empty KG
  (topics + entities > 0).
- **K9:** the half with no stray backslash stays byte-identical on the #193d fixtures (hard, zero
  calls). With a stray backslash before the cut, the reply is now salvaged; the count comes from
  the repair line plus `finish_reason` length, reported per run, no bar.
- **K1 gains a hard row:** replies that held `\d`, `\_`, `\in` or `/\` inside a string, which
  failed at 813901e9c, now parse with the backslash kept as text. Zero-call check:
  `test_other_invalid_escapes_are_read_as_text` (`\d`, `\_`, `\in`, `/\`, `\A`, `\user`); at
  989fd3c8a the file gives "29 passed".

A run's logs from before f10db2140 carry the old lines (§6), and the measure matches those as the
same events. The "not exercised" rule stands for a run with no such reply.

_TODO: results after build._

## 8. Verdict

_TODO_
