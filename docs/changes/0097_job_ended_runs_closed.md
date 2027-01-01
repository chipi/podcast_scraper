---
id: 0097_job_ended_runs_closed
class: full
status: open
issue: none (batch 5 row 27)
touches:
  - src/podcast_scraper/upgrade/migrations/m0097_job_ended_runs_closed.py
  - tests/integration/upgrade/test_m0097_job_ended_runs_closed.py
  - src/podcast_scraper/upgrade/registry.py
  - tests/unit/upgrade/test_batch3_registry_order.py
  - docs/guides/CORPUS_UPGRADE.md
---

# 0097: a pipeline run left running after its job ended is closed

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Bars: none registered. 0097 writes run records only, so no scoreboard or content number can move.

The record was written light first (2026-12-30, at 18a35c93c) and moved to full on the migrations
owner's review the same day. That is why §4 is dated after the code (see its MISSED line).

## 1. Intake

- **The ask:** batch 5 row 27. On g95, run 9587 (natural id `25a4988b-3473-45e7-b9e9-65507c0d18ee:pod…`,
  created 2026-12-10 06:47:22Z) is a nightly whose job was cancelled with exit 130 at 06:53:18Z. Its
  `ingestion_runs` row is still `running`, with `finished_at` and `summary` NULL.
- **What changed in code since:** the job registry closes a terminal job's running runs when the job
  ends (05adb018e, 9abf028cc) and again between one and two wall clocks after it (4b882c3c7, G1). Both
  go through `mark_job_runs_stale` (`db/ingestion_runs.py:160`), which writes `stale` for every
  terminal job status. A run older than those changes stays open; this migration closes it.
- **Rows:** `corpus.ingestion_runs` (`status`, `finished_at`), pipeline runs only (`job_kind` NULL).
  It reads `corpus.jobs` (`natural_id`, `status`, `finished_at`) and writes nothing there.
- **Who reads the rows:**
  - `corpus-status` (`operations_rows.source_run_status`, `db/operations_rows.py:651`) shows each
    source's newest run and its status;
  - the run summaries (`intents.ingestion_run_summaries`, `db/intents.py:4514`, served by
    `routes/corpus_metrics.py:231`) list runs with a summary only;
  - `operations_rows.py:120-135` looks a run up by its id and ignores the status;
  - `mark_job_runs_stale` and `fail_running_run` (`db/ingestion_runs.py:126`), the pipeline's own
    close of a failed run, write only a row that is still `running`.
- **Reading list:**
  - RFC-141 §7, which describes job attempts beside pipeline runs in one table (`job_kind`);
  - the commits above;
  - `server/pipeline_job_registry.py` (`_apply`, the `_overdue` window).

## 2. Outcome and baseline

The outcome: no pipeline run stays `running` after the one job that claims it has ended, terminal,
before the cut-off. Each such run reads as the registry would have left it: `status` `stale`, and
`finished_at` the job's own end.

Baseline, read-only as `corpus_ro` inside `BEGIN READ ONLY … ROLLBACK`, 2026-12-30. The query: each
`running` pipeline run, left-joined to every job that claims it as `mark_job_runs_stale` matches
(the run's natural id is the job's id, or begins `<job id>:`), counted by claimant.

| Count | g95 (`corpus_0042`) | rhx_clone_rebuild4 (`corpus_0039`, no `job_kind`) |
| --- | ---: | ---: |
| running pipeline runs | 1 | 1 |
| with no claiming job | 0 | 0 |
| one claimant, terminal and ended before the cut-off | 1 (9587) | 1 (9587) |
| one claimant, any other job | 0 | 0 |
| several claimants, one or more old terminal | 0 | 0 |
| several claimants, none old terminal | 0 | 0 |

g95 is the clone 0095 was measured on. It has 0085 and 0087 to 0094 applied, not 0095 or 0096
(read 2027-01-01 from `corpus.corpus_migrations`; corrected from "0087 to 0095", which was
false). So it is not the state 0097 meets in prod's order: that is `pub0096`, g95 with 0095
and 0096 applied (0096's §7), where the gate ran (§7). 0097 reads and writes only
`ingestion_runs` and `jobs`, which 0095 and 0096 do not write, and the gate on `pub0096`
closed the same 1 run. 9587 is not its source's newest run: that is 11172, of 70 runs of
the source. So `corpus-status` shows 11172 for that source, before and after. 9587 has no summary,
so the run summaries do not list it either.

## 3. Diagnosis by loss

One cause. Before 05adb018e, a job that ended (here, cancelled) never touched its runs' rows: the
registry closed the `jobs` row and left `ingestion_runs` at `running`. The process the job ran was
killed, so the pipeline's own close (`fail_running_run`) never ran. Nothing else closes a pipeline run.

What is lost: a run that is not finished reads as running in any reader that shows it. On g95 no
surface shows 9587 (see §2). The loss is in the table's truth, which an operator's direct query and
any later reader would see.

The rule's choices:

- **Status `stale`:** the registry's own write for every terminal job status
  (`pipeline_job_registry._apply`, `server/pipeline_job_registry.py:204`, through `mark_job_runs_stale`). So a closed run reads as one the
  code closed.
- **`finished_at`, the job's stored `finished_at`:** the code writes the time it ran. The job's end
  is the one time the stored evidence holds.
- **`summary` stays NULL:** nothing stored gives one.
- **Exactly one claimant:** a run that more than one job claims is left, counted. Which end is its
  own is not stored. A second claimant that is live, or ended after the cut-off, may still close it
  through the registry.
- **The cut-off, 2026-12-28T00:00Z, a literal:** two default wall clocks
  (`PODCAST_JOB_STALE_SECONDS`, 24 h) before this was written. A job that ended later is inside the
  registry's own sweep. As a literal, the dry run, a clone and prod judge the same rows.

## 4. Prediction

Dated: 2026-12-30T10:42Z

MISSED: this prediction is dated after the module was written (18a35c93c, 2026-12-30T09:13Z), because
the record was first written light. The counts below are from §2's read-only query, which is not
the module's code. They were read again at the date above, after the candidate query was changed to
count claimants of any status (§6).

Operator accepted: 2026-12-30 this MISSED line (the prediction dated after the module, its counts
from §2's read-only query, not the module's code), asked in Public's session with that description
and answered "Accept".

The snapshot is g95: 10,415 `ingestion_runs` rows, max `run_id` 11207. It is a restore of
snapshot `prod-pg-20261218T203156Z-2661f7e219c6`, the snapshot 0096's gate names too (0096's §7). rhx_clone_rebuild4 holds
the same 10,415 runs (max 11207) and 22 jobs; its dump date is not in this record.

| Number | Predicted on g95 |
| --- | ---: |
| `runs_closable` | 1 |
| `runs_closed` | 1 |
| `runs_of_several_jobs` | 0 |
| `rows_changed_by_table` | `{"ingestion_runs": 1}` (run 9587) |
| receipts | 1, on 9587, of `status` and `finished_at` only |
| scoreboard gating moves | none |
| verify | ok |
| `ingestion_runs` rows | 10,415 before and after |
| pipeline runs / data job attempts | 10,415 / 0, before and after |
| pipeline runs `running` | 1 to 0 |
| pipeline runs `stale` | 0 to 1 |
| pipeline runs `succeeded` / `failed` | 10,299 / 115, unchanged |
| `corpus.jobs` rows | 22, unchanged; 9587's claimant stays `cancelled`, ended 2026-12-10T06:53:18Z |
| running runs whose claimant ended at or after the cut-off | 0, before and after |
| `corpus-status` for 9587's source | run 11172, before and after |

- **Reached:** run 9587, `running` with a NULL end, to `stale` with `finished_at`
  2026-12-10T06:53:18Z (its job's end). `summary` stays NULL.
- **Not reached:** every other `ingestion_runs` row (0 others are `running` on g95), every data job
  attempt (`job_kind` set), and every `corpus.jobs` row.
- **Must not move:** every content table; every `ingestion_runs` row but 9587; and 9587's
  `summary` (NULL), `natural_id`, `source_id`, `job_kind` (NULL), `end_reason` and `created_at`.
  The table has no `updated_at` column, so only `status` and `finished_at` change.
- **Prod: no number here.** Prod is not read in this record. Its count is read at §10 with §2's
  query, and the apply stops if it differs from the plan without a cause.

## 5. Acceptance

Review budget: minutes 5, tokens 40000

A fresh sonnet agent launched by the public session read sections 1 to 4 (2026-12-30, minutes 4) and
ran nothing. Its output, verbatim:

```text
Not complete. Rows to add to section 4:
1. Name the snapshot. Section 2 gives only "2026-12-30" and DB names; add each clone's dump date and the max run_id. The prod row is "unknown, read at §10", so §4 has no number for prod. Say that plainly and add the prod row to §10 as a stop-if-different.
2. Add the population counts the Reached/Not-reached lines leave out: total ingestion_runs rows on g95 (the "70 runs of the source" is one source only), pipeline runs (job_kind NULL), data-job attempts (job_kind set), and corpus.jobs rows. "Every other row" has no integer.
3. Add a must-not-move row with integers: ingestion_runs count unchanged, running count 1 to 0, stale count +1, and succeeded/failed/skipped counts unchanged. Add that 9587's summary, natural_id, source_id, job_kind, end_reason and created_at are unchanged. The table has no updated_at column (schema.py:360), so "every column but status and finished_at" holds. Add the receipt count per column, so a run of 9587 written by ctx.rows.update is checked for extra columns.
4. Add corpus.jobs: row count and the status/finished_at of job 9587's claimant unchanged. It is "not reached" but has no integer.
5. Add a number for the sweep overlap. §3 says jobs that ended after 2026-12-28 stay with the registry, but §4 gives no count of running runs whose claimant ended after the cut-off. The baseline row "any other job" is 0 on both clones, so state that this stays 0.

Spot checks for step 8, each able to fail:
- Gate rows_changed_by_table equals {"ingestion_runs": 1}; any other key fails.
- 9587 after apply: status 'stale', finished_at 2026-12-10T06:53:18Z, summary NULL. The registry's mark_job_runs_stale writes func.now(), so a finished_at from now() fails.
- source_run_status for 9587's source still returns run 11172.
- Clone undo restores 9587 byte-identically, and a second apply gives runs_closable 0.
- verify_regressions = 0.
```

All five rows are added to §4 (read 2026-12-30, as `corpus_ro`, read-only; the clone dump date of
rhx_clone_rebuild4 is stated as not known, since this record has no source for it). The spot checks
are step 8's. The reviewer's caveats stand: §4's MISSED line counts only once the operator accepts
it, and §7's dry run uses the module, so the prediction is not independent of the code; only §2's
counts are.

## 6. Build

- **Module:** `src/podcast_scraper/upgrade/migrations/m0097_job_ended_runs_closed.py`
  (`JobEndedRunsClosedMigration`, to_version 2.8.47). Its registration after 0096 (2.8.46) was
  first written and held: the corpus change gate refused an edit of the registry while 0068, 0095
  and 0096, each measured and open, listed it in `touches` (`quality/change_gate.check_edit`). It
  is no longer held: 56d6fe39a registered it, and at c66a28c3e the registry lists it
  (`upgrade/registry.py:65`, `:198-200`), as do `tests/unit/upgrade/test_batch3_registry_order.py:44`
  and `docs/guides/CORPUS_UPGRADE.md:367`.
  - The candidate query groups each `running` pipeline run with every job that claims it, of any
    status, and keeps the runs an old terminal job claims (`having bool_or(...)`). `closable_runs`
    keeps those with one claimant.
  - It writes through `ctx.rows.update`, one receipt per row.
  - `verify_rows` fails while a closable run is left.
  - Counts: `runs_closable`, `runs_closed`, `runs_of_several_jobs`.
- **The change after the review:** the first version joined only old terminal jobs. A run that an
  old cancelled job and a live job both claim then counted one claimant, and was closed while the
  live job could still close it. The query now counts every claimant.
- **Tests** (`tests/integration/upgrade/test_m0097_job_ended_runs_closed.py`, on the repo's test
  database; 25 passed: `pytest tests/integration/upgrade/test_m0097_job_ended_runs_closed.py`):
  - 9587's shape closes `stale` at the job's end, with a NULL summary;
  - for each terminal job status, a run this closed reads the same status as a twin run closed by
    `mark_job_runs_stale`;
  - each of these is left alone: a running job's run, a queued job's run, a job that ended after the
    cut-off, a terminal job with no end, a `running` job whose row holds an end, a closed run, a
    data job's row, a run with no job row, and a run whose id only starts like a job's;
  - a run two old jobs claim is counted and left. A run an old job and a running, queued, recent or
    endless job both claim is counted and left (4 cases);
  - a dry run counts the run and writes nothing, and a second apply finds nothing;
  - undo restores every row exactly. Undo is refused, with every row left as it is, when a closed
    run changed after the apply;
  - verify fails while a closable run is left, and the cut-off is the literal.
- **Red, then green:**
  - The first test file was written before the module; collection failed (ImportError).
  - The four old-and-live cases failed on the first query (`assert 0 == 1`, the several-jobs
    count) and pass on the change.
  - The undo-refusal test passed on first run: the refusal is the framework's
    (`undo_migration` raises `UndoRefused` before restoring any row), and the test pins it for
    0097.
- **Mutants, first query** (the scratchpad's `r27/mutate.py`, the test file as the check): 7 of 7
  killed:
  - no `job_kind` filter;
  - no cut-off;
  - the prefix without its colon;
  - `failed` written for `stale`;
  - the end set to now;
  - any job status counted terminal;
  - several jobs kept.

- **Mutants, the changed query** (`r27/mutate_0097.py`): 8 of 8 killed. They are the first six
  that apply to it, plus two: only old claimants counted (the first query), killed by the four
  old-and-live cases; and no `having`, so runs that no old job claims become candidates, killed by
  the left-alone shapes. "Any job status counted terminal" survived at first, because no fixture
  had a job that holds an end and is not terminal. The `running` job with an end was added for it.

## 7. Measure

Dated: 2026-12-30T10:42Z

**Dry run on g95**, as `migrator` (`postgresql://migrator@127.0.0.1:33400/g95`, the password from
libpq's pgpass by path), `run_migration(..., dry_run=True)`, with the changed query:
`runs_closable` 1, `runs_closed` 1, `runs_of_several_jobs` 0, verify ok ("no run is left running
after its job ended"). Run 9587 read the same before and after the dry run (`running`, no end, no
summary). That matches §4 row for row.

**The change gate (2027-01-01T08:36Z, Public, on Database's ask with the operator's yes):**
`corpus_change_gate.py --migration 0097_job_ended_runs_closed --database-url
postgresql+psycopg://migrator@127.0.0.1:33400/pub0096 --snapshot
prod-pg-20261218T203156Z-2661f7e219c6`, from a clean tree at b9b927bd0, rolled back. Exit 0:
`{"computed_class": "full", "gating_moves": {}, "rows_changed": 1}`, `rows_changed_by_table`
`{"ingestion_runs": 1}` as predicted, verify "no run is left running after its job ended". The
report is [0097_job_ended_runs_closed.gate.json](0097_job_ended_runs_closed.gate.json), code digest
bb575425815d.

- **Why pub0096, not g95:** prod runs 0096 before 0097, and the outcome hook refuses an apply
  unless the outcome's `applied_before` is prod's applied set. pub0096 is 0096's gate clone with
  0096 applied and committed (`corpus.corpus_migrations`, finished 2026-12-28 12:37:10Z): its 29
  applied are 0096's `applied_before` plus 0096, read before the run, and the report's
  `applied_before` is those 29. g95 lacks 0096.
- **Rolled back:** after the run, run 9587 on pub0096 is still `running` with no end, it is the
  one running run, and no 0097 row is in `corpus.corpus_migrations`.

**The clone run (2027-01-01, Public, the operator's go in Public's chat):** on `pub0096` after
0096's re-gate and re-apply (29 applied), from public/b5-0097-gate d601ba1b5 with the outcome in
place, as `migrator` (`PODCAST_DATABASE_MIGRATOR_URL`
`postgresql+psycopg://migrator@127.0.0.1:33400/pub0096`, the password from libpq's pgpass by path).
Each read after a step is `corpus.ingestion_runs` for run 9587, the newest pipeline run of its
source (`source_run_status`'s rule: `created_at` desc, `run_id` desc), and the running pipeline runs.

| Step | Command | Result | 9587 after | Newest of its source | Running runs | Applied |
| --- | --- | --- | --- | ---: | ---: | ---: |
| before | — | — | `running`, no end, no summary | 11172 | 1 | 29 |
| apply | `upgrade run --database --to 2.8.47 --yes` | run 167: ok, 1 receipt, exit 0 | `stale`, 2026-12-10T06:53:18Z, summary NULL | 11172 | 0 | 30 |
| undo | `upgrade undo --migration 0097_job_ended_runs_closed --yes` | run 168: ok, 1 receipt, exit 0 | `running`, no end, no summary | 11172 | 1 | 29 |
| re-apply | as the apply | run 169: ok, 1 receipt, exit 0 | `stale`, 2026-12-10T06:53:18Z, summary NULL | 11172 | 0 | 30 |
| apply again | as the apply | "Up to date — no pending migration on rows.", exit 0; newest `migration_runs` row still 169 | unchanged | 11172 | 0 | 30 |
| undo | as the undo | run 170: ok, 1 receipt, exit 0 | `running`, no end, no summary | 11172 | 1 | 29 |

The outcome hook accepted 0097's outcome at both applies. `pub0096` ends as it began: its 29 applied
equal 0096's `applied_before` plus 0096 (`diff` empty), and `insight_mentions` reads as before
0096's undo (397,165 rows, 325,838 with a confidence, md5 887cfde7f86431d5c9756b567bf8cacd).

**Derived-surface census:**

| Surface | Reads 0097's rows | After 0097 |
| --- | --- | --- |
| `corpus-status` (`source_run_status`) | the newest run per source | unchanged on g95: 9587 is not its source's newest |
| run summaries (`ingestion_run_summaries`) | runs with a summary | unchanged: 9587 has none |
| `operations_rows` run lookup by id | the id only | unchanged |
| `mark_job_runs_stale`, `fail_running_run` | `running` rows only | they no longer match 9587, as for a run the registry closed |
| search index, projections, views | none read `ingestion_runs` | nothing to rebuild |

**Excerpts:** none. 0097 changes no voice, quote or text.

**The builder's verdict (Public): GO.** The one deciding number: `runs_closed` 1 on g95, as
predicted, with verify ok and nothing else written. It holds until the gate report (`rows_changed_by_table`
`{"ingestion_runs": 1}` predicted) and the clone undo are read at step 8.

## 8. Verdict

Dated: 2027-01-01T11:04:03Z

**The builder's verdict (Public)** stands as §7 gives it, GO: the gate on `pub0096` closed the
1 run §4 predicted (`rows_changed_by_table` `{"ingestion_runs": 1}`), verify ok, nothing else
written. The clone undo, the second apply and 9587's after-state after a real apply are not read;
they are C1 and C2 below.

Eval ran the review below, read-only, at public/b5-0097-gate c6f9d96a4 and public/b5-public
c66a28c3e, and ran no migration, gate or test. Eval sent it to Database, and then to Public at
Database's ask, on 2027-01-01. It is copied as sent. Eval stated no review budget.

```text
STEP 8 REVIEW, 0097_job_ended_runs_closed
INPUTS READ: read-only at public/b5-0097-gate c6f9d96a4 and public/b5-public c66a28c3e. I ran no migration, gate or test. I computed each migration's code digest at the tip with outcome_hook.migration_digest, in a detached checkout of c66a28c3e. Not read: the test bodies, the plan arrays beyond their heads, eval-data, pub0096 itself, any ci-fast log (the record names none), prod.

0097_job_ended_runs_closed. VERDICT: GO WITH CONDITIONS.
- The gate (c6f9d96a4 .gate.json) equals §4: rows_changed 1, rows_changed_by_table {"ingestion_runs": 1}, runs_closable 1, runs_closed 1, runs_of_several_jobs 0, gating_moves {}, verify ok, dirty false at b9b927bd0. applied_before is 29: 0096's outcome's 28 plus 0096, so it matches prod's set after 0096. The code digest bb575425… equals migration_digest(0097) at c66a28c3e. Outcome files are outside the digest (0085's outcome changed between b9b927bd0 and c66a28c3e, and 0097's digest did not).
- Conditions: C1 the clone undo from the receipts and a second apply writing nothing (§7 "Not yet run"). C2 the step-5 spot check on 9587's after-state, read after a real apply on the clone (status stale, finished_at 2026-12-10T06:53:18Z and not now(), summary NULL, source_run_status still 11172). The rolled-back gate can't show it; today only the tests and the dry run do. C3 make ci-fast green on the landing tree. C4 §6 says the registry entry is "written and held", but at c66a28c3e registry.py:65/198 and CORPUS_UPGRADE.md:367 list 0097. The record is stale; correct it. C5 ordering: 0097's outcome assumes 0096 applied, so 0096's re-gate (the 0096 review: its outcome's code_digest 8046ce9a… is not the tip's bb575425…) comes first. It doesn't change 0097's applied set or digest.
- Nothing I read would change 0097's numbers.
```

Verdict: GO WITH CONDITIONS, outcome 90c0558f27395d06d9e742e12caa0e5dc597edd7ce3f1d2d44c55183d6272ca6.

- **C1** the clone undo from the receipts and a second apply writing nothing: met (§7, the
  clone run: undo runs 168 and 170, the apply again "Up to date", no new run).
- **C2** 9587's after-state after a real apply on the clone (status `stale`, `finished_at`
  2026-12-10T06:53:18Z, summary NULL, `source_run_status` still 11172): met (§7, after runs 167
  and 169).
- **C3** `make ci-fast` green on the landing tree: met. `make ci-fast` on f830e18b5, in two runs, not one run with exit 0. Run 1 (2027-01-01, the whole target): exit 2; every step through test-fast passed ("16263 passed, 87 skipped", then "2217 passed", "136 passed", "33 passed", no failure; the landing check among them), and it stopped at docs with mkdocstrings "Could not collect 'podcast_scraper.cli'". The cause was the run, not the tree: it was started without `PYTHONPATH`, in a worktree that is not the checkout the shared venv's editable install points at, so `sys.path` lacked its `src`. Run 2, the two steps not yet passed, with `PYTHONPATH` at that worktree's `src`, on the same clean tree: `make docs` exit 0 ("Documentation built in 9.08 seconds"), `make build` exit 0 ("Successfully built podcast_scraper-2.7.0.dev0…"). Only the failed target was re-run, on Database's ruling. (Before: at f774b604e it exited 2 on one test, the landing check, which named 0096's stale outcome and this record's missing verdict.)
- **C4** §6's registry text: met by fcb44214e.
- **C5** 0096's re-gate before 0097's outcome is used: met. 0096 was re-gated and re-applied on
  `pub0096` (outcome ff039544, d601ba1b5) before 0097's clone run.

## 9. Operator review

_Waiting on step 8._

## 10. Before apply / deploy

- Prod's own plan, read-only: the migration's dry run as `migrator` inside a transaction that is
  rolled back, and §2's query as `corpus_ro`. Prod has no predicted number in §4. Every run in prod's
  plan that differs from g95's one (9587) is listed with its cause, or the apply stops.
- The run: `upgrade run --database --to 2.8.47 --yes`, after 0096.
- Derived surfaces: none (the census in §7).
- Undo: `upgrade undo --migration 0097_job_ended_runs_closed --yes` restores every row from its
  receipt. It is all or nothing: if any closed run has changed since the apply, the undo is refused
  and restores nothing.

## 11. After apply / deploy

_After the apply:_ §2's query on prod gives 0 runs in the closable row, and the apply's
`runs_closed` equals prod's count from §10.

## 12. Retrospective

_After the apply._

## Not covered

- The gate report, the clone undo, the second apply on the clone and the outcome file (§7, Database's
  re-gate).
- Prod's count. g95 and rhx_clone_rebuild4 each have one run; prod is read at §10.
- A run two or more jobs claim is left `running`, and nothing closes it but those jobs' registry.
  There are 0 on both clones.
- A run whose job ended after the cut-off is left to the registry's own sweep, which is not
  measured here.
- A run with no job row is left `running`; there are 0 on both clones.
- `summary` stays NULL on a closed run, so the run summaries keep not listing it.
- The step-5 read and the step-8 review (§5, §8).
