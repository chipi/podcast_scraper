---
id: 0097_job_ended_runs_closed
class: light
status: open
issue: none (batch 5 row 27)
touches:
  - src/podcast_scraper/upgrade/migrations/m0097_job_ended_runs_closed.py
  - tests/integration/upgrade/test_m0097_job_ended_runs_closed.py
---

# 0097 — a pipeline run left running after its job ended is closed

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md), light class.

## 0. Why light

g95's run 9587 (natural id `25a4988b-3473-45e7-b9e9-65507c0d18ee:pod…`, created
2026-12-10 06:47:22Z) is a nightly whose job was cancelled with exit 130 at 06:53:18Z. Its
`ingestion_runs` row is still `running`, with `finished_at` and `summary` NULL. The job registry
now closes a terminal job's running runs when the job ends (05adb018e, 9abf028cc) and again
between one and two wall clocks after it (4b882c3c7, G1). A run older than that predates those
changes and stays open, so this migration closes it.

The rule, from stored evidence only:

- **Which runs:** a pipeline run (`job_kind` NULL) at `running`, matched by exactly one job as
  `mark_job_runs_stale` matches. The run's natural id must be the job's id, or begin with the
  job's id and `:`. That job is terminal and its `finished_at` is before 2026-12-28T00:00Z (a
  literal, two default wall clocks before this was written). A run that more than one job matches
  is counted and left.
- **What it writes:** `status` becomes `stale`, which is what the registry writes for every
  terminal job status (`pipeline_job_registry._apply` through `mark_job_runs_stale`). So a run this
  closed reads as one the code closed. `finished_at` becomes the job's stored `finished_at`; the
  code writes the time it ran, and the job's end is the one time the evidence holds. `summary`
  stays NULL: nothing stored gives one.

What it writes: rows of `corpus.ingestion_runs` only, which the operator's run views read. No
content table and no file changes, so nothing a listener or reader is shown and no scoreboard
number can move.

**Counts, read-only** (as `corpus_ro`, in `BEGIN READ ONLY … ROLLBACK`, 2026-12-30):

| Clone | Runs counted | Running runs with no job | Running runs of a live job |
| --- | --- | --- | --- |
| g95 (`corpus_0042`) | 1 (9587) | 0 | 0 |
| rhx_clone_rebuild4 (`corpus_0039`, no `job_kind` yet) | 1 (9587) | 0 | 0 |

Prod's count is the operator's, with the read-only query sent to them.

Tests (`tests/integration/upgrade/test_m0097_job_ended_runs_closed.py`, written first):

- 9587's shape closes `stale` at the job's end with a NULL summary.
- For each terminal job status, a run this closed reads the same status as a twin run closed by
  `mark_job_runs_stale`.
- Each of these is left alone: a running job's run, a queued job's run, a job that ended after the
  cut-off, a terminal job with no end, a closed run, a data job's row, a run with no job row, and a
  run whose id only starts like a job's.
- A dry run counts the run and writes nothing. A second apply finds nothing. Undo restores every
  row exactly. Verify fails while a closable run is left. The cut-off is the literal.

Not registered: the registry and the number are the migration owners' decision, as for 0086. Undo
restores the receipts while each row still holds what the migration wrote.
