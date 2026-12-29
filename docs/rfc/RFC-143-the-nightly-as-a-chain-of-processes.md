# RFC-143: The nightly as a chain of processes

- **Status**: Draft
- **Date**: 2026-12-29
- **Authors**: the ingestion session, for the maintainers
- **Stakeholders**: the maintainers (decide the open questions); database (the corpus rows, the
  job registry); infra (the pipeline container's limit, the alert that reads the index's exit
  line); the installed extension whose `corpus_indexed` hooks run in the derive link
- **Related ADRs**:
  - [ADR-168](../adr/ADR-168-installed-extensions.md): installed extensions and their hooks
  - [ADR-120](../adr/ADR-120-o11y-init-never-crashes-the-app.md): observability never crashes the app (the run events swallow every emit)
- **Related RFCs**:
  - [RFC-118](RFC-118-incremental-corpus-derivations-and-delta-backbone.md): the corpus delta that scopes the index and the
    derivations

## Abstract

A nightly pipeline run holds what its ingest left while it waits for the index child, and after
the index it derives themes, canonical insights, insight clusters, the groupings build and the
projections in the same process. Under the pipeline container's 2,560 MiB limit, with no swap,
neither half fits. This RFC makes the run a chain of three processes in the same container and
memory limit: **pipeline, then index, then derive**. Each link replaces itself with the next
(`os.execv`), so only one link's memory is ever charged. A small handoff file carries what the
next link needs. The RFC fixes the handoff's contents, what holds the locks, each link's run
event, the run's one exit code, and what a failed link skips. It also sets the memory each link
must fit, with the measurements behind it.

## Problem Statement

The pipeline container's limit has been 2,560 MiB with no swap since 2026-12-27 (infra, the
production compose file's `pipeline-llm` service). Its comment counts ingestion (about 1.1 GB)
and enrichment (about 1.6 GB), which fit. Two steps do not:

1. **The index runs beside a waiting parent.** `finalize_multi_feed_batch`
   (`workflow/corpus_operations.py:848`) and the one-feed finalize (`workflow/orchestration.py:2024`
   through `search/indexer.py:1052`) start the index as a child with `subprocess.run` and wait.
   The parent stays alive in the same memory cgroup. It held 983 MiB on 2026-12-29 (logged by
   `utils/memory.py:85`) and 1,258-1,417 MiB on 2026-12-17 to 12-19 (cadvisor
   `container_memory_rss`, 2-minute samples, right after the child returned). The index child was
   killed (exit -9) or timed out on every night from 12-24 to 12-29.
2. **The derivations run in that parent, after the index.** On 12-17, 12-18 and 12-19 (under the
   6g limit then in force), the parent ran them for 57.7-58.9 minutes and the container's RSS
   peaked at 4,360, 4,021 and 4,084 MiB, during the insight-cluster build. None of it has run since
   12-23, because the index died first.

Fixing the index alone does not save the nightly: the derivations are the next thing over the
limit. Raising the limit is not an option (the operator, 2026-12-29: no extra memory), and a
second container with its own limit would be extra memory.

## Goals

1. **One link's memory at a time.** At no point does a process wait in the container for another.
2. **Same work, same order.** The derive link runs themes, then the extension's `corpus_indexed`
   hooks, then the projections, then advances the fingerprint manifest, as today.
3. **Every path that indexes uses the chain.** The multi-feed batch, the one-feed run, and the
   `index --with-clusters` job.
4. **One exit code and one event per link**, so the job registry and the alerts still see a failed
   index.
5. **Each link fits 2,560 MiB** on a corpus the size of production's, measured, not estimated.

## Non-goals

- Making the index itself smaller. That is separate work already in progress (the rows build's
  merge batches and model release on this branch, and the index measurements on a copy of
  production); this RFC sets the index link's budget only.
- Changing what the derivations produce.
- The service mode (`python -m podcast_scraper.service`). It returns a result to its caller and
  cannot replace itself; no production path runs it. It keeps today's shape.
- The API's rebuild routes as threads. They should queue the `index --with-clusters` job instead
  (a separate change); once they do, they use the chain through that job.

## Constraints and assumptions

- **Same container, same limit.** The chain runs in the one `docker compose run` the API started.
  `os.execv` keeps the process id, the container, the memory cgroup and the open standard output
  and error, so the job's log and the API's wait on the container are unchanged.
- **No extra memory.** No supervisor process stays alive beside a link.
- **What does not survive `execv`:** other threads, `atexit` handlers, and every file descriptor
  opened without inheritance. Python opens files non-inheritable by default, so a lock held through
  an ordinary file is released at the exec.
- The derivations' in-process state (the extension holds the themes, the canonical insights and
  the insight clusters for the groupings sync in one process) stays inside the derive link.

## Design

### 1. The chain

| Link | Module | Runs | Then |
|---|---|---|---|
| pipeline | `podcast_scraper.cli` (as today) | the ingest, `finalize_multi_feed_batch` up to and including `corpus_derived` and the enrichment enqueue, the batch-end hooks, the worklist outcome, the run summary | writes the handoff, then execs the index link |
| index | `podcast_scraper.search.reindex --chain <handoff>` | `index_corpus` with the delta's changed paths | on success, execs the derive link; on failure, exits with the chain's exit code |
| derive | `podcast_scraper.workflow.derive --chain <handoff>` (new) | themes (`build_topic_clusters_for_corpus`), then `stage_hooks.corpus_indexed` (the extension's hooks, then `projections.after_batch`), then `write_fingerprint_manifest` | exits with the chain's exit code |

The pipeline link execs only when its finalize wrote a handoff, which it does where it calls the
index today: `vector_search` is on and the batch has results. Otherwise it exits as today.

**The exec itself** is one function, `chain.exec_next(handoff)`. It runs the `atexit` handlers
first (`atexit._run_exitfuncs()`: logging shutdown, the error reporter's flush, the trace
exporter's shutdown), flushes standard output and error, checks that the link holds no database
lease (section 3), and calls `os.execv(sys.executable, [sys.executable, "-m", <next>, "--chain",
<handoff>])`. The environment passes unchanged. The repository already re-executes itself this way
for memory profiling (`monitor/memray_util.py`, `os.execvpe`).

### 2. Every path that indexes

| Path | Today | With this RFC |
|---|---|---|
| multi-feed batch (the nightly) | `corpus_operations.py:848` `run_index_in_subprocess`, then themes `:885`, `corpus_indexed` `:891`, manifest `:897`, all in the parent | the chain |
| one-feed run (a new show's spec) | `orchestration.py:2024` `maybe_index_corpus` → `indexer.py:1052` `run_index_in_subprocess`; then themes, `corpus_indexed` (`:2055`) and the manifest (`:2059`) in the parent | the chain: its finalize writes the same handoff at `:2024` and returns, and the pipeline link execs |
| interim checkpoints during a run | `orchestration.py:969` an index child beside the running pipeline every 25 episodes, then themes in-process every 100 (`:1013`) | off in a chained run (both intervals 0); open question 3 |
| `index --with-clusters` (the corpus re-index job) | `search/cli_handlers.py:816` `index_corpus`, `:843` themes and `:853` `corpus_indexed`, all in one process | the chain without its first link: the command writes the handoff, then execs the index link |
| API rebuild routes | `server/routes/index_rebuild.py:72`, `:86`, `:181`, and `corpus_rollback.py:241`: threads in the API | unchanged here; they move to the queued job separately (Non-goals) |
| the index child's own entry | `search/reindex.py:202` | the index link (with `--chain`), or as today without it |

The one-feed run takes the chain rather than routing through the batch finalize: the batch
finalize also writes the batch's run summary and incidents, which a one-feed run does not have.

The two finalizes disagree today in two places, and the derive link has one rule for both:

- **`corpus_indexed` on a run that changed nothing.** The one-feed run skips it when the delta is
  empty (`orchestration.py:2054`); the batch runs it every night. The derive link follows the
  batch until the maintainers decide (open question 1), so the nightly's output does not change.
- **The manifest after a failed index.** The one-feed run writes it whenever it has a delta, even
  when the index failed (`orchestration.py:2056-2059`), so the next run sees the episodes as
  unchanged. The batch writes it only after the themes succeed (`corpus_operations.py:893-899`).
  The chain uses the batch's rule for both.

### 3. Locks

Nothing a link holds crosses the exec, except one lock passed on purpose.

- **One nightly at a time.** The API's job row stays `running` while it waits on the container
  (`server/jobs.py:1630`), and the container lives through all three links. The guards that look
  for a running pipeline container (the one-off wrapper, the backups) keep seeing it, as today.
- **The index write lock** (`search/indexer.py:959`, a file lock on `search/.index-write.lock`). The
  index link takes it as `index_corpus` does today. Today it is released when the index child
  exits, and the themes then read the index with no lock, so an API rebuild could rewrite the index
  under them. The chain closes that: the index link makes the lock's descriptor inheritable
  (`os.set_inheritable`) and names it in the handoff, and the derive link holds it until it exits.
  An API rebuild started during the derive waits, as it already does during the index
  (`PODCAST_INDEX_LOCK_WAIT_SECONDS`).
- **Database leases** (`db/leases.py`). Each writer takes and releases its own: the rows build's
  chunk leases, the groupings publish's `build:groupings`, the projections build. A lease held at
  the exec would stay until its time-to-live ran out, because its heartbeat thread dies with the
  process. `exec_next` therefore refuses to exec while this process's holder has a lease row, and
  the link exits with its own failure instead.

### 4. The handoff

One directory per chain, `<corpus>/.podcast_scraper/chain/<chain_id>/`, on the corpus volume so
the API can read it after a crash. Every file is written to a temporary name and renamed.

`handoff.json`:

```json
{
  "schema": 1,
  "chain_id": "20261229T000012Z-3f2a",
  "corpus_parent": "/app/output",
  "config_json": "config.json",
  "corpus_delta": {
    "computed": true,
    "is_empty": false,
    "summary": {"changed": 41, "removed": 0, "total": 4102, "forced": false},
    "changed_metadata_relpaths": "changed.json",
    "fingerprints": "fingerprints.json"
  },
  "topic_cluster_threshold": null,
  "index_lock_fd": null,
  "steps": [
    {"link": "pipeline", "status": "succeeded", "rc": 0,
     "started_at": "2026-12-29T00:00:12Z", "ended_at": "2026-12-29T03:31:40Z"},
    {"link": "index", "status": "running", "rc": null,
     "started_at": "2026-12-29T03:31:41Z", "ended_at": null}
  ],
  "next": "index"
}
```

- **`config.json`**: the index configuration the finalize builds today (`idx_cfg`, the same
  `model_dump` that `run_index_in_subprocess` writes to a temporary file). The derive link reads
  its `topic_cluster_threshold` from it.
- **`corpus_delta`**: whether a delta was computed and whether it is empty (the themes' skip
  rule, `skip_topic_clusters_on_empty_delta`), its summary for the logs, the changed paths the index
  scopes to (today's `--backbone-changed-file`), and the fingerprints the manifest advances to.
  The delta's bundles are not carried; nothing after the pipeline link reads them.
- **`steps`**: each link appends its own entry as `running` before its work and closes it after.
  A link that dies leaves its entry `running`, which is how the API and a person tell which link
  died.
- **`index_lock_fd`**: section 3.

The last link deletes the directory when every step succeeded. A failed chain's directory stays
for diagnosis; the pipeline link deletes chain directories older than 7 days when it starts.

### 5. Run events and the exit code

- **Events** (the existing emitter, telemetry only, ADR-120):
  - the pipeline link's `pipeline_run.started` and `pipeline_run.completed`, as today
    (`cli.py:64-140`), with its own status, emitted before the exec;
  - `corpus_index.completed` from the index link and `corpus_derive.completed` from the derive
    link, each with the `chain_id`, the link's status, its duration and its error class;
  - `nightly_chain.completed` from the last link that runs, with every step's status.
- **The exit code** is the container's, which the API records (`server/jobs.py:1558-1567`). The last
  link that runs computes it from the steps:
  - **0** when the pipeline link returned 0 and the index succeeded;
  - **1** when the pipeline link returned non-zero, or the index failed, timed out or gave up on its
    lock (today's rules, `cli.py:5039-5075`: a feed failure that is not soft, a failed batch-end
    hook, a failed index);
  - a link killed by a signal ends the container with that signal's code (137 for the kernel's
    memory kill). The handoff names the link.
- **Derive failures stay non-fatal**, as today: a failed theme build logs a warning and does not
  advance the manifest; the extension's hooks never raise. Open question 2.
- **The index's alert line.** Production alerts on `"Corpus index subprocess exited"`, which today's
  surviving parent logs (`search/reindex.py:139-146`). In the chain:
  - when the index link fails in Python, it logs the same line before exiting;
  - when it is killed, nothing in the container survives to log it. The API's job monitor reads the
    handoff after a non-zero exit and logs the failed link and its exit code. The alert must match
    that line too. That is a change to a production alert, for the operator (open question 4).
- **The index's time limit.** Today the parent kills the child at `PODCAST_INDEX_TIMEOUT_SECONDS`.
  The index link enforces its own: a watchdog thread logs today's "timed out" line and closes the
  step at the limit, and `faulthandler.dump_traceback_later(limit + 60, exit=True)` ends the process
  even if native code holds the interpreter lock.

### 6. What a failed link skips

| What failed | Skipped | Manifest | Exit |
|---|---|---|---|
| the pipeline link raised before its finalize wrote the handoff | index, derive | not advanced | as today |
| the pipeline link returned 1 (a feed failure, a failed batch-end hook) | nothing: the index and the derivations still run, as today's finalize runs them | advanced if the themes succeed | 1 |
| the index failed, timed out or gave up on its lock | derive | not advanced | 1 |
| the index link was killed | derive | not advanced | the signal's |
| the themes failed | nothing: `corpus_indexed` still runs, as today | not advanced | unchanged by it |
| an extension hook failed | nothing (the hooks log and never raise); the projections still build | advanced if the themes succeeded, as today | unchanged by it |
| the derive link was killed | the rest of the derive | not advanced | the signal's |

The batch-end hooks now run before the index instead of after it. That is safe: the extension's
one `batch_completed` hook does nothing when the batch queued an enrichment (the nightly does), and
otherwise refreshes the identity build, which reads no index output; the projections build it
triggers is rebuilt by the derive link's own `projections.after_batch`.

### 7. Memory each link must fit

All numbers are RssAnon in MiB from `/proc/<pid>/status`, measured in a fresh process on a copy of
production at corpus schema 0044 (3,958 items, 173,816 insights, 33,000 topics; 2026-12-29), with
a sampler every 0.2 s (the derive) or 1 s (the index). The derive ran this repository at
`c45a66c42` with the extension's batch-5 code; the index ran the index fix's tree (`a4cb3c777`).

| Link | As built today | With the changes below | Limit |
|---|---|---|---|
| pipeline | ingestion about 1.1 GB on production (the container limit's comment) | unchanged | 2,560 |
| index, a night with no change | VmHWM 1,469 (after `a4cb3c777`) | the index work in progress | 2,560 |
| index, a night with changed items | VmHWM 3,352 with 179 changed items | the index work in progress | 2,560 |
| derive | **peak 5,148 anon, VmHWM 5,385** | peak 2,043 anon, VmHWM 2,297 (the three changes below) | 2,560 |

The derive link as built would be killed. Its phases, as built:

| Phase | Peak | Left after |
|---|---|---|
| themes | 1,013 | 533 |
| the extension's canonical insights (NLI over 4,148 candidate pairs, 64 pairs a batch) | 2,605 | 1,280 |
| the extension's insight clusters: reading every item's insight graph at once | 3,867 | 3,352 |
| the insight clusters: the stored vectors, read all at once as Python lists | 5,148 | 3,886 |
| the insight clusters: clustering and the payload | 4,626 | 3,833 |

Three changes in the extension bring it under the limit. Each was measured on its own with the
same output:

1. **Read the insight graphs 200 items at a time** instead of all at once. The rows collected are
   identical (the same sha256 over all 173,816); the phase's peak falls from +2,927 to +492, and
   what it leaves from 2,418 to 489. The live rows are 196 MiB; the rest was the allocator holding
   the freed graphs.
2. **Read the stored vectors 5,000 at a time into arrays**, as the canonical build already does,
   instead of all at once as Python lists. The phase's peak falls from +1,784 to +259.
3. **Score the NLI pairs 16 at a time** instead of 64. The canonical payload is identical (the same
   sha256), the build's peak falls from 2,077 to 1,392 alone, and it took 455 s instead of 502 s.

With 1 and 2, the derive link peaked at 2,601 anon, in the canonical build. With all three, the
whole link (themes, canonical insights, insight clusters) peaked at **2,043 anon** (VmHWM 2,297), in
the insight-cluster payload, with the same 6,455 clusters and 159,270 singletons as built. That is
517 MiB under the limit, on a copy smaller than production (Not covered).

The scorer's batch size is this repository's (`enrichment/scorers/nli.py:167`); the other two are
the extension's. None changes this RFC's design; they are the condition for turning the chain on.

## Rollout

1. The extension's two read changes and the scorer's batch size, each with a test and its
   measurement.
2. The handoff module, `exec_next`, the derive module, and the finalizes' handoff, behind
   `PODCAST_NIGHTLY_CHAIN` (off by default). With it off, every path keeps today's shape.
3. A rehearsal on a copy of production in the nightly's shape: the pipeline container's image and
   limit (2,560 MiB, no swap), one night with no change and one with changes, with each link's peak
   and the exit code read from the handoff.
4. The flag on in the production compose file. **Rollback:** the flag off; the next nightly runs as
   today.

## Testing

- The handoff: written and read back; a missing or unreadable file fails the link with exit 1.
- `exec_next`: runs the `atexit` handlers, then `os.execv` with the next link's arguments (both
  replaced in the test); refuses with a lease row held.
- The exit code: one case per row of section 6's table.
- The derive order: themes held before the groupings sync, in one process (a test that fails if
  the themes run in another).
- The manifest: not advanced when the themes fail, for both finalizes (the one-feed path's red test
  first).
- A real chain: three small Python processes exec'ing each other, the second holding the index
  lock, checking the lock is held by the third and released at its exit.
- A rehearsal (Rollout step 3) for the memory claims; unit tests cannot hold them.

## Open questions

1. **`corpus_indexed` on a run that changed nothing.** Skip it on an empty delta for the batch too,
   as the one-feed run does? It is about 58 minutes a night on production for no change.
2. **Should a failed derivation fail the run?** Today it does not.
3. **Interim checkpoints in a chained run.** Off, so no index child runs beside the pipeline? A long
   backfill then becomes searchable only at its end.
4. **The index alert.** Match the API monitor's line for a killed index link as well (a production
   alert change, the operator's decision).

## Not covered

- The index link's budget on a night with changes is the index work's, not this RFC's; the 3,352
  above is before that work.
- No link has run under 2,560 MiB in the pipeline container yet: every number above is from a fresh
  process with a larger limit (Rollout step 3 is the measurement).
- The pipeline link's own peak is production's figure from the limit's comment, not measured here.
- The derive link's figures are from one copy (3,958 items); production has about 4,100 and grows.
- The derive measurements stop before the groupings sync and the projections build, which write to
  the database. On production (2026-12-18) they ran 07:07-07:11 while the container's RSS fell from
  about 2,600 to 1,950 MiB, so they are not the peak there, but that is not measured in the derive
  link's shape.
- The service mode, and the API's rebuild threads, keep their shape (Non-goals).
