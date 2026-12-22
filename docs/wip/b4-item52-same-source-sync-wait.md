# Item 52: same-source syncs wait instead of refusing (design note)

Batch 4 item 52, Public, 2026-12-22. A design note only: no code until prod confirms that the
items refused for a held source lease synced on retry (database's order). Read against Public
813901e.

## What happens today

- **Every item sync takes two leases.** `sync_episode` (`db/corpus_writer.py:1130-1137`) takes
  `corpus` shared and then `source:<natural id>` exclusive, under a holder of its own
  (`pipeline:<uuid>:<item>`), and releases both when the sync ends (`:1254-1256`).
- **A held lease is refused at once, never queued.** `_take` (`db/leases.py:91-141`) raises
  `LeaseRefused` when another holder has the resource in a conflicting mode; the module's rule is
  "refused at once, never queued" (`leases.py:7-9`).
- **One run syncs two episodes of a feed at the same time.** `process_episodes` runs
  `call_generate_metadata` on a `ThreadPoolExecutor(max_workers)` (`workflow/stages/processing.py:1733`),
  where `max_workers` is `processing_parallelism` (`:1602`, default 2, `config.py:1985`). Each
  call ends in `_sync_corpus_rows` and `sync_episode` (`workflow/metadata_generation.py:5188`). Two
  workers on two episodes of one feed want the same `source:` lease, so the second is refused while
  the first holds it.
- **Other holders of a source's exclusive lease:** the search-chunk writer
  (`db/search_chunks_writer.py:274`, holder `index:…`), the two-tier index
  (`search/two_tier_rows.py:277`), the audio fingerprint write (`db/audio_fingerprints.py:278`)
  and the news re-check's withdrawal (`news/recheck_job.py:395`).
- **A refused sync is deferred, then retried.** `sync_episode` keeps the item in `_DEFERRED`
  (`:1245-1248`), the run retries it once at its end (`flush_deferred`, `:1343-1354`), and what is
  still refused goes to the run directory's `corpus_sync_deferred.jsonl` for the next run's start
  (`retry_deferred`, `:1387`). Under `PODCAST_CORPUS_WRITE_STRICT` the refusal also raises
  `SyncFailed`, which fails the item (`_fail`, `:1294-1299`); the deferral is recorded first.

So a same-source refusal is not lost, but it costs a failed item under the strict setting, a
second sync at the end of the run, and rows that lag the files until then.

## What prod must confirm first

Database's condition for code: the items refused for a held lease synced on retry. The evidence,
from prod's logs and rows, read-only:

1. The run's `corpus write lease_refused for <file>` warnings (`_fail`), with the holder named in
   the exception text (`source:<id> exclusive refused: held by pipeline:…`).
2. For each, whether the end-of-run retry synced it: no entry for it left in that run's
   `corpus_sync_deferred.jsonl`. The run's `corpus write: N episodes to try again` warning gives
   only a count.
3. Its item row and documents in the database at the files' version.

If any refused item did not sync on retry, that is a separate bug and comes before this design.

## Options

| # | Change | Waits for | Keeps "never queued" | Cost |
| --- | --- | --- | --- | --- |
| A | A lock per source in the process, taken before the lease in `sync_episode` | this process's other workers on the same source | yes: the lease is still refused at once | a dict of locks; nothing across processes |
| B | Retry `acquire` on a `source:` refusal, a bounded number of times with a short sleep | any holder of the source | yes in `leases`, no in effect for this caller | a worker sleeps; a long holder (an index build) still refuses at the end |
| C | Queue in `leases` (wait on the advisory lock or a notify) | any holder | no | changes the lease rule every job relies on |

- **A** removes the case the code shows to be common: two workers of one run on one feed. A
  conflict with another process (an index build, the re-check) still refuses and defers, as today.
  It changes no lease semantics and needs no new timeout.
- **B** covers cross-process holders too, but its sleep sits inside the processing pool, whose
  supervision abandons a future past its own budget (`processing.py:1715-1727`). A wait long enough
  to outlast an index build would count against that budget.
- **C** reverses the module's rule ("refused at once, never queued") for every job. Not proposed.

**Proposal:** A, with no retry loop. The refusal path stays for every conflict A does not remove.

## Test, when the code is due

Failing test first: two threads sync two items of one source through `sync_episode` against the
test database, with the first holding its transaction open until the second has tried. Today the
second returns `lease_refused`; with A both return `written`. A second test: a source lease held
by another holder (as an index build would) still gives `lease_refused`, deferred.

## Not covered

- Whether prod's `processing_parallelism` is above 1: no profile in the repo sets it, so it is the
  default 2 unless prod's environment sets `PROCESSING_PARALLELISM`. Not checked.
- How often same-source refusals happen on prod, and which holder they name: that is the
  confirmation above, not yet read.
- Episodes of one feed processed by two different processes (two pipeline runs at once): A does
  not serialize them.
- Whether ordering the work list so that one feed's episodes do not run side by side would be
  simpler than A: not explored.
