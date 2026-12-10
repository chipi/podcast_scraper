# Enrichment publishes within the pipeline pool

Open work for batch 2 of the news release. Plan only: no issue (database, 2026-12-09).

## Why

CI on Common `bf73cb3` (2026-12-09) failed the nightly files-vs-rows test with `enrichment rows:
person_web failed: QueuePool limit of size 1 overflow 1 reached, connection timed out`, and
topic_similarity the same way. The product exhausted its own `pipeline_rw` pool, not the test's:

- `db/settings.py` gives each job a `pipeline_rw` pool of 1 + 1 (`DEFAULT_PIPELINE_POOL_SIZE`,
  `DEFAULT_PIPELINE_MAX_OVERFLOW`) with a 10 s wait (`DEFAULT_POOL_TIMEOUT_S`).
- `enrichment/executor.py` `_run_phase._in_order` runs `_run_one_enricher`, which holds the tier
  semaphore only while it runs, and then `_publish_rows`. Publishes are therefore not bounded by
  the tier concurrency: every enricher of a phase can publish at once, each on its own
  `asyncio.to_thread` worker. That is up to 10 in the corpus phase (10 CORPUS/ENTITY enrichers).
- Each publish (`db/enrichment_rows.py` `_publish`) checks out one connection at a time:
  `leases.acquire`, then the publish transaction, then `leases.release`. A probe of every
  `QueuePool` checkout on the fixture found no thread holding two at once, so a wait never
  deadlocks; it times out.
- Measured on the fixture (pipeline pool raised to 40 + 0): a peak of 3 at once. With the wait cut
  to 0.01 s at 1 + 1, `topic_theme_clusters`' publish failed the same way.

Two more defects the probe showed:

- `rows_inputs.put_meta` (the delta cursor, after a published run) runs on the event-loop thread
  (`_publish_rows`, after the `to_thread` publish). A pool wait there stalls every co-running
  enricher's awaits for as long as the wait.
- `leases.acquire` sets each lease's expiry to now + 10 min (`leases._take`). `_publish` refreshes
  it only with `leases.heartbeat` as the first statement of the publish transaction, after that
  transaction's checkout. A wait for the connection counts against the TTL: past 10 min the
  heartbeat raises `LeaseLost` and the publish fails.

Under `PODCAST_CORPUS_WRITE_STRICT` a failed publish raises `SyncFailed` out of `asyncio.gather`:
the executor marks the run failed, and a failure in the episode phase skips the corpus phase.

## Stopgap (config, not this plan)

Infra main `da9e565` sets the nightly job's pool to 4 + 2 with `PODCAST_DB_POOL_TIMEOUT_S=300`.
On the fixture: passed, peak 2-3, longest pipeline wait 0.009 s. `pipeline_rw` has a connection
limit of 10, so the pool cannot simply grow to the 10 publishes.

## Plan

1. **Bound the publishes.** One publish semaphore per executor, sized from the pipeline pool
   (`pool_size + max_overflow`), taken in `_publish_rows`
   around the `to_thread` call. Publishes then queue in the executor, where a wait costs
   nothing, instead of in the pool, where it times out.
2. **`put_meta` off the loop.** Run it in the same `to_thread` call as the publish, under the same
   semaphore slot, so the loop thread never checks out a `pipeline_rw` connection.
3. **The lease does not expire while a publish waits.**
   - In `_publish`, check out one connection first. On that same connection, take the leases in
     their own short transaction and commit, then begin the publish transaction, then release.
     `leases.acquire` and `leases.release` take an engine today and check out their own
     connection, so they need a form that takes the connection.
   - The acquire must not take a second checkout. If it did, each publish would hold two
     connections. With the semaphore sized `pool_size + max_overflow`, two publishes holding one
     each and waiting for a second would starve the pool, the same timeout this plan removes.
   - Alternatively, wrap the wait in `leases.kept_alive`. Its beats use their own `NullPool`
     engine, outside the pool. Decide which when writing the code.
4. **Tests, red first.**
   - The nightly files-vs-rows test with the pipeline pool at 1 + 1 and
     `PODCAST_DB_POOL_TIMEOUT_S=0.01` must pass; on today's code it fails.
   - A unit test that the publish semaphore bounds concurrent `publish_after_run` calls to its
     size.
   - A test that `put_meta` is never called on the loop thread.
   - A lease test where the wait exceeds a short TTL and the publish still lands.
   - A publish never holds two `pipeline_rw` checkouts: the most connections any one thread holds
     from that pool at once, counted by checkout and check-in events over the nightly test, is
     asserted to be 1.
5. **Then return the nightly's pool to 1 + 1** (the CRFC-005 §7 budget), and drop the longer wait,
   only once a prod nightly under the new code has been measured: its peak pipeline checkouts and
   each enricher's publish duration. Until that measurement exists, the stopgap stays.

## Not covered

- Prod's publish durations, and how many publishes overlap in a prod-sized nightly: not measured.
  Prod's logs carry them (lease acquired to `enrichment rows: <id> published`, per enricher).
- The `corpus_ro` pool (2 + 2) also reached its cap on the fixture (rows_inputs `kg_doc`/`gi_doc`
  and `served_rows` reads from four threads; longest wait 1.7 s). Those reads run inside the
  tier semaphores, whose sum (13) is still above that pool. Out of scope here; it needs its own
  measurement.
- Whether the nightly runs beside another pipeline job: API-queued jobs are capped at 1 per corpus
  (`server/jobs.py` `max_concurrent_jobs`). Prod's operator YAML and environment decide the cap.
