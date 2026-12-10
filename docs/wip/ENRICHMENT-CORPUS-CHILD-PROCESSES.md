# Corpus enrichers in child processes

Batch 3 item 11. The design, written before the code (database, 2026-12-10). The measurements it
rests on are below; the numbers still to measure are named as such.

## Why

Prod's run b333828f (2026-12-10) ran its corpus enrichers on `asyncio.to_thread` workers in one
process: at most 1.04 cores, 0.29 on average, guest_coappearance and grounding_rate past their
300 s caps. `asyncio.wait_for`'s timeout leaves the thread running, so a timed-out enricher keeps
its CPU and its connection until it ends on its own.

Bench on a rehearsal clone (3,624 bundles, rows mode, public a125528d8, caps 3600 s, the web pair
off; load 17-22 on 32 cores from other work; one run per mode):

| Enricher | alone (ms) | six as threads, one process | six processes at once |
| --- | ---: | ---: | ---: |
| guest_coappearance | 56,842 | 152,719 | 61,005 |
| temporal_velocity | 26,669 | 172,630 | 21,667 |
| grounding_rate | 50,786 | 153,013 | 62,678 |
| topic_cooccurrence_corpus | 5,791 | 153,582 | 10,981 |
| topic_theme_clusters | 11,072 | 18,973 | 13,732 |
| news_connection | 8,154 | 8,105 | 11,686 |
| whole set, wall | 304.3 s (sum) | 245.9 s, 0.75 cores | 77.3 s, 2.03 cores |

In one process the CPU-bound enrichers take 3-26x their time alone. Not profiled; the shape fits
the threads waiting on one interpreter lock.

## Design

1. **What moves.** Only the run of a corpus-scope enricher of the deterministic tier
   (`enricher.enrich` or `enrich_incremental`). The executor keeps everything else: ordering
   (`_dependencies`), retries, circuit, events, metrics, and the publish (`_publish_rows`, its
   semaphore and its `pipeline_rw` pool). Episode-scope enrichers and the web, ML and LLM tiers
   stay in-process.
2. **How.** A `python -m podcast_scraper.enrichment.child` process per enricher run, in its own
   process group (`start_new_session=True`). The parent sends the enricher id, its config, the
   corpus root, the bundles (small dataclasses of paths and ids), the delta for an incremental
   run and the run context's fields over stdin; the child sends back the `EnricherResult` over
   stdout. Logs go to stderr, which the parent passes through.
3. **Fallback.** If the child cannot start (no interpreter, an import error before it reads its
   input), the run fails with that error. It does not fall back to a thread: a silent fallback
   would bring back the stall this removes, with no signal.
4. **Cap and cancel.** The hard cap (`expected_duration_s`) and a cancel kill the child's process
   group: SIGTERM, then SIGKILL after a grace period. The child's connections set
   `client_connection_check_interval`, so Postgres ends a statement whose client is gone within
   that interval instead of running it to completion. A test proves both: no child process and
   no backend with the child's application name left after a cap.

## Constraint 1: connections

Prod's limits (infra `infra/postgres/roles.sql` at b003bef1b): `max_connections` 60;
`pipeline_rw` 10, `corpus_ro` 24, `player_rw` 14, `operator_rw` 6, `migrator` 2.

- **pipeline_rw: 0 per child.** The child does not publish and opens no `pipeline_rw` engine. If
  any of its code asks for one, it fails, and a test proves it. The parent's pool is unchanged
  (4 + 2 on pipeline-llm, infra `docker-compose.podcast-db.yml` at b003bef1b), so this change adds nothing to `pipeline_rw`.
- **corpus_ro: 1 per child.** The child's pool is 1 + 0
  (`PODCAST_DB_CORPUS_POOL_SIZE=1`, `PODCAST_DB_CORPUS_MAX_OVERFLOW=0`), opened lazily. Its
  `application_name` is `enrich-child:<enricher id>`, so `pg_stat_activity` counts them.
- **The cap.** `PODCAST_ENRICH_CHILD_PROCESSES` children at most at once (default below), on top
  of the tier semaphore. corpus_ro used by an enrichment run is at most
  `parent pool + cap`: pipeline-llm's corpus_ro pool is 1 + 1 (same file), so with cap 3 that
  is 5 of 24. What else holds corpus_ro on prod at
  the nightly's hour is the budget infra and prod are measuring; the cap is the knob for it.

## Constraint 2: memory

Peak RSS per process in the six-processes run (each process discovered its own bundles, so these
are whole processes, as a child would be):

| Child | Peak RSS |
| --- | ---: |
| temporal_velocity | 632 MB |
| topic_theme_clusters | 225 MB |
| news_connection | 198 MB |
| topic_cooccurrence_corpus | 192 MB |
| guest_coappearance | 147 MB |
| grounding_rate | 145 MB |

pipeline-llm runs under 6 GB (8 GB with swap); its 7-day peak was 4,492 MiB (database,
`row41-memory-budget-20261202.md`), which leaves 1,652 MiB under the limit.

## The re-bench: the parent and its children together

One CLI run of the six enrichers per mode, each mode on its own copy of one pristine clone of the
rehearsal snapshot (the storyline build carries state between runs, so every mode starts from the
same state), public 4f9e75aa8, 2026-12-10. Wall and CPU (parent and children) from the run;
peak RSS is the process tree's sum and connections are `pg_stat_activity` rows of the clone, both
sampled every 0.5 s. The load is the X3's 1-minute load average when the mode started (14 cores;
other sessions' work).

| Children | Start (UTC) | Load | Wall | CPU | Peak tree RSS | Processes | Connections |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (in-process) | 19:05:44 | 5.96 | 228.3 s | 143.6 s | 731 MB | 2 | 5 |
| 2 | 19:12:17 | 11.97 | 174.6 s | 97.7 s | 790 MB | 4 | 4 |
| 3 | 19:17:31 | 12.07 | 137.5 s | 131.9 s | 935 MB | 5 | 5 |
| 6 | 19:21:38 | 17.40 | 106.0 s | 126.3 s | 1,173 MB | 6 | 6 |

Each enricher's own time (ms) and records:

| Enricher | 0 | 2 | 3 | 6 | Records (every mode) |
| --- | ---: | ---: | ---: | ---: | ---: |
| temporal_velocity | 129,389 | 14,396 | 24,379 | 20,744 | 3,467 |
| guest_coappearance | 115,203 | 50,364 | 58,549 | 52,420 | 3,187 |
| grounding_rate | 115,190 | 42,380 | 58,549 | 52,395 | 3,622 |
| topic_cooccurrence_corpus | 112,786 | 6,459 | 8,413 | 9,443 | 10,324 |
| topic_theme_clusters | 16,913 | 9,793 | 10,730 | 12,419 | 117 |
| news_connection | 11,159 | 11,230 | 11,364 | 11,103 | 59 |

- **Same outputs.** Five enrichers' published outputs have the same md5 in every mode
  (`signatures.sql`; temporal_velocity's 3,468 output rows among them). topic_theme_clusters'
  differs in every mode because its member strengths decay by the wall clock (x0.85 per 30 days,
  Common `storyline_registry.py:49`, `:130`): two in-process runs and a child run on fresh copies
  have the same membership in all 117 clusters, no difference outside `registry`, `id_history`
  and `strength`, and each later strength is the earlier one times the decay for the measured
  `as_of` gap (237.8 s, 458.8 s, 221.0 s) within the 4-decimal rounding (one value per pair
  0.000105 against 0.0001). The signature now leaves `strength` out: on those three runs it is
  one md5 (`4a04cca4…`) where the old one gave three.
- **Connections.** Each child's application name shows one client backend. In the 3-children
  run one sample counted two for news_connection: a probe of that child alone (three runs,
  `pg_stat_activity` every 0.05 s with `backend_type` and `leader_pid`) shows one client backend
  for the whole run and Postgres parallel workers led by it (2 during the `item_nodes` read, 1
  during `decided_names`; `max_parallel_workers_per_gather` 2 on the bench server). Parallel
  workers are background workers (`max_worker_processes`, 8), not client connections.
- **Memory.** The tree's peak grows with the cap: +59 MB at 2, +204 MB at 3, +442 MB at 6 over
  in-process, while the largest process falls from 713 MB to 606 MB (the parent no longer holds
  the enrichers' work).

**The default cap stays 3.** It takes the run from 228 s to 138 s here, and the enrichers that
starve in-process (temporal_velocity 129 s alone in the parent, 24 s in a child) are the
reason for the change. It adds about 200 MB to the tree, under the 1,652 MiB left below
pipeline-llm's limit after its 7-day peak, and uses 1 + 1 + 3 = 5 of corpus_ro's 24. Six
children were faster again (106 s) but add 442 MB and 8 corpus_ro connections, and that run had
the highest load, so how much of its gain is the cap is not separable here. The setting is the
knob when prod's own measure says otherwise.

## Constraint 3: news_connection's 59 vs 60

Settled before the re-bench: two fresh clones of the same snapshot give byte-identical storylines
at every step, so the storyline build is deterministic for a given starting state. The 59 is the
first run from the rehearsal state; every later run gives 60, because a run changes the registry
the next one reads: between the first run and the second, `topic:compute-efficiency` moved from
recursive-self-improvement to reward-hacking and moat-discovery gained an item. From the second run
on, membership is stable and only `news_scores` values move. In the re-bench every mode starts
from the same clone and every mode writes 59. That a re-run counts as new evidence in the
registry is its own batch 3 item (database, the operator and RFC-128's owner), not this one.

## Not covered

- **Prod.** The parent's RSS during the corpus phase on prod, the corpus_ro use of the other
  services at the nightly's hour, and the nightly's own cores and load: the bench is the X3 at
  load 6 to 17, a clone, and the CLI's corpus-only run, not the nightly's job.
- **The comparison between modes is confounded by load.** The in-process mode had the lowest load
  and was still the slowest; the gains beyond 3 children are not separable from the load.
- **Role connection limits and parallel workers.** Whether a role's `CONNECTION LIMIT` counts its
  parallel workers is not checked here.
- **topic_theme_clusters' membership across the four re-bench modes** was not compared directly:
  those copies were dropped with their clones; the membership check is the separate three-run
  test above.
- **The web pair** (person_web, org_web) stays in-process; their I/O waits are not the GIL's
  problem, but they share the parent with the publishes.
- **The ML tier** is not in children; only the deterministic tier at corpus scope is.
