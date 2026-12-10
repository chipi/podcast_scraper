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
`row41-memory-budget-20261202.md`). The three largest children together are 1,055 MB; all six
1,539 MB. The default cap is **3**, until the re-bench measures the parent and the children
together at caps 2, 3 and 6 and the peak is set against the nightly's.

## Constraint 3: news_connection's 59 vs 60

To be settled before the re-bench (in progress): whether the storyline build it reads differs
between runs from the same state (nondeterminism), or carries state from the run before it (the
storyline registry is read from the previous build by design).

## Not covered yet

- The parent's RSS during the corpus phase on prod, and the corpus_ro use of the other services at
  the nightly's hour.
- The web pair (person_web, org_web) stays in-process; their I/O waits are not the GIL's problem,
  but they share the parent with the publishes.
- Whether any corpus enricher depends on in-process state the parent built (a cache primed by an
  earlier enricher): the re-bench compares every enricher's records against the in-process run.
