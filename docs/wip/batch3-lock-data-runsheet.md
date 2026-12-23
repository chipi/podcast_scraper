# Batch 3 lock: the data run-sheet for prod (draft)

Drafted 2026-12-12 by ingestion, on database's request; revised the same day with database's
rulings. This is what prod runs after the batch 3 deploy, in registry order: step 0, 0068, the
projection build then 0070, 0071 (then publishers.yaml, 9b), 0072, 0073, 0074, 0075, 0076, 0077,
0078, 0079, 0080, the derived steps once after 0080 (§4), then 0069 through the first nightly.
0079 and 0080 joined on 2026-12-13 (database).

- **Sources.** Every fact comes from one of these, cited at the point of use:
  - a change record (`docs/wip/changes/<id>.md`; Public's, except 0074 and 0076, which are in
    Common);
  - database's `docs/wip/batch3-list.md` section C ("DB-plan") and database's rulings of
    2026-12-12 ("ruling");
  - the code, at Public batch-3/public (this commit's parent and this commit), Common
    batch-3/common 8f161615 and infra main 8655186e7.
- **Gaps.** Where a source is silent, the sheet says **NOT STATED**. It does not fill the gap.
- **Integers.** Each expected integer names the clone it was measured on. Every clone is a copy
  of prod's 2026-12-11 dump (§0.3). Prod's own numbers come from the lock's measurement on a
  fresh dump; none is predicted here.
- **Status.** A draft. Nothing here is a go. Every step runs on the operator's go in prod's chat
  (DB-plan C, "each on its own go").

## 0. Before step 1

### 0.1 Where every step runs

Rows migrations, the projection build and the snapshots run in the profile-only one-shot
`corpus-cutover` (infra `infra/podcast-scraper/compose/docker-compose.podcast-db.yml:129-162`,
read at infra main 8655186e7). It has:

- the image `CL_IMAGE_COMMON_API` and `restart: "no"`;
- the migrator, corpus_ro and pipeline_rw URLs as secrets (`:142-146`, `:173-178`);
- the corpus at `/app/output`;
- `/srv/corpus-upgrade-snapshots` at `/app/upgrade-snapshots` (`:152-156`).

No command is committed (database, from infra). The form, with the compose file list that
`scripts/ops/prod_health_lib.sh:39-46` builds:

```bash
cd /srv/podcast-scraper
CUT=(docker compose --env-file .env
     -f compose/docker-compose.stack.yml -f compose/docker-compose.prod.yml
     -f compose/docker-compose.vps-prod.yml -f compose/docker-compose.secrets.yml
     -f compose/docker-compose.podcast-db.yml
     --profile cutover run --rm corpus-cutover)
"${CUT[@]}" python -m podcast_scraper.cli <args>
```

- **The two conditional files.** `prod_health_lib.sh` adds `docker-compose.secrets.yml` only
  when `/dev/shm/podcast-secrets` exists, and `docker-compose.podcast-db.yml` only when `.env`
  holds `CONTROL_DB=1`. I did not check either on the box.
- **Files the steps read or write** (reply snapshots, accept files, 0077's reply file) go under
  the host's `/srv/corpus-upgrade-snapshots/`, which the container sees as
  `/app/upgrade-snapshots/`. The service starts as root and drops to `podcast` (`:159`). Whether
  that user can read a file placed there by `deploy`: not checked.

Every command below is `"${CUT[@]}" …` unless it says otherwise.

### 0.2 Step 0: the corpus schema is at head

- **Who applies it.** corpus_0035 (0070's table) to corpus_0037 are applied by the first of
  Player's or operator's deploys, through its `db-migrate` one-shot (database, from infra:
  `docker-compose.player-db.yml:26-28`, `db upgrade --plane player`, which also migrates
  corpus; `docker-compose.operator-db.yml:20-22`). The control plane never migrates
  (database, from infra `prod.yml:315-326`). I did not read those three files myself.
- **From 0033.** Prod's corpus is at `corpus_0033_reimport_storage` (infra read the box
  read-only, on the operator's go, relayed by database 2026-12-12). The lock moves it through
  `corpus_0034_audience`, `corpus_0035_entity_type_counts`, `corpus_0036_operations_readers`
  and `corpus_0037_segments_commercial`, so step 0's expected head is corpus_0037.
  *Corrected 2026-12-13:* this said corpus_0035; corpus_0036 (item 46) and corpus_0037 (the
  commercial segments' index, database's ruling 2026-12-13) came after it.
  *Corrected 2026-12-19:* the head becomes `corpus_0038_documents_retired`, the marker table
  0084 writes and the document writers read (database's ruling, 2026-12-19, 0084 record). It
  landed on the lock with 0084's merge (6430559ac), so the head is corpus_0038, and the pins below
  carry it. The outcome rebuild (§2) brought its copy from corpus_0033 to corpus_0038 before 0068.
- **Images.** Either Player's or operator's `db-migrate` may run first:
  - Player's runs `CL_IMAGE_PLAYER_API`;
  - operator's runs the Common API image.

  So both Player's Public pin and Common's `PUBLIC_REF` must carry corpus_0034 to corpus_0037.
  Both pins are database's at the lock (ruling).
- **Step 0 runs only inside the release deploy** (database's finding on rhx, 2026-12-19). A plane
  still on the old image cannot start once the schema is past its code: on rhx, after step 0,
  Player's and operator's `db-migrate` at 0f6f37c stopped with "Can't locate revision identified
  by 'corpus_0037_segments_commercial'" (infra), and those planes stayed down. So step 0 is never
  applied by hand ahead of the deploy. The new release's own `db-migrate` applies it, and every
  plane that restarts after it runs code that knows corpus_0037.
  - **The window left:** from the first plane's `db-migrate` to the last plane's deploy (they
    deploy in parallel, minutes). A plane of the old release that restarts inside it (OOM, a host
    reboot) fails its `db-migrate` and stays down.
  - **Recovery:** deploy the new release to that plane. Never downgrade the schema.
  - **Migrator connections in step 0** (from the code and chipi/infra at 623bb9e, not
    observed). Prod's migrator limit is 2.
    - Player's and operator's `db-migrate` each run `db upgrade` as the migrator
      (`docker-compose.player-db.yml:17-28`, `docker-compose.operator-db.yml:16-27`). That is
      one engine, used one connection at a time: `migrate.py:275-276`, `:345`. The lock-wait
      message at `:317` reuses the pooled connection after the failed attempt's has closed. No
      lease, so no keep-alive thread.
    - After each plane's `db-migrate` completes, its `db-grants` (psql) connects once as the
      migrator (`depends_on: service_completed_successfully`).
    - Run in parallel, the most at once is 2: both `db-migrate`, or one `db-migrate` and the
      other plane's `db-grants`, or both `db-grants`. That fits only with nothing else connected
      as the migrator. The second `db-migrate` waits on the schema's advisory lock while
      holding its connection, which is still 2.
    - The control plane never migrates. No other compose service carries the migrator secret
      (grep of `podcast_database_url_migrator` in that compose directory).
    - **Before the release deploy:** `pg_stat_activity` shows no `migrator` session. A third
      session makes one plane's `db-migrate` fail to connect, so that plane stays down until it
      is run again (the recovery above).
  - Why not the other way (step 0 ahead, then a held window): it leaves every old plane one
    restart from down for as long as the hold lasts, and the release deploy is the recovery anyway.
- **How long, and what it locks** (measured 2026-12-12, `dumpcmp/time_upgrade.py` in
  ingestion's scratchpad):
  - The copy: a TEMPLATE copy of c0069_base (prod's 12-11 state, §0.3), taken down to corpus_0033
    with alembic's downgrade, then `migrate.upgrade_corpus` (the corpus half of `db upgrade`),
    then dropped.
  - Wall time 0.037 s. `schema_history`: corpus_0034 20 ms, corpus_0035 6 ms.
  - The two clones' own 0034 rows, from 2026-12-11, read 9 ms (m0068_measure) and 12 ms
    (c0069_base).
  - **No table rewrite:** the relfilenodes of `content_items`, `sources`, `entities` and
    `projection_builds` are equal before and after. 0034 adds a column with a constant default
    (catalog-only since PostgreSQL 11), sets a new default, and adds a CHECK constraint whose
    validation scans the 6,876 items and 100 sources. Afterwards all 6,876 items read `public`.
  - **Locks** (from PostgreSQL's rules, not observed on a busy database):
    - `ADD COLUMN` and `ADD CONSTRAINT` take ACCESS EXCLUSIVE on `content_items` and `sources`;
    - 0035's foreign keys take SHARE ROW EXCLUSIVE on `entities` and `projection_builds`;
    - all are held until the corpus transaction commits, because `_upgrade_schema` runs a
      schema's revisions in one transaction (`migrate.py:253-275`), under the schema's
      advisory lock.
  - **The lock wait limit** (operator's yes, batch 3; Public `db/migrate.py`, this branch).
    `db upgrade` keeps `statement_timeout=0` and the schema's advisory lock. Inside each schema's
    transaction, after that lock, it sets `lock_timeout` to 3 s (`LOCK_TIMEOUT_MS`).
    - An `ALTER TABLE` that waits that long behind an open transaction on `content_items` or
      `sources` (an old API's long read) rolls the schema's run back and tries again after 2,
      4, 8, 16 and 32 s: six attempts, about 80 s at most.
    - After the last attempt it exits 1, printing each session that holds a lock on the
      schema's tables: pid, application_name, query start and state, as far as the role can read
      them. Nothing of that schema is applied.
    - Why 3 s: readers queue behind a waiting `ALTER`, and 3 s is under the corpus reads' 5 s
      statement timeout. Why 80 s: it outlasts the 60 s idle-in-transaction timeout.
    - On the idle copy there was nothing to wait for. A prod exit 1 here means: read the named
      holder, and run `db-migrate` again once it is gone.
  - **corpus_0037** (measured 2026-12-13 on c_ci88, a TEMPLATE copy of c_mv_b, through
    `migrate._upgrade_schema`, warm cache): the partial index on `segments` builds in
    0.29-0.31 s under a SHARE lock on `segments` and its 16 partitions. An insert loop beside it
    waited at most 0.278 s; a read loop never waited (worst 0.001 s). corpus_0036 was not timed.
    c_ci88's segment count is not recorded beside the timing, and c_ci88 no longer exists, so
    it is unknown. Prod holds 6.44M segments; its build time, and so its SHARE window, are
    unmeasured (database, 2026-12-19).
  - **corpus_0037 and a running nightly** (from the code, not observed; the fable review's
    question, database's ruling 2026-12-14). The nightly and enrich need not stop for step 0:
    1. Prod is at corpus_0033, so 0034 to 0037 run in one transaction. 0034's `ADD COLUMN` takes
       ACCESS EXCLUSIVE on `content_items` and `sources` and holds it to commit, before 0037 asks
       for SHARE on `segments`.
    2. Public writes `segments` only inside `corpus_writer.sync_documents` (the insert and
       `_clear_cut_rows`' delete) and in `db import` (`importers/corpus_documents.py`). In the
       nightly's per-item transaction (`sync_rows`), `ensure_source` and `upsert_item` write
       `sources` and `content_items` before `sync_documents` touches `segments`.
    3. So a transaction holding ROW EXCLUSIVE on a segments partition holds it on `content_items`
       too: 0034 waits for it (the lock wait limit above), and once 0034 holds its lock no new
       writer gets past `upsert_item`. When 0037 runs, no writer holds `segments`. Enrich writes
       no `segments`; its reads take ACCESS SHARE, which SHARE does not block.

    **Run alone** (a schema already at corpus_0036), 0037 waits for the per-item transaction in
    flight on each attempt, and exits 1 only if writers keep it past 3 s on all six; per-item
    transaction length on prod is not measured. `CREATE INDEX CONCURRENTLY` is no drop-in:
    PostgreSQL does not build one on a partitioned table (it takes `ON ONLY` on the parent,
    `CONCURRENTLY` per partition, then `ATTACH PARTITION`), and `CONCURRENTLY` cannot run inside
    the transaction `_upgrade_schema` opens. Not read: Common's `artifact_rows` GI hook (its
    docstring in Public says it writes evidence, not segments) and the order of `db import`'s
    statements, which nothing here runs at the lock.
  - **Not measured:** the wait on prod's live tables, the `shared` and plane schemas' own
    upgrades, and the control plane's 600 s start budget against the two planes' migrate
    order.
- **The check, read-only as corpus_ro:** `"${CUT[@]}" python -m podcast_scraper.cli db check`.
  It exits 0 at head or ahead, and 2 when behind or at an unknown revision
  (`db/cli_handlers.py:10-12`). Or, as monitor: `select version_num from
  corpus.alembic_version`, which must be `corpus_0037_segments_commercial`.
- **No rows step runs until it passes.**
- **(a) What a schema behind head does to the services**, from Public's code:
  - Every Public server with a corpus_ro URL opens the corpus engine at startup
    (`server/app.py:182-186`). That raises `DatabaseNotReady` when the corpus schema is behind
    head (`db/engines.py:262-283`, `:212-216`). So the control-plane API, Player's API and
    operator's API on the batch 3 image each fail to start until corpus_0037 is applied.
  - A pipeline job's `pipeline_rw` engine refuses the same way (`engines.py:300-312`).
  - An old image facing a schema ahead of it logs a warning and starts (`engines.py:203-211`).
  - Seen live on 2026-12-12: 0077's snapshot command against c0073_dry (at corpus_0034)
    stopped with `DatabaseNotReady: schema 'corpus' is at revision corpus_0034_audience,
    behind head corpus_0035_entity_type_counts`.
  - **NOT STATED:** what deploy-all-prod does with a control-plane container that fails to
    start while Player's and operator's `db-migrate` have not yet run (they deploy in parallel,
    per database): its restart policy, health gate and retry. Infra's.
  - The missing `entity_type_counts` table is the same gate: a schema behind head. No reader
    reads the table yet (0070 record §1).

### 0.3 m0068_measure and c0069_base are the same prod state

Measured 2026-12-12, read-only (`dumpcmp/fp.sql`, `dumpcmp/runs.sql` in ingestion's
scratchpad). m0068_measure is on the port-32784 test server, 5,596,231,359 bytes; c0069_base is
on port 32769, 5,592,561,343 bytes.

| Fingerprint | m0068_measure | c0069_base |
| --- | --- | --- |
| content_items: count, md5 of natural_id, title, served, published_at | 6,876, `116e543e…` | 6,876, `116e543e…` |
| content_items.type_attrs, md5 | `2e628534…` | `2e628534…` |
| segments: count, md5 of text and label | 6,167,168, `a7545615…` | 6,167,168, `a7545615…` |
| insights: count, md5 of ids | 171,691, `7b963849…` | 171,691, `7b963849…` |
| embeddings | 769,937 | 769,937 |
| corpus schema | corpus_0034_audience | corpus_0034_audience |
| migration_runs 2-11 (0055, 0063, 0066, prod's own) | identical, to the microsecond | identical |
| corpus_revision | 702 | 698 |

- **The revision difference** is m0068_measure's four 0068 runs after the dump: applies 16
  and 19, undos 18 and 20 (its runs 13-20). They leave 0068 `undone` and `type_attrs` equal.
- **Not shown:** the source dump file of c0069_base. I did not find its creation command.
  0068's record gives m0068_measure's dump as sha256 `603528847e…` (prod, 2026-12-11
  07:12-07:20Z). Equality is shown by content, not by the dump's sha.
- **How both reached corpus_0034** (prod is at 0033). Each clone's `corpus.schema_history`
  holds prod's own rows through corpus_0033: release 706b770, 2026-12-08 11:21:47Z. After that,
  one local row each (release none):
  - m0068_measure: 0034 at 2026-12-11 08:54:51Z, 9 ms. Its record §7 says it was brought to head
    with `db upgrade --plane player` because the CLI refused 0033. It also holds empty `shared`
    and `player` schemas.
  - c0069_base: 0034 at 2026-12-11 10:50:09Z, 12 ms. It has no `shared` or `player` schema, so it
    was a corpus-only upgrade. Which session ran it is not recorded in the table.
- **Does 0034 change a row the records measured? No.** It adds `audience` to `sources` and
  `content_items`, `'public'` on every existing row (6,876 of 6,876 on both clones), and touches
  no other column.
  - No batch 3 migration reads `audience`, nor does the projection build: `git grep audience`
    over m0068-m0077 in both repos and `db/projections.py` finds nothing.
  - Prod takes the same step at the deploy, before any data step. So the clones ran the data
    changes at prod's schema order, and the records' integers need no note.
- The chain clones (c0073_dry and its copies) are at corpus_0034, not at head. The lock's clone
  is brought to head before the chain (§2).

### 0.4 The write freeze, from the first `upgrade run` through §4 step 2 (added 2026-12-18)

**Why.** Three callers build outside this run sheet. In the window they can do two kinds of
harm:

- An identity or cluster build there ends the receipts undo early (§1, the design boundary). So
  does the nightly's own row writes: whole-row `content_items` receipts refuse once a row has
  changed.
- A write between §3.2's projections build and 0070 makes 0070 refuse (§3.2).

The callers:

1. **The nightly ingest.** It is the operator API's in-process cron (`server/scheduler.py`), a
   `scheduled_jobs` entry of kind `pipeline`, at 00:00 UTC (chipi/infra
   `docs/operations/SCHEDULED_JOBS.md`, "The nightly chain"). Its batch finalize runs
   `stage_hooks.corpus_indexed`, which ends in `projections.after_batch()`
   (`stage_hooks.py:381-393`), after Common's cluster hooks.
2. **The follow-up enrichment.** A job of kind `enrichment`, queued by the nightly. It refreshes
   identity (`enrichment/cli.py:455`), then calls `projections.after_batch()` (`:464`).
3. **`PUT /api/feeds/audience`.** A show's publish or unpublish. It runs `projections.after_batch()`
   after its response (`server/routes/feed_audience.py:112-117`). Admin only.

Until this step, nothing stopped them. §0.2 lets the nightly and enrich run through step 0 only
(:113-125). §1's projections rebuild makes a projections build in the window harmless to an undo.
It does nothing for the identity and cluster builds or the row writes above.

**The freeze, before §3.1:**

1. In the operator's Configuration tab (`GET`/`PUT /api/operator-config`,
   `server/routes/operator_config.py:122`, `:200`), set `enabled: false` on every
   `scheduled_jobs` entry of kind `pipeline` or `enrichment`. The PUT reloads the scheduler
   (`server/scheduler.py:1-6`). A disabled job is not scheduled (`:364-369`). Its state is
   dropped, and a missed slot is only reported as `pipeline_run.skipped`, never fired
   (`:478-484`), so re-enabling it fires nothing until its next slot.
2. Wait until `GET /api/jobs` (`server/routes/jobs.py:496`) shows no job running or queued. A
   nightly already running finishes first; the freeze starts when it has.
3. No show is published or unpublished until §4 step 2 ends. This is the operator's hold; no code
   enforces it.
4. After §4 step 2, set the entries back to `enabled: true`.

**No unreviewed build mid-lock** (database, 2026-12-19). The freeze is set before the lock's
first step, and it holds through the deliberate identity step (the replan the first build after the
chain makes: on a clone of rhx after 0081, 119 canonical moves and 110,062 to 113,597 clusters,
its own record, database's) and through §4's index step. The order (database, 2026-12-19): the
whole chain 0082 to 0084, then the deliberate identity step, then the reviewed-list identity
join, then §4. There is no twin migration (no 0085, by the operator's ruling): the twin repair
runs inside the identity step (§3.12c). It is lifted only after both. The
nightly runs every night at 00:00 UTC (infra); the first one after the operator's go is the one
to stop. The prod action (the Configuration tab PUT above) is the operator's, at the lock's
deploy step. The reason it matters now: prod's nightly identity build has failed with `LeaseLost`
on 12-17, 12-18 and 12-19 (database, from prod's logs), so prod's ledger is still build 8 of
12-16. Under batch 3's fix, the first nightly would otherwise publish that replan unreviewed.

**The check that it holds:**

- **Before §3.1:**
  - `GET /api/scheduled-jobs` (`server/routes/scheduled_jobs.py:38-75`) lists every `pipeline` and
    `enrichment` job with `enabled: false` and `next_run_at` null, and `scheduler_running`
    either way.
  - `GET /api/jobs` lists none running or queued.
  - As `corpus_ro`, `select count(*) from pg_stat_activity where usename = 'migrator'` is 0:
    the chain needs both of the role's 2 connections (§1, "Both migrator connections"). The same
    check runs before every `upgrade run` and every undo of the chain.
- **Before each undo, and at the start of §4 step 2,** as `corpus_ro`. `T0` is the start of the
  lock's first apply:
  `select min(started_at) from corpus.migration_runs where natural_id = '0068_summaries_from_stored_replies' and kind = 'apply'`.
  - `select count(*) from corpus.identity_builds where built_at > :t0` must be 0.
  - The same for `corpus.cluster_builds` must be 0.
  - Every `corpus.projection_builds` row with `built_at > :t0` must be §3.2's build (note its id
    there) or one an undo built (`migration_runs.result->'projections'->>'built'` on its `undo`
    run). Any other row means a build got in.
  - `GET /api/jobs` again: none running or queued since T0.
- **What the check cannot see.** The projections keep two builds, and every undo deletes them
  all, so a build that got in can be gone by the time this runs. The jobs list and the identity
  and cluster checks are the evidence for the nightly and enrich. For the audience route, the
  only evidence is the operator's hold. Whether `scheduler_running` reflects a reload on prod has
  not been checked.

## 1. Mechanics every rows migration shares

- **Command.** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]
  [--yes] [--reply-snapshot DIR] [--accept-plan-diff FILE]` (`upgrade/cli_handlers.py:70-120`).
- **Role.** The migrator: `PODCAST_DATABASE_MIGRATOR_URL` (`db/settings.py:23`;
  `migrator_engine`, `db/engines.py:115-141`), a secret of `corpus-cutover`.
- **Both migrator connections, and nothing else as migrator.** The role's limit is 2 (prod
  parity). A run holds 1 (`migrator_engine`, `pool_size=1, max_overflow=0`) for the lease, the
  run record and the transaction. Its lease keep-alive opens a second, its own NullPool engine,
  for each 60 s beat (`leases.kept_alive`, `db/leases.py:198-237`). With any other migrator
  session open the beats fail. That is logged and retried 60 s later, not fatal: rhx 2026-12-19,
  0082's dry run (run 75), two refused beats, result `ok`. If beats fail for more than the
  10-minute TTL, the run's in-transaction final beat raises `LeaseLost` and nothing commits
  (`upgrade/rows.py:1139`). So before each run, `pg_stat_activity` shows no `migrator` session.
- **One migration per run.** `run --database` applies only the first pending registered rows
  migration (`cli_handlers.py:600-604`). Without a TTY it refuses unless given `--yes`
  (`_confirm_rows`, `cli_handlers.py:537-543`). `--reply-snapshot` goes to whichever migration
  is first pending (`cli_handlers.py:613-619`).
- **The outcome hook refuses (exit 3) before anything is written, a dry run included**
  (`rows.py:909-934`, `outcome_hook.py:128-149`), when:
  - there is no shipped outcome `<id>.json` with a GO verdict on clean code;
  - the migration is not first pending;
  - prod's applied set is not the clone's `applied_before`;
  - the installed code's digest is not the outcome's `code_digest`.
- **Shipped outcomes today:** Public `0051`, `0055`, `0063`, `0068`; Common up to `0066`. There
  are none for 0070-0077. Each is built at the lock (§2).
- **Other exit codes** (`cli_handlers.py:14-19`):

  | Exit | Meaning |
  | --- | --- |
  | 1 | refused, or `verify_rows` failed (rolled back) |
  | 4 | the plan differs from the clone's, not accepted |
  | 5 | the row scoreboard differs (applied; the undo is named) |
  | 6 | committed, an after-commit surface failed |

- **Undo.** `"${CUT[@]}" python -m podcast_scraper.cli upgrade undo --migration <id> [--dry-run]
  [--yes]` (`cli_handlers.py:140-145`, `653-669`).
  - It restores the receipts of the migration's last run, all or nothing. It refuses if any row
    has changed since (RFC-135 §4).
  - Outside the receipts it touches only the projections. It touches no search rows, enrichment
    outputs or files.
    - When a projections build exists, the undo deletes every build first (the projection tables
      cascade), restores the receipts, then builds and publishes one new build, all in its own
      transaction. This is `rows.undo_migration` and `_drop_projection_builds` (change record
      `undo_rebuilds_projections`, 2026-12-18).
    - Why: a build made after an apply counts the rows it inserted. On a copy of `c_mv_b`, 0073's
      undo failed on `entity_type_counts_entity_fkey` (entity 589444, which 0073 inserted and
      build 11 counted).
    - Readers see the previous build until the commit.
    - The time: one projections build per undo.
  - **The design boundary: identity and cluster builds** (database, 2026-12-18). They also
    reference `entities`, and the undo neither drops nor rebuilds them. The receipts undo ends at
    §4 step 2, the first identity build of the lock (below). After that, the rollback is the
    backup restore. §0.4's freeze keeps every other identity, cluster and projections build out of
    the window before it.
  - Undo runs in reverse order. That an undo of an earlier migration is refused after a later
    one rewrote the same rows is inferred from the all-or-nothing rule, not tested on these
    chains.
  - **The receipts undo ends at §4 step 2.** That step's identity build stamps
    `content_items.updated_at` on every item naming a renamed member (Common
    `corpus_identity.py` `_STAMP_RENAMED`), and rewrites `entities` and `insight_attribution`.
    0072, 0073, 0074, 0077, 0078 and 0080 hold whole-row `content_items` receipts, so after step
    2 their undo refuses ("changed since the apply") on any item the build touched. From step 2
    on, the chain's undo is the pre-lock pg_dump (§3.13's rollback for 0069). Found by the fable
    review of 2026-12-14; not measured on a clone.
- **Derived surfaces are manual.** `AFTER_COMMIT_SURFACES` and `IN_TRANSACTION_SURFACES` are
  empty (`rows.py:67,70`), so no migration here refreshes anything itself. The one exception is
  the undo's projections rebuild (above), which is the runner's, not a surface's.
- **Each apply bumps `corpus_revision`.** The published projection build is then behind the
  corpus (`projections.inputs_now`, `db/projections.py:634`).

## 2. Order, registration and outcomes

1. **Registry order** (DB-plan 9a, 9c; RFC-139 line 440): 0068, 0070, 0071, 0072, 0073, 0074,
   0075, 0076, 0077, 0078, 0079, 0080, 0081. `to_version` runs 2.8.18, 2.8.20-2.8.31; 2.8.19 is
   unused. 0078 joined on 2026-12-12 (batch 3 item 25, database's ruling); 0079 (2.8.29, item
   46's backfill) and 0080 (2.8.30, the host names) on 2026-12-13; 0081 (2.8.31, §3.12a) on
   2026-12-15. 0079 also comes after Common's m0062, which writes manifest files directly (0079
   record, header).
2. **One release, one PR at the lock** (ruling 1). All thirteen ship in the batch 3 release and
   register in one PR at the lock, in this order, so nothing crosses releases.
   - A Public migration registers in `upgrade/registry.py`, a Common one in
     `stages/extension.py`; both join one sorted list (`registry.get_migrations`).
   - Registered together, the first-pending rule orders them: each refuses until the one before
     it is applied (`rows.py:921-922`).
   - Today only 0068 is registered (Public `upgrade/registry.py:126`). 0076 was registered in
     Common from 4382d2b2 until b7ce3650; with Common installed it would have been first
     pending right after 0068.
   - **The registration plan** (database's ruling, 2026-12-16; nothing done yet):
     - **The order, with Common sorted in.** `get_migrations` joins Public's list with each
       extension's `corpus_migrations()`, refuses a number used twice and sorts by id. With
       Common installed it gives the list in item 1, Common's 0074 between 0073 and 0075 and its
       0076 between 0075 and 0077. Public registers ten: 0070, 0071, 0072, 0073, 0075, 0077,
       0078, 0079, 0080, 0081. Common registers 0074 and 0076.
     - **0069 is not a migration.** It is the identity build over every source type, run by the
       first nightly (§3.13). It registers nowhere. The `to_version` gaps in Public's list are
       2.8.19 (0069's number, unused), 2.8.24 (Common's 0074) and 2.8.26 (Common's 0076).
     - **Common does not register 0074 or 0076 yet.** `_MOVED_MIGRATIONS` in Common's
       `stages/extension.py` ends at m0066 on batch-3/common (ce6fc6e) and on review/fixes
       (d8bcc0e); both modules exist, unlisted (checked 2026-12-16). Registering them is
       Ingestion's, among its Common-side lock items on review/fixes.
     - **The registry edit is a gated 0068 revision, done at the lock.** The corpus change gate
       counts `upgrade/registry.py` in 0068's change: an edit on 2026-12-16 was refused, "record
       0068_summaries_from_stored_replies.md: step 4: the change was measured at
       2026-12-15T19:46+00:00; a revision needs a new prediction dated after it". So at the lock:
       a dated prediction in 0068's record, then a reviewer's acceptance, then the edit. It is
       not done before the lock, because every outcome is rebuilt there and an earlier edit would
       go stale.
     - **The order test**, Public's, in the same change:
       - a fake extension (`use_extensions`) gives stand-ins with ids 0074 and 0076 at 2.8.24 and
         2.8.26. The merged ids from 0068 on must equal item 1's list, and each `to_version`
         must increase strictly;
       - with no extension, Public's own ten must be in order, with the gaps above.
       - Public's tests cannot load the real Common: ADR-170's guard bars a Public file from
         naming it, and Public's CI has no Common. The same test with the real Common belongs
         in Common's repo.
     - **The landing test runs only after the outcomes are rebuilt** (item 3).
       `test_every_registered_migration_under_the_regime_is_allowed_to_land` checks every
       registered migration's record and outcome, so it is red for any entry whose outcome is
       stale or whose record is not through step 8 until then.
3. **Outcomes, at the lock** (ruling 2). The lock's measurement runs on a fresh prod dump, on one
   clone, in registry order. Each outcome is built there, its `applied_before` chaining to the
   last.
   - **How the gates run** (database, 2026-12-19, from the rhx rehearsal): each gate report is
     measured on the target database itself, in a transaction that is rolled back
     (`corpus_change_gate.py --database-url`, `rows.gate_report`), just before that migration's
     apply. No TEMPLATE clone is needed: prod's migrator has no CREATEDB (`migrator|f|f` on rhx
     as on prod).
   - The gate stamps the checkout's git commit, so it runs from a clean checkout of the lock
     branch. The apply runs in the image built from the same commit, so the code digests match.
   - The clone is brought to schema head first. The chain clones used so far are at
     corpus_0034 (§0.3).
   - Any code change inside a migration's import closure after its outcome is built stales that
     outcome.
   - **The rebuild runs after the last registration** (database, 2026-12-19).
     `upgrade/registry.py` is inside every migration's closure, through the parent package's
     `TYPE_CHECKING` import (`upgrade/__init__.py:30`), which `outcome_hook._imports` counts. So
     a registry edit stales every shipped outcome: registering 0082 staled 0079 to 0081's. 0083
     and 0084 register together, and only then are the outcomes rebuilt. The digest rule is
     left as is.
   - **The rebuild is the lock's last code commit** (database, 2026-12-19). On the lock every
     migration's closure reaches the whole registry: all twelve registered outcomes read the same
     tree digest, af6c5e6ef0c6 at 6430559ac. So any later change to a migration or a shared
     module, a review fix included, stales every outcome again and needs another rebuild.
   - **The rebuild writes each new outcome's sha256 into that record's §8.** The landing test
     also fails "step 8 does not name the outcome's sha256" for 0079, 0080, 0081 and 0082. That
     was red on the lock before 0084 merged (read at 2a5c391c1), so it is the lock's defect, open
     on the batch-3 list until the rebuild cures it. The landing test is green only when both
     kinds of finding are gone.
   - 0068's shipped outcome is stale: `code_digest` 50e5f019. The tree's digest was
     ef5d7ecc5b40 per 0077 record §7. At batch-3/public fc671b67a it is d7f2fff06baa:
     `test_every_registered_migration_under_the_regime_is_allowed_to_land`, the one failure of
     `test_change_gate.py` (62 passed), run 2026-12-12. At ca3972ef4 it is 630e2b5eb60b. A
     walk of every commit from fc671b67a (`rehearsal/digest_walk.sh`, ingestion's scratchpad)
     shows almost every code commit moves it, because its closure is wide: f00762903,
     b15dc619c, ad075b6e6, a8d04af7c, cd94b38ea, 944c7ba06, 3cdf250fc, 33c520917 each changed
     it. 0078 does not (630e2b5eb60b with and without it). The rebuild at the lock is the cure,
     not a fixed digest.
   - This line used to say "DB-plan A.1 covers the rebuild". No such text exists: database
     searched every `.md` under `/work/closelistening`, the lock worktree, its memory and its
     transcript on 2026-12-19, and found A.1 only cited, in this sheet and two others. Database's
     ruling of 2026-12-19 replaces it:
     1. **State:** one copy, `rhx_clone_rebuild`. Infra restores it from the prod dump of
        2026-12-18 that rhx `closelistening` came from, after confirming the file and its sha256.
        Its ledger must show none of 0068-0084 applied; if it shows any, stop and tell database.
     2. **Order:** the combined registry's order (Public's with Common's STAGES extension, as prod
        runs it), one at a time: 0068, 0070-0073, 0074 (Common), 0075, 0076 (Common), 0077-0084,
        16 migrations (printed 2026-12-19 with Public at a38f74ab8 and Common at f3a98052). Common's
        landing check at f3a98052 finds 0074 and 0076 stale. Both are gated and rebuilt like
        Public's, and the rebuild is done when both landing tests are green. For each one:
        - the gate, rolled back, then `build_outcome.py` from that gate report;
        - the gate's integers against the record's §7; any difference is a MISS and stops the
          rebuild before the next migration;
        - then apply and verify.
        Each migration is gated on exactly the state its predecessors leave.
     3. **Who:** Public runs it. Infra restores the copy, and drops it on the operator's go.
     4. **Migrator:** one session at a time, so 1 of the 2 slots stays free. Nothing else uses
        migrator on the copy or writes to it.
     5. **Records:** each new outcome's sha256 goes into its record's §8, with one line naming the
        copy, the lock commit and the gate time. The rebuild commit is the lock's last code
        commit. The landing test is green only when all 18 findings at a38f74ab8 are gone:
        - 12 stale outcomes;
        - 4 records whose §8 does not name the sha (0079-0082);
        - 0083 with no committed gate report;
        - 0084 with no `Verdict:` line in §8.
     6. **Common's half** (database, 2026-12-19). Common's digests change with Public's tree.
        At f3a98052, 0074's reads e12707d6080b with Public at the lock and 02c71dbed135 at
        PUBLIC_REF 0d568c0. So Common's outcomes are measured with Public at the lock's final code
        commit, and Common's PUBLIC_REF is re-pinned to that commit in the same Common commit as
        the outcomes. The re-pin moves from the chain's end to here. The last commits, in order:
        - Public's rebuild commit (the lock's last code commit);
        - then Common's outcomes plus the re-pin (the rehearsal's last code commit).
        Any later code change in either repo reopens both.
     7. **The digest gap:** Common's landing test sorts the closure by relative path (known gap
        14); the hook sorts by absolute path. At 0074's apply on the copy, check that the lock's
        hook accepts Common's outcome. If it refuses, the rebuild stops there and goes to database.
        No second outcome is built some other way.
   - **The rebuild as run** (Public, 2026-12-19T23:05Z to 2026-12-20T00:25Z, on `rhx_clone_rebuild`).
     - **The copy:** Infra restored prod's Postgres dump of 2026-12-18T20:31:56Z (`.dump.age`)
       (encrypted sha256 `2661f7e2…`, checked against its stored `.sha256`; plaintext
       `1dadfc23…`, 2,346,881,217 B), the file rhx `closelistening` came from. Its ledger ended at
       0066, `corpus_revision` 2220.
     - **How each step ran:**
       - Gates ran on the host from the clean lock checkout, rolled back. Common's migrations,
         and 0080, 0082, 0083 and 0084 (whose runs need Common's hooks), went through Common's gate
         wrapper with the lock on the path, so the stamped `code.sha` is the lock.
       - Applies ran in images built from the clean trees: `rhx-lock-public:4a0c6e0` and
         `rhx-lock-common:4a0c6e0-f3a9805`, with the committed outcomes mounted over the image's.
         Each was `upgrade run --database --to <version>` through the outcome hook, a dry run
         first. Only Infra's URL files were mounted; a scratch script swapped the database name
         in memory and refused `closelistening`. The corpus volume was mounted read-only.
       - One migrator session at a time: 0 migrator sessions read before every gate and apply.
     - **Between migrations, in this sheet's order.** Each of these also ran, or is accounted
       for:
       - step 0 (§0.2): corpus_0033 to corpus_0038 before 0068, as prod runs it inside the release
         deploy;
       - §3.2 step 1 before 0070: `db build-projections` as pipeline_rw, build 24, `analyzed 7`;
       - 0071's registry: prod's `4173d9aa…aef2`, taken from rhx's
         `publishers.yaml.bak-20261219-9b` and passed as `PODCAST_PUBLISHERS_FILE`;
       - 9b after 0071: a file, off the database, and not skipped. The rhx corpus volume holds the
         post-9b file (`9719f820…`), and every later apply read it;
       - 0077's reply snapshot: rhx's `rhx-snap/0077/snapshot`, the one rhx's 0077 apply used;
       - 0079's files: `/work/infra/rhx/corpus` (the volume's bind), the files of its §7 gate;
       - 0081's step 10: `orphan_ids5/7/8.sql` before the apply gave the same 2 entries and alias
         rows and 8,177 bridge sidecars; `orphan_ids5` after it, 0 entries;
       - §4 is not between migrations. §0.4's order puts it after the whole chain, the identity
         step and the reviewed-list join, so its header's "immediately after 0080" predates
         0081-0084. rhx did the same: no `corpus.embeddings` row after the dump, identity build
         still 8.
       - Nothing skipped.
     - **Results.** Every gate equals the committed report in every key, except the code, digest,
       time, clone and snapshot (`gatecmp.py`). The exceptions are listed below the table.

       | Migration | Gate rows | Plan | Outcome | Apply run |
       | --- | --- | --- | --- | --- |
       | 0068 | 54 | `1b28d432` | `c62c8a67` | 15 |
       | 0070 | 0 | `4f53cda1` | `9dfd875e` | 19 |
       | 0071 | 20 | `3da369e6` | `5dac655c` | 23 |
       | 0072 | 24,803 | `466ec418` | `ad91e5c8` | 27 |
       | 0073 | 203,281 | `52909f23` | `6d2cc09e` | 31 |
       | 0074 (Common) | 2,904 | `1f4a6a78` | `34abb729` | 35 |
       | 0075 | 728 | `19623a10` | `d346183a` | 39 |
       | 0076 (Common) | 2,282 | `b683666a` | `163f92be` | 43 |
       | 0077 | 6 | `01230105` | `518fccfe` | 47 |
       | 0078 | 331 | `2f33878c` | `2c3ea8a9` | 51 |
       | 0079 | 26,910 | `765216d4` | `37e547c8` | 55 |
       | 0080 | 87,919 | `8cc76cb8` | `2975495e` | 59 |
       | 0081 | 4 | `c1c4cc52` | `ee605a61` | 63 |
       | 0082 | 369,933 | `b850dc3f` | `bf1aa720` | 67 |
       | 0083 | 5,114 | `c56604ad` | `80c15eab` | 71 |
       | 0084 | 3,803 | `888523f8` | `da73b0ce` | 75 |

       - 0068 and 0071: `apply_message` names the input file's path; the counts and the registry
         sha in it are equal.
       - 0083: compared with its rhx gate after 0082 (never committed until now).
       - 0084: `applied_before` adds 0083.

       Each apply passed through the hook with its new outcome, verify ok. Public's digest is
       `ac154a04…`; Common's are 0074 `e12707d6…` and 0076 `ae6275b3…`.
     - **Gap 14:** 0074's apply in the image accepted the outcome built with relative-path
       sorting (digest `e12707d6…` both ways).
     - **Records:**
       - 0079, 0080, 0081 and 0082 now name their outcomes in §8.
       - 0083 and 0084 got a `Verdict:` line, with their conditions restated for the builder, as
         0082's was on 2026-12-19.
       - Builder slip: `build_outcome.py` wrote Common's outcome under the Public tree on the
         path. It was moved by `mv` with the sha equal before and after (0074 `34abb729…`, 0076
         `163f92be…`).
     - **Landing:** `cg.check_landing` COUNT=0 at 75fe2386b, and `test_change_gate.py`
       `63 passed`.
     - **Open:** Common's landing test at the final re-pin (item 6). Green for 0074 and 0076 shows
       the outcome-only lock commits moved no Common digest; red means re-gating both there.
     - **The re-pins:** Common's re-pin 744f8c22 (PUBLIC_REF → 0219b53c9) sits on top of the
       outcome commits 24c327ba (0074) and 1e88f985 (0076). It is not folded into them, because
       the records cite those two (database, 2026-12-20). The chain-end re-pin, to the lock commit
       that records the chain, is another Common commit of its own. Its landing test's result goes
       to database, not into this sheet: any lock commit after the pin moves the head past it.
   - **Commits held to land just before the outcome rebuild** (database's ruling, 2026-12-17):
     a change inside 0068's import closure lands right before the rebuild, so 0068 is not
     re-measured for it alone.
     - `item46-incident-label` (4674bae7c, pushed with no PR): a failed incident row's log names
       the feed and the incident's kind, batch 3 item 46's condition for the four per-feed
       handlers that keep `row_may_raise=False`. Why held: `db/operations_rows.py` is in 0068's
       import closure (580 modules, `outcome_hook.module_closure`), so it moves 0068's
       `code_digest`, and the landing test reads 0068's outcome as stale ("measured on code
       digest 077555c8db8a, the tree's is 80e1179a885b"). Its test, red first:
       `tests/unit/podcast_scraper/utils/test_corpus_incidents.py`, 4 passed on the branch. Item
       46 stays open until it lands.
     - `perf/og-episode-jpeg` (8515256b9, pushed with no PR): an episode's OG card over its art is
       a JPEG (q90, full chroma) instead of a PNG, walk finding 9. The largest card goes from
       2,973,484 to 577,276 bytes, no blur. Why held: `server/og/card.py`, `server/og/__init__.py`
       and `server/routes/app_og.py` are in 0068's import closure, so the landing test reads 0068's
       outcome as stale ("measured on code digest 077555c8db8a, the tree's is 998cad974631").
       Its tests: `tests/unit/podcast_scraper/server/test_og_card.py` and `test_app_og.py`, 52
       passed on the branch. Player's Share menu names the file `.png` and types it `image/png`
       whatever it fetched (`web/src/composables/shareCard.ts:17`, `:22`); it should take the
       type from the response.
4. **0075**: the operator ruled on C1 and C2 on 2026-12-12 (its record §5; §3.7 below), so its
   prod apply no longer waits on them (ruling 2 had held the apply, not the measurement).
5. **0069** is measured on the same chain with all ten applied, 0077 and 0078 included (its record §4,
   revised 2026-12-12). **0079 and 0080 change none of its moves** (measured 2026-12-13,
   database's request):
   - Two TEMPLATE copies of c_mv_b, both brought to corpus_0036. `c_mv_i80` then had 0079 (on
     the rehearsal files: 19,816 receipts, verify ok) and 0080 (88,190, verify ok) applied;
     `c_mv_i0`, the control, had neither. On each, the identity build alone ran as §4 step 2 runs
     it (`rehearsal/ident.py`, prod's feeds spec `33ea4273…`). The code was Public batch-3/public
     e7c6782c9 and Common batch-3/common af7054f (scratchpad `i80/`).
   - Both made 58 moves and 98,587 clusters. By (entity, from, to), the 58 equal clone B's
     measured 58 (§6.1) and each other, labels included (`i80/cmp.out`).
   - The build's report differs from B's in one figure: `attribution_rows` 131,508 → 131,193.
     That is 0080's 409 attribution rows removed and 94 added (0080 record §4). The control's
     report equals B's in full.
   - The identity build reads `item_nodes` and `item_entities` (Common
     `identity/db/corpus_identity.py:845`, `:999`), which 0080 writes in 58 items. On this state
     those writes move nothing.
6. **Rebuild 3** (Public, 2026-12-21, database's ruling after the operator chose the full fix):
   the fix to `db/transcript_segments.py`'s speaker readers (5fd3d0928) moves the code digest of
   all 16 migrations, so each is re-measured on `rhx_clone_rebuild3`. Infra made it from
   `rhx_tpl_1218`, the same 12-18 dump. The method is rebuild 2's, with three differences:
   - URLs come from Infra's per-copy files under `secrets/rebuild3/`, which name only that copy.
   - From 0079 on, the corpus is a frozen copy, `/home/marko/.cache/ptg/m/rebuild3/corpus-1605`
     (rhx's live corpus with the 9 feeds written after 2026-12-20T16:05:09Z removed), mounted
     read-only at `/app/output`, and 0079's gate reads it. The rehearsal's new feeds had made
     0079's gate read 25 more manifests on the live folder (0079 record §8).
   - For 0079 only, `cmp` passes a difference in `apply_message`'s folder path alone.
   Every plan equals rebuild 2's (`plan_sha256` per migration), with `gatecmp` `diff=0`
   everywhere else.
7. **The driver** (batch 4 item 11): [`batch3-lock-rebuild/`](batch3-lock-rebuild/README.md)
   holds the scripts that ran rebuilds 2 to 4, with paths, hosts and names read from a config
   file. Given rebuild 4's values, it builds the same chain, docker commands and file paths as
   the copy that ran rebuild 4 (16 migrations, 0 differences beyond the script renames). It has
   not run a rebuild in this form.

## 3. The steps

### 3.1 `0068_summaries_from_stored_replies` (Public, 2.8.18)

- **Record:** §10 (runbook), §7, §8 (GO WITH CONDITIONS). The outcome rebuild: §2 (database's ruling of 2026-12-19, which replaces
  the cited "DB-plan A.1"; no text by that name exists). DB-plan C.8 is cited too, and was not
  checked.
- **First:** step 0; 0068's outcome rebuilt at the lock (§2); prod's applied set exactly 0055,
  0063, 0066 (the outcome's `applied_before`); the reply snapshot re-made just before the apply
  (condition 1).
- **Commands** (record §10; paths under the snapshots mount, §0.1):
  1. `<pull.jsonl>` comes from `docs/wip/0068-measure/lf_census_pull_since.py`, start
     2026-10-01, run on the mini. It is copied to `/srv/corpus-upgrade-snapshots/0068/` on the
     box.
  2. As corpus_ro: `"${CUT[@]}" python -m podcast_scraper.cli upgrade reply-snapshot --replies
     /app/upgrade-snapshots/0068/pull.jsonl --out /app/upgrade-snapshots/0068/snapshot`. The
     dir is mode 700 and its files 600.
  3. `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --dry-run
     --reply-snapshot /app/upgrade-snapshots/0068/snapshot`.
     - Expect exit 4, with the plan's differences from the clone.
     - Allowed kinds: `prod_only`, `differs` (inputs_sha256 only), `clone_only` with its cause.
     - A `RowsRefused` is a stop.
  4. The accept JSON (`migration`, `outcome_sha256`, `operator_go`, entries of `meta, kind,
     fields, cause`), at `/app/upgrade-snapshots/0068/accept.json`.
  5. `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --yes --reply-snapshot
     /app/upgrade-snapshots/0068/snapshot --accept-plan-diff
     /app/upgrade-snapshots/0068/accept.json`. The record's line has no `--yes`, which a
     no-TTY run needs.
  6. The five landing lines in the record.
- **Verify:** "54 row(s) hold the whole summary, other keys unchanged".
- **Undo:** `upgrade undo --migration 0068_summaries_from_stored_replies`. Measured on
  m0068_measure: 54 of 54 rows byte-equal after the undo.
- **Expected, on m0068_measure** (gate 2026-12-11T09:20Z at da450b07c):
  - written: 54 items (26 podcast, 28 news), 54 receipts; `summary_bullets` 26,
    `summary_short` 6, `summary_text` 6; news `summary` 28; `already_new` 0; refusals 0;
  - snapshot omitted: 3,714 paths equal, 16 no row, 1 already new, 9 neither;
  - `plan_sha256` 1b28d432….
- **Derived:** the search index, once after 0080 (§4). DB-plan D.10's check after the first
  nightly stays: `search_after_nightly.sql`, 36 of 36.
- **Owner:** prod runs it; Public built it; database drives.

### 3.2 The projection build, then `0070_entity_type_counts` (Public, 2.8.20)

- **Record:** §1, §4, §6 and §10, which states the prod expectation (revised 2026-12-12).
  DB-plan 9a.
- **First:** step 0, since corpus_0035 creates the table; 0070's outcome built at the lock.
- **Commands:**
  1. As pipeline_rw: `"${CUT[@]}" python -m podcast_scraper.cli db build-projections`. It takes
     its own leases (`db/cli_handlers.py:50-52`).
     - **Check its printed stats show `analyzed 7` before step 2.** The build ANALYZEs its seven
       tables in its own transaction before it publishes (#2793, 2026-12-19). It refuses before
       writing anything when pipeline_rw lacks MAINTAIN on one of them.
     - Why: on rhx, 0070's gate started seconds after build 24 published, before autoanalyze. Its
       verify query ran 15 min on CPU and was cancelled. The same query took 0.13 s once the
       statistics existed, and the re-run gate took 6 s. The stale plan is the believed cause; it
       was not proven, because the cancelled session's plan cannot be read.
     - With code before #2793, run `ANALYZE corpus.entity_item_counts, corpus.entity_type_counts`
       as the migrator between steps 1 and 2.
  2. Immediately after: `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database
     [--dry-run]`.
  - The record states only the order (§10). The command lines are read from the code.
- **Refuses** with `RowsRefused` "build the projections first" when the published build's inputs
  are not `inputs_now` (`m0070_entity_type_counts.py:51-58`). Any write between the two commands
  makes 0070 refuse.
- **Verify:** for the published build, each entity's type rows sum to its `entity_item_counts`
  items and insights, and no type row names an entity without a counts row.
- **Undo:** `upgrade undo --migration 0070_entity_type_counts` deletes the inserted rows. The
  projection build is not undone.
- **Expected on prod: inserted 0** (record §10, ruling 3). The build on the deployed code writes
  the type rows itself, and m0070 counts them unchanged. Its verify still proves the invariant;
  0070 stays in the chain as that guarantee. Measured in the rehearsal (§6): after the build,
  inserted 0, unchanged 101,652, entities 97,592, verify ok.
  - On c0070_dry (type rows removed from a build): inserted 101,652; entities 97,592. That is not
    prod's number.
- **Derived:** none beyond the build.
- **Cost (the rehearsal, §6's table):** 48.5 s for the build before 0070 (build 10), and 52.5 s
  for the next one (build 11, then §4.2). Memory: not measured. Not measured on prod, nor on
  today's code. A re-time on the current code with memory runs when the X3's load allows, as an
  addition.
- **Owner:** the projection build's owner is routed by database (ruling 9).

### 3.3 `0071_source_publishers` (Public, 2.8.21), then 9b (publishers.yaml)

- **Record:** the runbook is §10 (Public, 29eeeee6b). Lines 19-23 are fixed: 0070 is 2.8.20, and
  2.8.19 is unused because 0069 is not a migration.
- **First:** registered and measured at the lock (DB-plan A.3a); prod's registry sha256
  `4173d9aa…aef2` (record §4). a35a84b35 exists on origin/batch-3/public, not on main.
- **Before the dry run** (record §10): check the host file's sha256 against `4173d9aa…aef2`.
- **Command:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]`,
  with no `-e`.
  - The env name is from `publishers.py:129-132`. Compose does not set it (infra `:135-141`), but
    Common's api image does: `ENV PODCAST_PUBLISHERS_FILE=/app/output/publishers.yaml` (Common
    main fc4ac74, `docker/api/Dockerfile:22`; checked).
  - `/app/output` is `corpus_data` (`podcast-db.yml:148`), bound to
    `/srv/podcast-scraper/corpus` (prod.yml:333-338, deploy-prod.yml:457; Public's citations).
  - A refusal that "names none of the stored sources" means the sample registry was read.
- **Verify:** every source holds the publisher the registry names, and every other source
  holds NULL.
- **Undo:** `upgrade undo --migration 0071_source_publishers`.
- **Expected, on m0068_measure** with `publishers.prod-20261211.yaml`: sources 100; set 20;
  cleared 0; unchanged 80; receipts 20.
- **The nightly writer** reads the same file (pipeline-llm Dockerfile:19), so it keeps what 0071
  sets until 9b.
- **9b, after 0071** (DB-plan 9b): replace prod's registry with Common
  `config/news/publishers.yaml` at b304ec21 (sha256 `9719f820…`), then record the new sha.
  Written by Public 2026-12-15 from the repos; the box facts below are from infra's read-only
  script, run unchanged by the prod session on the operator's go at 2026-12-15T17:51:46Z (nothing
  written).
  - **It changes no data.** Prod's copy (`publishers.prod-20261211.yaml`, sha256 `4173d9aa…aef2`)
    and b304ec21's differ in one comment line (line 18, Hacker News). Both load as 20 publishers
    and `load_registry` returns equal registries (`reg_eq.py`, Public's scratch, 2026-12-15). So
    0071's rows stay right, and no reader's result changes, including the api's per-process caches
    (`db/corpus_writer.py:731-739`, `kg/io.py:80-84`); no restart is needed for it.
  - **One file, two names.** The images read `PODCAST_PUBLISHERS_FILE=/app/output/publishers.yaml`
    (Common `docker/api/Dockerfile:22`, `docker/pipeline-llm/Dockerfile:19`). `/app/output` is
    `corpus_data`: in the control project a bind of `${PODCAST_CORPUS_HOST_PATH}` (infra
    `prod.yml:348-357`), `/srv/podcast-scraper/corpus` (0071 record), mounted read-write by
    pipeline-llm and corpus-cutover. The player and operator public projects mount the external
    volume `${PODCAST_CORPUS_VOLUME:-compose_corpus_data}` read-only (`player-public.yml:652-654`,
    `operator-public.yml:166-168`). No compose step or deploy workflow writes the file (infra,
    `git grep`, 2026-12-15).
  - **The box, read 2026-12-15T17:51:46Z (infra's script):** the two names are one file.
    `compose_corpus_data` is `driver=local` with `{"device":"/srv/podcast-scraper/corpus","o":"bind","type":"none"}`,
    and `PODCAST_CORPUS_VOLUME` is unset in the host `.env`, so the default name applies. Every
    running `/app/output` mount is that volume: compose-api-1 read-write; player-board-summarizer-1,
    player-digest-scheduler-1, player-mcp-1, operator-api-1 and player-api-1 read-only.
    pipeline-llm and corpus-cutover were not running, so their mounts were not observed; by compose
    (`prod.yml:297`, `podcast-db.yml:143`) they mount the same volume read-write.
    - The file: `owner=deploy(1000) group=docker(1000) mode=644 size=3935 mtime=2026-12-10 19:21:19Z`,
      sha256 `4173d9aa…aef2`, as expected. The folder: `deploy(1000):docker(1000) 755`.
    - Other copies under `/srv` to depth 4: one,
      `/srv/podcast-scraper/corpus/publishers.yaml.bak-20261210-item17` (3814 bytes, mtime
      2026-11-23 23:09:55Z, sha256 `f5ce7a23…3d828`), item 17's backup. It is not read by
      anything (`PODCAST_PUBLISHERS_FILE` names `publishers.yaml`); 9b leaves it.
    - Who can write it: `deploy` on the host (uid 1000, group docker); in containers, only
      compose-api-1 and the read-write jobs. `docker exec` there is root (`uid=0(root)`) while the
      serving process is uid 1000, so a write through `docker exec` needs `-u 1000:1000`.
  - **Box checks at the step, read-only:** the same script again. The file's sha256 is still
    `4173d9aa…aef2` and the volume is still that bind; any other answer: stop.
  - **Save:** as `deploy` on the host, in `/srv/podcast-scraper/corpus`:
    `cp -p publishers.yaml publishers.yaml.bak-<YYYYMMDD>-9b` (item 17's naming), and record both
    sha256s. No backup is taken before a deploy (infra); the nightly corpus snapshot is a daily
    copy, not this step's.
  - **Replace:** as `deploy` on the host (no `docker exec`): copy b304ec21's file to the box,
    check its sha256 starts `9719f820`, then `cat` it over `publishers.yaml`, so the inode, the
    `deploy:docker` owner and mode 644 stay.
  - **Verify:** the file's sha256 starts `9719f820`, and `stat` still shows
    `deploy(1000) docker(1000) 644`; the api's news list names the same publishers as before (the
    registries are equal, so any difference is a stop).
  - **Undo:** as `deploy`, `cat publishers.yaml.bak-<YYYYMMDD>-9b > publishers.yaml`; the sha256 is
    `4173d9aa…aef2` again. Nothing else to undo: no row changes.
  - **Not covered:** paths deeper than depth 4 under `/srv`; whether a process holds the registry
    in memory beyond the caches named above (the registries are equal, so a stale one serves the
    same answer); pipeline-llm's and corpus-cutover's live mounts.

### 3.4 `0072_published_names_completed` (Public, 2.8.22)

- **Record:** §1-§8 filled (§7, the rhx rehearsal's gate; §8, the step-8 verdict of
  2026-12-19), §9-§12 not started.
- **Command:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]`.
- **Refuses whole on:**
  - an entry with no verdict, or an applying `undecidable`;
  - a chained rename, or a target with no entity;
  - a voice in an unexpected state, or a segment with two turn prefixes;
  - a quote that does not slice after the write.
- **Verify:** every written voice holds the list's state; no unnamed voice's old name is a turn
  prefix; evidence slices; corrected bodies hash to their segments.
- **Undo:** `upgrade undo --migration 0072_published_names_completed`.
- **Expected, on m0068_measure** (dry run on m0072_dry): voices 52; episodes 46; receipts
  24,803; documents corrected 39 / 39 / 10.
- **Derived:** the index (1,457 chunks, 2 quotes) and the projections build, both once after
  0080 (§4 steps 1 and 2; this line said 0077 until 2026-12-19, before 0080 joined the chain). `canonical_insights.speaker_count` stays stale until the next nightly groupings
  build. Database's condition, that the index re-embeds exactly those 1,457 chunks, is not
  shown on a clone.

### 3.5 `0073_voice_records_agree` (Public, 2.8.23)

- **Record:** §1-§8 filled (§7, the rhx rehearsal's gate; §8, the step-8 verdict of
  2026-12-19).
- **Command:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]`.
- **Verify:** no served segment keeps a null label on a voice; diagnostics voices agree; the 7
  listed voices hold their new state; evidence slices.
- **Undo:** `upgrade undo --migration 0073_voice_records_agree`.
- **Expected, with 0072 applied:** 203,281 receipts (c0073_dry run 25, the apply after 0072;
  the rehearsal's dry run and apply equal it table by table): segments 202,055,
  item_sidecars 877, evidence 217, search_chunks 46, insights 30, insight_attribution 30,
  documents 12, content_items 7, person_roles 3, item_entities 2, item_nodes 1, entities 1;
  7 listed voices, 1 entity minted; 190,651 labels set, 10,375 typed unknown.
  - Corrected 2026-12-12: this line said 187,974 "with 0072 applied". That was c0073_dry's
    run 23, a dry run taken before 0072 (run 24). Public corrected its record §6
    (59bc17965): 15,270 of the labels are segments 0072 sets to NULL.
- **Derived:** the projections build once after 0080, inside §4 step 2.
  - 0073 leaves 43 bodies out of step with their segments. It relabels one of two voices that
    shared a name without adding the turn break (0076 record §6).
  - Whether that shows in the transcript view, snippets or evidence offsets is with Public
    (database, 2026-12-12). Owner and date (0073 step 8, C4): Public reads the 43 items' served
    transcript view and segment labels on rhx right after 0076 applies in the rehearsal
    (2026-12-19).

### 3.6 `0074_quotes_inside_one_turn` (Common, 2.8.24)

- **Record** (Common): §1-§7 and §10.
- **Command:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]`.
  - Measured with `max_parallel_workers_per_gather = 0` because of the clone's 64 MB `/dev/shm`.
  - Prod's Postgres was not checked for that limit.
- **Verify:**
  - the removed quotes and their support are gone;
  - no quote spans two voices or starts with its label;
  - trimmed quotes slice;
  - the three corpus checks hold on the touched items;
  - ranks are as given.
- **Undo:** `upgrade undo --migration 0074_quotes_inside_one_turn`. On c0074_dry: 2,554 of
  2,554 restored.
- **Expected, on c0073_dry** with 0072 and 0073 applied: 2,904 receipts; 363 quotes removed; 331
  trimmed; 105 insights ungrounded; ranks 1,450; attribution 85 / 6.
- **Derived:** index, projections and the `--only` enrich, all after 0080 or 0075 (§4).
  `check-corpus` is not run between 0074 and the index step.

### 3.7 `0075_insight_voice_flags` (Public, 2.8.25)

- **Record:** §1-§8, ready. The operator ruled on 2026-12-12: C1 keeps the 96 no-quote insights
  as stored (hidden); C2 is accepted. A fresh reader's conditions are closed on 3c85eba26
  (Public).
- **Command:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]`.
- **Verify:** every served insight's flags follow its first quote.
- **Undo:** `upgrade undo --migration 0075_insight_voice_flags`. On the clone: 728 restored.
- **Expected, with 0072-0074 applied** (Public): 728 receipts; 116 items; `type_changed` 728;
  `surfaceable_changed` 702 (649 hidden, 53 shown again).
- **Derived:** §4 step 2's enrich, which ends with the projections build.
  - The enrichers' GI is built live from `corpus.insights` (`intents.item_insights`;
    `artifacts_from_rows.py:349-363` carries surfaceable, routing and salience). So 0075 changes
    the input fingerprints of its 116 items, and the `--only` run picks them up.
  - insight_density and insight_sentiment read `surfaceable` (`enrichers/_loaders.py:195`).
  - The index reads no flag, so 0075 adds nothing to §4 step 1.

### 3.8 `0076_turns_from_rows` (Common, 2.8.26)

- **Record** (Common): §1-§8, Revision 1 (8f161615), a fresh reader's ACCEPT WITH CONDITIONS with
  its conditions met.
- **Command:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database [--dry-run]`.
- **Verify:** every written item holds the turns it was given.
- **Undo:** `upgrade undo --migration 0076_turns_from_rows`. Shown by the integration tests, not
  on a clone.
- **Expected, on c0073_dry** (0072-0074 applied): 2,282 receipts; inserted 2,176; updated 106;
  unchanged 1,553; `from_body_spans` 43; `not_a_diarized_screenplay` 7; `invariant_failure` 0.
- **Derived:** none. "Nothing reads turns" (record §1).

### 3.9 `0077_summaries_from_unparsed_replies` (Public, 2.8.27)

- **Record:** §1-§7 and §10; the snapshot command was added 2026-12-12 (record §1).
- **First:** the reply file `~/.local/share/closelistening/item30/generations.jsonl` (4,114
  generations, sha256 `7dfcdc3206c0e5daeb20a67cd87db0edae21f357f24e951ec6d55f9923b676bf`).
  Ingestion supplies it; prod copies it to
  `/srv/corpus-upgrade-snapshots/0077/generations.jsonl` (ruling 6).
- **Commands:**
  1. **The snapshot, as corpus_ro.** Prod's image carries `src` only (Public
     `docker/api/Dockerfile:60-150`), so the maker has a module command:

     ```bash
     "${CUT[@]}" python -m podcast_scraper.upgrade.migrations.m0077_summaries_from_unparsed_replies \
       --replies /app/upgrade-snapshots/0077/generations.jsonl \
       --out /app/upgrade-snapshots/0077/snapshot
     ```

     It prints JSON: `replies_sha256`, `kept`, `omitted_by_reason`. Stop unless
     `replies_sha256` is the sha above and `kept` is exactly the record §1's six ids. Expected
     omitted, on c0069_base and c0073_dry: row holds a summary 3,771, no row 16, parse not
     valid 1.
  2. `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --dry-run
     --reply-snapshot /app/upgrade-snapshots/0077/snapshot`, then the same with `--yes` and
     without `--dry-run`.
- **Verify:** "6 row(s) hold the written summary, other keys unchanged".
- **Undo:** `upgrade undo --migration 0077_summaries_from_unparsed_replies`.
- **Expected, on c0069_base and on c0073_dry:** written 6 (podcast 1, news 5); `already_new` 0;
  receipts 6. That 0068 never writes these 6 is inferred from `m0068…py:17-22`, not measured
  with 0068 applied.
- **Derived:** the index, immediately after (§4): item 481's `embeddings` 29 → 38.
- **Owner:** ingestion (DB-plan 9c; the snapshot step, ruling 6).

### 3.10 `0078_news_items_source_title` (Public, 2.8.28)

- **Record:** `docs/wip/changes/0078_news_items_source_title.md`, §1-§7.
- **What it does:** each news item whose `source_attrs` title differs from its source's stored
  `sources.title` gets that title, nothing else. On prod's 2026-12-11 state that is 331 items of
  source 98 (Hacker News), written by pre-2026-12-11 code that titled from the link host. No
  surface shows the value (the catalog renders no news item); it removes the latent rename of the
  source by `merge_source` (record §2).
- **First:** nothing. The list `upgrade/lists/0078_news_items_source_title.json` ships in the code;
  the run is refused, writing nothing, if the rule's selection is not exactly the list.
- **Commands:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --dry-run`, then
  the same with `--yes` and without `--dry-run`.
- **Verify:** "331 item(s) hold their source's title, other keys unchanged; 1 source(s) merge to
  their own title".
- **Undo:** `upgrade undo --migration 0078_news_items_source_title`.
- **Expected, on c_mv_b (0068-0077 applied) and its copy c_mv_78:** selected 331, written 331,
  served 306, sources 1; receipts 331; revision +1. A refusal naming ids "listed, not selected"
  or "selected, not listed" means prod's set moved: stop and report.
- **At the apply** (0078 step 8, C3, 2026-12-19): its message names the list's `sha256
  d3fdabe55fb15b4d3d8ae895a91a2d651939210e42a6248b5f3b6f1dc5be5547`; any other sha, or a refusal
  naming "listed, not selected" or "selected, not listed", stops the chain.
- **Derived:** none. The catalog cache rebuilds on the revision; the index is unchanged (0
  fingerprints, record §7), measured on c_mv_78 only, not on rhx (0078 step 8, C4).
- **Owner:** ingestion.

### 3.11 `0079_operations_rows_from_files` (Public, 2.8.29)

- **Record:** `docs/wip/changes/0079_operations_rows_from_files.md`, §1-§8 (revision 1, merge
  around live rows; the step-8 review's GO WITH CONDITIONS, conditions met, not re-reviewed after).
- **What it does:** copies the operations files' history into the five tables item 46's readers
  now read: `corpus_incidents`, `parked_items`, `run_item_outcomes`, `processing_manifests`,
  `source_events`. A live row is never changed; history is added around it (record §4, revision
  1).
- **Order:** after 0078. The record's header also names Common's m0062: it is withdrawn and was
  never applied on prod (its record, `status: withdrawn`; 0079 step 8 on rhx, C3, 2026-12-19).
- **Run steps** (Public's three, record §10):
  1. **The corpus directory, mounted, as `--corpus-dir`.** The run reads the files:
     `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --corpus-dir /app/output
     --dry-run`, then the same with `--yes` and without `--dry-run`. `/app/output` is the corpus
     mount (§0.1). Without `--corpus-dir` (or `$CORPUS_DIR` / `$OUTPUT_DIR`) the run refuses
     (`upgrade/cli_handlers.py:179-182`).
  2. **No pipeline batch during 0079: the §0.4 freeze** (0079 step 8 on rhx, C5, 2026-12-19;
     this replaces "check the scheduler's next start"). A running batch's incident window would
     count history incidents. A live write during the apply fails the verify's count check and
     rolls it back: run it again once the job is done.
  3. **Undo only before the pipeline restarts.**
     `upgrade undo --migration 0079_operations_rows_from_files`, before the pipeline's next run or
     not at all. After it, undo deletes, with the history, any live update made since to a
     history parked entry or manifest. Since 2ec3990b5 an undo also deletes every
     `projection_builds` row and builds one new build in its transaction.
  4. **The dry run against the gate first** (C6): its counts equal the rhx gate's below, or each
     difference is prod's newer files. Any `live_rows_before` above 0, or any
     `*_at_or_after_cutoff` above 0, stops the apply until the cutoff paths are read: rhx measured
     them at 0, and only the fixture tests cover them.
- **Verify:** each table's rows equal the rows before plus the rows written; every live row
  byte-equal; the failed-against-summary check over the runs written; the readers read the keys
  written (record §4, revision 1).
- **Expected:** not predicted for prod; prod's files are counted at the lock, on the operator's go
  (record §1). On the rehearsal files against a copy of m0068_measure: 19,816 receipts (512
  incidents, 1 parked, 5,867 outcomes, 5,616 manifests, 7,820 events), 19,813 with five live rows
  seeded (record §7). On rhx with prod's 2026-12-18 files (record §7, the gate at 8dc49f9b3):
  26,910 rows (538 incidents, 2 parked, 9,081 manifests, 7,916 outcomes, 9,373 events) around 0
  live rows; 2,633 outcomes with no run, 2,592 of them news.
- **Derived:** the record names none. The readers read the tables directly (record §1).
- **Also ships with it:** `recent_source_events` ranks a show's runs by their newest event's time,
  then id (record §10). That change goes live with the image, before 0079 runs.
- **Owner:** ingestion.

### 3.12 `0080_host_names_guarded` (Public, 2.8.30)

- **Record:** `docs/wip/changes/0080_host_names_guarded.md`, §1-§8 (two fresh readers, GO WITH
  CONDITIONS, conditions met; Public 24685b1b8).
- **What it does:** 81 voices in 58 episodes take the names roster 3.2.2 gives them, on every
  surface built from a voice's name. No known host is demoted, and 2312 David Gelles becomes
  guest. The list `upgrade/lists/0080_host_names_guarded.json` ships in the code.
- **Order:** after 0079.
- **Commands:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --dry-run`, then
  the same with `--yes` and without `--dry-run`.
- **Refuses whole on:** a listed voice in neither its old nor its new state, a new name with no
  entity, a cleaned label whose voices would take two names, or an override outside the list.
- **Verify:** "81 voice(s) in 58 item(s) as listed; the remaining duplicate name(s) ['Michael
  Barbaro'] as expected". Also: no known host demoted, no unlisted voice or outside item written,
  the cleaned prefixes follow their voices turn by turn, and the override holds.
- **Undo:** `upgrade undo --migration 0080_host_names_guarded`. On c0080_dry: "UNDO EXACT: 12 of
  12 tables equal".
- **Expected, on c_mv_b (0068-0077 applied, not 0078 or 0079), Revision 3 (record §7):** 87,919
  receipts (segments 78,530, evidence 4,522, insight_attribution 1,961, search_chunks 1,943,
  insights 544, documents 174, item_sidecars 149, content_items 58, person_roles 17, item_entities
  12, item_nodes 9). The same on rhx (prod's 2026-12-18 dump, 0068-0079 applied, 2026-12-19). The
  88,190 this line gave until 2026-12-19 was the measure from before Revision 2. Not prod's:
  prod's dry run is diffed against the record's before the apply. A refusal naming a voice "in
  another state" means prod moved: stop and report.
- **Derived surfaces,** each with the step that refreshes it:

  | Surface | Step | Reach (record §7) |
  | --- | --- | --- |
  | search rows and embeddings | §4 step 1, the incremental `index` | the 58 items' stored fingerprints are stale (they already were on c_mv_b); 2,077 texts have no stored vector |
  | person projections (person rankings, topic speakers, counts) | §4 step 2, the projections build that ends `enrich` | a whole-corpus build over `item_entities` and `item_nodes` (`db/projections.py`) |
  | enrich inputs | §4 step 2's `--only` run | all 58 items' input fingerprints change; the four enrichers re-run them by fingerprint |
  | `canonical_insights.speaker_count` | the first nightly (database's ruling (a), 2026-12-13); checked in §7.3 | on c_mv_b, 3 published canonicals have a member in the 58 items, and 0 of their counts change |

  - **How the nightly recounts it.** A canonical's counts are computed only when the canonical
    document is published (`importers/corpus_groupings.py`, `_canonicals`, "never taken from the
    payload"). A publish without that document copies the canonicals with their counts
    (`_carry_canonicals`), and the `topic_theme_clusters` publish is such a publish. The canonical
    document is rebuilt from rows by Common's `_build_insight_clusters`
    (`stage_owners.py:882`, `insight_clusters.py` `_hold_canonical_insights`), a `corpus_indexed`
    hook. The nightly's multi-feed finalize fires that hook whenever the parent index completes,
    with no delta gate (`workflow/corpus_operations.py`, `finalize_multi_feed_batch`). So the
    first nightly whose index completes recounts every canonical from the attribution 0080 left.
    It does not depend on any input fingerprint.
  - §4 step 1's `index` does not fire the hook: only `index --with-clusters` does
    (`search/cli_handlers.py:745-760`), and §4 does not pass it.
  - **Measured** (`i80/speaker_count.sql`, `.out`, read-only, recounting by `_canonical_counts`'
    rule on c_mv_i0 and c_mv_i80):
    - `01a257f1-1000-752a-905b-70b8ea6c22ff` stays 2 (Charles Savage, Martin Casado → Ali
      Ghodsi, Charles Savage);
    - `01a257f1-1000-7ca1-8eb4-c02442081de5` stays 1 (Kevin Roose → Casey Newton);
    - `01a257f1-1000-7ccb-a979-ec70c76719f8` stays 1 (Ben Horowitz).
    So on c_mv_b's published build the stale window changes no count. Prod's canonical build at
    the lock is newer than c_mv_b's and is not measured.
  - Enrichers outside the `--only` list that read speakers: `topic_consensus` (corpus scope), the
    operator's call as in §4. `person_web` is entity scope, and 0080 mints no entity.
- **Owner:** ingestion.

### 3.12a `0081_bridge_ids_on_their_rows` (Public, 2.8.31; proposed 2026-12-15)

- **Record:** `docs/wip/changes/0081_bridge_ids_on_their_rows.md`, §1-§8 (database's request,
  2026-12-15).
  - Step 5: ACCEPT WITH CONDITIONS, folded in; prediction restated 2026-12-15T22:18Z.
  - Step 7: measured on `c_mv_81` (c_mv_b with 0078 to 0080), equal to §4.
  - Step 8: ACCEPT WITH CONDITIONS (2026-12-15T23:07Z). Revision 1 (verify checks the module's
    `EXPECTED`, not the list file) accepted at 23:15:16Z, built and re-run on `c_mv_81` (record
    §6, "Build of Revision 1").
  - It joins the lock on the operator's go, like the rest.
- **Module:** `upgrade/migrations/m0081_bridge_ids_on_their_rows.py`, list
  `upgrade/lists/0081_bridge_ids_on_their_rows.json` (sha256 70a386a8…72f1 at step 7). Not
  registered until the lock.
- **Why:** step 10's `check-corpus` refuses on `json_entity_ids`. Prod's 12-15 dump (infra's drill,
  run 49633010863) and c_mv_b both fail it on 2 bridge sidecars: an `identities[]` entry whose `id`
  is an old mint with no `entities` row, while its alias is today's mint and the row.
- **What it does:** each such entry takes the alias that is its row as `id`, and the old id moves
  into `aliases`. The rule is general; on c_mv_b it takes exactly 2 entries of 6,871 bridge
  sidecars, both on items with served = 0 (record §4).
- **Order:** after 0080. No batch 3 change writes a bridge sidecar, and 0069's identity build reads
  served > 0 bridges only.
- **Refuses whole on:** any entry with no row that the rule does not take (not `topic:`, no single
  matching alias row, a label or canonical mismatch, a collision in the body).
- **Verify:** `json_entity_ids` passes, the two items and id pairs equal the record's constants, and
  each rewritten body differs from its receipt only in the rewritten entries' `id` and `aliases`.
- **Step 10, before the apply, on the dump** (step 8's conditions 2 and 3; record §4 (g)). Each
  of these stops the apply on any difference, and the record's §4 reopens:
  - `orphan_ids5.sql`, `orphan_ids7.sql` and `orphan_ids8.sql` (beside the record):
    - exactly 2 entries with no row, the two ids in the module's `EXPECTED`;
    - this settles `topic:k-rt-s` (infra's message) against `topic:k-rt-sorunu` (c_mv_b): a
      different id, a third entry, or an alias row that is not its own canonical or has another
      label all stop here, and apply would refuse whole anyway;
  - the list's sha256 equals the gate's (70a386a8…72f1);
  - the dry run's `plan_sha256` and per-item `inputs_sha256` equal the gate report's
    (`0081_bridge_ids_on_their_rows.gate.json`, plan c1c4cc52…5506, regenerated after Revision 1
    with the plan unchanged). They differ if either body changed since 12-11;
  - the `code_digest` of the module at the lock equals the gate's (c7d122ef… since Revision 1;
    64de5eef… before it). Any later change to the module regenerates the gate;
  - items 2559 and 2565 (by natural id) are still served = 0. Served, the identity build's digest
    and 0069's build would move.
- **Step 10, after the apply:**
  - `orphan_ids5.sql` returns 0 rows;
  - `json_entity_ids` is 0 and every other `check-corpus` count equals its value before the apply;
  - the md5 of every sidecar but the two bridges (the measure's `sidecars_other`) equals its value
    before.
- **Expected:** 4 receipts (`item_sidecars` 2, `content_items` 2).
- **Undo:** from the receipts (the old bodies and `updated_at`), after checking each body is still
  the after-image.
- **At the lock** (step 8's condition 4):
  - pin a Common that holds 0080's `turns_document_from_rows` hook (Common `review/fixes`
    d8bcc0e at step 7, or its merge into `batch-3/common`): 0080 refuses without it;
  - register 0078 to 0081 in one PR (§2), then run `verify_all` (every applied migration's
    verify) on the lock clone and cite it here.
  - **The gate is regenerated after the held commits land** (database's ruling, 2026-12-18).
    Both held commits (§2 item 3) are inside 0081's import closure (582 modules), so they move
    its `code_digest`: c7d122ef… on cecaeb86e, 100973c3… with both merged, and a mismatch with
    either alone. Regenerated on 2026-12-18 to show the step is mechanical: cecaeb86e with both
    held commits merged, on a fresh TEMPLATE copy of c_mv_b brought to schema head with 0078,
    0079 and 0080 (`prep_0081.py`, Common batch-3/common unregistered), the gate on the pending
    state. Equal to the accepted gate: `plan_sha256` c1c4cc52…5506; both per-item
    `inputs_sha256` (1572e461…, 699c1ae2…) and `written_sha256`; the whole plan;
    `computed_class` full; `rows_changed_by_table` `item_sidecars` 2, `content_items` 2;
    verify ok. Only `code_digest` differs. Scripts and the regenerated gate:
    `~/.cache/ptg/m/0081/` (`run_regen81.sh`, `regen_gate81.py`, `regen/gate_regen.json`); the
    copy was dropped. So at the lock: land the held commits, regenerate the gate, then step 10.
- **Owner:** Public.

### 3.12b `0082_adfree_cut_on_rows` (Public, 2.8.32)

- **What it does.** It cuts the served ad-free transcript of 263 items to today's detector, and
  deletes the 7 reviewed ad-copy evidence rows, their 5 insights and dependents (record
  `docs/wip/changes/0082_adfree_cut_on_rows.md`, §4 Revision 3).
- **Rehearsed on rhx, 2026-12-19:** run 76 apply, run 77 undo (369,933 restored, 0 kept), run 78
  re-apply, each 369,933 receipts. S1-S12 and the digests are in the record's §10.
- **Before prod (step-8 condition C5):** diff the list's `reviewed` block against prod's rows. It
  must find 7 evidence, 5 insights, 6 `cluster_members`, 6 `clusters`, and
  `chunks_start_in_removed_prefix` 0. Any other count is NO-GO. The `nli_scores` rows of the 5
  insights must be 0, as on rhx; any other count is a module change before prod.
- **Owner:** Public.

### 3.12c The identity build's write time (not a migration; database, 2026-12-19)

Prod's nightly identity build failed with `LeaseLost` on 12-17, 12-18 and 12-19. Its
`write_plan` passed the 10-minute lease: build times rose from 11.4 to 15.0 minutes, and
`WITH renamed AS` ran 538 to 609 s (prod's Postgres log, read by the prod session). Batch 3
carries Common 33c7bbd5 (ANALYZE of the inserted build), c3a5b29f (the scalar-subquery stamp),
5df2785b (300 s per statement) and #189 (keep-alive).

- **At the lock:** on the clone with batch 3's code, measure `write_plan`'s time and the build's
  total. The pass bar is `write_plan` under 300 s. State the total beside it. On rhx's clone
  after 0081: `write_plan` 52.9 s, total 238 s (`~/.cache/ptg/m/lease/measure_beats.json`).
- **Order** (§0.4): after the chain 0082 to 0084, the deliberate identity step, then the
  reviewed-list join. No twin migration exists (no 0085, operator's ruling).
- **The twin repair runs inside the identity step** (database, 2026-12-19). Run the identity
  step through `refresh_identity_rows`, which calls `_repair_twins` after the build, not through
  `run_identity_build` alone, and log its "GI twin repair" line. Predicted, from the twin record's
  §7 on rhx_clone_twin_m (the same identity state, without 0082 and 0083):
  - the repair selects 0 items and writes 0 segments and 0 chunks;
  - check-corpus' `gi_labelled_segments_unnamed_for_a_shared_canonical` reads 0, because 0083
    named the 3 known twins before it.

  rhx `closelistening` also has 0082, which the measured copy did not. Any selected item, any
  write, or `failed` above 0 is a MISS: stop and bring it to database before the next step.
- **The reviewed-list join** (Common `fix/identity-asr-host-spellings-joined`: 994c9185, c7a924be,
  2e163f19 and its docs commit; rule /3, PREVIOUS stays /1; 419 groups, 94 aparts). It runs after
  0082 to 0084, with this Common. On rhx_clone_twin its dry build made 116 moves, none of the
  base's 18 DIFFERENT pairs, with the 3 UNSURE pairs held (independent review GO WITH
  CONDITIONS, each met in its record). Its condition 4 at the lock:
  1. the dry build on the lock clone first, rolled back;
  2. the held pairs it lists are read, by name, before anything is written;
  3. then the write.
- **As run on rhx `closelistening` (2026-12-20):** the identity step, the twin repair and the
  join, with the numbers, are in §4's "As run". `write_plan` 40.7 s against the 300 s bar; the
  step 387.7 s with its projections build. The join was applied by the identity step, build 12
  (database).

### 3.12d Canonical insights' ad flag after the deploy (deploy-verify; database, 2026-12-19)

Batch 3's ad-flag query (form b, with corpus_0037's partial index on `segments`) replaces form a,
which matched evidence on `transcript/adfree` to a commercial segment of `transcript/raw` at the
same `seq`, although `seq` is per document. On rhx_clone_twin form a flags 339 and form b 17,
with b inside a; prod's form a flagged 355 and form b 18. Form b ran in 113.7 ms on rhx; form a
took 2.4 to 4.8 s on prod against corpus_ro's 5 s statement timeout.

- **Deploy-verify:** the first nightly after the lock finishes its canonical-insights run with no
  statement timeout, and its ad-flagged count falls from about 355 to about 18. **That fall is
  the fix, not data loss:** the 337 or so no longer flagged were never ad copy.
- **Owner:** Public reads it from the nightly's log; the prod session reads prod.

### 3.13 0069 through the first nightly (not a migration)

- **Record:** Public `0069_identity_every_type.md`, §1-§4 and "Not covered".
- **What applies it:** the first identity build on the batch 3 code, followed by a projections
  build (Common 314b7897). There is no flag. At the lock that is §4 step 2's `enrich`, before
  the first nightly (§6.1).
- **First** (record §4): the O2 table and the undo proof repeated at the lock; the measurement on
  the fresh dump with 0068-0077 applied in order; an independent reviewer's verdict (given
  2026-12-15: SOUND WITH CONDITIONS, §5 item 8).
- **Expected at the lock: 68 members moved** (pending Common #165 merge, which lands W4 titles
  Revision 2; until it does, batch-3/common makes 70). 68 is W4's 70 with Revision 2: Sen Jack
  Reed and Maj Gen al-Maliki no longer joined and al-Malki to turki-al-maliki dropped, three out;
  al-Malki to maj-gen-turki-al-maliki restored, one in (the independent review of 2026-12-15,
  database's scratchpad `review/0069_reviewer.md`, condition 1).
  - **59, or any figure other than 68, is a stop.** 59 is what the build makes without the feeds
    spec (§6.1, clones A′ and the rehearsal).
  - Earlier figures, superseded as the lock's expectation: 58 on c0069_r1 / c0069_base (no W4);
    70 with W4 Revision 1 (record §2d, c_mv_b: 57 of the 58, 12 W4 moves and Ali's apart).
  - Themes 3,420 → 4,397 and storylines 118 → 118 were measured on c0069_r1 without W4 and are
    not re-measured with W4 or Revision 2.
- **Spot checks on prod after §4 step 2** (the review's condition 7; pending Common #165 merge).
  Each can fail; any failure is a stop:
  - `person:sen-jack-reed` keeps its own canonical;
  - `person:maj-gen-turki-al-malki` → `person:maj-gen-turki-al-maliki`, and `turki-al-maliki` is
    not merged into it;
  - no `sen-`, `maj-` or `col-` canonical beyond the 11;
  - `person:prime-minister-narendra-modi` → `narendra-modi`; `chancellor-merz` →
    `friedrich-merz`;
  - `person:trump` and `melania-trump` apart; `king` and `stephen-king` apart (the 25 aparts);
  - the published `identity_builds` row's `inputs->>'config_hosts_feeds'` above 0;
  - moved count 68, or stop. **Restated for the lock** (database, 2026-12-20): 0069's moves are
    inside the identity step's 116 against build 8 (§3.12c), and §4 step 2 moves 0 against the
    build the identity step published.
- **As run on rhx `closelistening` (2026-12-20):** the identity step published build 12, 0069's
  moves and the reviewed-list join's together: 116 against build 8. 66 of W4 Revision 2's 68 are
  among them, to the same targets; 2 are not made: `elaine-w-chen` / `elaine-chen` joined the other
  way round since build 8, and `senator-john-kennedy` / `john-kennedy` kept apart by the reviewed
  apart of Common c7a924be. MISSED, with those causes (0069 record §5). Every spot check above
  held on build 12. §4 step 2's identity build: inputs unchanged, 0 moves.
- **Undo** (record §2b; drilled 2026-12-13, below). Redeploy the previous release: the Common
  API image (`ghcr.io/chipi/<Common API image>@sha256:bc41b4ad20e3523d9e56b3a56a11feaf7538a960af732ae46e0ed1ff8b9b44cc`)
  (Common main fc4ac74, `closelistening.public-ref` 9c5d66e) as `CL_IMAGE_COMMON_API`. Then at
  once, not at the next nightly; until step 2 runs it serves W4's canonical map from the rows:
  1. **The script on the box.** Common `scripts/ops/rollback/identity_rebuild.py` at commit
     257060d, as `/srv/podcast-scraper/rollback/identity_rebuild-257060d.py`, mode 0644
     (the service drops to `podcast`). `sha256sum` must print
     `6b635250cb3e3cb9b6a1254d30b2e0ae2bc8fec6d175e9e10eb839352d3c44e0`; any other: stop.
  2. **The identity build**, with the previous release's own code (`refresh_ledger_after`, on rows
     `refresh_identity_rows`). The previous release has no identity-only command; its `enrich`
     runs the build only when its config enables the enricher asked for, and in the drill it ran
     nothing. `RB` is `CUT` (§0.1) with the variable and the read-only mount before the service:

     ```bash
     cd /srv/podcast-scraper
     RB=(docker compose --env-file .env
         -f compose/docker-compose.stack.yml -f compose/docker-compose.prod.yml
         -f compose/docker-compose.vps-prod.yml -f compose/docker-compose.secrets.yml
         -f compose/docker-compose.podcast-db.yml
         --profile cutover run --rm
         -e PODCAST_CORPUS_SERVED_FROM_ROWS=1
         -v /srv/podcast-scraper/rollback/identity_rebuild-257060d.py:/app/rollback/identity_rebuild.py:ro
         corpus-cutover)
     "${RB[@]}" python /app/rollback/identity_rebuild.py /app/output
     ```

     - Expect `identity build after rollback: build N published, … canonicals moved` with as
       many moved as the batch-3 build moved, then `identity rebuild: ok`, exit 0.
     - Exit 2: refused (not served from rows, or bad usage), nothing written. Exit 1: the build
       was refused or failed, and the published build stays. Either: stop.
     - `PODCAST_CORPUS_SERVED_FROM_ROWS=1` is passed explicitly: `corpus-cutover` takes it from
       `.env` (infra main 8655186e7, `docker-compose.podcast-db.yml`), which I have not read.
       Unset, the script refuses rather than rebuild the files ledger and exit 0.
  3. **The projections build:** `"${RB[@]}" python -m podcast_scraper.cli db build-projections`.
     The previous release does not follow an identity publish with one (Common 314b7897 is
     batch-3 only). Check the published projections build records step 2's build:
     `select inputs->>'identity_build_id' from corpus.projection_builds where state = 'published'`.
  - No ledger file and no receipts are needed (record §2b: nothing serving reads the ledger file
    on rows).
  - **Superseded: drilled with Revision 1 (70); re-drill at 68 by Ingestion before the lock.**
    The drill's figures below (70 moved, 99,897 clusters, `differ: 70`) are not the lock's
    expectation; Ingestion re-drills and replaces them.
  - **The drill** (2026-12-13; Common `docs/wip/0069-measure/w4/rollback/`): a TEMPLATE copy of
    c_mv_b carrying batch 3 and W4 (identity build 4, 70 moved; projections build 12 recording
    it). The image above on the dev engine, the script from Public 3dade125f (the same bytes as Common
    257060d) mounted read-only, the same
    arguments; `docker run` with the image's own entrypoint in place of `compose run` (no prod
    compose here), and the clone's URLs as env in place of the secrets.
    - Without the variable: `refused: not served from rows`, exit 2, nothing written.
    - Step 2: `build 5 published, 99897 clusters, 70 canonicals moved`, `identity rebuild: ok`,
      exit 0. Step 3: exit 0; projections build 13 records `identity_build_id=5`.
    - The map after the undo against the baseline: `differ: 0` (against W4's: 70).
  - **The first drill failed** (`rollback_drill.sh`): the step written here before,
    `enrich --only insight_density`, matched no enricher without enrichment config, ended
    `partial` (exit 1), and ran no identity build; W4's map stayed served (`differ: 70`).
  - Not drilled: `docker compose run` itself and the two conditional compose files (§0.1); the
    redeploy that sets `CL_IMAGE_COMMON_API`; prod's `.env`; whether `podcast` reads a 0644 file
    owned by `deploy` on the box (in the drill the file was 0644 and read).
- **Derived** (record §4 item 3): the projections build recording the identity build; targeted
  search-index rows of moved members; `person_web` and `org_web`; themes and storylines. Owner
  routed by database (ruling 9).

## 4. Derived steps, once after the chain (ruling 10)

Approved by database, 2026-12-12. *Corrected 2026-12-20:* this section's "after 0080" (below and
in step 1) dates from when 0080 was the chain's last migration. §0.4's order (database,
2026-12-19) puts §4 after the whole chain to 0084, the identity step and the reviewed-list join.
In this order, after those (the chain's last migration was 0080 from 2026-12-13, 0078 before):

1. **The search index, immediately after 0080:** `"${CUT[@]}" python -m podcast_scraper.cli
   index --output-dir /app/output`. It is incremental: no `--rebuild`, never `index-two-tier`.
   - **It also writes the host-facts row.** The rows index runs `store_host_facts` whenever the
     walk has no episode limit (`search/two_tier_rows.py`, `if limit_episodes is None:`). A failure
     there keeps the stored row and logs a WARNING. Public 69478e9cc (a host voice's note or merge
     applies only in its show) and 2cada9292 (a host demoted on the shows the viewer may see) take
     effect on prod through this row.
   - **Estimated time on prod: about 10 to 15 minutes** (§6.2). After the whole chain (0068,
     0070-0080), 287 served podcast items change their index fingerprint and 2,912 texts have no
     stored vector (§6.2, measured 2026-12-16). A nightly walks every item and took 580-896 s for
     3,400-3,700 new texts (12-10 to 12-12).
   - It covers 0068 (36 docs), 0072 (1,457 chunks, 2 quotes), 0073 (5 items whose adfree text
     changes: 35, 1148, 2863, 2893, 3481, none of 0072's 46; chunk count not measured), 0074
     (363 orphan quote embeddings swept, 331 re-embedded) and 0077 (item 481). One full walk
     skips unchanged items by fingerprint (0077 record §10).
   - **Lock-time check, 0072's condition** (database, 2026-12-16): the index re-embeds exactly
     0072's 1,457 chunks and 2 quotes, nothing else of its items.
     - Not shown before the lock: a copy with only 0068 and 0070-0072 applied is not at hand
       (c_mv_b carries 0073 to 0077), and the whole chain's count (§6.2) does not split by
       migration.
     - At the lock: read the index step's own per-item counts for 0072's items, and compare them
       with 0072's receipts (its `search_chunks` and quote rows). Any other re-embedded row of
       those items is listed with its cause, or the step stops.
     - **Owner and query** (0072 step 8, C2, 2026-12-19): Public reads and compares; prod runs
       the index; database drives. The index logs no per-item embed count, so the read is the
       `embeddings` rows the step wrote: note the UTC time before step 1 starts, then, read-only,
       `select kind, count(*) from corpus.embeddings where created_at >= '<start>' and (object_id
       like 'chunk:%' and split_part(object_id, '__', 2) like any (<0072's 46 natural ids> || ':%')
       or object_id in ('quote:13c42443d0a8b53a', 'quote:2c4452f5dcbdef53')) group by kind` (the 46 ids are 0072's
       `content_items` receipts; the two quotes are evidence 135868 and 208972, read on rhx).
       Expected: `transcript` 1,457, `quote` 2.
     - **Stop rule:** any other count is
       listed with its cause before §4 step 2; with no cause, the chain stops there.
     - Not verified: whether the store keeps `created_at` on a text it already held (an upsert
       on `text_hash` could leave the old time and under-count). The query has not been run on
       a copy with the index step done, and it does not see those items' other kinds (insights,
       summaries), which the condition's "nothing else" also covers.
   - **Lock-time check, 0077's condition** (0077 step 8, C3, 2026-12-19): Public reads, read-only,
     after step 1: `select kind, count(*) from corpus.embeddings where object_id like
     '%468e99b6-7c28-4fc4-86d7-b4f8016f319d%' group by kind` (item 481).
     - Expected: `episode_title` 1, `episode_description` 1, `kg_entity` 17, `kg_topic` 10, and new
       `summary_short` 1 and `summary` 8: 29 to 38 outside `transcript`. `transcript` stays 25.
     - Read on rhx after 0076, before 0077 (2026-12-19): 1, 1, 17, 10 and `transcript` 25.
     - Also: 481's `index_fingerprints` row changed. The record's corpus totals (`summary_short`
       3,841 to 3,842) are c0069_base's and do not carry over: rhx after 0076 holds `summary_short`
       3,957 and `summary` 31,794, and the same step also embeds 0068's 36 summaries, so a corpus
       total cannot isolate 0077. 481's own rows are the check.
     - **Stop rule:** as 0072's.
   - `--output-dir /app/output` is the corpus mount (§0.1). The records give `DIR`.
   - **`check-corpus` is not run between 0074 and this step:** its `natural_id_refs` check fails
     until the index sweeps the orphans (0074 record §10).
2. **0074's enrichment, after 0075** (here, at the end): `"${CUT[@]}" python -m
   podcast_scraper.cli enrich --output-dir /app/output --only
   grounding_rate,guest_coappearance,insight_density,insight_sentiment`.
   - `--only` takes enricher ids (Public `enrichment/cli.py:80-83`; 0074 record §10 line 330),
     not item ids. The 201 touched items are picked by their input fingerprints, which 0074
     changed (0074 record §10, `enrichment/staleness.py:98`, `:110`).
   - The record writes `podcast enrich`. Public's `pyproject.toml` declares no `podcast`
     script, and the subcommand is routed in `cli.py:3415`, so the line above uses
     `python -m podcast_scraper.cli enrich`.
   - `person_web` and `topic_consensus` are the operator's call (0074 record §10).
   - **Before it, the feeds spec is checked:** `"${CUT[@]}" sha256sum /app/output/feeds.spec.yaml`
     must start `33ea4273` (the rehearsal's prod spec, §6.1 clone A). A missing or different spec
     stops the lock: prod's published build predates `config_hosts_feeds`, so ConfigHostsLost
     cannot refuse this first build, and clone A′ (no spec) made a 59th, wrong move. After it:
     the published `identity_builds` row's `inputs->>'config_hosts_feeds'` must be above 0.
   - **Past this step the receipts undo no longer works** (§1, Undo).
   - **It also runs an identity build and then a projections build** (the rehearsal, §6). The
     projections build records the final corpus revision; until it runs, the published build is
     behind the corpus from 0072 on.
   - **The identity build makes 0069's moves, 68 at the lock** (pending Common #165 merge; 70
     with W4 Revision 1, 58 before W4; §3.13) at the lock instead of at the first nightly. The
     chain adds none (§6.1). 59 means the feeds spec was missing: stop.
     0069's record step 4, the re-measure on the fresh dump at the lock, checks them.
   - Not run on prod data beyond the rehearsal, so the count of items it enriches on prod is not
     predicted.
   - **Cost (the rehearsal, §6's table):** 389.9 s in all: the enrichers 187.5 s, the identity
     build 150.6 s, the projections build 51 s. Memory: not measured. The rehearsal's chain ended
     at 0077, so 0078 to 0080 are not in it; 0080 changes the input fingerprints of 58 items
     (0080 record §7), which this step enriches again.

A separate projections build between the two steps was step 4.2 in drafts up to 09084a78d.
Database dropped it on 2026-12-12 because step 2 runs one itself. §6 keeps the old numbers:
there §4.1 is step 1, §4.2 the dropped build, §4.3 step 2.

9b (publishers.yaml) stays tied to 0071 (§3.3).

### As run on rhx `closelistening` (2026-12-20, Public)

The chain's end and §4 on rhx's prod-shaped database (the 2026-12-18 dump, with 0068 and
0070-0082 applied on 2026-12-19), in the images `rhx-lock-common:4a0c6e0-f3a9805` and
`rhx-lock-public:4a0c6e0`. Every step was a stop gate on its predicted integers and failing set
(database's go). 0 migrator sessions were read before each step. rhx-control-api-1's pool kept one
idle `pipeline_rw` session open throughout, as expected.

| Step | Result | check-corpus after |
| --- | --- | --- |
| Step 0 (§0.2) | `alembic_version` corpus_0037 → corpus_0038, exit 0 | before 0083: FAIL `natural_id_refs` 377 and the twin check 3 (Yushan, Amanda Aronczyk, Jeff Guo), 35 PASS |
| 0083 | dry run 81, apply run 82, 5,114 receipts, 8 items, outcome `80c15eab`, verify ok | FAIL 377 only, 36 PASS |
| 0084 | dry run 84, apply run 85, 3,803 receipts, 36 items, outcome `da73b0ce`, verify ok | FAIL 377 only, 36 PASS (its C3) |
| Identity step (§3.12c) | build 12 published, 116 canonicals moved against build 8; twin repair 0 / 0 / 0 / 0; projections build 28 | FAIL 377 only, the twin check PASS |
| §4 step 1, the index | `EXIT=0`, 53.7 min | `natural_id_refs` 0 (read while it ran); then all 37 PASS |
| §4 step 2, the enrich | `status=ok`, 418.7 s; projections build 29 | — |
| §4 step 2, the identity build | inputs unchanged, build 12 stays; twin repair 0; no projections build | all 37 PASS |

- **The identity step, condition 4 first.**
  - The dry build on `closelistening`, rolled back (identity builds 8 before and after), made 116
    moves, no refusals. They were the same entities to the same targets as rhx_clone_twin's.
  - Its 12 held pairs (reject/rule decisions), read by name, equal rhx_clone_twin's. The 3 UNSURE
    pairs are among them.
  - Then the write, through `refresh_identity_rows`: `write_plan` 40.7 s, the step 387.7 s.
  - The 116 are 0069's moves and the join's together (§3.13, 0069 record §5).
- **The twin repair's silent zero:** `_repair_twins` logs only when it selects an item. Both of its
  zeros come from a wrapper around `repair_twin_speakers`. This is a known observability gap, for
  the batch 3 list after the lock (database: no code change now).
- **§4 step 1 was a fresh build, not prod's incremental index.** Nothing had put prod's Lance
  index in rhx's `/app/search-index`: the rehearsal carries no outside roots (Infra, rhx
  `steps.sh:31-40`).
  - The run rewrote all 4,075 `index_fingerprints` and created every Lance table. An unchanged
    item writes no fingerprint unless the build is `fresh` (`two_tier_rows.py:528`, `:567-577`).
  - Vectors were reused by text hash, so the vector results stand. Its time and memory are a
    fresh build's.
  - The directory was not listed before the run; that was the miss.
  - Batch 3's code does not change `_FP_SCHEMA_VERSION` (1) or `_episode_fingerprint`, so prod's
    first nightly re-walks only the items whose texts changed, not every item.
- **§4 step 1's timeline:**
  - walk 07:09:34 → 07:27Z; `interest_index` 07:27:01;
  - `host_facts` and `host_facts:admin` 07:27:21 (both passes, seconds);
  - the news rows 07:27 → 08:03Z: `news.lance` and `news_aux.lance` rebuilt whole, each text
    embedded one by one.
  - Peak container memory sampled: 5.20 GiB of the 6 GiB cap (the shape of prod's pipeline-llm,
    8 GiB with swap).
  - It ran at the default log level, so its INFO lines are not in its log, and the counts come from
    the database. Any rerun uses `--log-level INFO`.
  - Prod's last 8 nightlies peaked at 4.20-4.90 GiB, the news step 75.5 min at most (the prod
    session, 2026-12-20). Served items: rhx 3,958 podcast; prod 3,985 podcast, 4,097 news.
- **§4 step 1's checks:**
  - **The orphan sweep:** the 377 orphan references swept by the walk (0074's 363, 0082's 14),
    `natural_id_refs` 0, predicted from 0074's record and the trace, not measured before.
  - **0077, item 481:** `summary` 8 and `summary_short` 1 new: 29 → 38 outside `transcript`;
    `transcript` 25, none created. Equal.
  - **0072: a wrong prediction.** 463 `transcript` rows and 0 quotes re-embedded, against 1,457 and
    2. The cause and the completeness gate that replaces it (0 texts without a vector of their hash,
    every kind) are in 0072's record §10.
  - **The way new embeddings were counted:** the index replaces a key's row in place, so a key-set
    diff cannot count re-embeds. Rows created after the start were split into new and replaced keys
    instead.
- **§4 step 2:**
  - The feeds spec's sha256 starts `33ea4273`.
  - The enrich ran as `--only grounding_rate,guest_coappearance,insight_density,insight_sentiment
    --no-identity-ledger`: insight_density and insight_sentiment 657 of 657 ok each,
    guest_coappearance and grounding_rate 1 of 1, 0 failed.
  - Then the dry identity build, rolled back: `unchanged`, 0 moves.
  - Then `refresh_identity_rows(after="enrichment")`, which takes prod's enrich path:
    - build 12 stays;
    - twin repair 0;
    - no projections build, because `refresh_guard.py:103` runs one only after a published build or
      a renamed row.
  - **The departure from prod:** the split ran one more projections build (29) than prod's single
    `enrich` would, between the enrichers and the identity build.
- **Not covered:**
  - prod's incremental index on the lock's code: only a fresh build was run;
  - the news step's time and memory on the lock's code against the previous release's;
  - which of 0072's chunks make the 463;
  - `person_web`, `topic_consensus`, themes and storylines (§4 step 2's notes);
  - any reader (API, Player, Studio) pointed at the result.

## 5. Disagreements and gaps

Resolved by database's rulings of 2026-12-12: registration in one release (ruling 1); outcomes at
the lock (ruling 2); 0070's prod expectation, now in its record (ruling 3); the 0077 snapshot
command (ruling 6); the census figures (ruling 7); the clones' dump (§0.3); batching (ruling 10).

Open:

1. **0071**: closed by Public's runbook (29eeeee6b), now in §3.3. 9b is in §3.3 (2026-12-15): one file, no data change; the box was read at 17:51:46Z (infra's script): one file behind both names, sha as expected, written as `deploy` on the host.
2. **Infra** (routed, ruling 5): what the parallel deploy does while the control plane cannot
   start before `db-migrate` (§0.2).
3. **Owners** (routed, ruling 9): the projection build before 0070; the derived steps of §4;
   0069's derived steps. (How 9b replaces "the two copies": closed, they are one file, §3.3.)
4. **0072:** corrected 2026-12-15: its "Not covered" said "§6 checks both" (the index re-embed and `speaker_count`);
   §6 had no such check. The record now says neither is checked there, where each runs, and that database's re-embed condition is still to be shown.
5. **0073:** its derived-surface section was added 2026-12-15 (record, "Derived surfaces"). Its 43 out-of-step bodies are still with Public (§3.5).
6. **0076's record** says "last in batch 3's registry"; 0077 comes after it.
7. **Census figures:** DB-plan 9c's "1,277 voices" and "708 insights" came from database's own
   census on m0068_measure, not from a record. Database is replacing them in its list (ruling
   7). This sheet quotes the records only.
8. **Gates:** no outcome, gate report or §8 GO exists for 0070-0077. 0069 now has its
   independent verdict (2026-12-15, a fresh reader launched by database): **SOUND WITH
   CONDITIONS**. The conditions are with Ingestion: land W4 Revision 2 (Common #165) and restate
   70 as 68; one dated prediction block with the lock's integers before the fresh-dump run (the
   undo drill's 70 and 99,897 clusters re-drilled or marked superseded); a command and owner for
   the moved members' index rows after §4 step 2; themes, storylines and the person_web backlog
   re-measured or stated as not; the operator's go seeing the 68 table; the spot checks in §3.13.
9. **Risks found on rhx (2026-12-20; §4 "As run"):**
   - **The nightly index's memory.** rhx's fresh build peaked at 5.20 GiB of the 6 GiB cap, in
     the news rows. Prod's incremental nightlies peak at 4.20-4.90 GiB. Batch 3 does not
     re-fingerprint every item, so the first nightly is not expected to be fresh-build-shaped;
     measured on prod only after the deploy.
   - **Host facts' admin pass is new in batch 3** (Public a3948431e, not in prod's 9c5d66e), and
     the graph code has 8 other batch 3 commits. On rhx both host-facts passes took seconds.
   - **The twin repair's silent zero** (§4 "As run"): no log line when nothing is selected. For
     the batch 3 list after the lock.

## 6. The dress rehearsal (2026-12-12, ingestion)

Every step of §0.2 to §4 in order, on `c_rehearse`, a TEMPLATE copy of m0068_measure (prod's
12-11 dump) brought to corpus_0035, then dropped. The code is the batch-3 heads: Public
10f482ea1 and Common 8f161615, with the lock PR's registration made locally: all nine migrations
registered in sheet order, uncommitted.

- **How it ran:** through `python -m podcast_scraper.cli`, with Common's three extensions loaded
  through Public's `use_extensions`, as an install would load them. One change:
  `rows.prepare_regime` returned no regime (database's ruling A).
  - **The outcome hook was not rehearsed.** Its exits 3, 4 and 5, the plan diff and the accept
    file run for the first time at the lock, when the real outcomes are built in order.
  - Commands ran locally against the clone, not in the CUT form. Every role's URL was the
    local superuser.
- **The table.** Wall times are from inside the CLI, so process start-up is not counted. Every
  verify passed.

  | Step | Dry run | Apply | Receipts | Against this sheet |
  | --- | ---: | ---: | ---: | --- |
  | 0 `db check` | | 0.1 s | | at head, corpus_0035 |
  | 0068 | 0.2 s | 0.2 s | 54 | equal (26 podcast, 28 news; bullets 26, text 6, short 6) |
  | projection build | | 48.5 s | | build 10; entity_type_counts 101,652 |
  | 0070 | 5.6 s | 5.6 s | 0 | equal: inserted 0, now measured |
  | 0071 | 0.1 s | 0.1 s | 20 | equal (set 20, cleared 0, unchanged 80) |
  | 0072 | 36.9 s | 41.5 s | 24,803 | equal (52 voices, 46 episodes, documents 88) |
  | 0073 | 217.2 s | 228.0 s | 203,281 | the sheet said 187,974; corrected in §3.5 |
  | 0074 | 35.8 s | 35.5 s | 2,904 | equal (363, 331, 105, 1,450, 85 / 6) |
  | 0075 | 8.2 s | 8.5 s | 728 | equal to Public's figures (116 items, 728, 702) |
  | 0076 | 59.8 s | 61.3 s | 2,282 | equal (2,176 / 106 / 1,553 / 43 / 7 / 0) |
  | 0077 snapshot | | not timed | | equal: sha 7dfcdc32…, kept the six, omitted 3,771 / 16 / 1 |
  | 0077 | 0.1 s | 0.1 s | 6 | equal (podcast 1, news 5, already_new 0) |
  | §4.1 index | | stopped at 30 min | | not rehearsable here (below) |
  | §4.2 projections | | 52.5 s | | build 11 |
  | §4.3 enrich | | 389.9 s | | enrichers 187.5 s, identity build 150.6 s, projections 51 s |
  | undo 0077 | 0.1 s | 0.1 s | 6 | restored 6, kept 0 |

- **Totals:**
  - The chain's applies, both builds, the enrich and the undo: 872 s.
  - Every command measured, dry runs included: 1,236 s.
  - Neither includes the index.
- **The lock's length per step:** the gate measurement, then the outcome build, then the apply.
  - No record or gate report states how long its gate took (0068's gives only `measured_at`).
  - For a rows migration the gate is a rolled-back apply plus the plan, with no row scoreboard
    registered ("gated on the plan only"). So the dry-run column above is the best estimate of
    each gate, and the outcome build is a copy of seconds.
  - Estimate for the nine: gates about 364 s, applies about 381 s, plus the two builds and the
    enrich.
- **What differed from the sheet:**
  - **0073's receipts:** the sheet carried a dry run taken before 0072. Corrected in §3.5.
  - **0068 step 1:** the Langfuse pull (`lf_summaries_all.jsonl`) is not on ingestion's machine.
    The rehearsal used the snapshot made from it on m0068_measure, kept at
    `~/.local/share/closelistening/0068-reply-snapshot`. So the snapshot step itself was not
    rehearsed.
  - **0071:** outside Common's image `PODCAST_PUBLISHERS_FILE` has to be set by hand. On prod the
    image sets it (§3.3). The run printed the registry's sha256 (`4173d9aa…aef2`), which prod can
    check against §3.3.
  - **0077 step 1:** once 0077 is registered, the module command prints a RuntimeWarning
    ("found in sys.modules after import of package … prior to execution"). The cause is
    `podcast_scraper/upgrade/__init__.py:26`, which imports the registry and so m0077 before
    runpy runs it. The output was right, so the warning is harmless here; prod will print it.
  - **§4.1 index:** not rehearsable without prod's `search/` LanceDB directory.
    `two_tier_rows.py:23` trusts a stored fingerprint "only while the index still has the item's
    rows in every tier". With an empty `--output-dir`, every item counted as changed.
    - The run had written 4.1 GB at about 9 cores after 30 minutes and was stopped. Its local
      Lance directory was deleted.
    - It had already rewritten all 3,960 `index_fingerprints` rows (`indexed_at`); whether their
      values changed was not checked.
    - Prod's incremental index time is not estimated by this rehearsal.
  - **§4.3 enrich:** besides its four enrichers it ran an identity build ("build 4 published,
    98588 clusters, 59 canonicals moved") and a projections build (build 12). §4.2 is redundant
    before it. **The moves are 0069's, not the chain's** (§6.1).
  - **The enrich's scope:** insight_density and insight_sentiment ran on 296 episodes each;
    grounding_rate and guest_coappearance ran once each, at corpus scope. That the 296 are the
    union of 0074's and 0075's touched items is not checked.
- **Not covered by the rehearsal:**
  - the outcome hook;
  - the CUT form and prod's roles and grants;
  - the index's incremental run;
  - 0068's snapshot step;
  - any reader on the result: no API, Player or Studio was pointed at the clone;
  - 9b;
  - whether the 59 moved canonicals are right.

### 6.1 The identity moves in §4.3 are 0069's (measured 2026-12-12)

Four identity builds alone (Common `run_identity_build`, as `refresh_identity_rows` runs it), each
on a TEMPLATE copy of m0068_measure at corpus_0035, with the batch-3 heads. Each run lists every
`entities.canonical_id` the build changed (`rehearsal/ident.py` in ingestion's scratchpad).

| Clone | Chain applied | Feeds spec | Moves | Clusters |
| --- | --- | --- | ---: | ---: |
| A | none | prod's (sha256 `33ea4273…`) | 58 | 98,587 |
| A′ | none | none (empty root) | 59 | 98,588 |
| B | 0068-0077 and both builds, the point before §4.3 | prod's | 58 | 98,587 |
| the rehearsal (§6) | all, with §4.1-§4.2 | none (empty root) | 59 | 98,588 |

- **The chain moves nothing.** B's 58 equal A's 58, entity for entity, including the canonicals.
  This answers 0069's "Not covered" (0072-0076 rename and retype voices that identity reads): on
  this state they change no move.
- **The 58 are 0069's measured list.** All 58 equal the record's table "The 58 moves the build
  makes with them" (the record writes four long ids with `...`). The record measured them on
  c0069_base, the same prod state (§0.3).
- **The rehearsal's 59th** (`person:asim-enyte` "Asime Nyide") came from running without the feeds
  spec: the spec's `known_hosts` feed the ledger. Prod has the spec, so prod makes 58.
- **The first nightly makes them anyway.** A is the nightly's own build on batch-3 code over
  unchanged data: published build 3, inputs not unchanged, so build 4 with the same 58. So the
  moves belong to 0069 and the first identity build after the deploy, whichever comes first.
  §4.3 only makes them at the lock instead of that night.
- **Classes**, of the 58:
  - 15 organisations: an article or a spelling variant (The Associated Press → Associated Press,
    Defence → Defense, Organisation → Organization, Politiico → Politico, John Hopkins → Johns
    Hopkins, Hural → Khural).
  - 11 bare surnames to the full name (Putin, Macron, Zelensky, Stalin, Witkoff, Warsh, Medvedev,
    Nabiullina, Mirziyoyev, Dmitriev, Burnham).
  - 10 titled forms to the plain name (President Donald Trump, President Isaac Herzog, Senator
    Jeff Merkley, Senator John Kennedy, Rep. Jim Himes, Judge Margaret Garnett, Maj. Gen. Turki
    al-Malki, President Min Aung Hlaing, President Prabowo Subianto, President Ulle Madise).
  - 13 transliteration and spelling variants (Chibis, Liberman, Kozak, Ho Hsing-chun, Alaire,
    Naryshkin, Sobyanin, Lavrov, Mujibur, Sihasak ×2, Yahya Sarea, Trutnev).
  - 4 unresolved placeholders to the named person (three Erdogan, one Gandhi).
  - 5 other forms: an initial or a short form (Elaine W. Chen, Harvey C. Jones, Balen Shah, Dave
    McCormick, Michael Waltz).
- **Right or wrong, from stored evidence.** 0069's record judged the moves by name only. Here 6
  of the riskiest were read against the items that name the member and the target (titles and
  sources only, `rehearsal/evidence.py`). In each pair both name the same person in the same
  story:
  - Senator John Kennedy: the Nvidia hearing;
  - Burnham: Meduza's Putin phone-in;
  - Harvey Jones: Nvidia;
  - Dmitriev: the Witkoff talks;
  - Elaine W. Chen: STAT;
  - Balen Shah: Nepal's prime minister.

  The other 52 were not read item by item.
- **For the lock:** 0069's prediction does not need re-making because of the chain; it is
  re-measured at the lock anyway, as its record step 4 already says (a fresh dump, every
  migration applied first). §4.2 was redundant before §4.3; database dropped it (§4).

### 6.2 The index's time on prod (estimate)

- **What the chain changes for the index**, counted read-only with the build's own functions
  (`item_docs_from_rows`, `_episode_fingerprint`, `item_lookups`, Common's extensions loaded).
  Each item's fingerprint now is compared with the stored one (prod's 12-11 rows), and the
  texts with no stored vector are counted (`rehearsal/fpcheck3.py`):
  - control, no chain: 5 items changed, 5 texts to embed (batch-3 code alone); 769,819 rows
    against the 769,937 vector keys prod's 12-11 nightly reported;
  - after the chain: **236 items changed, 46,889 rows in them, 853 texts to embed**.
  - **After the whole chain, 0078 to 0080 included** (Public, lock-prep c, 2026-12-16): **287
    podcast items changed, 2,912 texts to embed.**
    - Where: a TEMPLATE copy of c_mv_b with 0078 (331 receipts), 0079 (19,816) and 0080 (87,919)
      applied, each verify ok. Public 0b01d11b9 and Common review/fixes d8bcc0e (0080 needs its
      hook), with Common's extensions loaded.
    - How: the same functions over every served item (`item_docs_from_rows` at 300/50 tokens,
      `_episode_fingerprint`, `item_lookups`), in a read-only transaction. The run's output is
      `docs/wip/lockprep-c-index-2026-12-16.log`.
    - The method checks itself: on c_mv_b (the chain to 0077) the same script gives 236 podcast
      items and 853 texts, the line above exactly.
    - So 0078 to 0080 add 51 items and 2,059 texts. 0080's record counted 2,077 texts in its 58
      items, 18 of them pending before it (0080 record §7).
    - News items show 2,769 items with no stored fingerprint and 61,832 texts on both copies,
      identical before and after. This count does not measure the news index (see "Not covered"
      below).
    - Without Common's extensions every podcast item reads as changed (3,839), as its stages add
      to each item's documents: the count needs them loaded.
- **Prod's own nightly index runs** (VictoriaLogs, read-only). Each runs from the container's last
  line before the index (`pipeline_rw engine ready`) to its summary line:

  | Night | Wall | Items written | Texts embedded (key growth + vectors deleted) | Items walked |
  | --- | ---: | ---: | ---: | ---: |
  | 12-10 | 896 s | 47 | not derivable (no prior count) | 3,826 |
  | 12-11 | 591 s | 16 | about 3,416 (3,391 + 25) | 3,842 |
  | 12-12 | 580 s | 20 | about 3,686 (3,681 + 5) | 3,862 |

- **Estimate: about 10 to 15 minutes.** Every run walks every item, and nightlies that embedded
  3,400-3,700 texts, more than the whole chain's 2,912, took under 10 minutes.
  - Not covered: the X3 did not run the index itself; the estimate rests on prod's own nightlies.
  - Not covered: news items, whose index is not in this walk (`_served_items` reads podcast
    items only).
  - Not covered: the walk start is my reading of the log, not a logged event.
  - Not covered: the prod host's load at the lock.

## 7. After the deploy

No step here is a migration. Each is read-only or waits for the operator's go in prod's chat.

### 7.1 Item 44: the audio-reference backfill (a dry run, then the write on the operator's go)

The fix is Public d1dc3ce7f. `items_without_audioref` used to call every item GUID-less, because
its `external_item_id` always equals its natural id. Prod's dry run on release 0f6f37c
(2026-12-10 19:48Z) selected 459 items and skipped all 459 as `skip_no_guid`. The command is
Common's (`stages/audio_sync/references.py`; batch-3 public has no `podcast_scraper.audio_sync`),
in the service the recipe uses (Common `docs/recipes/audio-timing-drift.md`). `COMMON_PKG` is
Common's import package, as its `pyproject.toml` names it (this repository does not, ADR-170):

On the box, as `deploy`. The form is Infra's (read from Infra's `deploy.sh`, `deploy-prod.yml`
and `docker-compose.podcast-db.yml`, 2026-12-23; not run on prod by Infra). The module is
Common's, the one in the traceback prod reported for item 69: Public has no `podcast_scraper.audio_sync` on main
or on batch-4/public.

```bash
cd /srv/podcast-scraper
# 1. The nightly's compose file list. Read it here; the -f list in C below must match it.
grep '^PODCAST_DOCKER_COMPOSE_FILES=' .env
# 2. Both URL files exist and are non-empty. A reboot clears /dev/shm until restage-prod-secrets
#    runs. This prints neither file.
test -s /dev/shm/podcast-secrets/podcast_database_pipeline_rw_url \
  && test -s /dev/shm/podcast-secrets/podcast_database_corpus_ro_url \
  && echo "both URL files present" || echo "STOP: a URL file is missing or empty"
# 3. The job's URLs come from this shell (docker-compose.podcast-db.yml:98-99); empty, it falls
#    back to stack.yml's dev URL and corpus_ro's login fails (the 2026-12-10 failure).
export PODCAST_DATABASE_PIPELINE_RW_URL="$(cat /dev/shm/podcast-secrets/podcast_database_pipeline_rw_url)"
export PODCAST_DATABASE_CORPUS_RO_URL="$(cat /dev/shm/podcast-secrets/podcast_database_corpus_ro_url)"
# 4. No secrets.yml: the spawned jobs don't get it either.
C="docker compose --env-file .env -f compose/docker-compose.stack.yml -f compose/docker-compose.prod.yml -f compose/docker-compose.vps-prod.yml -f compose/docker-compose.podcast-db.yml"
# 5. The rclone remote inside pipeline-llm: audioarchive: must be listed.
$C run --rm --no-deps -T pipeline-llm rclone listremotes
# 6. The dry run. rc=$? is on its own line straight after it: an echo with $(date) in between
#    reported 0 for a failed run (item 69).
$C run --rm --no-deps -T pipeline-llm python -m "$COMMON_PKG".stages.audio_sync \
  build-references --corpus /app/output --rclone-remote audioarchive
rc=$?
echo "dry run exit: $rc"
# 7. On the operator's go in prod's chat: the write, detached, and its exit from docker wait.
$C run -d --no-deps --name audio-refs pipeline-llm python -m "$COMMON_PKG".stages.audio_sync \
  build-references --corpus /app/output --rclone-remote audioarchive --write
docker logs -f audio-refs
rc=$(docker wait audio-refs)
echo "write exit: $rc"
```

Served from rows, the selection is every served podcast item with a `media_url` and no
`item`/`audioref` asset row, read at run time. `--path` and `--force` do not apply. The dry run
prints one line per item, `would_build` or a skip reason, and the counts at the end.

Expected counts:

- **selected:** 459 (12-10 19:48Z) plus the items ingested since then that still have no
  reference. Not measured: the dry run is that count.
- **`skip_no_guid`: 0.** Any `skip_no_guid` means the fix is not in the running image: stop.
- **`skip_no_exact_original`:** includes the two WSJ episodes
  (27f45852-f415-11f1-90ff-971c6414396b, 0ba722d6-f34f-11f1-a712-cf1b18474718), whose archive
  uploads failed. How many others: not measured.
- **`skip_duration_mismatch`, not in the archive, no segments:** not measured.
- **The write:** the dry run's list, with `built` in place of `would_build`. A second dry run
  selects nothing that the write built.
- **Undo:** delete those items' `audioref` asset rows and files.

Not checked:

- whether `pipeline-llm` on the box has the `audioarchive` rclone remote (step 5 checks it) and
  the `rclone` binary at all (if not, step 5 fails, and so would the job);
- that both URL files exist on prod now (step 2 checks it);
- whether `-T` matters: prod's run had it, Infra's form does not; it only turns off the TTY;
- `docker wait` on a container `run -d` started: the container must not be removed before it is
  read (`--rm` is not set there);
- the free disk (each original goes to a temporary folder that is deleted after its episode).

### 7.2 The split-host naming step on the first nightly (Common naming_b3 revision 2)

Common's naming record, revision 2, names the unnamed half of a split host after the talk floor
(`split_host_voice`). It runs only where `merge_split_voices` is on (prod_dgx_full.yaml:49).
Evidence that prod has it on comes from prod's own output, not from a deploy file:

- every rehearsal-final run from 20261026 to 20261129 (the snapshot's last day) carries a
  `split_voices` report, 646 of them, all at threshold 0.8;
- no run before 20261025 carries one.

After the first nightly on the release, read only:

- **Every new episode's `speakers.diagnostics.json` carries a `split_voices` report.** A run
  without one means the merge is off on the box, and the step never runs: report it to the
  operator; do not flip the flag.
- **List every `split_host_voice` decision** in those sidecars' `decision_trace.voices`, with its
  episode, voice, name, host voice, similarity, and `named` or `refused` with its reason. Read each
  named voice's turns. The step is measured at 5 right of 5 on stored runs; a wrong one goes to
  the operator.

### 7.3 0080's canonical speaker counts, after the first nightly (database's ruling (a))

Read only, after the first nightly on the release whose parent index completed (its log line
"canonical insights: built from rows: N canonicals"). For the three canonicals of §3.12, read the
published build's `canonical_insights.speaker_count` and the distinct `insight_attribution`
persons over their members:

- `01a257f1-1000-752a-905b-70b8ea6c22ff`: 2 (Ali Ghodsi, Charles Savage);
- `01a257f1-1000-7ca1-8eb4-c02442081de5`: 1 (Casey Newton);
- `01a257f1-1000-7ccb-a979-ec70c76719f8`: 1 (Ben Horowitz).

These are c_mv_b's figures with 0080 applied. On prod a canonical may have been regrouped by a
nightly between the dump and the lock, or by this one. The check then is that the stored count
equals the recount over the members, which `i80/speaker_count.sql` runs, scoped to the 58 items.
A canonical id missing from the published build is regrouped, not an error.

### 7.4 Item 26's person photos, after the first person_web run

Read only, after the first nightly on the release whose enrichment ran `person_web`. Item 26
(Common 72767cc, f74af75) keeps 11 people prod's 2026-12-10 dry run refused, each read as right.
Each now has a kept person_web row and, where the payload carries one, a photo:

Andy Grove → Andrew Grove; Bertrand Barre → Bertrand Barère; Charles Trevelyan → Charles Edward
Trevelyan, 1st Baronet; Christian Huygens → Christiaan Huygens; David Maxwell Fyfe → David
Maxwell Fyfe, 1st Earl of Kilmuir; Hakim Jeffries → Hakeem Jeffries; Henri Corbin → Henry Corbin
(no photo in the payload); Isaac Lemaire → Isaac Le Maire; Jo In-sung → Zo In-sung; Ken Rogoff →
Kenneth Rogoff; P.J. Harvey → PJ Harvey.

So 10 with a photo and Henri Corbin without (ingestion scratchpad `i26/eval43.out`). A refused
person is re-judged from the cached payload every run with no fetch (f74af75), so they come back on
that first run. Expected also: none of the 122 read as wrong gains a row. Not shown before the
deploy: no enrichment has run with this code on prod's data.

### 7.5 Item 6: items via an aggregator, counted and seen (Public, database's request)

Read only, in the Workbench as an admin, once the deploy runs Public 4dac4cff7 and b38bc9f56 (the
article rail named "Hacker News · news.ycombinator.com" for a site story via
Hacker News; it now names the site and "via Hacker News", as the rows do). `via` is decided when
an item is served, from the publisher registry, and is not stored in a row.

1. **The count.** Dashboard, the news line: "News: N items from P publishers (… V via
   aggregators)". `V` is `GET /api/corpus/news/summary`'s `via`. Library, News, Publishers: the
   line "Via aggregators, also counted under their publishers above: Hacker News V articles."
2. **One rendered item.** Library, News, Articles: a row reading "`<site>` · via Hacker News";
   its "→" opens the rail, whose line reads the same. A registered publisher's story via Hacker
   News reads "`<publisher>` · `<domain>` · via Hacker News".

Expected:

- **V: NOT STATED.** It is above 0 only if prod's registry (`/app/output/publishers.yaml`) has
  an aggregator entry listing its news source under `sources:`. The rehearsal registry copy has
  no Hacker News entry and serves 0 of 1,021 items with `via`. With a scratch entry for Hacker
  News's source `source:a8c3140f4b866cb9bc76`, the same rows served 108: 107 unregistered sites
  and 1 The Verge story (2026-12-13, Public).
- **V = 0 on prod:** read the registry for the entry, read only (`grep -n -A6 "org:hacker-news"
  /app/output/publishers.yaml` in the API container). If it is missing or lists no source, adding
  it is prod data, on the operator's go (NEWS-AGGREGATOR-PUBLISHERS.md, "Registry"); it is not a
  failure of this deploy.

Not checked: Player's rows and card rail (asked of player, 2026-12-13); prod's registry; whether
Hacker News's source id on prod is the one above.

## Not covered

- I quoted the records' integers and did not reproduce them. The exceptions are 0076 and 0077
  on c0073_dry, measured on 2026-12-12, and §0.3's fingerprints.
- No command here has run on prod or in `corpus-cutover`. The `CUT` form is assembled from infra's
  files and database's relay. I read the `corpus-cutover` service and `prod_health_lib.sh` at
  infra main 8655186e7. I did not read `player-db.yml`, `operator-db.yml`, `prod.yml` or
  deploy-all-prod.
- The 0077 module command's live run stopped at the schema check on a clone at corpus_0034, as
  designed. Its manifest on c0073_dry comes from the same maker called directly (`dry_run.py`).
  `main` itself is covered by its integration test.
- File ownership and permissions under `/srv/corpus-upgrade-snapshots` for the `podcast` user:
  not checked.
- Player and Studio were not searched for readers of any changed table.
- The undo-ordering claim (an earlier undo refused after a later rewrite) is inferred, not
  tested.
- No clone has had the whole sheet applied in order. That is the lock's measurement.
- 0079 and 0080 (§3.11, §3.12) were applied together only on c_mv_i80 (c_mv_b, so 0068-0077
  without 0078), for the identity check (§2.5). Neither has run after 0078. Of the §4 steps,
  only step 2's identity build was re-run with them; the index, the enrichers and the
  projections build were not.
