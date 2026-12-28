# How extension jobs and tables fit the platform

An extension brings its own database tables and its own jobs. This page explains where each lives,
what the platform's own upgrades do to them, and how the two kinds of extension job differ. Read it
when you plan an extension's storage or scheduling, or before you upgrade one.

## Your tables and the platform's migrations

Your extension's tables live in their own history, beside the platform's, and the platform's
migrations never name them.

The database holds three kinds of schema:

| Schema | Holds | Its migration history |
| --- | --- | --- |
| `player`, `operator` (the planes) | users, the kernel's stores, and every extension's tables | the kernel's (`db/migrations/`), and one per extension module |
| `shared` | release records both planes read | `db/migrations_shared/` |
| `corpus` | the corpus: items, documents, entities, search rows | `db/migrations_corpus/`, and the corpus row migrations (`upgrade/`) |

An extension declares its tables with `Extension.database`, a `DbModule`
(`src/podcast_scraper/extensions.py`). The platform keeps it apart by rules it checks when it loads
the module (`validate_module` in `src/podcast_scraper/db/migrate.py`):

- every table is named `<module name>_…` and carries no schema, so it is created in each plane the
  module names;
- every revision id starts with `<module name>_`;
- the module's history has its own version table, `alembic_version_<module name>`, in each plane
  schema.

A corpus revision changes the `corpus` schema only, and a kernel revision only the kernel's tables.
Your tables change only when your own history moves. Kernel tables never reference an extension's
tables. Your tables may reference `users`.

The separation comes from these schema rules. No test reads each corpus revision for plane-table
names.

Not supported: a module whose tables live in the `corpus` schema. `DbModule.planes` accepts
`player` and `operator` only.

### Why your database still sees corpus migrations

`db upgrade --plane <plane>` upgrades every history that plane depends on, in this order: `shared`,
`corpus`, the kernel, then each extension module. An extension that never reads the corpus still has
a `corpus` schema in its database, and the upgrade moves it forward. Those revisions touch only the
`corpus` schema.

The server never migrates when it starts. When it starts it checks that every history is at its head,
and refuses with `DatabaseNotReady` when one is behind. If migrations ran when your stack started,
the stack's one-shot `db-migrate` service ran them: `compose/docker-compose.stack.yml` runs
`db upgrade --plane player` before the api starts.

To see what an upgrade would run before it runs, use
[Upgrade an extension to a newer platform commit](UPGRADING_AN_EXTENSION.md), step 4.

## Your jobs: scheduled jobs and data jobs

An extension can run work on a schedule in two ways. Both keep working; neither replaces the other.

| | Scheduled job | Data job |
| --- | --- | --- |
| Declared in | `Extension.job_kinds`, a `JobRunner` | `Extension.data_jobs`, a `DataJob` |
| Runs in | the server process, `python -m podcast_scraper.cli serve` | the jobs worker, `python -m podcast_scraper.cli jobs run` |
| Schedule file | `scheduled_jobs:` in the corpus operator file `viewer_operator.yaml` | `data_jobs:` in the worker's own file, `--schedule` |
| Receives | `(job_name, corpus_root, app)`: it may read `app.state` | a `JobRun`: name, kind, slot, attempt, ids and `record(counts)`; no app |
| Runs in a public, app-only server | no: an app-only or public-operator server turns the jobs API off | yes: the worker runs beside any server |
| Retries | none in the scheduler (`server/scheduler.py`) | `max_attempts` and `backoff_s` on the `DataJob` |
| Nothing to do | no skip state: the job returns, and the run reads as succeeded | raise `JobSkipped(reason)`: the row ends `skipped` with the reason |
| Run record | the server's job registry, and a file of each job's fire times beside it | one `ingestion_runs` row per attempt, `job_kind` set |

The worker and the server do not share kinds. The server's schedule refuses a data job kind, and the
worker stops if a kind is declared twice or in both `job_kinds` and `data_jobs`
(`data_jobs()` in `src/podcast_scraper/extensions.py`).

### Which one to use

Use a data job when the job must run in a public, app-only deployment, or when you want retries and
a row per attempt. Use a scheduled job when the job reads the running app's state. To move an
existing job, follow [Move a scheduled job to a data job](MOVING_A_SCHEDULED_JOB_TO_A_DATA_JOB.md).

What the worker also does, beyond one attempt per slot (each in the
[server guide's worker section](SERVER_GUIDE.md)):

- runs up to `catch_up: N` slots it missed while it was down, at start;
- runs an entry `after:` another for the same slot, so days, then series, then heatwaves is three
  entries, not one job that chains the steps;
- records what happened to each unit your job handled, with `run.outcome(...)`, so you need no
  table of your own for "which days loaded";
- writes its run records as its own `jobs_rw` role when given `PODCAST_DATABASE_JOBS_RW_URL`, and
  opens `pipeline_rw` only for a job that declares `writes_corpus=True`.

What it does not do:

- run a missed slot beyond `catch_up`, or any slot of the server's `scheduled_jobs:`;
- run an entry after several others (fan-in), or after an entry in another schedule file;
- lock out a second worker beyond the claim on each attempt's row.

## Why it is built this way

- **One database, separate histories.** An extension's tables move with the extension's own
  releases, and the platform's with the platform's. Separate version tables let each history be
  upgraded, checked and rolled forward on its own, and the readiness check names the one that is
  behind ([ADR-172](../adr/ADR-172-module-migration-histories-and-readiness.md)).
- **Data jobs outside the server.** A public deployment runs with the jobs API off, so a job inside
  the server never runs there. A separate worker needs no route and no port, and a job that takes
  no app can be retried safely ([RFC-141](../rfc/RFC-141-non-text-content-types.md), §7).

## Related

- [Move a scheduled job to a data job](MOVING_A_SCHEDULED_JOB_TO_A_DATA_JOB.md)
- [Upgrade an extension to a newer platform commit](UPGRADING_AN_EXTENSION.md)
- [Extension interface changes](EXTENSION_INTERFACE_CHANGES.md)
- [Server guide: scheduled feed sweeps and the data jobs worker](SERVER_GUIDE.md)
