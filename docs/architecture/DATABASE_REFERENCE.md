# Database reference: settings, commands and known problems

This page lists the database settings, the `db` commands and the known problems of the
platform's part of the database. How the pieces fit together is in [Database
architecture](DATABASE.md).

## Terms

- **Plane:** one API process family with a schema and a role of its own (`player` or `operator`).
- **PgBouncer:** a connection pooler that can sit between the app and Postgres; in transaction
  mode it hands a server connection to a client for one transaction only.
- **SQLSTATE:** the five-character error code Postgres returns with every error (for example
  `57014`, a cancelled statement).
- **GlitchTip:** the error tracker a deployment reports exceptions to.
- **Cut-over:** the switch of a deployment from serving the corpus from files to serving it from
  rows (`PODCAST_CORPUS_SERVED_FROM_ROWS=1`).
- **Lease:** a `job_leases` row a job holds on a resource while it writes; `kept_alive` is the
  context manager that keeps a job's leases alive during one long transaction.

## Settings

Every setting is an environment variable; an empty variable falls back to a secret file of the
same purpose under `/run/secrets` (`db/settings.py`).

| Variable | Default | Meaning |
| --- | --- | --- |
| `PODCAST_DATABASE_URL` | none | The plane's read-write database URL, which the app routes (`/api/app/*`) need. |
| `PODCAST_DATABASE_RO_URL` | the read-write URL | The plane's read-only URL; the read-only engine is the read-write one unless this names another database. |
| `PODCAST_DB_PLANE` | `player` | The plane, and so the schema, the process works in. |
| `PODCAST_DB_POOL_SIZE`, `PODCAST_DB_MAX_OVERFLOW` | 5, 5 | The plane engines' pool. |
| `PODCAST_DB_POOL_TIMEOUT_S` | 10 | How long a request waits for a pooled connection before `TimeoutError`. |
| `PODCAST_DB_STATEMENT_TIMEOUT_MS` | 15000 | `statement_timeout` on every app connection. |
| `PODCAST_DB_IDLE_TX_TIMEOUT_MS` | 60000 | `idle_in_transaction_session_timeout` on every app connection. |
| `PODCAST_DB_PREPARE_THRESHOLD` | 5 | psycopg's prepare threshold; `none` disables server-side prepared statements, for PgBouncer. |
| `PODCAST_DB_APPLICATION_NAME` | `OTEL_SERVICE_NAME` | The `application_name` that `pg_stat_activity` and the server log show. |
| `PODCAST_DB_CLIENT_CHECK_INTERVAL_MS` | unset (the server's, off) | `client_connection_check_interval`, so the server ends a statement whose client is gone. |
| `PODCAST_DATABASE_CORPUS_RO_URL` | none | The API's corpus reads, as `corpus_ro`. |
| `PODCAST_DB_CORPUS_STATEMENT_TIMEOUT_MS` | 5000 | `statement_timeout` for corpus reads. |
| `PODCAST_DB_CORPUS_POOL_SIZE`, `PODCAST_DB_CORPUS_MAX_OVERFLOW` | 2, 2 | The `corpus_ro` pool. |
| `PODCAST_DATABASE_PIPELINE_RW_URL` | none | The pipeline's corpus writes and the search index build, as `pipeline_rw`. |
| `PODCAST_DB_PIPELINE_POOL_SIZE`, `PODCAST_DB_PIPELINE_MAX_OVERFLOW` | 1, 1 | The `pipeline_rw` pool per job. |
| `PODCAST_DATABASE_MIGRATOR_URL` | none | Corpus content migrations, as `migrator`. |
| `PODCAST_CORPUS_SERVED_FROM_ROWS` | off | Set to `1` on every deployment since the cut-over. Every served read is rows whatever it says; the writers and the upgrade path read it (a file-mode reprocess is refused while it is on). A database URL alone does not turn it on. |
| `PODCAST_ASSETS_ROOT` | none | Where `db import-assets` copies the corpus's binaries. |

## Commands

All are `python -m podcast_scraper.cli db <command>`.

| Command | What it does |
| --- | --- |
| `upgrade --plane P [--sql]` | Brings `shared`, then `corpus`, then the plane's kernel history, then each module history to its head, each in its own transaction. `--sql` prints the SQL and runs nothing. |
| `status` | Prints each history's revision; exits 2 when anything is behind. |
| `import --from-files <APP_DATA_DIR> --plane P [--only STORE] [--dry-run]` | Imports the app's file stores (below). |
| `import-corpus --root <corpus> [--feeds-spec FILE] [--unlisted public\|review] [--dry-run]` | Reads a file corpus into the `corpus` schema, as `pipeline_rw`. A show the feeds spec does not name refuses the import unless `--unlisted` gives its audience. |
| `import-assets --from <corpus>` | Copies artwork, person images and organisation logos to `PODCAST_ASSETS_ROOT` and registers them. |
| `build-projections` | Builds and publishes one projections build. |
| `check-corpus [--only NAME,NAME] [--list]` | Runs the read-only consistency checks over the corpus rows; exits 0 only when every check passes. `--list` names the checks. |

**What the file-store import checks.** One importer per store, users first. Each reads its files
as the file store read them, inserts what is missing, then compares every record with the
database; a mismatch, an unreadable file or a file of a user with no account fails the run. Logs
import whole. The inventory (`db/inventory.py`) classes every file under the directory as
imported, still a file, ignored, retired or ops; a file nothing claims is reported as
**UNCLAIMED** and fails the run, so a cut-over cannot silently leave a store behind.

## Known problems

- **Readiness allows a database ahead.** `check_ready` starts when each schema is at the code's
  head or ahead of it: at a revision the code does not ship, with the code's head in that
  schema's `schema_history` ([ADR-172](../adr/ADR-172-module-migration-histories-and-readiness.md)).
  Builds from before ADR-172 refuse any mismatch, so they are a rollback target only while
  nothing has migrated past them. The check reads `schema_history` as the plane role: without
  SELECT on a schema's `schema_history` (`shared`'s too), an ahead database reads as unknown and
  the process refuses to start.
- **`schema_translate_map` maps only `None`.** A kernel table given a schema escapes the plane; a
  `shared` table without one lands in the plane. `test_db_migrate.py` checks the migrations name
  only the schema they are given, and `compare_metadata` checks `schema.py` against them.
- **Raw `text()` SQL is not placed in the plane.** `schema_translate_map` rewrites only
  SQLAlchemy table objects; a table named inside a `text()` string stays as written. Stores use
  Core tables, or name the schema from `plane_schema()` explicitly.
- **`read_with_retry` is for reads only.** It retries a dropped connection; wrapping a write in it
  could apply the write twice.
- **`read_connection` is for a read of one statement.** It runs in autocommit, so two statements
  on it do not share a snapshot; a read that needs one uses `engine.connect()`. The read-only
  guard (`default_transaction_read_only`) still applies. The app releases are also kept in the
  process for 5 s (`app_release_store.CACHE_SECONDS`): a write in the same process drops them at
  once, another process's write shows within 5 s.
- **A statement over 15 s is cancelled** (SQLSTATE 57014, `QueryCanceled`; GlitchTip groups it by
  class and SQLSTATE), and a transaction idle for 60 s loses its connection. A query that needs
  longer raises its own limit with `SET LOCAL statement_timeout` in its transaction, or runs
  outside the API. Migrations and importers pass `-c statement_timeout=0` and
  `-c idle_in_transaction_session_timeout=0` (`unbounded_connect_args`), which overrides any
  role-level default on the plane roles.
- **Pool × engines × workers × processes must stay under the server's `max_connections`** (or
  PgBouncer's pool) and each role's connection limit. Each API process opens two plane engines,
  rw and ro, plus `corpus_ro` when it serves the corpus; a pipeline job opens `pipeline_rw`. A
  starved pool raises `TimeoutError` after the pool timeout instead of hanging.
- **No session state in app code.** Session advisory locks (use `pg_advisory_xact_lock`),
  session-level `SET`, LISTEN/NOTIFY, temp tables and `WITH HOLD` cursors would break PgBouncer
  in transaction mode; `test_db_session_state_policy.py` fails on them. Connection settings go in
  the engines' `options`.
- **Engines reconnect by themselves after a server restart** (`pool_pre_ping`): the first query
  during the restart fails, the next one opens a new connection. Writes during the restart fail
  and are not retried.
- **The migrating role has no `CREATE` on the database** in production: `upgrade` creates a
  schema only when it is missing, because Postgres checks `CREATE` before `IF NOT EXISTS`. The
  deploy creates the schemas.
- **Grants must not depend on run order.** The deploy grants each plane role DML on its tables
  and then narrows the bookkeeping to SELECT in the same step. Each module's
  `alembic_version_<name>` is bookkeeping too and gets the same narrowing.
- **Tests: import psycopg's JSON adapter at collection.** `tests/_database.py` imports
  `psycopg.types.json` and SQLAlchemy's psycopg dialect up front, because a module first imported
  inside a test's `patch.dict(sys.modules, …)` window is evicted at its exit, and psycopg then
  cannot adapt the re-imported `Jsonb` class.
- **The test database's host port changes on `docker restart`:** `make test-db-up` prints the URL
  to export again.
- **A dry-run import on an empty database** counts every user directory with a `profile.json` as
  an account to be, so per-user stores are not refused for lack of a `users` row.
