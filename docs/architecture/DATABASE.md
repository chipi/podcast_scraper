# Database architecture

App state and the corpus live in Postgres 18
([ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md)): app state in a schema per API
plane, the corpus in the `corpus` schema. This page explains how the platform's part of the
database is put together: the schemas and roles, how a process reaches its data, how the schema
changes, how file stores and a file corpus are imported, and the corpus schema's own machinery.
The settings, the `db` commands and the known problems are in the [Database
reference](DATABASE_REFERENCE.md). The physical tables are in the generated [kernel
diagram](diagrams/database-kernel.md), which a test keeps equal to the table definitions.
Installed extensions own further tables and document them in their own repositories.

## Logical picture

```mermaid
flowchart LR
    subgraph clients[Clients]
        phone[Phone / web app]
        viewer[Operator viewer]
        worker[Delivery worker]
    end
    subgraph planes[API processes]
        papi[player-api<br>plane player]
        oapi[operator-api<br>plane operator]
        sidecars[digest scheduler,<br>board summarizer<br>plane player]
        capi[control-plane api<br>no database]
    end
    subgraph pg[Postgres: one database]
        player[(schema player<br>kernel tables + extension tables)]
        operator[(schema operator<br>kernel tables + extension tables)]
        shared[(schema shared<br>app_releases)]
        corpus[(schema corpus<br>sources, items, documents,<br>entities, index rows)]
    end
    pipeline[Pipeline jobs<br>ingest, enrich, index,<br>migrations]
    phone --> papi
    viewer --> oapi
    worker -->|/internal/outbox| papi
    papi -->|player_rw| player
    sidecars -->|player_rw| player
    oapi -->|operator_rw| operator
    papi -->|player_rw| shared
    oapi -->|operator_rw| shared
    papi -->|corpus_ro| corpus
    oapi -->|corpus_ro| corpus
    pipeline -->|pipeline_rw, migrator| corpus
    capi -.->|files only| files[(audit.jsonl)]
```

- **Planes** ([ADR-116](../adr/ADR-116-privilege-split-public-control-api.md)): each API plane has
  a schema and a role of its own, and its own accounts. A plane role cannot read the other plane.
- **`shared`** ([ADR-171](../adr/ADR-171-shared-schema-for-cross-plane-rows.md)): the only rows
  both planes read and write: today each client app's released version.
- **The control-plane API runs without a database** by design. The stores it touches behave as
  their absent file did (no access-policy override, no release override), and its audit trail
  stays a JSONL file.
- **Roles** (created by the deploy, not by migrations): a migrating role (`migrator`) that owns the
  schemas and runs DDL and corpus migrations, one read-write role per plane, `corpus_ro` for the
  API's corpus reads, `pipeline_rw` for the pipeline's corpus writes, and `monitor` for the metrics
  exporter. The plane roles may read but not write the migration bookkeeping (`alembic_version*`,
  `schema_history`).
- **Serving from rows**: a local run reads the corpus from its files; a deployment sets
  `PODCAST_CORPUS_SERVED_FROM_ROWS=1` (`db/settings.py`), and every reader that has a file path
  reads rows instead. That switch is the **cut-over**. A database URL alone does not make it, so a
  copy can be prepared before it serves.

## How a process reaches its data

1. **Settings**: the database URLs and the plane come from environment variables; a secret file
   under `/run/secrets` stands in when a variable is empty, so a `docker exec` sees the same
   database as the server (`db/settings.py`; every variable is in the
   [reference](DATABASE_REFERENCE.md#settings)).
2. **Engines, once per process** (`db/engines.py`): a read-write and a read-only engine, both with
   `schema_translate_map={None: plane}`, a bounded pool with a wait timeout, `pool_pre_ping`, and
   an `application_name`, so `pg_stat_activity` and the server log name the container. Every app
   connection also carries a statement timeout and an idle-in-transaction timeout. A request holds
   a connection only for a query or transaction
   ([ADR-173](../adr/ADR-173-how-the-app-uses-database-connections.md)).
3. **Readiness at start**: both engines connect, and each schema must be at the code's head or
   ahead of it ([reference](DATABASE_REFERENCE.md#known-problems)).
4. **Stores keep their functions**: a store module's functions keep the names and signatures they
   had as file stores (`data_dir` stays the first argument); the database comes from the engine
   registry. Reads go through `read_with_retry` on the read-only engine (a read of one statement on
   `read_connection`: autocommit, so no BEGIN and ROLLBACK round trips); writes open a
   transaction on the read-write engine.
5. **Kernel tables carry no schema**; the engine places them in the plane. Tables in `shared` name
   their schema.

## How the schema changes

- **Alembic, driven from code** (`db/migrate.py`; no `alembic.ini`): `db upgrade --plane P` brings
  `shared` to its head, then `corpus`, then the plane's kernel history, each in its own
  transaction, and writes a `schema_history` row per applied revision with the release it came
  from. `db upgrade --sql` prints the SQL and executes nothing; `db status` exits 2 when anything
  is behind.
- **Never at app start**: prod's migrate step dumps the plane and `shared` first, reads the SQL,
  upgrades as the migrating role, then re-applies the grants.
- **Expand-only within a release**, so the previous release keeps working on the migrated
  database.
- **Module histories** ([ADR-172](../adr/ADR-172-module-migration-histories-and-readiness.md)):
  an installed extension that owns tables sets `Extension.database` to a `DbModule` (name,
  scripts, metadata, planes, `after`, importers). On each plane in `planes` its history runs
  after the kernel's and after every module named in `after`, keeps `alembic_version_<name>` in
  the plane schema, and writes the plane's `schema_history`. Its tables and revision ids start
  with `<name>_` and name no schema (`validate_module` refuses anything else); its tables may
  reference `users` with `ON DELETE CASCADE`, so deleting an account stays one transaction.
  `db status`, `db upgrade --sql` and the start-up check cover every module history.

## How file stores are imported

App state that once lived in files is imported store by store (`db import`, `db/importers/`):
one importer per store, users first, since per-user rows reference `users`. Each importer reads
its files exactly as the file store read them, inserts what is missing, and then compares every
record with what the database holds, so an import either matches the files or fails. Logs
(append-only files) import whole: an empty table gets every line, a table holding exactly the
file's lines is "already present", anything else is a mismatch. An **inventory**
(`db/inventory.py`) classes every file under the directory, and a file nothing claims fails the
run, so moving a deployment to the database cannot silently leave a store behind. Extensions
declare their own files (`Extension.app_data_files`).

A file corpus has importers of its own: `db import-corpus` reads the corpus's files into the
`corpus` schema, and a new source takes its audience (`public` or `review`) from its
`feeds.spec.yaml` entry; `db import-assets` copies the corpus's binaries to the assets root and
registers them. The commands and their flags are in the [reference](DATABASE_REFERENCE.md#commands).

## The corpus schema

- **Its own history**: `db/migrations_corpus/`, kept in the `corpus` schema and upgraded with
  `shared` and the plane (above). It is separate from corpus *content* migrations, which change
  rows rather than tables: those run through `upgrade run --database` as `migrator`, one pending
  migration at a time, each with a dry run, receipts and an undo
  ([RFC-135](../rfc/RFC-135-corpus-migrations-on-rows.md), [Corpus upgrade framework](../guides/CORPUS_UPGRADE.md)).
- **Engines** (`db/engines.py`): `corpus_ro_engine()` for reads, with a statement timeout;
  `pipeline_rw_engine()` for the pipeline's writes, with no statement timeout and a small pool per
  job, so a few jobs at once stay inside the role's connection limit; `migrator_engine()` for
  migrations. The pool sizes and timeouts are under
  [Settings](DATABASE_REFERENCE.md#settings). The corpus engine checks at start that the `corpus` schema is
  at the code's head, through `corpus_ro` itself.
- **Open kinds**: a document's kind is declared by its content type, not by a table constraint, so
  only the writers refuse an undeclared one
  ([ADR-190](../adr/ADR-190-a-content-type-declares-its-documents.md)). `documents_retired` lists the
  documents a migration deleted for good, and no writer brings those back.
- **Runs and data jobs share `ingestion_runs`**: a row with `job_kind` set is one attempt of an
  extension's data job, and NULL is a pipeline run. A reader of pipeline runs filters
  `job_kind IS NULL` ([data jobs worker](../guides/SERVER_GUIDE.md#data-jobs-worker-rfc-141-7)).
- **Large reads** go through `bulk_rows` (`db/engines.py`), which fetches from a cursor in pieces.
  The statement timeout then limits each piece, so a slow client does not lose a whole read.
- **Leases** (`db/leases.py`): `job_leases` rows on a resource (`corpus`, `source:<id>` or
  `build:<kind>`), shared or exclusive, refused at once rather than queued. A job's transaction
  starts with a heartbeat and stops with `LeaseLost` if any of its leases expired, so a job that
  lost its lease commits nothing. A long transaction runs inside `kept_alive`, a context manager
  that extends the job's leases on a connection of its own while the transaction runs.
- **Audience** (`db/audience.py`): each source is `public` or `review`
  (admins only), and each item carries a copy, so the visibility rule needs no join. Every reader
  of served items names its viewer (`db/viewer.py`); there is no default, so a new reader cannot
  leak a show in review. A show is published or unpublished through `PUT /api/feeds/audience`.
- **Projections** (`db/projections.py`): entity counts, weeks, reach, rankings, relations and
  speakers, computed once after a batch of writes under the `build:projections` lease and
  published in the same transaction, so a read during a rebuild sees the previous build. They
  count public items only.
- **Readers' aliases** (`db/fk_free.py`): the readers alias foreign-key-free copies of the tables,
  because aliasing a table with foreign keys registers SQLAlchemy listeners on every call. A join
  on one must name its `onclause`; `test_fk_free_aliases.py` enforces it.

## Design elements

- **Account deletion is one transaction** for everything with a foreign key: extension hooks run
  first (they revoke credentials, and a failure leaves the account to retry from), then one
  transaction deletes the outbox envelopes and throttle row (no foreign key: a sign-in envelope
  predates its account) and the `users` row, whose foreign keys cascade to every per-user table,
  then the directory of stores that are still files.
- **JSONB only for data read whole per row** (a consent matrix, an envelope, a free-form
  preferences object); anything filtered, joined or counted is a column.
- **Single queries for the fan-outs**: the unsubscribe link is one indexed lookup on
  `unsubscribe_ref`; the outbox poll joins each pending envelope to its consent row; handle
  allocation is the `UNIQUE` constraint.
- **Single use by constraint**: a magic link is claimed by `INSERT … ON CONFLICT DO NOTHING`, the
  send throttle by one conditional upsert keyed by a hash of the address.
- **Fail closed where it matters**: a database error reading the access policy is raised, never
  read as "no policy" (which would re-admit addresses revoked through the admin endpoint).
- **Observability**: database errors group in the error tracker (GlitchTip) by driver class plus
  SQLSTATE (Postgres's five-character error code), with no SQL or parameters sent; psycopg spans
  sit under each request's trace.

## Keeping this page true

- The [kernel diagram](diagrams/database-kernel.md) is generated
  (`python -m podcast_scraper.db.diagram --out docs/architecture/diagrams/database-kernel.md`);
  `tests/unit/podcast_scraper/db/test_db_diagram.py` fails when it is stale, so a migration lands
  with its diagram.
- A change to a database decision changes its ADR (169, 171, 172 here) and this page in the same
  pull request.
