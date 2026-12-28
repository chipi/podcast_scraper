-- The stack's roles, schemas and grants: a copy of the infra repository's infra/postgres/roles.sql
-- on its feat/corpus-database-release branch at 5904e28 (the E06 roles), with infra #148's
-- plan_cache_mode lines, so the stack runs as prod will: the api as player_rw with corpus_ro and
-- pipeline_rw, `db upgrade` as migrator. One difference, marked "stack:": the database is named
-- podcast. docker-compose.stack.yml runs it twice, before `db upgrade` (db-roles) and after it
-- (db-grants), as prod runs roles.sql and then each plane's db-grants step.
-- Roles and schemas of the prod app database (Common CADR-001 decision 2; plan E03).
-- Run by the `roles` one-shot on every deploy, as the superuser, with the passwords as psql
-- variables. Idempotent: creates what is missing, resets every password, re-applies every grant.
--
--   migrator     owns the schemas and all DDL; the only role the migrate step uses
--   player_rw    DML on `player`              operator_rw  DML on `operator` (both: and shared.app_releases)
--   pipeline_rw  DML on `corpus` only          corpus_ro    SELECT on `corpus` only
--   shared       both planes' tables (the release override): player_rw, operator_rw USAGE, and DML on
--                shared.app_releases, SELECT on shared.alembic_version and shared.schema_history
--   monitor      member of the built-in pg_monitor, for postgres-exporter. (The plan's name,
--                `pg_monitor`, is reserved: Postgres refuses role names starting with "pg_".)
--
-- The schemas are created here, owned by migrator, so isolation does not depend on the app:
-- the app's `CREATE SCHEMA IF NOT EXISTS` finds them, and every table migrator creates in a
-- schema is granted to that schema's roles by the default privileges below.

\set ON_ERROR_STOP on

SELECT format('CREATE ROLE %I', r)
FROM unnest(ARRAY['migrator', 'player_rw', 'operator_rw', 'pipeline_rw', 'corpus_ro', 'monitor',
                  'jobs_rw']) AS r
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r)
\gexec

ALTER ROLE migrator    WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_migrator';
ALTER ROLE player_rw   WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_player_rw';
ALTER ROLE operator_rw WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_operator_rw';
ALTER ROLE pipeline_rw WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_pipeline_rw';
ALTER ROLE corpus_ro   WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_corpus_ro';
ALTER ROLE monitor     WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_monitor';
GRANT pg_monitor TO monitor;

-- Connection timeouts for the app plane roles (operator decision 2026-11-06), the second line behind
-- the app's own per-connection settings (public #2437: PODCAST_DB_STATEMENT_TIMEOUT_MS,
-- PODCAST_DB_IDLE_TX_TIMEOUT_MS, same 15 s / 60 s defaults). They apply to an image built from public
-- b45dc5e or later; before that these role defaults are the only line. A session can still SET its
-- own: `db import` and migrations connect with both at 0 (public db/engines.py
-- unbounded_connect_args). migrator gets none: migrations can run long. The corpus roles (Common
-- CRFC-005 §7): corpus_ro serves bounded requests, 5 s; pipeline_rw's writers run long statements,
-- so only the idle timeout. monitor: the exporter's own queries, left at the server default.
ALTER ROLE player_rw   SET statement_timeout = '15s';
ALTER ROLE operator_rw SET statement_timeout = '15s';
ALTER ROLE corpus_ro   SET statement_timeout = '5s';
ALTER ROLE player_rw   SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE operator_rw SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE corpus_ro   SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE pipeline_rw SET idle_in_transaction_session_timeout = '60s';

-- Custom plans only, for the app roles (database, 2026-12-07, a cut-over blocker found on rh6
-- release 91c3df1). psycopg prepares a statement server-side at its 6th execution on a connection,
-- and Postgres moves a prepared statement to its generic plan 5 executions later. For public's
-- parameterized UNION in intents.clusters_of_kind the generic plan took 7.5 s against 0.2 s custom,
-- past corpus_ro's 5 s, so every long-lived pooled connection (the board-summarizer, a warmer)
-- timed out on it for good after its 10th call. force_custom_plan re-plans each execution: 16 calls
-- on one connection, 0 over 2 s. Its cost is planning every statement, not measured on prod's load.
-- migrator and monitor keep the server default.
ALTER ROLE corpus_ro   SET plan_cache_mode = force_custom_plan;
ALTER ROLE player_rw   SET plan_cache_mode = force_custom_plan;
ALTER ROLE operator_rw SET plan_cache_mode = force_custom_plan;
ALTER ROLE pipeline_rw SET plan_cache_mode = force_custom_plan;

-- Connections per role (CRFC-005 §7), so a pool misconfigured in one process cannot take the
-- others' slots. They sum to 56 of max_connections 60: 3 are the superuser's reserved slots and
-- 1 is monitor's (the exporter, one connection, not limited), so it still connects with every
-- role at its limit. A role at its limit is refused at login: "too many connections for role".
ALTER ROLE corpus_ro   CONNECTION LIMIT 24;
ALTER ROLE player_rw   CONNECTION LIMIT 14;
ALTER ROLE operator_rw CONNECTION LIMIT 6;
-- pipeline_rw 9, was 10, to make room for jobs_rw's 1: its prod pools are 8 (the job's 4 + 2, the
-- api's 1 + 1) and its 7-day prod peak is 8 (infra, 2026-12-28).
ALTER ROLE pipeline_rw CONNECTION LIMIT 9;
-- jobs_rw: the jobs worker's run records only (public RFC-141 §7, phase 1a+). One connection.
ALTER ROLE jobs_rw     WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'pw_jobs_rw';
ALTER ROLE jobs_rw     SET statement_timeout = '15s';
ALTER ROLE jobs_rw     SET idle_in_transaction_session_timeout = '60s';
ALTER ROLE jobs_rw     SET plan_cache_mode = force_custom_plan;
ALTER ROLE jobs_rw     CONNECTION LIMIT 1;
ALTER ROLE migrator    CONNECTION LIMIT 2;

-- The view postgres-exporter's stat_statements collector reads (the library is preloaded by the
-- server's command line); pg_monitor lets monitor see every role's rows.
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
-- The corpus's trigram indexes and searches (ADR-184 decision 3, public #2547). Only a superuser
-- may create it, so it is here: `db upgrade` creates it only when missing, which migrator cannot.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Nobody but the owner creates objects in `public`, and only these roles may connect.
REVOKE ALL ON SCHEMA public FROM PUBLIC;
-- Except that monitor can see pg_stat_statements there: without USAGE its search path skips
-- `public` and the exporter's unqualified query finds no such relation. USAGE only, no CREATE.
-- The corpus roles likewise for pg_trgm: the migration names `gin_trgm_ops` unqualified, and
-- readers call similarity() and `%`; without USAGE their search path skips `public` and neither
-- is found.
GRANT USAGE ON SCHEMA public TO monitor, migrator, pipeline_rw, corpus_ro;
REVOKE ALL ON DATABASE podcast FROM PUBLIC;  -- stack: the database is podcast
GRANT CONNECT ON DATABASE podcast  -- stack: the database is podcast
  TO migrator, player_rw, operator_rw, pipeline_rw, corpus_ro, monitor, jobs_rw;

CREATE SCHEMA IF NOT EXISTS player   AUTHORIZATION migrator;
CREATE SCHEMA IF NOT EXISTS operator AUTHORIZATION migrator;
CREATE SCHEMA IF NOT EXISTS corpus   AUTHORIZATION migrator;
CREATE SCHEMA IF NOT EXISTS shared   AUTHORIZATION migrator;
ALTER SCHEMA player   OWNER TO migrator;
ALTER SCHEMA operator OWNER TO migrator;
ALTER SCHEMA corpus   OWNER TO migrator;
ALTER SCHEMA shared   OWNER TO migrator;

-- One plane role per app schema; the corpus has a writer and a reader. USAGE on the schema plus
-- privileges on what already exists, then default privileges for what migrator creates later.
GRANT USAGE ON SCHEMA player TO player_rw;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA player TO player_rw;
GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA player TO player_rw;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA player
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO player_rw;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA player
  GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO player_rw;

GRANT USAGE ON SCHEMA operator TO operator_rw;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA operator TO operator_rw;
GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA operator TO operator_rw;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA operator
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO operator_rw;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA operator
  GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO operator_rw;

GRANT USAGE ON SCHEMA corpus TO pipeline_rw, corpus_ro;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA corpus TO pipeline_rw;
GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA corpus TO pipeline_rw;
-- MAINTAIN (Postgres 17+): the imports run as pipeline_rw and end with ANALYZE on what they wrote,
-- and build-projections refreshes the corpus materialized views; both need the owner (migrator) or
-- MAINTAIN, which changes no data (the database session, 2026-12-01).
GRANT MAINTAIN ON ALL TABLES IN SCHEMA corpus TO pipeline_rw;
GRANT SELECT ON ALL TABLES IN SCHEMA corpus TO corpus_ro;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA corpus
  GRANT SELECT, INSERT, UPDATE, DELETE, MAINTAIN ON TABLES TO pipeline_rw;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA corpus
  GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO pipeline_rw;
ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA corpus
  GRANT SELECT ON TABLES TO corpus_ro;

-- The bookkeeping only `db upgrade` writes (alembic_version, any alembic_version_<module>,
-- schema_history) stays read-only for the plane roles and for pipeline_rw in `corpus` (ADR-184
-- decision 3: corpus_ro reads every corpus table, pipeline_rw writes them, neither writes the
-- version and history tables; corpus_ro only ever had SELECT). The GRANT ON ALL TABLES above includes it,
-- so the narrowing happens here too, not only in each plane's db-grants step: a deploy-postgres
-- that no app deploy follows no longer leaves it writable (the database session's review,
-- 2026-11-06). By name prefix, so E07's per-module version tables are covered.
-- The corpus data migrations' bookkeeping (public RFC-135, #2568) is migrator's too: pipeline_rw
-- reads corpus.corpus_migrations and has nothing on corpus.migration_runs and
-- corpus.migration_receipts; corpus_ro keeps SELECT on all three. Nor on their id sequences
-- (identity columns, found through pg_depend so no name is assumed): the GRANT ON ALL SEQUENCES
-- above would otherwise let pipeline_rw advance them. MAINTAIN goes with the writes: under it
-- LOCK TABLE could hold the version table against `db upgrade`.
DO $$
DECLARE r record;
BEGIN
  FOR r IN SELECT schemaname, tablename FROM pg_tables
           WHERE schemaname IN ('player', 'operator', 'corpus')
             AND (tablename = 'schema_history' OR left(tablename, 15) = 'alembic_version'
                  OR (schemaname = 'corpus' AND tablename = 'corpus_migrations'))
  LOOP
    EXECUTE format('REVOKE INSERT, UPDATE, DELETE, TRUNCATE, MAINTAIN ON %I.%I FROM %I',
                   r.schemaname, r.tablename,
                   CASE r.schemaname WHEN 'corpus' THEN 'pipeline_rw' ELSE r.schemaname || '_rw' END);
  END LOOP;
  FOR r IN SELECT tablename FROM pg_tables
           WHERE schemaname = 'corpus' AND tablename IN ('migration_runs', 'migration_receipts')
  LOOP
    EXECUTE format('REVOKE ALL ON corpus.%I FROM pipeline_rw', r.tablename);
  END LOOP;
  FOR r IN SELECT s.relname FROM pg_depend d
           JOIN pg_class s ON s.oid = d.objid AND s.relkind = 'S'
           JOIN pg_class t ON t.oid = d.refobjid
           JOIN pg_namespace n ON n.oid = t.relnamespace
           WHERE d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_class'::regclass
             AND d.deptype IN ('a', 'i') AND n.nspname = 'corpus'
             AND t.relname IN ('corpus_migrations', 'migration_runs', 'migration_receipts')
  LOOP
    EXECUTE format('REVOKE ALL ON SEQUENCE corpus.%I FROM pipeline_rw', r.relname);
  END LOOP;
END $$;

-- `shared`: what both app planes read and write (the release override, shared.app_releases), with
-- its own alembic_version and schema_history; `db upgrade --plane P` brings it to head first. USAGE
-- only here and NO default privileges: the plane roles get DML on shared.app_releases and SELECT on
-- shared.alembic_version and shared.schema_history (the app's start check and schema_at_head read them;
-- granted by each plane's db-grants step once the migration has created them (and below,
-- on a redeploy).
GRANT USAGE ON SCHEMA shared TO player_rw, operator_rw;
SELECT 'GRANT SELECT, INSERT, UPDATE, DELETE ON shared.app_releases TO player_rw, operator_rw'
WHERE to_regclass('shared.app_releases') IS NOT NULL
\gexec
SELECT 'GRANT SELECT ON shared.alembic_version TO player_rw, operator_rw'
WHERE to_regclass('shared.alembic_version') IS NOT NULL
\gexec
-- And SELECT on shared.schema_history: the readiness check (public #2435) starts on a database ahead
-- of the code only when the code's head has a row there; without it a rollback after any `shared`
-- migration would refuse to start (the database session, 2026-11-06).
SELECT 'GRANT SELECT ON shared.schema_history TO player_rw, operator_rw'
WHERE to_regclass('shared.schema_history') IS NOT NULL
\gexec

-- jobs_rw writes corpus.ingestion_runs and corpus.run_item_outcomes and reads the corpus's version
-- tables for the start check (public db/engines.py _check_corpus_ready). Nothing else in corpus, no
-- default privileges, no MAINTAIN. Both ids are identity columns, so INSERT needs no sequence grant.
-- Conditional, like the shared.* grants above: on a new database the tables exist only after
-- `db upgrade`, and the next run of this file grants them.
GRANT USAGE ON SCHEMA corpus TO jobs_rw;
SELECT 'GRANT SELECT, INSERT, UPDATE ON corpus.ingestion_runs TO jobs_rw'
WHERE to_regclass('corpus.ingestion_runs') IS NOT NULL
\gexec
SELECT 'GRANT SELECT, INSERT ON corpus.run_item_outcomes TO jobs_rw'
WHERE to_regclass('corpus.run_item_outcomes') IS NOT NULL
\gexec
SELECT 'GRANT SELECT ON corpus.alembic_version TO jobs_rw'
WHERE to_regclass('corpus.alembic_version') IS NOT NULL
\gexec
SELECT 'GRANT SELECT ON corpus.schema_history TO jobs_rw'
WHERE to_regclass('corpus.schema_history') IS NOT NULL
\gexec
