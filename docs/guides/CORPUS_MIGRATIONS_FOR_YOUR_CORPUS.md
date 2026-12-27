# Which corpus migrations apply to your corpus

`upgrade status` can list dozens of pending corpus migrations for a corpus your own product built.
Most are not yours to run. This page explains how the platform tracks a corpus's migrations, the
three kinds of corpus migration, and which kinds touch a corpus that a product other than the
platform's own deployment built. It is for extension owners whose product ingests its own corpus.

## Your database's tables come first

Your tables are migrated by `db upgrade`, not by `upgrade run`. The schema revisions apply in
order, and are expand-only: they add tables and columns, and existing code keeps reading the
database ([How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md)). Everything
below is about the corpus migrations that change stored data.

## How a corpus records its migrations

A corpus records the migrations it has run in a ledger. A fresh ingest writes no ledger.

- A file corpus keeps its ledger in `upgrade_ledger.json` at the corpus root. The ledger records
  each migration's id and version when `upgrade run` applies it (`FilesystemStateStore.record_applied`
  in `src/podcast_scraper/upgrade/state.py`).
- Without a ledger, `upgrade status` reports the version in `corpus_manifest.json`,
  `produced_by.code_version`. A fresh ingest writes that field, with the code's version string, such
  as `2.7.0.dev0`. It is not a migration level.
- So a corpus built only by fresh ingests shows `Applied: none`, and every registered migration as
  pending, however new its code was.
- No command marks migrations as applied without running them.

A corpus in the database keeps its ledger in the `corpus.corpus_migrations` table instead.

## The three kinds of corpus migration

| Kind | Listed by | Run by | Checked against a measured outcome |
| --- | --- | --- | --- |
| File migrations below `0031` | `upgrade status`, `upgrade list` | `upgrade run` | no |
| File migrations from `0031` on | `upgrade status`, `upgrade list` | `upgrade run`; one with a non-empty plan runs alone (`--to`) | yes |
| Row migrations (`kind = "rows"`) | not listed by `upgrade status` | `upgrade run --database`, one at a time, with `PODCAST_DATABASE_MIGRATOR_URL` | yes |

From `0031` on, a migration is applied only as it was measured. The check is the outcome hook in
`src/podcast_scraper/upgrade/outcome_hook.py`. The migration's shipped outcome must exist and must
have been measured with the same set of earlier migrations applied. The code must be the measured
code. The per-item plan must equal the measured plan, or the run stops with exit code 4 and names
the differences. A file migration whose plan is empty on your corpus is applied and recorded
without a measurement. A row migration always needs its shipped outcome. No flag skips the hook.

## Which migrations touch your corpus

Most of the measured migrations are corrections to specific items of the platform's own published
corpus. Each one ships a list of the items it corrects, by natural id. On a corpus that lacks those
items:

- A row migration with a list refuses the whole run, with `no such item` or `is not a served item`,
  and writes nothing. It stays pending. Only the first pending row migration is ever tried, so it
  also holds back every row migration after it.
- A measured migration of either kind stops on the plan difference, because the measured plan
  names the platform's items.

The migrations that derive their change from your own stored data, with no list, are the ones that
can matter to your corpus. Read each one's module docstring under
`src/podcast_scraper/upgrade/migrations/`, and an installed extension's migrations in its own
package, before you decide. For a migration below `0031`, run `upgrade run --dry-run` first: it
prints each migration's counts and writes nothing.

## What to do with a corpus your product built

1. Keep your schema current with `db upgrade` ([Upgrade an extension to a newer platform
   commit](UPGRADING_AN_EXTENSION.md)).
2. Read `upgrade run --dry-run`. A migration that would change nothing needs nothing from you.
3. For a migration below `0031` that would change your items, read its docstring and its dry-run
   counts, and decide whether its change is right for your data.
4. Leave the measured migrations with item lists pending. They correct items your corpus does not
   hold.

Not covered: a way to record a fresh corpus as current, so that `upgrade status` shows only what is
yours. The platform has none; the pending list stays as it is.

## Related

- [Corpus upgrade framework](CORPUS_UPGRADE.md)
- [Upgrade an extension to a newer platform commit](UPGRADING_AN_EXTENSION.md)
- [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md)
