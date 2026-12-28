# Upgrade an extension to a newer platform commit

This guide moves your extension's pin from one commit of this repository to a newer one. You test
the extension against the new commit in a separate environment and on a copy of your database, list
the database migrations the new commit brings before anything runs them, then upgrade the real
database. It is for owners of a package that registers an `Extension` under the entry-point group
`podcast_scraper.extensions`.

Three terms used below:

- **Plane:** the database schema a server serves, `player` or `operator`. The `db` commands take it
  as `--plane`, and default to `$PODCAST_DB_PLANE`, else `player`.
- **History:** one ordered list of migrations. The database has one per plane (the kernel's), one
  for `shared`, one for `corpus`, and one per extension module. Where they live is explained in
  [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md).
- **Head:** a history's newest revision in the code you run.

## Before you start

- **Your current pin and the target commit.** The platform has no interface version, so you pin a
  commit hash ([Extension interface changes](EXTENSION_INTERFACE_CHANGES.md)). Below, `OLD` and
  `NEW` are the two hashes.
- **A clone of this repository**, to read the changes between the two commits.
- **Python 3.12 or later**, the version `pyproject.toml` requires.
- **A trial copy of your database** that you can upgrade and throw away. A PostgreSQL template copy
  works when nothing is connected to the source: `createdb -T yourdb yourdb_trial`.
- **The migrating role's URL for the trial copy** in `PODCAST_DATABASE_URL`. The `db` commands read
  it.

> **Warning: the compose stack upgrades its database when it starts.** If you run
> `compose/docker-compose.stack.yml`, its one-shot `db-migrate` service runs
> `db upgrade --plane player` on every `docker compose up`, before `api` starts. Once the stack's
> api image is built from `NEW`, the next `up` brings `shared`, `corpus`, the kernel and your
> modules to `NEW`'s heads, with no prompt and no listing first. Some of those revisions cannot be
> undone. Do steps 1 to 6 before you start the stack on a `NEW` image, and point a trial stack at
> the trial copy, not at your real database.

## Steps

1. **Read what changed for extensions.**

   ```bash
   git diff OLD NEW -- src/podcast_scraper/extensions.py src/podcast_scraper/content_types.py \
     src/podcast_scraper/stage_hooks.py src/podcast_scraper/read_hooks.py \
     src/podcast_scraper/db/migrations/_env.py
   ```

   Check each change against the fields and types your extension uses. The dated list in
   [Extension interface changes](EXTENSION_INTERFACE_CHANGES.md) says what each change does, and
   marks what became required. Your extension may import names from other modules too. List them,
   and check each one still exists at `NEW`:

   ```bash
   grep -rhoE "from podcast_scraper[a-z_.]* import [A-Za-z_, ]+" /path/to/your-extension | sort -u
   ```

2. **Install the new commit in a separate environment.** Keep your working environment as it is.

   ```bash
   python3 -m venv .venv-trial
   . .venv-trial/bin/activate
   pip install "podcast-scraper @ git+https://github.com/chipi/podcast_scraper@NEW"
   pip install -e /path/to/your-extension
   ```

   If your extension needs extras, name them in the first install, for example
   `pip install "podcast-scraper[llm] @ git+https://github.com/chipi/podcast_scraper@NEW"`. The
   extras are listed under `[project.optional-dependencies]` in `pyproject.toml`.

3. **Run your extension's tests in that environment.**

   ```bash
   python -m pytest /path/to/your-extension/tests
   ```

   Every test passes before you go on. If a test fails, find the matching change in step 1's diff.

4. **List the migrations the new commit would run on the trial copy, without running them.** For
   each plane your deployment serves:

   ```bash
   python -m podcast_scraper.cli db status --plane player
   ```

   Each history prints its current and head revision. The plane, `shared` and `corpus` lines are
   each followed by their last applied revisions, one line each with the time and duration. The
   command exits with code 2 when any history is behind. An example, with one extension module:

   ```text
   plane player: current 0003_kernel_stores, head 0003_kernel_stores
     2026-11-06 10:12:44Z  0003_kernel_stores  41 ms
   schema shared: current shared_0001_app_releases, head shared_0001_app_releases
     2026-11-06 10:12:43Z  shared_0001_app_releases  12 ms
   schema corpus: current corpus_0038_documents_retired, head corpus_0042_support_score
     2026-12-20 08:01:09Z  corpus_0038_documents_retired  230 ms
   module yourext on plane player: current yourext_0004, head yourext_0004
   ```

   To see the SQL itself, without running it:

   ```bash
   python -m podcast_scraper.cli db upgrade --plane player --sql
   ```

   The corpus migrations that change stored data are listed apart, and `upgrade status` does not
   list the row migrations:

   ```bash
   python -m podcast_scraper.cli upgrade status
   ```

   Most of those listed are corrections to items of the platform's own corpus, not yours. Which
   ones touch your corpus is explained in
   [Which corpus migrations apply to your corpus](CORPUS_MIGRATIONS_FOR_YOUR_CORPUS.md).

5. **Upgrade the trial copy, and start your extension against it.** Check that
   `PODCAST_DATABASE_URL` still names `yourdb_trial`, then:

   ```bash
   python -m podcast_scraper.cli db upgrade --plane player
   ```

   Each history prints its revision and what was applied. The command exits with code 1 if any
   history is not at its head afterwards. The same example, upgraded:

   ```text
   schema shared: shared_0001_app_releases (head shared_0001_app_releases)
   applied: nothing
   schema corpus: corpus_0042_support_score (head corpus_0042_support_score)
   applied: corpus_0039_document_kinds, corpus_0040_job_kind, corpus_0041_written_kinds, corpus_0042_support_score
   plane player: 0003_kernel_stores (head 0003_kernel_stores)
   applied: nothing
   module yourext on plane player: yourext_0004 (head yourext_0004)
   applied: nothing
   ```

   Start the server with your extension installed against the trial copy, and run the checks you
   run after a deploy. Then ingest one item of each of your content types into the trial copy. A
   type can load and pass your tests and still have its documents refused by the corpus writer at
   the first write, for a declaration that became required.

6. **Back up the real database.**

   ```bash
   pg_dump --format=custom --file yourdb-before-NEW.dump yourdb
   ```

7. **Upgrade the real database.** Point `PODCAST_DATABASE_URL` at the real database, run
   `python -m podcast_scraper.cli db upgrade --plane player` for each plane, then move the pin in
   your extension's dependencies to `NEW`.

## Check the result

```bash
python -m podcast_scraper.cli db status --plane player
```

The command exits with code 0 and every history line shows `current` equal to `head`. The server
starts: it refuses with `DatabaseNotReady` when any history is behind.

## If something goes wrong

| Symptom | Cause | Fix |
| --- | --- | --- |
| The server refuses with `DatabaseNotReady … behind head` | A history was not upgraded | Run step 7's `db upgrade` for that plane |
| Your tests fail in step 3 | An interface your extension uses changed | Read the change in step 1's diff; adapt the extension, or stay on `OLD` |
| You need to go back to `OLD` after step 7 | — | Start `OLD`'s code on the upgraded database. The readiness check accepts a database ahead of the code and logs a warning. To restore the database too, restore step 6's dump. |
| You need to undo one corpus row migration | — | Set `PODCAST_DATABASE_MIGRATOR_URL` to the migrator role's URL, run `python -m podcast_scraper.cli upgrade undo --migration <id> --dry-run`, then run it again without `--dry-run`. It refuses if a row changed since the apply. |

How far each history can be undone:

- Kernel and shared revisions have no `downgrade()`.
- Some corpus revisions have a `downgrade()` and some do not. Do not rely on one.
- To go back, run the previous code on the newer database, or restore your backup.

## Not covered

- Your own module's migrations: you write and order them (`DbModule.after`), and you decide
  whether they can be undone.
- Container images: this guide installs from a commit. If you deploy an image, build it from `NEW`
  and run steps 3 to 5 against it.

## Related

- [Extension interface changes](EXTENSION_INTERFACE_CHANGES.md)
- [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md)
- [Corpus upgrade guide](CORPUS_UPGRADE.md), for the corpus row migrations
