# Move a scheduled job to a data job

This guide moves one of your extension's scheduled jobs out of the server and into the jobs worker.
Do it when the job must run in a public, app-only deployment, or when you want retries and a run row
per attempt. Keep it a scheduled job when it reads the running app's state. The two kinds are
compared in [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md).

## Before you start

- **A scheduled job** your extension declares in `Extension.job_kinds`, with its entry under
  `scheduled_jobs:` in the corpus operator file `viewer_operator.yaml`.
- **The pipeline database URL** in `PODCAST_DATABASE_PIPELINE_RW_URL`. The worker writes one
  `ingestion_runs` row per attempt and refuses to start without a reachable database at head.
  With `PODCAST_DATABASE_JOBS_RW_URL` set as well, it writes those rows as `jobs_rw`. Your job
  then gets `pipeline_rw` only if it declares `DataJob(..., writes_corpus=True)`, so set that if
  it writes corpus rows.

## Steps

1. **Write a `DataJob`.** Its `run` takes a `JobRun` and does the job's work without the app. It must
   be idempotent per slot: an attempt after a failure or a restart repeats the work.

   ```python
   from podcast_scraper.extensions import DataJob, JobRun

   def fetch(run: JobRun) -> None:
       items = do_the_work(run.corpus_root, run.slot)
       run.record({"items": len(items)})

   FETCH = DataJob(run=fetch, max_attempts=3, backoff_s=60.0)
   ```

2. **Declare it, and remove the old kind in the same release.** Add it under `Extension.data_jobs`
   and remove the old kind from `Extension.job_kinds`. The worker stops if one kind is in both.

   ```python
   EXTENSION = Extension(name="yourext", data_jobs={"fetch": FETCH})
   ```

3. **Move the schedule entry.** Remove it from `scheduled_jobs:` in `viewer_operator.yaml`, and add it
   to the worker's own schedule file with the same `cron`:

   ```yaml
   data_jobs:
     - name: daily-fetch
       cron: "0 4 * * *"
       kind: fetch
       enabled: true
   ```

4. **Start the worker.**

   ```bash
   python -m podcast_scraper.cli jobs run --schedule jobs.yaml --corpus-root /path/to/corpus
   ```

   The worker runs until it gets SIGTERM or SIGINT. It exits with code 2 when it cannot start, and
   names why.

## Check the result

After the first slot, the run's row is in `ingestion_runs` with `job_kind` set to your kind and the
natural id `job:daily-fetch:<slot, UTC>:<attempt>`.

## If something goes wrong

| Symptom | Cause | Fix |
| --- | --- | --- |
| The worker exits with code 2 at start | No data job declared, an entry names a kind that is not a data job, no entry enabled, or the database is not configured, not reachable or not at head | Read the reason it prints; the full list is in [the data jobs worker](SERVER_GUIDE.md#data-jobs-worker-rfc-141-7) |
| The worker stops because a kind is declared twice | The kind is still in `job_kinds`, or two extensions declare it | Remove it from `job_kinds`, or rename one |
| The server's schedule fails with `scheduled job kind must be one of …` | `scheduled_jobs:` still names the kind, which is now a data job | Remove the entry from `viewer_operator.yaml` |

## Related

- [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md)
- [The data jobs worker](SERVER_GUIDE.md#data-jobs-worker-rfc-141-7)
