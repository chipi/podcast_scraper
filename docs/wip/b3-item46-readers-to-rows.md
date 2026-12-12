# Batch 3 item 46: the five operational tables' readers move to rows

Follows item 38, which added row writers beside the file writers for `corpus_incidents`,
`run_item_outcomes`, `processing_stages`, `parked_items` and `source_events`
(`db/operations_rows.py`). Item 46 is planned under the corpus change method: it writes prod
rows. These are the database session's decisions of 2026-12-11, recorded here so the plan
starts from them.

## Carried from item 38

- **Readers.** Today each table's facts are read from its file:
  - incidents: `corpus_operations.py:566-611`;
  - run outcomes: `index.json`, `corpus_operations.py:470-490`;
  - stages: the manifest, `corpus_operations.py:451`;
  - parked: `episode_park.parked_entry`, `list_episodes` and the CLI;
  - show events: `show_metadata.py:189-192`.

  Item 46 moves each to its table.
- **Backfill.** The files already on prod are imported into the rows before the readers move, so
  no reader loses history. It runs under the method: record, prediction, gate.
- **Strict.** Item 38's writers never raise, even under `PODCAST_CORPUS_WRITE_STRICT`, which prod
  sets (infra `config/prod-settings.env:114`, staged by `deploy-prod.yml:477`). On failure they
  count and log one ERROR line. Item 46 switches them to strict when the readers move. The catch
  in `operations_rows._write` says so.
- **`processing_stages` lookup cost.** The table has no unique key, and a stage written before
  its item exists has `item_id` NULL. So the upsert matches it by `detail->>'episode_id'`, which
  has no index. Two steps:
  - measure first, from prod: the count of `processing_stages` rows with `item_id` NULL after a
    week of nightlies;
  - then plan a partial index on `(detail->>'episode_id') WHERE item_id IS NULL` (a corpus
    migration).

## What the readers needed that the rows lacked

Dated: 2026-12-12. Public session; a read of `src/podcast_scraper` at 2cada9292, the load-bearing
claims re-read by hand.

| Record | Reader | Gap, and the decision (database, 2026-12-12) |
| --- | --- | --- |
| incidents | the batch rollup (`finalize_multi_feed_batch`) | A byte-offset window: now the rows after a high-water `incident_id` taken at the batch's start. `episode_idx` had no column: `corpus_0036` adds it. |
| run outcomes | the refusal skip gate (`_still_refused`); `corpus-status` | The refusal row lacked `requested` and was written only under `--run-id`: now it carries `requested`, `title`, `detected`, under the run's real key. `corpus-status` read `feeds/<feed>/index.json`, which no run writes (0 of 81 feeds on the rehearsal copy): it now lists sources and their newest run's failed episodes. |
| manifest | `read_stage`, `update_stage` | A per-run-directory file read and rewritten per stage: now `processing_manifests`, one row per (episode, run directory) with the stage blocks and roll-ups (shape A, keyed A1), merged in one statement under the row's lock. |
| parking | `parked_entry`, `commit_batch`, the CLI | Rows were written only when parked, so counting could never reach the threshold from rows: `parked_at` is now NULL while counting, and the whole state changes in one transaction. |
| show events | `show_metadata._fold_events` | Grouped by file name and mtime: now by run, newest first, from `source_events`. |

The run key: one interface, agreed with ingestion: `workflow.run_key.run_key_of(cfg)`, the
`--run-id` else the run directory's name that `orchestration._run_key` binds at the run's start.

Strict: the writers raise under the strict setting, except the batch's per-feed incident handlers
in `cli.py` and `service.py` (`row_may_raise=False`): recording one feed's failure must not end the
remaining feeds.

Without a pipeline database the readers keep the files, which are still written. With one, the
refusal gate also reads the record file when no row exists (R1): a refusal written before item
46 that 0079 cannot tie to an episode id (the file is named by a hash of the id and holds no id,
feed or run) stays a refusal. On the rehearsal copy that is 2 of 4.

## The 0079 backfill (to do)

- A row migration reading the files under a `corpus_dir` option, receipts and undo through
  `Rows`, the full method; measured on the rehearsal copy's files; prod's counts at the lock, on
  the operator's go.
- It runs after Common's m0062 wherever both run: m0062 writes manifest files directly.
- Rehearsal copy (`snapshots/rehearsal-final/corpus`): 427 incident lines, one parked episode, 4
  refusal files (2 matched), 4485 manifests over 3612 episodes (667 with more than one run's),
  7440 show-event files in 80 feeds, 8726 run `index.json` files.
