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
