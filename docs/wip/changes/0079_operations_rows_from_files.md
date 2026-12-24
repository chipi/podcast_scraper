---
id: 0079_operations_rows_from_files
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 46's backfill, 2026-12-12)
touches:
  - src/podcast_scraper/upgrade/migrations/m0079_operations_rows_from_files.py
  - src/podcast_scraper/upgrade/cli_handlers.py
  - tests/integration/upgrade/test_m0079_operations_rows_from_files.py
---

# 0079: the operations files' history becomes rows

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Registered at the lock,
after 0078 and after Common's m0062 (m0062 writes manifest files directly); `upgrade/registry.py`
is not edited here. The run is `upgrade run --database --corpus-dir PATH`, on the operator's go.
Rung 2: every row is copied from a file the corpus already stores; nothing is derived or called.

## 1. Intake

Dated: 2026-12-12

- **Why.** Item 46 (ee9accf6c, `docs/wip/b3-item46-readers-to-rows.md`) moved five readers to rows
  when the pipeline database is configured: the incident window, the parked state, the language
  refusal gate, the processing manifest, the show-event fold, plus `corpus-status`. The writers
  (item 38) write rows from the deploy on. The history before it is only in files, so without a
  backfill each reader answers from an empty table on prod: the parked episode runs again, a
  refused episode is downloaded again (R1's file fallback covers only refusals with no row),
  `show.json`'s recent runs are empty, `corpus-status` shows no failures.
- **Prod's tables are empty.** `m0068_measure` (prod's 2026-12-11 state) holds 0 rows in
  `corpus_incidents`, `parked_items`, `run_item_outcomes` and `source_events`, and has no
  `processing_manifests` (`measure_0079e.py`, scratchpad). Item 38's writers are not deployed there.
- **Prod's files are not read.** Their counts come at the lock, on the operator's go. Everything
  below is measured on `snapshots/rehearsal-final/corpus` against a copy of `m0068_measure`, whose
  `ingestion_runs` hold a row for the same 8,721 run directories as the rehearsal DB's.

## 2. Outcome and baseline

Baseline, the rehearsal files (`measure_0079.py`, `probe_0079b.py`, `probe_0079c.py`,
`probe_0079d.py`, `measure_0079e.py`, scratchpad):

| Files | Count | Detail |
| --- | --- | --- |
| `corpus_incidents.jsonl` | 512 lines in 47 files | 427 at the root; 85 in 46 run directories (single-feed runs whose output was the run directory). None of the 85 equals a root line, exactly or on (time, episode, category). |
| `parked_episodes.json` | 1 entry | at the root; `ParkedByHand`, parked 2026-11-17 |
| `.language_refusals/*.json` | 4 files | named by sha1 of the episode id, no id, feed or run inside; 2 match an episode id in a metadata file |
| `*.manifest.json` | 5,661 files | 4,485 under `feeds/*/run_*/transcripts`, 1,176 under `sources/*/*/run_*/transcripts`; every one holds `episode_id`; 45 (episode, run directory) pairs have two files, none across the two layouts |
| `show_events/*.jsonl` | 7,820 events in 7,440 files | each line holds `ts` and `run_id`; 80 feed directories, all with a `sources` row |
| run `index.json` | 8,726 files, 47,626 entries | 5,337 `ok`, 569 `failed`, 41,720 `skipped` |
| news run `index.json` (`sources/*/*/run_*`) | 120 files | 1,176 `ok`; no news run has an `ingestion_runs` row (all 9,714 rows with a source are podcast sources, `probe_0079i.py`) |
| run directories | 8,849 | 8,721 have an `ingestion_runs` row (key: the directory name, or its uuid when the run was given `--run-id`); 128 do not |

## 3. Diagnosis by loss

Each file kind maps to the row the live writer writes for it (`db/operations_rows.py`). What a
file holds that its row cannot, or a row needs that no file holds:

- **Incidents.** A line has no run key. The live caller passes the run's key (`run_key_of(cfg)`
  or the run directory), so a live row of a run has a `run_id`. A run-level file's run is its
  directory. A root line gets none, as the live writer gives none with no run key. 2 run-level
  lines are of a run directory with no row. `created_at` is the line's `occurred_at`; the live
  row's is `now()`, the same moment.
- **Parked state.** The entry's `parked_at` and `failures` carry over; `stage` from the last
  failure, as `apply_park_state` does.
- **Refusals.** The live writer's row needs a `run_id` (not nullable) and states the episode id.
  The 2 matched files take the run of the metadata file that matched. The 2 unmatched stay files;
  item 46's R1 fallback reads them while no row exists. All 4 files hold `requested`, `detail`,
  `title` and `detected`, the keys the live row's `detail` holds (`episode_processor.py`, the
  refusal's write); a file lacking one would give a row lacking it, as the file reader gives.
- **Manifests.** Keyed by (episode id, run directory name). The file-mode reader is `read_stage`
  (`processing_manifest.py`), by the current transcript's path (`manifest_path`, transcript base
  plus `.manifest.json`); `metadata_generation.py:4203` writes the same file by path. No reader
  globs `*.manifest.json` (`grep` of `src/` for `.manifest.json` and `manifest_path(`; the
  `corpus_delta.py` hits are another manifest). In 44 of the 45 doubled pairs one file has a
  metadata file under its stem and the other does not: the other is an older title's manifest
  left behind (`probe_0079d.py`), which no reader reaches. In the 45th neither has one; the choice
  there is arbitrary. Every file holds only `MANIFEST_FIELDS`; `git_sha` is null in 756 (the
  column is nullable); both times end in `+00:00` in all 5,661 (`measure_0079f.out`).
- **Show events.** 262 events are of the 128 run directories with no run row: their `run_id` is
  NULL, which `recent_source_events` groups as events of no known run. The live row's
  `created_at` is `now()`; the backfill's is the line's `ts`, the moment it was written.
- **Run outcomes.** `index.json` lists every episode of the feed and decides its status from the
  files first (`run_index.py:661-698`, `839-840`); the live writer writes the status map
  (`_build_status_map`, `run_index.py:91-111`; `orchestration.py:1853`), the episodes the run
  recorded. So:
  - a `skipped` entry has no live counterpart: not imported;
  - an entry with no map trace (its `error_type`, `error_message` and `error_stage` all null) has
    none either: on the rehearsal files there is none among the 5,906 `ok` and `failed`
    (`measure_0079f.out`);
  - an `ok` entry the map recorded `failed` (metadata present overrides it) reads `ok`: 16 `ok`
    entries carry an `error_type`, the most that can be;
  - the failed set is checked against a second source: the run's own summary in
    `ingestion_runs.summary.failure_summary.failed_episode_ids`, written from the same metrics
    as the map. On the rehearsal files every run agrees: 112 runs hold a failure summary and
    their 569 failed entries; the other 8,609 runs have none and 0 failed entries
    (`measure_0079g.py`). This reaches `corpus-status` (`source_run_status`), which counts
    `failed` rows of each source's newest run.

## 4. Prediction

Dated: 2026-12-12

- **One transaction.** The inserts, receipts and the verify run in the apply's transaction
  (`upgrade/rows.py`, `run_migration`); a failed verify or a refusal rolls all of it back.
- **The rules.**
  1. *Refused unless empty* (superseded by revision 1 below: merge around live rows). The run is refused before it writes if any of the five tables holds a
     row. Then nothing live is duplicated, and the history gets lower ids than anything written
     after it: `recent_source_events` orders runs by `max(event_id)` (`operations_rows.py:578-590`),
     and the incident window counts ids above a mark taken at a batch's start (`193-216`). A
     second apply is refused by the framework; undo first.
  2. *Incidents:* every line of `<corpus>/corpus_incidents.jsonl` and of
     `<corpus>/feeds/*/run_*/corpus_incidents.jsonl`, merged and inserted in `occurred_at` order,
     the live writer's columns, `created_at` = `occurred_at`. `run_id` of a run-level line:
     `resolve_run_id` with the line's `feed_url` and the run directory's keys, the uuid in its
     name first (a run given `--run-id`), then the name.
  3. *Parked:* each entry of `<corpus>/parked_episodes.json`, as `apply_park_state` writes it.
  4. *Refusals:* a file whose name is the sha1 of an episode id held by a metadata file under
     `feeds/*/run_*/metadata`, whose run directory has a row: one `run_item_outcomes` row,
     `language_refused`, `detail` = the file's fields plus `episode_id`, `created_at` = the file's
     mtime. Other files: none.
  5. *Manifests:* each `*.manifest.json` under `feeds/*/run_*/transcripts` and
     `sources/*/*/run_*/transcripts`, its `MANIFEST_FIELDS` as they are, key (`episode_id`, run
     directory name). A missing `updated_at` takes `generated_at`, then the file's mtime, and the
     other way round; `stages` `{}`, `quality_flags` `[]` and `cost_usd_total` 0 when missing (the
     table's defaults); another key is dropped. A doubled key keeps the file with a metadata file
     under its stem; else the newer `updated_at`.
  6. *Show events:* each line, `source_id` from the feed directory's `show.json` feed id,
     `run_id` from `resolve_run_id` with `show.json`'s feed URL and the keys: the line's `run_id`,
     then the file's run directory name's uuid, then the name. `created_at` = `ts`. Inserted in
     `ts` order over all feeds: that order is the one `recent_source_events` ranks runs by, each
     run by its newest event.
  7. *Run outcomes:* each `ok` or `failed` entry of a run `index.json` whose run has a row
     (`resolve_run_id` with the index's `feed_url` and the directory's keys) and that carries a
     map trace: `outcome` = the status, `detail` = `episode_id`, `error_type`, `error_message`,
     `stage` (the entry's `error_stage`), the live writer's keys; `item_id` as the live writer
     finds it; `created_at` = the index's `created_at`. In index order, so `sample_error` is the
     index's first failed entry.
- **Predicted on the rehearsal files and a copy of `m0068_measure` at corpus_0036:**

| Table | Rows | Detail |
| --- | --- | --- |
| `corpus_incidents` | 512 | 83 with a `run_id`; 427 root lines and 2 run-level lines without |
| `parked_items` | 1 | `parked_at` 2026-11-17T08:15:20Z |
| `run_item_outcomes` | 5,867 | 5,296 `ok`, 569 `failed`, 2 `language_refused` |
| `processing_manifests` | 5,616 | 5,661 files less the 45 doubled |
| `source_events` | 7,820 | 7,558 with a `run_id`, 262 without |

19,816 receipts (512 + 1 + 5,867 + 5,616 + 7,820). Not written: 41 `ok` entries of runs with no
row; 1,176 `ok` entries of the 120 news runs, which have no row (the live writer returns
`no_run` for them too); 41,720 `skipped` entries; 2 unmatched refusal files; 45 left-behind
manifests.

- **Reached:** the five tables. **Must not move:** every other table; the files (read only).
- **Derived surfaces.** None is built from these tables: the readers read them at the time of the
  call (`park_entries`, `latest_refusal`, `manifest_of`, `recent_source_events`,
  `source_run_status`, `incident_high_water`/`incidents_after`, called from
  `corpus_operations.py`, `episode_park.py`, `episode_processor.py`, `processing_manifest.py`
  and `show_metadata.py`; `grep` of `src/` for the six names). `show.json` is rewritten from the
  fold at a feed's next finalize, not by this run.
- **The verify, in the apply's transaction, each a check that can fail** (superseded by revision
  1's verify below: the counts are the live rows plus the rows written):
  - each table's row count equals the count of what the rules selected;
  - each run's `failed` rows name exactly its summary's `failure_summary.failed_episode_ids`
    (none when the summary has no failure summary): a second source, not the index;
  - through the readers on the apply's connection: `park_entries` equals the parked file's
    `episodes`; `latest_refusal` of each matched id equals its file's fields plus the id,
    unless a live refusal of that episode is newer (the reader takes the newest by
    `created_at`, then `outcome_id`; the fable advisor's review, 2026-12-14);
    `manifest_of` of every kept file equals the file, times compared parsed;
    `recent_source_events` of each source with events lists its runs newest first by the files'
    newest `ts`.
- **Undo** deletes the inserted rows from the receipts; the tables are empty again, if nothing
  live wrote to them in between (the same condition as rule 1's).

### Revision 1: merge around live rows (database's ruling)

Dated: 2026-12-12T17:29

Database, 2026-12-12, after the first measure: rule 1 let one pipeline job on the new images before
0079 block the history behind live rows, leaving the operator a hand delete on prod at the lock.
Ruling: merge, keep the run-sheet guard as well (no batch during 0079; ingestion told).

- **Rule 1 becomes:** a live row is never changed or deleted. History is added where no row
  stands for it:
  - `parked_items`: a `park_key` with a row is skipped, a released row included (history adds
    nothing a live row has decided);
  - `processing_manifests`: an (`episode_id`, `run_dir`) with a row is skipped;
  - `run_item_outcomes`: a (`run_id`, `detail->>'episode_id'`, `outcome`) with a row is skipped;
  - `corpus_incidents` and `source_events` have no natural key, and a live job writes each one to
    its file and its row: the history is the entries strictly older than the table's oldest row
    (`occurred_at` / `ts` against `created_at`); none when the table is empty is a cutoff of
    none. Entries at or after the cutoff are counted (`*_at_or_after_cutoff`): on prod they are the
    minutes between the deploy and 0079, already rows unless a live row write failed, in which
    case the file alone keeps them. An entry with no time of its own is dated by its file's
    mtime; one that lands at or after the cutoff that way is counted apart
    (`incident_undated`, `event_undated`), since it may be old history in a file written since.
- **The reader's order:** `recent_source_events` ranks runs by `max(created_at)`, then
  `max(event_id)`, and lists a run's events by (`created_at`, `event_id`). The backfill sets
  `created_at` from each event's own `ts`, so a history event inserted after a live one still
  reads older. A live row's `created_at` is `now()` at its write, so the live order is unchanged.
- **The incident window** stays by id: a batch running during 0079 would count history incidents
  in its window, which the run-sheet guard prevents; a miss costs a noisy window report.
- **Undo:** deletes the rows written, by their receipts; a live row has none and is never touched.
  A history row a live job updated after the apply (a parked entry, a manifest) is deleted with
  that update.
- **Verify:** each table's rows equal the rows before the run plus the rows written; every live
  row is byte-equal after the run; the failed-against-summary check covers the runs written; the
  reader checks cover the keys written, and `recent_source_events` is checked against the merged
  order (live and history, by time).
- **Predicted, empty tables:** the same counts as before (section 7). **With live rows seeded**
  (one per table, newer than every rehearsal entry, and one colliding manifest key, park key and
  outcome key): the colliding keys are skipped (3 fewer), the live rows unchanged, every
  rehearsal incident and event older than the live rows still written.

## 5. Acceptance

A fresh reader (sonnet reviewer, `Review budget: minutes 5`), 2026-12-12, before any code: "RESULT:
additions", nine findings, all taken into sections 3, 4 and 10:

1. Rule 7 copied the index's file-derived status, not the live writer's map, and its verify was
   circular. Now: the map-trace condition, the 16 `ok` entries named, and the verify against the
   run summary's failed ids (a second source), measured first (`measure_0079f.py`, `g`).
2. Rule 5's NOT NULL columns and time format: fallbacks named; the files measured (no extra keys,
   all `+00:00`).
3. The doubled manifest: `read_stage` named as the only reader by path; the 45th pair's choice
   named arbitrary.
4. Rule 1 and the order: incidents now ordered by `occurred_at`; a second apply's refusal stated;
   the way out when rule 1 refuses at the lock (section 10).
5. Rule 6's run key: the keys and the feed URL `resolve_run_id` is called with; `created_at` =
   `ts` named a departure from the live `now()`.
6. Refusal `detail` keys: all 4 files hold `detected`; a file lacking it gives what the file
   reader gives.
7. One transaction; undo's condition.
8. Other readers: the six reader names grepped over `src/`.
9. The incidents' run split explained.

It did not open: `operations_rows.py:1-99` and `720-`; `run_index.py:1-90`, `876-`;
`processing_manifest.py:40-95`, `245-356`, `417-570`; `episode_processor.py`'s R1 gate;
`show_metadata.py`, `corpus_operations.py`, `cost_monitoring.py`, `episode_park.py`,
`text_in.py`, `service.py`, `cli.py` beyond a grep; `upgrade/rows.py` outside `575-640`;
`cli_handlers.py`; the measurement scripts.

## 6. Build

Dated: 2026-12-12

Tests first (`tests/integration/upgrade/test_m0079_operations_rows_from_files.py`; collection
failed on the missing module before the code), then the module, the readers' `conn` keyword
(`db/operations_rows.py`: `park_entries`, `latest_refusal`, `manifest_of`, `recent_source_events`,
`source_run_status` read on a given connection, so the verify reads the apply's own rows through
them) and `upgrade run --database`'s `corpus_dir` option (`cli_handlers.py`: `--corpus-dir`, or
`$CORPUS_DIR`/`$OUTPUT_DIR` as for the file migrations). The tests:

- each file kind becomes its rows, with the live writer's columns and `detail` keys; a run given
  `--run-id` and one not; a run directory with no row; a doubled manifest keeps the current
  title's; a `skipped` entry and an entry with no map trace are not written;
- the readers answer from the rows as from the files;
- each of the five tables holding a row refuses the run, nothing written (superseded: revision 1's
  build replaced these five cases);
- no `corpus_dir` refuses the run;
- a run whose summary names other failed episodes fails the verify, nothing written;
- the dry run writes nothing and counts the same;
- a second apply is refused; undo empties the tables; apply again writes the same;
- the files are left as they were (bytes and mtimes).

`pytest` of the file: 12 passed. Mutants: the map-trace filter dropped, 3 failed; the doubled
manifest chosen by time alone, 2 failed. `test_rows.py`'s option tests: 2 passed (the new
`corpus_dir` one, and the `search_index` one now clears `$CORPUS_DIR`/`$OUTPUT_DIR`).
`test_operations_rows.py` with the readers' change: passed in the same run as 0079's (79 passed,
1 failed: the seed bug since fixed in 0079's test).

### Revision 1's build

Tests first: the five "a table holding a row refuses the run" cases became
`test_live_rows_are_kept_and_history_is_added_around_them` (a live row in each table, three
colliding on a key; kept byte-equal, history added, the merged event order, undo leaves the live
rows) and `test_the_cutoff_splits_incidents_on_each_side`; `test_operations_rows.py` gains
`test_runs_rank_by_their_newest_events_time_not_its_id`. An incident or event with no time takes
its file's mtime. `pytest` of both files: 78 passed. Mutants: the reader back to `max(event_id)`,
2 failed; the incident cutoff off, 1 failed.

## 7. Measure

Dated: 2026-12-12

`measure_0079_run.py` (scratchpad): `c79_measure`, a TEMPLATE copy of `m0068_measure` on the local
test server, brought to corpus_0036 by `migrate.upgrade_corpus`; 0079 against the rehearsal files;
dropped after.

| | Predicted | Measured |
| --- | --- | --- |
| `corpus_incidents` | 512, 83 with a run | 512, 83 with a run |
| `parked_items` | 1 | 1 (`26d7aade-…`, 2026-11-17 08:15:20+00, `transcription`) |
| `run_item_outcomes` | 5,867: 5,296 `ok`, 569 `failed`, 2 refused | 5,867: 5,296 `ok`, 569 `failed`, 2 `language_refused` |
| `processing_manifests` | 5,616 | 5,616 |
| `source_events` | 7,820, 7,558 with a run | 7,820, 7,558 with a run |
| receipts | 19,816 | 19,816 |
| not written | 41 + 1,176 `ok` with no run; 41,720 `skipped`; 2 refusals; 45 manifests | 1,217 with no run; 41,720 `skipped`; 2 refusals unmatched; 45 manifests left behind; 0 with no map trace; 2 incidents with a NULL run |

- Verify: ok, "19816 row(s) as written; 1733 run(s)' failed rows match their summaries; the readers
  read 1 parked, 2 refusal(s), 5616 manifest(s) and 80 source(s)' events as the files hold them".
- Times: dry run 19.3 s, apply 18.7 s, undo 5.7 s (19,816 receipts restored; all five tables 0).
- The dry run left all five tables at 0.
- 5,841 of the 5,867 outcomes have an `item_id`: 26 name an episode with no `content_items` row,
  as the live writer leaves them.

### Revision 1's measure

`measure_0079_merge.py` (scratchpad, output `measure_0079_merge.out`): `c79_merge`, a TEMPLATE copy
of `m0068_measure` at corpus_0036; dropped after.

- **Run A, empty tables:** 512, 1, 5,616, 5,867, 7,820 written; 19,816 receipts; every cutoff and
  live-row count 0; verify ok ("19816 row(s) written around 0 live row(s) … 1733 run(s)' failed
  rows match their summaries …"); apply 19.1 s; undo 19,816 receipts in 5.8 s, all tables 0.
- **Run B, five live rows seeded** (one per table, `now()`, three colliding on a key run A wrote:
  park key `26d7aade-…`, manifest (`000a26a5-…`, `run_03c9954e-…_20260906-034150`), outcome
  (run 893, `substack:post:212722114`, `failed`)): 512 incidents and 7,820 events written (none at
  or after the cutoff, all older than `now()`), parked 0, manifests 5,615, outcomes 5,866 (one
  each skipped as a live row); 19,813 receipts; verify ok ("19813 row(s) written around 5 live
  row(s), the live rows unchanged …"); apply 21.5 s. The live rows are in the tables byte-equal
  after; undo restores 19,813 receipts and leaves exactly the five live rows.
- As predicted in revision 1: the colliding keys skipped (3 fewer), the live rows unchanged, all
  older history written.

### Batch 3's lock rehearsal on rhx (2026-12-19)

rhx is a restore of prod's 2026-12-18 dump, brought to corpus_0037, with 0068 and 0070-0078
applied in registry order. Its corpus holds the files this migration reads, laid by Infra from
`snapshot-prod-20261218-143259` (prod's 2026-12-18 files): exactly the twelve patterns it opens or
globs, 37,654 files, 113,969,382 bytes, none missing (Infra's count; 10,718 `index.json` read here,
10,238 under `feeds/` and 480 under `sources/`). Nothing else of prod's corpus is there.

- The gate report, `0079_operations_rows_from_files.gate.json`, was measured 13:38:21Z at
  `rehearsal/batch-3-lock` 8dc49f9b3 (after #2791 and the turn-prefix fix merged; code digest
  23d5efcd), clean tree, `--corpus-dir /work/infra/rhx/corpus` (the option added to the gate in
  that commit), in a transaction rolled back on rhx itself.
- Written: `corpus_incidents` 538, `parked_items` 2, `processing_manifests` 9,081,
  `run_item_outcomes` 7,916, `source_events` 9,373; 26,910 rows, around 0 live rows (the five
  tables hold no live row on prod's 2026-12-18 dump).
- Not written: 45 manifests left behind; 2,633 outcomes with no run; 41,730 skipped entries; 3
  refusals unmatched; every cutoff and live-row count 0. The counter
  `not_written_incident_run_id_null` (2) names incidents written with a NULL `run_id`: they are
  inside the 538 (453 root lines plus 85 run-level lines, the reviewer's count).
- Verify ok: "26910 row(s) written around 0 live row(s), the live rows unchanged; 2152 run(s)'
  failed rows match their summaries; the readers read 2 parked, 2 refusal(s), 9081 manifest(s) and
  80 source(s)' events as the files and the live rows hold them".
- There is no prod prediction to compare with (§1: prod's files are counted at the lock). Against
  the rehearsal files, the differences follow from prod's files (the step-8 reviewer's counts on
  the laid files, 2026-12-19):
  - incidents 538 against 512: the root file holds 453 lines against 427; the 85 run-level lines
    are unchanged;
  - parked 2 against 1: one new counting entry (`item:news_article:a022d5ed…`, one `NotFetched`
    failure, `parked_at` null, below `park_after_failures` 2);
  - manifests 9,081: 9,126 files less the same 45 doubled pairs;
  - events 9,373: the lines of 8,953 `show_events` files;
  - refusals: 5 files against 4; 2 match an episode's metadata and are written, 3 do not (a
    refused episode normally has no metadata) and stay files.
- **The 2,633 outcomes with no run, and a correction to §1-§2.** The record says no news run has
  an `ingestion_runs` row. That is false on prod's dump: 181 runs have no `source_id`, 180 of them
  with a natural id `<key>:podcast:sha256…`, the source part derived from a news feed URL, whose
  `sources` row does not exist. Resolved as the migration resolves them (`run_keys`, the index's
  `feed_url`, `ops.resolve_run_id`; read-only, `m79_news_runs.py` in the scratchpad):
  - of the 4,293 news outcomes, 1,701 attach by an exact natural id to one of those runs, every
    one a run with no source, and 2,592 find no run; all 346 news index files state a
    `feed_url`, so none reaches the key-only fallback;
  - 2,592 news outcomes, and by difference 41 from `feeds/`, make the 2,633.
- `rows_changed` is 26,910 with 24,566 plan rows; every sidecar entry is `{}`, so the plan's
  `inputs_sha256` are one hash and the outcome hook's plan comparison tests the plan's keys and
  counts, not per-key inputs.
- Common's m0062 (the order note in the header): its record is `status: withdrawn`, never applied
  on prod, and 0076 replaced it. It writes no manifest at the lock, so the 9,081 stand.

## 8. Verdict

The prediction holds on every count, the verify's second source agrees for all 1,733 runs, and
undo restores. Not yet measured: prod's files (at the lock, on the operator's go).

A first fresh read of the final code (sonnet reviewer, 2026-12-12, launched with "Review budget:
minutes 10" and no token budget, so it is not this step's §4a review; about 8 minutes, 63,164
tokens): "ACCEPT WITH NOTES", no blocker; both test files 78 passed in its own run; every number in
section 7 matched the `.out` files. Its notes, taken into the record:

1. Undo after a live update: a history row of `parked_items` or `processing_manifests` that a live
   job later updates (`apply_park_state`'s upsert, `merge_manifest_stage`) is deleted by undo with
   the live update. Now in "Undo" (section 4, revision 1) and "Not covered".
2. A live write during the apply makes the verify's count check fail and rolls all of it back:
   safe, now stated (section 10).
3. The verify's failed check covers only runs with a written outcome; a run whose outcomes were
   all skipped is not checked, and a written run holding a live failed row of another episode
   would fail the verify (the safe direction). Now in "Not covered".
4. The reader's new order ships with 0079 and changes a live reader: now in section 10 and "Not
   covered" (for live rows, `now()` per transaction gives the same order as the ids for
   transactions that do not overlap (step-8 review, open call (a)), clock skew
   between writers aside).
5. Entries at or after the cutoff are counted, never written: now in "Not covered".

The §4a review follows, on this record.

Review budget: minutes 10, tokens 70000

The step-8 reviewer (sonnet, fresh; not the builder, not a step-5 reader), 2026-12-12, inputs as
paths, ran both test files (78 passed, 11.4 s), wrote nothing. Its block (its own minutes, "~5",
recorded as 5):

```text
REVIEW 0079_operations_rows_from_files 2026-12-12 commit (working tree on eb9d09b84) reviewer Sonnet (fresh) minutes 5
PREDICTION vs MEASURE: 11 count lines compared, 11 equal, 0 differ
REQUIRED ITEMS: refusals no corpus_dir, no feeds/ (untested), failed verify rolls back; undo recorded (19,816 and 19,813 restored, B leaves the live rows); second apply refused; live rows kept (byte-equal); not-covered present
AFTER-STATE READ: B_after against B_before plus written; B_after_undo_equals_live; the src diff against eb9d09b84; the measure ran after the last source edit; the 5 section-8 notes taken in
OPEN CALLS: (a) the live-order claim holds only for non-overlapping transactions; (b) the cutoff paths measured at 0 on rehearsal, tested on fixtures; (c) stale pre-revision text in sections 4, 6, 10; (d) a released live park row still blocks history; (e) live id order kept by the whole-row compare; (f) a live failed row of another episode in a written run fails the verify (stated)
DOUBTED NUMBER: none
VERDICT: GO WITH CONDITIONS  code, tests and measure agree with revision 1; fix the stale text and restate the ordering claim
```

Conditions met: (c) the pre-revision verify bullets (section 4), test list (section 6) and section
10's first bullet are marked superseded; (a) restated in sections 8 and 10; (d) stated in revision
1's rule; finding 4, the "no `feeds/`" refusal, now has a test. Not re-reviewed after these edits.

### Step 8 on prod's files (batch 3's lock rehearsal, 2026-12-19)

The record had a GO; every count moved against the rehearsal files, with no prod prediction to
hold them to, so a fresh reader (sonnet reviewer, launched by Public, 5 minutes) read this record,
the rhx gate of §7 and its sidecar, the migration and its tests, the gate option in 8dc49f9b3, run
sheet §3.11 and the method's step 8, and counted the laid files read-only.

- Its findings:
  - every difference from the 2026-12-12 tables follows from prod's files (§7's list is its);
  - `not_written_outcome_no_run` 2,633 was too low for "no news run has a row" (§7 now resolves
    it: 1,701 news outcomes attach exactly to news runs with no source);
  - undo changed after the 2026-12-12 undo measure (2ec3990b5: an undo now rebuilds the
    projections), and no undo was measured on this code;
  - m0062's status was not in the evidence;
  - the NULL-run incidents were labelled "not written";
  - `82 passed, 5 warnings in 11.13s` on the module's and the readers' tests;
  - all 24,566 plan `inputs_sha256` recompute, though each hashes `{}`;
  - run sheet §3.11's scheduler step predates the §0.4 freeze.

Verdict: GO WITH CONDITIONS

- **C1** The news runs counted and §1-§2's sentence corrected (met: §7, this commit).
- **C2** One undo of 0079 on rhx at this code, its receipts and projections build recorded, then a
  second apply (met at the rhx apply, recorded in §11 after it).
- **C3** m0062's status stated (met: §7, withdrawn, never applied, writes no manifest).
- **C4** The NULL-run wording and "not explained one by one" fixed (met: §7, this commit).
- **C5** Run sheet §3.11: step 2 points at the §0.4 freeze, step 3 notes the projections rebuild
  on undo, "Expected" gives the rhx gate (met: this commit).
- **C6** At the lock the dry run is compared with the gate's counts first; a live-row count, or any
  `*_at_or_after_cutoff`, above 0 needs the cutoff paths read before the apply (run sheet §3.11,
  this commit).

The checks log for the committed tree: changed-file gates (`make gates-changed`) and the module's
tests, quoted in the commit; the whole-repo `make ci-fast` is left to CI (the X3 rule).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0078 applied) from the lock at 9f8ddda74 (clean tree), with `--corpus-dir
/work/infra/rhx/corpus` (the files of §7's gate), 23:54:14Z, rolled back: class `full`,
`rows_changed` 26,910, `plan_sha256` `765216d4…` and verify, every key equal to §7's report but
the code, digest, time, clone and snapshot; `code_digest` `ac154a04…`.
`upgrade/outcomes/0079_operations_rows_from_files.json`, outcome
37e547c8a86b9d8b3725894363e6c98ff432ed400d08467edc1b7cdeff0b9acb. It replaces outcome 33c18102,
which this step never named.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 0ad3690f9 (clean trees), 2026-12-20T16:05:09Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 26910, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0079_operations_rows_from_files.json`, outcome db23ca146cabe75c33491ecdc5ca89fbc6b38d90266931554483eaddf109828b. It replaces outcome 37e547c8.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at f0d6de706 (clean trees), 2026-12-21T10:06:26Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 26910, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0079_operations_rows_from_files.json`, outcome bd61694d26c80bd8e8033c1c3f6ddf5611f5e36ad8be46be532d00448cde02f7. It replaces outcome db23ca14.

**Rebuild 3's corpus input (database's ruling, 2026-12-21):** the gate and the rebuild-3 container
steps read `/home/marko/.cache/ptg/m/rebuild3/corpus-1605`, not rhx's live
`/work/infra/rhx/corpus`. That copy is the live folder (`cp -a`, 38,259 files) with the 9 feed
folders removed that rhx's rehearsal wrote after rebuild 2's gate (2026-12-20T16:05:09Z); each
has no file older than that time. On the live folder the gate read 9106 processing manifests
(`plan_sha256` `e3479972…`, kept outside the repo as `rebuild3/0079.gate.live-corpus.json`) and
stopped the run. On the copy it reads 9081 and `plan_sha256` `765216d4…`, equal to rebuild 2's.
One key besides those named above differs: `apply_message`, in the folder path it names only.
So the sentence above holds for every other key.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 706df2890 (clean trees), 2026-12-21T15:41:06Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 26910, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0079_operations_rows_from_files.json`, outcome 37da1566c70bfc25f50fe1bd5a73c390eca87a3637d24822ab78b204d21203a6. It replaces outcome bd61694d.

## 9. Operator review

## 10. Before apply / deploy

- 0079 runs after `db upgrade` brought corpus to corpus_0036 and before the pipeline's first run
  on the new images; a pipeline run in between made rule 1 refuse (superseded by revision 1, next
  bullet: the run merges around it).
- (Revision 1) A pipeline job before 0079 no longer blocks it: its rows are kept and the history
  added around them. The guard stays (database's ruling; ingestion told): check the scheduler's
  next start, and no batch runs during 0079, because a running batch's incident window would
  count history incidents. A live write during the apply fails the verify's count check and rolls
  the apply back: run it again once the job is done.
- The commit that carries 0079 also changes a live reader: `recent_source_events` ranks a show's
  runs by their newest event's time, then id (was id), and lists a run's events by time. It ships
  with the image, before 0079 runs. For live rows it reads as before when their transactions do
  not overlap; a transaction that starts earlier and inserts later has the lower `created_at` and
  the higher id, and now ranks by its time.
- Undo after the pipeline has run again deletes, with the history, any live update made to a
  history parked entry or manifest since: undo before the pipeline restarts, or not at all.

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 09:54:35Z to 09:56:13Z, release b87eef2, migration run 48 ok, verify ok, 28294 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 09:54:21Z
Outcome sha256: 37da1566c70bfc25f50fe1bd5a73c390eca87a3637d24822ab78b204d21203a6
Accept sha256: f2dd2cda0d28d51ccf43a6d35ccfce12ca445ba60e39fe8b904cb95a2195db6e
Module sha256: df041561287cc6776fc681e3f3b12b5dd626b183a4733c67650e577d7932b4c3

## 11. After apply / deploy

**Batch 3's lock rehearsal on rhx (2026-12-19), step 8's C2.** The image
`rhx-lock-common:502cdbd-fcd1131` (Public 502cdbd9c, Common fcd1131a), `--corpus-dir /app/output`
(the laid files), outcome 33c18102:

- dry run, ledger run 59: ok, 26,910 receipts, the counts equal to the gate's, `live_rows_before`
  0 and every cutoff count 0 (run sheet §3.11 step 4);
- apply, run 60: ok, 26,910 receipts, verify ok; `projection_builds` held build 25 (1 row);
- undo, run 61: ok, 26,910 receipts restored, 5,599 items; the five tables 0; `projection_builds`
  1 row, build 26 (the undo deleted build 25 and built 26, as 2ec3990b5 does);
- a second apply, run 62: ok, 26,910 receipts, verify ok; the tables 538, 2, 9,081, 7,916, 9,373,
  equal to the first.
- Not run on rhx: an apply while 0079 is applied (refused "applied already" in the fixture test):
  with 0079 applied, `upgrade run` takes 0080 next.

On prod on 2026-12-22: the apply run ok and its verify_rows ok (migration_runs.result.verify), and the shipped outcome sha256 equals the one the run was stamped with.

The lock's after-measures on prod, 2026-12-22 (the run sheet; prod's values, relayed by the database
session):

- **Identity step (run sheet 3.12c), 13:47:47Z to 14:08:52Z:** build 16 published, 119,949
  clusters, 132 canonicals moved, twin repairs 0, `write_plan` 115.5 s, total 1,257.5 s;
  projections build 33. The dry build had counted 110 moves; the other 22 are members created
  after build 8, and each one's live canonical equals the dry build's target.
- **Section 4 step 1, the incremental index, 14:51:19Z to 16:38:16Z:** exit 0, peak memory 2.73
  GiB of 6 GiB. An earlier start at 14:20:51Z exited 2 on a command-line flag and wrote nothing.
  `check-corpus` PASS 37 of 37, `natural_id_refs` PASS.
- **Section 4 step 2:** the feeds spec 33ea4273; `enrich` 16:41:09Z to 16:53:01Z, status ok,
  566.6 s (`insight_density` and `insight_sentiment` 662 of 662, `guest_coappearance` and
  `grounding_rate` 1 of 1); projections build 34; `corpus_revision` 2874; `config_hosts_feeds` 1.
  A dry identity build after it: 0 moves, rolled back. The identity step after it: inputs
  unchanged, build 16 stays, twin repairs 0.
- **Run sheet 3.13 spot checks:** pass on build 16. Two wrong merges are known (squire with
  square; one canonical of kominers) and are batch 4's item 68.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

Accepted plan diff: post-dump prod_only items, f2dd2cda. Its receipts (28294) are the rehearsal's plan plus those items (rhx_clone_rebuild4: 26910).

## 12. Retrospective

## Not covered

- Entries at or after a table's cutoff (incidents, events) are counted and never written: if a
  live row write failed between the deploy and 0079, the file alone keeps that entry.
- The verify's failed-against-summary check covers runs with at least one written outcome; a run
  whose outcomes were all skipped as live rows is not checked.
- The reader's order change is measured by its test and by the fresh read of `show_metadata.py`,
  not on prod's rows; its cost is not measured (the `(source_id, created_at)` index covers it).
- Undo's loss of a live update to a history parked entry or manifest (section 10).

- Prod's files: counted at the lock, on the operator's go. The rehearsal copy is older than prod's
  files, so prod's counts are larger.
- The 2 unmatched refusals of the rehearsal copy stay file-only; R1 reads them.
- `index.json`'s `skipped` entries are not imported; no reader reads them.
- The 128 run directories with no run row: their outcomes are not imported, their events and
  incidents are imported with no `run_id`.
- One feed directory (`rss_feeds.feedhost.fm_60d0ec78`) has no `show.json`: one run directory,
  one `index.json`, no manifest, no show events. Its outcomes resolve the run by the index's own
  `feed_url`, as every index does.
- Whether Common, Player or Studio read these tables: not checked for this record (infra's
  question, answered for item 46's readers: none does).

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `src/podcast_scraper/upgrade/outcomes/0079_operations_rows_from_files.json`: sha256 `8638aa5c08ca9f9a4c1b2a4425d8c290e689b7d4a1a5946da40119538c1e5c4f`.
