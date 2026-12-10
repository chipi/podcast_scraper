# Audio sync on rows

Open work for batch 2 of the news release, high priority (database, 2026-12-10). Plan only, no
issue. Traced from code at public 42c6c2b7c and Common main; nothing was run.

**Scope since 2026-12-10 ~11:20Z (amendment 3):** only the references half is being done (Common
1-2 and Public 2). The time-map half (`drift-check`, `build-maps`, Common 3) is not, by the
operator's decision. The claim that the app serves time maps imported at cut-over was wrong; see
amendment 3.

## Why

Since the corpus is served from rows, the audio-sync chain produces nothing new. No episode gets an
audio reference, and no episode, old or new, can get a new time map.

The chain (RFC-129, #2359) has three parts:

1. **At ingest:** Common `stages/audio_sync/references.write_for_run`, the `run_finalized` hook. It
   writes `<stem>.audioref.json` beside each new episode's segments file, from the exact audio just
   transcribed.
2. **Daily, offline:** `drift-check` finds episodes whose served stream length moved. `build-maps`
   lines each reference up with the stream as served now and writes `audio_time_maps.json`.
3. **Serving:** the app sends each episode's time map, and the player converts clip times with it.
   On rows the map is the item's `audio_time_map` sidecar (`server/app_audio_drift.time_maps`,
   `maps_from_rows`). The cut-over import and an item sync take an item's entry from
   `audio_time_maps.json` (`db/corpus_writer.py`, `read_time_maps`) when the file exists. Prod has
   no such file, and no time map was ever built there (amendment 3).

All three commands find the episode's segments through public's
`server/app_episode_search.episode_segments_relpath`. Since #2724 (2026-12-01), that helper
returns None for every row when the corpus is served from rows ("No segments file: rows keep the
segments"). The consequences:

- `references.write_for_episode` returns None, so `write_for_run` counts every episode
  `no_segments` and writes no reference.
- `build-references` (the archive backfill) writes nothing either.
- `drift-check` (`drift.py`) cannot read an episode's segments.
- `build-maps` (`maps.py`) tallies every episode `skip_no_url_or_transcript`.
- Even a map it did build would reach the app only through the maps file. The file reaches rows
  only at import or at an item's sync.

Separately, the corpus.assets `audioref` rows that `db import-assets` registers are read by
nothing. Public `importers/corpus_assets.write_audioref` is "the write API a run's writer calls
instead of writing the file into the corpus", and it has no caller.

**Exposure (database, from prod's jobs registry):** the 12-08 nightly ran on files before the
cut-over's cleanup, and no job ran until 12-10. So the 42 episodes of the 12-10 nightly are the
only ones so far. Every nightly from now on adds its episodes, and no drifted episode can be
re-mapped.

A drifted episode without a map is not hidden. It plays from the stream's timing, so clip starts
and ends land off by the drift.

## Plan

### Public

1. **Segments for the non-serving callers on rows.** Give audio_sync a rows form of what it reads
   through `episode_segments_relpath`: the timeline (`_rows_timeline`, as `episode_ad_spans`
   already does on rows) and the ASR provenance `drift.py` reads. The serving helper stays as it
   is.
2. **A reader for the stored reference.** Given an item, return its `item`/`audioref`
   corpus.assets row and file. This is the counterpart of `write_audioref`, for `build-maps`.
3. **A time-map writer.** Upsert the item's `audio_time_map` sidecar on `pipeline_rw` (an
   `item_sidecars` row, the shape `maps_from_rows` reads), so a map reaches the app without the
   file. Then bump the token the maps cache keys on: today `perf_cache.corpus_mtime(root)` on rows.
   Check that it moves.
4. **Tests:** each of the three on rows, against the v3 fixture imported, red on today's code.

### Common

1. **`references.write_for_episode` on rows:** store the reference through public's
   `write_audioref(conn, item_id, body)`, not beside a segments file. `write_for_run` then counts
   `written` on rows.
2. **`build-references` (backfill) on rows:** the same writer. The archive and its provenance
   check stay as they are.
3. **`drift-check` and `build-maps` on rows:**
   - segments and ASR from public (1);
   - the reference from public (2);
   - each map written as the item's sidecar through public (3).
   The maps file stays the files path.
4. **Tests:** the ingest pass on rows writes a reference row; `build-maps` on rows writes a sidecar
   the app's `time_maps` serves. Red on today's code.

### Then, on prod (each a write, on the operator's go)

- Backfill every episode without a reference (amendment 1 below), from the archive, once (Common
  1-2) has shipped: the 42 of 12-10 among them.
- The two WSJ episodes (27f45852-f415-11f1-90ff-971c6414396b, 0ba722d6-f34f-11f1-a712-cf1b18474718)
  cannot be backfilled: their archive uploads failed, so there is no exact original, and a
  re-download carries other ads, which the builder refuses by design.
- ~~Then `drift-check` and `build-maps` on rows, as the daily job.~~ Not being done (amendment 3).

## Amendments (2026-12-10, after the merge; prod and the operator via database)

### 1. The backfill selects by "no reference", not by run

- **Selection.** Every served podcast item with a `media_url` and no `item`/`audioref`
  corpus.assets row, read from the rows at the time of the run, through Public 2's
  `items_without_audioref(conn)`. One pass covers the 42 of 12-10,
  the re-run's episodes, and every nightly until batch 2 deploys. A run id or a date is not a
  selector.
- **Dry run and write.** Each waits for the operator's go in prod's chat. The dry run writes
  nothing and lists one line per selected episode, with `would_build` or the reason it is
  skipped:
  - no exact original in the archive (the two WSJ episodes above);
  - not in the archive;
  - no segments on the row;
  - no GUID (`external_item_id`).
- **The write.** The same list, with `built` in place of `would_build`, and the counts at the end.
- **Idempotent.** A second pass selects nothing that the first one built. That is the same
  "no `audioref` row" selection, not a separate check, and a test runs the pass twice.

### 2. The ingest pass looks the run's episodes up by their own ids, not through the cached catalog

**What prod logged.** The re-run of 12-10 logged `audio references (run_a2be18e3-…_072000):
{'not_in_catalog': 2}` and `{'not_in_catalog': 1}` (items 6349-6351), not `no_segments`. So
`write_for_run` found the run's metadata and audio, and then did not find the run's own items in
`cached_catalog(root)`.

**Read from code, not reproduced.** `cached_catalog` calls `perf_cache.get_or_compute(...,
stale_ok=True)`. While a rebuild is queued, it returns the previous token's catalog. The token
itself (`catalog_token`) is held for `TOKEN_HOLD_S` (2 s). Either can hide items that the run's
item sync has just committed. I have not checked whether the item sync had committed by
`run_finalized`; that is the other possible cause.

**The design.**

- Common 1 does not read the catalog. For each of the run's metadata files, it derives the item's
  natural id with `corpus_keys.item_natural_id(doc)`, the same derivation the item sync writes
  (`content_items.natural_id`, unique across the corpus).
- It looks the items up directly, with one uncached `served_rows.read` by those natural ids.
- Not by GUID (Public's review, #2770): `external_item_id` is unique only per source
  (`content_items_source_external_key`) and falls back to `episode_id` when there is no GUID
  (`corpus_keys.external_item_id`). A GUID lookup can therefore hit another show's item or miss a
  GUID-less one. The GUID is still what the archive is keyed by, so it stays the backfill's fetch
  key and its "no GUID" skip reason.
- An item that is not found is counted `not_synced` and logged with its natural id, at WARNING
  (see Common #155).
- The backfill (amendment 1) builds it later, because it still has no reference. So a sync that
  commits after `run_finalized` costs a later pass, not the reference.
- **Test:** an item synced in the same run, read straight after its commit, with a catalog
  already cached from before it. The pass finds it. On today's code that is `not_in_catalog`.

## How the no-files inventory missed it (for database's process)

Database's `no-files-inventory.md` listed audio sync three times:

- Common writers with no row: "`audio_timing_drift.json`, `audio_time_maps.json`,
  `*.audioref.json`";
- Common stages reading earlier files: "audio sync";
- public readers to move: "`app_audio_drift` (`audio_time_maps.json`)".

The census (`serve-without-files-census.md`) listed "Episode segments in the app
(`app_episode_search`)", with `intents.item_segments` to wire.

So it was listed, and not judged wrong. It was lost between listing and moving:

- **No owner.** The inventory's own Not covered says "Not decided: which of these become rows …
  and who builds what. That is the next step and needs the owners". Audio sync got no owner and no
  plan row.
- **A shared helper changed under it.** #2724 moved `app_episode_search` to rows as the census
  proposed, and made `episode_segments_relpath` return None on rows. Audio sync's three commands
  call that helper and were not checked. The inventory names this gap too: "nobody has joined them
  call site by call site".
- **Nothing failed loudly.**
  - The ingest pass logs `no_segments` at INFO.
  - `build-maps` tallies a skip.

## Amendment 3 (2026-12-10): the time-map half is dropped, and a claim here was wrong

**The wrong claim.** This plan said the `audio_time_map` sidecars "came from the cut-over import
of `audio_time_maps.json`" and that "the app serves the maps imported at cut-over". Ingestion
read that from the import code (`read_time_maps`) and wrote it as fact without checking prod.

**What prod shows** (database, read-only, 2026-12-10 08:50Z):

- `drift-check` and `build-maps` are scheduled nowhere: not in `scheduled_jobs`, cron, timers, or
  the nightly's logs.
- No `audio_time_maps*.json` exists under the corpus.
- So no prod episode ever had a time map. Database found 3,371 `<stem>.audioref.json` files on
  prod, written by the ingest pass (`write_for_run`).
- Whether `corpus.item_sidecars` holds any `audio_time_map` rows is not counted yet. That count
  is on prod's next read-only go.

**The decision.** The operator dropped the time-map half (2026-12-10 ~11:20Z): no scheduling, and
no batch-3 item. Common 3 (`drift-check` and `build-maps` on rows) is kept on Common branch
`feat/audio-sync-maps-rows`, unmerged. That branch also holds a fix found while measuring:
`drift-check`'s ffprobe now sends the phone user agent `build-maps` decodes with.

- buzzsprout refuses ffprobe's own agent with 403.
- In the rehearsal snapshot, 118 of the 4,906 episodes with a stream are on buzzsprout.

Batch 2 ships the references half only: the ingest pass on rows (amendment 2) and the backfill
(amendment 1).

## Not covered

- Prod's own evidence: the post-cut-over `audio references (run_…)` log lines, and whether
  `drift-check` and `build-maps` are scheduled on prod at all.
- How many post-cut-over episodes drift.
- Whether the metadata files `drift.py` and `maps.py` read (`root / metadata_relative_path`) still
  exist after the cut-over's cleanup. If not, they need rows too.
- The maps cache token on rows (`perf_cache.corpus_mtime`): read, not tested.
- Amendment 2's cause: the stale catalog is read from code, not reproduced. The order of the
  item sync's commit and `run_finalized` on prod is not checked. The design does not depend on
  which one it was.
- How many served items have no `audioref` row today: not counted. The backfill's dry run is
  that count.
