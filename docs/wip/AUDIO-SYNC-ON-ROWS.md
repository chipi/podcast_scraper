# Audio sync on rows

Open work for batch 2 of the news release, high priority (database, 2026-12-10). Plan only, no
issue. Traced from code at public 42c6c2b7c and Common main; nothing was run.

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
   `maps_from_rows`). Those sidecars came from the cut-over import of `audio_time_maps.json`, and
   an item sync takes its entry from that file (`db/corpus_writer.py`, `read_time_maps`).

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

- Backfill the 42 episodes of 12-10 from the archive, once (Common 1-2) has shipped.
- The two WSJ episodes (27f45852-f415-11f1-90ff-971c6414396b, 0ba722d6-f34f-11f1-a712-cf1b18474718)
  cannot be backfilled: their archive uploads failed, so there is no exact original, and a
  re-download carries other ads, which the builder refuses by design.
- Then `drift-check` and `build-maps` on rows, as the daily job.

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
  - The app serves the maps imported at cut-over.

## Not covered

- Prod's own evidence: the post-cut-over `audio references (run_…)` log lines, and whether
  `drift-check` and `build-maps` are scheduled on prod at all.
- How many post-cut-over episodes drift.
- Whether the metadata files `drift.py` and `maps.py` read (`root / metadata_relative_path`) still
  exist after the cut-over's cleanup. If not, they need rows too.
- The maps cache token on rows (`perf_cache.corpus_mtime`): read, not tested.
