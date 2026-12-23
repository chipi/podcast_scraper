---
id: 0086_audio_provenance_cold_mismatch
class: light
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/migrations/m0086_audio_provenance_cold_mismatch.py
  - src/podcast_scraper/upgrade/lists/0086_audio_provenance_cold_mismatch.json
---

# 0086 — provenance rows that record bytes the cold archive does not hold are marked

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md), light class.

## 0. Why light

An `archive backfill` of 2026-08-25 harvested local audio through the cold upload's existence
dedupe: cold already held an earlier download under the guid's key, nothing was written, and the
run still appended a `backfill_harvest_local` row to
`.podcast_scraper/audio-archive-provenance.jsonl` recording the local file's `bytes` and
`byte_identical_to_transcribed_audio: true`. On prod 19 such rows disagree with the cold object's
size (listing of 2026-12-23). The migration adds `cold_bytes` and `mismatch: true` to exactly the
19 listed rows, from the sizes cold reports at run time, and deletes nothing.

What it writes: one file, `.podcast_scraper/audio-archive-provenance.jsonl`, a breadcrumb the
pipeline appends to and nothing serves. No transcript, segment, turn, speaker, gi, kg, bridge or
metadata file changes, and no row of the database, so no listener- or reader-facing value and no
scoreboard number can move. It is not registered (the registry and the migration number are the
migration owners' decision), so it runs only by hand, with the cold backend passed in.

Refusals, every one checked for every listed key before the first write: the key has not exactly
one `backfill_harvest_local` row; the row's `bytes` is not the listed one; cold's size is unknown,
is not the listed `cold_bytes_expected` (cold changed since the audit), or equals the row's bytes.
The list file holds no guids, only keys. Undo restores the file byte for byte from
`.podcast_scraper/upgrade-backups/0086/` while it is still as the migration left it.
