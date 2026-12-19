---
id: transcript_undo_refused_over_rows
class: light
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/file_rewrite.py
---

# transcript_undo_refused_over_rows — a file undo leaves a transcript alone once the corpus is served from rows

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md), light class.

## 0. Why light

`upgrade/file_rewrite.undo_from_receipts` restores each file a receipts-based migration wrote from
its backup. Over rows, a transcript restored that way bypasses `workflow.transcript_writes`, so the
corpus rows never hear of it. Database's ruling (b), 2026-12-19, refused every transcript name
(`is_transcript_name`: `.txt`, `.segments.json`, `.admap.json`); its ruling (i) the same day
narrows the refusal to a corpus served from rows (`db.settings.corpus_served_from_rows()`). Before
the cut-over the files are the corpus, and Common's file migrations that rewrite transcripts
(m0012, 15, 16, 17, 20, 23, 24, 25, 29, 30, 31, 33, 34, 35, 37, 39, 41, 43, 44, 45, 57, and
`identity/respell.py`) undo through this function.

What it writes: nothing new. An undo restores what it restored before, except a transcript while
`PODCAST_CORPUS_SERVED_FROM_ROWS` is on, which it now lists as refused and leaves. No migration's
apply, plan or scoreboard changes; only an undo run over rows differs.

The record is late. The first change (commit d2005461b, ruling (b)) was written by a shell script,
which the change gate's edit hook does not see, so it landed on the branch with no record. This
record covers that change and the narrowing.

## 1. Tests

- `test_a_transcript_file_in_the_receipts_is_refused_once_the_corpus_is_served_from_rows` (7
  transcript names, `PODCAST_CORPUS_SERVED_FROM_ROWS=1`): refused, the file left as the migration
  wrote it.
- `test_a_transcript_file_in_the_receipts_is_restored_before_the_cut_over` (`.txt` and
  `.segments.json`, the variable unset): restored byte for byte. Red against d2005461b (2 failed),
  green after.
- Common's upgrade and respell tests against this public commit: run before the push (Common
  `scripts/run_tests.py -- tests/unit/podcast_scraper/upgrade tests/unit/podcast_scraper/identity/test_respell.py`).

## Not covered

- Over rows, an undo of a migration that rewrote transcripts now leaves those transcripts as the
  migration wrote them, and reports them refused: nothing restores them through the register. No
  rows migration writes a transcript file, so none is affected today.
- The import of `db.settings` is inside the transcript branch: importing the `db` package loads
  sqlalchemy (559 to 673 modules in a fresh interpreter, about 60 ms), which no other undo needs.
