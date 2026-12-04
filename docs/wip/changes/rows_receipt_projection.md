---
id: rows_receipt_projection
class: light
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/rows.py
---

# rows_receipt_projection — a row migration's receipts for `embeddings` keep the key and text hash, not the vector

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md), light class.

## 0. Why light

The embeddings seed from the LanceDB index (nf-w-public-search, database's option (b),
2026-11-29) is the first migration on rows to write `embeddings`. RFC-135's `Rows` keeps each
written row's whole state in its receipt, and an `embeddings` row is its vector, so the receipts
would be larger than the table they seed. With this change, a table listed in
`upgrade.rows.PROJECTED_RECEIPTS` keeps only the named columns in its receipts. `embeddings` keeps
`kind`, `object_id`, `model`, `text_hash` and `dims`.

- A migration may only insert into such a table. `Rows.update` and `Rows.delete` refuse it,
  because a projection cannot restore a row they changed. So its undo only ever deletes.
- On undo, a row that no longer holds its receipt's projection has been rewritten since by its own
  writer (`db.embeddings.get_or_embed` re-embedded another text). It is kept and counted as `kept`,
  and the rest of the undo runs. Database's wording: "undo deletes a row only while it still holds
  that text_hash". Every other table keeps the framework's all-or-nothing refusal.

What it writes: `migration_receipts` rows for `embeddings` writes, with their projection instead
of the whole row. No migration on rows writes `embeddings` yet, and no other table's receipts
change. Nothing a listener or reader is shown is read from receipts, so no scoreboard number can
move.

Effect on landed outcomes: no migration on rows is registered yet, so no landed outcome's code
digest moves.

Measured by `tests/unit/podcast_scraper/upgrade/test_rows.py`. The new tests apply and undo a
projected insert, keep a row rewritten after the apply, and refuse an update and a delete. The
existing tests pass unchanged.

## Not covered

- The seed migration itself, which waits on database's answer about where `run --database` finds
  the index.
- A projected table other than `embeddings`: none is listed.
