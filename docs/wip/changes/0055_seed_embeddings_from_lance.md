---
id: 0055_seed_embeddings_from_lance
class: light
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/migrations/m0055_seed_embeddings_from_lance.py
  - src/podcast_scraper/upgrade/rows.py
  - src/podcast_scraper/upgrade/cli_handlers.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0055_seed_embeddings_from_lance — the vectors already in the LanceDB index, as `embeddings` rows

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md), light class.

## 0. Why light

The index is built from rows (nf-w-public-search, #2681) and takes every vector through
`db.embeddings.get_or_embed`, so its first build on prod would embed every text the corpus holds
again. Database's option (b), 2026-11-29: seed `embeddings` from the vectors the current LanceDB
index already holds, so that build embeds only what changed.

For each served podcast item, the migration makes the item's documents from rows exactly as the
build does (`rows_source.item_docs_from_rows`), keys each one as the build does
(`two_tier_rows.embedding_key`), and looks the document up by id in the index's tiers. It inserts
an `embeddings` row only when the index row's text is the document's text, because a vector is
only valid for the text it was made from. The model is the index's own (`index_meta.json`
`embedding_model`). A key already stored (`get_or_embed` wrote it first) is skipped and counted,
never written over. The index path comes from `upgrade run --database --search-index PATH` in
`RowContext.options`, and the run is refused without it.

What it writes: `embeddings` rows only. Their receipts are the projection #2680 added (kind,
object_id, model, text_hash, dims), so the undo deletes a seeded row only while it still holds
that text hash. Nothing a listener or reader is shown reads `embeddings`: the index build reads
it, and the vector it hands the index is the one the index already holds. No scoreboard number
can move.

Effect on landed outcomes: no migration on rows was registered before this one, so none moves.
It is registered in `upgrade/registry.py`, since the gate (`corpus_change_gate.py`) runs only a
registered migration; the landing check refuses it until its gate report is committed beside this
record.

Measured by `tests/integration/upgrade/test_m0055_seed_embeddings.py` on a fixture index built by
the rows build: a seed of an index whose rows match inserts one row per embedded document; a
later build embeds nothing; a changed text, an existing key, a document absent from the index and
a non-English chunk are each skipped and counted; a run without `--search-index` is refused; the
undo deletes what it seeded.

## Not covered

- The gate report on a clone: the operator gave the go (2026-11-29), and database runs it on
  snapshot-prod-20261129, which holds prod's `search/lance_index` with the corpus. Until the
  report is committed here, the landing check keeps this PR red.
- The id: 0055, since 0052 to 0054 are Common's (database, 2026-11-29; prod's ledger holds 0052_kg_prompt_example_entities_removed).
- Run time and transaction size on prod's corpus: one transaction for every item; not measured.
- Storylines (scope `storyline`) are not seeded: the build embeds them from the corpus files, and
  they are few.
- News documents are not seeded: the seed reads served `podcast_episode` items only, so the first
  build on prod embeds every served `news_article` document again (database's review, 2026-11-29).
  The count is not measured: this session has no access to prod's database. The gate report on the
  clone records it (served `news_article` items and their documents in the snapshot).
- The prod run's outcome record must name the index copy's path and the snapshot id it was
  measured against (database's review, 2026-11-29).
