---
id: rfc138_shows_in_review   # schema migration corpus_0034_audience (database, the batch 3 registry)
class: light
status: open
issue: none (Player RFC-138, batch 3 item 4)
touches:
  - src/podcast_scraper/rss/feeds_spec.py
  - src/podcast_scraper/db/schema.py
  - src/podcast_scraper/db/migrations_corpus/versions/corpus_0034_audience.py
  - src/podcast_scraper/db/importers/corpus_items.py
  - src/podcast_scraper/db/corpus_writer.py
  - src/podcast_scraper/db/corpus_rows.py
  - src/podcast_scraper/db/audience.py
  - config/ci/stack-test-seed/**/feeds.spec.yaml
  - config/examples/*
  - tests/fixtures/upgrade/**/feeds.spec.yaml
---

# rfc138_shows_in_review — a show's audience, public or review, stamped, stored and synced

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Design: Player
`docs/rfc/RFC-138-shows-in-review.md` (§2, §5, §7), its checks and migration plan in Player
482f231e (batch 2).

This record covers RFC-138 §7 step 1's data half: the `audience` field on a feed spec entry, the
one-time stamp of every existing spec, the two columns, and the sync from spec to rows. The
visibility rule that reads the columns (§3), the aggregates' filter (§4) and the audience route
(§5) are code changes listed in RFC-138 §7 steps 1 to 4 and are not in this record's `touches`.

## 0. Why light

What it writes, and why none of it changes what a listener or reader is shown:

- **The stamp** writes `audience: public` on every entry of every `feeds.spec.yaml`. The field is
  new; nothing reads it except the sync below.
- **The columns** `sources.audience` and `content_items.audience`, `NOT NULL DEFAULT 'review'`,
  and in the same transaction every existing row set to `public`. Nothing reads them until the
  visibility rule lands, and when it does, every existing row is `public`, which is what every
  listener sees today.
- **The sync** (spec to `sources.audience` to `content_items.audience`) after the stamp changes no
  row; its dry run on prod must report 0, which is the check that stamp and columns agree.

The rule that decides it (`docs/wip/changes/README.md`, "Full or light"): full is a change that
"can alter what a listener or reader is shown about what was said and who said it", in files "a
migration that writes any of" the content files, in code "the paths listed under `content_code`";
light is "everything else, such as ... version stamps or index layout". Against
`config/corpus_change_gate.json` on b3a768d2:

- `content_files` (`*.gi.json`, `*.kg.json`, `*.bridge.json`, segments, turns, context, speaker
  diagnostics, transcripts): none written.
- `content_keys` (`content.speakers`, `content.transcript_file_path`, `episode.language` in
  metadata): none written.
- `content_code` is `src/podcast_scraper/upgrade/*.py` only: none touched; the migration is a
  schema migration under `db/migrations_corpus/`.

Why no gate measurement or full replay: `scripts/measure/corpus_change_gate.py` takes a registered
upgrade migration (`--migration`, from `upgrade.registry`) and replays it over the file corpus; a
schema migration is not one, so the gate cannot measure it, and its replay has nothing to replay.
What stands in its place, on a clone of prod's database: the catalog's item count and token before
and after the migration are the same, every row reads `public` after it, and the sync's dry run
reports 0 rows to change. A difference in any of the three is a NO-GO.

Listeners' view changes only when an operator first sets a feed to `review` (RFC-138 §7 step 4),
after the visibility rule is on prod. That change is a per-feed operator action through the
audience route, not a corpus migration.

### The default `review` and the writers (database's review, 2026-12-10)

Every writer of the two tables, on `batch-3/public` at b3a768d2:

- **Updates never touch `audience`.** `corpus_writer.merge_source` (`update(sources)`, line 344) and
  the item updates (lines 428, 473, 489, 549) write the columns of `source_row` / `item_row`,
  neither of which carries `audience`. A re-upsert of an existing feed or item leaves its stored
  value: an existing feed is never flipped back to `review`.
- **A new podcast source** is inserted by `ensure_source` and the importer
  (`importers/corpus_items.py:330`) with no `audience`: the column default makes it `review`
  until the sync reads its spec entry, which is the intended fail-closed (RFC-138 §2).
- **A new item of an existing source must take its source's audience, not the default.** Without
  that, the nightly's next episode of a public show is inserted `review` and hidden until the next
  sync. So the item inserts (`corpus_writer.upsert_item`, `importers/corpus_items.py:318`) write
  `audience` = the source row's, read in the same transaction. Test first: a new episode of a
  public show is `public` on insert; of a review show, `review`.
- **News sources are `feeds.spec.yaml` entries too** (`content_type: news_article`,
  `config/examples/news.feeds.example.yaml`), and their rows map to one entry each: a news
  source's `natural_id` is `source:{url_identity(url)}` of its entry's URL
  (`content_types.source_id`, `content_types.py:297`; `news/recheck_job.py:92`), where a podcast's
  is reached through `raw_feed_id`, the `sha256` of its URL. So the stamp makes every existing news
  source `public` and the sync reaches news as it reaches shows; no special case is needed. (An
  earlier draft of this record said news sources were in no spec and proposed writing them
  `public`; that was wrong, withdrawn.) **Open for the operator** (asked through database,
  2026-12-10): whether the editors write `review` or `public` for a new news feed. Either works
  with this change; `review` hides its articles until it is published.

### The derived surfaces that must agree after the migration

| Surface | After the columns (all `public`) | Why |
| --- | --- | --- |
| Search index rows (`search/indexer.py`, two-tier rows) | unchanged; no write | the index is audience-blind; the rule applies at hydration (RFC-138 §3) |
| Database views | none exist over `sources` / `content_items` | `grep` for `VIEW` in the three migration trees: none |
| `cached_catalog`, the slug index, `get_kg_index` | same answers; a rebuild is not needed | nothing reads `audience` until the visibility rule; every row is `public` |
| Player `perf_cache` namespaces and module caches (RFC-138 §3.1) | same answers | as above; keyed by viewer class when the visibility rule lands |
| Enrichment fingerprints (`db/enrichment_rows.py`), `bundles_from_rows` | unchanged | the bundles are not filtered until RFC-138 §4 lands; then every show is `public` |
| `corpus_revision` | not bumped by the migration | no listener-visible change; the audience route bumps it on publish (RFC-138 §5) |

The check that they agree: the sync's dry run on prod reports 0 rows to change, and a catalog read
before and after the migration on the clone gives the same item count and token.

Dry run, receipts and undo (RFC-138 §7):

1. Stamp: dry run lists the feeds per spec; receipt: each spec's sha256 before and after; undo:
   the spec's previous version, kept beside it.
2. Columns: undo drops both columns (`downgrade`).
3. Sync: dry run reports rows that would change; on prod after the stamp it must be 0.

Prod writes go through the database session's review and the operator's go.

## Not covered

- The clone checks (catalog count and token, every row `public`, the sync dry run 0): not run yet.
- Whether any other spec exists on prod beyond `/app/output/feeds.spec.yaml`: not checked on prod
  yet (read-only check, before the dry run).
