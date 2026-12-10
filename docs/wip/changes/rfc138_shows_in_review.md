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
  - src/podcast_scraper/cli.py
  - src/podcast_scraper/rss/audience_stamp.py
  - src/podcast_scraper/server/routes/feeds.py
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
- **The columns** `sources.audience` and `content_items.audience`, `NOT NULL`, `CHECK` public or
  review. `corpus_0034_audience` adds each with default `public`, so every existing row is
  `public` as the column appears, then sets the default to `review`, in the same transaction. Nothing reads them until the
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
  `public`; that was wrong, withdrawn.) **The operator, 2026-12-10** (through database): news
  sources land in review too, as shows do; a new news feed entry gets `review` and becomes public
  only when the operator publishes it. Nothing in this change differs for news.
- **The review surface lists news sources too**: Workbench's feed list (`StatusBar.vue`,
  `feedsCrudList`) shows every spec entry with no type filter, and its editor already labels a
  `news_article` entry "News" (`FeedOverrideEditor.vue:56`); the Audience field and Publish
  action (RFC-138 §6) go on the same entry, so news needs no work beyond the show case. Studio
  has a copy of the same editor (`apps/studio` `web/src/components/shell/FeedOverrideEditor.vue`,
  from the ADR-158 split); RFC-138 §6's "Studio has no feed editor today" is out of date.
- **Adding a feed in Workbench needs `audience` from this change on**: `PUT /api/feeds` requires
  it (`require_audience`), so an entry without `audience` is refused (400), and a bare URL
  (which the editor writes for a URL-only feed) has none. Workbench and Studio must write
  `audience: review` on a new entry in the same batch (RFC-138 §7 step 4); until they do, adding a
  feed from the UI fails. Player's stack test that adds a feed through the Feeds dialog
  (`stack-jobs-flow.spec.ts`, `MOCK_FEED_EXTRA`) covers it.

### The sync: when it runs (92a22cdf)

`db/audience.sync` moves each spec entry's audience onto its source row (a podcast by
`raw_feed_id`, any other type by its `source:` id) and every item of that source; an entry
without `audience`, or a source with no entry, keeps what is stored. It runs:

- **At the pipeline's run start**, when the run reads a feeds spec and has a pipeline database
  (`cli.py`, after `resolve_cli_feed_targets`; `audience.sync_at_run_start`). A failure is logged
  and the run goes on: it is the backstop for a hand-edited spec, not the publish path.
- **From the audience route** (RFC-138 §5, next): publish and unpublish sync the one feed and fail
  the request on error.

An entry whose source has no row yet is reported `not_ingested` and the sync writes nothing for
it. The run start also declares the entries (`audience.declare`), and a source the run inserts
takes its entry's audience (`ensure_source`, through `audience.declared_for`); an entry without
one gives `review`, the column's default. Without that, a feed the operator published before its
first run, or an existing show re-added, would land in review and wait for the next run's sync
(database's review, 2026-12-10). The declaration names new rows only; a stored source moves by
the sync. The file importer (`importers/corpus_items.py`) reads no spec: a source it inserts is
`review` until the next sync.

Tests: `tests/unit/podcast_scraper/db/test_db_audience.py` (columns, check, existing rows `public`,
downgrade), `test_audience_writers.py` (a new item takes its source's audience in the writer and
the importer; a re-upsert keeps it; a first run writes the source and its items as the entry
says, for a show and for news, checked to fail with the declaration ignored), `test_audience_sync.py` (shows and news, unstated, no entry,
not ingested, disagreeing item, dry run, idempotent, the run-start wrapper).

`tests/unit/podcast_scraper/db/test_db_migrate.py` guarded the corpus migrations' SQL against the
`public` schema by refusing the word `public` anywhere; `'public'` is now a data value. The guard
now refuses a schema-qualified `public.` name, a `search_path` naming `public`, and `SCHEMA public`,
each checked against sample statements.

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

### An absent audience on read: the operator's amendment to RFC-138 §8 Q8

**The operator, 2026-12-10 (through database): "Allow, for now".** A spec entry without
`audience` is read, not refused: its source keeps the row's stored audience, or `review` when it
has no row yet; never `public`. Every write requires it: `PUT /api/feeds` refuses an entry
without one (400, `routes/feeds.py` through `feeds_spec.require_audience`), and the Workbench and
Studio editors write it. A later batch makes it required on read too, once prod's spec is stamped.

Why, against a lockstep of stamp and deploy: today's `RssFeedEntry` is `extra="forbid"`, so it
refuses `audience:`, and a new code that refused an entry without it would need the stamp and
the deploy in one window with runs held. With the amendment, the deploy works on prod's unstamped
spec, the stamp is a tidy-up after it, and a rollback before the stamp is code only. What Q8
guarded against does not return: an existing feed keeps its stored `public`, and the committed
specs (stack-test seed, fixtures, examples) are stamped in this change, so a fresh stack's sources
are `public` and stack tests do not pass against empty listener views.

Its two costs:

1. A hand-edited new entry without `audience` lands as `review` silently instead of being
   refused (fail-closed; the editors write it).
2. After the stamp, a rollback needs the file restored too, since today's code refuses
   `audience:`.

Tests: `test_feeds_spec_audience.py` (a spec read without one is accepted; `require_audience`
refuses a write without one); `test_viewer_feeds_operator_config.py` (`PUT /api/feeds` without
one is a 400 and writes nothing, checked to fail without the route's guard; `GET /api/feeds` of
an unstamped spec answers 200).

### Prod's live spec: the stamp, after the deploy

Prod's own spec is on the pipeline volume (`/app/output/feeds.spec.yaml`), not in git; the
committed specs are stamped in the change itself. On the operator's go, after the deploy:

1. Dry run against a copy of the live spec with the deployed tool
   (`python -m podcast_scraper.rss.audience_stamp --audience public COPY`): the feed list and both
   sha256, sent to database and the operator.
2. Apply: `... --audience public --apply /app/output/feeds.spec.yaml`; the receipt (feeds stamped,
   sha256 before and after) and the undo file `feeds.spec.yaml.before-audience` beside it.
3. Check: `GET /api/feeds` answers 200 with every entry `audience: public`.

No hold window: before and after the stamp, the new code reads the spec. Undo: restore
`feeds.spec.yaml.before-audience`. A code rollback after the stamp restores the file with it.

## Not covered

- The clone checks (catalog count and token, every row `public`, the sync dry run 0): not run yet.
- Whether any other spec exists on prod beyond `/app/output/feeds.spec.yaml`: not checked on prod
  yet (read-only check, before the dry run).
