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
- **A new podcast source** is inserted by `ensure_source` with its declared spec entry's
  audience, else the column default `review` until the sync reads its entry, which is the
  intended fail-closed (RFC-138 §2). The importer has no default: see "The importer names every
  new show's audience" below.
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
  action (RFC-138 §6) go on the same entry, so news needs no work beyond the show case.
- **Studio runs this same editor**, built from public: Studio's `web/src/main.ts` imports
  `@viewer/main`, and its `web/vite.config.ts` aliases `@viewer` to public's
  `web/workbench/src` (`viewerSrc = join(platformRoot(), 'web', 'workbench', 'src')`), the
  public commit in Studio's `PUBLIC_REF`. So Studio's feeds dialog is the Workbench's
  `StatusBar.vue`, and this change's editor work reaches Studio when batch 3 moves its
  `PUBLIC_REF`; nothing in the Studio repo changes for the editor. RFC-138 §6's "Studio has no
  feed editor today" is false for that reason. Studio's own e2e (`web/e2e`, on `batch-3/studio`)
  covers it: a feed added through the dialog shows "In review", then publishes. Two earlier
  drafts of this record were wrong: one said Studio holds a copy of the editor files (read from
  an old local checkout, d4ff424), the next said Studio has no editor (Studio's tree holds no
  feed file, but the editor is compiled in from public).
- **Adding a feed in Workbench needs `audience` from this change on**: `PUT /api/feeds` requires
  it (`require_audience`), so an entry without `audience` is refused (400), and a bare URL
  (which the editor writes for a URL-only feed) has none. The Workbench writes
  `audience: review` on a new entry, shows each feed's audience and publishes or unpublishes
  through `PUT /api/feeds/audience` (`StatusBar.vue`, `feedsApi.putFeedAudience`); the feed
  list write answers 409 when it would change a stated audience, and the Workbench shows that as
  "use Publish or Unpublish". The stack test that adds a feed through the Feeds dialog
  (`tests/stack-test/stack-jobs-flow.spec.ts`, `MOCK_FEED_EXTRA`) checks the added entry is
  stored with `audience: review` (`assertFeedAddedInReview`); before 2026-12-11 it checked only
  that the URL was stored.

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
without one (400, `routes/feeds.py` through `feeds_spec.require_audience`), and the Workbench
editor writes it (Studio runs the same editor, built from public). A later batch makes it required on read too, once prod's spec is stamped.

**Amended by the operator, 2026-12-11 (through database), after the Workbench walk's finding 7.**
On an unstamped spec every list write was refused, because the Workbench sends the whole list,
unstated entries included. Now:

- A list write may leave an entry unstated when the stored spec holds it unstated.
- It is refused (400) when it adds an entry without an audience: a renamed URL is a new source to
  the rows.
- It is also refused (400) when it drops a stated audience.
- It is refused (409) when it states `public` for any entry not stored as `public`: a new entry, a
  removed one added back, or an unstated one. Publishing goes only through
  `PUT /api/feeds/audience`; its Publish button also stamps the entry.
- Code: `feeds_spec.require_audience(doc, stored)` and `routes/feeds.py`'s
  `_refuse_audience_changes`.
- The Workbench's Edit writes a renamed URL with `audience: review`, as Add does (a new show);
  an Edit that keeps the URL sends the entry unchanged (`StatusBar.vue` `saveFeedEdit`). The
  e2e specs seed public shows in review, then publish them through the audience route
  (`e2e/helpers.ts` `seedPublicFeeds`).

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

### Read paths over an audience-blind build: where the public loses review

The search index, the cluster build and the entity rows are built over every audience (an
index build reads as the admin). Each reader that hands their content to a viewer filters at read:

- **Search** (`search/corpus_search.py`): the catalog fill drops any hit whose episode is in review
  for a public viewer, whatever its doc type: a summary, title, description or KG hit carries the
  index's own text, so the catalog fill is where it is dropped. A transcript hit is dropped again
  at hydration (`search_chunks` carries the item's audience). Both count as `in_review` in
  `HYDRATION_DROPS`, not as the missing-row warning. Dropped after the ranking, a show in review
  leading the over-fetch window (top_k x 6) by more than 5/6 of it shortened a public answer below
  top_k, which a paged caller (Player's `has_more`) read as no more results, where an unknown
  twin's query reads more: an existence oracle (Player's eighth review, 2026-12-13). A public
  answer short of top_k whose candidates held a review show's hit is asked once more with the
  index ranking only public episodes (`episode_id__notin`, NULL-safe: a hit with no episode is
  kept). Only then: the prefilter cost about 60 ms a query on every search (database, 2026-12-13).
- **`groups.summary`** (`db/graph.py`): a public viewer gets the groups with a member it reaches
  (an entity some public item carries, or a shown insight) and their parents of any kind;
  `child_count` and `links` count those only. A group made only of a show in review names that
  show's topics in its label.
- **`GET /graph/labels`**: for a public viewer, an id whose canonical no public item carries or
  names a person of is left out.
- **News** (`intents.served_news_items`): the rows carry `audience`. Without it every news item
  read as review and the public saw no news; four health tests caught it.

The graph routes are on the public operator surface (`_OPERATOR_PUBLIC_READ_ROUTES`), where a
creator reads as the public: these are leaks to signed-in users, not only to the listener app.

Fixtures are public: every test import and both Workbench e2e paths (`prepare-corpus.mjs`,
`run-local-stack.sh`) pass `--unlisted public` / `unlisted="public"`.

### The importer names every new show's audience (database's decision, 2026-12-10)

The importer's `unlisted` defaulted to `review`. Common's storyline seed test imported its
fixtures without it, every show landed in review, and the public theme-cluster build saw no
episodes. A restore of prod with no spec would do the same to the whole corpus. Now
`import_corpus` and `db import-corpus` take no default: a new source no declared spec entry
names raises `UnlistedSource` (`importers/corpus_items.py`), the CLI logs both ways out
(`--feeds-spec`, `--unlisted public|review`) and exits 1, and the transaction writes nothing.

- The CLI still reads `<root>/feeds.spec.yaml` when `--feeds-spec` is not given, so a corpus
  root holding its stamped spec imports with no flag. Only a show the spec does not name needs
  `--unlisted`.
- The callers that relied on the default name it: 129 test calls in 19 public test files keep
  today's `unlisted="review"`; the two Makefile fixture index builds (`INDEX_FIXTURE_CORPUS`,
  `index-two-tier-docker`) pass `--unlisted public`; Common and Player already named it at
  every call.
- Runbooks: `docs/guides/CORPUS_INTEGRITY_REPAIR_RUNBOOK.md` passes `--feeds-spec
  <corpus>/feeds.spec.yaml`, Common's `docs/recipes/corpus-cutover.md` step 5 passes
  `--feeds-spec /app/output/feeds.spec.yaml`; the fixture and dev docs (`FIXTURES_SPEC.md`,
  `VERIFICATION.md`, `app-validation-corpus/README.md`, `web/workbench/TESTING.md`,
  `SEMANTIC_SEARCH_GUIDE.md`) pass `--unlisted public`.

### The MCP tools read as the public

Common's MCP server (`mcp.closelistening.app`) takes OAuth from any user and has no admin
concept, so every MCP tool reads as `Viewer.PUBLIC`: an operator using MCP does not see shows in
review. Database accepted this on 2026-12-10. The search operator's consensus pairs read as the
public for the same reach: public's `SearchOperator` type is `(hits, root)` and carries no viewer.

### The Workbench feed specs, live

`DOCKER_CONTEXT=dev E2E_API_IMAGE=podcast-api:e2e-rfc138 E2E_UI_PORT=5291
e2e/run-local-stack.sh e2e/feeds-list-crud.spec.ts e2e/feed-overrides-mocks.spec.ts
e2e/status-bar-feeds-operator-mocks.spec.ts` printed `12 passed (20.8s)`, no retry, exit 0, with
the publish test among them. Two things stood in the way first:

- `run-local-stack.sh` gave the API container no `PODCAST_DATABASE_CORPUS_RO_URL`, so every corpus
  read answered 500 (`DatabaseNotConfigured`) and search never warmed. It now passes that URL and
  `PODCAST_DATABASE_PIPELINE_RW_URL` (Publish writes the rows as pipeline_rw; without it the route
  answers 503). `playwright.config.ts`'s native API server gains the pipeline URL for the same
  reason.
- With `E2E_UI_PORT` unset, the run reused another checkout's Vite on 5174 and tested that app.
  Its six `PUT /api/feeds` got 400 there; the traces show no write it accepted.

## Not covered

- The clone checks (catalog count and token, every row `public`, the sync dry run 0): not run yet.
- Whether any other spec exists on prod beyond `/app/output/feeds.spec.yaml`: not checked on prod
  yet (read-only check, before the dry run).
- The unpublish window across processes (accepted by database, 2026-12-10): the catalog and the
  caches keyed on its token read with `stale_ok`, so in another process (the player api) the
  first read after a publish or unpublish returns the previous answer while the builder rebuilds,
  after the 2 s token hold. A listener can see an unpublished show for those seconds, as after
  an ingest. To close it: keep the corpus revision beside the token and skip `stale_ok` when the
  revision moved.
- The projections build's cost in Postgres: the build after a publish was measured once per
  case on a clone of the full-size rehearsal database (`podcast_test_rehearsal_final` restored
  into `podcast_b3_proj` on the dev engine, 4,905 items, corpus_0034 applied; dropped after),
  with `db build-projections`: every show public 99.9 s wall, 91 MiB peak RSS, 74,641
  `entity_item_counts` rows; one show (source 76, 181 served items) in review 72.0 s, 90 MiB,
  72,218 rows. The RSS is the Python process's; the work runs in Postgres, whose memory was not
  measured. One run each, the second after the first (a warm cache may explain the faster one).
  Database accepted that cost for a manual admin publish (2026-12-10): a publish refreshes the
  counts within about two minutes, through `projections.after_batch` after the response.
- Search served from files (`_from_rows()` false) drops a show in review's hits by the rows'
  not-public ids (`_drop_in_review`, 817bfbbf6); the files carry no audience.
- Known limit, the search fallback's timing (for RFC-138 §5, which is Player's): a public search
  that takes the fallback runs the whole search twice. Walk index (725k vectors), scratch copy of
  the walk corpus (4,721 items, 100 shows), public viewer, top_k 10, 20 queries, two runs per
  case, load 1.9 to 3.6. The common path (no fallback, 0 of 20 searches took it) matched the code
  before the fallback: p95 159 / 155 ms against 158 / 146 ms with 1 show in review (180 items),
  145 / 157 ms against 152 / 161 ms with 5 (773 items). A search forced onto the fallback (its
  first answer trimmed by one hit): p50 263 to 283 ms, p95 305 to 330 ms, against about 130 ms
  and 160 ms. Not measured: how often a real answer comes back short with a review hit among its
  candidates; which part of the second pass costs what (the index query, the hydration, the
  enrichment; whether the query's embedding is cached between the two) was not profiled.
- `groups.summary`'s ancestor walk is tested two levels deep (storyline to super-theme); a deeper
  chain is not.
- `canonical_insights`' 409 names successor ids with no viewer check: an id, never text.
- `served_entity_id_map` and `read_hooks.served_id_map` hold ids of entities only a show in review
  carries; not reviewed for what they hand a public reader.
- `run-local-stack.sh` still defaults the UI port to 5174, shared with other checkouts; a run
  that does not set `E2E_UI_PORT` can test another checkout's app.
- The fixture corpus's index has `insights=0`: the import writes no `corpus.insights` rows, with
  origin's code as with this change (both built `episodes=55 segments=249 insights=0 aux=1297`).
  A Studio CI run of 2026-12-09 built `insights=174 aux=1471`; why the two differ is not traced.
- Callers outside public are threaded: Common's `storyline_history`, `app_momentum` and the MCP
  tools (ba526cd, eb96d6b; the MCP reads as the public), and Player's routes (51b40b3f). Common's
  review-show tests: `test_viewer_reads_rows.py` (the MCP catalog and explore, the explore route,
  the perspectives cache) and `test_review_show_readers_rows.py` (the storylines and theme routes,
  the nine CIL routes, momentum's shows and entities, the shown news, the MCP search and relational
  tools, and the storyline history seed since Common 861bde0). The MCP relational test does not
  notice its own viewer flipped, since public's scoped graph does the hiding.
- They found two leaks, both fixed. `clusters_of_kind` filled a member's `episode_ids` and
  `news_item_ids` from the stored file lists with no audience filter, so the public storylines and
  theme routes named a review show's episode ids (ids, no text): a read that does not see review
  now drops them (8b202c9eb). Trending read the stored `temporal_velocity` series: built from the
  public items of its run (`aggregate_inputs`), but a show unpublished since kept its topics and
  people on the rail until the next enrichment run. Common's `_public_carrier` (73d1e1e) drops an entity only
  items in review name.
- The trending window after an unpublish: an entity a public show also names keeps the unpublished
  show's share of its counts until the next enrichment run, as the catalog keeps its answer for the
  token hold. Not fixed; the counts are rebuilt by that run.
