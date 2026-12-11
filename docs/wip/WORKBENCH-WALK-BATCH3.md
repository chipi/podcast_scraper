# Workbench walk, batch 3 (item 9, public's half)

Open work for batch 3 (`docs/wip/batch3-list.md` in the database session, item 9). Notes only, no
issue.

## How it was walked

- **Code:** `batch-3/public` at `ccf1964e4` (main `9c5d66e68` plus W1's first commit). The API was
  run with `make serve-api` on 127.0.0.1:18200 and `web/workbench` with Vite on 127.0.0.1:5174.
- **Data:**
  - `podcast_b3_workbench`, a `pg_dump`/`pg_restore` copy of the rehearsal DB
    `podcast_test_rehearsal_final` (4,905 items: 3,624 episodes, 1,179 news; 100 sources);
  - served from rows, through the login role `b3walk`;
  - all schemas were at head, so no migration ran.
- **Corpus dir:** a copy of rehearsal-final's corpus dir without `feeds/`, `sources/`,
  `enrichments/` or run dirs. Assets: rehearsal-final's `assets/`. Publisher registry:
  `PODCAST_PUBLISHERS_FILE` set to the rehearsal's real `publishers.yaml`.
- **Signed in:** as a mock admin, `walker@e2e.local`.
- **The walk:** Playwright scripts, not committed. They click through each screen, keep console
  errors, `/api` responses of 400 or more and requests over 3 s, and save a screenshot per step.
  The screenshots were read by eye.

## Findings

| # | Where | What | Kind | Proposed fix |
| --- | --- | --- | --- | --- |
| 1 | Library | News is nested under Episodes: a top row "Shows / Episodes", then a second row "Podcasts / News" that only Episodes shows. The operator (2026-12-10): confusing. | UX | Built 2026-12-10: source first, then view (operator's choice); see "Library navigation" below |
| 5 | Library, deep links | Digest's "See all in Library" lands on Shows, not News, when the Library's saved view is Shows. Walk: Library, then Shows, then Digest, then "See all in Library" gave `library-mode-shows` `aria-pressed="true"` and no `library-news-list`. The cause: `shell.libraryMode = 'news'` is read only inside `LibraryView` (Episodes); `LibraryTab` keeps `libraryViewMode.mode = 'shows'`. `shell.openLibraryNews` (the article rail and the news search rows) has the same gap. | bug | Fixed with finding 1: re-walked, "See all in Library" from Shows lands on News, Articles |
| 2 | Digest | With the "all" window the date range reads "Jan 1, 1970, 1:00 AM → …". The API sends `window_start_utc: 1970-01-01T00:00:00Z` for `window=all`, and the view prints it. | display | Fixed 2026-12-10: the range reads "All time → …" when the window is `all` (DigestView behaviour tests); not re-walked in the browser |
| 3 | Library, one episode | "In Moscow's Shadows 274" (`Buzzsprout-20227990`) shows a JSON fragment as its summary line, and has no summary title. It is the only one of 3,623 served episodes with a summary: its first `summary_bullets` entry starts with `{`. | data | Cause fixed 2026-12-10: the model returned `{"title": ..., "bullet", ...}` with no `"bullets": [` key, cut off mid-bullet; the strict-contract guard looked only for a `"bullets"` key, so the heuristics stored the raw object as bullet 0, summary text and short summary. The guard now also refuses an object opening with `"title"` (test_keyless_bullets_summary.py), so the episode fails instead. The stored row is NOT fixed: 6 complete bullets are recoverable from the stored text (title and 7th bullet are cut off), a corpus change needing the method and the operator's go. Seen on the walk clone; prod not checked |
| 4 | Deploy config | Without `PODCAST_PUBLISHERS_FILE`, the API uses the repo's example registry, and every news item shows no publisher. The Dashboard then reads "News: 1179 items from 0 publishers". | config check | Checked on prod 2026-12-10 (prod session, read-only docker inspect): compose-api, operator-api, player-api and player-mcp all set `PODCAST_PUBLISHERS_FILE=/app/output/publishers.yaml` from the image env, the file exists with the same sha in each, 19 publishers. Not a prod defect. Open: the Dashboard count on prod not read; source 98 has no registry entry (#2773, operator's go) |

## Library navigation (finding 1): source first, then view

The operator's choice, 2026-12-10, built on `batch-3/public`. It replaces the two old rows:
`LibraryTab.vue`'s Shows/Episodes, and the Podcasts/News row `LibraryView.vue` drew inside Episodes.

```text
[Podcasts] [News]                  <- source; News only when the corpus holds news
  Shows | Episodes                 <- when Podcasts
  Publishers | Articles            <- when News; Articles is the default
```

| Piece | Before | Now |
| --- | --- | --- |
| Source row | none; News was a second-row tab inside Episodes | `LibraryTab.vue` top row (`shell.libraryMode`), hidden without news; back to Podcasts when news goes |
| Podcasts views | Shows (`ShowsBrowse`), Episodes (`LibraryView`) | unchanged; `libraryViewMode.mode` still synced per user |
| News, Articles | `LibraryNewsList` inside `LibraryView` | `LibraryNewsList` under `LibraryTab`; its publisher dropdown reads the new route instead of paging every item |
| News, Publishers | none | `NewsPublishersView.vue`: a card per publisher (name, domain, article count, latest); a card opens Articles on it; a line counts the articles with no publisher |
| Deep links | `shell.libraryMode = 'news'`, missed when the saved view was Shows (finding 5) | `openLibraryNews(id)` and Digest's "See all" also set `shell.libraryNewsView = 'articles'`; `LibraryTab` renders from the source, so Shows no longer hides News |
| API | none | `GET /api/corpus/news/publishers`: every publisher a shown item names, most items first, plus `unattributed` |

Test ids kept, so Studio's code and specs are unchanged: `library-mode-podcasts`, `library-mode-news`
(source), `library-mode-shows`, `library-mode-episodes` (Podcasts views). New: `library-view-publishers`,
`library-view-articles`, `news-publisher-card-<id>`.

On the rehearsal clone: 16 publishers over 1,043 articles, and 136 articles with no publisher. Those
136 are aggregator links to sites the registry does not hold (github.com 18, arxiv.org 3, about 110
one-off blogs): item 18's design, not a fault.

### Studio

Studio's viewer imports this Library (`@viewer`), and three Studio files use its names:
`PersonConnections.vue` calls `shell.openLibraryNews`, `PersonGi.test.ts` asserts
`shell.libraryMode === 'news'`, and `e2e/show-rail-gi.spec.ts` clicks `library-mode-shows`. All three
are kept, so Studio needs only a `PUBLIC_REF` bump once this reaches public main. Checked: Studio
`origin/main` 955f95e with `PLATFORM_ROOT` at this tree, `vitest run`: 94 of 95 files pass. The one
failure, `graphCanvas.test.ts` (9 tests, `localStorage.clear()` undefined), also fails against
public main and against Studio's own pin `42c6c2b7c`. Studio's CI passed on 955f95e. It is this
machine's Node 26 `localStorage` global, not the change. Not run: Studio's Playwright specs.

### Wishlist

- **Publisher logos** (operator, 2026-12-10). The rows already carry `icon_url` for a publisher with
  a registered logo, but it is player-api's route (`/api/app/organizations/{id}/logo`), which the
  corpus API behind Workbench does not serve: on the clone the three logos returned 404. The grid
  shows no logo until the corpus API (or Studio's) serves that route.

## Walked with no problem found

Pass 1, every main tab: Digest, Library, Search (empty), Graph (last 7 days, 369 nodes),
Dashboard, Ops, Admin. Nothing logged:

- no `/api` response of 400 or more;
- no page errors;
- one console warning, Cytoscape's custom wheel sensitivity notice on Graph.

The digest request took 3.6 s cold.

Pass 2:

- the Library News list: publishers, bylines, summaries, the "title and link only" rows, and the
  publisher filter;
- Library Shows;
- a semantic search for an episode topic and one for a news topic;
- a news article opened from Digest;
- Digest's "Search topic".

One request took 3.8 s: `/api/corpus/feed-signals` for a feed.

## Pass 3, 2026-12-11 (the full re-walk, the operator's go)

### How

- **Code:** `batch-3/public` at `b57528e06` (W1 and the RFC-139 decisions included).
- **Data:** `podcast_b3_walk2`, restored from the rehearsal dump
  (`rehearsal-final-pre-mac4b/podcast_test_rehearsal_final.dump`, at `corpus_0034_audience`):
  3,612 episodes, 1,109 articles, 100 sources, all public. Served from rows.
- **Corpus dir:** a copy of the rehearsal corpus without `feeds/`, `sources/`, `enrichments/` or
  run dirs.
- **Registry:** a walk-only copy of the real one, plus one made-up entry naming source 98 (the
  Hacker News source) as an aggregator, so `via` has something to show. The rehearsal registry
  has none: "Hacker News has no entry".
- **API:** on 18200 with `--enable-feeds-api --enable-operator-config-api --enable-jobs-api`, so
  the Configuration dialog and its Publish/Unpublish button exist.
- **Non-admin check:** a second API on 18201 with `PODCAST_SERVE_OPERATOR_PUBLIC=1`.
- **Translated titles:** item 10's five-episode corpus (a copy) imported into
  `podcast_b3_walk_i10` with `db import-corpus --unlisted public`, served on 18202.
- **Method:** Playwright passes A to H, logging as before. Screenshots read by eye.

### Pass 3 findings

| # | Where | What | Kind | Proposed fix |
| --- | --- | --- | --- | --- |
| 6 | Configuration, Feeds | A spec entry that states no audience reads "Audience not stated" with a **Publish** button, whatever its rows hold. The rehearsal spec states none (`grep -c "audience:"` gives 0); every row is `public`. So the first click publishes, writing `audience: public` into the file. The PUT answers `items: 0`, `revision_bumped: false`. Only a second click unpublishes. | UX | Open, the owner's call: show the row's audience for an unstated entry (`/api/corpus/feeds` carries `audience`), or stamp the spec before the deploy (see 7) |
| 7 | Configuration, Feeds | On a spec with no audience stamped, every list write is refused: Add, Edit, Delete and Raw JSON all send the whole list (`persistFeedsFromCrud`). `PUT /api/feeds` answers 400 "every feeds[] entry needs `audience`…; missing on" plus 98 URLs. The error fills the dialog and the list goes empty. This is the 2026-12-10 "Allow, for now" design: every write requires `audience`, and the stamp is "a tidy-up after" the deploy. From the deploy until the stamp, the Workbench cannot add, edit or delete a feed. | design gap | Open, database's call: stamp prod's spec in the deploy window, or have the list write accept an unchanged unstated entry |
| 8 | Rows, source 98 | The Hacker News source (`source:a8c3140f4b866cb9bc76`, feed `hn.algolia.com/...`) is titled `attentionshoppers.net`, the host of one of its links. Today's code titles an unregistered source from its own feed host (`unregistered_source_title`, `source_url` first); the article site is only the fallback for items written before `source_url` existed. So this is stored data from older code. | data | Open, database's: a row fix from stored evidence (the source's feed URL). Prod not checked |
| 9 | OG, episode card | A public episode's card is a 1.86 MB PNG: 3.0 s cold, 1.66 s warm (rendered again each time; `Cache-Control: max-age=3600` covers repeats at the edge). The person card is 23 KB in 0.14 s. | perf | Open: not measured further (the artwork's size is the likely cause, unverified) |

### Walked and working

- **Unpublish (RFC-138):** the second clicks moved The Rest Is History and meduza.io to review.
  The PUTs answered 200 with `items: 64` and `items: 105`, `revision_bumped: true`. Rows after:
  public 3,548 episodes and 1,004 articles, review 64 and 105, revision 8 to 10. The Library's
  "In review" filter lists the 64. The second build logged `lease_refused`, with the feed named,
  because the first build held the lease; the route documents that.
- **The 409:** with the walk spec stamped from the rows (100 of 100 entries matched a row), a Raw
  JSON write that flips the unpublished show back answers 409. The dialog says "A show's audience
  is changed with its Publish or Unpublish button, not by editing the feed list." Rows unchanged.
- **Who sees review**, on the `operator_public` posture:

  | Caller | Episodes | Articles |
  | --- | --- | --- |
  | Anonymous | 401 | 401 |
  | Listener (`pat-player`) | 403 | 403 |
  | Creator (`cory-creator`) | 3,546 | 916 |
  | Admin | 3,610 | 1,021 |

  The differences match the 64 and 105 rows in review exactly. Anonymous and listener PUTs to
  `/api/feeds/audience` answer 403. On the default `full` posture every request reads as admin,
  by design (ADR-116, `viewer_access.operator_viewer`).
- **OG:** the news-only person card (`person:min-aung-hlaing`, 14 public articles, no episode)
  answers 200. The unpublished show and its episode answer 404 (RFC-138 §4).
- **`via`:** 107 items carry it. A row reads "adamgreenough.net · via Walk Aggregator…", and the
  publisher filter lists the 107.
- **Translated titles** (item 10): the English title, then "Original title: …", in the list and
  the rail. Show cards carry a language badge.
- **Also working:** every main tab; the graph's node detail (Xi Jinping: 49 episodes and an "In
  the news" section of articles); a topic opened from the show rail; a search result opened into
  the episode rail; the six Configuration tabs (Feeds, Enrichment, Job Configuration, Scheduled,
  Index, Health).
- **Finding 2's fix** shows in the browser: "All time → Dec 11, 2026…".
- **Problems logged:** no page errors, no console errors except the deliberate 400s and 409, and
  no other `/api` response of 400 or more.
- **Slow requests:** the digest (`window=all`) 3.6 to 4.3 s cold; `feed-signals` for one show 4.4
  and 6.4 s cold.

### Seen, not a Workbench fault

- **Search** finds no news-only entity: Min Aung Hlaing returns other people and no article hit.
  RFC-139 leaves search out ("whether person and organisation search over every type needs index
  rows is not decided").
- **Admin's news total is 1,021, not 1,109:** 88 articles are not served (23 withheld, 1
  unusable, 64 `served=0`).
- **Show descriptions** stay in the source language: no English description is stored
  (`feed_description_original` is null). Item 10's question.

### Not covered

- **A person page reached from an episode's people:** the episode used on 12-10 was not on the
  first page and the step timed out. The person rail was walked from the graph instead.
- **Gestures overlay:** in passes B, C and E it covered the graph and the scripted "Got it" click
  did nothing (the error was swallowed). In pass G it did not appear within 4 s. Unproven either
  way.
- **The projections after an unpublish:** counts and rankings were not checked.
- **Republish:** not walked.
- **Prod:**
  - the HN source's title on prod;
  - the OG card size on prod;
  - whether prod's spec is stamped.
- **Studio's screens:** Studio's review list is database's half of item 9.
- **Translated titles in search:** item 10's search part, #2776.
- **Phone width, and the light theme.**
- **The 12-10 slow requests on prod.**
