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

## Not walked yet

- A search result opened from the results list, and a person page reached from an episode's
  people. The walk script's selectors did not match; this is not known to be an app fault.
- Topic and show pages, and the graph's node detail.
- The shell editors: enrichment config, feed overrides, scheduled jobs.
- Everything after W1's later commits (to re-walk).
- "Shows in review": plain Workbench has no such screen. It is Studio's, database's half of item 9.
