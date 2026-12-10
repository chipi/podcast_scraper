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
| 1 | Library | News is nested under Episodes: a top row "Shows / Episodes", then a second row "Podcasts / News" that only Episodes shows. The operator (2026-12-10): confusing. | UX | Source first, then view (operator's choice, 2026-12-10): see "Library navigation" below |
| 5 | Library, deep links | Digest's "See all in Library" lands on Shows, not News, when the Library's saved view is Shows. Walk: Library, then Shows, then Digest, then "See all in Library" gave `library-mode-shows` `aria-pressed="true"` and no `library-news-list`. The cause: `shell.libraryMode = 'news'` is read only inside `LibraryView` (Episodes); `LibraryTab` keeps `libraryViewMode.mode = 'shows'`. `shell.openLibraryNews` (the article rail and the news search rows) has the same gap. | bug | Goes away with finding 1's restructure: a news link sets the top source to News |
| 2 | Digest | With the "all" window the date range reads "Jan 1, 1970, 1:00 AM → …". The API sends `window_start_utc: 1970-01-01T00:00:00Z` for `window=all`, and the view prints it. | display | Show "All time" when the window is `all` |
| 3 | Library, one episode | "In Moscow's Shadows 274" (`Buzzsprout-20227990`) shows a JSON fragment as its summary line, and has no summary title. It is the only one of 3,623 served episodes with a summary: its first `summary_bullets` entry starts with `{`. | data | A row fix from the stored summary, or re-run its summary (an LLM call, so the operator's call) |
| 4 | Deploy config | Without `PODCAST_PUBLISHERS_FILE`, the API uses the repo's example registry, and every news item shows no publisher. The Dashboard then reads "News: 1179 items from 0 publishers". | config check | Confirm each deploy sets `PODCAST_PUBLISHERS_FILE` to the real registry |

## Library navigation (finding 1): source first, then view

The operator's choice, 2026-12-10. It replaces today's two rows: `LibraryTab.vue`'s Shows/Episodes
row, and the Podcasts/News row that `LibraryView.vue` draws inside Episodes.

```text
[Podcasts] [News]                  <- source; News only when the corpus holds news
  Shows | Episodes                 <- when Podcasts
  Publishers | Articles            <- when News
```

| Piece | Today | After |
| --- | --- | --- |
| Source row | none; News is a second-row tab inside Episodes | `LibraryTab.vue` top row; hidden when `shell.hasNews` is false |
| Podcasts views | Shows (`ShowsBrowse`), Episodes (`LibraryView`) | unchanged components |
| News, Articles | `LibraryNewsList` inside `LibraryView` | `LibraryNewsList` directly under `LibraryTab`; its publisher filter stays |
| News, Publishers | none | a grid like Shows: publisher name, domain, item count; a card opens Articles filtered to it |
| State | `libraryViewMode.mode` (`shows`/`episodes`, synced per user), `shell.libraryMode` (`podcasts`/`news`) | one source (`podcasts`/`news`) plus a view per source; the synced pref keeps the last view |
| Deep links | `shell.libraryMode = 'news'`, missed when the saved view is Shows (finding 5) | `openLibraryNews(publisherId)` sets source News and view Articles (or Publishers when no id) |

Open points:

- **Publishers data.** No route lists publishers. `LibraryNewsList` builds its dropdown by sweeping
  `/api/corpus/news/items` page by page. The grid needs either a small route (registry publishers
  with item counts from rows) or the same client sweep. The route is the cleaner one; it is new API.
- **Tests.** e2e specs use `library-mode-*` test ids for both rows (`library-mode-shows`,
  `library-mode-news`). The ids get renamed (`library-source-*`, `library-view-*`) and the specs are
  updated with them.
- **Not decided:** whether Publishers or Articles is News's default view. Proposed: Articles,
  newest first, as today.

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
