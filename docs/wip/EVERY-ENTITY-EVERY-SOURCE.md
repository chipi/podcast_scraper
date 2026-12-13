# Every entity, every source (batch 3 item 3)

- **Status**: plan, reviewed by database (merged #2772); the operator's decisions in §6 (2026-12-10)
- **Owner**: Player session; Common's parts with ingestion
- **Date**: 2026-12-10
- **Folds in**: #157 (identity matching across news, batch 3 item 1's identity part); designed
  together with Player's RFC-138 (shows in review), batch 3

> **Superseded as the design by [RFC-139](../rfc/RFC-139-every-entity-every-source.md) (2026-12-11).**
> This plan treats news as a set of "news-only" entities added beside podcast ones, and W3 was
> built that way (Common 3adf168c). The operator's model is the opposite: people, organisations,
> topics, themes and storylines are source-agnostic, and podcasts and news are sources into them
> ([ADR-185](../adr/ADR-185-an-entity-is-source-agnostic.md) to
> [ADR-188](../adr/ADR-188-settings-filter-what-is-shown.md)). Read this note's workstreams, gaps
> and counts as history; RFC-139 §7 says which of §6's decisions are kept and which superseded, and
> W3 is rebuilt on RFC-139 §4.

## 1. The rule

The operator, 2026-12-10: news articles and podcast episodes are two sources of the same entities.
A person, organisation, topic, object, theme or storyline is one entity whatever source names it,
and every surface behaves the same for it: its page, its enrichment (bio, photo, logo,
description), its identity (spelling variants joined), search, and the aggregates it feeds.

What prompted it (prod 1.2, 2026-12-10 07:24 UTC): a News "Who & what" chip opened
`/api/app/persons/person:hilda-sirec -> 404`; `person:elizabeth-stone -> 200`, because an episode
names her. Batch 2 item 11 fixes the person and topic pages only (public #2769 plus the Player half);
batch 2 item 15 hides organisation labels in the News sheet until this item brings their page.

## 2. Why it happens: one default

`content_types.py:47`: `PODCAST_ONLY`, "The default for every shared read: podcast episodes only."
ADR-177 decision 8 made it the default so readers needed no change while new types arrived;
RFC-134 §5 says a reader "opts in when that type ships (News 1.0)". News opted in for themes and
storylines (`news_item_ids`), topic trends, the News pages and news search. No entity-level reader
opted in, and the identity ledger never did, although RFC-134 §8 and ADR-180 decision 1 say news
people join the same person graph.

## 3. The gaps (audit of origin/main, 2026-12-10; file:line in the audit transcript)

Read from source, not from prod data. "Deliberate" means a comment gives the reason.

| Area | Where | What news-only entities miss | Deliberate? |
| --- | --- | --- | --- |
| Entity index | public `server/kg_index.py:77-81` (`kg_item_nodes(conn, PODCAST_ONLY)`), `catalog_cache.py:116-127` | every page, count and lookup built on the index | no, the default |
| Pages | public `relational_view.py` person / topic / org cards; Player `routes/app_relational.py` | the page (404); related people and topics; OG cards | no; item 11 fixes person and topic |
| Organisation page | Player web | no page exists (decision 2026-11-12, reversed 2026-12-10) | yes, reversed |
| Enrichment | Common `person_web.py:940`, `org_web.py:206`; inputs `executor.py:469-490` `all_bundles=episode_bundles` | bio, photo, logo, description; worse, `person_web._drop_departed` drops a bio once the person survives only in news | no |
| Other corpus enrichers | Common `topic_similarity`, `topic_consensus`, `guest_coappearance`; public `topic_cooccurrence_corpus` | similarity, consensus, co-appearance | no (co-appearance: §6 item 5) |
| Identity | Common `identity/db/ledger_inputs.py:147` `ledger_items(content_types=PODCAST_ONLY)`, `entity_clusters.py`, `guards.py` | spelling variants never joined; no news evidence for guards | no; contradicts RFC-134 §8 / ADR-180 |
| Resolver | Common `stages/identity/resolver.py` | files path podcast-only, rows path counts news: two answers | no, an inconsistency |
| Search and lookup | public `resolve_entity`, `search_interests`, Player `/entities/search` | a news-only entity cannot be found or followed | no |
| Search index | public `two_tier_indexer.py:866`, `news_index.py` (topic rows only) | person and organisation search over news | yes (own tables) |
| Graph view | public `scoped_graph.py:407` (KG `PODCAST_ONLY`, GI both) | news entities in the relational graph | no |
| Cards' related lists (added 2026-12-13) | public `relational_view.py` person, topic and org cards count co-occurrence over episodes only | related people, organisations and topics; a news-only entity has none | no; W1's scope left it out, no decision did (W1-a) |
| Whole corpus graph (added 2026-12-13; **the audit missed it**) | public `CorpusGraph.build` reads podcast KG only | news entities in the corpus graph | no (W1-b) |
| Trends | Common `temporal_velocity.py:423-427` | persons from news | yes: bylines (2026-12-09) |
| Storylines | Common `storyline_news.py` | news forming a storyline (it attaches after) | yes |
| Merge counting | Common `merge_rule.py:132-135` | news counts in a merge's episode count | yes |

One visible contradiction today: `/trending` can rank a topic only news names (the trend envelope
counts news topics) while its page is a 404 and `resolve_entity` cannot find it.

## 4. The design

**One entity, two kinds of appearance.** An entity's appearances are its episodes and its
articles, kept apart: `episode_count` stays the episodes' own, articles count in `article_count`
(item 11's shape). The listener's Show news setting decides whether articles are shown; an entity
only articles name exists for a listener with news on and is a 404 for one with it off.

**A named source set, not a changed default.** Public gets `ENTITY_SOURCES = {podcast_episode,
news_article}` next to `PODCAST_ONLY`, and every entity reader in §3 that is not deliberate takes
it explicitly. `PODCAST_ONLY` stays the default for episode surfaces (players, catalog, rails),
which are about listening. Flipping the default would change hundreds of episode reads at once.

**Canonical, not written, ids.** "Named only in news" means no served episode names any entity
sharing its `canonical_id`; some news ids are already joined (`person:zohran-mamdani`, a news id,
has the canonical of the podcast "Zoran Mamdani"; database, 2026-12-10). W1's index counts at the
canonical level: an entity's episodes and articles are those of every entity in its canonical
group.

**The label is not the key.** `natural_id` is a slug of the written name, so "Mayor Zohran
Mamdani" is `person:mayor-zohran-mamdani`, a separate entity with its own canonical. Honorific and
title prefixes, frequent in news, are a W4 case.

**Byline authors.** An article's author is a person with the role `author`. Item 11 counts an
article on a person's page only when it names them other than as author; trends exclude persons
from news for the same reason. Authors get no page or bio for now (§6 item 2).

## 5. Workstreams, order and size

Sizes are my estimates in working sessions (one session about half a day), not measured.

| # | Repo | Work | Depends on | Size |
| --- | --- | --- | --- | --- |
| W1 | public | Entity index over `ENTITY_SOURCES` (per entity: episodes and articles); org card `news` (item 11's pattern); `resolve_entity`, `search_interests`, entities search see news-only entities; scoped graph KG over both; OG cards. **Built: batch-3/public f9d9a080d (2026-12-11), see "W1: what was built"** | item 11 merged | 3 |
| W1-a | public | The cards' related people, organisations and topics count every item that names the entity, an article at its type's `group_weight` (news 0.5, database's choice of 2026-12-13 from the measurement); bylines, the article's own publisher and review items left out. One rule for every entity (database, 2026-12-13: option a). See "W1-a: what was built" | W1 | 1 |
| W1-b | public | `CorpusGraph.build` over news. **Closed, not built (database, 2026-12-13).** Prod serves from rows (infra `config/prod-settings.env:113`, `PROD_CORPUS_SERVED_FROM_ROWS=1`), and every rows reader uses `scoped_corpus_graph`, which W1 widened: public's `/relational/*` routes and Common's MCP graph tools (`graph_scope.subject_graph`, connectivity's `KGProximitySearch`, the server warm-up); the Workbench graph tab merges per-episode artifacts and reads no `CorpusGraph`; Player has no reader (public's survey, 2026-12-13). A known difference: off rows (DR), the whole graph `get_corpus_graph` builds stays podcast-only | W1 | — |
| W2 | Player | An entity page opened by a written id the identity build joined replaces its URL with the card's canonical id, so follow, favourite, share and "recently viewed" key on one id (public's review of W1, 2026-12-10); organisation page (the person/topic page shell, the existing org card and logo route); organisation chips in the episode's and the article's Who & what (reverts item 15); follow organisations (§6 item 1); search results. **Built: batch-3/player e5e2a698 (2026-12-11), see "W2: what was built"** | W1 | 3 |
| W3 | Common (with ingestion) | `person_web` / `org_web` read entities from both sources; `_drop_departed` keeps an entity present in either; `topic_similarity` / `topic_consensus` include news topics. **Built: batch-3/common 3adf168c (2026-12-11), see "W3: what was built"; `topic_consensus` not (no article GI on rows)** | W1's source set | 2 |
| W4 | Common (with ingestion) | Identity: `ledger_items` and the guards' evidence read news items (ADR-180 decision 1); the resolver's files and rows paths agree; news as merge evidence (§6 item 4); honorific and title prefixes ("Mayor …"); a candidate rule better than surname plus initial, and an eval set before any merge | — | 3 |
| W5 | all | RFC-138 alignment: review shows stay out of every reader W1-W4 widen (designed with RFC-138) | RFC-138 review | 1 |

Order: W1, then W2 and W3 side by side, W4 last (it changes canonical ids, which every cache and
page reads). Total about 12 sessions, plus review and CI on a shared runner.

### W1: what was built (2026-12-11)

Public, `src/podcast_scraper/`; tests `tests/integration/server/test_entity_every_source.py`.

- `content_types.ENTITY_SOURCES` (`{podcast_episode, news_article}`) next to `PODCAST_ONLY`, which
  stays the default.
- `server/kg_index.py`: the index also reads the served articles of the viewer's class
  (`news_access.items_with_nodes`, through `entities_from_kg`: the episodes' filters and labels), a
  byline author and the article's own publisher left out, as Player's Who & what leaves out both
  (`app_news_rail.article_nodes`); `news_access.articles_naming` does the same for the cards. Per
  entity it keeps the articles apart from the episodes, under the canonical id: `person_to_arts`,
  `topic_to_arts`, `org_to_arts` (`person_articles`, `topic_articles`, `org_articles`) and
  `news_*_ref_by_norm`. `episodes`, `*_to_eps` and `*_ref_by_norm` are built as before.
- `relational_view.py`: `build_org_card(news=)` returns `AppOrgCardWithNews` (articles under any id
  of the canonical group, an org only articles name has a card with no episodes);
  `resolve_entity(news=)` and `search_interests(news=)` also find an entity only articles name
  (after the episodes' own match of its kind; a topic or person only).
- `search/scoped_graph.py`: the scope and the KG read `ENTITY_SOURCES`; articles' KG follows the
  episodes'.
- `server/og/build.py`: topic, person and organisation cards are built with `news=True`; an entity
  with no episode says "N articles".
- The listener's Show news setting reaches public as the `news` keyword of the card builders, and now
  of `resolve_entity` and `search_interests`; the routes that pass it are Player's (W2).
- RFC-138 (W5 for W1): the index is one per viewer class and takes its articles from
  `cached_served_items(viewer=...)`, so an article in review is in the admin's index and not the
  public one. The relational readers read as `PUBLIC` (RFC-138 §4: aggregates, one answer for
  everyone), so an entity only review articles name is a 404 for them.

- `server/news_access.py`: the news caches' token now includes the publisher registry's path. The
  index reads every corpus's articles, so a test (or a process) that read them under another
  registry filled the cache, and `max` of the file times hid which registry file was in use
  (`test_served_from_rows_news` failed after `test_app_og`).

Changed on purpose: `resolve_entity`, `search_interests` and `build_org_card` with `news=True`; the
OG cards (an entity only news names has one); the scoped graph (an entity's graph holds the
articles naming it; under `max_items` an article can take the place of an older episode).

**Not covered (W1)**

- Related people, organisations and topics of a news-only entity: the cards list co-occurrence from
  episodes only, so an entity only articles name has none (§3 lists it; W1 scope does not).
- An organisation search kind (`InterestKind` has none; W2 with §6 item 1) and Player's routes
  passing `news`.
- A publisher an article it did not publish names has an organisation card with that article; one
  only its own articles name has none. Not tested with a second publisher naming it (the fixture has
  one publisher). The scoped graph still draws an article's publisher node, as its KG holds it.
- The whole corpus graph (`CorpusGraph.build`) still reads podcast KG only; the parity test
  (`test_scoped_graph_rows`) builds its oracle over both.
- `topic_cooccurrence_corpus`, the search index, trends, storylines (deliberate, §3), identity (W4),
  enrichment (W3), Player (W2).
- Prod: not run on prod data. The index build was measured on a clone of the rehearsal database
  (4,905 items), served from rows, one build per process: 3.0 to 4.0 s before W1 and 4.2 to 6.8 s
  with it, with peak RSS 374 to 376 MiB either way; the article maps add 2,733 persons, 10,152
  topics and 3,511 organisations.
- A written id only news joins (W4) stays a separate entity; honorifics are W4.

### W1-a: what was built (2026-12-13)

- `server/kg_index.py`: the index keeps each article with what it names (`other_item_entities`,
  `ItemEntities`), as filtered as `*_to_arts`: no byline author, no own publisher, only the
  viewer's class's articles.
- `server/relational_view.py`: the person, topic and organisation cards add their articles'
  co-occurrences after their episodes', each article at `ContentType.group_weight` (news 0.5). The
  counts are float tallies ranked as `Counter.most_common` ranks them (ties by first count). Whatever
  the Show news setting: it decides what is listed, not what is counted (ADR-188).
- Tests: `test_entity_every_source.py` (a news-only person, organisation and topic each get their
  article's entities; an organisation episodes name also counts its article, and the public's card
  leaves out a review article's people while the admin's keeps them).
- A topic's share card counts its related people as voices, so a news-only topic reads "1 article ·
  1 voice" (kept: an episode-mentioned person already counts; database, 2026-12-13).

Measured on a copy of the rehearsal restore at corpus head, as the public sees it, 150 sampled
entities per kind and group. Entities named by both sources, top-5 of each list against episodes
only, weight 0.5: persons 65 of 150 cards changed (mean top-5 overlap 0.953), organisations 89
(0.953), topics 43 (0.987); at weight 1: 73 (0.923), 96 (0.918), 45 (0.980). News-only: 284 of
300 person lists filled, 430 of 450 organisation lists, 119 of 150 topic lists, whatever the weight.
Card build time on the same sample (median of three, alternating, at load 7 to 11 from other
worktrees): medians moved by 0.2 ms or less in every group (persons both 8.91 to 9.14 ms,
organisations both 5.05 to 5.08 ms, topics both 3.13 to 3.17 ms); the slowest card,
`person:donald-trump` with 88 articles, went from 13.0 to 18.6 ms.

**Not covered (W1-a)**

- Theme and storyline cards: their people come from their members, unchanged.
- Prod data; entities outside the sample.
- The whole corpus graph (W1-b; closed, not built: see the plan's W1-b row).

### W2: what was built (2026-12-11)

In Player (batch-3/player e5e2a698):

- An entity page opened by a written id the identity build joined replaces its URL with the card's
  canonical id; follow, share and recently viewed key on it.
- `/organization/:id` is a page: the org card with its articles when the listener's Show news
  setting is on (`?news=1`, the card a shared read as for people and topics), the logo, Follow and
  Share.
- Organisations are chips in an episode's and an article's Who & what (item 15 reverted).
- Organisations are followable; `reference_integrity` re-keys `org:` ids (§7) and leaves the
  publisher `org:` tokens of Less like this alone. A follow of an entity only articles name is not
  read as gone.
- Search shows the resolver's organisation answer in an Organisations section with its chip.
- Entity and interest lookups pass the Show news setting.

**Not covered (W2)**

- A heart and a board for organisations: public's favourite and board kinds end at theme.
- Copy link for an organisation: native link config (AASA, Android manifest) and public's
  `spa._PATH_KIND`.
- Organisation name search: `search_interests` has no organisation kind; Search shows only the
  resolver's exact answer.
- Organisation follows do not feed the news rails, Discover, Follows or Mix.
- A followed news-only entity's Following row reads its card without `news`, so it falls back to
  its id's words.
- The file-served corpus's org id map; Playwright, iOS and Android; organisations have no hue of
  their own.

### W3: what was built (2026-12-11)

In Common (batch-3/common 3adf168c):

- News does not join the enrichers' bundles: `guest_coappearance` reads them and stays
  episodes-only (§6 item 5). Each enricher reads the shown news itself through
  `news_topics.shown_news_items`, the reader the themes and trends already used. It now also
  carries each item's people (not its byline authors, the KG's `PARTICIPATES_IN` role `author`;
  no unresolved speaker placeholder) and organisations (not its own publisher), as W1's index
  leaves both out. Over rows it reads the public items only (`Viewer.PUBLIC`, W5).
- `person_web` 0.3.0: a person only articles name is looked up under the same caps;
  `_drop_departed` keeps a bio while either source names the person. A byline-only person gets
  no bio (§6 item 2).
- `org_web` 0.2.0: the same for organisations.
- `topic_similarity` 1.3.0: a topic only articles name is embedded by its label and ranked; an
  episode's label wins where both name it.
- `temporal_velocity` 1.5.0: a person an article names counts in the person series (§6 item 3); a
  byline never does.
- The web enrichers carry their rows whatever the version, so the bumps cause no re-fetch.
- Measured on a restore of prod's corpus of 2026-12-11 (2,769 shown articles of 3,032; over rows,
  the reader alone, not the web fetches), three rounds: the reader 1.83 to 1.93 s with people and
  organisations against 1.61 to 1.87 s for the topics-only reader before it; person_web's read
  1.91 s (5,511 people), org_web's 1.80 s (6,850 organisations), against caps of 1,200 s and
  3,600 s. 2,179 articles name a person (8,122 mentions), 2,719 an organisation (15,184).

**Not covered (W3)**

- `topic_consensus` takes no news: it reads GI (insights, quotes, speakers), and an article's GI
  is never written to rows (Common `stages/gi/db_write.py`: "a news_article item's GI is not this
  writer's"). Consensus over news needs article GI on rows first, a separate change. Prod runs it
  with `enabled: false` (viewer_operator.yaml, 2026-12-11).
- `topic_similarity` is `enabled: false` on prod too. When it is turned back on, expect the news
  topics in its set: 20,454 more on prod's 2026-12-11 snapshot (§7's query) beside 32,197, so
  its O(topics²) cosine grows about 2.7 times and the first run embeds about 20,000 new labels.
  Not measured.
- `person_web` is held on prod; when the operator turns it back on, its backlog includes the
  news-only people (5,031 on the 2026-12-11 snapshot), caught up by the daily runs (§6 item 6).
  `org_web`'s is 5,532 organisations, about 28 days at 200 a run.
- `identity_refusal` gets no news descriptions as context: a news-only person is judged without
  one.

## 6. The operator's decisions (2026-12-10)

1. **Organisations are followable**, like people and topics: W2 builds the organisation page
   with Follow, and the `reference_integrity` re-key (§7) covers organisation ids.
2. **Byline authors are left out** for now: no page and no bio for a person named only as an
   author.
3. **People named in news count in trends**, authors still excluded by role (as item 11 does):
   `temporal_velocity` counts them (W3).
4. **News items count as evidence in identity merges**; merges stay reviewed, with a dry run and
   undo (W4).
5. **Co-appearance stays episodes-only.**
6. **No special Wikidata run**: the daily runs catch the news-only people and organisations up
   under the existing cap (§7, option a).

## 7. After rollout: what has to run on prod

- **Pages, search, lookup (W1, W2)**: read-time; nothing to backfill. The entity index and caches
  rebuild on their next token change.
- **Enrichment (W3)**: the daily enrichment picks news-only entities up incrementally; `org_web`
  looks up at most 200 new organisations a run, so a backlog of N takes N/200 days. Each lookup is a
  Wikidata web fetch; the operator chose (a), §6 item 6: (a) let the daily runs catch up, (b) one bounded run with the
  operator's go, (c) no lookups for news-only entities. No model and no DGX either way.
- **Identity (W4)**: a new identity build including news items, then the canonical ids it changes
  propagate to rows, projections and caches. That is a corpus change under RFC-135: dry run,
  outcome table, receipts, undo, an independent review and the operator's go.
- **A listener's follows and saves after a merge (W4)**: a follow, favourite, note or board item
  keyed by an entity that merges into another is re-keyed to the canonical by Player's
  `reference_integrity` pass (it re-keys "a topic or person spelling the corpus maps to its
  canonical", silently, with receipts and `rekey_references.py --undo`; persons and topics today, organisations added (§6 item 1)); a listener who followed
  both ends with one follow. Caches keyed by entity id rebuild on the identity build's token. The
  W4 dry run lists the follows and saves each merge re-keys.
- **Search index**: no change unless person and organisation rows are added for news (not proposed);
  if they are, targeted in-place rows, not a rebuild.
- **The counts** (database, 2026-12-10, read-only query
  `/work/t/feedsnap-out/news_only_entities.sql` on the rehearsal database
  `podcast_test_rehearsal_final`, a pre-cut-over copy, **not live prod**; prod's run needs the
  operator's go). Canonical entities, bylines excluded:

  | | News only | Both | Episodes only |
  | --- | --- | --- | --- |
  | Persons | 2,465 | 264 | 10,942 |
  | Organisations | 2,677 | 845 | 8,316 |
  | Topics | 9,201 | 951 | 29,586 |

  - Persons named only as byline authors: 636 (§6 item 2).
  - News-only entities whose squashed label equals an episode entity's: persons 32, organisations
    9, topics 8 (e.g. Sergey / Sergei Lavrov, Jamieson / Jameson Greer): the clearest variants.
  - Same surname and first initial: 162 persons, mostly different people (Barry / Bradley
    Williams): a noisy upper bound, not a candidate rule.
  - So W3's backlog: about 2,700 organisations (about 14 days at 200 a run) and 2,500 persons.

  W4 is sized against these; the operator answered §6 on 2026-12-10.

- **Corrected on prod's snapshot of 2026-12-11** (ingestion, 2026-12-11): the same query, run
  unchanged (its statement timeout raised) on a restore of `corpus-20261211.dump` (sha256
  603528847e…), read-only. News grew since the rehearsal copy; every count above is about doubled:

  | | News only | Both | Episodes only |
  | --- | --- | --- | --- |
  | Persons | 5,031 | 476 | 11,197 |
  | Organisations | 5,532 | 1,313 | 8,233 |
  | Topics | 20,454 | 1,751 | 30,446 |

  - Persons named only as byline authors: 1,174.
  - Squashed-label twins: persons 57, organisations 16, topics 21.
  - Same surname and first initial: 342 persons.
  - So W3's backlog: 5,532 organisations (about 28 days at 200 a run) and 5,031 persons. W4's
    record (0069) is sized against these.

## Not covered

- Prod data: every gap above is read from source on origin/main; the counts in §7 are from the rehearsal copy, not live prod; whether news `item_entities` /
  `item_nodes` rows are fully populated on prod is not verified.
- Not read: public `corpus_search.py` / `retrieval.py` entity filters, `intents_explore.py`, the
  Workbench, Common's MCP tools other than `resolve` and `catalog`, Player's goal reel, learning
  path, recap, resurfacing, stats and corpus-strength entity logic.
- Whether `artifacts_from_rows` canonicalises news node ids.
- The sizes are estimates, not measured; the backlog sizes need the prod counts in §7.
