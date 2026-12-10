# Every entity, every source (batch 3 item 3)

- **Status**: plan, reviewed by database (merged #2772); the operator's decisions in §6 (2026-12-10)
- **Owner**: Player session; Common's parts with ingestion
- **Date**: 2026-12-10
- **Folds in**: #157 (identity matching across news, batch 3 item 1's identity part); designed
  together with Player's RFC-138 (shows in review), batch 3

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
| W1 | public | Entity index over `ENTITY_SOURCES` (per entity: episodes and articles); org card `news` (item 11's pattern); `resolve_entity`, `search_interests`, entities search see news-only entities; scoped graph KG over both; OG cards | item 11 merged | 3 |
| W2 | Player | An entity page opened by a written id the identity build joined replaces its URL with the card's canonical id, so follow, favourite, share and "recently viewed" key on one id (public's review of W1, 2026-12-10); organisation page (the person/topic page shell, the existing org card and logo route); organisation chips in the episode's and the article's Who & what (reverts item 15); follow organisations (§6 item 1); search results | W1 | 3 |
| W3 | Common (with ingestion) | `person_web` / `org_web` read entities from both sources; `_drop_departed` keeps an entity present in either; `topic_similarity` / `topic_consensus` include news topics | W1's source set | 2 |
| W4 | Common (with ingestion) | Identity: `ledger_items` and the guards' evidence read news items (ADR-180 decision 1); the resolver's files and rows paths agree; news as merge evidence (§6 item 4); honorific and title prefixes ("Mayor …"); a candidate rule better than surname plus initial, and an eval set before any merge | — | 3 |
| W5 | all | RFC-138 alignment: review shows stay out of every reader W1-W4 widen (designed with RFC-138) | RFC-138 review | 1 |

Order: W1, then W2 and W3 side by side, W4 last (it changes canonical ids, which every cache and
page reads). Total about 12 sessions, plus review and CI on a shared runner.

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

## Not covered

- Prod data: every gap above is read from source on origin/main; the counts in §7 are from the rehearsal copy, not live prod; whether news `item_entities` /
  `item_nodes` rows are fully populated on prod is not verified.
- Not read: public `corpus_search.py` / `retrieval.py` entity filters, `intents_explore.py`, the
  Workbench, Common's MCP tools other than `resolve` and `catalog`, Player's goal reel, learning
  path, recap, resurfacing, stats and corpus-strength entity logic.
- Whether `artifacts_from_rows` canonicalises news node ids.
- The sizes are estimates, not measured; the backlog sizes need the prod counts in §7.
