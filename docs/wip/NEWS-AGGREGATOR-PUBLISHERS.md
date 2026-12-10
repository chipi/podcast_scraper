# News from aggregators: two publishers per article (batch 3 item 6)

Design note, 2026-12-10. Decided by the operator the same day, as recommended: D1 a, D2 a, D3 b,
D4 a, D5 a, D6 a, D7 a, D8 b for batch 3 (a later), D9 b. What was built is under
[Decided and built](#decided-and-built) at the end.

## The problem

An aggregator (Hacker News today) surfaces articles other sites wrote. Each such article has two
publishers: the aggregator that surfaced it, and the site that wrote it. Every surface today knows
one publisher per article, so it must pick one, and whichever it picks, one of the two questions a
listener asks goes unanswered: "who wrote this?" and "where did this come from?".

## What exists today

Read from the code on `batch-3/public` and `batch-3/player`, 2026-12-10.

- **One publisher per served item.** `news_items.served_item` returns `publisher` (`{id, name,
  ...}` or null), `site` (the article URL's host without `www.`) and `source_id`. Nothing names the
  aggregator as such.
- **The publisher rule, batch 2 item 17** (#2773, `3ca3fc67b`): the item's own `publisher_id`,
  else the registered publisher whose domain matches the article's host, else the publisher of
  the item's source. So a Hacker News story linking to a registered site names that site; a story
  linking to an unregistered site names Hacker News.
- **Unchanged by item 17:** a news source's title (`registry.for_source`, item 18), and the KG
  `Source` node's `PUBLISHED_BY` edge (also `for_source` alone). So for a Hacker News story about a
  registered site, the card names the site while the KG says Hacker News published it.
- **What acts on a publisher in the player** (`app_news_rail.py`, `app_user_state.py`,
  `UXS-012`), always on `publisher.id`:
  - **Mute** ("Fewer from this publisher", renamed Mute 2026-12-09). An `org:` id in the
    listener's Suggested less; it removes that publisher's articles from Home's strip, Discover's
    News and the News page. The article row's right swipe and round button do this.
  - **The News page's publisher menu and filter** (`/news?publisher=`). The menu lists the
    publishers of the articles in reach; the publisher square and name open the page on it.
  - **Follows:** none. UXS-012: "there is no publisher page while publishers cannot be followed".
  - **Trends:** no publisher-keyed trend was found in either repo's code (a search for trend
    near publisher, 2026-12-10). The Workbench Dashboard counts "N items from M publishers", and
    its Publishers view lists publishers with their item counts.
- **An unregistered site has no id.** `site` is a bare host. It cannot be muted or chosen in the
  menu; UXS-012: "A site with no publisher the News page lists stays plain."

## What the design must keep

Item 17's decision stands: a story linking to a known publisher shows that publisher, and only an
unknown site shows the aggregator. Everything below builds on it.

## Decisions for the operator

Each has options and a recommendation. Numbered so a reply can be "D1 b, D2 a, ...".

### D1. Does a served item carry the aggregator separately?

- **a (recommended).** Add `via`: the publisher of the item's source when it differs from
  `publisher` (`{id, name}`, else null). For Hacker News stories `via` is Hacker News; for a site's
  own RSS item `via` is null. `publisher` keeps item 17's rule, so nothing that reads `publisher`
  today changes.
- **b.** Keep one publisher and derive "via" from `source_id` on each surface. Each surface
  repeats the registry lookup, and the API cannot say it.

### D2. What does the card show?

- **a (recommended).** The publisher line reads "`<publisher>` · via Hacker News" when `via` is
  set. For an unregistered site: "`<site>` · via Hacker News", where today it shows "Hacker News".
  The square stays the publisher's (for an unregistered site, the aggregator's square, as today).
- **b.** As today: one name, no "via".
- **c.** "via" only inside Who & what (the sheet), not on the row.

### D3. Does an unregistered site become something a listener can act on?

Today it has no id, so it cannot be muted or filtered.

- **a.** Give it an id derived from its host (for example `site:example.com`), served beside
  `site`, so Mute and the menu can act on it. No registry entry is created.
- **b (recommended for now).** No: an unregistered site stays plain, as UXS-012 says, and Mute on
  its card offers only the aggregator (D4). Revisit when unregistered sites are a large share of
  news. Not measured here: what share of served news items have no registered publisher.

### D4. What does Mute act on for an aggregated article?

- **a (recommended).** The card offers Mute for the publisher (the site) and, when `via` is set, a
  second "Mute everything via Hacker News". The second mutes by source, not by publisher.
- **b.** Mute acts on `publisher` only, as today. Muting Hacker News then hides only the stories
  about unregistered sites, not the ones about registered sites it surfaced, which a listener who
  wants "no Hacker News" would not expect.
- **c.** Mute acts on both at once.

### D5. What does the News page's publisher menu list, and what does choosing Hacker News show?

- **a (recommended).** The menu lists publishers (as today) and aggregators as their own group
  ("Via"); choosing Hacker News shows every article it surfaced, whatever its publisher. Choosing a
  site shows its articles from every source, its own feed and via any aggregator.
- **b.** As today: choosing Hacker News shows only the articles whose `publisher` is Hacker News
  (the unregistered sites).

### D6. A publisher page and follows

Both are absent today, by UXS-012's rule.

- **a (recommended).** Out of scope for item 6. When publishers become followable, following a
  publisher follows its articles from every source, and following an aggregator is a separate
  follow. Recorded here so the data in D1 does not have to change later.
- **b.** Design the publisher page now.

### D7. Counts and trends

The Workbench Dashboard's "N items from M publishers" and its Publishers view: count an aggregated
article under the site, the aggregator, or both?

- **a (recommended).** Under its `publisher` (as today), with a separate "via aggregators: K items"
  line, so the numbers add up and no item is counted twice.
- **b.** Under both.

### D8. The KG's `PUBLISHED_BY` edge

It names the source's publisher (Hacker News) even where the card names the site.

- **a (recommended).** `PUBLISHED_BY` follows item 17's rule (the site when registered), and a
  new `SURFACED_BY` edge names the aggregator. This is a KG change in Common and a migration of the
  existing edges, so it would be its own corpus change, under the method.
- **b.** Leave the KG as is; the mismatch stays and is documented.

### D9. The same article from two sources

An article can arrive from its site's own feed and via Hacker News.

- **a.** One item, with `via` listing every aggregator that surfaced it. This needs a merge by
  canonical URL at ingest. Not checked here: whether ingest already dedupes by canonical URL across
  sources.
- **b (recommended for now).** Two items, as today; the surfaces dedupe by canonical URL at read
  time. Measure how often it happens before choosing a.

## What D1 to D5 would touch

Not built. For sizing only:

- **Public:** `news_items.served_item` (`via`), its tests and the news API's schema. The Workbench
  news rows (D2) and Publishers view (D7).
- **Player:** the article row and card (D2), Mute (D4), the News page menu and filter (D5),
  Suggested less storing a source-keyed mute (D4 a).
- **Registry:** aggregators must be marked as such, or found by having `sources:` but links to
  other domains. Prod's Hacker News entry (`org:hacker-news`) is prod data, applied on the
  operator's go after batch 2's deploy (#2773's Not covered).

## Decided and built

On `batch-3/public` (public's API and Workbench). The Player parts are player's, from the spec in
[Player spec](#player-spec).

- **D1 a: `via`.** `news_items.served_item` returns `via` (`{id, name}` or null). It is the item's
  source's publisher when that publisher did not write the article, in either of two cases:
  - item 17 named another publisher (a registered site's story via Hacker News);
  - the URL's host is on none of the source publisher's domains (an unregistered site's story,
    which item 17 names by the aggregator).

  The second case resolves a conflict between D1 a and D2 a as written above. D1 says "when it
  differs from `publisher`", and for an unregistered site the two are the same (Hacker News), so
  D1's wording alone gave null, while D2 shows "`<site>` · via Hacker News" for that case. A
  source publisher with no domains is `via` only in the first case, since a host says nothing
  about it. A site's own feed, the aggregator's own pages (a host on its domains) and a source
  with no registered publisher have no `via`. `publisher` is unchanged.
- **API.** `NewsItem.via` (`NewsVia`). `GET /api/corpus/news/items?via_id=` lists every item an
  aggregator surfaced, whatever its publisher (D5 a); `publisher_id` keeps item 17's rule.
- **D7 a.** `GET /api/corpus/news/summary` adds `via`, the count of shown items that came via an
  aggregator. `GET /api/corpus/news/publishers` adds `via`, the aggregators each with the items it
  surfaced. Every item is still counted once under its publisher, so the publisher counts add up.
- **D2 a in the Workbench.** `utils/newsOrigin.ts` names the origin for every news row: the search
  result row, the Digest's news band and a node's news section. It reads "`<publisher>` · via
  `<aggregator>`", or "`<site>` · via `<aggregator>`" for an unregistered site, whose name is then
  plain text (it is not the aggregator's page). The Dashboard line adds "K via aggregators"; the
  Publishers view adds a separate "Via aggregators" line.
- **D8 b: the KG mismatch, documented.** The KG's `Source` node keeps its `PUBLISHED_BY` edge to
  the source's publisher (`registry.for_source`). So for a Hacker News story about a registered
  site, the card says "`<site>` · via Hacker News" while the graph says Hacker News published it.
  A graph surface showing a news item's publisher shows the aggregator. `SURFACED_BY` (D8 a) is a
  later batch's corpus change in Common, under the method.
- **D9 b: measured first.** On the batch-3 walk clone (`podcast_b3_workbench`, 2026-12-10;
  scratchpad `item6_d9_dupes.py`): 1,179 served news items, 1,178 distinct URLs (host without
  `www.` plus path). One URL is served twice, both times from the same source; **0** URLs are
  served from two sources. So no read-time dedupe is added. This is the clone's count, not prod's;
  prod reported 2,590 items.

## Player spec

For player, built on the API above. Each line is one change on the Player's side.

1. **The article row and card (D2 a).** The publisher line reads "`<publisher.name>` · via
   `<via.name>`" when `via` is set. When `publisher.id == via.id` (an unregistered site), it reads
   "`<site>` · via `<via.name>`", and the name is not a link to a publisher. The square stays the
   publisher's: for an unregistered site, the aggregator's, as today.
2. **Mute (D4 a).** The card's Mute keeps acting on `publisher.id`. When `via` is set it adds a
   second action, "Mute everything via `<via.name>`". That one is stored as a source-keyed mute
   (`via.id`) in Suggested less, and it removes every item whose `via.id` matches, whatever its
   publisher. Unmute lists it apart from the publishers.
3. **The News page menu (D5 a).** The menu keeps its publishers and adds a "Via" group, listing
   the aggregators from `GET /api/corpus/news/publishers` → `via`. Choosing one filters with
   `via_id`. Choosing a site's publisher keeps filtering on `publisher_id`, which already includes
   the site's stories via any aggregator (item 17).
4. **Unregistered sites (D3 b).** No change: they stay plain, with no Mute and no menu entry.
5. **Follows (D6 a).** None; `via` is already the separate key a later aggregator follow needs.

## Not covered

- Prod's live registry: which aggregators exist beyond Hacker News, and whether every news source
  is listed under `sources:` (#2773 left this open).
- How many served news items come via an aggregator, and how many of those link to an unregistered
  site. Not counted: the walk clone's registry is not prod's.
- Whether ingest merges one article arriving from two sources (D9): not read. Only the served
  count above was measured.
- Common's side (KG, D8) and Ingestion's side (registry marking) were not read in detail.
- The Player: nothing built here; the spec above is for player.
- The player API's own news routes (`app_news_rail.py`) are in player's repo, not this one, and
  were not read: whether they pass `via` through is player's to check (spec item 1 needs it).
