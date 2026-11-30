# An episode's topics: one answer (2026-11-30)

Operator decision, 2026-11-30: converge now, in (b2). The bridge is not imported.

## The finding (fable advisor, read-only, drill DB podcast_test_drill0059c against the gate-0055 bridges)

- Bridge topic ids mapped through `entities.canonical_id` equal the item's `item_entities` topic
  canonical set on 3,586 of 3,586 items. Every bridge topic id exists in `entities`.
- The 2,818 "different ids" are the KG/GI slug split: KG writes `slugify_label`
  (`topic:co-living-arrangements`), GI writes `canonical_topic_slug` (`topic:arrangement-co-living`).
  2,817 resolve by `canonical_topic_slug(label)` on both sides, 1 only through `canonical_id`.
- All 21,557 fuzzy topic merges in the bridges are similarity 1.0 (identical labels, different slugs).
- The bridge (Common `stages/builders/bridge_builder.py`) takes every GI and KG node (no selection),
  keeps the GI id on a merge, names by the longer of the two labels (:49-58), and orders
  alphabetically by id (:266). Public adds cluster-first and the cap (`cil_digest_topics.py:174-189`).
- So the two do not answer different questions. They differ in id spelling, order, and the label
  on 385 of 35,738 topics.

## The rule

`intents.item_topic_pills(conn, item_ids, cap)`: `item_entities` topic rows (`mentions`,
`contributes_to`, `about`) deduplicated on `canonical_id`; label `shown_label`; order
`item_nodes.position`, `about` rows after by label; `in_topic_cluster` from `cluster_members` of the
published theme build through `canonical_id`; cluster-first; cap. The pill carries the canonical's
`natural_id` (the graph focuses `topic:<id>`, UXS-002:118-124). The library's `topic_cluster_only`
filter is an EXISTS predicate on the same join. Episode detail's partition and node-episodes use it.

## What changes for listeners (cap 5)

| Pills | Items |
| --- | ---: |
| identical | 6 |
| same labels, other order | 162 |
| partial overlap (order and cluster promotion) | 3,411 |
| disjoint top 5 (to inspect by hand) | 7 |

Items with at least one cluster pill, and passing "clustered episodes only": 2,191 today, about
3,276 through canonical resolution. Today's GI-style ids miss the theme index's KG-style members, so
about 1,080 clustered episodes show as unclustered.

## Before (b2) pushes

The 7 disjoint items by hand; 20 of the 385 label changes; 20 newly clustered items spot-checked.

## Not verified

`item_nodes.position` as strongest-first (one kg.json sample); the 5-item gap between the file
theme index and `cluster_members` (3,271 against 3,276); news items; Player's topic readers; the
pill-to-graph focus in a browser.
