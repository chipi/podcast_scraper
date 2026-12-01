---
id: 0063_podcasting_tags
class: full
status: open
issue: 2044
touches:
  - src/podcast_scraper/upgrade/migrations/m0063_podcasting_tags.py
  - src/podcast_scraper/upgrade/cli_handlers.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0063_podcasting_tags — the Podcasting 2.0 tags of the shows and episodes already stored

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class.

Why full: the rows gate measures any migration that writes a row as full (0055's record, "Why
full"). This one writes `sources` and `content_items` only, neither a content table, and moves no
gating number; the full path is followed anyway.

Number: 0056 to 0061 are Common's (`feat/corpus-records-0056-0059`), 0062 is a record there
(`0062_turns_for_every_served_episode.md`, database, 2026-11-30). 0063 was free on every remote
branch of public, Common, Player and Studio, code and records, and in the X3 checkouts
(2026-11-30). To be checked again before landing.

## 1. Intake

- RFC-136 (`docs/rfc/RFC-136-podcasting-2-0-tags.md`): capture every `podcast:` tag; §7 is this
  backfill. Step 1 is commit 4197d3582 on `feat/podcasting-2-0`: the parser block
  (`rss/podcast_ns.py`), `FeedMetadata`/`EpisodeMetadata.podcast_ns`, the row keys
  `sources.type_attrs.feed_podcast_ns`, `content_items.type_attrs.podcast_ns` and
  `content_items.source_attrs.type_attrs.feed_podcast_ns`, and the Workbench panel.
- RFC-135 (migrations on rows): `Rows`, receipts, dry run as the rolled-back apply, undo.
- 0055's record: the latest migration on rows, its options pattern (`--search-index`), its gate.
- m0021 (`backfill_feed_language`): the one earlier migration whose evidence is the feed read
  again (files era).
- The feed scan of 2026-11-30 (RFC-136 "What our feeds carry"): 79 of 80 feeds then.
- CLAUDE.md, prod corpus rule: fixes from stored evidence. The corpus kept no RSS, so the evidence
  is a copy of the feeds made once and stored (RFC-136 §7); the operator's go covers that.
- #2044 (open): "Ingest + use richer feed metadata: serial/episodic, podcast:person, funding,
  explicit, keywords, guid". 0063 stores the `podcast:` half of it for stored episodes (person,
  funding, guid among the rest); its product wiring (person links, serial order) is not in 0063.
- #2325 (closed): licence capture at feed ingestion. Its `licence` keys are kept as they are; 0063
  adds `podcast:license` inside the new block only and changes no `licence` key.
- MISSED, corrected at step 5: the first draft of this list said "no issue exists"; the step-5
  read found #2044 and #2325 (`gh issue list -S podcasting`).

## 2. Outcome and baseline

Outcome: shows and episodes that carry their Podcasting 2.0 tags in rows, so the Workbench and
Studio panel shows them and later features read them. No scoreboard number targets it;
`gating_moves` must be `{}`.

Snapshot: `snapshot-prod-20261129` (created 2026-11-29T14:34:25Z, backup run 46273254231, producer
a73c04fed), extract on X3 `/work/closelistening/snapshots/gate-0055/extract`.

Baseline on that snapshot: no row and no metadata file holds `podcast_ns` or `feed_podcast_ns`
(the code that writes them is step 1, not on prod). Population, from the extract's metadata
files (read with a stdlib glob of `corpus/**/*.metadata.json`, 5,259 files; `find` counts 5,297,
the 38 in hidden directories not read):

| | count | join key |
| --- | ---: | --- |
| metadata files read | 5,259 | path |
| of them not `podcast_episode` | 1,109 | `content_type` |
| podcast items, distinct `(feed_id, external_item_id)` | 3,612 | `external_item_id` = stripped guid, else `episode_id` (`corpus_keys.external_item_id`) |
| podcast sources (`feed_id`) | 80 | `feed.feed_id` |

Evidence copy for the prediction: every one of the 80 feeds, fetched 2026-11-30 into
`feedsnap-20261130` (80 of 80 fetched, sha256 per file in its manifest).

## 3. Diagnosis by loss

Not a defect: the tags were never stored. Ranked by episodes reached on this snapshot:

1. Classic iTunes fields only (`itunes:episodeType`, `itunes:season`), 2,560 episodes.
2. Episodes with at least one `podcast:` element, 795: transcript 530, season 176, alternate
   enclosure 174, episode 248, person 52, chapters 47, location 21, txt 20, images 15, image 13,
   contentLink 2, soundbite 1.
3. Channel blocks, 45 shows: locked 19, guid 10, medium 5, funding 4, license 3, person 3, txt 3,
   updateFrequency 3, podping 2, trailer 1, value 1.

## 4. Prediction

Dated: 2026-11-30, on snapshot-prod-20261129 with the feed copy `feedsnap-20261130`. Computed with
the branch's parser (`rss.podcast_ns`) and the migration's match rule.

Match rule, changed from RFC-136 §7 (guid, else enclosure URL): guid, else `generate_episode_id`
over the item. Reason: `external_item_id` is the stripped guid, else `episode_id`, and ingest
makes `episode_id` with `generate_episode_id` for an item without a guid, so that is the key the
row holds; an enclosure URL is not stored in the row. On this snapshot: matched by guid 3,574,
by the fallback 0 (every one of the feed items has a guid).

| Row | Predicted |
| --- | ---: |
| `sources` rows written (`feed_podcast_ns`) | 45 |
| `content_items` rows written | 3,507 |
| of them with `type_attrs.podcast_ns` | 3,355 (795 with `podcast:` elements, 2,560 with iTunes fields only) |
| of them with `source_attrs.type_attrs.feed_podcast_ns` | 2,146 (every item of the 45 shows) |
| items matched to a feed item | 3,574 of 3,612 (guid 3,574, fallback 0) |
| matched items left unwritten (no item block, show has no channel block) | 105 |
| feed items whose guid repeats within its feed | 0 |
| corpus items matching more than one feed item | 0 |
| items the feed no longer lists | 38 (BizNews Radio 36, Round Table China 1, In Our Time 1); all 38 get the show's `feed_podcast_ns` in `source_attrs` (their 3 shows have channel blocks), none gets an item block |
| feed items not in the corpus (ignored) | 26,746 |
| sources not in the copy, not fetched, unparseable | 0, 0, 0 |
| tables written | `sources`, `content_items` only; 0 rows of any other table, 0 search-index rows |
| non-podcast rows written | 0 |
| `content_items` rows of the 80 sources on the snapshot | 3,612 predicted (one row per distinct `(feed_id, external_item_id)`; 0055 measured 3,610 served on this snapshot, so 2 not served); the gate's count of the restored rows is the measure, and any difference is restated here before the apply |
| rows differing in `served`, `natural_id`, `slug`, `external_item_id` | 0 |
| keys changed per row | only `feed_podcast_ns` / `podcast_ns`; every other key equal (verify) |
| gating numbers (S1, S1n, S1c, S2, S3, S6, S7-wrong, S12, A1) | each equal before and after (difference 0), over the whole served corpus: 0063 writes no GI, KG, transcript or content table, which is all they read. No row scoreboard is registered (0055's gate: "gated on the plan only"), so their values are the gate's to report; the prediction is the difference, 0 each |
| gating_moves | `{}` |
| second apply | 0 rows |
| undo | restores every row written; 0 refused |

`content_items` rows written = items with an item block, plus items of a show with a channel block
and no item block: 3,355 + 152 = 3,507 (counted, not inferred; a first draft inferred 47 and was
wrong). The gate's `rows_changed_by_table` is held to it; a difference is reported with its cause.

Population reached: 45 of 80 shows; 3,355 of 3,612 episodes. Not reached: 35 shows declare no
channel tag; 257 episodes (38 not in the feed, 219 matched with no tag at all).

What must not move: every other `type_attrs` / `source_attrs` key; every other table; ids
(`natural_id`, `slug`, `external_item_id`); `served`.

The keys 0063 writes, and no others (`m0063_podcasting_tags.py`, `FEED_KEY` and `ITEM_KEY`
through `_with`): `sources.type_attrs.feed_podcast_ns`, `content_items.type_attrs.podcast_ns` and
`content_items.source_attrs.type_attrs.feed_podcast_ns`. `description`, `summary_short` and
`summary_bullets`, which 0055's documents read from `content_items.type_attrs`
(`rows_source.py` 216-256), are not among them, so 0063 changes no document 0055 seeds (0055's
R3 acceptance, row 6, 2026-12-01).

Order on prod (database, 2026-12-01): the file chain, the import, 0055, then 0063. 0063 is a
migration on rows at `to_version` 2.8.13 (2.8.12 is left for Common's 0062); it reads the
imported `sources` and `content_items` rows and depends on none of 0054 to 0062's file writes.
Its gate copy has 0055 applied, so its outcome's `applied_before` is
`["0055_seed_embeddings_from_lance"]`.

The feeds change daily, so before the apply on prod the copy is made again and this prediction is
restated on it (method D15), never explained after.

## 5. Acceptance

Prediction read 2026-11-30 by a fresh reviewer agent (sonnet), launched with 5 minutes and about
40k tokens; it used 29 s and 35k tokens. Its output, verbatim in substance:

- Incomplete. Rows lacked: (1) D9, #2044 and #2325 missing from §1; (2) match rule differs from
  RFC §7, state why and predict the fallback count; (3) gating numbers named with before/after;
  (4) row counts from files, not rows; non-podcast rows written 0; (5) whether the 38 unlisted get
  the show block, and the matched items left unwritten; (6) must-not-move with counts; (7) guid
  duplicates and multi-matches.
- Each was added to sections 1 and 4 above; none removed. (Its "67 left unwritten" was its own
  subtraction; the count is 105: 3,574 matched − 3,469 matched and written.)

Spot checks for step 8:

- One item with `podcast:transcript`: `podcast_ns` absent before; after, the transcript URL equals
  the feed copy's.
- One item of a channel-only case (152): after, only `source_attrs.type_attrs.feed_podcast_ns`, no
  item `podcast_ns`.
- One of the 38 unlisted BizNews items: the row is byte-equal before and after. (Builder's note,
  not a change to the check: this is predicted to fail, because the design gives the 38 the show's
  `feed_podcast_ns` in `source_attrs`, row "items the feed no longer lists"; the step-8 reader
  decides which holds. Its item `type_attrs` is predicted byte-equal.)
- One written row: the key sets of `type_attrs` differ by exactly `podcast_ns`.
- One of the 35 no-tag shows: `sources.type_attrs` has no `feed_podcast_ns`.

## 6. Build

Scenario tests first (`tests/integration/upgrade/test_m0063_podcasting_tags.py`), red before the
module existed (collection error), then green, 6 passed on the test Postgres. One per path:

- channel block, matched item with a block, matched item with none, unlisted item, feed item not
  in the corpus: rows hold the blocks, every other key, `served`, `slug` and `natural_id` equal,
  verify ok;
- a show with no channel tag and an item with no tag: rows byte-equal;
- an item without a guid matched by `generate_episode_id`;
- dry run writes nothing; a second run is refused "applied already"; undo restores every row;
  the apply after the undo writes the same rows;
- refusals: no `--feed-snapshot`, a file changed since its manifest, a snapshot of another corpus.

Code: `src/podcast_scraper/upgrade/migrations/m0063_podcasting_tags.py` (`snapshot_feeds`,
`PodcastingTagsMigration`).

Registered 2026-12-01 at `to_version` 2.8.13 (`upgrade/registry.py`), with its CLI:
`upgrade feed-snapshot --out DIR [--timeout N]` makes the copy, and `upgrade run --database
--feed-snapshot DIR` runs it (`upgrade/cli_handlers.py`). Those two files are 0055's while its
record is open. The operator allowed the edit ("Allow now" to database; "I approve registration
of 063" in the Player session), and it went in under 0055's revision R3 (prediction and
acceptance dated 2026-12-01T08:40 and 08:42, database's). The change gate's
`--feed-snapshot` passes the copy to the gate (`scripts/measure/corpus_change_gate.py`, under
r135's light record).

## 7. Measure

_TODO_

## 8. Verdict

_TODO_

## 9. Operator review

_TODO_

## 10. Before apply

_TODO_

## 11. After apply

_TODO_
