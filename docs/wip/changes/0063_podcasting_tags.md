---
id: 0063_podcasting_tags
class: full
status: landed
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
| sources not in the copy, not fetched, unparsable | 0, 0, 0 |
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

~~The feeds change daily, so before the apply on prod the copy is made again and this prediction is
restated on it (method D15), never explained after.~~ Withdrawn 2026-12-01: prod applies with the
gate's frozen copy, so this prediction holds for prod's feed bytes as measured; the plan diff
against prod's rows is section 10's.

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

**The gate** (2026-12-01T09:26:41Z, on the X3; `scripts/measure/corpus_change_gate.py
--migration 0063_podcasting_tags --database-url …/podcast_test_gate0063 --feed-snapshot
…/gate-0063/feedsnap-20261130-m0063 --snapshot snapshot-prod-20261129`; EXIT 0). Code: public
c918c6b47, `dirty` false, `code_digest` 6fa115650219, run from a clean clone of that commit
(`/work/closelistening/wt-p20-gate0063`, Common d3bdb3615) with nothing installed: database's
venv interpreter, `PYTHONPATH` on the clone, `podcast_scraper.__file__` and the Common package's
`__file__` both in the clone. The copy (`podcast_test_gate0063`, made by
database): snapshot-prod-20261129 imported with release 3e35e3c after file migration 0054, then
0055 applied (2.8.5, 725,093 embeddings). The first report's sha256 was c38613295c76.

**Re-measured after the rebase onto the release tip b462dc848** (#2728 changed
`db/importers/corpus_items.py` and `corpus_groupings.py`, which are in 0063's import closure, so
the code digest moved from 6fa115650219 to 6aa4fead251d and the first report went stale). Same
copy, feed copy and command, on ddea8cecc (`dirty` false), 2026-12-01T09:47:14Z, EXIT 0. Against
the first report only `code`, `code_digest` and `measured_at` differ; the plan is equal entry for
entry (`plan_sha256` 8a945fe0b99d), and so is every count below. The shipped
`0063_podcasting_tags.gate.json` beside this record is this report (sha256 a4c9300897dd; the URL
password-masked). The apply, undo and measurement runs below ran on c918c6b47's code; between it
and ddea8cecc the code differs by #2728's two importer modules only, which 0063 does not call
(it reads rows already imported).

| Row | Predicted | Measured |
| --- | ---: | ---: |
| `sources` rows written | 45 | 45 |
| `content_items` rows written | 3,507 | 3,507 |
| items with `type_attrs.podcast_ns` | 3,355 | 3,355 (`items_with_tags`) |
| items matched to a feed item | 3,574 of 3,612 | 3,574 of 3,612 |
| items the feed no longer lists | 38 | 38 |
| feed items not in the corpus | 26,746 | 26,746 |
| sources not in the copy, not fetched, unparsable | 0, 0, 0 | 0, 0, 0 |
| podcast items on the copy | 3,612 | 3,612 |
| tables written | `sources`, `content_items` | the same (`rows_changed_by_table`) |
| gating_moves | `{}` | `{}` (no row scoreboard registered: gated on the plan only) |
| `applied_before` | `["0055_seed_embeddings_from_lance"]` | the same |
| verify | every touched row holds its block, other keys unchanged | ok: "45 source(s) and 3507 item(s) hold their blocks, other keys unchanged" |

Plan: 3,552 entries, one per written row, each with the sha256 of every row read and of the rows
written; `plan_sha256` 8a945fe0b99d.

**Two refusals before it, both from the feed copy's manifest, nothing written.** `feedsnap-20261130`
was made by hand on 2026-11-30 for the prediction, before `snapshot_feeds` existed. (1) "is not
this migration's snapshot": its manifest had no `{"migration", "sources"}` wrapper. (2) "the
snapshot names none of the 80 podcast sources": it was keyed by `feed_id` (`sha256:<hex>`), the rows
by `natural_id` (`podcast:sha256<hex>`). The gate's copy is `feedsnap-20261130-m0063`: hardlinks of
the same 80 feed files (sha256 80 of 80 against the manifest), the manifest wrapped and re-keyed,
each entry's `url` equal to its source row's `feed_rss_url` (80 of 80, none missing on either side;
read only). The original copy is unchanged (manifest sha256 4da938863027). The prediction was
computed on the same 80 files. A copy made by `upgrade feed-snapshot` has the right shape; this
one was the only hand-made one.

**Derived-surface census.** 0063 writes `sources.type_attrs.feed_podcast_ns`,
`content_items.type_attrs.podcast_ns` and `content_items.source_attrs.type_attrs.feed_podcast_ns`.
Their readers on rows (every `podcast_ns` / `feed_podcast_ns` in public `src`, 11 files, and 0 in
Common `src`): `server/catalog_rows.py` 117-123 only (the catalog row's feed block, tag names,
alternates and `has_video`); the corpus feeds route reads them through that catalog. The catalog
cache is keyed on `corpus_revision` (`server/catalog_cache.py` 51-57), which the apply and the
undo bump (`upgrade/rows.py` 722, 975), so the catalog re-reads with no step. No search-index row,
view or file reads them: nothing to refresh. The other readers (`corpus_catalog.py`, the parser,
ingest) read metadata files, not rows.

**The apply, the second apply and the undo** (database's go, 2026-12-01; on `podcast_test_gate0063`
after the gate, the same clone and interpreter, as `migrator`, through `rows.run_migration` and
`undo_migration`; script `gate-0063/undo0063.py`, 0055's with a sha256 over every podcast
`sources` row and every `content_items` row of a podcast source: ids, slug, served,
`type_attrs`, `source_attrs`; EXIT 0):

- Before: podcast items 3,612, with `podcast_ns` 0; sources with `feed_podcast_ns` 0; receipts
  725,093 (0055's run 3); ledger `[]`; pending True; digest 85a8678cafa1.
- Apply (run 7): receipts 3,552; the same counts and verify as the gate. After: items with
  `podcast_ns` 3,355, sources with `feed_podcast_ns` 45, ledger `[('applied', 7)]`, pending False.
- Second apply: `RowsRefused: 0063_podcasting_tags is applied already`; nothing written (digest
  unchanged). As 0055 found, the rows runner refuses an applied migration outright, so the
  predicted "second apply: 0 rows" is met as a refusal.
- Undo (run 9): restored 3,552, kept 0. After: `podcast_ns` 0, `feed_podcast_ns` 0, ledger
  `[('undone', 9)]`, pending True; digest 85a8678cafa1, **equal to before**. Receipts kept (run 7's
  3,552).
- The copy is left as found: 0055 applied, 0063 undone.

Not measured: the gating numbers' values (no row scoreboard is registered; 0063 writes no table
they read, so the prediction is their difference, 0); the run time on prod's database; the plan
on prod's rows (section 10).

**The rows the gate report has no key for, and section 5's spot checks** (asked by the first
step-8 read, INCOMPLETE; a second committed apply and undo on the same copy, database's go;
`gate-0063/measure0063.py`, which reads every `sources` and `content_items` row before the apply,
after it and after the undo; runs 10 and 11; EXIT 0):

| Row | Predicted | Measured |
| --- | ---: | ---: |
| items with `source_attrs.type_attrs.feed_podcast_ns` | 2,146 | 2,146 |
| matched items left unwritten | 105 | 105 |
| matched by guid / by the fallback | 3,574 / 0 | 3,574 / 0 |
| items written with no item block (of them unlisted) | 152 (38) | 152 (38) |
| feed items whose key repeats within its feed | 0 | 0 |
| corpus items matching more than one feed item | 0 | 0 (follows from the line above: one key per feed item) |
| non-podcast rows written | 0 | 0 |
| written rows differing in `served`, `natural_id`, `slug`, `external_item_id` | 0 | 0 |
| written rows with any other key changed | 0 | 0 (`type_attrs` without `podcast_ns`, `source_attrs` without its `feed_podcast_ns`, `sources.type_attrs` without `feed_podcast_ns`) |
| shows with no channel tag | 35 | 35 |

Spot checks (section 5):

1. An item with `podcast:transcript` (item 48): no `podcast_ns` before; after, the transcript URL
   equals the feed copy's. Holds.
2. A channel-only item (item 1, matched): after, no item `podcast_ns`, and
   `source_attrs.type_attrs.feed_podcast_ns` present. Holds.
3. An unlisted BizNews item (item 3190, one of 36): as written ("the row is byte-equal") it does
   not hold, as the builder's note in section 5 predicted, because the design gives the 38 unlisted
   the show's block. Restated, as the step-8 reader asked: its `type_attrs` are byte-equal, and
   `source_attrs.type_attrs` gains exactly `feed_podcast_ns`, the rest of `source_attrs` equal.
   The restated check holds.
4. A written row (item 38): the key sets of `type_attrs` differ by exactly `podcast_ns`. Holds.
5. A no-tag show (source 2, one of 35): no `feed_podcast_ns`; the row byte-equal. Holds.

The undo (run 11) restored 3,552, kept 0, and every `sources` and `content_items` row of the copy,
not only the podcast ones, equals its before-state (sha256 bc7d2f389fba). The copy is left as
found: 0055 applied, 0063 undone.

**The scripts and their output** are in `0063_podcasting_tags.runs/` beside this record (step-8
condition 1): `undo0063.py` and `undo-run.log` (runs 7 to 9), `measure0063.py` and
`measure-run.log` (runs 10 and 11), `rekey_manifest.py` (the manifest re-key), and the gate logs
(`gate-run-1-refused.log`, `gate-run-2-refused.log`, `gate-run.log` for c918c6b47,
`gate-run-ddea.log` for ddea8cecc). The scripts are the ones run, reformatted for the repo's lint
(black, two long lines split; for mypy one type annotation and three `None` asserts, each of
which held in the run: 0 unparsable feeds, every item keyed, the transcript item's element
present) and with `rekey_manifest.py` reading the copy's URL from
`GATE_COPY_URL` in place of the literal it held; no other change.

**`make ci-fast` on the builder's machine** (MBP, 0f8781c50; log
`ci-fast-0f8781c5.log` in the builder's scratchpad): `10 failed, 12002 passed, 48 skipped`,
`MAKE_EXIT=2`. Each failure, against the release tip d292d0e0a in a worktree with the same
interpreter and test database:

- `test_every_registered_migration_under_the_regime_is_allowed_to_land`: expected, the outcome is
  not built yet (step 8).
- `test_no_tracked_file_names_a_private_package`: **this record's**, a private package named in
  section 7; fixed in c5220d5c7 (the test passes there, 5 passed).
- `test_app_code_holds_no_session_state`: it scans `apps/player`, which in this checkout is the
  Player's own nested repository (not tracked by public, absent in CI and in the tip worktree,
  where it passes).
- 7 fail on the tip the same way: `test_display_seam` (1), `test_extensible_provider` (2),
  `test_read_hooks` (2), `test_public_migrations_keep_their_outcomes_in_public`,
  `test_native_keeps_the_socket_path_short` (`7 failed, 11 passed` on d292d0e0a). The machine has
  Common installed as an extension, which the "without an owner" tests assume absent, and macOS's
  long temporary path.

**`make ci-fast` on the X3** (eae117d53, a clean clone with no nested Common, as CI has it;
`PYTHON` the public venv's interpreter, read-only, with `PYTHONPATH` on the clone; a test database
of its own, `podcast-scraper-test-db-wt-p20-ci0063`; log `gate-0063/ci-fast-eae117d5-3.log`):
`1 failed, 11973 passed, 88 skipped`, `MAKE_EXIT=2`. The one failure is
`test_every_registered_migration_under_the_regime_is_allowed_to_land`, with three reasons:
0055's outcome stale on the new digest (database's re-gate on the final head), and 0063's step 8
not done and without its verdict line. So the builder's machine's 8 other failures were that
machine. Two earlier X3 runs on the same commit stopped first: `codespell` not on `PATH`, then
no test database (838 setup errors asking for `PODCAST_TEST_DATABASE_URL`); neither reached a
test of this change.

**Builder: GO.** Deciding numbers: every count the prediction states holds on the gate, with no
difference to explain (45 and 3,507 rows; 3,574 matched; 38 unlisted; 0 refusals of a source);
verify ok; `applied_before` as R3 requires; the undo restores all 3,552 rows to a digest equal to
before, and the second apply writes nothing. Not deciding but open: the two manifest refusals
(recorded above), and the prod plan diff (section 10).

## 8. Verdict

Review budget: minutes 5, tokens 40000.

**First read** (2026-12-01, a fresh agent: general-purpose, Sonnet; not the builder, not the step-5
reader; inputs as file paths: the record at ad2b908d4, the gate report, the method's §4a, the
builder's-machine ci-fast log; it ran nothing and queried no database). The harness measured 42 s
and 85,479 tokens: over the token budget by 45,479, under the minutes. **VERDICT: INCOMPLETE**, for
three gaps: (a) section 5's five spot checks had no result; (b) predicted rows the gate report
has no key for were unmeasured (2,146; 105; the guid/fallback split; repeats; multi-matches;
non-podcast rows; ids; other keys); (c) no ci-fast on the committed tree failing only on the
landing refusal. Its open calls: the BizNews check as written fails by design and must be restated
before it is read; `snapshot_feeds`' own output never ran through the migration on real feeds.
Answered in section 7: (a) and (b) by `measure0063.py` (runs 10 and 11), (c) by the X3
ci-fast on eae117d53; the BizNews check restated as the reader asked.

**Second read** (2026-12-01, another fresh agent of the same kind, not the first reader; inputs:
the record at 30c5a8922, the gate report, the method's §4a, the X3 ci-fast log; it ran
nothing and queried no database). The harness measured 50 s and 91,584 tokens: over the token
budget by 51,584, under the minutes. Its block, verbatim:

```text
REVIEW 0063_podcasting_tags  2026-12-01  commit 30c5a8922  reviewer sonnet (fresh)  minutes 4
INPUTS READ: docs/wip/changes/0063_podcasting_tags.md (all, sections 1-11); docs/wip/changes/0063_podcasting_tags.gate.json (top-level keys, plan entries 1-2 of 3,552) in the public checkout; docs/guides/CORPUS_CHANGE_METHOD.md 259-325 (4a, step-8 shape); ci-fast-eae117d5-3.log (FAILED line, pytest summary, tail); git diff --stat ddea8cecc..HEAD (record + gate.json only: 25 lines in the .md, 6 in .json, as the task says) and eae117d53..HEAD (record only).
PREDICTION vs GATE: 20 rows, 20 equal, 0 differ. From gate.json: sources written 45 (rows_changed_by_table sources 45), content_items 3,507, items_with_tags 3,355, matched 3,574 of 3,612, not in feed 38, feed items not in corpus 26,746, not-in-snapshot / not-fetched / unparsable 0/0/0, podcast items 3,612, applied_before ["0055_seed_embeddings_from_lance"], gating_moves {}, verify ok, rows_changed 3,552 (45 + 3,507). From the record's measure table (a script, not gate.json): 2,146 items with the show's block, 105 matched-unwritten, guid/fallback 3,574/0, 152 written with no item block (of them 38 unlisted), repeats 0, multi-matches 0, non-podcast rows written 0, ids/served/slug unchanged 0, other keys changed 0, 35 shows with no channel tag. Gap (a) is answered: section 7 now holds five spot-check results. Gap (b) is answered: every row has a measured value. Cause check: 152 = 3,507 - 3,355, and 105 = 3,574 - (3,507 - 38) = 3,574 - 3,469, both consistent with the record's own arithmetic.
REQUIRED ITEMS: segment per verdict n/a (migration on rows, no voices); refusals 2 listed (manifest wrapper, then the key by feed_id vs natural_id) plus the 3 scenario-test refusals; code clean ddea8cecc (gate.json code.dirty false, code_digest 6aa4fead251d; HEAD differs from it by the record and gate.json only); undo recorded (run 9 and run 11: restored 3,552, kept 0, digest 85a8678cafa1 equal to before; run 11 also bc7d2f389fba over every row of both tables); second apply recorded (RowsRefused "applied already", digest unchanged, read as the refusal form of "0 rows"); census vs gate suffixes equal (readers: catalog_rows.py only; rows_changed_by_table is sources + content_items only; the catalog cache is keyed on corpus_revision, bumped by apply and undo; nothing to refresh); not-covered present (gating numbers' values, run time on prod, prod plan), but short next to the covered part; ci-fast log attached (eae117d53, 1 failed, 11973 passed, 88 skipped, MAKE_EXIT=2). The one failure is test_every_registered_migration_under_the_regime_is_allowed_to_land, the expected refusal; gap (c) is answered. I did not see the log's text of the three reasons (the log's failure detail sits outside the FAILED line and tail I read), so "0055 stale plus step 8 plus no verdict line" is the record's statement, not mine.
AFTER-STATE READ: 0 changed voices (rows migration, no served text); spot checks 5 of 5 pass as recorded (transcript URL equals the feed copy's; channel-only item gets only the show block; no-tag show untouched; one written row differs by exactly podcast_ns; BizNews restated). Judged the BizNews restatement: accepted. The original "byte-equal row" check was disclosed in section 5 as predicted to fail, and the design (row "items the feed no longer lists": 38 get the show's block) is in the dated prediction, so this is a stated design effect, not a reworded pass. The restated check is checkable: type_attrs byte-equal, source_attrs.type_attrs gains exactly feed_podcast_ns. I read these results from the record only. The scripts (gate-0063/measure0063.py, undo0063.py) sit on X3, are not in the repo, and I did not run them.
OPEN CALLS: (1) Manifest refusals and re-keyed copy: accepted. Both refusals wrote nothing, the 80 files are the same bytes (sha256 80 of 80, urls equal source rows 80 of 80), the original is unchanged, and prod uses the re-keyed copy, so the shape that matters is the one the gate ran. Not covered: `upgrade feed-snapshot` has never produced a copy that the migration then ran on, only the 6 scenario tests exercise that shape. (2) Re-measure after the rebase: accepted. code_digest moved 6fa115650219 to 6aa4fead251d (the importer modules from #2728), plan_sha256 8a945fe0b99d is stated equal, and gate.json shows only code, code_digest and measured_at differ in the diff I read. The apply, undo and measure runs ran on c918c6b47, not ddea8cecc. The record says the two importer modules are the only code difference and 0063 does not call them; I did not verify "does not call" beyond the record's census. (3) Frozen feed copy for prod (section 10): accepted. The three plan-diff kinds are checkable per item through the plan entries' per-row input sha256, and a stop rule exists (an item the gate matched that prod does not match, or a different written-row count for equal inputs). Kind 2 is broad (any changed type_attrs/source_attrs key, including the Common file migrations 0056-0062) and will explain a lot, so each entry still has to name its item. Section 4's line about making the copy again and restating the prediction is withdrawn only in section 10; section 4 still reads as live. (4) ci-fast result: accepted. It is the landing refusal only, on a clean clone without nested Common. The 0055 stale outcome is another record's and is re-gated by its owner.
DOUBTED NUMBER: none. One unmeasured by me: "0063 does not call #2728's modules" (open call 2), checkable by one grep of m0063_podcasting_tags.py imports.
VERDICT: GO WITH CONDITIONS  Every prediction row holds on the gate and on the measure runs, the three gaps are closed, and the only open items are the two below and the expected landing refusal.
```

One word differs from the reader's text: "unparsable", which the reader spelled with an "e"
before "-able" (the gate report's key name), changed as the docs' spelling check requires; and
the checkout's absolute path, written "the public checkout" for the identifier deny-list. Nothing
else.

Its conditions, each answered:

1. Section 4's feed-copy line marked withdrawn, pointing to section 10; the measurement scripts and
   their output in the repo: **done** (section 4; section 7, `0063_podcasting_tags.runs/`).
2. This block written here, and the landing test not called green before 0055's owner re-gates:
   **done** (this section); **open, database's** for the landing test.

Its unmeasured item, checked by the builder: `m0063_podcasting_tags.py` imports neither
`db/importers/corpus_items.py` nor `corpus_groupings.py` (its imports: `rss.parser`,
`workflow.metadata_generation`, `config`, `rss.downloader`, `db.schema`, `rss.podcast_ns`,
`upgrade.rows`); it reaches them only through the package's import closure, which is why the
digest moved.

Not covered (both reads): `upgrade feed-snapshot` has not made a copy the migration then ran on
real feeds; only the scenario tests run that shape.

Verdict: GO WITH CONDITIONS

- **Condition 2:** the landing test green only after 0055's owner re-gates on the final head.

**Outcome (2026-12-07, the CUT-EN1b re-measure, public #2750 at bf34633ea):** `scripts/measure/build_outcome.py --migration 0063_podcasting_tags` on the gate report measured at bf34633ea (clean tree, 20:08:38Z; code digest 1a4f5b59f2414d98 (`1a4f5b59f2414d98977f886fe3becf5ab4d9a530d8a1b0c83d4109f305f31910`); public main df6d1b23e + #2750 (CUT-EN1b: a run builds each item's GI and KG once, for both fingerprints; executor.py, staleness.py, corpus_delta.py), which change the closure, not the migration; run with Common fa38f79's src; report sha256 a6d8a41ea26c436d7e04edf9b6fcd180eeb92e4197987cb098b89ffd92337f48, run by the database session on podcast_test_b1_g63, a TEMPLATE clone of podcast_test_rm_g63 (the untouched state of the c17649960 gate: podcast_test_rehearsal_rm after 0055's apply through outcome f430adb4, whose plan equals this re-measure's 0055 plan), rolled back). Against the c17649960 report 4 of 32 keys differ: clone, code.sha, code_digest, measured_at; rows_changed 3,552, class full, gating_moves {}. `upgrade/outcomes/0063_podcasting_tags.json`, outcome ac554ea8d05b05cc902a9270d8b2e86b2807dd96be6a50104cc084417f3e1cc5. It replaces outcome 857462e6 (2026-12-07, 0e9116a6f).

**Outcome, superseded (2026-12-07, the CUT-EN1 and CUT-W2 re-measure, public main at 0e9116a6f):** `scripts/measure/build_outcome.py --migration 0063_podcasting_tags` on the gate report measured at c17649960 (clean tree, 16:45:05Z; code digest f058c99f9eb26e87 (`f058c99f9eb26e87cdfa224ef8566ffbbcb3705f40f791cc8355369f38e92723`), the same as 0e9116a6f's: c17649960 adds only 0055's outcome, which is in no closure; public main 58ebc97fd + #2747 + #2748; run with Common fa38f79's src; report sha256 e19e98d490233ecf7da2e5c78efab2b0fcf1570a3168518015a652bb03d0b1a3, run by the database session on podcast_test_rm_g63, a TEMPLATE clone of podcast_test_rehearsal_rm after 0055's apply through its outcome hook (outcome f430adb4, 700,024 embeddings), rolled back), with the frozen feed copy feedsnap-20261130-m0063. Against the 12-06 report 4 of 32 keys differ: clone, code.sha, code_digest, measured_at. The plan is unchanged. `upgrade/outcomes/0063_podcasting_tags.json`, outcome 857462e6d2a27333fec8d3f0e61f3f6aaa3200c5622c80428c1b489fe409c25e. It replaces outcome d6f65b4a (2026-12-06).

**Outcome, superseded (2026-12-06, the final train, release/train-t at 0ebd863f7):** `scripts/measure/build_outcome.py --migration 0063_podcasting_tags` on the gate report measured at 0ebd863f7 (clean tree, 19:58:48Z; code digest d4fd3288e62da6f6 (`d4fd3288e62da6f651c8ac8f2afd403e113b067f709f1ddb0feaf271d242020a`), the same as e22a63958's: 0ebd863f7 adds only 0055's outcome, which is in no closure; public main 8f59e8351 + #2739 + #2738; run with Common train C fdbf934; report sha256 7973b33b8c485b9af0336d845f58d3c528b28958e3e234b2b8fc9c19139ee80a, run by the database session on podcast_test_fin_g63, a TEMPLATE clone of podcast_test_rehearsal_final after 0055's apply through its outcome hook (outcome 59e19253, 700,024 embeddings), rolled back), with the frozen feed copy feedsnap-20261130-m0063. Against the 12-04 report 4 of 32 keys differ: clone, code.sha, code_digest, measured_at. The plan is unchanged. `upgrade/outcomes/0063_podcasting_tags.json`, outcome d6f65b4ac734ea7cd53bcc5d2c7bbf4c2e05d6c679d0c20a3e3fa088da99506f. It replaces outcome b1da203c (2026-12-04).

**Outcome, superseded (2026-12-04, the E06 ceremony, feat/corpus-database-release at 72c66508f):**
`scripts/measure/build_outcome.py --migration 0063_podcasting_tags` on the gate report measured at
72c66508f (clean tree, 11:03:04Z; code digest 509dcea354874... (`509dcea3548742deb906e233ee22f8aded93a4296588fca91d09ffd8fd22779d`);
f3eaf57ff, the frozen code of rehearsal loop 3, plus 0055's outcome commit; run with Common 68f7d10;
report sha256 2dc62154bbe8c4d4a2c874f0e47b9582571a1397d7d771a1230948f86005e7b4, run by the database
session on podcast_test_cer_g63, a TEMPLATE clone of podcast_test_rehearsal_cer after 0055 applied
with outcome 8935ceaa, rolled back). The gate base is new: the cut-over's own sequence on
snapshot-prod-20261129 at this code, 0054 and 0056 included (see 0055's record, 2026-12-04). Against
the a9bc8d3b4 report code.sha, code_digest, measured_at and the plan differ: plan_sha256
62719fecf044 → 9ea9dfb091643c664ca14e0e2cdc3d23e3626af4921ec3bc75aa383782d289fa. Per entry,
database 2026-12-04: 3,552 entries on both sides, the same metas; 3,507 differ in inputs_sha256
alone (counts and written_sha256 equal), 45 in nothing. Rehearsal loop 1 met the same inputs-only
difference on its older base (the items' type_attrs.speakers from the import); the database session
accepts the new plan on that cause, since prod's import computes these inputs. rows changed 3,552 (45
sources, 3,507 items), `gating_moves` {}, `applied_before` [0055_seed_embeddings_from_lance],
computed_class full, verify ok: `upgrade/outcomes/0063_podcasting_tags.json`, outcome
d0b2628a8ed47e1883fbf7880e2e76130e15a5c18b8cb3748ac3b8285c7e62cd. It replaces outcome b1da203c
(a9bc8d3b4) below, made stale by the loop's commits and the new base.

**Outcome, superseded (2026-12-03, the L3 review fixes, feat/corpus-database-release at a9bc8d3b4):**
`scripts/measure/build_outcome.py --migration 0063_podcasting_tags` on the gate report measured at
a9bc8d3b4 (clean tree, 15:30:04Z; code digest 64f97485f2f727ab; the 18 review commits
dcbee94b3..a9bc8d3b4 in the import closure; run with Common d144f47, the release head; report sha256
0fd7917728760929b5195165dd9d882b89e8c1f1ab2124f7292f211a321f982c, run by the database session on
podcast_test_gate0063, rolled back): against the 767b5580b report only code.sha, code_digest and
measured_at differ. plan_sha256 62719fecf044, rows changed 3,552 (45 sources, 3,507 items),
`gating_moves` {}, `applied_before` [0055_seed_embeddings_from_lance], computed_class full, verify
ok: `upgrade/outcomes/0063_podcasting_tags.json`, outcome
b1da203cbc7711ca6e155dc5e6a6ca4ebb85694c059f5cdf9a7d84e56f4eae1c. It replaces outcome 7f6ce8a9
(767b5580b) below, made stale by those commits.

**Outcome, superseded (2026-12-02, PR #2735, `catalog_items_of`, final head):** `scripts/measure/build_outcome.py
--migration 0063_podcasting_tags` on the gate report measured at 767b5580b (clean tree, 22:40:15Z;
code digest 6cb943a36225073f; PR #2735's `intents.catalog_items_of` in the import closure; run with
Common 62f4c2c; report sha256 47e12567d8bb3155c3d797b29f9808700aa755a38a8fcda55de4d42ff041f0b8, run
by the database session, regate2735): against the b5eb1f267 report only code.sha, code_digest and
measured_at differ. plan_sha256 62719fecf044, rows changed 3,552, `gating_moves` {},
`applied_before` [0055_seed_embeddings_from_lance], computed_class full, verify ok:
`upgrade/outcomes/0063_podcasting_tags.json`, outcome
7f6ce8a9472a6019fca5c51b0c2c27e6bb1e332a97540acb2680f3517e61c370. It replaces outcome 643c7c9a
(b5eb1f267) below, made stale by that commit.

**Outcome, superseded (2026-12-02, PR #2734, plan rows 27-49, final head):** `scripts/measure/build_outcome.py
--migration 0063_podcasting_tags` on the gate report measured at b5eb1f267 (clean tree, 21:26:29Z;
code digest e8135d0234d6e283; PR #2734's commits in the import closure; run with Common 62f4c2c;
report sha256 8cc576542d947e5c7404dc3fe6a6e1ce52be6beeb2d968cc1e3491bda3e2f72d, run by the database
session, regate-2734): against the c78b86e32 report only code.sha, code_digest and measured_at
differ. plan_sha256 62719fecf044, rows changed 3,552, `gating_moves` {}, `applied_before`
[0055_seed_embeddings_from_lance], computed_class full, verify ok:
`upgrade/outcomes/0063_podcasting_tags.json`, outcome
643c7c9af7760ef6121f6dd5fc5b287d63f917c64c226051db6aa3c32438146b. It replaces outcome 7256e78b
(c78b86e32) below, made stale by those commits.

**Outcome, superseded (2026-12-02, plan row 37, final head):** `scripts/measure/build_outcome.py --migration
0063_podcasting_tags` on the gate report measured at c78b86e32 (clean tree, 15:20:50Z; code digest
b817720366141719; plan row 37's health commits, `db/health_probe.py`, `health_contract.py` and
`server/` in the import closure; report sha256
b820751de799d87d4f7c6abf1ab3c1a3768c21fae248b277f71495fc7523dc8b, run by the database session,
regate-2733b): against the 15f9536ec report only code.sha, code_digest and measured_at differ.
plan_sha256 62719fecf044, rows changed 3,552, `gating_moves` {}, `applied_before`
[0055_seed_embeddings_from_lance], computed_class full, verify ok:
`upgrade/outcomes/0063_podcasting_tags.json`, outcome
7256e78b42ff33be12622448d27ed627339e6c214bde79fd172d3a0273489eb8. It replaces outcome 163e7c62
(15f9536ec) below, made stale by those commits.

**Outcome, superseded (2026-12-02, plan row 31, final head):** `scripts/measure/build_outcome.py --migration
0063_podcasting_tags` on the gate report measured at 15f9536ec (clean tree, 12:37:01Z; code digest
22d3cf0febeac2e9, the same on eb236676c, its rebase onto 4fb4fab13; plan row 31's commits in the
import closure; report sha256
1eced909005589ebea566df3b47e9bc87f77998f6947a55706266f382bc63948, run by the database session,
regate-r31b): against the 9df22c2cf report only code.sha, code_digest and measured_at differ.
plan_sha256 62719fecf044, rows changed 3,552 (`content_items` 3,507, `sources` 45), `gating_moves`
{}, `applied_before` [0055_seed_embeddings_from_lance], computed_class full, verify ok:
`upgrade/outcomes/0063_podcasting_tags.json`, outcome
163e7c62cd8023d510a9c5410326722e648612f6a17f096f6989a812ef74d2de. It replaces outcome 8fd399d3
(9df22c2cf) below, made stale by those commits.

**Outcome, superseded (2026-12-02, plan row 24, final head):** `scripts/measure/build_outcome.py --migration
0063_podcasting_tags` on the gate report measured at 9df22c2cf (clean tree, 11:30:52Z; code digest
a6f8970080e35d38, moved by plan row 24's commits in the import closure; report sha256
fc9ba8eff1a3072e61efcec2f787d28e75ffb3cebfb263171eac9321185df1e2, run by the database session,
regate-r24): against the d7897647b report only code.sha, code_digest, measured_at, plan and
plan_sha256 differ. plan_sha256 8a945fe0b99d → 62719fecf044 because of row 24's per-row input
hashing. Rows changed 3,552 (`content_items` 3,507, `sources` 45), `gating_moves` {},
`applied_before` [0055_seed_embeddings_from_lance], computed_class full, verify ok:
`upgrade/outcomes/0063_podcasting_tags.json`, outcome
8fd399d3e625b6c928bf285ba5097c3afec63ea1640e9ece6969123cfa1ed0c2. It replaces outcome 8041095d
(d7897647b) below, made stale by those commits.

**Outcome, superseded (2026-12-02, #2730):** `scripts/measure/build_outcome.py --migration 0063_podcasting_tags`
on the gate report measured at d7897647b (clean tree, 02:45:17Z; code digest 1b58270882083b65, which
8c71692f8 and f2ce7b27c leave unchanged; report sha256
83777c38bec5d9dc5082c37f8a0f806b81b3f995188af134ffb32455b1d6167a; rows changed 3,552; plan_sha256
8a945fe0b99d; against the ade6f3a2e, ee5401f54 and ddea8cecc reports only code.sha, code_digest and
measured_at differ): `upgrade/outcomes/0063_podcasting_tags.json`, outcome
8041095d53dc2dac56f607e38a800f52ca4d9f756d5bf5dd519f1f2d25e48d26. It replaces outcome b6c8920b
(ade6f3a2e, code digest 0d1bd75142b5), 156b4a14 (ee5401f54, code digest f8d6f01e33fe), f68c0ce0 (6918b2a32, code digest 9a2f626f2632) and, before
them, 7e93384c (ddea8cecc, code digest 6aa4fead251d), each made stale by #2730's code changes. Until 0063 is applied on prod
and recorded landed, every merge into its import closure carries a re-gate like the one after the
rebase onto b462dc848.

## 9. Operator review

**Accepted for the cut-over (operator, 2026-12-08, R63-3),** on the verdict GO WITH CONDITIONS
above, with condition 2 met (the landing test green on outcome 21676252, the b1 re-measure at
public #2750) and with its not-covered item named: `upgrade feed-snapshot` has not made a copy
that the migration then ran on real feeds; only the scenario tests run that shape. On prod it
runs once, on prod's own snapshot; if the copy or the apply stops, the cut-over stops at that step
and asks (runbook step 7).

## 10. Before apply

**The feed copy on prod: the frozen, measured one** (builder and database, 2026-12-01; the
operator's go joins the prod go list). Prod applies with `feedsnap-20261130-m0063`, the gate's
copy, not a fresh `upgrade feed-snapshot`. Why: the feed bytes are then the gate's, so every
difference between prod's plan and the gate's has a cause in the rows, not in feeds that changed
on their own since 11-30. Section 4's line "the copy is made again and this prediction is
restated on it" is withdrawn for this reason.

The plan entry per written row holds the sha256 of every row it read and of the rows it wrote
(`upgrade/rows.py` 347-372), so the expected diff, prod against the gate, is of these kinds only:

1. **Items imported after snapshot-prod-20261129** (prod's rows, not the copy's). Published before
   the copy was fetched (2026-11-30, about 14:55Z): matched, an item block, one entry each.
   Published after: not in the copy, counted in `items_not_in_feed`; one entry each only where
   their show has a channel block (`source_attrs` gains the show's block), none otherwise.
2. **Rows that changed on prod since 11-29** in a column 0063 reads (any `type_attrs` /
   `source_attrs` key, the ids, `served`): the same item, a different `inputs` sha256. Expected
   causes: Common's file migration 0056, which ran before the import at the cut-over, where it
   changes what the import writes to the row (the gate's copy was imported after 0054 and before
   it); ingest of the days between. Corrected 2026-12-09: this said 0056-0062. 0057-0062 (and
   0064) were not applied on prod: unregistered and out of the cut-over, the operator 2026-12-02,
   "we will NOT redo the chain gates for 0057-0062 and 0064 under any situation" (the cut-over
   runbook's go list, corpus-cutover.md:101-104).
3. **Items gone from prod since 11-29**: in the gate's plan only.

Every entry of the diff is one of these three, by item, or the run stops (D15). Not a kind:
an item the gate matched that prod does not match, or a different count of rows written for an
item whose inputs are equal; either stops the run.

Cost of the frozen copy: episodes published after the copy was fetched and imported before the
release's ingest (which stores the block itself) get no item block from 0063. Their count is
prod's to report in kind 1. Filling them needs a new migration with its own copy, not a re-run of
0063 (applied once).

Run steps (as section 6): `upgrade run --database --feed-snapshot <the copy>` as `migrator`, after
0055, the corpus lease held; nothing to refresh after it (section 7's census). The copy goes to the
prod host as the 81 files of `feedsnap-20261130-m0063` (its manifest's sha256 d8a88ab8eed5; each
feed file's in the manifest).

The apply, from prod's logs (the database session, 2026-12-09):

Applied on prod: 2026-12-08 18:28:53Z to 18:29:29Z, release 706b770, migration run 6 ok.
Operator go: 2026-12-08 18:28:39Z
Outcome sha256: ac554ea8d05b05cc902a9270d8b2e86b2807dd96be6a50104cc084417f3e1cc5
Accept sha256: 0df483e53758d79075f730181e4c8d9d28b5d1993d672bf89cfb2d73aa1ad303
Module sha256: 8172f176aee535c0dc96ccb31b38693f107891eb44aad33c5cb964d6a7678db9

The module hash is `m0063_podcasting_tags.py` in the tree, unchanged since c62e1e4fd, the public
ref of the release's Common (1cf46a9).

## 11. After apply

The cut-over's after-measures, which cover every migration it applied (the database session,
2026-12-09). Nothing else was measured per migration.

- check-corpus after step 8 (2026-12-08 23:58:15Z): FAIL only on `json_entity_ids` 2 (the blogger
  bridges); `check_corpus_accepted` ACCEPTED_EXIT=0 (the operator's 2026-12-04 accept). Every other
  check PASS, including `index_is_the_served_items` and `cluster_member_count`.
- The step-9 stale count: 0 of 3,779 for all four gated enrichers (2026-12-09 06:33-06:36Z).
- CIL parity: not measured yet (running off-box on the X3, 2026-12-09).

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `docs/wip/changes/0063_podcasting_tags.gate.json`: sha256 `797120272719ed5da08279727b02c821d3db22d12bdfde1f36f02cf337053a19`.
- `src/podcast_scraper/upgrade/outcomes/0063_podcasting_tags.json`: sha256 `7af9c51f1789aa026f64cec5f1cac4b38d58ee911c71ccabd3732a3001b6a3e9`.
