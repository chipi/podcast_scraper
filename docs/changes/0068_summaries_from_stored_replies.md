---
id: 0068_summaries_from_stored_replies
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 9, finding 3 revised, 2026-12-10)
touches:
  - src/podcast_scraper/upgrade/migrations/m0068_summaries_from_stored_replies.py
  - src/podcast_scraper/upgrade/cli_handlers.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0068: summaries the reply sanitiser cut, rebuilt from each item's own stored reply

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. The operator's
decisions, 2026-12-10, relayed by the database session:

- **D1:** Langfuse's stored summarization replies count as stored evidence for this fix.
- **D2:** the sanitiser moves after parsing. Done in 335212d0b; it is the cause fix this record
  cites.
- Prod runs the migration after batch 3 deploys, on the operator's go.

## 1. Intake

- **The finding.** `docs/changes/0067_summary_from_stored_text.md`, Withdrawn and section 2:
  prod's item 886 (`Buzzsprout-20227990`) has bullets 0-2 cut to "A fabricated", "The rapid
  spread of the fake" and "The". 0067 targeted the walk clone's different row, and is withdrawn.
- **The cause, proven.** `sanitize_summary` ran
  `POST_SUMMARY_SANITIZATION_PATTERNS` (`preprocessing/core.py` at bbafb89c0, unchanged since
  2026-02-04, #389) over the raw reply before parsing (`workflow/metadata_generation.py:3056` at
  bbafb89c0). Item 886's reply, from Langfuse `podcast-prod` trace
  `169073ee30c30343a915327e71cec5a2`, sanitised and parsed by that code, gives prod's row
  character for character: bullet lengths 12, 28, 3, 274, 219, 271, 232, 265.
- **The cause fix.** 335212d0b. `parse_summary_reply` parses the reply untouched and drops only
  whole furniture bullets. Its tests are in
  `tests/unit/podcast_scraper/workflow/test_summary_reply_keeps_its_words.py`, and its gates
  ended `GATES: PASS`.
- **The census.** `docs/wip/SUMMARY-CUT-CENSUS.md` (1a8b76ee6):
  - 3,620 items have a latest stored reply. The fix changes 101 of them.
  - Prod's two read-only reads found 50 rows that show the cut: 24 podcast episodes with cut
    bullets, 16 news articles with a cut summary string, and 10 news articles showing the broken
    raw reply.
- **How summaries are stored.**
  - Podcast rows: `type_attrs.summary_bullets`; `summary_text` and `summary_short` are
    bullet 0 + " " + bullet 1 (`SummaryMetadata.short_summary`, `corpus_catalog._summary_body_text`).
  - News rows: one string, `type_attrs.summary`, also bullet 0 + " " + bullet 1, or the raw text
    when there are no bullets (`news/document.py` `_summary_text`).
- **Precedent.** 0063's evidence was a snapshot directory with a sha256 manifest, passed at apply
  time (`upgrade feed-snapshot`, `--feed-snapshot`).

### Decisions (database session, 2026-12-11; process calls are database's)

- **Number:** 0068. 0065 is left unused and 0067 is retired. Database tells the Common sessions
  that the next free number is 0069.
- **Measurement snapshot:** prod's rows after the 2026-12-11 nightly, restored from prod's own
  post-nightly backup, not a new dump against the live database. Prod makes it, on the
  operator's go, and database relays its location and sha256. Steps 4 and on are written against
  it, not before.
- **Evidence:** the stored replies of the affected items live in a snapshot directory with a
  sha256 manifest. It is made once from Langfuse `podcast-prod` with read-only GETs and passed as
  `--reply-snapshot DIR`; it is never in the repo. Committing it is out: it would publish
  bullets 2-7 of news summaries that readers are never shown.
  - Where: on the X3, `~/.local/share/closelistening/0068-reply-snapshot/`, directory mode 700
    and files 600, owner `marko`.
  - Who reads it: the operator's account, and the sessions that build, measure and apply 0068.
    It goes to prod only for the apply; the route is decided at step 10.
  - Deleted: on the X3 and on prod after the prod apply and its verify, with the deletion
    recorded in section 11.
  - The full census pull (`lf_summaries.jsonl`, all 3,935 replies) sits in this session's
    scratchpad. It is deleted once the snapshot directory exists. Done 2026-12-11, with the
    other scratch files holding reply or summary text (the census details and the snapshot's
    exported rows).
- **The measurement copy, kept until the lock** (database session, 2026-12-11):
  - What and where: prod's corpus dump of 2026-12-11
    (`/home/marko/.local/share/closelistening/0068-measure/corpus-20261211.dump`, sha256
    `603528847e…8c5043`, directory 700, file 600) and its restore `m0068_measure` on the X3's
    test container (127.0.0.1:32784). Prod's corpus schema only; no user data.
  - Why kept: any later commit on `batch-3/public` that reaches 0068's import closure makes
    the outcome stale (79d00ee22 did, section 8). Each re-measure undoes 0068 on the copy,
    re-runs the gate and rebuilds the outcome.
  - When deleted: after the last re-measure, at the locked sha. Both are then deleted, and the
    deletion is reported to the database session.

## 2. Outcome and baseline

The outcome: each of the 50 items shows the summary its model wrote, with no word cut and no raw
JSON. Podcasts get whole bullets and the text and short derived from them; news gets the whole
first two bullets. Search matches those words.

Prod baseline, from the two read-only reads by the prod session (corpus_ro, operator's go,
2026-12-10, around 22:30Z and at 22:47Z):

| number | prod |
| --- | --- |
| podcast rows in the census | 25 |
| podcast rows holding the old path's cut bullets (lengths equal) | 24 |
| podcast rows already whole | 1 (`https://feedhost.fm/efeeb0adcf86`) |
| news rows whose stored string can differ | 26 of 76 |
| news rows holding the old path's cut string (length equal) | 16 |
| news rows holding the raw broken reply | 10 (161 to 1,466 characters) |
| of the 26 news rows, served 1 with `serveable: summary` | 26 |
| podcast and news items with no stored reply (not reachable) | 2,567 and 478 |

The baseline on the measurement snapshot of 2026-12-11 is in section 4.

## 3. Diagnosis by loss

One cause, proven above. Every one of the 50 rows is the old path's output on its own stored
reply. For the 40 cut rows the lengths match exactly; for the 10 raw rows, the old path failed and
the raw text was stored. Ranked by what a reader loses:

1. **10 news rows show raw JSON** as their summary: the whole summary is lost.
2. **Rows with a bullet cut to a fragment.** Item 886 ("The", 3 characters), and from
   the census's lengths `https://feedhost.fm/51233b98e7f5` (bullet 7: 3), `gid://art19-…` (bullet 4:
   33), `a64622fb…` (bullet 1: 42) and the 16 news strings.
3. **Rows that lost a word or a clause.** Many differ by exactly 10 characters, the length of
   "transcript" or "newsletter". That is a pattern in the lengths; I have not read each one.

Samples read: item 886's reply and row (section 1); prod's 10 raw heads (`{"title": "Fake ",`).

## 4. Prediction

Dated: 2026-12-11T07:31

### Snapshot

The snapshot is `m0068_snap`, restored on the X3's test container from prod's corpus-only dump:

- **The dump:** 2026-12-11 07:12:47-07:20:24Z, `pg_dump -Fc -n corpus --no-owner --no-privileges`
  run as `postgres`, read-only, on the operator's go. 2,256,100,715 bytes, sha256
  `603528847e52c79e01660ae2293413728d7d5911d2e18b3e56461f42698c5043`. Revision
  `corpus_0033_reimport_storage` both before and after.
- **The restore:** `pg_restore` ran in 52 s with no error; the database holds 3,844 podcast
  episodes and 3,032 news articles.
- **The census on it:** prod's two reads of 2026-12-10, re-run here, give the same states.
  Langfuse's replies stored up to 2026-12-11 cover 3,793 items, and the fix changes 112 of them.

### How it works

- **Evidence.** `--reply-snapshot DIR`: one file per item holding its stored reply, and
  `manifest.json` with each file's natural id, Langfuse trace id and sha256. A file whose hash
  differs from the manifest is refused. The directory is made right before the prod apply, from
  Langfuse with read-only GETs (decision above).
- **The guard.** The module keeps a frozen copy of the old patterns (bbafb89c0's
  `POST_SUMMARY_SANITIZATION_PATTERNS` and `sanitize_summary`), used only to recognise what the
  bug produced. Per item, the row must equal the old path's output on every key it holds:
  - podcast: `summary_title`, `summary_bullets`, `summary_short`, `summary_text`;
  - news: `summary`, or, when the old parse failed, the old sanitiser's output of the whole reply.

  Any item whose row equals neither the old nor the new output refuses the whole run, and the
  refusal lists every such item. A row already equal to the new output is counted as already
  done and not written.
- **The write.** The keys the row holds, from `parse_summary_reply` (335212d0b) on the same
  reply. Podcast: `summary_bullets` = the bullets; `summary_short` = bullet 0 + " " + bullet 1;
  `summary_text` = the same short, since all 54 replies parse `valid` on the new path
  (`predict_0068_checks.py`). News:
  `summary` = bullet 0 + " " + bullet 1. Every other key is kept.
- **The derived surface.** Search, per the database session's call (b) of 2026-12-11: the
  regular nightly reindex re-embeds the changed podcast summary docs by fingerprint. News
  summaries are not indexed. A read-only check after the first nightly following the apply
  (section 11) shows it; until it passes, the record says "applied, search pending". If it
  fails, (a), a targeted search-row update, is the follow-up.

### Integers on `m0068_snap`

The scripts are in `docs/wip/0068-measure/`, with the two outputs that hold only ids and hashes
(`predict_0068.json`, `search_docs.json`). Their inputs that hold reply or summary text
(`lf_summaries*.jsonl`, `census_detail_*.json`, `snapshot_rows.json`) stay off the repo, for the
same reason as the reply snapshot.

Against section 2's prod read of 2026-12-10, the snapshot has 2 more podcast rows, 2 more cut
news strings and 1 more raw news row. All 5 are items whose reply was first stored after
that read, in the 2026-12-11 nightly (`new_since.py`).

Computed by `predict_0068.py` from the census and the snapshot's rows:

| number | before | after |
| --- | --- | --- |
| items in the reply snapshot | n/a | 54 (26 podcast, 28 news) |
| rows written (`content_items`) | 0 | 54 |
| podcast rows: `summary_bullets` changed | 0 | 26 |
| podcast rows: `summary_short` changed | 0 | 6 |
| podcast rows: `summary_text` changed | 0 | 6 |
| podcast rows: `summary_title` changed | 0 | 0 |
| news rows: `summary` changed | 0 | 28 (18 cut strings, 10 raw JSON) |
| news rows still showing raw JSON (of the 11) | 11 | 1 (`item:news_article:00d1f2e9bc809acf5907`) |
| refusals in the run | n/a | 0 |
| receipt rows | 0 | 54 |
| every other row's `type_attrs`, md5 in `item_id` order (6,822 items; `other_md5.sql`) | `c994daaefe1f873f1e8be211c11c6a3e` | the same |
| a second apply | n/a | refused by the runner ("applied already"); 0 rows |
| undo | n/a | all 54 rows byte-equal to before; receipts consumed |
| search docs the next nightly re-embeds | n/a | 36 (30 bullet docs and 6 `summary_short` docs, over 26 podcast items) |

Not reached, each listed:

- **`https://feedhost.fm/efeeb0adcf86`:** its row already holds the whole bullets (already new; not in
  the snapshot).
- **`item:news_article:00d1f2e9bc809acf5907`:** its row is a 161-character prefix of the old
  sanitiser's output (830 characters). I have not found the code that cut it to 161, so the row
  cannot be derived from its reply. It stays showing raw JSON, and it is left out of the snapshot,
  so the run does not refuse on it. An open call for the operator.
- **56 news rows:** the old and new paths give the same stored string, because the cut was past
  bullet 1. Nothing to write.
- **3,098 items with no stored reply:** 2,567 podcast and 531 news, by a join on natural id
  (`noreply.sql`). A further 15 news replies match no row on the snapshot. The evidence is
  missing, and they stop here. Section 2's 478 was prod's 2026-12-10 read. Its rows and reply
  list are not kept, so I cannot reconcile it with 531, and I do not know why the count rose. No
  prediction here uses 478; 531 is checkable by re-running `noreply.sql` on `m0068_snap`.

### Revision 1 (after step 5's first read)

Dated: 2026-12-11T07:33 (corrected: first written as 07:52, a time I had not read off the clock;
the commit, 5018b16bb, is 07:33:58Z)

Revision 2, dated 2026-12-11T07:36: after the second read (REVISE, narrow), the frozen copy's
two source hashes, the 54 rows' other keys' md5, where the post-nightly check's expected hashes
come from, and the 478 note were added or rewritten in place below. After the third read
(ACCEPT, with notes), still at 07:36: the full hashes, the parser pin, the 5 rows new since
section 2, and the scripts' place in the repo.

The first fresh reviewer said REVISE: guard cases unpredicted, before values missing for what must
not move, the search check unnamed, the second apply and receipts unspecified. Added below, each
measured on `m0068_snap` (`search_before.sql`, `noreply.sql`) or stated for a test fixture.

**The guard and refusals.** The migration raises `RowsRefused` (`upgrade/rows.py:88`) from
`apply_rows`, inside the transaction. The runner rolls back, records one `migration_runs` row
with status `refused` and re-raises (`rows.py:1123`). So a refused run writes 0 rows and
0 receipts.

| case (each a test fixture; none occurs on the snapshot) | predicted |
| --- | --- |
| a row equal to neither old nor new output (fixture: 2 such rows among 3) | `RowsRefused`; message names both natural ids; 0 rows, 0 receipts, 1 run `refused` |
| a reply file whose sha256 differs from `manifest.json` | `RowsRefused` naming the file; 0 rows |
| a reply file not in the manifest, or a manifest entry with no file | `RowsRefused` naming it; 0 rows |
| a snapshot item with no row in `content_items` | `RowsRefused` naming it; 0 rows |
| a row already equal to the new output (fixture: 1 of 3) | not written, counted `already_new: 1`; the other 2 written |
| the frozen copy, sha256 of each definition's source text (`ast.get_source_segment`; `frozen_hash.py`) | bbafb89c0's `preprocessing/core.py`: `POST_SUMMARY_SANITIZATION_PATTERNS` (lines 653-669) `35884129b0652e3c024919678366acb78e4801a2c0f3dd34533a401cd8d99921`, `sanitize_summary` (lines 672-710) `75b2e18baa627db9d0e6549c75071f641517c89f7bd78887659c6ad39698adbb`; a unit test pins both |
| the old path's parse step, `schemas/summary_schema.py`, which the guard calls unfrozen | unchanged from bbafb89c0 to the build (`git diff --stat` empty); whole-file sha256 at bbafb89c0 `b9e1a5e9e3323f2d8366233eed2663d40282b81a54d677cd2c891ad19951cf6c`; a unit test fails if the file changes, so a later change to the parser is a deliberate re-check of the guard |

On the snapshot: of the 54 items, 54 equal the old output on every key they hold (10 of them by
the old sanitiser's whole output), 0 equal the new output, and 0 have equal old and new
outputs, so 0 refusals and `already_new: 0`. `item:news_article:00d1f2e9bc809acf5907`, the one
known row equal to neither, is not in the snapshot, so the guard does not see it (predicted 0).

**What must not move, with before values.**

| number | before | after apply |
| --- | --- | --- |
| `type_attrs` md5 of the other 6,822 items | `c994daaefe1f873f1e8be211c11c6a3e` | the same |
| `served` and `title` md5 over all 6,876 items, `item_id` order | `b9144b88ba4c0ed8412ff5b1d75ccff1` | the same |
| the 54 rows' `type_attrs` less the five summary keys, md5 in `item_id` order (`rest_keys.sql`) | `e7c4d2673b4c35bfa576fc8e1738daae` | the same |
| `search_chunks` rows | 132,010 | 132,010 |
| `embeddings` rows (one model, `all-MiniLM-L6-v2`) | 769,937 | 769,937 (the apply writes none) |

**Receipts and runs.**

| step | receipts for 0068 | rows equal to the snapshot's before |
| --- | --- | --- |
| apply | 54 | 0 of 54 |
| a second apply | 54; `RowsRefused("0068_… is applied already")` (`rows.py:1030`), 1 run `refused`, 0 rows | n/a |
| undo | 0 | 54 of 54, byte-equal `type_attrs` |
| apply again after undo | 54 | 0 of 54; the same 54 rows equal the first apply's after |

**The search docs.** One `summary` doc per bullet, keyed `summary` / `<natural id>#b<i>`, and
one `summary_short` doc per item, keyed by natural id (`search/two_tier_rows.py:115-131`).
`text_hash` is the sha256 of the doc's text (`db/embeddings.py:35`). Over the 26 podcast items
there are 227 such docs. 36 change text: 30 bullets (23 items with one changed bullet, 2 with
two, 1 with three; `bullets_per_item.py`) and 6 shorts (exactly the 6 items with a changed
bullet 0 or 1). The other 191 keep their text.
Measured before:

| docs | rows in `embeddings` | `text_hash` = old text | `text_hash` = new text |
| --- | --- | --- | --- |
| 30 changing bullets | 30 | 30 | 0 |
| 6 changing shorts | 6 | 6 | 0 |
| 191 unchanged | 191 | 191 | 191 |

The 26 items have 26 `index_fingerprints` rows (scope `item`).

**The check after the first nightly** (section 11, read-only as `corpus_ro`). The expected
hashes come from the applied rows themselves: sha256 of each item's `summary_bullets[i]` and of
its `summary_short`, computed in the check's SQL (`encode(sha256(convert_to(text, 'UTF8')),
'hex')`), so it needs no file. On the snapshot they are also in `search_docs.json`
(`predict_search.py`, scratchpad), which the step-7 measure compares against.

- the 36 changing docs: `text_hash` equals the new text's hash, 36 of 36;
- the 191 unchanged docs: `text_hash` unchanged, 191 of 191;
- the 26 items' fingerprint rows: `indexed_at` later than the apply;
- `embeddings` rows for kinds `summary` and `summary_short` of any other item: unchanged by
  0068. An item the nightly changed for its own reasons is named, not counted against it.

36 of 36 passes, and the record moves from "applied, search pending" to applied. Anything less
names each doc that failed, and (a), the targeted update, becomes the follow-up.

What must not move: any row outside the 54; any key outside the five summary keys (podcast
`summary_title`, `summary_bullets`, `summary_short`, `summary_text`; news `summary`);
`search_chunks` (transcripts only); any item's `served` or `title`.

Its own numbers: one migration, 0068, at 2.8.18, after 0063 in the registry.

### Revision 3: `cli_handlers.py` passes `corpus_dir` for 0079

Dated: 2026-12-12T17:24 (corrected: first written as 17:25, a minute I had not read off the clock; `date -u` read 17:24 just before)

0079 (`docs/changes/0079_operations_rows_from_files.md`) reads the operations files under
`ctx.options["corpus_dir"]`. `upgrade run --database` gains it in `cli_handlers.py`, a file this
record lists, measured 2026-12-11T09:20, so the edit is a revision of 0068 (change gate, a
measured record guards its paths):

- **The change.** Beside the three `if ... is not None: options[...]` lines of `_cmd_run_rows`'s
  database branch, one more: `options["corpus_dir"]`, the resolved `--corpus-dir` (or
  `$CORPUS_DIR`/`$OUTPUT_DIR`, the option's existing default) when set. No other line.
- **0068 does not move.** `m0068` reads only `ctx.options["reply_snapshot"]`
  (`m0068_summaries_from_stored_replies.py:345`). Options reach only `RowContext`
  (`upgrade/rows.py:1041`); no plan, input or outcome hash includes them. So 0068's dry run, apply,
  verify, receipts and outcome are what section 7 measured, with or without the new key.
- **Its check.** `test_rows.py`'s `test_cli_search_index_reaches_the_migration_as_an_option` (now
  clearing `$CORPUS_DIR`/`$OUTPUT_DIR`, so its exact-dict assertion holds on a host that sets
  them) and the new `test_cli_corpus_dir_reaches_the_migration_as_an_option`; 0068's own test
  file unchanged, passing.

### Revision 4: `registry.py` registers batch 3's Public rows migrations

Dated: 2026-12-19T10:06Z

Batch 3's lock registers its migrations in one change (lock run sheet §2 item 2, database's ruling
2026-12-16). `upgrade/registry.py` is a path this record guards, so the edit is a revision of 0068.
It is made first on `rehearsal/batch-3-lock`, the lock's own procedure run once early on rhx
(database, 2026-12-19); that branch's code becomes the lock's PR.

- **The change.** Ten imports and ten entries after `SummariesFromStoredRepliesMigration()`, in
  id order: 0070, 0071, 0072, 0073, 0075, 0077, 0078, 0079, 0080, 0081 (the modules on
  `rc/batch-3-public` 0d568c048). One comment names the gaps. No other line of `registry.py`.
  0082 and 0083 are not in it: 0083 (#2790) is not on rc, and 0082 (#2786) waits on the ad rule's
  review. They register together in a later revision.
- **The order, integers.** With no extension, the row migrations from 0068 on are 11 ids, in this
  order, each `to_version` strictly above the last: 0068 2.8.18, 0070 2.8.20, 0071 2.8.21,
  0072 2.8.22, 0073 2.8.23, 0075 2.8.25, 0077 2.8.27, 0078 2.8.28, 0079 2.8.29, 0080 2.8.30,
  0081 2.8.31. With an extension adding stand-ins 0074 (2.8.24) and 0076 (2.8.26), the list is 13
  ids, the run sheet's §2 item 1 order, versions still strictly increasing. Both are asserted in
  a new test, to be written with the edit, `tests/unit/upgrade/test_batch3_registry_order.py` (2
  tests). 0080's class is `m0080_host_names_guarded.HostNamesGuardedMigration`;
  `m0080_cleaned_check.py` holds no migration and is not imported. The real Common is
  not loaded there (ADR-170); on `rehearsal/batch-3-common` 289f0eb8 the same 13 ids are checked
  by `upgrade list` in the chain's image.
- **The runner takes the order from it.** `_cmd_run_rows` applies `pending[0]` of
  `_row_migrations()`, which filters `get_migrations()`, sorted by id across Public and every
  extension (`cli_handlers.py:530-534`, `:600-603`; `registry.py:174-179`). No runner change.
- **0068 does not move.** `m0068` names no registry (`grep -c registry` gives 0); its plan, inputs
  and outcome hashes read no registered list. Its code digest moves with any edit in its import
  closure; the outcome is rebuilt at the lock regardless (§2 item 3).
- **What moves elsewhere.** `test_registry_consistency.py` stays green (unique, sorted, named,
  non-decreasing). The landing test,
  `test_every_registered_migration_under_the_regime_is_allowed_to_land`, goes from 1 failing id
  (0068, stale) to 11 (0068 and the ten, none with a shipped outcome). It stays red until each
  outcome is rebuilt on the chain; that is the known state the run sheet names (§2 item 2, last
  bullet), not a new failure.
- **Must not move.** No migration module, no outcome file, no other registry entry.
  `test_pinned_fixture_upgrade.py:87` skips `kind == "rows"` migrations, so the ten never reach
  it. `test_extension_corpus_migrations.py:34-40` compares against `registry._MIGRATIONS`, so it
  follows the list by construction. Both stay green.

### Revision 5: `registry.py` registers 0082

Dated: 2026-12-19T17:07Z

Revision 4 left 0082 out ("0082 waits on the ad rule's review"). That review is done (0082's
record §5 and §8 for the 263) and database gave the go for 0082's chain on `rhx`, so it registers
now, on `rehearsal/batch-3-lock` (the lock's own procedure run early on `rhx`).

- **The change.** One import, `from .migrations.m0082_adfree_cut_on_rows import
  AdfreeCutOnRowsMigration`, and one entry `AdfreeCutOnRowsMigration()` after
  `BridgeIdsOnTheirRowsMigration()`. No other line of `registry.py`. 0083 and 0084 are not in it.
- **The order, integers.** With no extension, the row migrations from 0068 on are 12 ids: the
  eleven of revision 4, then 0082 at `to_version` 2.8.32 (`m0082_adfree_cut_on_rows.py:281`),
  strictly above 0081's 2.8.31. With the two stand-ins for Common's 0074 and 0076 the list is 14
  ids, versions still strictly increasing. `tests/unit/upgrade/test_batch3_registry_order.py`
  gains the 0082 row in `PUBLIC`; its two tests stay two.
- **The landing test.** `test_every_registered_migration_under_the_regime_is_allowed_to_land`
  lists 12 ids today (run on this tree before the edit); after it, 0082 (a record and a gate
  report but no shipped outcome until it is built on the chain) and 0079, 0080 and 0081 (their
  outcomes go stale) join the stale ones. The count after the edit is in the commit's gates. Still
  the known state (run sheet §2 item 2), not a new failure.
- **Code digests move.** `upgrade.registry` is in every migration's import closure (597 modules,
  one shared digest `23d5efcd5d88` for 0068 and 0070 to 0081), so every shipped outcome is stale
  after this edit. 0068's and those of 0070 to 0078 already were (digests `4937406f…` and
  `2caccc7b…`); the outcomes of 0079, 0080 and 0081 are at `23d5efcd…` and go stale with it. All
  are rebuilt on the chain at the lock (§2 item 3). The records of 0070, 0071, 0072, 0073 and 0075 list `registry.py` and
  each carry a revision saying so.
- **Must not move:** no migration module, no outcome file, no other registry entry,
  `test_registry_consistency.py`, `test_extension_corpus_migrations.py` (at
  `tests/unit/podcast_scraper/upgrade/`; revision 4 cited a `quality/` path that does not exist).

### Revision 6: `registry.py` registers 0096

Dated: 2026-12-27T20:47Z

0096 (`docs/changes/0096_about_edges_ranked.md`, steps 1-6 filled, Ingestion its reviewer) is on
`public/b5-public` unregistered, as cd6fafe0c; it registers now for batch 5 (database, my chat;
the operator's go for the registry pin, 2026-12-27).

- **The change.** One import, `from .migrations.m0096_about_edges_ranked import
  AboutEdgesRankedMigration`, and one entry `AboutEdgesRankedMigration()` after
  `GroundingConfidenceFromSupportMigration()`, with a comment naming the record. No other line of
  `registry.py`.
- **The order, integers.** 37 migrations are registered before the edit (`get_migrations()`, no
  extension, on this tree), 38 after. 0096 is at `to_version` 2.8.46
  (`m0096_about_edges_ranked.py:140`), strictly above 0095's 2.8.45.
  `tests/unit/upgrade/test_batch3_registry_order.py` gains the row
  `("0096_about_edges_ranked", "2.8.46")` in `PUBLIC` (the operator's go); its tests stay two.
- **The landing test.** `test_every_registered_migration_under_the_regime_is_allowed_to_land`
  refuses 9 today (0085, 0087, 0088, 0089 and 0091 to 0095, each "the outcome is stale"; run on
  this tree before the edit). After it: 10, the same 9 and 0096 ("no gate report
  0096_about_edges_ranked.gate.json": the check stops there, `change_gate.py:418-422`, before the
  outcome; it is measured on `pub0096` once registered). The accepted known state, not a new
  failure. (Corrected at acceptance: the first draft said "no shipped outcome".)
- **Code digests move.** `upgrade.registry` is in every migration's import closure, so the tree's
  digest moves from `a77b8b971b17` (today's, printed for 0095 by the landing check) for every
  registered migration. 0068 is landed (`change_gate.py:473-481`: a landed record is checked on
  its applied steps, not its digest), so the landing check does not compare its outcome
  (`93744e5f…`, already not the tree's). (Corrected at acceptance: the first draft said 0068 is
  before the regime; the regime starts at 0031, `config/corpus_change_gate.json:5`.) 0068's plan
  and inputs do not
  name 0096: no number of §4 or §7 moves.
- **Must not move:** no migration module, no outcome file, no other registry entry,
  `tests/unit/upgrade/test_registry_consistency.py` (the first draft named a
  `tests/unit/podcast_scraper/upgrade/` path that does not exist, as revision 5's note on revision 4
  did; corrected after the acceptance, path only).

**After the edit (2026-12-27):** `registered 38 refusals 10`, the nine stale at tree digest
916ce8f1e8c8 and "0096_about_edges_ranked: no gate report", as predicted with the acceptance's
corrections. The order test, the consistency test and 0096's tests: `28 passed`.

## 5. Acceptance

Dated: 2026-12-11T07:37

Three fresh reviewers (sonnet, read-only, no context from this session), each given sections 1-4
and the runner's code:

1. **REVISE.** No guard or refusal cases; no before values for `served`, `title`,
   `search_chunks` or the other keys; the search check named no rows or pass rule; second apply
   and receipts unstated; 478 against the no-reply count. Answered by revision 1.
2. **REVISE, narrow.** No hash values for the frozen copy, which also left out
   `sanitize_summary`; no before md5 for the 54 rows' other keys; 478 against 531 not reconciled;
   expected hashes said to be in a manifest that holds none. Answered by revision 2.
3. **ACCEPT**, with notes, each answered in section 4:
   - print the full hashes;
   - the old parse step is not pinned (now pinned by its file hash);
   - the scripts lived only in the scratchpad (now in `docs/wip/0068-measure/`);
   - section 2's 24 and 16 against 26 and 18 (5 items new in the 2026-12-11 nightly).

Accepted. Two errors of mine surfaced while answering the reviews and are corrected in section 4:
the no-reply count, first 3,083 by subtraction and in fact 3,098 by join; and revision 1's
`Dated:` line, first written with a time I had not read.

### Revision 3's acceptance

Dated: 2026-12-12T17:25

A fresh reader (sonnet reviewer, `Review budget: minutes 4`), given revision 3 and the diff:
"RESULT: accept". The diff is one hunk at `cli_handlers.py:619-621`; `m0068` reads only
`reply_snapshot` (`:345`) and never the options as a whole; options stop at `RowContext`
(`rows.py:1041`), outside the plan, `_check_plan` and the outcome hook; only `m0079` reads
`corpus_dir`; the search-index test keeps its exact-dict assertion and becomes hermetic. Its nit,
not taken: flag-over-env precedence is argparse's own and is untested. It did not open
`runner.py` or `prepare_regime`'s body and ran no tests.

### Revision 4's acceptance

Dated: 2026-12-19T10:08Z

A fresh reader (sonnet reviewer, `Review budget: 6 minutes`), given revision 4, the registry, the
runner, the ten modules and the landing check: "RESULT: accept".

- It confirmed each id and `to_version` against its module, with line numbers.
- It confirmed the runner claim (`cli_handlers.py:530-534`, `:600-603`; `registry.py:174-179`).
- It confirmed the landing count: 11, all ten records are class full with no shipped outcome
  (`change_gate.py:361-390`); only 0081 has a gate report.
- Its two notes were added to revision 4, never removed from it: `m0080_cleaned_check.py` holds no
  class, and `test_pinned_fixture_upgrade.py:87` and `test_extension_corpus_migrations.py:34-40`
  are unaffected.
- Its step-8 spot checks:
  - the `registry.py` diff is only the ten imports, ten entries and the comment;
  - `git diff --stat` touches no migration module or outcome;
  - `test_registry_consistency.py`, `test_batch3_registry_order.py` and
    `test_extension_corpus_migrations.py` are green;
  - the landing test lists exactly 11 ids;
  - `upgrade list` shows the row migrations in order.
- It read only the first 80 lines of `test_registry_consistency.py`, and did not re-derive 0068's
  staleness.

### Revision 5's acceptance

Dated: 2026-12-19T17:10Z

One fresh reader (sonnet reviewer, `Review budget: 8 minutes`) read revision 5 and the five other
revisions for this registration in one pass: "RECORD 0068: accept". It confirmed the class
(`m0082_adfree_cut_on_rows.py:276`), the id (`:53`), `to_version` 2.8.32 (`:281`) above 0081's
2.8.31, the 12 ids (14 with the stand-ins) from `PUBLIC`'s 11 rows plus 0082, and 0068's stored
digest `4937406f`. Its notes: the count "12 ids today" for the landing test was not run by it (it
is the count printed on this tree before the edit); and the digest claim depends on
`upgrade/__init__.py:30`, a `TYPE_CHECKING` import that `outcome_hook._imports` counts (it walks
the AST), so it is true and fragile.

### Revision 6's acceptance

Dated: 2026-12-27T20:50Z

One independent reader (the Ingestion session, also 0096's step-5 reviewer, about 15 minutes)
read Revision 6 here and 0095's matching revision against the code at cd6fafe0c plus these two
record edits. RECORD 0068: accept, with two corrections to Revision 6, both applied above.
RECORD 0095: accept.

Confirmed:

- The class: `AboutEdgesRankedMigration` (`m0096_about_edges_ranked.py:135`), id
  `0096_about_edges_ranked` (`:34`), `to_version` 2.8.46 (`:140`), strictly above 0095's 2.8.45
  (`m0095_grounding_confidence_from_support.py:62`).
- The module at cd6fafe0c is the code accepted in 0096's §5: its AST equals the reviewed file, so
  it differs by formatting only.
- `registry.py` ends at `GroundingConfidenceFromSupportMigration()` (`:192`), so the entry goes
  after it.
- The landing check (`digests.py` with no extension), on this tree before the edit: `registered
  37 refusals 9`, the nine "the outcome is stale" lines for 0085, 0087-0089 and 0091-0095, at
  tree digest a77b8b971b17.
- The same check with the one import and the one entry applied to a copy of `src` at HEAD
  (records read from this tree): `registered 38 refusals 10`. The same nine are stale at a new
  tree digest (91939240516a on that copy; the edit as committed, with its comment, may print
  another), plus one line for 0096.
- 0068's shipped outcome digest is 93744e5f8d02, as stated.

Corrections (applied to Revision 6):

1. "0068 is before the regime (`change_gate.py:409`)" was false: `regime_from_migration` is "0031"
   (`config/corpus_change_gate.json:5`), so 0068 is checked. Its outcome is not compared with the
   tree's digest because its record is `status: landed` (`change_gate.py:473-481`).
2. 0096's refusal is "no gate report 0096_about_edges_ranked.gate.json
   (scripts/measure/corpus_change_gate.py)", not "no shipped outcome": `check_landing` stops at the
   missing gate report (`:418-422`) before the outcome check (`:446-458`). The count of 10 stands.

Not checked by the reader: the order test's run after its new row; `test_registry_consistency.py`;
the digest of the edit as committed.

## 6. Build

de4872efb (built by a sonnet implementer from a written spec, reviewed by me before commit). Tests
first: they failed at collection while the module did not exist, then passed. `20 passed` on the
test Postgres (`tests/integration/upgrade/test_m0068_summaries_from_stored_replies.py`,
`tests/unit/podcast_scraper/upgrade/test_m0068_frozen_old_path.py`). The cases:

- a podcast row holding the old output of the committed prod reply
  (`tests/fixtures/summary/vllm_reply_mentions_transcript.txt`): written, 8 bullets of lengths
  256, 279, 270, 274, 219, 271, 232, 265, other keys unchanged, 1 receipt;
- a news row showing a broken reply (synthetic: the only period in the JSON is a decimal point,
  so the old pattern eats from "Transcript" to it), and a news row with a cut string: both
  written;
- refusals, each with 0 rows and 0 receipts:
  - 2 of 3 rows equal to neither path, the message naming both;
  - a reply file edited after the snapshot;
  - a manifest item with no row;
  - a `.txt` file the manifest does not list;
  - no `--reply-snapshot`;
  - a second apply;
- already new: 1 of 3 not written, 2 written;
- undo: rows byte-equal; apply after undo;
- the snapshot maker: the latest reply wins, each omission reason, modes 700/600, manifest
  hashes;
- the pins: the frozen copy's two source hashes, `summary_schema.py`'s file hash, and the old
  path giving prod's cut lengths 12, 28, 3, 274, 219, 271, 232, 265.

What was built:

- `upgrade/migrations/m0068_summaries_from_stored_replies.py`:
  - the frozen copy of bbafb89c0's `POST_SUMMARY_SANITIZATION_PATTERNS` and `sanitize_summary`;
  - the stored block built as `metadata_generation.py:3280-3290` builds it;
  - the row keys taken from the product's own builders (`corpus_catalog._summary_fields` and
    `_summary_body_text`, `corpus_rows._summary_short`, `news/document._summary_text`), not from
    my prediction script's copy of their rules;
  - `make_reply_snapshot`; the migration; `verify_rows`.
- `upgrade/cli_handlers.py`: `upgrade reply-snapshot --replies FILE --out DIR`, and
  `--reply-snapshot DIR` on `upgrade run --database`. `touches` gained this file before the
  build (071935b2e), as 0063's did.
- `upgrade/registry.py`: 0068 at 2.8.18, after 0063.
- `scripts/measure/corpus_change_gate.py`: `--reply-snapshot`, passed to the migration like
  `--feed-snapshot`. It is not content code.

Choices the spec left open, each visible in the code:

- A held key whose new value is None is removed from the row, as the builders leave it out. No
  key of the 54 is such a key (`summary_title_changed` 0).
- At apply, an item whose two paths agree on its held keys counts as `already_new`. The snapshot
  maker leaves such items out, so this happens only with a hand-made snapshot.
- A parse that fails outright (`schema` None) stores `raw_text` = the text the parser was given:
  the old sanitiser's output, which is what the 10 raw news rows hold.

Open from the implementer's report: the CLI path has no test. Step 7 ran it for real
(`upgrade reply-snapshot`, below).

## 7. Measure

Dated: 2026-12-11T08:58

**The copy.** `m0068_measure` on the X3's test container: a `CREATE DATABASE … TEMPLATE
m0068_snap` copy of section 4's snapshot (prod's dump, sha256 `603528847e…8c5043`), checked
equal before `m0068_snap` was dropped (6,876 items, `served`+`title` md5 `b9144b88…`). The
CLI refused to read it at `corpus_0033_reimport_storage` (head is `corpus_0034_audience`), so it
was brought to head with `db upgrade --plane player`. That created the empty `shared` and
`player` schemas and added 0034's `audience` column. Prod takes the same step at batch 3's deploy,
before 0068 runs. 0034 touches no `type_attrs`, `served` or `title`; the md5s below are those of
section 4.

**The reply snapshot.** `upgrade reply-snapshot --replies lf_summaries_all.jsonl --out
~/.local/share/closelistening/0068-reply-snapshot` (as `corpus_ro`'s URL to `m0068_measure`;
EXIT 0). It holds 54 items, equal to the prediction's 54 (26 podcast, 28 news), at modes 700/600.
Omitted, each named in the manifest with its reason:

| reason | items |
| --- | --- |
| paths equal | 3,714 |
| no row | 16 |
| already new | 1 (`https://feedhost.fm/efeeb0adcf86`) |
| row equals neither path | 9 |

**A miss against the prediction:** section 4 named one row equal to neither path; there are 9.
The other 8 lie outside the census's 112. Two read key by key (`neither_one.py`):
`01a15a63-…`, `https://feedhost.fm/c3a1d4446c91`. Both paths give no bullets on their reply and fall
back to the whole reply as raw text (about 2,000 characters), while prod's row has a title and
bullets. ~~Prod's parse of these replies succeeded where the offline parse (`provider=None`)
fails.~~

**Corrected 2026-12-11** (the struck sentence was false): the cause is not `provider`;
`parse_summary_output` (`schemas/summary_schema.py` 170-269) never reads it. The only path that
returns no schema for a non-empty reply is a70d26377's guard (an object opening with `"title"` and
no bullets key, lines 134-152 and 239-249), and that is what the two rows read show: no bullets,
the whole reply as raw text. `summary_schema.py` is byte-identical at a70d26377, bbafb89c0 and
`HEAD` (sha256 `b9e1a5e9…`), and a70d26377 is not in `origin/main` (`git merge-base
--is-ancestor` fails), so the old path here has that guard and main's parser has not: without it
the reply falls through to the heuristics, which give bullets. Not verified on the replies, and
prod's deployed sha was not checked. Batch 3 item 30 verifies it by parsing the 8 with
`summary_schema.py` at `a70d26377^`. These are batch 3 item 30's replies that do not parse even unsanitised. The maker leaves them
out and names them, so 0068 never touches them. The other 6 were not read one by one.

**The gate** (`scripts/measure/corpus_change_gate.py --database-url …/m0068_measure
--reply-snapshot … --snapshot prod-corpus-20261211-603528847e`; rolled back; report
`0068_summaries_from_stored_replies.gate.json`, measured_at 08:55:38Z, code de4872efb, dirty
false):

- class `full`, `rows_changed` 54, all in `content_items`;
- verify: "54 row(s) hold the whole summary, other keys unchanged";
- counts: `written` 54, `podcast_written` 26, `news_written` 28, `summary_bullets_changed` 26,
  `summary_short_changed` 6, `summary_text_changed` 6, `summary_title_changed` 0,
  `summary_changed` 28, `already_new` 0;
- `plan_sha256` `1b28d43274282309f15f6a997b040e58bffbc2ff7011c051d6a58884efa809b7`;
- `code_digest` `cd043f1eb2aaffce826172022b37cb1330e7abae645fc815892fa008c9d70d62`.
  de4872efb was rebased onto `batch-3/public` as 56a7beb3e. The digest, recomputed on
  56a7beb3e (`outcome_hook.code_digest` over the module and everything it imports;
  `digest0068.py`), is the same, so the measured code is the code there.

**Apply, second apply, undo, re-apply** (`measure_0068.sh` with `run0068.py`, through
`rows.run_migration` / `undo_migration` with no outcome hook, as 0063's step 7 did; committed
on `m0068_measure`; 08:57:16-08:57:20Z; EXIT 0). A first run of the script at 08:56 went
through `upgrade run`, whose outcome hook refused every apply ("no shipped outcome", method D5):
the outcome exists only after step 8. That run wrote nothing; it left one `undo` run with
status `refused`. The script did not stop on the refusal and ended EXIT 0; it now stops on any
step that fails.

| number | predicted | before | after apply | after second apply | after undo | after re-apply |
| --- | --- | --- | --- | --- | --- | --- |
| other 6,822 `type_attrs` md5 | unchanged | `c994daae…` | the same | the same | the same | the same |
| `served`+`title` md5 | unchanged | `b9144b88…` | the same | the same | the same | the same |
| the 54 less summary keys md5 | unchanged | `e7c4d267…` | the same | the same | the same | the same |
| the 54 `type_attrs` md5 | before at undo | `e77777cd…` | `44e88e3d…` | `44e88e3d…` | `e77777cd…` | `44e88e3d…` |
| news rows of the 11 showing JSON | 11, then 1 | 11 | 1 | 1 | 11 | 1 |
| `search_chunks` rows | 132,010 | 132,010 | 132,010 | 132,010 | 132,010 | 132,010 |
| `embeddings` rows | 769,937 | 769,937 | 769,937 | 769,937 | 769,937 | 769,937 |
| receipts for 0068 | 54, 54, **0**, 54 | 0 | 54 | 54 | **54** | **108** |
| runs | | `undo:refused` | `+dry_run:ok, apply:ok` | `+apply:refused` | `+undo:ok` | `+apply:ok` |

- **Second apply:** `RowsRefused: 0068_summaries_from_stored_replies is applied already`; nothing
  written.
- **Undo:** run 18 restored 54 rows; the 54 rows' md5 is byte-equal to before.
- **Receipts, a miss:** section 4 predicted undo "consumes" the receipts (0 after undo, 54 after
  re-apply). Measured, the runner keeps them: 54 after undo, 108 after the re-apply. The
  implementer read `upgrade/rows.py` ~1306-1400 as reading them only; I have not read it. The rows are as predicted; the receipt
  count is not.

**Search.** The apply writes no embeddings, as predicted:

- before and after the apply, the 36 changing docs hold the old `text_hash` (30 bullets,
  6 shorts) and 0 the new; the 191 unchanged docs hold theirs; the 26 items have 26
  fingerprint rows;
- the text the nightly will embed, hashed from the applied rows (`new_hash_check.sql`), equals
  the expected new hash for 36 of 36 docs.

The nightly's re-embed itself is section 11's check, after the prod apply.

**DERIVED SURFACES.**

- Search docs (`embeddings`, `index_fingerprints`): stale until the first nightly after the
  apply, by the database session's call (b); section 11 checks it.
- News summaries: not indexed.
- Catalog, digest and og cards: read `type_attrs` at read time
  (`server/catalog_rows.py:93-95`, `corpus_digest.py:212-232`, `og/build.py:509-512`); nothing
  to rebuild.
- `item_cards.summary_bullets`: dropped in `corpus_0027`.
- Enrichers reading the summary keys: none found by grep in `enrichment/`.
- Not checked: `item_sidecars`' contents; any cache in front of the catalog and digest.

**The copy now:** `m0068_measure` has 0068 applied (run 19). It is deleted after step 8, with the
dump.

## 8. Verdict

Review budget: minutes 5, tokens 40000.

**The builder's verdict** (2026-12-11T09:17, before the read): GO WITH CONDITIONS.

- Every row number in section 4 is met on the gate and the measure runs. There are two misses,
  each with its cause in section 7, and neither moves a row: receipts are kept at undo (54, then
  108, against 0 and 54 predicted), and 9 rows equal neither path, against 1.
- The local gate, in place of `make ci-fast` by the database session's call of 2026-12-11 (no
  full local suite on the X3, which hosts the CI runners): `make gates-changed
  SINCE=origin/batch-3/public` over the 9 unpushed files at 886876418. black, isort, flake8,
  mypy, bandit, docstrings, test-policy, markdownlint and docs PASS; pytest `1 failed, 3479
  passed, 91 skipped` in 8 min 53 s. The one failure is the landing check, which refuses 0068 until
  this section holds a GO (`0068: step 8: not done`). Log: this session's scratchpad
  `gates_0068.log`. An earlier `make ci-fast` was stopped by me in its security step, before any
  test ran; it had passed format-check, lint, lint-markdown, doc structure, llms.txt and mypy.
- Conditions:
  1. The reply snapshot is re-made from Langfuse right before the prod apply (decision of
     2026-12-11), and the prod apply runs only with the outcome hook's plan diff read: the
     nightlies between now and then add items and may rewrite rows.
  2. Section 11's search check passes after the first nightly following the apply; until then
     the record says "applied, search pending".
  3. `item:news_article:00d1f2e9bc809acf5907` stays raw JSON; whether and how to fix it is the
     operator's call, outside 0068. Decided 2026-12-11: the row stays raw JSON, and readers see the
     item as title and link only, by a read-time rule in `news_items.served_item` (a stored
     summary starting with `{` is not served). See condition 3 below.

**The read** (2026-12-11, a fresh agent: reviewer, Sonnet; not the builder, not a step-5 reader,
not resumed; launched with 5 minutes and 40,000 tokens; inputs as file paths: the record at
7aaf9340b, the gate report, the method's §4a, the local-gate log; it ran nothing and queried no
database). The harness measured 32 s and 48,564 tokens: over the token budget by 8,564, under the
minutes. Its block, verbatim except that the worktree's absolute path prefix is cut from the
file paths:

```text
REVIEW 0068_summaries_from_stored_replies  2026-12-11  commit 7aaf9340b  reviewer sonnet (fresh)  minutes 5
INPUTS READ: docs/changes/0068_summaries_from_stored_replies.md (sections 4-8 and Not covered in full; sections 1-3 only as lean-ctx-compressed excerpts); docs/changes/0068_summaries_from_stored_replies.gate.json (all top-level keys, plan entries 1-2); docs/guides/CORPUS_CHANGE_METHOD.md lines 259-340; gates_0068.log (grep of PASS/FAIL/pytest lines and the one failure). docs/wip/0068-measure/ not opened; no section 7 row needed it.
PREDICTION vs GATE: 14 rows, 12 equal; differs: (1) receipts after undo: predicted 0 (then 54 after re-apply) / measured 54 (then 108) / cause in record: "the runner keeps them", but the builder says he has not read rows.py, so the cause is an observation and not a diagnosis / NOT accepted as explained, accepted as non-blocking because the 54 rows are byte-equal after undo; (2) rows equal to neither path: predicted 1 / measured 9 (the snapshot maker omits them) / cause in record: the offline parse (provider=None) fails on 8 replies that prod's parse handled, 2 of the 8 read key by key, 6 not read / accepted, since the maker names them and 0068 never touches them. The 12 equal rows: 54 written, 26 podcast, 28 news, bullets 26, short 6, text 6, title 0, already_new 0, news raw 11 to 1, other-6,822 md5, served+title md5, and the 54 rows' rest-keys md5. Search docs (36 of 36 new-hash match, 191 unchanged) and search_chunks / embeddings counts were also recorded as met.
REQUIRED ITEMS: segment per verdict n/a (a migration on rows, no frozen list or verdicts file; gate verdicts_sha256 null); refusals 0 on the snapshot, listed (guard cases in section 4 revision 1, 7 fixtures tested in section 6; omissions listed in section 7: 3,714 paths equal, 16 no row, 1 already new, 9 neither); code clean de4872efb (gate code.dirty false), and the record says it was rebased as 56a7beb3e with the code_digest recomputed as unchanged, but the commit under review is 7aaf9340b and the record does not state the digest at that sha; undo recorded (run 18, 54 rows byte-equal, md5 e77777cd... to e77777cd...); second apply recorded (RowsRefused "applied already", nothing written); census vs gate tables equal (content_items 54 against rows_changed_by_table {"content_items": 54}; the derived-surface list covers the search docs, catalog/digest/og, item_cards and enrichers, and names item_sidecars and caches as not checked); not-covered present (8 items, with the unread 6 "neither" rows, the unmeasured re-embed, the unchecked sidecars/caches, and the 3,098 no-reply items); ci-fast log replaced by the local gates-changed log, taken at 886876418 and not at 7aaf9340b: black, isort, flake8, mypy, bandit, docstrings, test-policy, markdownlint and docs PASS; pytest "1 failed, 3479 passed, 91 skipped"; the one failure is test_every_registered_migration_under_the_regime_is_allowed_to_land, which asserts ['0068_summar...H CONDITIONS'] == [], i.e. the landing check that wants a recorded GO (the record explains it as the step-8 gate, which this review resolves). Full unit suite not run locally, stated in Not covered.
AFTER-STATE READ: 0 changed voices read (a row migration with no voices; the record holds no per-row before/after excerpt, only lengths and counts, and I did not open the snapshot data); 0 right, 0 wrong; spot checks 4 of 4 pass: step-5 reviewer 3's four notes (full hashes, old parse step pinned by file hash, scripts moved into docs/wip/0068-measure/, 24/16 vs 26/18 explained as 5 items new in the nightly) are each answered in section 4. Reviewers 1 and 2 (REVISE) are answered by revisions 1 and 2. I did not see a spot check that reads a served summary string.
OPEN CALLS: (1) Condition 1, re-make the reply snapshot at prod time and read the outcome hook's plan diff: accept, and it has to bind, since the 9 "neither" rows may grow at prod apply and the guard refuses on a changed row. (2) Condition 2, section 11 search check 36 of 36 after the first nightly: accept; the measure shows the 36 new hashes equal what the nightly will embed. (3) Condition 3, item:news_article:00d1f2e9bc809acf5907 stays raw JSON, the operator's call: accept as outside 0068. (4) Miss 1, receipts kept at undo (54, then 108): accept for the landing, but the cause is unread; before the prod apply someone should read rows.py ~1306-1400 so that a later undo of a twice-applied migration is known to be right. (5) Miss 2, 9 neither rows against 1: accept; 6 of the 8 extras are unread, listed in Not covered.
DOUBTED NUMBER: (a) The no-reply count: 478 in section 2 and 531 in section 4 are not reconciled, and the record says it does not know why the count rose; one re-measure by the builder: re-run noreply.sql on the measure copy, if the operator wants the figure fixed. (b) Section 4 says "a further 15 news replies match no row", section 7 lists "no row 16" in the maker's omissions; the difference is unexplained, and one re-read of the manifest's omission reasons settles it. Neither moves a gating row. (c) The digest at 7aaf9340b is not in the record, only at 56a7beb3e; if the shipped sha differs from 56a7beb3e on module code, the recorded digest is not the shipped one: one re-run of digest0068.py at 7aaf9340b settles it.
VERDICT: GO WITH CONDITIONS  Every promised row matches the gate and the measure, undo and second apply are recorded, and the two misses do not move a row; the conditions are the builder's three, plus the recorded receipts cause (read rows.py) and the digest at the shipping sha 7aaf9340b.
```

Its added conditions and doubts, each answered by the builder after the read:

- **The receipts cause, read** (open call 4): `undo_migration` (`upgrade/rows.py` 1286-1390 at
  7aaf9340b) selects the receipts of the ledger's last run only (`migration_receipts.c.run_id ==
  row.last_run_id`, line 1307), restores from them, sets the ledger `undone` (line 1348), and
  deletes no receipt. So an undo after a re-apply restores from the second apply's 54 receipts,
  not all 108: a twice-applied migration undoes correctly.

  Added 2026-12-11: this is the design, not an accident of the code. RFC-135 (lines 166-167):
  "An undone run's receipts stay, as the audit trail; nothing reads them after the undo, and
  nothing prunes them (database's ruling, 2026-12-03)." So section 4's "receipts consumed" was a
  wrong prediction, not a fault of the runner. A test now runs apply, undo, apply, undo:
  `tests/unit/podcast_scraper/upgrade/test_rows.py::test_a_second_undo_restores_from_the_second_apply_and_the_first_receipts_stay`.
  It asserts that each undo restores the rows byte for byte, that each restores from its own
  apply's 3 receipts with both applies' receipts kept, and that a third undo is refused. It passes
  on the code as it is. A mutant (undo reading every receipt) was not run: the change gate hook
  refuses an edit to `rows.py` without a record listing it.
- **The digest at 7aaf9340b** (doubt c): `digest0068.py` there gives
  `cd043f1eb2aaffce826172022b37cb1330e7abae645fc815892fa008c9d70d62`, the gate report's.
- **15 against 16** (doubt b): the manifest's 16 "no row" omissions are the 15 news replies and
  one Langfuse trace named `None` (`norow_split.py`).
- **478 against 531** (doubt a): left as recorded in section 4. 531 is re-measured by the
  fixed `noreply.sql` (15 replies match no row, as stated), and 478's inputs are not kept.

- **Correction to the review's premise** (2026-12-11): the review above accepted the 9 "neither"
  rows on the cause "the offline parse (provider=None) fails". That cause was false (section 7,
  corrected). The acceptance stands, since 0068 omits those rows by name and never touches them,
  but its stated cause does not. CORRECTIONS SENT: database, as the reviewer's channel,
  2026-12-11.

Verdict: GO WITH CONDITIONS

- **Condition 1:** the reply snapshot re-made from Langfuse right before the prod apply, and the
  outcome hook's plan diff read at that apply.
- **Condition 2:** section 11's search check, 36 of 36, after the first nightly following the
  apply; "applied, search pending" until then.
- **Condition 3:** `item:news_article:00d1f2e9bc809acf5907` stays raw JSON, the operator's call.
  The operator's choice (2026-12-11, through database): a one-row write from its stored reply if
  simple, else hide it. Not simple:
  - its reply is not kept (the snapshot omits it, "row equals neither path", and the census pull
    was deleted);
  - a write needs its own record;
  - a reply today's parser fails gives `_failed_block`, which is longer raw JSON.

  So it is hidden at read time: `news_items._prose` serves no summary when the stored one starts
  with `{`. The row is unchanged, `serveable` stays `summary`, and the "news rows still showing
  raw JSON" count in section 7 (a row count) is still 1. On m0068_measure 11 served news rows
  match the rule today. 10 of them are among 0068's 54, so after 0068 the rule hides this one
  item.

**Step 8, batch 3's lock rehearsal on rhx (2026-12-19).** The gate re-run on rhx at
`rehearsal/batch-3-lock` 188ca3b00 (revision 4; clean tree; 10:16:51Z; rolled back). rhx is a
restore of prod's 2026-12-18 dump, taken to corpus_0037 by the chain's step 0. The reply snapshot
was the one of section 7.

- Class `full`, `rows_changed` 54 (all `content_items`).
- `plan_sha256` `1b28d432…`: written 54 (26 podcast, 28 news), bullets 26, short 6, text 6, news
  summary 28, already_new 0. Every integer equals section 7 and the run sheet's §3.1.
- `applied_before` is 0055, 0063, 0066; verify ok.
- Code digest `4937406f2ae5…`.

A fresh reader (sonnet reviewer, launched by Public) read the record, the gate report and
188ca3b00.

- Revision 4's spot checks, its findings:
  - the `registry.py` diff is +26 lines, with no deletions;
  - no migration module or outcome changed;
  - `25 passed` over the registry, order and extension tests;
  - `check_landing` lists exactly 11 ids.
- 0068's unit tests: `67 passed`. Its 15 database-backed tests it could not run without a test
  database: its condition 1. Public then ran them with 0077's on the test database
  (`PODCAST_TEST_DATABASE_URL`, port 32825): `32 passed`, exit 0. Condition 1 is met.
- It judged the 12-11 reply snapshot no reason to hold the rehearsal: the gate tests the code.
  At the real lock the snapshot is re-made and the plan diff read (record condition 1).
- Not checked by it: `upgrade list`, any database content, the ids and versions of 0070 to 0081
  independently.

Verdict: GO WITH CONDITIONS

- **C1** 0068's 15 database-backed tests pass before the lock PR merges (met 2026-12-19:
  `32 passed` with 0077's, above).
- **C2** The outcome is rebuilt at the real lock from the gate on the fresh prod dump (run sheet
  §2 item 3).
- **C3** The reply snapshot is re-made at the real lock and the outcome hook's plan diff read
  there (record condition 1).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, the encrypted file's sha256 `2661f7e2…`, brought to
corpus_0038 and nothing applied after 0066), from the lock at 4a0c6e080 (clean tree), with the rhx
reply snapshot, 23:11:12Z, rolled back: class `full`, `rows_changed` 54, `plan_sha256`
`1b28d432…`, all equal to §7; `code_digest` `ac154a04…`. `upgrade/outcomes/0068_summaries_from_stored_replies.json`,
outcome c62c8a671a0d55478653a5504a6ad750b84a706e6cbe53c8d84895c1081ec7e5. It replaces outcome
b2a2ecfe.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0068_summaries_from_stored_replies` on the rhx gate report above.
`upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome
b2a2ecfe22744e1d0a9ff3ece11503ecb0d16e6a15a4f2eef7b25f52f8ef1bb4. It replaces outcome 04f10964.

**Outcome, superseded (2026-12-15, re-measured after merging b3/fable-round into batch-3/public, 2b98d1a04):**
the merge (#2778) moved the code digest to
`077555c8db8a86bfd3334bc6244fc033544d01a932b3306da8fa85d11095fa48` through 0068's import closure;
the module itself is unchanged. Re-measured by Public as the merge's step:

- **Where:** a temporary detached checkout of 2b98d1a04: `git status --porcelain` printed 0 lines
  before and after, the import path was its own `src`, and it was removed after the run.
- **The copy:** `m0068_m3`, a `CREATE DATABASE … TEMPLATE m0068_measure` copy brought to head by
  `db upgrade --plane player` from the checkout (`corpus_0035`, `corpus_0036`, `corpus_0037`
  applied). m0068_measure itself is not written.
- **The gate:** the same command and reply snapshot as below, on `m0068_m3` (19:46:18Z; EXIT 0):
  class `full`, `rows_changed` 54. Against the 16:21:24Z report, 4 of 23 keys differ: `clone`,
  `code` (2b98d1a04, dirty false), `code_digest` and `measured_at`. `plan_sha256` (`1b28d432…`),
  `rows_changed`, the class and verify are equal.
- `upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome
  04f1096430619ea2542c3aaa07966bff4d46001ad20b17599cc9505fe1efc8aa. It replaces outcome 649f1285.

**Outcome, superseded (2026-12-15, re-measured at batch-3/public f6e76fa2e):** the code digest moved again,
to `04dcedaa0eb8e0ef9f54d83474bc6d67bf5867ab217a35af4866169f96d80008`, through commits in 0068's
import closure since da450b07c (`m0068_summaries_from_stored_replies.py` itself is unchanged since
then); batch-3/public's test-unit called the outcome stale (`test_change_gate.py`). Re-measured by
Public under batch 3 item e:

- **Where:** a temporary detached checkout of f6e76fa2e (`git worktree add --detach`), so the
  stamp is a clean tree: `git status --porcelain` printed 0 lines before and after the run, and
  the import path was the checkout's own `src`. It was removed after the run (`git worktree
  remove`). The usual checkout holds untracked WIP folders that are not this measure's.
- **The copy:** `m0068_m2`, a `CREATE DATABASE … TEMPLATE m0068_measure` copy (0068 undone there,
  run 20), brought to head by `db upgrade --plane player` from the checkout: `corpus_0035`,
  `corpus_0036` and `corpus_0037` applied, the steps prod takes at batch 3's deploy before 0068.
  m0068_measure itself is not written.
- **The gate:** `scripts/measure/corpus_change_gate.py --migration 0068_summaries_from_stored_replies
  --database-url …/m0068_m2 --reply-snapshot …/0068-reply-snapshot --snapshot
  prod-corpus-20261211-603528847e` (same reply snapshot, rolled back; 16:21:24Z; EXIT 0):
  class `full`, `rows_changed` 54. Against the 09:20:04Z report, 4 of 23 keys differ: `clone`
  (`m0068_m2`), `code` (f6e76fa2e, dirty false), `code_digest` and `measured_at`. `plan_sha256`
  (`1b28d432…`), `rows_changed`, the class and verify ("54 row(s) hold the whole summary, other
  keys unchanged") are equal.
- `upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome
  649f1285b5f6c46d6f74f8246cb07506b505a392831fdb05128e8dc68ed5cfc0. It replaces outcome
  357125c4. A later commit into the import closure makes it stale again; item e re-measures it at
  the end of the batch if so.

**Outcome, superseded (2026-12-11, re-measured after the rebase onto `batch-3/public` 79d00ee22):**
79d00ee22 (`db/projections.py`, batch 3 item 41) is in 0068's import closure, so the code digest
moved to `50e5f0194a8daa18002b12af905b69b4a9668caf62859450c7a4467c0cc37bfd`. The landing test
called the outcome below stale, as it should. On `m0068_measure`, 0068 was undone (run 20, 54
rows restored), and the gate re-run at da450b07c (clean tree, 09:20:04Z, same reply snapshot,
rolled back). Against the 08:55:38Z report, 3 of 23 keys differ: `code`, `code_digest`,
`measured_at`. `plan_sha256` (`1b28d432…`) and `rows_changed` (54) are equal (`gate_diff.py`).
`upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome
357125c4b7a0cc53eac0311d65fee5eef045fa8f8027025754c9a53bd57f30c1. It replaces outcome ac398beb.

**Outcome, superseded (2026-12-11, before the rebase):** `scripts/measure/build_outcome.py --migration
0068_summaries_from_stored_replies` on the gate report measured at de4872efb (clean tree,
08:55:38Z; code digest `cd043f1eb2aaffce826172022b37cb1330e7abae645fc815892fa008c9d70d62`, the
same at 56a7beb3e and 7aaf9340b), on `m0068_measure` with the reply snapshot of section 7, rolled
back. `upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome
ac398beb25c566cf8f2b2d61393c2766293f0ebc79709be9e399d28cfa37a484. The prod apply re-makes the
reply snapshot (condition 1), so its plan will differ from this one by the items the nightlies
add or rewrite; the outcome hook's plan diff names each difference for acceptance at step 10.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 5ecf0768a (clean trees), 2026-12-20T15:39:32Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 54, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome d17452aa414de8688032aafaff129862ca31da7150322c6b0123dc5597af49ba. It replaces outcome c62c8a67.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 5fd3d0928 (clean trees), 2026-12-21T09:33:03Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 54, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome 2b895abecc97e74e912b52820cc1bbc7de3a49e16babb61d2c9a9522a66f7dc1. It replaces outcome d17452aa.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 2dd65d777 (clean trees), 2026-12-21T15:13:06Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 54, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0068_summaries_from_stored_replies.json`, outcome 7040f4bfb622236b127b70ad3e1e99be6301dc9b7f3bf4b17fada1865bdf7694. It replaces outcome 2b895abe.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

The runbook for prod (written 2026-12-11 by the builder; prod runs it, as it ran 0063's). The
operator's go for the apply is separate and comes first (database's decision 2, 2026-12-10:
"Running it on prod is a separate go, after batch 3 deploys").

**Pre-flight: the outcome hook refuses the apply unless all of these hold** (`upgrade/rows.py`
`prepare_regime`, 909-945):

- prod runs the release whose code digest equals the shipped outcome's (the lock's re-measure);
- prod's applied set equals the outcome's `applied_before`: `0055_seed_embeddings_from_lance`,
  `0063_podcasting_tags`, `0066_topic_ids_one_per_label`;
- 0068 is the first pending migration.

**1. The reply snapshot (condition 1).** Made again from Langfuse just before the apply, not the
measured copy (unlike 0063's frozen feed copy): the replies a nightly adds are the evidence for
rows the nightly wrote, and the guard below refuses a row that matches no reply.

```text
PODCAST_DATABASE_CORPUS_RO_URL=<corpus_ro> \
  python -m podcast_scraper.cli upgrade reply-snapshot --replies <pull.jsonl> --out <dir>
```

`<pull.jsonl>` is the Langfuse pull of every `summarization` generation
(`docs/wip/0068-measure/lf_census_pull_since.py` with its start set to 2026-10-01), run on the
mini. The command writes the manifest with each omitted item and its reason.

**2. The dry run.** As `migrator`, with the corpus lease:

```text
python -m podcast_scraper.cli upgrade run --database --dry-run --reply-snapshot <dir>
```

Expect it to stop with `PlanStopped` (exit 4), listing every difference from the clone's plan.
The diff is also kept on the refused run's row (`migration_runs.result.plan_diff`). Each entry
must be one of these, by item, or the apply does not go ahead:

- `prod_only`: an item new since the 2026-12-11 dump whose latest reply matches the old path;
- `differs`, `inputs_sha256` only: a row a nightly rewrote after the dump, which still holds the
  old path's output;
- `clone_only`: an item the dump's plan held that prod's no longer does. Its cause must be named:
  a reply that changed, or a nightly that rewrote the row with the new parse ("already new").

The guard refuses the whole run if any row equals neither path (`RowsRefused`). That is a stop
too: name the items and bring them to the operator. They are not made to fit.

**3. The accept file.** A JSON file with `migration` (`0068_summaries_from_stored_replies`),
`outcome_sha256` (the shipped outcome's), `operator_go` (date and words), and `entries`. Each
entry carries the diff's `meta`, `kind` and `fields`, plus a `cause` (`outcome_hook.check_accept`
297-314). The operator gives the go on the listed entries.

**4. The apply:**

```text
python -m podcast_scraper.cli upgrade run --database --reply-snapshot <dir> \
  --accept-plan-diff <accept.json>
```

It applies only if prod's plan still differs exactly as accepted.

**5. Condition 3:** `item:news_article:00d1f2e9bc809acf5907` stays raw JSON (the operator's call);
0068 does not touch it. Readers see it as title and link only, by the read-time rule in
`news_items.served_item`, shipped with the release, not with this apply.

**Then write these lines here** (the landing check reads them, `quality/change_gate.py` 406-426):

```text
Applied on prod: YYYY-MM-DD HH:MM:SSZ, release <sha>, migration run <n> ok.
Operator go: YYYY-MM-DD HH:MM:SSZ
Outcome sha256: <the shipped outcome's 64 hex>
Accept sha256: <sha256 of the accept file>
Module sha256: <sha256 of m0068_summaries_from_stored_replies.py>
```

**Undo**, if needed: `upgrade undo --migration 0068_summaries_from_stored_replies`. It restores
the rows from this apply's receipts alone, refuses if any row changed since, and keeps the receipts
(section 8, open call 4).

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 08:18:40Z to 08:18:51Z, release b87eef2, migration run 14 ok, verify ok, 54 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: 7040f4bfb622236b127b70ad3e1e99be6301dc9b7f3bf4b17fada1865bdf7694
Module sha256: b00019b8051d7b3e4f5c9cbb43f74642555644578497bb125611bb83a2804e1c

## 11. After apply / deploy

**Condition 2, after the first nightly following the apply** (read-only, as `corpus_ro`):

```text
psql "$CORPUS_RO_URL" -v run=<the apply's migration run id> \
  -f docs/wip/0068-measure/search_after_nightly.sql
```

It takes the podcast items from the apply run's receipts and hashes each search doc's text from
the row as it is now: one `summary` doc per bullet and one `summary_short`. It then compares
each with `embeddings.text_hash`. It passes when `current` equals `docs`, and the second
statement names any doc that fails (`no row` or `stale`). Until it passes, the state is
"applied, search pending".

Tried on `m0068_measure` (2026-12-11, 0068 undone, so read against apply run 19's receipts):

- the check gave `26 | 227 | 227 | 227` (items, docs, docs with a row, current), the section 4
  shape;
- with one bullet of one of the 26 changed inside a rolled-back transaction, it gave `226` and
  named `summary | 1897475d-9b60-447d-ba9b-79aa09f59551#b0 | stale`.

The 36 changing docs are among the 227; after the apply and before the nightly they read stale,
which is expected.

On prod on 2026-12-22: the apply run ok and its verify_rows ok (migration_runs.result.verify), and the shipped outcome sha256 equals the one the run was stamped with.

The lock's after-measures on prod, 2026-12-22 (the run sheet; prod's values, relayed by the database
session):

- **Identity step (run sheet 3.12c), 13:47:47Z to 14:08:52Z:** build 16 published, 119,949
  clusters, 132 canonicals moved, twin repairs 0, `write_plan` 115.5 s, total 1,257.5 s;
  projections build 33. The dry build had counted 110 moves; the other 22 are members created
  after build 8, and each one's live canonical equals the dry build's target.
- **Section 4 step 1, the incremental index, 14:51:19Z to 16:38:16Z:** exit 0, peak memory 2.73
  GiB of 6 GiB. An earlier start at 14:20:51Z exited 2 on a command-line flag and wrote nothing.
  `check-corpus` PASS 37 of 37, `natural_id_refs` PASS.
- **Section 4 step 2:** the feeds spec 33ea4273; `enrich` 16:41:09Z to 16:53:01Z, status ok,
  566.6 s (`insight_density` and `insight_sentiment` 662 of 662, `guest_coappearance` and
  `grounding_rate` 1 of 1); projections build 34; `corpus_revision` 2874; `config_hosts_feeds` 1.
  A dry identity build after it: 0 moves, rolled back. The identity step after it: inputs
  unchanged, build 16 stays, twin repairs 0.
- **Run sheet 3.13 spot checks:** pass on build 16. Two wrong merges are known (squire with
  square; one canonical of kominers) and are batch 4's item 68.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

## 12. Retrospective

_TODO_

## Not covered

- **The old path's parser** (corrected 2026-12-11; this item used to say `provider=None`, which
  was false): the old path parses with today's `summary_schema.py`, which has a70d26377's guard,
  and origin/main has not. For the 54 the old path reproduces prod's rows on every key, so the
  guard did not fire on them. For the 8 extra "neither" replies it is the candidate cause
  (section 7), not verified on the replies. 0068 leaves those rows alone; batch 3 item 30 reads
  them. Prod's deployed sha was not checked.
- **`old_summary`'s docstring is wrong** and is left as it is: it says "the summary block the
  pipeline stored from `reply` before 335212d0b". What it computes is bbafb89c0's sanitiser,
  then today's parser, which equals what prod stored only where a70d26377's guard does not fire.
  Correcting it changes the migration's code after its measurement, which the change gate takes
  as a revision (a new prediction and acceptance), so it is not changed in this record.
- **6 of the 8 extra "neither" rows** were not read one by one; 2 were (section 7).
- **The search re-embed** is not measured: no index build ran on the copy. Section 11 reads it on
  prod after the nightly.
- **`item_sidecars`** contents and any cache in front of the catalog and digest were not checked
  for summary text.
- **The reply snapshot at prod time** will differ from the measured one: new items, and rows the
  nightly rewrites. The guard refuses on any row equal to neither path; the counts at the prod
  apply are compared by the outcome hook's plan diff, not predicted here.
- **3,098 items with no stored reply** (2,567 podcast, 531 news) are not reachable from stored
  evidence: whether their summaries are cut is unknown.
- **`upgrade reply-snapshot`** ran once, on the measure copy; it has no automated test of its
  command line.
- **Full unit suite:** not run locally, by the database session's call; CI runs it at the lock.

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `src/podcast_scraper/upgrade/outcomes/0068_summaries_from_stored_replies.json`: sha256 `a4ace97ba710241bf8d76837e682242a5033933775bffc6e7434d1d417bd228e`.
