---
id: 0078_news_items_source_title
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 25, milestone 1, 2026-12-12)
touches:
  - src/podcast_scraper/upgrade/migrations/m0078_news_items_source_title.py
  - src/podcast_scraper/upgrade/lists/0078_news_items_source_title.json
  - tests/integration/upgrade/test_m0078_news_items_source_title.py
  - tests/unit/podcast_scraper/db/test_no_read_bypasses_served.py
---

# 0078: each news item states its source's stored title

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Registered at the lock,
after 0077 (`to_version` 2.8.28); `upgrade/registry.py` is not edited here. The run is
`upgrade run --database`, on the operator's go. Prod fixes come from stored evidence (rung 2): the
right value is the source row's own title, already stored.

## 1. Intake

- **The finding.** The Workbench walk's pass 3, finding 8 (`docs/wip/WORKBENCH-WALK-BATCH3.md`,
  9dfb930a1): source 98 (Hacker News, `source:a8c3140f4b866cb9bc76`, feed `hn.algolia.com`,
  transport hn) titled `attentionshoppers.net`, the host of one of its links. Proposed fix: a row
  fix from stored evidence. "Prod not checked."
- **Prod checked (ingestion, 2026-12-12), read-only on `c_mv_b`** (`m0068_measure`, prod's state
  after the 2026-12-11 nightly, with 0068-0077 and both builds applied):
  - `sources.title` is right on prod. Source 98 is `Hacker News` (`updated_at` 2026-12-11
    03:45Z), and all 20 news sources hold their publisher's name. The walk's title came from its
    own database, imported by older code.
  - Item rows are wrong. Of source 98's 352 items, 331 (created 2026-12-08 14:34Z to 2026-12-10
    09:14Z) store an article host as `source_attrs.title`: `github.com` 44, `openai.com` 4,
    `arxiv.org` 4, and 263 more hosts. The 21 created 2026-12-11 03:45-03:50Z store
    `Hacker News`.
- **Cause.** Before 2026-12-11 the writer titled a news item's source from the item's own link host.
  Today `corpus_rows._source_title` (`db/corpus_rows.py:155-167`) gives the registry's publisher
  name, or `None`, and never the item's publisher or URL host. A source the registry does not name
  gets its own feed host once, at row creation (`unregistered_source_title`, `:170-177`). Items
  written since 2026-12-11 are right, so the set is closed.
- **Database's ruling, 2026-12-12.** The target is the items' `source_attrs.title`, as 0078 after
  0077, in batch 3. Rung 1 was considered and refused: `catalog_rows.py` could read a news item's
  feed title from its source row, but that changes what `feed_title` means for every source
  (an item keeps its show's attributes as at ingest), and it leaves the latent `merge_source`
  flip. The rule is general; the prediction is the measured id list, and a different set at the
  lock stops the run.

## 2. Outcome and baseline

- **Not visible (corrected 2026-12-12, section 7).** A first draft said the catalog shows these
  items' show as `github.com` and so on. That was wrong. The catalog takes an item's `feed_title`
  from its own `source_attrs.title` (`server/catalog_rows.py:89`), and the episode APIs
  (`server/content_source.py:208`, `server/routes/corpus_library.py:442`), OG kickers
  (`server/og/build.py:544`, `:598`) and Studio's timeline (`NodeTimelineTab.vue:149`, `:155`)
  read the catalog. But `catalog_row` returns `None` for an item with no
  `metadata_relative_path`, and on `c_mv_b` it renders 0 of the 2,769 served news items (3,842 of
  3,842 podcast items; `rehearsal/i25_cat.py`). No other reader of an item's `source_attrs` was
  found in Public (`db/intents.py:690` feeds the catalog only), Studio (none), or Common, whose
  identity ledger reads `source_attrs.type_attrs.feed_description` and takes the feed title from
  `sources.title` (`identity/db/ledger_inputs.py:96-106`).
- **Latent, the one effect.** `corpus_writer.merge_source` (`db/corpus_writer.py:338-372`) sets a source's columns
  from its served items' `source_attrs`, newest first. Source 98's newest 12 served items say
  `Hacker News`, so its title holds. If the newer items stopped being served, it would flip to an
  article host.
- **Baseline** (`rehearsal/i25_measure.py c_mv_b`, ingestion's scratchpad): 3,032 news items; 331
  whose `source_attrs->>'title'` is distinct from their source's `sources.title`; all on source 98;
  306 served, 25 not; 266 distinct item titles; none NULL; no news source with a NULL title. The
  same 331 ids on `c_mv_base` (no chain): the chain does not touch them.

## 3. Diagnosis by loss

One cause, one source: the pre-2026-12-11 writer (section 1). No other news source has an item
whose title differs from its source's (baseline). Podcast items are outside the rule: a podcast
item states its show's title as its feed gave it at ingest, which is what the catalog means by
`feed_title` (database's ruling).

## 4. Prediction

Dated: 2026-12-12

On `c_mv_b`, which 0078 runs after (0068-0077 applied):

| Number | Predicted |
| --- | ---: |
| items the rule selects | 331 |
| of them served / not served | 306 / 25 |
| items listed in `upgrade/lists/0078_news_items_source_title.json` | 331, the same ids |
| `content_items` rows written, receipts | 331, 331 |
| rows written in any other table | 0 |
| after: news items distinct from their source's title | 0 |
| after: source 98's served items, `merge_source_attrs` title newest first | `Hacker News` |
| after: `sources` rows changed | 0 |
| corpus revision | +1 |
| undo: receipts restored, rows back to the before state | 331, all |
| after: distinct `source_attrs.title` across the 331 | 1 (`Hacker News`; before 266) |
| source 98's items the catalog renders, before and after | 0, 0 (row corrected: it said 306 to 0) |
| `content_items.updated_at` set on the 331 | 0 (as 0063; the catalog token moves by the revision) |
| source 98's 21 items created 2026-12-11: written, receipts | 0, 0 |
| other 19 news sources' 2,680 items: written | 0 |
| podcast items (3,844): written | 0 |
| `sources`: rows written, `updated_at` changed (20 news sources) | 0, 0 |
| index fingerprints changed by 0078; index rows written by it | 0; 0 |
| a run whose selection differs from the list: rows written, receipts, revision | 0, 0, +0 |
| re-apply after a full apply: refused ("applied already"); after undo and apply again, rows | refused; 331 |

- **The rule.** A `news_article` item whose `source_attrs->>'title'` is distinct from its source's
  `sources.title` (NULL counts as distinct) gets that title, and no other key of `source_attrs`
  changes. (`sources.title` is NOT NULL in the schema, so no news source lacks one.)
- **The list stops the run.** The selected set must equal the list's ids, each with the listed
  source and title. Any id missing or extra, or a different title, is refused with the ids
  (`RowsRefused`, nothing written).
- **Reached:** the 331. **Not reached:** podcast items; news items whose title already equals their
  source's (2,701).
- **Must not move:** every other key of the 331 items' `source_attrs` and every other column;
  `sources`; the search index. Index rows take `feed_title` from `sources.title`
  (`search/rows_source.py:279`, `:363-364`), and the index fingerprint hashes the rows' text, so 0
  items' fingerprints change.
- **Derived surfaces: none render the change** (section 2). The catalog cache's token holds the
  corpus revision (`server/catalog_cache.py:9-11`, `:77-82`), which the run bumps
  (`upgrade/rows.py:1070`), so it rebuilds; its news rows stay 0 either way. No refresh step is
  needed. Common's identity ledger does not read the key (`identity/db/ledger_inputs.py:96-106`).

## 5. Acceptance

A fresh reader (sonnet, `Review budget: minutes 5`, `minutes 5`), 2026-12-12, before any code:
"RESULT: additions above"; citations wrong: none (it opened every cited file:line but
`corpus_writer.py` past `:338` and `NodeTimelineTab.vue`). Its rows are in section 4 (the last ten
of the table; re-apply follows the framework: a second apply is refused, as 0071's test shows).
Its step-8 spot checks:

- The first and last of the 331 by `created_at`: `source_attrs` before and after differ in `title`
  only.
- 3 items each titled `github.com`, `openai.com`, `arxiv.org`, and 2 of the 25 unserved: `title`
  `Hacker News`, other keys byte-equal.
- 2 of the 21 items created 2026-12-11: no receipt.
- Source 98's row: `title` `Hacker News`, `updated_at` unchanged.
- The served `feed_title` of 3 episodes through the catalog, and one OG kicker (`og/build.py:544`).
- One podcast item and one item of another news source: `source_attrs.title` unchanged.
- The receipts of 2 ids against the undo.

## 6. Build

Tests first (`tests/integration/upgrade/test_m0078_news_items_source_title.py`; collection failed on
the missing module before the code), then
`src/podcast_scraper/upgrade/migrations/m0078_news_items_source_title.py` and the list
`src/podcast_scraper/upgrade/lists/0078_news_items_source_title.json` (written by
`rehearsal/i25_measure.py c_mv_b`; the `c_mv_base` list holds the same 331 entries). The tests:

- listed items get their source's title, other keys, `sources` and every other item column
  unchanged, 4 receipts, revision +1, verify ok (a NULL item title is selected);
- a selection that is not the list (an id missing, an id extra, a different title) is refused and
  writes nothing, revision +0;
- the dry run writes nothing;
- a second apply is refused; undo restores; apply again writes the same;
- the shipped list holds 331 entries, all source 98 with `Hacker News`.

`pytest` of the file: 7 passed. `black --check`, `isort --check-only`: unchanged; `flake8 --config
.flake8`: exit 0; `mypy` of the module: "Success: no issues found in 1 source file".

### Revision (2026-12-14T18:06Z, the build review: the list's hash)

The build review (database's reader batch, `build_review_0077_0080orig_lists.md` §C) found the
list sound with conditions: "No hash of the list in the record; the migration prints none, unlike
0080." This revision had no prediction and no step-5 reader before its code.

- The apply reads the list file once, parses those bytes (`parse_list`; `load_list` now wraps
  it) and ends its message with `as listed in <file> sha256 <hex>` of the same bytes. (0080
  hashes its list with a second read.)
- The shipped list's sha256: `d3fdabe55fb15b4d3d8ae895a91a2d651939210e42a6248b5f3b6f1dc5be5547`
  (`sha256sum`, 2026-12-14). The apply on prod must print this value.
- Test first, `test_the_message_names_the_sha256_of_the_list_it_applied`. Red at 18:06:07Z: the
  message ended `as listed in 0078.json` with no hash. After: the file gives `8 passed`.
- The code change moves 0078's digest. 0078 has no outcome yet, so nothing is staled.

## 7. Measure

On `c_mv_78`, a TEMPLATE copy of `c_mv_b` (`c_mv_b` itself never written), with
`rehearsal/i25_run.py`, `i25_spot.py`, `i25_cat.py` and `fpext3.py`:

| Number | Predicted (section 4) | Measured |
| --- | ---: | ---: |
| selected, written, served, sources | 331, 331, 306, 1 | 331, 331, 306, 1 |
| receipts | 331 | 331 |
| verify | ok | ok ("331 item(s) hold their source's title, other keys unchanged; 1 source(s) merge to their own title") |
| dry run: state digest changed | no | no |
| items whose `source_attrs` changed vs `c_mv_b`; equal to the list | 331; yes | 331; yes |
| of them, a key other than `title` changed | 0 | 0 |
| distinct titles across the 331 | 266 → 1 | 266 → 1 (`Hacker News` 331) |
| `sources` digest (all columns, all rows) | unchanged | unchanged |
| every item's columns and keys other than the title (incl. `updated_at`, podcasts, other sources) | unchanged | unchanged |
| corpus revision | +1 | 710 → 711 |
| index fingerprints changed vs before 0078; texts to embed | same 236; same 853 | same 236 items (identical list); 853 |
| undo: receipts restored; state digest vs before | 331; equal | 331; equal but the revision (712: the undo bumps it, `rows.py:1361`) |

Step-8 spot checks (`i25_spot.py c_mv_b c_mv_78`), each as predicted:

- first and last by `created_at` (`01cd599a81e4663d9b2c` 2026-12-08 14:34, `arxiv.org`;
  `49dac87288ed5897cd4b` 2026-12-10 09:14, `github.com`): `Hacker News`, other keys equal;
- 3 each of `github.com`, `openai.com`, `arxiv.org`, and 2 unserved (`0386d86e596acc2db46f`
  `github.com`, `0af7d0b6836d58f19586` `blesswrong.com`): `Hacker News`, other keys equal;
- 2 of the 21 created 2026-12-11 (`5085980f99ddc5d7ba29`, `9652407e7e0c585e4064`): unchanged;
- source 98: `title` `Hacker News`, `updated_at` 2026-12-11 03:45:18.271032Z, `publisher_id`
  10276, before and after;
- a podcast item (`urn:bbc:podcast:m002lzkc`, `Curious Cases`) and another news source's item
  (`3d6b9400b6a6e8988e1b`, `Al Jazeera`): unchanged;
- the catalog check found the error in section 2: the catalog renders 0 news items, before and
  after (`i25_cat.py`), so there is no `feed_title` or OG kicker to read for them.

Not measured: the receipts of 2 ids read directly (the spot script stopped at the catalog check
before it; the undo restoring all 331 to the before digest covers them); the gate report
(`scripts/measure/corpus_change_gate.py`), which runs at the lock (superseded 2026-12-19: rhx's,
below); the outcome hook's plan comparison (still not run: it runs at the apply). Builder's call: the change does what section 4 predicts and nothing else, but its only
effect is the latent one (section 2); whether that is worth a migration in batch 3 is database's
call, asked 2026-12-12.

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068 and 0070-0077 applied in registry order.

- The gate report, `0078_news_items_source_title.gate.json`, was measured 13:05:55Z at
  `rehearsal/batch-3-lock` f9989f797 on a clean tree, in a transaction rolled back on rhx itself:
  selected 331, written 331, served 306, sources 1; `rows_changed` 331, all `content_items`; verify
  ok, "331 item(s) hold their source's title, other keys unchanged; 1 source(s) merge to their own
  title"; `applied_before` 0055, 0063, 0066, 0068, 0070-0077.
- The list check passed: prod's 2026-12-18 selection is exactly the shipped list (sha256
  d3fdabe5…), so no item moved in the week since the 2026-12-11 copy.
- Every number equals the table above and run sheet §3.10.
- The lock's references: `plan_sha256`
  2f33878c0a1c88b8d1bc41023096c34756ceaddfe3bf5ae8385c4e4789fe0874, `code_digest`
  2caccc7bea59f62993780d501ae884e81aea3c87f4511f5d89f178462e21f174.
- Not measured on rhx: the index (0 fingerprints is c_mv_78's, above) and the undo.

## 8. Verdict

A fresh reader (sonnet reviewer, launched by Public, 4 minutes, 2026-12-19) read this record, the
gate report of §7 and its per-key map, the migration, its list and tests, the registry, run sheet
§3.10 and §4, and the method's step 8.

- Its findings:
  - every gate count equals §4, §7's c_mv_78 table and §3.10;
  - the list's `sha256sum` is d3fdabe5…, equal to §6, §7 and the gate's message; the module
    hashes the bytes it parses and refuses any selected/listed difference before a write;
  - `applied_before` equals the registry order with Common's 0066, 0074 and 0076;
  - `8 passed, 1 warning in 1.99s`; refusal, dry run, second apply and undo are tested;
  - all 331 plan `inputs_sha256` recompute from the per-key map ("mismatch 0");
  - no test drove `verify_rows` to False;
  - "index unchanged" rests on c_mv_78 only.

Verdict: GO WITH CONDITIONS

- **C1** A test per `verify_rows` failure branch (met:
  `test_verify_fails_naming_a_written_item_no_longer_as_written`,
  `test_verify_fails_counting_an_unlisted_news_item_that_states_another_title`,
  `test_verify_fails_naming_a_source_whose_newest_served_item_merges_another_title`;
  `11 passed, 1 warning in 2.09s` with the test DB). Not shown failing against a mutant: the change
  gate refuses an edit of the measured module. The third branch is reached only by a served item of
  the source that is not a news article, which the second check does not count.
- **C2** §7's stale "not measured" line dated, and the gate's `plan_sha256` and `code_digest`
  recorded (met: this commit).
- **C3** At the lock the apply's message names `sha256 d3fdabe5…5547`, and any "listed, not
  selected" or "selected, not listed" refusal stops the chain (run sheet §3.10, this commit).
- **C4** "Index unchanged" is labelled as measured on c_mv_78 only (run sheet §3.10, this commit).

The checks log for the committed tree: changed-file gates (`make gates-changed`) and the module's
tests, quoted in the commit; the whole-repo `make ci-fast` is left to CI (the X3 rule).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0077 applied) from the lock at b57cbc305 (clean tree), 23:52:58Z, rolled back:
class `full`, `rows_changed` 331, `plan_sha256` `2f33878c…` and verify, every key equal to §7's
report but the code, digest, time, clone and snapshot; `code_digest` `ac154a04…`.
`upgrade/outcomes/0078_news_items_source_title.json`, outcome
2c3ea8a955f4908defe2f5231f31f2fc2d18cfc514b511c311a9fbb774391197. It replaces outcome 7cd7c6ff.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0078_news_items_source_title` on the gate report of §7.
`upgrade/outcomes/0078_news_items_source_title.json`, outcome
7cd7c6ff67953c8cef60772e0faf60c2cb7ad501eb3e5978a81e3429dfe005dd. It is rebuilt at the lock from the
gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 800be8553 (clean trees), 2026-12-20T16:04:31Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 331, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0078_news_items_source_title.json`, outcome e28f861a77f2ce777582009a1cb28f296b64d0cd09414816bb7c63a052124e37. It replaces outcome 2c3ea8a9.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at f8f4653c2 (clean trees), 2026-12-21T09:59:59Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 331, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0078_news_items_source_title.json`, outcome f28cd6431185d8e55f782503c1884b3cc80d831393cb620be2f317b3a1199b1f. It replaces outcome e28f861a.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at a12797497 (clean trees), 2026-12-21T15:40:18Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 331, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0078_news_items_source_title.json`, outcome 6d62fcf272d259ab0649e32dbb14ad5f13e93091c44fb2b6ee6692a410b79d6b. It replaces outcome f28cd643.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 09:36:54Z to 09:37:07Z, release b87eef2, migration run 43 ok, verify ok, 331 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: 6d62fcf272d259ab0649e32dbb14ad5f13e93091c44fb2b6ee6692a410b79d6b
Module sha256: f40bc829afee71febd9cd999168be7907ab0026eed80c66b386dc21e09f6a738

## 11. After apply / deploy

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

- Prod's own state at the lock: measured on the 2026-12-11 copy, and gated on rhx (the 2026-12-18
  dump, 2026-12-19), not on prod at the apply. The list check stops the run if the lock's set
  differs.
- Whether prod's publisher registry names source 98: the 2026-12-11 items' `Hacker News` says it
  does, but the registry file was not read.
- The walk's own database (`attentionshoppers.net`) is not prod and is not fixed by this record.
