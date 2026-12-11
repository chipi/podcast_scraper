---
id: 0068_summaries_from_stored_replies
class: full
status: open
issue: none (the operator opens issues; batch 3 item 9, finding 3 revised, 2026-12-10)
touches:
  - src/podcast_scraper/upgrade/migrations/m0068_summaries_from_stored_replies.py
  - src/podcast_scraper/upgrade/cli_handlers.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0068: summaries the reply sanitiser cut, rebuilt from each item's own stored reply

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. The operator's
decisions, 2026-12-10, relayed by the database session:

- **D1:** Langfuse's stored summarization replies count as stored evidence for this fix.
- **D2:** the sanitiser moves after parsing. Done in 335212d0b; it is the cause fix this record
  cites.
- Prod runs the migration after batch 3 deploys, on the operator's go.

## 1. Intake

- **The finding.** `docs/wip/changes/0067_summary_from_stored_text.md`, Withdrawn and section 2:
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
    scratchpad. It is deleted once the snapshot directory exists.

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
| podcast rows already whole | 1 (`https://iono.fm/e/1735760`) |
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
   the census's lengths `https://iono.fm/e/1737636` (bullet 7: 3), `gid://art19-…` (bullet 4:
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

- **`https://iono.fm/e/1735760`:** its row already holds the whole bullets (already new; not in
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
| already new | 1 (`https://iono.fm/e/1735760`) |
| row equals neither path | 9 |

**A miss against the prediction:** section 4 named one row equal to neither path; there are 9.
The other 8 lie outside the census's 112. Two read key by key (`neither_one.py`):
`01a15a63-…`, `https://iono.fm/e/1731812`. Both paths give no bullets on their reply and fall
back to the whole reply as raw text (about 2,000 characters), while prod's row has a title and
bullets. Prod's parse of these replies succeeded where the offline parse (`provider=None`) fails.
These are batch 3 item 30's replies that do not parse even unsanitised. The maker leaves them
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
     operator's call, outside 0068.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- **`provider=None`.** The offline parse runs with `provider=None`; prod parsed with its vLLM
  provider. For the 54 the old path reproduces prod's rows on every key, which shows the two
  agree there. For the 8 replies that the offline parse cannot parse, they do not agree, and 0068
  leaves those rows alone. Why prod's parse succeeded on them is batch 3 item 30, not read here.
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
