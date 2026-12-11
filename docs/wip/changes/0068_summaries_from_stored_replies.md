---
id: 0068_summaries_from_stored_replies
class: full
status: open
issue: none (the operator opens issues; batch 3 item 9, finding 3 revised, 2026-12-10)
touches:
  - src/podcast_scraper/upgrade/migrations/m0068_summaries_from_stored_replies.py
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

_TODO_ (a baseline on the measurement snapshot, once one is chosen: section 7)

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

Computed by `predict_0068.py` (scratchpad) from the census and the snapshot's rows:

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
- **3,083 items with no stored reply:** 2,567 podcast (3,844 less 1,277) and 516 news (3,032
  less 2,516). This assumes each Langfuse trace name is its item's natural id, which held for all
  112 census items. The evidence is missing, and they stop here.

What must not move: any row outside the 54; any key outside the four podcast keys and the news
`summary`; `search_chunks` (transcripts only); any item's `served` or `title`.

Its own numbers: one migration, 0068, at 2.8.18, after 0063 in the registry.

## 5. Acceptance

_TODO_

## 6. Build

_TODO_

## 7. Measure

_TODO_

## 8. Verdict

_TODO_

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

_TODO_
