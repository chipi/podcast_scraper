---
id: a6_date_unverified_flag
class: full
status: open
issue: batch 4 item A6 (D8, item 67 5g)
touches:
  - src/podcast_scraper/insight_dates.py
  - src/podcast_scraper/db/intents.py
  - src/podcast_scraper/db/artifacts_from_rows.py
  - src/podcast_scraper/search/corpus_search.py
  - src/podcast_scraper/search/cli_handlers.py
  - src/podcast_scraper/search/capability.py
  - src/podcast_scraper/server/routes/search.py
  - src/podcast_scraper/server/schemas.py
---

# a6_date_unverified_flag: an insight whose year its quotes contradict is shown with "date unverified"

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Bars: eval-data `projects/batch4/BARS_A3_A6_A7.md`, A6, registered 2026-12-25 (6cbc52cb) before any
code. They are copied into §4b unchanged.

## 1. Intake

- **The plan:** batch 4 item A6, "D8: the wrong-year flag, read-time; Eval registers bars first"
  (Database's plan, batch4-plan-20261225.md:25).
- **The rule:** eval-data `projects/item67/rule_5g_year_absent.py`, the year part. An insight is
  hit when (a) its text names a year, (b) its item has a `published_at`, (c) a relative-year phrase
  in its supporting quotes ("last year", "two years ago", "next year", "in 3 years", "this year")
  resolves, against `published_at`'s year, to years none of which the insight names, and (d) one
  of the insight's years appears in none of its quotes.
- **Its precision:** eval-data `projects/item67/precision_155.md` (a6dd278d). Two blind readers,
  kappa 0.884: both ERROR 98 of 155 (63.2%, Wilson 55.4 to 70.4%), both FALSE_FLAG 41. Recall is
  not measured; an earlier stratified read put about 564 wrongly dated insights in 2,809.
- **Ids:** `projects/item67/labels_155.json`, 155 insight natural ids with the readers' labels.
- **What serves an insight in this repo** (a read of the tree at 1f4c7a71d, by a search agent;
  I checked each `file:line` named here):
  - `GET /api/artifacts/{path}`: the GI file rebuilt from rows, `db/artifacts_from_rows.py`
    `gi_insight_node` over `intents.item_insights`. Its insight properties are an allowlist,
    `_GI_INSIGHT_PROPS` (`db/artifacts_from_rows.py:356`).
  - `GET /api/canonical-insights/{id}`: `intents.canonical_members`, schema
    `CanonicalInsightMember` (`server/schemas.py:5790`).
  - `GET /api/search`: insight hits and lifted insights, `search/corpus_search.py`
    (`_quotes_for_insight`), schema `SearchHitModel` (`server/schemas.py:3929`).
  - The Player app and its MCP read `intents.topic_insights`, `insights_by_natural_id`,
    `topic_perspective_takes`, `person_brief` and `item_clip_insights`. Their routes and
    renderers are outside this repo.
- **The precedent for a read-time flag:** `intents._attribute` sets `attributed` on each insight
  row from stored fields (`db/intents.py:1921`); `_with_attribution` (`:1499`) and `mark_surfaced`
  run on every served read. The new flag is computed in the same places.

## 2. Outcome and baseline

The outcome: each insight the rule hits is served with a "date unverified" flag beside it; no other
insight has it; nothing stored changes.

Baseline on `rhx_clone_rebuild4` (corpus_revision 2236), read-only, 2026-12-26:

- `a6_baseline.py` (scratchpad; the rule's year part from eval-data origin/main, unchanged):
  "grounded insights with support 173853; rule hits 155", and "labels_155 ids 155; equal: True;
  only in labels 0; only in hits 0".
- `a6_served.py` (scratchpad; Public's `graph.insight_shown` and `graph.quote_shown`): for both
  viewers, "of the 155, shown 155; rule over shown quotes of shown insights: hits 155, in the 155
  155, new 0; shown insights 173818".
- Insights flagged today: 0 (no such field exists).

## 3. Diagnosis by loss

There is one cause and no ranking to do: a dated insight whose quotes put the event in another year
is served with nothing to tell the reader so. The rule is Eval's; this change does not tune it.

Two design calls the bars leave open, decided here:

- **Which quotes the rule reads.** Eval's rule reads every support quote of a grounded insight. A
  surface shows only the shown quotes (`quote_shown`). The flag is computed over the quotes the
  reader is shown, so a reader can check it against what is on the page. On this snapshot both
  give the same 155 (§2), so bar 1 holds either way; a later snapshot may differ, and the scenario
  tests pin the shown-quotes reading.
- **Where it is computed.** One pure function, `insight_dates.date_unverified(text, quotes,
  published_at)`, called beside `_attribute` on every insight row the intents return. Rows that
  have no `published_at` today (`item_insights`) get it from `content_items` in the same statement.
  The search hit computes it from the hit's insight text, its supporting quotes and
  `metadata.publish_date`.

## 4. Prediction

Dated: 2026-12-26T04:47Z

On `rhx_clone_rebuild4` at corpus_revision 2236:

- Insights served with `date_unverified: true`: 155, exactly the ids in `labels_155.json`, for the
  public viewer and the admin. Every other served insight: `false`. Of 173,818 shown insights,
  173,663 false.
- Stored rows changed: 0 in every table (every table's digest equal before and after).
- Insights served per surface: unchanged. `/api/artifacts` GI files, canonical members and
  `/api/search` insight hits list the same insights in the same order, each with one more field.
- Gating scoreboard numbers: no move: every scoreboard row of method §3. None of them reads a served
  flag.
- Every served property of an insight other than `date_unverified` is byte-equal before and after,
  on every surface. `_GI_INSIGHT_PROPS` (`db/artifacts_from_rows.py:356`) is the one allowlist
  where a stray field could appear; it gains exactly `date_unverified`.
- Population not reached: wrongly dated insights the rule misses (recall unmeasured), insights with
  no `published_at`, and surfaces outside this repo until Player renders the field.

Rows added by the step-5 read (2026-12-26), measured read-only on the same snapshot where a number
was needed (`a6_rows.py`, scratchpad):

- **Bar 3, per surface, of the 155:**
  - `/api/artifacts` GI files: 155, public and admin (every shown insight is in its item's file;
    §2's `a6_served.py`).
  - `/api/canonical-insights` members: 2. "canonical builds 2; of the 155, members of the latest
    build 2", where latest means the highest `build_id`. Whether that is the build the route
    serves is checked at step 7.
  - `/api/search` insight hits and lifted insights: not predicted as an integer, because the
    index is not on the clone. Step 7 queries the two-tier index built from the clone and counts
    the 155 among its insight rows. The prediction is an equality that can fail: the flagged
    search insight rows equal the number of the 155 present in the index, and none is flagged
    outside the 155.
  - Each surface's count of served insights is equal before and after, and each flagged insight
    keeps its position. Step 7's per-surface census checks it.
- **Bar 4, wording:** the field is `date_unverified` (boolean), the only field added. Its label,
  where a surface renders one, is "Date unverified", and its help text is "The year in this
  insight could not be matched to what the speaker said." The test
  `test_the_flag_says_unverified_not_wrong` asserts the label and that no shipped string says
  "wrong".
- **Bar 5, tests, red before the code and green after:**
  - `test_a_year_contradicted_by_a_relative_phrase_is_flagged` (must flag);
  - `test_a_year_present_in_a_quote_is_not_flagged` (must not flag);
  - `test_an_insight_with_no_published_at_is_not_flagged`.
- **Unflagged insights:** serve `date_unverified: false`, never omit it (the same test file).
- **No `published_at`:** 0 grounded insights that name a year have an item with no `published_at`
  on this snapshot ("grounded insights naming a year with no published_at 0").
- **Gating scoreboard, the "no move" rows:** every row of the scoreboard (method §3). The flag
  writes nothing, so none of them can move; the gate report shows each equal.
- **Search against intents:** for each of the 155, the search hit's `metadata.publish_date` gives
  the same year as `content_items.published_at`. Step 7 checks it id by id.

Rows added by the third step-5 read (2026-12-26):

- **The intents that Player and its MCP read**, each called on the snapshot at step 7. The calls
  are the intents' own; Player's routes and renderers stay outside this repo.
  - `insights_by_natural_id` with every shown insight's id: flagged 155, exactly the 155, none
    outside them; rows returned equal before and after.
  - `topic_insights`, `topic_perspective_takes` and `person_brief`, swept over every topic and
    person on the snapshot: the union of flagged ids is a subset of the 155, and no row outside
    the 155 is flagged. Each call returns the same rows before and after. The count of the 155
    these sweeps reach is not predicted; step 7 states it.
  - `item_clip_insights`: its columns (`CLIP_INSIGHT_COLUMNS`) are clip scoring's and are not
    served to a reader. Not reached: it gains no field, and its rows are byte-equal before and
    after.
- **Byte-equality, its artefact:** step 7 writes a before-and-after diff of every served insight
  row, for each surface and intent above, with `date_unverified` removed. The check fails on any
  difference. A scenario test does the same over the test corpus:
  `test_the_flag_is_the_only_field_that_changes`.
- **Canonical members, its failing check:** step 7 reads which build `/api/canonical-insights`
  serves. If it is not the highest `build_id`, the 2 is restated for the served build before the
  verdict.

Row added by the fourth step-5 read (2026-12-26):

- **The search index, read-time only:** the change writes 0 index rows. Step 7 builds the
  two-tier index from the clone before and after the flag code and compares a digest of every
  LanceDB table (rows by id, every column), as `tests/integration/search/test_index_golden.py`
  does. The check fails on any difference.

### Step-8 spot checks

Each can fail:

1. One flagged id from `labels_155.json`, read on each surface: the flag is present and the insight
   is in its old place.
2. One both-FALSE_FLAG id: the label says "unverified", not "wrong".
3. One insight whose year is in a quote: `date_unverified: false`.
4. One insight from a test item whose stored `published_at` is NULL (the snapshot has 0 such real
   insights): not flagged.
5. One flagged id: its search hit and its intents row agree.
6. One flagged id on `/api/search`: its hit carries the flag, and the id appears once, at its old
   rank.

### 4b. Eval's bars (copied from 6cbc52cb)

1. Marks exactly the rule's hits: the 155 in `labels_155.json`, by id, and no other. Off by one
   fails.
2. Read-time only: no stored row changes.
3. Shown, not hidden: each flagged insight is served where it was, with the flag beside it; the
   count of insights served per surface is unchanged.
4. Wording: the flag says the date is unverified, not wrong (41 of 155 were both-FALSE_FLAG).
5. Tests red then green, including one insight the rule must not flag (its year is in a quote)
   and one it must.

## 5. Acceptance

Review budget: minutes 5, tokens unset (the read used 31552)

```text
REVIEW a6_date_unverified_flag  2026-12-26  commit n/a (read before code)  reviewer fresh step-5 agent  minutes 2
INPUTS READ: docs/guides/CORPUS_CHANGE_METHOD.md §4a; docs/guides/CORPUS_CHANGE_HOWTO.md "Reference: what the review checks"; docs/wip/changes/a6_date_unverified_flag.md §1-4, 4b
PREDICTION: bar 1 integer (155 by id, 173,663 false); bar 2 integer (0 rows, digests); bar 3 partial (no per-surface integer); bar 4 NOT predicted; bar 5 NOT predicted
MUST NOT MOVE: stored rows (stated); insights served per surface and their order (stated, no integer); gating scoreboard (stated, rows deferred to step 7)
POPULATION NOT REACHED: named (recall misses, no published_at, outside surfaces); no integer for no-published_at insights
SPOT CHECKS: none proposed
OPEN CALLS:
- Shown quotes versus all quotes: decided in §3. Safe on this snapshot (155 both ways). The record does not say who accepts the divergence on a later snapshot.
- 41 of 155 flags are false flags (precision 63.2%). Showing them is a trade of one number against another. The record does not say the operator approved it.
- Search computes from metadata.publish_date and the intents from content_items.published_at. The record does not say they agree for the 155.
DOUBTED NUMBER: none
VERDICT: INCOMPLETE  §4 leaves bar 4 (wording), bar 5 (tests) and the per-surface counts without a prediction or named check, and proposes no step-8 spot checks.
```

What was done with it:

- Rows 1 to 7 and the spot checks: added to §4 the same day (above).
- The reviewer's row 9 (the D9 tracker) does not apply: this is D8. D9 is A7's record.
- **Open for the operator at step 9, not decided here:**
  - showing 41 false flags in 155 (precision 63.2%), the wording carrying it;
  - a later snapshot where the shown-quotes and all-quotes readings differ. This record
    decides the shown-quotes reading; the operator accepts or overrules it.
- The reviewer's numbers and verdict are its own.

**Second read, 2026-12-26.** A new fresh agent, with no context from the first read, read §1 to §4
only. Review budget: minutes 5, tokens unset (the read used 32540).

```text
REVIEW a6_date_unverified_flag  2026-12-26  commit not stated in §1-4  reviewer fresh step-5 agent  minutes 4
INPUTS READ: docs/guides/CORPUS_CHANGE_METHOD.md §4a; docs/guides/CORPUS_CHANGE_HOWTO.md "Reference: what the review checks"; docs/wip/changes/a6_date_unverified_flag.md §1-4 (§5 not read)
PREDICTION CHECK: bars 1, 2, 4 complete; bar 3 155 artifacts, 2 canonical, search a named step-7 check; bar 5 three named tests; must not move stated; population not reached stated; 5 spot checks, each can fail
OPEN CALLS: shown quotes vs every support quote; 41 of 155 both-FALSE_FLAG shown; "latest build" vs the served build, deferred to step 7
DOUBTED NUMBER: none
VERDICT: GO  Every bar has an integer or a named check, and the gaps below are additive rows, not blockers.
```

It listed 5 rows still to add, so its answer is not "complete". All 5 are now in §4: other served
fields byte-equal, the search count as an equality that can fail, the scoreboard rows named, a
search spot check, and the NULL `published_at` test item.

**Third read, 2026-12-26.** A new fresh agent read §1 to §4 only. It used about 4 minutes; no token
budget was set.

```text
REVIEW a6_date_unverified_flag 2026-12-26 reviewer fresh step-5 agent minutes 4
Add to §4:
1. Intents surfaces not predicted (topic_insights, insights_by_natural_id, topic_perspective_takes, person_brief, item_clip_insights): an integer or "not reached, because" for each.
2. Byte-equality has no checking artefact: name a before/after diff or a test.
3. Canonical caveat needs a failing check: the served build equals the highest build_id, else the 2 is restated.
```

Not "complete". All 3 rows are now in §4.

Operator accepted: 2026-12-26 a fourth read; the flag shown with its 41 false flags in 155 (precision
63.2%), the wording carrying it; the flag computed over the quotes the reader is shown (operator,
in Public's chat: "Yes to all").

**Fourth read, 2026-12-26.** A new fresh agent read §1 to §4 only. It used about 4 minutes; no
token budget was set.

```text
REVIEW a6_date_unverified_flag 2026-12-26 reviewer fresh step-5 agent minutes 4
Row to add to §4:
1. Search-index stores unchanged: index rows written 0, and the two-tier index built from the clone byte-equal before and after; step 7 names the artefact. Why: no per-table digest covers the index.
Everything else in §4 meets the bars and checklist, so no other rows are needed.
```

Not "complete": 1 row, now in §4. **Step 5 is not done.** No content code until a read answers
"complete"; whether to run a fifth is the operator's call.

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

- Recall: insights with a wrong year that the rule does not flag. Not measured; not this change.
- Player and its MCP: the field arrives on the rows they read, but whether they render it is
  Player's change.
- About 1 in 3 flags is a false flag (both-FALSE_FLAG 41 of 155); the wording carries that, the rule
  does not change.
- The readers saw each insight and its quotes, not the whole transcript.
