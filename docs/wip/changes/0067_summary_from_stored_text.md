---
id: 0067_summary_from_stored_text
class: full           # content_items is not a content table, so the gate may measure it light
status: open
issue: none (the operator opens issues; batch 3 item 9, Workbench walk finding 3, 2026-12-10)
touches:
  - src/podcast_scraper/upgrade/migrations/m0067_summary_from_stored_text.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0067: one episode's summary, recovered from its own stored text

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. The operator's
decision, 2026-12-10 (relayed by the database session): the Moscow's Shadows summary row is fixed
from its stored text through the method, as a deterministic migration on rows. Running it on prod
is a separate go, after batch 3 deploys.

## 1. Intake

- `docs/wip/WORKBENCH-WALK-BATCH3.md`, finding 3: "In Moscow's Shadows 274" (`Buzzsprout-20227990`)
  shows a JSON fragment as its summary and has no summary title; it is the only one of the walk
  clone's served episodes with that shape.
- a70d26377 (batch-3/public): the cause, fixed in code. The model returned
  `{"title": ..., "bullet", "bullet", ...` with no `"bullets": [` key, cut off mid-bullet.
  `parse_summary_output`'s strict-contract guard only knew the `"bullets"` / `"key_points"` /
  `"takeaways"` keys, so the text heuristics stored the whole raw object. The guard now refuses
  such output (`test_keyless_bullets_summary.py`), so new episodes fail instead. Stored rows are
  not changed by it.
- #1878 (`test_truncated_json_repair_1878.py`): the earlier truncated-summary policy. A repair
  that had to close an open string ships `degraded`. This change follows it: the cut-off seventh
  bullet is dropped, not completed.
- `server/corpus_catalog.episode_list_summary_preview` / `_card_lede`: the card's one summary line
  is `summary_title` or nothing.
- `search/indexer._episode_text_rows`: the search index makes one `summary_short` row and one row
  per bullet from `content_items.type_attrs`.
- `upgrade/rows.py`: no derived surface is registered in `IN_TRANSACTION_SURFACES` or
  `AFTER_COMMIT_SURFACES` in shipped code (only tests patch them), so the index rows are a
  separate, targeted step (section 7).
- No scoreboard row (S1 to A1) measures summaries.

## 2. Outcome and baseline

The outcome: a reader of this episode sees its summary as points, not as raw JSON; search matches
its points, not a JSON blob.

Baseline on the walk clone `podcast_b3_workbench` (a clone of the batch-3 rehearsal database, the
one the 2026-12-10 Workbench walk served; scratchpad `moscow_summary.py`, `summary_shapes.py`):

| number | baseline |
| --- | --- |
| served podcast episodes | 3,624 |
| with all four summary keys (title, bullets, text, short) | 3,622 |
| with bullets, text and short but no title | 1 (item 4734, this one) |
| with no summary keys | 1 |
| served items whose first bullet starts with `{` or `[` | 1 (item 4734) |
| served episodes whose `summary_text` starts with `{` | 1 (item 4734) |
| item 4734: bullets / their content | 1 / the whole raw object |
| item 4734: rows in the walk search index | 0 (the index was built 2026-11-29, before the item; see section 4, Search index) |

MISSED: a baseline on a fresh prod snapshot. None is taken here; prod's own read-only plan at step
10 is the prod baseline (the method's step 10). Counts only once the operator accepts it.

## 3. Diagnosis by loss

One cause, one row: the parser defect above, on one episode. The stored text, read in full
(scratchpad `moscow_summary.py`, `summary_text FULL`):

- `"title": "Stalin Miniseries and the Macron-Burnham "`: cut off mid-phrase.
- Six complete bullet strings, each a full sentence closed by its quote.
- A seventh, `"Ultimately, both the fake "`, cut off, then `]` and `}`.

What the stored evidence does not hold: a short-summary paragraph. On the other 3,622 episodes
`summary_short` is a separate paragraph the model wrote (`summary_shapes.py`: it equals neither
the bullets joined by spaces nor by newlines on any of them), and this episode's model output has
none.

## 4. Prediction

Dated: 2026-12-10T20:30

The migration reads item `Buzzsprout-20227990`'s stored `summary_bullets[0]` and acts only if its
sha256 equals the frozen `234d2d591dae2c96e5a2fad6994958bf169b23078b35c0c06bbdbfc3910b77e3`
(scratchpad `moscow_sha.py`; on the clone `summary_text` and `summary_short` hold the same text).

It is a frozen list of one entry (D13), not a parser rule. The deciding evidence is stored with it:

- the text's quoted strings, in order: 0 `title` (a key), 1 the title, 2 to 7 the six bullets, 8
  `"Ultimately, both the fake "`;
- string 8 is dropped because it ends mid-sentence, with no sentence end, right before `]` and `}`;
- strings 2 to 7 each end with a full stop.

On the clone `podcast_b3_workbench`:

**Rows changed:**

- `content_items`: **1** (item 4734); every other table: **0**.
- Receipts: **1**. Rows changed by table in the gate report: `{"content_items": 1}`.

**Item 4734's `type_attrs` after the change:**

- `summary_bullets`: the **6** complete strings, in stored order, stripped, each byte-equal to its
  JSON string decoded.
- `summary_title`: absent, as before (the stored title is cut off; a cut-off headline is not shown).
- `summary_text` and `summary_short`: **removed**. No such text exists in the stored evidence; the
  bullets are not joined into one, since no other row's text is its bullets joined.
- Every other key: byte-identical.

**The change's own numbers:**

- Served items whose first bullet starts with `{` or `[`: **1 to 0**.
- Served episodes whose `summary_text` starts with `{`: **1 to 0**.
- Episodes with all four summary keys: **3,622, unchanged**.
- With bullets only (no title, text or short): **0 to 1**.
- With bullets, text and short but no title: **1 to 0**.

**Search index (the targeted step in section 7):**

- **Corrected 2026-12-10, at step 5, before any code.** Section 2's row "item 4734: search rows from
  its summary: 2" was derived from `_episode_text_rows`, not measured. The walk index
  (`b3walk-corpus/search/lance_index`, built 2026-11-29) predates the item's 2026-12-07 run and holds
  **0** rows for it in `aux`, `insights` and `segments` (scratchpad `index_rows_count.py`, a match on
  the stored title text). So the clone cannot show a before-state for this item in the index.
- Predicted for a targeted index build of item 4734 alone, run once on the pre-change row and once
  on the changed row: **2 summary rows before** (`summary_short` and `bullet:0`, both the raw
  object) and **6 after** (`bullet:0` to `bullet:5`, no `summary_short`).
- Every other item's index rows: `aux` **440,002**, `insights` **161,053**, `segments` **124,916**:
  unchanged by the targeted build.

**Must not move:**

- Served podcast episodes: **3,624**, unchanged.
- With no summary keys: **1**, unchanged (the one episode outside this defect).
- The other 3,623 served episodes' `type_attrs`: byte-identical.
- Scoreboard S1, S1n, S1c, S2, S3, S10a, S10b, S12, A1: equal, over the clone's 3,624 served
  episodes. No scoreboard row measures summaries, so this row is the gate's before/after only.
- `upgrade verify` (all migrations on the clone): no new failure.
- The card summary line for item 4734: empty before and after (no title).

**Undo and re-apply:**

- `upgrade undo`: restores **1** row, refuses **0**, the row equal to its receipt's before-image.
- A second apply: writes **0** rows. The frozen sha no longer matches, so it reports the item
  already recovered, not refused.

**Refusals:**

- If the stored first bullet's sha differs from the frozen one (prod's row is not this text), the
  migration writes nothing and reports `refused: text_differs` with the item id.
- If the item is absent, it reports `refused: item_missing`.

**Population:** reached 1 (item 4734). Not reached: every other row, including the one episode
with no summary keys (a different case, not this defect).

## 5. Acceptance

2026-12-10, a fresh reviewer agent (sonnet, read-only, minutes 4), sections 1 to 4 and Not covered
at 34e300701. It ran `gh issue list` searches and found no issue on raw-JSON or keyless summaries
for step 1. Its rows, all added to section 4:

1. "No summary keys: 1, unchanged" (added under Must not move).
2. "Served podcast episodes: 3,624, unchanged" (added).
3. The scoreboard row's population: the clone's 3,624 served episodes; no row measures summaries,
   so it is the gate's before/after only (added).
4. An integer for the other episodes' index rows (added: `aux` 440,002, `insights` 161,053,
   `segments` 124,916).

Its spot checks for step 8:

1. Each of the 6 `summary_bullets` equals its JSON string decoded and stripped: the gate report's
   before/after `type_attrs` for item 4734, and the migration's test.
2. Only `summary_text` and `summary_short` removed, every other key byte-identical: the gate
   report's key-level diff for item 4734.
3. `refused: text_differs` for a different sha and `refused: item_missing` for a missing item: the
   migration's unit tests.
4. A second apply writes 0 rows and reports already recovered; `upgrade undo` restores 1 and refuses
   0: the gate's undo and re-apply rows.
5. Item 4734's index rows 2 to 6, no `summary_short`, `bullet:0` to `bullet:5`, every other item's
   rows equal: section 7's targeted build. The Not-covered line on the rows-mode fingerprint is
   settled there first.

The correction to section 2's index row (above, under Search index) was made by the builder after
this read, from a measurement this read prompted. The reviewer did not see it.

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

- Prod: not read. The prod row may differ from the clone's (another summary run since the
  snapshot); the frozen sha refuses a different text rather than guess.
- The on-disk metadata JSON of the episode (the pre-cut-over file corpus): not changed. After the
  cut-over the corpus is rows.
- Whether the index's rows-mode fingerprint sees a `type_attrs` change: to measure at step 7
  before relying on the targeted rebuild.
- The truncated title and seventh bullet: dropped, not recovered; recovering them needs an LLM
  call, which only the operator may raise.
