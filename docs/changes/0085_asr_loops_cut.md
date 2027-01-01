---
id: 0085_asr_loops_cut
class: full
status: open
issue: none (batch 4 item 38, on the operator's word through database, 2026-12-23)
touches:
  - src/podcast_scraper/upgrade/migrations/m0085_asr_loops_cut.py
  - src/podcast_scraper/upgrade/lists/0085_asr_loops_cut.json
  - src/podcast_scraper/stage_hooks.py
  - tests/unit/podcast_scraper/workflow/test_stage_hooks.py
  - src/podcast_scraper/transcription/asr_loops.py
  - tests/unit/podcast_scraper/transcription/test_asr_loops.py
---

# 0085: ASR transcript loops cut from the served rows, from stored evidence

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

## 1. Intake

The problem: the speech recogniser sometimes loops, writing one short passage over and over
("we'll see you next time and we'll see you next time…", "the the the" for 29 s). The loop text
is served as transcript, and a loop in the middle of an episode stands in for speech that was never
transcribed.

Reading list:

- **Eval's study,** eval-data `docs/wip/ASR_HALLUCINATION.md` (2026-12-20). The detection rule,
  final: a stretch of at least 15 words in which every 8-gram recurs within the previous 300 words,
  and either more than 5 words per second over the stretch's audio, or a repeating unit of 10
  words or fewer that matches at least 60% of positions and repeats at least 5 times. Precision
  0.96 and recall 0.99 on 176 cases labelled by two independent LLM labellers (kappa 0.93), not by
  people. The thresholds were chosen on the same set. Eval's count on a clone of prod's
  2026-12-18 dump: 134 of 3,762 ASR episodes, 133 served, from 44 sources; 110 in the last 5% of
  the episode (19 of them past the audio's end), 24 mid-episode covering 1,210 s; 6,673 loop words.
  It lists 7 GI quotes, supporting 7 visible grounded insights, that overlap loop text, counted on
  the 114 items whose ad-free segments match the raw ones over the loop.
- **Eval's item list,** eval-data `docs/wip/asr_hallucination_items_2026-12-18.jsonl`: per item, the
  item id, natural id, the loop's raw segment range, its start and end, and GI counts. No text.
- **Eval's detector,** eval-data `28d40492`, `projects/asr_loops/` (committed 2026-12-23 at this
  record's request, rebuilt from Eval's transcript after the originals were deleted; Eval reports
  it reproduces the stored item list byte for byte on `rhx0081q`). Pipeline: `scan.py`,
  `looprate15.py`, `final.py`, `gi_overlap.py`. It is the reference. Public cannot import it
  (eval-data is private, and prod's migrator has no checkout of it), so the rule is ported once
  into a Public module that 0085 and Common's ingest guardrail both use (database, 2026-12-23).
  The port must reproduce `scan2`, `loops15` and `final_ids` byte for byte on
  `rhx_clone_rebuild4`, and a test with a small fixture keeps it so.
- **The port,** `src/podcast_scraper/transcription/asr_loops.py` (2026-12-23). Its equivalence
  check, `0085_asr_loops_cut/equiv.py`, writes the three files with the port and the reference's
  own queries and compares bytes with the reference run on `rhx_clone_rebuild4`:

  ```text
  SAME scan2.jsonl sha256 1b90556ce915afc62a3c47e7a6c8b1ff8a50f74b92829ad5684dfe914738533c
  SAME loops15.jsonl sha256 df1beef347cb56a04e6c14b3a8b983322961796c71a3561b1485ad2c7ab7b98b
  SAME final_ids.json sha256 7cab072589df458fc46bdd525228c639226d789e8c480880cd1b6610e7eb4499
  flagged 134
  EQUIVALENT
  ```

  `tests/unit/podcast_scraper/transcription/test_asr_loops.py` pins `signals` to the reference's
  values on a fixture (an end loop, speech replayed within the window, a clean transcript).
- **Two places the reference is imprecise, ported as they are:** the loop's start is carried from
  the joined-text word list to the per-segment one as a fraction rounded to 3 places, and the two
  lists differ by the speaker labels only the per-segment one strips. On a long transcript that
  can move the placed stretch by a few words. The cut cannot inherit this, so it uses
  `asr_loops.exact_stretch`: the same search run on the per-segment words, with each word's
  characters in its segment (`segment_words`). Measured on the 134 (`0085_asr_loops_cut/placement.py`):

  ```text
  items 134; same word range 13; disjoint 0 []
  exact stretch under 15 words: 0 []
  start shift: [(-7, 1), (-6, 2), (-5, 2), (-4, 6), (-3, 9), (-2, 11), (-1, 16), (0, 26), (1, 23), (2, 13), (3, 10), (4, 6), (5, 3), (6, 3), (7, 2), (8, 1)]
  end shift: [(-6, 1), (-4, 1), (-3, 4), (-2, 9), (-1, 21), (0, 60), (1, 13), (2, 10), (3, 6), (4, 3), (5, 3), (6, 2), (7, 1)]
  exact words in all: 6673
  ```

  Every exact stretch has the reference's length for its item and overlaps the reference's
  placement; 121 of 134 sit 1 to 8 words away from it. The flagging decision stays the
  reference's; the cut's words are the exact stretch's.

  **Pending Eval's decision** (database, 2026-12-23: a placement other than the reference's is a
  change to the registered method, asked of Eval with three examples). The evidence sent, from
  `0085_asr_loops_cut/placement_evidence.py` ("loop text" being a word inside a gram that already
  occurred within 300 words, the rule's own test):

  ```text
  items 134
  exact stretch words not loop text: 0
  reference range: speech words it would cut 205 on 91 items; loop words it would leave 215 on 85 items
  ```

  Also asked: whether item 6667 (17 words, 5.2 words/s, no repeating unit: one sentence that
  recurs once) stays on the list.

  **Eval's decision, 2026-12-23: approved.** The port deviates from the reference on purpose, for
  the cut's placement only: flagging stays byte-identical with eval-data `28d40492`
  (`equiv.py`), and the cut's words are `exact_stretch`'s (`placement.py`,
  `placement_evidence.py`). The reference's placement was written to measure loops' rate and
  position, not to cut. Its `wps`, `period` and `past_end_s` were computed on the placed range,
  and the flag decision rests on those values as stored; they are not recomputed on the exact
  range.

  **Item 6667 stays on the list and is cut** (the operator's ruling in Eval's chat, 2026-12-23:
  follow the registered rule as it stands). It is flagged on speed alone (`final.py:7`,
  `wps > 5`, at 5.2) with no repeating unit, and it is not among the 185 labelled cases. The other
  no-unit item, 3243 (9.8 words/s), is labelled a hallucination by both labellers. The speed bar
  is 5 words per second (`final.py:7`); the study's §1 says so since eval-data `f6d979e8`, and
  names the code as the rule wherever the text differs.
- **The cut's shape on the raw rows** (`0085_asr_loops_cut/cut_shape.py`, exact placement):

  ```text
  items 134; segments touched 862
  dropped whole 805
  trimmed 57 on 53 items
  items by trimmed segments: [(0, 81), (1, 49), (2, 4)]
  items with no segment dropped 30; rows renumbered after a drop 2258; loops reaching the document's last segment 65
  ```

  A trimmed segment holds loop words and other words: the passage's first unit, or speech
  before or after the loop. Dropping only whole segments would leave 2,875 of the 6,673 loop
  words (43%) in those 57 segments, which also hold 515 other words. Trimming touches the 6
  ad-free evidence rows and 19 search chunks that start or end in them (offsets move). 0082
  never trimmed a segment's text, so this is a new operation: asked of database 2026-12-23.

  **Ruling (database, 2026-12-23): trim the 57,** on the numbers above, with four conditions:
  1. each trim has a receipt holding the old text and offsets; the undo restores both exactly,
     proven on the clone by apply, undo and a byte compare of every touched row;
  2. the 6 evidence rows' and 19 chunks' offsets move in the same transaction; the chunks get
     targeted search-row updates for those items, no rebuild;
  3. SQL assertions: no loop is left in a served segment of the 134 by the agreed detector; the
     words either side of each trim are unchanged; every evidence row and chunk names the same
     words after as before;
  4. the step-5 reviewer reads all 57 trims, old text against new; a trim that eats a real word
     fails it.
- **Speaker labels in the cut, found and fixed 2026-12-23 while building the step-5 sheet.**
  `norm_words` strips a label only when `_LABEL` matches it (`^[A-Z][A-Za-z .'-]{0,40}:`), so a
  label such as `SPEAKER_06` counts as words (`speaker`, `06`), as do names with a non-ASCII
  letter, a curly apostrophe or a lowercase start. The flag decision must keep counting them,
  since that is the reference. But `plan_cut` cut on those words too: a cut that ended or started
  inside a label left a text that began `_06:`, or a bare label. On the 134 items, 3,476 raw
  labelled turns carry such a label. The fix (`Segment.label` from the row's `speaker_label`, `removed_words`,
  `plan_cut`): the cut never removes a turn's `<label>:` prefix. A segment all of whose spoken
  words are cut is dropped, label and all, as before. A segment the cut reaches only in its label
  is left whole. Joins follow the words actually removed, so a label kept inside a stretch
  leaves a join on either side. Four tests pin it, and two mutants (no label kept; one join per
  cut) fail them. Round 1 on the raw rows, re-measured (`trim_cost.py`, `simulate.py`):
  805 dropped, 57 trimmed before; **807 dropped, 53 trimmed** after. The changed segments:
  - 687 seq 27 and 2565 seq 24: dropped. They were trimmed to a bare label.
  - 687 seq 63 and 2325 seq 791: left whole. They lost part of their label before.

  The 53 trims hold 2,868 loop words and 503 other words, and they touch the same 6 ad-free
  evidence rows and 19 search chunks.
- **The cut simulated** (`asr_loops.plan_cut`, `0085_asr_loops_cut/simulate.py`: in memory on the
  raw rows, read-only):

  ```text
  items 134; words cut 6673
  segments dropped 807, trimmed 53
  items whose other words are not exactly kept: 0 []
  label words in the stretch, kept: [(687, 1), (2325, 1)]; outside it, dropped with their segment: [(687, 2), (2565, 2)]
  items the rule still flags after the cut: 6 [273, 687, 2565, 3185, 3407, 3484]
  later rounds: items 6, rounds [(2, 4), (3, 1), (4, 1)], words 252, dropped 77, trimmed 4; each exact and same length as the rule's: True
  items flagged after the last round: []
  ```

  Re-run after the label fix. Before it: 805 dropped and 57 trimmed, and later rounds of 257
  words, 78 dropped, 6 trimmed. "Exactly kept" now means the words before the cut, minus exactly
  `removed_words`.

  The rule reports one stretch per item, and 6 items hold a second loop (687 a third and a
  fourth). Condition 3's "no loop left" needs them cut too: cutting again while the rule flags
  the item clears all 6, for 252 more words (273: 15, 687: 114, 2565: 34, 3185: 18, 3407: 29,
  3484: 42). Each later round keeps every other word exactly. They touch no GI evidence beyond
  the 3 quotes of item 3407 already ruled for deletion (`later_gi.py`). Including the later
  rounds was proposed to database on 2026-12-23. Stretches of 15 words or more that the rule
  does not flag stay (no unit and not fast).

  **Ruling (database, 2026-12-23): include the later rounds,** under Eval's conditions
  (eval-data `a4492e79`, the study's amendment): later-round stretches are outside the validated
  set, so each is read in full by the step-5 reviewer and put to the operator as junk or real; a
  later stretch spanning an earlier cut's join is not cut, and is listed; the cap was 3 rounds in
  all, and an item still flagged after it is listed and left. In the code:
  `asr_loops.cut_until_clear`, `MAX_CUT_ROUNDS`, with `LEFT_AT_CAP` and `LEFT_ACROSS_JOIN`
  (tests: the cap, a stretch across a join, a join moved by a later cut; a mutant that does not
  move joins fails two of them).

  **Ruling (database D2, 2026-12-23): no loop is left.** The cap of 3 left item 687's fourth
  stretch served, so the cap is 4 (`MAX_CUT_ROUNDS = 4`). `rounds_cap.py` (`rounds.py` with the
  cap set) on the 134: caps 4, 6 and 10 give byte-identical output (sha256 `2c846e98…`), every
  item but 687 is as at cap 3, and 687's fourth round clears it (20 words, raw seqs 111-130
  dropped, nothing left). Every later round still goes to the operator as junk or real.
- **The cut, by round** (`0085_asr_loops_cut/rounds.py`, `cut_until_clear` on the raw rows in
  memory; first and last are word indices as they stood that round). Re-run after the label fix
  above, at cap 3 (the cap of 4 adds the item 687 round 4 line below it, and removes the `left`
  line):

  ```text
  items 134; cut at least once 134
  round 1: words 6673, dropped 807, trimmed 53
  later rounds: 8 on 6 items, words 232, dropped 57, trimmed 4
    (cap 4: 9 on 6 items, words 252, dropped 77, trimmed 4)
    item 273 round 2: words 11717-11731 (15), loop_words 15, wps 30.0, period 4, match 0.75, repeats 3.0, fired speed, dropped 3, trimmed 1
    item 687 round 2: words 141-188 (48), loop_words 48, wps 0.2, period 3, match 1.0, repeats 16.3, fired unit, dropped 16, trimmed 0
    item 687 round 3: words 65-110 (46), loop_words 46, wps 0.0, period 2, match 0.98, repeats 23.5, fired unit, dropped 23, trimmed 0
    item 2565 round 2: words 90-108 (19), loop_words 19, wps 0.2, period 3, match 0.82, repeats 6.7, fired unit, dropped 6, trimmed 0
    item 2565 round 3: words 95-109 (15), loop_words 15, wps 0.3, period 3, match 0.92, repeats 5.3, fired unit, dropped 5, trimmed 0
    item 3185 round 2: words 167-184 (18), loop_words 18, wps 1.8, period 1, match 0.89, repeats 19.0, fired unit, dropped 4, trimmed 1
    item 3407 round 2: words 1124-1152 (29), loop_words 29, wps 1.1, period 1, match 1.0, repeats 30.0, fired unit, dropped 0, trimmed 1
    item 3484 round 2: words 1041-1082 (42), loop_words 42, wps 1.7, period 3, match 0.95, repeats 14.3, fired unit, dropped 0, trimmed 1
    item 687 left: still flagged after the round cap, stretch (141, 160)
    (cap 4) item 687 round 4: words 141-160 (20), loop_words 20, wps 0.0, period 1, match 1.0, repeats 21.0, fired unit, dropped 20, trimmed 0
  ```

  Before the fix, item 2565's rounds 2 and 3 were 20 and 19 words (raw seqs 18-24, then 12-18),
  each also trimming seq 18's label. They are now 19 and 15 words: round 2 drops seqs 12-17 and
  round 3 drops seqs 19-23, all of them in the segments the operator judged below. Seq 18
  (`SPEAKER_02`, one more unit of the same phrase) is kept whole, because each stretch reaches it
  only in its label. Item 687's later rounds drop the same segments; their indices and rounded
  measures moved by one word: seq 27's drop now removes its 2 label words, and seq 63 keeps the 1
label word the old cut took.

  No later stretch spans a join. At cap 3, item 687's fourth stretch (20 words) was left by the
  cap; at cap 4 it is cut. The later rounds' 8 stretches (9 at cap 4) went to the operator as a junk/real sheet (kept in Public's
  scratchpad, since it holds transcript text); a stretch called real is excluded, so the
  operator's answers can only remove rows from the prediction.

  **Operator's call, 2026-12-23** (in database's chat): all 8 later-round stretches are junk and
  are cut; none is excluded (273 round 2, 687 rounds 2 and 3, 2565 rounds 2 and 3, 3185 round 2,
  3407 round 2, 3484 round 2). **And in Public's chat, 2026-12-23,** on the cap-4 sheet
  (`later_sheet.py`, scratchpad): item 687 round 4, raw seqs 111-130, is junk, cut it.
- **The loops in the ad-free document** (`0085_asr_loops_cut/adfree_map.py`, on the exact
  placement): of the 862 raw segments the 134 loops touch, 854 are in the current ad-free document
  with the same `(start_ms, end_ms, text)`, and 8 are not there at all, the ad cut having dropped
  them (item 503, raw seqs 376-382, and item 2601, raw seq 716). 111 items keep the raw seqs; 21
  sit at other seqs because an earlier ad cut renumbered them, which is why Eval's seq-by-seq
  test counted 23 items as unaligned. No loop segment is in the ad-free document with other text.
  So the ad-free cut matches segments by times and text, and items 503 and 2601 are cut in raw
  only.
- **What the cut keeps:** the stretch's first gram is the first one seen before, so it starts one
  repeating unit into the passage. Cutting exactly the stretch keeps the passage's first unit, for
  the 27 loops flagged on speed alone too (2 of them have no unit). The fixture test pins this.
- **The guardrail inventory** in Eval's study, §2: no guardrail looks for repetition or words per
  second on the main transcript, and none of the loop signals is stored. The ingest-time guardrail
  is Ingestion's, in Common; this change repairs only what is stored.
- **The model for a rows cut:** `0082_adfree_cut_on_rows` (record and
  `upgrade/migrations/m0082_adfree_cut_on_rows.py`). It cuts segments from a served document's
  rows, renumbers them, and moves every surface built on them (the document, evidence and search
  chunks, the ad map, the KG pairs only in the cut text), with receipts and an undo.
- **Untranscribed speech** today: `transcription/gap_recovery.py` reports gaps under a diarized turn
  as `untranscribed_speech`, and `workflow/episode_processor.py:994-997` puts that list in the
  episode's provenance. On rows it is the `untranscribed_speech` array of the item's
  `corpus.item_sidecars` row of kind `asr` (entries `{start, end, speaker, duration_s}`; an array on
  1,509 of 3,762 asr sidecars on `rhx_clone_rebuild4`).
- **Common #200,** `b4a646bb` on batch-4/common: a bundled GI quote string that is a decoding loop
  is cut at its onset. A different loop (the GI model's output, not the transcript); no overlap
  with this change's rows.

First re-scan, 2026-12-23, Public's own implementation of the rule from the study's text
(`0085_asr_loops_cut/scan38.py` with `ro38.py`, read-only as `corpus_ro` on `rhx_clone_rebuild4`, prod's 2026-12-18 dump with batch
3's migrations applied):

- ASR items: 3,761. An item is ASR when a processing manifest for it has an `asr` stage, joined on
  `content_items.natural_id` (3,762 manifests' episodes, 3,761 found as items).
- Loops: 156 on 145 items, 144 served; 7,264 loop words.
- Against Eval's 134 items: 133 in both, 12 only in this scan (items 19, 706, 1458, 1530, 2149,
  2733, 2760, 2785, 3193, 3273, 3374, 3464), 1 only in Eval's (6667).
- Position: mid 45, last 5% 45, past the audio's end 66. Eval's: mid 24, last 5% 91, past the end
  19. This scan measures "past the end" as a segment's `end_ms` over `content_items.duration_s`,
  which is likely not what Eval measured against.

The two implementations differ in details the text does not fix. Eval's answer, from its code:
tokenization by `norm_words` over the joined segment text, the 300-word window between 8-gram
starts, the span from word indices, the unit test over periods up to 150, "last 5%" as a word-index
fraction, and "past the end" as more than 1 s past `duration_s`. That first scan is superseded.

Re-scan on Eval's code, 2026-12-23: `0085_asr_loops_cut/run_eval28.py` runs the four scripts of
eval-data `28d40492` unchanged on `rhx_clone_rebuild4` as `corpus_ro` (it answers their
`docker inspect` with a placeholder and hands them the read-only engine; no password is read).
Output:

```text
episodes with an asr sidecar and a raw transcript: 3762
flagged: 134  served: 133  sources: 44  models: {'faster-whisper-large-v3-turbo-ct2': 132, 'MOSS-Transcribe-Diarize:speech_coverage_failover': 2}
 end (last 5%): 110  mid: 24  past audio end: 19  loop words: 6673
 mid-episode audio under loops (s): 1210
{"items": 134, "aligned": 111, "quotes": 7, "insights": 7, "insights_shown_approx": 7}
```

- `scan2.jsonl`, `loops15.jsonl` and `final_ids.json` have the sha256 Eval's README lists for
  `rhx0081q` (`1b90556c…`, `df1beef3…`, `7cab0725…`): batch 3's migrations changed no raw
  transcript row the scan reads.
- `gi_overlap.jsonl` differs (`213f08b0…`, Eval's `626fa72e…`) on three rows only: items 1, 37 and
  1045 are no longer ad-free-aligned over the loop, so 111 items align, not 114. The 7 quotes and
  7 insights are the same.
- **That difference is 0082's cut, not the clone** (Eval's check). Ad-free segment rows per item,
  before and after 0082, from 0082's own list and its receipts on this clone (run 67, receipts
  of `target_table = 'segments'`; the receipts cover the rows from the first cut seq on):

  | Item | Raw rows | Ad-free before 0082 | 0082 dropped seqs | Ad-free after (now) |
  | --- | --- | --- | --- | --- |
  | 1 | 568 | 568 | 21 (0-20) | 547 |
  | 37 | 517 | 517 | 7 (13-17, 246, 516) | 510 |
  | 1045 | 2,036 | 2,036 | 1 (235) | 2,035 |

  Before 0082 each ad-free document had the raw one's row count; after it, none does.
- **Which count the cut uses:** neither. The plan is to find each loop's ad-free rows by matching
  the raw loop segments' `(start_ms, end_ms, body)`, the way 0082 matches kept segments
  (`comparable_bodies`), not by seq or row count. Not built yet.
- **The target list is these 134 items,** `final_ids.json` sha256 `7cab0725…4499`. The rule keeps
  one stretch per item (`loops15.jsonl` has one row per item).

## 2. Outcome and baseline

Baseline on `rhx_clone_rebuild4` (prod's 2026-12-18 dump with batch 3 applied), 2026-12-23, from
the re-scan above and `0085_asr_loops_cut/l3_38.py`:

| Number | Baseline | Source |
| --- | --- | --- |
| L1 loop words (raw) | 6,673 | `final.py` |
| L2 loop items | 134, 133 served, 44 sources | `final.py` |
| L2 by position | last 5% 110 (past the audio's end 19), mid 24 | `final.py` |
| L3 mid windows without an `untranscribed_speech` entry | 24 of 24 (1,210 s) | `l3_38.py` |
| L4 GI quotes on loop text | 7 quotes, 7 insights, on items 787 (1), 1013 (1), 2958 (1), 3181 (1), 3407 (3) | `gi_overlap.py` |

L1 counts the whole stretch, the first unit included; the prediction will subtract the kept unit.

The 7 quotes (database, 2026-12-23, on 0082's precedent of deleting evidence over cut ad copy):
a quote whose text is the loop is deleted with the cut text, and an insight left with no
supporting quote goes with it. The prediction lists each by id per item, with receipts so the
undo restores them.

The 7 quotes by id (`0085_asr_loops_cut/gi_ids.py`, `loop_share.py`, read-only on
`rhx_clone_rebuild4`). "Loop share" is the share of the quote's characters inside the loop's
exact word span. Each quote's stored span reproduces its stored text.

| Item | Evidence | Loop share | Insight | Its other supports |
| --- | --- | --- | --- | --- |
| 787 | 130326 | 35% (91 of 263) | 66129 | 2 |
| 1013 | 288188 | 92% (58 of 63) | 147669 | 0 |
| 2958 | 240689 | 50% (67 of 133) | 123047 | 2 |
| 3181 | 152009 | 81% (139 of 172) | 77124 | 2 |
| 3407 | 221456 | 99% (311 of 315) | 113069 | 2 |
| 3407 | 221458 | 99% (311 of 315) | 113070 | 1 |
| 3407 | 221483 | 99% (311 of 315) | 113090 | 0 |

All 7 insights are grounded and visible.

Ruling (database, 2026-12-23, on this table): **all 7 quotes are deleted, none trimmed.** Trimming
a quote's span would be a new operation with its own undo and verify, to save two partly real
quotes (787 at 35%, 2958 at 50%) whose insights keep 2 other supports each. The insights left
with no support, 147669 (item 1013) and 113090 (item 3407), are deleted with them; 66129, 123047,
77124, 113069 and 113070 keep theirs.

The change's own numbers, defined:

- **L1, loop words served:** words inside a flagged stretch of a served episode's current raw and
  ad-free documents, after each stretch's first unit.
- **L2, loop items:** served items with at least one flagged stretch.
- **L3, mid-episode windows without an untranscribed-speech entry:** flagged mid-episode stretches
  whose window has no `untranscribed_speech` entry.
- **L4, GI quotes on loop text:** quotes whose evidence span overlaps a flagged stretch, and the
  insights they support, by id.

## 3. Diagnosis by loss

_TODO._ One cause, the recogniser's loop, so the ranking is by position (end of file, past the
audio's end, mid-episode): what each costs a reader, from stored rows.

## 4. Prediction

Dated: 2026-12-23T11:18Z; revised 2026-12-23T11:38Z for the label fix (section 1), still before
the migration exists. The 11:18Z numbers that moved: L1 6,910 cut (later rounds 237); 2565's
later rounds 20 and 19 words; raw 863 dropped, 59 trimmed, 3,295 renumbered; ad-free 857
dropped, 57 trimmed, 3,270 renumbered; item 687 left at stretch (142, 161). Nothing else moved.

**Amended 2026-12-23 (database D1 and D2), before the clone dry run.** The migration and its
tests existed by then; the amendment's integers come from the same read-only probes, re-run with
the new code (`predict_0085.py`, `removed_check.py`, `reconcile_0085.py`, `rounds_cap.py`), not
from a run of the migration. What moved, cap 3 → cap 4: L1 6,905 → 6,925 cut (later rounds 232 →
252, 8 → 9 rounds), words removed 6,906 → 6,926; L2 1 → 0; L3 entries 31 → 32 (round 4: 1); raw
864 → 884 dropped, 3,294 → 3,274 renumbered; ad-free 858 → 878 dropped, 3,269 → 3,249
renumbered. Item 687 has no word timings and no evidence or chunk over seqs 111-130, so the
timing, evidence and chunk numbers do not move. D1: ad maps written 132 → 134, the 2 stale maps
rebuilt (section "The 2 ad maps" below). Nothing else moved.

**Amended 2026-12-24 (eval's C11, the operator's calls in Public's chat 2026-12-23), before the
clone dry run.** The same probes re-run with the C11 code, not a run of the migration:

- **Rule 2, measured first (`partial_tail.py`):** of 143 stretches over all rounds on the 134,
  141 have a period, and 15 end on a partial final repetition with a word after it (15 items,
  1-9 words each, 53 in all; 3484 seq 77 is one). The operator: keep the tails. The cut now ends
  at the last whole repetition (`asr_loops.whole_units_end`); a stretch shorter than its unit, or
  ending the transcript, is cut whole. After it the same probe finds 0.
- **Item 3576** keeps round 1's 2 tail words, and the rule then flags the promo line once more
  (raw seqs 306-307, 18 words, fired on speed): a new later round, judged junk by the operator.
  Its kept tail is followed by a 10-word remnant of the loop, under the rule's 15-word minimum;
  the operator kept rule 2's "a word follows" test as built, and the remnant is a known residue.
- **Rule 1:** a stretch across a join is cut when every 8-gram in it occurs, contiguous, anywhere
  in the uncut transcript (a set of the uncut 8-grams, `asr_loops._grams_in`), and left
  (`LEFT_ACROSS_JOIN`, listed) when one gram exists only because of the join, or when it is
  shorter than a gram. "Anywhere" is the step-5 review's reading of the rule's words: a gram a
  join made also passes if the same 8 words occur elsewhere (a repeated ad read). Eval to confirm
  that reading. On the 134 at cap 4: 0 stretches across a join, so it changes nothing here.
- **Step-5 review of C11** (fresh Sonnet reviewer, read-only, 7 mutants): GO WITH CONDITIONS.
  The transcript-ending guard of rule 2 survived its mutant, and the prefix check was pinned only
  by scripted join tests. Two direct tests added; the guard's mutant now fails a test.
- **What moved, cap 4 → C11** (`rounds_cap.py` 4, `predict_0085.py`, `removed_check.py`,
  `surface_checks.py`, `reconcile_0085.py` "RECONCILE: PASS"): 15 items. Stretch words 6,925 →
  6,890, words removed 6,926 → 6,891; later rounds 9 on 6 items → 10 on 7; raw 884 → 881
  dropped, 55 → 56 trimmed, 3,274 → 3,189 renumbered; ad-free 878 → 875, 53 → 54, 3,249 →
  3,164; timing words wholly cut 2,942 → 2,913. Evidence and chunks over and after a cut,
  untranscribed entries (30 windows from 32 mid-episode rounds, restated below), the ruled
  insights and quotes, and the ad maps do not move.

On `rhx_clone_rebuild4`, from `0085_asr_loops_cut/rounds.py` and `predict_0085.py` (the planned cut
in memory, read-only). Written before the migration exists. The detector port, `exact_stretch`,
`plan_cut` and `cut_until_clear` came first, on database's rulings (section 1).

**Population.** Reached: the 134 flagged items (133 served). Not reached: the other 3,628 ASR
episodes, publisher transcripts, articles. A segment of a reached item is edited only when
`cut_until_clear` cuts words in it.

**The change's own numbers:**

| Number | Before | After (predicted) |
| --- | --- | --- |
| L1 loop words served (raw), cut by round | 6,673 in the rule's stretches | 6,925 in the stretches cut: round 1 6,673; later rounds 252 (9 rounds on 6 items). Words removed (`removed_check.py`): 6,926, which is these less 3 label words kept (687 r1, 2325 r1, 2565 r2) plus 4 label words of dropped segments outside the stretches (687 r1, 2565 r1) |
| L2 items the rule flags | 134 | 0 (item 687's fourth stretch, words 141-160, 20 words, is cut in round 4) |
| L3 round-1 mid-episode windows without an `untranscribed_speech` entry | 24 of 24 | 0; 30 entries added in all, one per distinct window of the 32 mid-episode rounds (round 1: 24, round 2: 5, round 3: 2, round 4: 1); on 3407 and 3484 two rounds trim one segment and name one window |
| L4 GI quotes over loop text | 7 on 7 insights | 0: evidence 130326, 152009, 221456, 221458, 221483, 240689 and 288188 deleted; insights 147669 and 113090 deleted (no support left) |

The later rounds, by item and round (words): 273 r2 (15); 687 r2 (48), r3 (46), r4 (20); 2565
r2 (19), r3 (15); 3185 r2 (18); 3407 r2 (29); 3484 r2 (42). Their positions, `loop_words`, `wps`,
`period` and the test that fired are in section 1's table.

**Rows, by document** (the cut's final edit per segment). Reconciled with the rounds
(`rounds.jsonl`, raw): trims 53 in round 1 + 4 in later rounds = 57 edits. 2 segments are
trimmed in two rounds (3407 seq 105 and 3484 seq 76, each in rounds 1 and 2) and count once;
none is trimmed and then dropped: 57 − 2 = 55 trimmed. Drops: 807 + 77 = 884, no segment
dropped twice. Ad-free: 8 of the raw edits have no ad-free segment with the same times and text
(item 503 seq 376 trimmed and seqs 377-382 dropped; item 2601 seq 716 trimmed), so 884 − 6 = 878
dropped and 55 − 2 = 53 trimmed.

The step-5 checks that can fail (`0085_asr_loops_cut/reconcile_0085.py`, read-only, exit 1 on a
failure):

```text
item 273: later rounds edit raw seqs [920, 921, 922, 923]; outside the judged stretches: none
item 687: later rounds edit raw seqs [4, ..., 26, 71, ..., 86, 111, ..., 130]; outside the judged stretches: none
item 2565: later rounds edit raw seqs [12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23]; outside the judged stretches: none
item 3185: later rounds edit raw seqs [27, 28, 29, 30, 31]; outside the judged stretches: none
item 3407: later rounds edit raw seqs [105]; outside the judged stretches: none
item 3484: later rounds edit raw seqs [76]; outside the judged stretches: none
raw drops: round 1 807 + later 77 = 884; final 884
raw trims: round 1 53 + later 4 = 57, less 2 repeat trims, less 0 trimmed then dropped = 55; final 55
ad-free: raw 884 dropped / 55 trimmed, less the raw edits with no ad-free segment (6 / 2) = 878 / 53
RECONCILE: PASS
```

At cap 4, before the operator's call on round 4, the same script printed `FAIL item 687: later
rounds edit unjudged seqs [111, ..., 130]` and `RECONCILE: FAIL`; seqs 111-130 joined `JUDGED`
only after that call.

- **Reconciliation:** the round sums, less repeat touches, against the final counts above.
- **No trim left empty or label-only:** each trimmed segment must keep a word character past its
  label prefix. A probe gives `False` for `'\nSPEAKER_02:'` and for `''`.
- **Later rounds stay inside the operator's call:** every raw seq a later round edits must be
  among the seqs the 9 judged stretches edited (the script's `JUDGED`). A copy
  with seq 12 taken out of 2565's judged set prints
  `FAIL item 2565: later rounds edit unjudged seqs [12]` and `RECONCILE: FAIL`.

Why flagging and the cut differ on labels (Eval, 2026-12-23): the reference counts `SPEAKER_06`
as words because the `_LABEL` strip in its `wer.py` (`^[A-Z][A-Za-z .'-]{0,40}:`) allows no digits
or underscore. So flagging counts diarization labels, and stays as registered; the cut removes
spoken words only.

| Rows | Raw | Ad-free |
| --- | --- | --- |
| documents rewritten (body and sha follow the segments) | 134 | 132 (items 503 and 2601's loop segments are not in ad-free; their ad-free documents are not touched) |
| segments dropped | 884 | 878 |
| segments trimmed | 55 | 53 |
| segments renumbered (a seq after a dropped one) | 3,274 | 3,249 |
| evidence rows over a cut segment | 0 | 8: the 7 deleted, and 332872 kept with its offsets moved |
| evidence rows after a cut (seq or offset moves) | 0 | 908 |
| search chunks over a cut segment (rebounded, or deleted when every segment is cut) | 0 counted on raw | 156 |
| search chunks after a cut (seq or offset moves) | 0 counted on raw | 360 |

Evidence 332872 (item 6667, seqs 645-649) shares a cut segment, but none of its 366 characters
lies inside the loop (`loop_share.py`, exact placement), so it is not loop text and stays. Its
insight 170989 keeps both supports. The other 7 quotes' loop shares on the exact placement:
130326 35%, 152009 80%, 221456/221458/221483 98%, 240689 47%, 288188 92%.

**Step-5 review, 2026-12-23** (a fresh reviewer, sonnet, read §1-4 and the full sheet: 55
trims, 8 later cuts, evidence 332872). Verdict: GO WITH CONDITIONS. Every §4 integer reconciles,
and no finding moves one. The rows it named:

- **3484 seq 77** (round 2's trim): the stored continuation's first word is also the last word of
  the loop's three-word unit, and a real sentence follows it. The stretch ends on that word, so
  the cut takes it. Whether it is the loop's truncated last unit or the sentence's first word is a
  ruling for database and Eval. **Ruled (database and Eval, 2026-12-23): cut as now, no
  exception.** By the rule's own test the word closes an 8-gram seen within 300 words, so it is
  loop text: the truncated last unit, with the same three words just before it. An exception
  would be a new placement rule fitted to one case after the data was seen, and unmeasured
  elsewhere. The kept text still reads as a sentence. Known edge: a stretch can end on the first
  word of real speech when that word is also the unit's last.
- **The trim also dropped seq 77's leading space**, along with 4 other trims that start at a
  continuation's first word. That is a defect in `plan_cut`: a continuation row is stored as
  `" body"`. It is fixed in edbd3ae00. Test `test_a_trim_at_a_continuation_s_start_keeps_its_leading_space`
  failed first, and the regenerated sheet has 0 such trims. No count moves (`predict_0085.py`,
  `reconcile_0085.py` re-run: same counts, `RECONCILE: PASS`).
- **6667 seqs 675-676:** the cut removes a 17-word sentence that is not a repeating unit. It is
  flagged on speed alone (5.2 w/s), and the sheet shows no earlier copy of it. The operator ruled
  6667 cut (§1), so it stays. It is the weakest cut on the list.
- **Edge remnants** (503 seq 376, 2648 seq 1377, 1370 seq 514, 273 seq 920, 1822 seq 591, 1835
  seq 906, 1845 seq 3513, 2362 seq 532, 3576 seq 307, and the sign-off rows): a trimmed segment's
  kept text is a partial unit, because the stretch starts one gram in. The reviewer found no real
  word lost and no label split or removed. It could not confirm that an earlier segment holds each
  full first unit.
- **Residue** (cosmetic, nothing real lost): 3609 seq 416 keeps a five-word phrase twice; 936
  seq 732 and 2599 seq 357 end in a word fragment; a few rows show a doubled comma.

Transcript text stays out of this record: rows are named by item and seq, and the text is on the
review sheet in Public's scratchpad. Earlier commits on batch-4/public quoted a few fragments
here (d457e336a, edbd3ae00); this revision removes them.

- **Part C** listed no cut segment for 332872. The sheet compared the evidence row's ad-free seqs
  with raw seqs; the sheet is fixed, and it now shows raw 675 as ad-free 649, inside 645-649. The
  quote ends with seq 675's kept prefix and holds no loop text, so it is kept.

**Amendment, 2026-12-23: every surface the raw and ad-free cut moves** (found by schema while
building the migration, after step 5; database's and Eval's conditions: list by schema, explain
the 2 ad maps, check the excised ranges, measure the alignment; a fresh reader reads this
amendment). `0085_asr_loops_cut/surfaces.py` lists every foreign key to `documents` or
`segments` (`pg_constraint`), every column named like a seq, offset, length or index, and every
JSONB column's keys on the 134 items (per sidecar kind and enricher). Then `surface_index.py`,
`surface_checks.py` and `admap_cause.py` measure the ones that could move.

| Surface | Holds | Moved by the cut | How, or why not |
| --- | --- | --- | --- |
| `segments` (raw, ad-free) | seq, text, times | yes | the cut (above) |
| `documents` | body sha, version | yes | corrected, as 0082 |
| `evidence` | seqs, offsets, char span | yes (ad-free) | above: 7 deleted; evidence 332872 kept with its offsets moved; 908 rows after a cut moved |
| `search_chunks` | seqs, offsets | yes (ad-free) | above: 156 over, 360 after |
| `insights` | FK to the document, `position_hint` | 2 deleted | the rest have no seq or offset: not moved; their dependents in the next rows |
| `insight_support`, `insight_attribution`, `insight_mentions` | FKs to the deleted insights and evidence (cascade) | 7 support rows (the 2 insights' 2 among them), 1 attribution, 20 mentions | deleted through `ctx.rows` before their parents, as 0082 does (below) |
| `cluster_members`, `clusters.member_count`, `canonical_insight_members`, `canonical_insights` | FKs to insights | 0 rows on the 2 insights | as 0082: a `cluster_members` row found at apply time is deleted and its cluster's `member_count` lowered; a canonical row is a refusal |
| `embeddings` (kind `insight`, `quote`, `transcript`), `nli_scores` | text ids, no FK | 2 `insight` and 7 `quote` rows; `nli_scores` 0; the deleted chunks' `transcript` rows: reported by m0085's dry run, not yet measured | left for the targeted index step (rung 3), as 0082 left its 5 (below) |
| `podcast_word_timings.words` | one list per raw segment: `[start, end, word, p]` | yes, 123 raw documents | dropped segments' lists removed and the list re-indexed; trimmed segments' wholly cut words removed |
| `podcast_ad_maps.body` | `source_length`, `chars_removed`, `excised_ranges` (raw character ranges) and `excised_texts`, pre- and post-roll cut points | yes, all 134 maps | `source_length` less the removed characters; each range and cut point after a cut shifts by the characters removed before it; items 503 and 2601 shrink range 2; items 273 and 2974 are first rebuilt from the current documents (below) |
| `item_sidecars` kind `turns` | `segment_idx` lists, `char_start`/`char_end` on the raw body, `source.segments_sha256` | yes, 132 | re-derived for the cut items through `stage_hooks.turns_document_from_rows` (below) |
| `item_sidecars` kind `asr` | times only (`untranscribed_speech`, `stretched_words`, `unpunctuated_windows`) | 30 entries added | times are unchanged by the cut |
| `enrichment_outputs` `insight_density`, `insight_sentiment` | insight ids; `segment` is early/mid/late by time | the 2 deleted insights' entries | the two enrichers re-run for items 1013 and 3407 (below) |
| `item_sidecars` `bridge`, `context`, `speaker_diagnostics`; `item_nodes`, `item_entities`; `content_items` attrs | names, ids, talk time | no | no seq, offset or length |

Measured on `rhx_clone_rebuild4`:

- **Word timings align on every trim that has them:** 55 trimmed raw segments; 1 is on an item
  with no timings; on the other 54 the timing words' `norm_words` reproduce the segment's spoken
  words exactly, and an in-order diff of the words before and after the cut cuts no timing word
  in two (2,942 wholly cut, 433 wholly kept). No item is refused for alignment.
  - Those counts leave out the 2 timing words whose text normalises to no spoken word (a
    punctuation token), counted by where they sit (`surface_checks.py`): 1 outside every cut and
    1 at a cut's edge, 0 inside a cut. **The rule:** an empty word is removed only when the nearest
    worded neighbours it has (one at a list end, else two) are all wholly cut; otherwise it is
    kept. A partly cut neighbour counts as kept. Both are kept.
- **Excised ranges are raw-body character ranges:** 47 of 48 ranges equal the raw body's
  `[a, b)`. The 48th is item 273's first range.
- **The 2 ad maps whose `source_length` is not the raw length** (`admap_cause.py`):
  - item 273: the map says 65,977 characters and the raw body has 66,307. 0080
    (`host_names_guarded`) rewrote 228 of its raw segments, and the body grew.
  - item 2974: 59,396 against 59,390. 0072 (`published_names_completed`) rewrote 154 of its raw
    segments, and the body shrank.
  - Both migrations renamed speaker labels after the map was built and left the map as it was,
    so the two maps were stale before 0085, and item 273's first range now names text the raw
    body no longer holds. Shifting their offsets would compound the error.
  - ~~Ruled (database and Eval, 2026-12-23): cut both loops and leave both ad maps untouched.~~
    Superseded the same day by database's D1: **0085 rebuilds both maps from the current
    documents, then moves them with the cut like the other 132.**
  - **How the two are rebuilt, from stored evidence only.** A general rebuild (the ad-free body
    aligned into the raw body, `admap_rebuild.py`) is not exact: on the 132 good maps it gives
    the stored ranges on 114 and differs on 18 (a range edge one character off where a space
    could go either side, and ad cuts inside segments). So 0085 names each map's ranges in
    `REBUILT_MAPS` and checks them, instead of deriving them:
    - **item 2974:** the map holds no range (`chars_removed` 0, no pre- or post-roll point), and
      today's ad-free body is today's raw body whole. Rebuilt: no range, `source_length` the raw
      length.
    - **item 273** (`admap_273.py`): the stored range `[0, 88)` ended 1 character into old seq 1,
      which started at 87. 0080's only receipt before seq 2 is its label rename of seq 0, and
      today seq 1 starts at 93, so the same point is 94. Today's ad-free body is the raw body
      without its first 94 characters, and 94 is the only prefix length for which that holds.
      Rebuilt: range `[0, 94)` with its current text, `preroll_cut_end` 94.
    - **The apply refuses** (`rebuilt_map`) unless the map is stale, its ranges are in order
      inside the raw body, each pre/post-roll point is a range edge, the map is on the served
      ad-free document, and that document is the raw body without exactly those ranges. A stale
      map not in `REBUILT_MAPS` refuses the run. The other keys (`preroll_pattern_hits`,
      `postroll_pattern_hits`) are kept as stored.
    - **Verify** checks each rebuilt map against the record's ranges moved by the cut, that its
      ad-free document is the raw body less its ranges after the cut, and that both were
      written.
  - **0085 writes every row through `ctx.rows`, never through the corpus writer.** The writer
    replaces a document's body by clearing its derived rows (`db/corpus_writer.py`
    `_clear_cut_rows`, `_CUT_FROM_BODY`), and those rows include the ad map and the word
    timings. Going through it would delete the 273 and 2974 maps, which verify would then catch
    (each must be written with the record's ranges). 0082 writes the same way (`m0082_adfree_cut_on_rows.py`).
  - The maps' readers (Common at 52ac36d0, read only). In Public no code reads a map's offsets
    outside migrations; `db/corpus_writer.py` and `db/importers/podcast_modules.py` write and
    delete maps:
    - `insight_stage/episode.py` reads the stored row and writes it beside the served ad-free
      base when a GI run rebuilds that base;
    - `gi/ad_regions.py` and `workflow/adfree_transcript.py` write maps when the ad cut runs;
    - `ad_time_intervals` re-detects ads from segment text on each call and reads no stored
      map;
    - `upgrade/migrations/voice_rewrite_derived.py` moves a map's offsets on a raw change,
      and skips a map whose `source_length` is not the raw length.
  - **The reader check's result** (Eval's trace at Common 52ac36d0, accepted by database):
    - GI uses the stored map only for a run counter, never for offsets into text.
      `insight_stage/episode.py:355-360` reads `chars_removed`, `preroll_cut_end`,
      `postroll_cut_start` and `source_length`, for
      `pipeline_metrics.record_ad_region_excision`.
    - So the only effect of the two stale maps is on a GI re-run of 273 or 2974: that run's
      post-roll character count is off by about the characters cut. No quote, segment or
      served text uses the maps' ranges, and nothing serves them to a user.
    - Prod re-runs no GI on stored items, under the stored-evidence rule.
    - That skew was there before 0085; the rebuild above removes it.
- **Ad map ranges the cut reaches** (`surface_checks.py`, raw characters removed against each
  excised range and pre/post-roll point): items 503 and 2601, range 2 on each. These are the two
  items whose loop segments are not in the ad-free document (section 1): the loop lies inside an
  ad the ad cut already removed. **Ruled (database and Eval, 2026-12-23): shrink the range** by
  the characters cut inside it, with its `excised_texts` entry changed to match. The verify
  checks that the range equals the new raw text at `[a, b')`, and that the ad-free document is
  byte-identical before and after.
- **`chars_removed` and `source_length`** (`admap_fields.py`): all 134 cut items have an ad map.
  On all 134, `chars_removed` equals the sum of the `excised_ranges` lengths. `source_length`
  equals the raw body's length on 132; the other 2 are 273 and 2974 (above), rebuilt first.
  - **The rule:** on the 134 maps 0085 writes, `source_length` becomes the new raw length.
    `chars_removed` stays the sum of the range lengths, so it is unchanged except on 503 and
    2601, where it drops by the characters the range-2 shrink removes.
  - **The verify, on the 132:** `chars_removed` equals the sum of the range lengths, and
    `source_length` equals the new raw length. Each range's `excised_texts` entry equals the
    new raw text at that range.
- **The turns sidecar indexes the raw document:** its `source` names the raw segments file, and
  on all 132 its character spans sit inside their `segment_idx` segments' raw range. The turns
  derivation (0076's, which Ingestion owns) builds it from rows. **Ruled (database and Eval,
  2026-12-23): ladder rung 4.** After the cut, 0085 re-derives the turns document for each cut
  item, rather than shifting another module's indexes by hand.
  - **The route** (Ingestion, 2026-12-23): the public hook
    `stage_hooks.turns_document_from_rows(rows, language, transcript_path)`, which returns
    `(doc, how)`, as 0080 already uses it (the refusal in `apply_rows` just after
    `m0080_host_names_guarded.py:580`, the call at `:735`). 0085 refuses to run when
    `stage_hooks.provides_turns_document_from_rows()` is false, and imports no private package
    (ADR-170). The installed stage answers it with 0076's own build. Common pins that the two
    are equal in `tests/unit/upgrade/test_turns_document_from_rows_hook.py`, and in
    `tests/integration/upgrade/test_turns_hook_equals_0076.py` (batch-4/common 93dd16e76). The
    second test compares the hook with what 0076's apply stored, on seeded rows.
  - **A cut item whose hook answer is `(None, how)`** while it has a stored turns document is
    refused, with `how` in the refusal. 0085 never deletes a turns sidecar. The 2 cut items with
    no turns document stay without one.
  - **The inputs 0085 passes**, the ones 0076 reads: the item's latest raw transcript rows
    (`item_id, seq, start_ms, end_ms, speaker_label, text, voice_id, speaker_role, voice_type`,
    `ORDER BY seq`), `content_items.language`, and the latest
    `audio_fingerprints.transcript_path` (by `recorded_at DESC NULLS LAST`, then digest).
  - The new document is written through `ctx.rows` on the `item_sidecars` row
    `{item_id, kind: "turns"}`, so the old one is in the receipts and the undo restores it.
  - The verify checks:
    - every span sits inside its segments' raw range (strictly: `surface_checks.py` measures
      the 132 stored documents this way, all inside), and every `segment_idx` exists, on all 132;
    - the derivation's own shape check (`shape_problems(body, rows)`) passes on each new
      document. This is the independent check. A second build from the same rows only shows
      the build is deterministic;
    - the uncut items' turns are byte-identical;
    - re-deriving an uncut item reproduces its stored turns, a check that fails if the
      derivation has drifted.
- **Turn ids and the translation surfaces** (Ingestion's and database's point, 2026-12-23):
  turn ids are ordinal (`t0001`, ...), so a cut that drops or joins a turn renumbers every later
  `turn_id`. A translation's units are `<turn_id>.uNN`, so a non-English item's translation
  sidecar and English render would keep the old ids. Measured (`translation_check.py`):
  - all 134 cut items are English (`content_items.language` = `en` on 134, none other);
  - their sidecar kinds are `asr`, `bridge`, `context`, `speaker_diagnostics` (134 each) and
    `turns` (132): no translation sidecar;
  - their documents are `transcript` `raw` and `adfree` (134) and `cleaned` (132): no English
    render;
  - of the JSONB keys `surfaces.py` lists on the 134 (the top level, and one level into lists),
    only the turns sidecar's hold `turn_id`. That is a key listing, not a search for the id
    values; the refusal rule above does not depend on it.
  - all three counts are on the clone. Prod is checked by the refusal at apply time.

  So no translation surface carries the ids on any cut item, and renumbering moves nothing
  outside the turns document. **Accepted (database, 2026-12-23): refuse.** 0085 refuses any item that has a
  translation sidecar or a non-English language, and a verify checks that none of the cut items
  has one. That refuses 0 of the 134 today. Prod is checked by the same rule at apply time.
- **Reviewer verdict files** (database's point, 2026-12-23): the step-8 files
  `upgrade/verdicts/<id>.tsv` (Public 0072; Common 0031 to 0064) carry `segment_idx` and
  `line_sha256`.
  - **What reads them:** only a list migration when it applies (`reviewer_verdicts.load`, from
    0072's `_applied` in Public and each list migration in Common). `load` checks each row's
    format: a basis from the closed set, an integer `segment_idx`, a 64-hex `line_sha256`. It
    never compares the hash with a stored segment. No server, API or viewer code reads them
    (`grep reviewer_verdicts` in Public's `src` and `web`, and Common's `src` outside its
    migrations).
  - **What 0085 reaches:** `verdict_overlap.py` over both directories in one run (Public
    `src/podcast_scraper/upgrade/verdicts`, and Common's) reads 15 files. 61 rows name a cut
    item and a `segment_idx`. `verdict_shift.py` sets those against the simulated raw cut
    (`simulate.py`'s output):
    - 59 rows are untouched;
    - 2 are renumbered, both item 2325 at `segment_idx` 832, one in Common's 0049 file and one
      in Public's 0072 file. Each moves down by 6.
    - No row's segment is dropped or trimmed.
  - **The hashes already differ from today's rows** (`verdict_coord.py`, which hashes each
    variant's segments within 10 seqs of a row's `segment_idx` and prints the matches):
    - on the first 6 rows of Public's 0072 file that carry a `segment_idx` (`--first 6`), 1
      matches, at its own seq in both variants;
    - item 2325's row matches no segment in either variant.

    So the files record what the reviewer read at their `reviewed_commit`, before later
    migrations renamed labels, and they do not point into today's rows. This is a sample of 6
    plus the renumbered row, not all 61.
  - **Accepted (database, 2026-12-23): leave the files as they are.** They are frozen inputs of
    applied migrations, and 0085 changes no file under `upgrade/verdicts/`. The 2 renumbered
    rows are named here.
- **What depends on the 2 deleted insights and 7 deleted evidence rows** (`insight_surfaces.py`,
  every foreign key to `insights` and `evidence` from `pg_constraint`, all `ON DELETE CASCADE`,
  plus the text-id tables). `surfaces.py`'s scan covers only keys to `documents` and `segments`,
  so it could not see these.
  - `insight_support`: 7 rows on the 7 evidence rows, the 2 insights' 2 among them;
    `insight_attribution`: 1; `insight_mentions`: 20. 0085 deletes each through `ctx.rows`
    before its parent, with `item=` on a table without `item_id`, as 0082 does (the framework
    refuses a delete that would carry rows away by cascade).
  - `cluster_members`, `canonical_insight_members`, `canonical_insights` (as representative):
    0 rows on the clone, so no `clusters.member_count` is lowered there. At apply time 0085
    handles them as 0082 does (`m0082_adfree_cut_on_rows.py`, the reviewed plan):
    - a `cluster_members` row is deleted and its cluster's `member_count` lowered;
    - 0082's refusals hold: a cluster whose `member_count` is not its member count, or one left
      empty;
    - a `canonical_insight_members` or `canonical_insights` row naming a deleted insight is a
      refusal.
  - The script's insight and evidence ids are the record's 2 and 7, written into it.
  - `embeddings`: 2 `insight` rows and 7 `quote` rows; `nli_scores`: 0. The table has no foreign
    key and is insert-only for a migration (`PROJECTED_RECEIPTS`, `upgrade/rows.py`). So these
    rows stay, unreferenced, until the targeted index step (rung 3) drops them, as 0082 left its
    5 `insight` rows. Until then `corpus_checks`' `natural_id_refs` check reports them. The
    `transcript` rows of the chunks the cut deletes are in the same position. m0085's dry run
    will report their count (no script here measures it),
    because the 156 chunks are not yet split into rebounded and deleted.
- **Enrichment outputs:** `insight_density` and `insight_sentiment` list insight ids, so the 2
  deleted insights leave entries behind. **Ruled (database and Eval, 2026-12-23): ladder rung
  4.** After the apply, the two enrichers are re-run, outside the migration's transaction.
  - **Both are deterministic.** `insight_density` splits each insight's supporting quotes by
    their start time into thirds of the episode, falling back to `position_hint` order only when
    times are missing. A cut moves offsets, not times, so on the items that keep their insights
    its output does not change;
    `insight_sentiment` uses VADER's bundled lexicon, with no model download and no network
    (Common `stages/enrichment/enrichers/`).
  - **The route:** they are Common's enrichers, so a Public migration cannot call them
    (ADR-170). The run step is Public's enrich command,
    `enrich --only insight_density,insight_sentiment`, which runs the installed enrichers on the
    stale items only. An item is stale when the input fingerprint changes: the canonical JSON of
    the GI and KG built from its rows (`enrichment/staleness.py`, `item_input_fingerprint`).
  - **The stale set is wider than 1013 and 3407.** Every item whose GI the cut changes (deleted
    evidence, or evidence whose offsets move) has a new fingerprint, for every enricher. The
    clone dry run measures it: `enrich --dry-run` after the apply prints each enricher's stale
    count, and the run step goes ahead only when the stale items are all cut items.
  - **The verify** diffs each re-run output against its stored output. On 1013 and 3407 only
    the deleted insights' entries go, plus the counts that follow from them, and no deleted
    insight id is left. On every other re-run item the output is unchanged. Anything else that
    moves stops the run, to be reported.
  - **What the stale set can set off** (database's questions, answered from Public and Common's
    code; prod's installed packages and profile are not checked here):
    - **Every enricher and its tier** (each manifest's `tier`):
      - deterministic: `topic_cooccurrence_corpus` (Public); `grounding_rate`,
        `guest_coappearance`, `insight_density`, `insight_sentiment` (Common stages);
        `news_connection`, `temporal_velocity`, `topic_theme_clusters` (Common intelligence);
      - ML: `topic_consensus`, CPU-local MiniLM and DeBERTa through an injected provider, with a
        pair cache;
      - embedding: `topic_similarity`;
      - web: `org_web`, `person_web`;
      - LLM: none.
    - **Per-item staleness reaches episode-scope enrichers only.** The episode-scope ones are
      `insight_density` and `insight_sentiment`, both deterministic. Corpus- and entity-scope
      enrichers run once per enrich pass with every bundle, in the executor's second phase
      (`enrichment/executor.py`, "Phase 2 — corpus-scope"). So they run on every nightly pass
      whatever an item's staleness, and 0085 adds no run of them. I read that phase, but I did
      not trace `_run_phase` for a corpus-level skip.
    - **The nightly:** when the profile sets `enrichment.enabled`, the pipeline queues one
      `corpus_enrichment` job after it finishes (`workflow/orchestration.py`,
      `_maybe_spawn_enrichment_after_pipeline`). It passes `--with-ml` when the profile enables
      an enricher with a `provider_requirement`. Whether prod's profile enables enrichment, and
      with which enrichers, is in prod's configuration, which I have not read.
    - **Database's run step** (2026-12-23): `enrich --only insight_density,insight_sentiment`,
      limited by id to items 1013 and 3407. **The CLI has no item filter today:** its flags are
      `--output-dir`, `--only`, `--skip`, `--corpus-only`, `--force`, `--dry-run`, the
      re-enable pair and the profile and tier flags (`enrichment/cli.py`). Without one, the run
      covers every item stale for those two enrichers.
    - **Ruled (database, 2026-12-23): run it over every item stale for the two, with no CLI
      change.** The clone's dry run lists every item whose output changes, with its diff, and
      records the stale count. 1013 and 3407 lose the deleted insights' entries. Any other
      change must be explained by the cut (an evidence row whose segment moved, for example),
      or the run stops. Whether prod's profile enables enrichment, so that the nightly would
      have run this anyway, is Ingestion's to answer and does not block 0085.

Readers outside this repo (Common at 52ac36d0, read only): `insight_stage/episode.py` reads the
stored ad map, for a run counter only (above); `gi/ad_regions.py` writes ad maps and reads none;
0076's derivation writes the turns sidecar and answers `turns_document_from_rows`.

What must not move, added: every timing word outside the cut keeps its values and its place
among its segment's words; every excised range covers the same raw text before and after; each
word-timings list's length equals its document's new raw segment count, on all 123.

**Not yet split, and given by the dry run:** the 156 chunks into rebounded and deleted; the
receipts per table; the number of `asr` sidecar rows the 30 `untranscribed_speech` entries go
into (one entry per distinct window of the mid-episode rounds, so an item with several gets
several; the row count is not measured).

**Trade-rule moves:** none. This change names no voice and hides no insight beyond the 2 above.

**What must not move:**

- every row of every item outside the 134 (digests per table, before and after);
- inside the 134: every segment the plan does not edit keeps its text and times, the documents'
  other variants (`cleaned`) are untouched, and insights other than 147669 and 113090 keep their
  rows, support and attribution;
- every evidence row and chunk names the same words after as before (condition 3 of the trim
  ruling);
- after the apply, the rule flags none of the 134, and no word outside the cut
  stretches is lost (`simulate.py`'s check, run again on the clone's rows).

**Gating rows:** as for 0082 on rows, the change gate reports "no row scoreboard registered:
gated on the plan only". S1n, S1c and S12 are not measured on rows, and this record does not
claim them.

## 4b. Eval registration (2026-12-23)

Registered by the eval session on §1 to §4 at 88c5281eb, after both step-5 reads and their fixes
(f4b76c219, 4fc39912b). The flagging rule is eval-data `projects/asr_loops/` at 28d40492 (the port
reproduces it byte for byte; the cut's placement deviates on purpose, §4). Rulings this record
already carries, as given: exact-stretch placement; 6667 cut (the operator, eval chat); later
rounds with a cap of 3, all 8 stretches judged junk (the operator, database's chat); no cut across a
join; the 3484 `and` cut; 273 and 2974 cut with their ad maps left for item 80 (the map is read
for a run counter only); the four surface rulings.

**Re-registered 2026-12-23 (eval, the operator's go in the eval chat), before the clone dry run,
on D1 and D2:** these replace bars 2, 3 and 5's map line below.

- **Bar 2:** the dry run reproduces §4's amendment exactly:
  - stretch words 6,925, words removed 6,926;
  - raw 884 dropped, 55 trimmed, 3,274 renumbered; ad-free 878, 53, 3,249;
  - later rounds 9 on 6 items, per item as listed;
  - untranscribed entries 32; the 2 insights and 7 quotes with 7 support, 1 attribution and 20
    mention rows; ad maps written 134; the enrichment stale set.

  Off by one, and the record comes back here.
- **Bar 3:** the reference detector, re-run on the clone's rows after the apply, flags 0 of the
  134 and no item that wasn't flagged before.
- **Bar 5**, replacing "273's and 2974's maps are byte-identical": each of the two rebuilt maps
  equals an independent rebuild from the current raw and ad-free documents, made by a script
  other than the migration's. Every excised range covers its `excised_texts` text in the new raw
  body, and the ad-free body is byte-identical to before.

C11 (eval's rules, built, predicted and tested before the dry run):

1. **A stretch across a join is cut by a rule, not left.** The later-round stretch is mapped
   back to its words' original raw positions. It is a genuine loop, and cut, if every 8-gram in
   it also occurs, contiguous, in the uncut transcript. If any 8-gram exists only because of the
   join, it is an artifact: not cut, listed with its id. Tests: a synthetic join artifact
   refused; a genuine loop that spans a join cut. The count on the 134 at cap 4 is reported.
2. **3484 seq 77's class is measured, then ruled.** Over all stretches of all rounds on the 134,
   count those whose unit is periodic and whose stretch ends on a partial final repetition, with
   continuing speech after it; list each by item, seq and words at stake (ids and counts only).
   If 3484 is the only one, the 12-23 ruling stands (cut as now, a known edge). If there are
   more, the general rule (end the cut at the last complete repetition, keep the tail) goes to
   the operator with the count before it is built.
3. Nothing else: C11 was those two, plus the 8-22 "no cut across a join" condition, which rule 1
   replaces.

Bars 1, 4 and 6-8 and the earlier amendments stand.

**Bar 2, restated 2026-12-24 (eval, the operator's go in the eval chat), on the operator's two
rulings in Public's chat (the 15 partial tails kept; item 3576's later-round stretch judged junk),
before the clone dry run.** The dry run reproduces §4's amendment exactly:

- stretch words 6,890, words removed 6,891;
- raw 881 dropped, 56 trimmed, 3,189 renumbered; ad-free 875, 54, 3,164;
- later rounds 10 on 7 items, per item as listed; timing words wholly cut 2,913;
- untranscribed entries 30 (restated below); the 2 insights and 7 quotes with 7 support, 1
  attribution and 20 mention rows; ad maps written 134; evidence and chunks as listed; the
  enrichment stale set.

Off by one, and the record comes back here. Rule 2's partial-tail count is 0 after the cut, and
rule 1 lists 0 stretches across a join. Both are reported in the gate report.

**Bar 2's untranscribed entries, restated 2026-12-24 (eval, the operator's go in the eval chat),
32 → 30.** The clone's rolled-back gate (d35bef779 with the held registration, Common 9c76163e)
refused with `untranscribed_entries 30 (expected 32)`; every other pinned count equalled the
record. The migration adds one entry per audio window an item does not already hold
(`m0085_asr_loops_cut.py` `_plan_asr`), and `predict_0085.py` had counted one per mid-episode
round. On two items two rounds trim the same single segment, so both name its window: 3407 seg
105 (542.08-569.58 s; rounds at words 1108-1185 and 1124-1152) and 3484 seg 76 (429.62-454.64 s;
words 1101-1148 and 1041-1082), both among the later-round stretches the operator judged junk.
Two entries would count those seconds twice in `untranscribed_speech_s`. `predict_0085.py` now
builds each window as the migration does and counts distinct windows: 30, from 32 mid-episode
rounds (24 + 5 + 2 + 1), on `rhx_clone_rebuild4` read-only from the loops files above. The
migration's pinned `untranscribed_entries` is 30.

**Two more conditions for the gate report (eval, 2026-12-24):**

1. Bar 3 stands at "flags 0 of the 134". Item 3576's 10-word remnant is under the 15-word
   minimum, so it doesn't break bar 3. It is listed by id as the known residue in "Not covered by
   these bars" below.
2. Bar 5 needs both maps. `admap_273_both.py` is extended to 2974 before the dry run, not after,
   and shows [start, end) plus "raw less it equals the ad-free body" for each.

   Measured 2026-12-24 on rhx_clone_rebuild4 before the dry run (`admap_273_both.py`, read-only,
   offsets and lengths only):

   | Item | Map | [start, end) | Raw less them equals ad-free | Lengths | `source_length` / raw |
   | --- | --- | --- | --- | --- | --- |
   | 273 | stored | [0, 88) | no | 66,219 vs 66,213 | 65,977 / 66,307 |
   | 273 | rebuilt | [0, 94) | yes | 66,213 vs 66,213 | 65,977 / 66,307 |
   | 2974 | stored | none | yes | 59,390 vs 59,390 | 59,396 / 59,390 |
   | 2974 | rebuilt | none | yes | 59,390 vs 59,390 | 59,396 / 59,390 |

   The `source_length` column is the stored map's, before 0085 rewrites it. Accepted by eval
   (2026-12-24), and bar 5 adds: 2974's `source_length` equals the raw length after the apply
   (m0085's verify, `source_length is not the raw length`).

**Derived surfaces (database, 2026-12-24, the method's rule):** on the clone, 0074 and 0082
changed 43 items' insights after the last enrichment build and nothing re-ran enrichment, which
left 88 stale entries (batch 4 item 71). A record is not done until every derived surface is
consistent, so §6 step 4 runs the enrichment for every item 0085 touches, and the verify after it
checks that those items' recorded input fingerprints equal today's.

### Bars, measured on rhx_clone_rebuild4 before any prod step

1. **Red then green:** the migration's tests fail before m0085 and pass after; §6 gives both shas.
2. **The dry run reproduces §4 exactly** (the integers in this bar are superseded by "Bar 2, restated 2026-12-24" above, registered before the clone dry run; that restatement is the bar): the stretch words (6,905), words removed (6,906), raw
   864 dropped, 55 trimmed and 3,294 renumbered, ad-free 858, 53 and 3,269, the later rounds per
   item, the 2 insights and 7 quotes with 7 support, 1 attribution and 20 mention rows, and the
   enrichment stale set. Any integer off by one fails, and the record comes back here.
3. **The reference detector, re-run on the clone's rows after the apply,** (superseded by "Bar 3" in the 2026-12-24 restatement above: 0 of the 134; the reference is eval-data `projects/asr_loops/` at 28d40492, run on rows by `run_eval28.py`) flags exactly 1 of
   the 134 (item 687, the stretch §4 leaves) and no item that was not flagged before.
4. **Must not move, by digest:** every row of every item outside the 134 is identical before and
   after, per table. Inside the 134, §4's list: unedited segments' text and times, `cleaned`
   variants, other insights' rows, support and attribution, and each evidence row and chunk
   naming the same words.
5. **The SQL verifies of §4 pass:**
   - each timing list's length equals its document's new raw segment count on all 123;
   - timing words outside the cut are unchanged in value and place;
   - every excised range covers the same raw text (the shrunk ranges of 503 and 2601 equal their
     new `excised_texts` entries, with the ad-free body byte-identical);
   - `chars_removed` follows its rule;
   - 273's and 2974's maps are byte-identical before and after;
   - no deleted insight id is left in any enrichment output.
6. **Turns:** re-derived for the cut items through `turns_document_from_rows`, with 0 refusals
   or each refusal listed. Re-deriving one uncut item reproduces its stored turns.
7. **Enrichment:** the stale set holds only cut items. On 1013 and 3407 only the deleted
   insights' entries and the counts that follow change. Every other re-run output is unchanged,
   or the run stops.

   Amended 2026-12-24 (eval, the operator's go in the eval chat), before the clone dry run, from
   database's item-71 rule: the enrichment re-run covers every item 0085 touches, and after it
   each touched item's recorded input fingerprints equal the fingerprints computed from today's
   rows. Any mismatch fails the gate and is listed by item and enricher.
8. **The undo,** run on the clone after the apply, restores every table's digest to before.

**Amended 2026-12-23 (eval), before the clone dry run:**

- `touches` adds `upgrade/registry.py`, `tests/unit/upgrade/test_batch3_registry_order.py` and
  `docs/guides/CORPUS_UPGRADE.md`, the paths that registering any migration needs. No other
  source path is added.
- Item 2565 (`unusable` true, `served` 0 on the clone) stays in the 134, and every §4 integer
  stands. Bar 4 adds: every item's `served` and `unusable` flags are identical before and after.
- Turns' `shape_problems` (Common 0076; a Public migration may not import it, ADR-170) runs on
  the clone after the apply, as a run-step check outside the migration, and again after the
  prod apply. Bar 6 adds: 0 shape problems on the cut items, or each one listed and the run
  stopped.

**Amended 2026-12-23 (eval), the shape check and the manifest counters:**

- `shape_problems` runs inside the apply through a public hook, replacing the run-step check
  above. Public adds `turns_shape_problems` to StageHooks with an accessor, and Common registers
  0076's `shape_problems` in it, with an equality test. `verify_rows` runs it per cut item in the
  apply transaction, on the clone and on prod. `touches` adds `stage_hooks.py` and its unit test.
  With no hook registered, 0085 refuses to apply.
- The manifest's `asr_untranscribed_speech` flag and its `untranscribed_speech_count` and
  `untranscribed_speech_s` metrics derive from the `untranscribed_speech` list, so they move with
  it. Where they are rows 0085 can reach, it updates them, with receipts and an undo. The verify
  checks each equals the value the writer's own derivation gives from the new list. Where they
  are not reachable, §4 lists them as not updated, with the reason, before the dry run.

**Re-registered 2026-12-24 (eval) at 725bb9fdd, the sha the dry run runs at.** The migration
module, its list and this record are unchanged from 66b7b7aee apart from the 8 held registration
lines; 6424b8d15 changes only four measurement scripts' types. Re-run at 6424b8d15, read-only on
`rhx_clone_rebuild4`, from eval-data's own loops files (`scan2.jsonl` `1b90556c…`,
`loops15.jsonl` `df1beef3…`, `final_ids.json` `7cab0725…`, rebuilt by its README's steps):

- `predict_0085.py`: raw 881 dropped, 56 trimmed, 3,189 renumbered; ad-free 875, 54, 3,164;
  untranscribed entries 32; evidence over a cut 8 (the 7 ruled and 332872, kept with its offsets
  moved).
- `removed_check.py`: stretch words 6,890, removed 6,891.
- `rounds_cap.py` at cap 4: later rounds 10 on 7 items (273, 687 ×3, 2565 ×2, 3185, 3407, 3484,
  3576); no stretch left.
- `surface_checks.py`: timing words wholly cut 2,913; the 56 trims' timing words reproduce the
  spoken words.
- `reconcile_0085.py`: `RECONCILE: PASS`.
- `admap_273_both.py` covers both maps: 273 rebuilt as [0, 94), and raw less it equals the
  ad-free body; 2974 has no ranges.

Every bar-2 integer equals the restated bar. Bars 1 and 3-8 stand as registered, and the dry run
measures them.

**Re-registered 2026-12-24 (eval) at 60bb313b3, after bar 2's untranscribed entries were restated
to 30.** Since 725bb9fdd the migration changed in one line, its pinned `untranscribed_entries`
(32 → 30); `predict_0085.py` counts distinct windows, and this record says 30. Re-run at
60bb313b3, read-only on `rhx_clone_rebuild4`, from the same loops files:

- `predict_0085.py`: untranscribed entries 30 (32 mid-episode rounds, by round 24, 5, 2, 1); raw
  881, 56, 3,189; ad-free 875, 54, 3,164; evidence over a cut 8.
- `removed_check.py`: stretch words 6,890, removed 6,891.
- `reconcile_0085.py`: `RECONCILE: PASS`.

Every bar-2 integer equals the bar as restated. The gate measures 60bb313b3 plus the held
registration.

**Re-registered 2026-12-24 (eval) at 575429d0b, after eval's rulings (a) and (b) and with
b62dfc05b.** Since 60bb313b3 the migration changed in its verify and in one ad-map mapping, not in
its plan. (a) `timing_words` checks "no worse than before": a segment that spelled still spells, a
trimmed one spells, and one that did not spell before the cut is counted in `unspelled_before`, not
failed. (b) `_range_after_cut` ends a range that ran to the old body's end at the new body's end
(item 503's final newline). `deleted` also builds its query from the schema. The module, `asr_loops`
and the list are identical from 575429d0b to 2707941af. Re-run at 575429d0b, read-only on
`rhx_clone_rebuild4`, from the same loops files:

- `predict_0085.py`: output identical to 60bb313b3's. Untranscribed entries 30; raw 881, 56,
  3,189; ad-free 875, 54, 3,164; evidence over a cut 8.
- `removed_check.py`: stretch words 6,890, removed 6,891.
- `reconcile_0085.py`: `RECONCILE: PASS`.

Every bar-2 integer equals the bar. The gate measures 575429d0b plus this registration.

Operator accepted: 2026-12-24 bar 8 as passed in substance (every data table of the 165 is equal before and after the
undo; the generic undo leaves 1 projection build where there were 2, and build 26 equals the clone's published build 25
in all 7 projection tables). Asked and answered in the eval chat.

Operator accepted: 2026-12-24 item 2565 (served 0, unusable, no episode bundle) as the one item of the 134 whose
enrichment fingerprints the CLI cannot bring current; bar 7's "all 134 current" holds for 133. Asked and answered in
the eval chat.

Operator accepted: 2026-12-24 bar 4 as passed with 44 unedited segments per variant (raw and ad-free) that differ by one
appended newline: each is its document's new last segment after the old last one was cut, and the body's final newline
moves onto it (m0085 at 575429d0b, line 374, as in m0082). Their words and leading space are unchanged; Public's
row-by-row check lists them by (document, seq). Asked and answered in the eval chat.

### Not covered by these bars

- Prod: its rows, its installed packages and its enrichment profile. The apply-time refusals
  check prod's rows; the prod run needs the operator's go, given in the acting session.
- The precision of the 6667 cut and of edge remnants; the rule's precision on the longest
  stretches is section 5 of ASR_HALLUCINATION.md, and later rounds were read by a person.
- The search index and the 2 insight and 7 quote embeddings, left for the index step.
- Item 80's map rebuild.
- **Known residue, item 3576:** a 10-word remnant of its later-round stretch stays after the cut.
  It is under the detector's 15-word minimum (`MIN_LOOP_WORDS`), so bar 3 does not flag it.
- **Timing words that did not spell their segment before the cut** (pre-existing, not this
  change's; Eval's ruling, 2026-12-24). On rhx_clone_rebuild4 before any cut, 136 segments on 24
  of the 134 items have timing words whose normalised words are not the segment's spoken words.
  The verify counts these and does not fail on them: a segment that spelled its text before the cut
  must still spell it, and a segment the cut trims must spell it. The 2026-12-24 gate's verify
  reported the same 136 segments on 24 items. Segments per item (the read-only count, before the
  cut):

  | Item | Segments | Item | Segments | Item | Segments |
  | --- | --- | --- | --- | --- | --- |
  | 7 | 4 | 1426 | 2 | 2565 | 75 |
  | 23 | 4 | 1806 | 2 | 2712 | 1 |
  | 305 | 2 | 1831 | 2 | 2800 | 21 |
  | 330 | 2 | 1834 | 1 | 2958 | 1 |
  | 1013 | 1 | 2327 | 1 | 3186 | 1 |
  | 1188 | 1 | 2341 | 1 | 3197 | 4 |
  | 1329 | 1 | 2362 | 3 | 3243 | 1 |
  | 1425 | 2 | 2382 | 2 | 6307 | 1 |

  Item 2341's one segment is raw seq 719 before the cut and 718 after, because the cut renumbers it.
- **Items 503 and 2601: the stored ad map disagrees with the ad-free document** (pre-existing, not
  this change's; Eval's ruling, 2026-12-24). For both items, the raw body less the stored ranges is
  not the served ad-free body, before the cut and after it. Item 503: both 25,802 characters,
  first differing at position 15,768, and the ad-free body ends with a newline that the raw body
  less its ranges does not. Item 2601: 64,635 characters against 64,594, differing from position 0.
  0085 does not change this: its range check passes on both, and 503's shrunk last range equals
  its new excised text. The verify's raw-less-ranges check covers only the maps it rebuilds. The
  evidence: before the cut, a read-only script on the clone; after, a probe in the gate's
  rolled-back dry run. Why the two maps disagree is a separate defect, outside 0085.

### The re-gate at the registration commit (Public, before it runs)

Dated: 2026-12-24T21:00Z

The gate report beside this record was measured at 2026-12-24T13:56Z, before the registration.
0085 is registered on batch-4/public at 94c726f18, which holds the build_wait revert and 0087's
outcome rebuild. 0085's module, list and tests are unchanged since 575429d0b. The gate then runs
again at the registration commit, on `rhx_clone_rebuild4`, rolled back, with a clean tree. Its
prediction, written before it runs:

- `computed_class` `full`, `rows_changed` 16,625, the same `rows_changed_by_table`, and
  `dirty` false.
- `apply_counts` equal to the 13:56 report's on all 48 keys, among them: items_cut 134;
  raw 881 dropped, 56 trimmed and 3,189 renumbered; ad-free 875, 54 and 3,164; stretch_words
  6,890; words_removed 6,891; later_rounds 10; untranscribed_entries 30; admaps_written 134;
  insights_deleted 2; evidence_moved 908; evidence_deleted 7; chunks_moved 101; chunks_deleted 1;
  turns_written 132; turns_absent 2.
- `plan_sha256` `7d0bc0f7…` and the list's sha256 `814ad2c3…` as before.
- `code_digest` differs from `37dae8d5…`, because the build_wait revert changes code in the digest
  closure. The new report's digest is the one the outcome carries.

Any other number fails, and the record comes back here. The same rolled-back transaction also
measures the fresh review's open items: bar 5's independent rebuild of 273's and 2974's maps,
2974's `source_length`, bar 6's re-derivation of uncut items' turns, and the embeddings left stale
or orphaned (Eval's M1). These are measurements, not predictions.

## 5. Acceptance

Dated: 2026-12-24T21:01Z

Eval's acceptance criteria for the revision (the registration at the shippable tree, whose code digest differs from the
measured 0a731a8f8 because the build_wait revert moved the closure). The bars are §4b's, as restated and amended there,
with the operator's acceptances recorded above "Not covered by these bars" (bars 4 and 8, and item 2565). Measured on
g85 at cb7995db2 (`0085_asr_loops_cut/committed_apply_g85.md`): bars 1-8 pass on those terms. The revision is accepted
when the re-gate at the new tip, in its rolled-back transaction on `rhx_clone_rebuild4`, shows:

1. the plan unchanged: the plan sha, rows_changed 16,625, and the 48 apply_counts equal to the measured gate report's,
   each exactly. Any difference sends this record back to §4;
2. the verify passes, with the same `unspelled_before` (136 segments on 24 items);
3. the review's open items, measured in the same transaction before the rollback:
   - the count, by kind and with ids, of transcript-chunk, insight and quote embedding rows left stale or orphaned;
   - 273's and 2974's ad maps equal to an independent rebuild by `admap_rebuild`'s code, with 2974's `source_length`
     equal to its new raw length;
   - one uncut item's turns, re-derived through `turns_document_from_rows`, equal to its stored turns;
4. the prod runbook (§10) brings the embedding rows of item 3 to 0 stale and 0 orphaned by a targeted index step (rung 3,
   0082's method), with no full rebuild and no model call 0082 did not make.

Not accepted by this section: the prod apply itself, which needs the operator's go in the prod session.

## 6. Build

**What was built.** The rule is 7ea6ddf87, ported from Eval's reference. The tests come next, red
before the migration (211032c72). The migration is 1089ac49f, and its fixes run up to 575429d0b,
the code the gate and the committed apply ran. The migration cuts the raw and ad-free rows. It also
moves the evidence and the search chunk rows that point into them, and writes the
`untranscribed_speech` entries.

**`touches` narrowed, 2026-12-25 (operator, Database's chat).** `upgrade/registry.py`,
`tests/unit/upgrade/test_batch3_registry_order.py` and `docs/guides/CORPUS_UPGRADE.md` leave this
record's `touches`. The 2026-12-23 amendment added them because registering any migration needs
them. 0085's registration is done, and 0088's registration needed the same three files. With 0085
measured, the hook read 0088's line as a revision of 0085. 0088's record lists them now. 0085's
code, list, outcome and prediction are unchanged.

**Bar 1, red then green.** These two files: `tests/integration/upgrade/test_m0085_asr_loops_cut.py`
and `tests/unit/podcast_scraper/transcription/test_asr_loops.py`.

| Run | Tree | Result |
| --- | --- | --- |
| Red (Public) | 211032c72 | exit 2, `ImportError: cannot import name 'm0085_asr_loops_cut'` (`0085_asr_loops_cut/bar1_red.log`) |
| Green (Public) | 575429d0b | 132 passed, exit 0 (`0085_asr_loops_cut/bar1_green.log`) |
| Red (Eval) | the tip's two files in a tree at 211032c72 (1089ac49f~1) | exit 2, the same `ImportError` |
| Green (Eval) | batch-4/public at 563feb0c7 | 132 passed, exit 0 |

The red is a missing module, the same kind as 0087's.

**The gate and the committed apply.**

- The rolled-back gate on `rhx_clone_rebuild4`: `0085_asr_loops_cut.gate.json`.
- Bar 2's dry run against §4: `0085_asr_loops_cut/bar2_gaps.py`, with its output in `bar2_gaps.out`.
- Bars 1-8 on `g85`: `0085_asr_loops_cut/committed_apply_g85.md`.

The ladder, from stored evidence only:

1. a read-time hide of loop segments in the served transcript view, keeping the first unit;
2. a rows migration that cuts the loop text after its first unit in the raw and ad-free documents
   (GI evidence points into ad-free), with receipts, and adds an `untranscribed_speech` entry for
   each mid-episode window;
3. targeted search-index rows for those items;
4. the deterministic enrichers for those items.

No re-transcription, no DGX, no LLM call.

## 7. Measure

- **The committed apply on `g85`** (a pg_dump copy of `rhx_clone_rebuild4`, since dropped), bars 1-8:
  `0085_asr_loops_cut/committed_apply_g85.md`, with bar 1's logs and bar 2's `bar2_gaps.out`.
- **The gate at the registration commit** f10c97fc4 on `rhx_clone_rebuild4`, rolled back (clean tree,
  Common 9c76163e, measured 2026-12-24T21:06Z): `0085_asr_loops_cut.gate.json`. `rows_changed` 16,625,
  the 48 `apply_counts` and the plan sha equal the 13:56 report's, as §4b's re-gate prediction said.
  The `code_digest` is new (bee2c990…).
- **The review's open items**, in rolled-back transactions on the same tree:
  - `post_apply_checks.out`: the embeddings left stale or orphaned, the maps of 273 and 2974
    against an independent rebuild, and 5 uncut items' turns;
  - `m1_breakdown.out`: the 259 stale and 16 orphaned transcript vectors by item and by place
    against the cut.

## 8. Verdict

A fresh reviewer (sonnet), 2026-12-24, on the record and the `g85` report at cb7995db2. Its budget
was about 15 minutes and 80k tokens, and it used about 62k. Its result was **GO WITH CONDITIONS**.

- Per bar: 1 PASS (a weak red, the module absent); 2 PASS; 3 PASS; 4 FAIL-ACCEPTED; 5 and 6 PASS on
  the verify, with part of each bar's text not reported as measured; 7 FAIL-ACCEPTED; 8
  FAIL-ACCEPTED.
- The operator's acceptances are recorded above "Not covered by these bars".
- Its conditions were H1 to H3 and M1, below. Eval ruled on its other findings: M2, Common's sha,
  is recorded in §7; M3, no mutation run, and M4, scan38's 4 items, go to Not covered.

Eval (2026-12-24): §5's four criteria are met at f10c97fc4: plan sha, rows_changed 16,625 and 48 apply_counts equal; verify ok with unspelled_before 136 on 24; the maps of 273 and 2974 equal admap_rebuild's, and 5 of 5 uncut items' turns equal; M1 measured as 259 stale and 16 orphaned transcript vectors plus 2 insight and 7 quote orphans, all in the 134, none before a cut, all by text_hash (m1_breakdown.out). The §10 index step and its read-only post-check are accepted as a plan; the post-check is written and tested on rhx_clone_rebuild4 before the release, and its prod pass is §11's. Not established: why 9 items' later windows keep their text after a cut.

Verdict: GO WITH CONDITIONS

- **C1** The registration is on the shippable tree, and the gate re-ran at the registration commit (met: f10c97fc4 on 94c726f18 and d90b09a8f, the gate report beside this record).
- **C2** Bar 5's independent map rebuild, 2974's `source_length`, the deleted insights in the enrichment outputs, and bar 6's uncut-item turns are measured (met: `post_apply_checks.out`, and §8's evidence from the stored control and treated dumps).
- **C3** Steps 5, 7 and 8 are written (met: this commit).
- **C4** The embeddings 0085 leaves stale or orphaned are measured, and §10 brings them to 0 with a targeted index step (met as measured and as a plan: §10; the read-only post-check is written and tested on `rhx_clone_rebuild4` before the release).

The deleted insights in the enrichment outputs (C2), from the stored `g85` dumps: insight 147669's
natural id appears 2 times in the control's density and sentiment outputs for item 1013, and 0
times in the treated outputs. Insight 113090's appears in neither, because it is not surfaceable.

**Outcome (2026-12-24):** the gate on `rhx_clone_rebuild4` at the registration commit f10c97fc4 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `bee2c990…`, equal to `outcome_hook.migration_digest(AsrLoopsCutMigration())` on this tree. `src/podcast_scraper/upgrade/outcomes/0085_asr_loops_cut.json`, outcome 7607e6cd8a376e3d26b45e18b26f44a1af6e65132082d49d15525638ceb4f0b2.

**Outcome (2026-12-24, after Ingestion's index-memory cuts):** the cuts (7d37f240d, b3929aa35) change `search.news_index`, `search.two_tier_indexer` and `search.two_tier_rows`, which are in 0085's code digest closure, so the outcome was rebuilt (Database, on Public's yes). The gate (`gate85.py`, Common 9c76163e) on `rhx_clone_rebuild4` at c73da8efe (clean tree), rolled back: `rows_changed` 16625, `code_digest` `6b4507aa…`. Against the report it replaces, `plan_sha256`, `rows_changed`, `rows_changed_by_table` and all 48 `apply_counts` are equal; only `code`, `code_digest` and `measured_at` differ. Outcome c76086b06599aec7a2e37e62b494597103633b9c1c62dbaa0d61636b361b9a7f. It replaces outcome 7607e6cd.

**Outcome (2026-12-24, plan keys hashed):** the plan's episode GUIDs are now their sha256 (operator, 2026-12-24; `outcome_hook.plan_key`, commit 548cbca9b), so the outcome was rebuilt. The gate (`gate85.py`, Common 9c76163e) on `rhx_clone_rebuild4` at 548cbca9b (clean tree), rolled back: `rows_changed` 16625, `code_digest` `a91c19c4…`. Against the report it replaces, `rows_changed`, `rows_changed_by_table` and all 48 `apply_counts` are equal, and the 134 plan rows are equal with each `meta` the sha256 of the old one; only `code`, `code_digest`, `measured_at`, `plan` and `plan_sha256` differ. Outcome 28741f2da009d087f6c5800c3eae15420ec8655df03edffeb5dcbbcdef2e387c. It replaces outcome c76086b0.

**Outcome (2026-12-25, after the keyed reads and 1.12/1.13):** Public's keyed KG reads (A1), the segment window filter, cached_feeds, and Ingestion's 1.12 and 1.13 change modules in the digest closure. The gate (`gate85.py`, Common 80049005) on `rhx_clone_rebuild4` at 68de33e29 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `abfce07ce5f5…`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome da3aab7a27e883732e687e91db7d5dd44075cefef1393eded5d491b06a4a58ee. It replaces outcome 28741f2d.

**Outcome (2026-12-25, after item 82, Q13 and WP1-3):** item 82's Clip text (schemas.py), Q13's kg.schema.json and Config.ner_model, and WP1-3's ContentType declaration (ADR-190) change modules in the digest closure. The gate (`gate85.py`, Common 67797720) on `rhx_clone_rebuild4` at a7bd849fb (clean tree), rolled back: `rows_changed` 16625, `code_digest` `8ce19dc337fe…`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 1ae791418b9d8423cd26a48f76a2e26a589967ed0f560e1b87e4fc954598617d. It replaces outcome da3aab7a.

**Outcome (2026-12-25, after #195 (A15) and A13):** #195's counted stage reserves (the provider base, the retired character budgets) and A13's refusal of a conflicting mode and model change modules in the digest closure. The gate (`gate85.py`, Common eee3643f) on `rhx_clone_rebuild4` at 5f298ea01 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `819112a77e27…`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome cfa7bbf94c210fa03d1ff8dde20bab193153f90b3a5ffcfe201d77296b150186. It replaces outcome 1ae79141.

**Outcome (2026-12-25, after build_wait's restore):** build_wait's restore (perf_cache's Flight and yielding, the build-wait middleware in app.py) change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 9a2002792 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `a0abbc3f8d7a…`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome d091a56c7e54cbc05a064f826bf0bbd6c7f00522c715d48f34b5898f15620ea1. It replaces outcome cfa7bbf9.

**Outcome (2026-12-25, after A4's upload timing):** A4's per-copy timing changes utils/storage_backend.py, a module in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at c6a8a25fb (clean tree), rolled back: `rows_changed` 16625, `code_digest` `e812e79f4b5b…`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 7649ec7908189b03626ab890d3522f896849a5a92a32f5de8d18fbb2a6f2417a. It replaces outcome d091a56c.

**Outcome (2026-12-26, after 0088, the src comments and A9 WP6a):** 0088's registration, Ingestion's src comments (886508964) and A9 WP6a's index seam (a81e2de37) change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at c3e497d72 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `f80199306c85…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome a959ab90b52bef141a979a7cf58d6f653cdff83755af7fb261233f81f0a85004. It replaces outcome 7649ec79.

**Outcome (2026-12-26, after the docstrings):** four missing docstrings (7e7ccdd06; make docstrings was red at 1f4c7a71d) change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 7e7ccdd06 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `f9aac8d0bd52…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome d418f246638f8de0d880947c20456dce0e1b73c23eb0dcd90129e3607965a760. It replaces outcome a959ab90.

**Outcome (2026-12-26, after A33):** A33's sync path for a written type (44f564ce3, db/corpus_writer.py) changes a module in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 44f564ce3 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `3bb069e54893…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome de3c824806bf394f09cf35c5d15b49ef7a9b9bc4707815e27848f1f362912f0b. It replaces outcome d418f246.

**Outcome (2026-12-26, after A9 WP6b):** A9 WP6b (9d38764c6, 189e2da50: the written index and corpus_0041_written_kinds) changes modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 189e2da50 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `45b78055bcc7…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome bd86436e558cb44faf960abd324857823f19c9a954512aead462cd91cc8fab55. It replaces outcome de3c8248.

**Outcome (2026-12-26, after A9 WP6c and A34):** A9 WP6c (03ccbfe58, the written search) and A34 (830a0807f, the sign-in link's app_state) change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 830a0807f (clean tree), rolled back: `rows_changed` 16625, `code_digest` `48da38758115…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 563bdd5a1ff9681473ab8fda7ce7a9613a453bf9cef726128097dde5b837e137. It replaces outcome bd86436e.

**Outcome (2026-12-26, after the warm timeout fix, PX-2.10 and item 73):** 40c9d1ce4 (the GI map reads two columns), 643738c2b (topic_perspective_takes in FETCHes) and 2fe5a175d (item 73, the board summarizer's reads in FETCHes) change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 2fe5a175d (clean tree), rolled back: `rows_changed` 16625, `code_digest` `0a2776a4c311…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome db21f085d7ad1a2f1cf531bdd50d1d8dcef90e5df73247eaf56abee1b145d8a0. It replaces outcome 563bdd5a.

**Outcome (2026-12-26, after PX-1.1's kg_nodes_from_rows):** e3b6bd116 (kg_nodes_from_rows, an item's KG nodes of some kinds, sharing kg_artifacts_from_rows' node statement) changes a module in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at e3b6bd116 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `5fca8c9ec03d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 34dc06b305df1231a603042c526d8377ce21f1773783544da68b6268628f9591. It replaces outcome db21f085.

**Outcome (2026-12-26, after row 1's cheaper KG index build):** 5ef057bb1 (the KG index build reads the news nodes and bylines alone, and caches its pure checks) changes modules in the digest closure; 62548e0ad adds its cache to the cache contract, test only. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 62548e0ad (clean tree), rolled back: `rows_changed` 16625, `code_digest` `c8280464248c…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome c14858f711e864062983e03a8b2c77b8cf2ae97d4e26e16ce61838e7398fcefb. It replaces outcome 34dc06b3.

**Outcome (2026-12-26, after A6, the date_unverified flag):** c5e243886 (A6: an insight whose year its shown quotes contradict is served with date_unverified) changes modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 2bf7c2db4 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `481de056a809…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome a94db9892ecd686a057bbe0ae92f21bc46264aa8c7656df4ae8ede707baf7427. It replaces outcome c14858f7.

**Outcome (2026-12-26, at A7's landing, with A19 and A23's KG nodes fix):** A7 (54b724f90, 7be94419a: corpus_0042 and m0089), A19 (b05d6bc0e: new runs write no summary.short_summary) and A23's eb8b41acf (the news items' KG nodes read in FETCHes) change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at eb8b41acf (clean tree), rolled back: `rows_changed` 16625, `code_digest` `2068a7eb0602…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 5a13f6edbb4447defd9bd72dcb0aec26125261ee2ee92861212911a3adcd0bc1. It replaces outcome a94db989.

**Outcome (2026-12-27, at batch 4's landing, with 0091-0095):** 4e4f38eee (`index --reindex-items`, search/two_tier_rows.py and search/cli_handlers.py) and 0091-0095's registrations change modules in the digest closure. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at a58452017 (clean tree), rolled back: `rows_changed` 16625, `code_digest` `1c598573bb03…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ, and `clone` lost its password mask: the gate connects through Infra's pgpass file. Outcome b9716e9230b0406d496ac04027bb6f814f22042731ee80285670d7e55a361f1d. It replaces outcome 5a13f6ed.

**Outcome (2026-12-27, after 0093's added-edge KG node fix):** 89de924fb (0093 writes an added edge's KG node before the edge; measured at 13c3839ba) changes a module in the digest closure that every migration shares. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at 13c3839ba (clean tree), rolled back: `computed_class: full`, `rows_changed` 16625, `gating_moves` {}, `code_digest` `d47dc7f0cc0a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome e1e50381001b518129fc1279e02f0eb184a10e49cd194a23f24679b1232dc010. It replaces outcome b9716e92.

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 16625, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome f9a0e5c1d79d43e3954c31e7e74c239c53ca730682361a302cc3ab09f3a2bc9f. It replaces outcome e1e50381.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate (`gate85.py`, Common 0bd35ca0) on `rhx_clone_rebuild4` at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 16625, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 404ab1bfe5e5b89def25a1f629f2cf34a4a99f1faee5c94b1c8b338d2566e09d. It replaces outcome f9a0e5c1.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares, so the outcome was stale. rhx_clone_rebuild4 is not written to, even rolled back, so the gate ran on `rhx_player_p46`, the same restore of snapshot `prod-pg-20261218T203156Z-2661f7e219c6` whose applied set equals `applied_before` (19 ids; its only change since the restore is `corpus_revision.revision` 2236 to 2886, from Player's measurement runs, `updated_at` unchanged). At b9b927bd0 (clean tree), with Common cce7c108 loaded for the turns hook, rolled back: `computed_class: full`, `rows_changed` 16625, `gating_moves` {}, `code_digest` `bb575425815d…`; afterwards no 0085 row and the revision unchanged. Against the report it replaces, `clone`, `code`, `code_digest` and `measured_at` differ, and 5 of the 134 plan items differ in `inputs_sha256` alone: their `counts` and `written_sha256` are identical, so the rows written are the same. The cause of the 5 input differences was not found (the two clones' inputs for those items, or the order they are read in). The apply check accepts a plan difference in inputs alone (`outcome_hook._inputs_only`). Operator accepted: 2027-01-01 the re-gate on rhx_player_p46 with the 5 input-only differences. Outcome 00a39d36937f190e3d1cf19a6fa8c48e209242ed5b4937f8d13bb185052254cb. It replaces outcome 404ab1bfe5e5b89def25a1f629f2cf34a4a99f1faee5c94b1c8b338d2566e09d.

## 9. Operator review

_TODO._

## 10. Before apply / deploy

The prod apply waits on the operator's go in prod's chat.

**The index step after the apply (rung 3, 0082's method; Eval's M1 ruling).** The re-gate's
rolled-back transaction measured the `embeddings` rows the apply leaves behind
(`0085_asr_loops_cut/post_apply_checks.py`, output in `post_apply_checks.out`, model
`sentence-transformers/all-MiniLM-L6-v2`, the build's default chunk sizes 300 and 50). These are
the rows current before the apply and not after it:

| Kind | Stale (text changed) | Orphaned (document gone) |
| --- | --- | --- |
| transcript | 259 | 16 |
| insight | 0 | 2 |
| quote | 0 | 7 |

The ids are in `post_apply_checks.out`. The 2 orphaned insight vectors (`insight:1595804c96e8b666`,
`insight:e7c559a6a6652d8a`) and the 7 quote vectors belong to the 2 insights and 7 evidence rows
the apply deletes: the apply deletes no other insight or evidence rows. 259 is more than the 128 search chunk rows whose words change. Why the index's own
chunks change more often than the `search_chunks` rows has not been established. Rows that were
already stale or missing before the apply (transcript 146 stale and 30 missing, quote 18 stale,
and others in the output) are not 0085's.

1. After the apply, the next incremental index build runs, as the nightly runs it. No drop, no
   clear and no rebuild. It walks every served item, and each item whose fingerprint changed is
   indexed again: the 134. `item_lookups` reuses each stored vector whose `text_hash` matches, and
   embeds every other text of those items with the configured local sentence-transformer. That is
   the model 0082's index step used. No LLM, no DGX. The embedded texts are 0085's 259, plus any
   rows of the 134 that were already stale or missing before it. The walk's sweep
   (`two_tier_rows._sweep_vectors`, which runs only on a full walk) deletes the 25 orphaned vectors.
2. Then check prod's rows for the 134 items with the read-only post-check. It runs no apply,
   only one read-only transaction:

   ```bash
   env PYTHONPATH=<checkout>/src:<checkout>/docs/changes/0085_asr_loops_cut \
     python <checkout>/docs/changes/0085_asr_loops_cut/post_apply_checks.py \
       --read-only file:/run/ro_url -
   ```

   It runs inside a container that mounts prod's corpus_ro URL secret file at `/run/ro_url`, read
   only. The script reads that file itself and checks it holds one postgresql URL; it never prints
   the URL, and no environment variable holds it (the operator's rule: a tool takes its key file
   by path). `<checkout>` is Public at the release commit. The `-` means Common is installed, as
   in prod's image. The check judges every vector `post_apply_checks.out` lists as 0085's (284): each of
   the 259 stale ones must be current against its document, and each of the 25 orphans must be
   gone. The last line is `POST-CHECK: PASS` (exit 0). `POST-CHECK: FAIL` (exit 1) names each
   unresolved vector, and it stops the release.

   Tested before the release: `test_post_apply_checks.py`, beside the script, red first (6 tests:
   the listed ids read from the committed output, and each verdict), then `6 passed`. The
   `file:` source (2026-12-31) has 8 more, on the SOURCE forms: run against the script before it,
   they fail at collection; with it, `14 passed`. On
   `rhx_clone_rebuild4`, as corpus_ro, before any apply: `POST-CHECK: FAIL`, with the 25 orphans
   still stored and the 259 stale vectors current, as expected when 0085 isn't applied. In a
   rolled-back apply with no index step: `POST-CHECK: FAIL`, 284 of 284 unresolved (259 still
   stale, 25 still stored). Its PASS on real rows needs the index step's embedding run, so only
   the unit tests show it before prod.

**The count step, right before the apply (Database, 2026-12-25).** Prod runs a rolled-back dry run
with the release's image. It stops unless that run gives 134 items, `rows_changed` 16,625 and an
empty plan diff.

- **Six listed items whose `content_items` row prod saw updated after 0084** (read-only,
  2026-12-24T23:01Z): 1700, 2774, 2787, 2799, 3060 and 7489, all in 0085's list. Their documents
  were not updated. The cause isn't checked.
- **Whether they feed the plan: they do, unless only the write stamps changed.** 0085 ends each
  item with `rows.update("content_items", …, {"updated_at": now()})`. That update first reads the
  whole row into the item's `inputs_sha256`, with the columns stamped on write left out
  (`rows.write_set`: `created_at` and `updated_at` for `content_items`), along with the serial
  id and the reference columns, named by their targets. So if only `updated_at` moved, the six
  items' inputs hash as on the clone. If any other column changed, such as `title`, `served`,
  `type_attrs` or `has_gi`, those items' `inputs_sha256` differ and the plan diff is not empty.
- **What prod checks in advance:** compare the six rows on prod with `rhx_clone_rebuild4`, column
  by column, leaving out `created_at` and `updated_at`. The plan diff can be empty only if they
  are equal.

## 11. After apply / deploy

_TODO._

## 12. Retrospective

_TODO._

## Not covered

- **Not fixable from stored evidence:** the speech under the mid-episode loops, and item 687's
  missing speech (510 words for 54 minutes, MOSS failover). It was never transcribed and no stored
  artefact holds it. Summaries, GI and KG already built on loop text can be counted (L4) but not
  rebuilt under the ladder.
- **Publisher transcripts** are not scanned.
- **Loops under 15 words,** and loops whose repeats vary, are below the rule.
- **One stretch per item:** Eval's rule keeps one loop per episode. A second loop in a flagged
  episode, or a loop in an episode whose flagged stretch fails the rule, is not counted.
- **The gating scoreboard rows** (S1n, S1c, S12) are not measured yet; they come with the
  prediction.
- **The ad-free document's loop seqs** are not mapped yet for the 23 items that are not
  ad-free-aligned over the loop (134 − 111).
- **Items ingested after the 2026-12-18 dump** are not on the clone.
- **No mutation run** for 0085 (the review's M3). Bar 1's red is a missing module. Eval ruled it is
  not needed before registering: the verify-fail tests already put deleted rows back and break
  counts.
- **`scan38.py` against the reference** (the review's M4): after the apply, Public's scan38 flags
  4 of the 134 (676, 1045, 2565, 3188), and the reference detector flags none. Why the two disagree
  is not established. The reference detector is the bar.
- **The read-only post-check's PASS on real rows** is not shown before prod. It needs the index
  step's embedding run. The unit tests cover the PASS verdict. On `rhx_clone_rebuild4` the check
  was run only where it must fail: before the apply, and after a rolled-back apply with no index
  step.
- **Why six listed items' `content_items` rows changed on prod after 0084** is not checked.
- **Why 9 items' later index windows keep their text after a cut** (1370, 1645, 1697, 1786, 1845,
  2325, 3197, 3576, 3609; `m1_breakdown.out`) is not established. The index step re-embeds by
  `text_hash`, so an unchanged window stays current whatever the reason.
