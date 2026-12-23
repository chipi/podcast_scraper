---
id: 0085_asr_loops_cut
class: full
status: open
issue: none (batch 4 item 38, on the operator's word through database, 2026-12-23)
touches:
  - src/podcast_scraper/upgrade/migrations/m0085_asr_loops_cut.py
  - src/podcast_scraper/upgrade/lists/0085_asr_loops_cut.json
---

# 0085: ASR transcript loops cut from the served rows, from stored evidence

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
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
- **Eval's detector scripts** (`asr/detect.py`, `hall/scan.py`, `hall/looprate.py`, `hall/lsum.py`)
  are not in any repository yet. Asked of Eval, 2026-12-23, so that this record's scan and the
  migration's verify run the same code.
- **The guardrail inventory** in Eval's study, §2: no guardrail looks for repetition or words per
  second on the main transcript, and none of the loop signals is stored. The ingest-time guardrail
  is Ingestion's, in Common; this change repairs only what is stored.
- **The model for a rows cut:** `0082_adfree_cut_on_rows` (record and
  `upgrade/migrations/m0082_adfree_cut_on_rows.py`). It cuts segments from a served document's
  rows, renumbers them, and moves every surface built on them (the document, evidence and search
  chunks, the ad map, the KG pairs only in the cut text), with receipts and an undo.
- **Untranscribed speech** today: `transcription/gap_recovery.py` reports gaps under a diarized turn
  as `untranscribed_speech`, and `workflow/episode_processor.py:994-997` puts that list in the
  episode's provenance. Where the rows hold it is not read yet (section "Not covered").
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

The two implementations differ in details the text does not fix (tokenization, the 300-word
window's anchor, the stretch's audio span, the unit test's denominator, what "last 5%" is measured
against). The target list is the re-scan run on Eval's committed code, not this one.

## 2. Outcome and baseline

_TODO: after Eval's detector is committed and re-run on `rhx_clone_rebuild4`._

The change's own numbers, defined here and measured then:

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

_TODO: integers after section 2's baseline._

## 5. Acceptance

_TODO._

## 6. Build

_TODO._ The ladder, from stored evidence only:

1. a read-time hide of loop segments in the served transcript view, keeping the first unit;
2. a rows migration that cuts the loop text after its first unit in the raw and ad-free documents
   (GI evidence points into ad-free), with receipts, and adds an `untranscribed_speech` entry for
   each mid-episode window;
3. targeted search-index rows for those items;
4. the deterministic enrichers for those items.

No re-transcription, no DGX, no LLM call.

## 7. Measure

_TODO._

## 8. Verdict

_TODO._

## 9. Operator review

_TODO._

## 10. Before apply / deploy

_TODO._ The prod apply waits on the operator's go in prod's chat.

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
- **Where the rows hold `untranscribed_speech`** is not read yet; step 2 of the ladder needs it.
- **Items ingested after the 2026-12-18 dump** are not on the clone.
