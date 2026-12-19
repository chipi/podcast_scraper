---
id: 0082_adfree_cut_on_rows
class: full
status: open
issue: none (database's request, 2026-12-19; 0030's verify FAIL on the batch 3 lock)
touches:
  - src/podcast_scraper/upgrade/migrations/m0082_adfree_cut_on_rows.py
---

# 0082: the ad cut 0030 measures as missing, applied to the served ad-free rows

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

The id is provisional: the next free one on `batch-3/public` when this was written (0081 the
highest), to be confirmed by database.

Scripts and outputs: [0082_adfree_cut_on_rows/](0082_adfree_cut_on_rows/). They hold no transcript
text: `plan30.py`, `drops30.py` and `drops30b.py` run 0030's own plan in memory (with the Common
extension loaded), and `predict30.py` reads the clone.

The cut-quality and gap scripts call the Common cut directly, so they name the private package and
stay out of this repo (ADR-170). They are on the workstation, with their outputs, under
`~/.cache/ptg/t/census-30/` (`census.py`) and `~/.cache/ptg/t/gap-30/` (`gaplib.py`, the
definition; `run_pop.py`; `summ.py`). Their outputs hold transcript text.

## 1. Intake

- **0030 on files.** Common `m0030_adfree_cut_resynced` re-runs today's ad cut on each served
  episode's stored raw text and segments: Common `stages/workflow/adfree_transcript.py`
  `build_adfree_artifacts`, the pipeline's own cut. It calls no model. Common 62c6a071 added a
  German pattern row (`stages/gi/ad_regions.py:47`, `CUT_LANGUAGES = ("en", "de")`), so 0030's
  verify on rehearsal-final reports 150 episodes whose stored ad-free text is not today's cut. The
  record says new episodes only.
- **Rows.** After the cut-over the corpus is served from rows (ADR-169), so a file rerun changes no
  served byte. 0030 is also below the regime, and `upgrade rerun` refuses it. Database's ruling
  (2026-12-19): a rows migration under the full method, with 0030's file verify recognising it the
  way 0049's recognises 0072.
- **A bug found on the way, fixed separately.** 0030 read the GI as plain JSON, so on every 4.0 GI
  file it skipped every quote. Common PR 171 fixes it under the light record
  `m0030_quotes_read_as_gi4`. m0024 had the same bug (PR 172, `m0024_quotes_read_as_gi4`); an
  audit of every migration reading `transcript_ref` found no other. This record uses 0030's
  fixed plan.
- **The 150 on `c_rc_walk`** (`predict30.py`):
  - all 150 match one `content_items` row by `type_attrs->>'metadata_relative_path'`;
  - all are `language = 'en'`: German ad reads inside English episodes;
  - row `seq` equals the file segment index, with `start_ms` equal on all 131,630 rows.
  - 148 served ad-free documents equal today's `.adfree.txt` byte for byte. The other 2 (items 282
    and 2113) are `corrected` version 2, ahead of the files on speaker prefixes (0072, 0080), and
    440 segment labels on rows differ from the files.
  - So the cut is applied to the rows as they are. Re-importing file text
    (`corpus_writer.sync_documents`, `db/corpus_writer.py:829`) would revert those.
- **No rows code re-cuts ad-free text today.** 0072, 0073 and 0080 edit voice fields only.
- **Precedent for chunks and vectors:** 0072's record (search index section). The migration writes
  the chunk rows, and the next incremental index build re-embeds the changed items, by item
  fingerprint (`search/two_tier_indexer.py:263-283`). That is not a rebuild.

## 2. Outcome and baseline

Snapshot `c_rc_walk`: the rehearsal-final import plus the rows migrations to 0081, read-only.

**The target.** 0030's verify on files: 150 episodes not on today's cut, on rehearsal-final. On rows,
the outcome is the 150 served ad-free documents equal to today's cut: 0 now, 150 after.

**Cut quality, the baseline across the 150** (`census.py`, read-only, the real
`build_adfree_artifacts` on the stored raw text):

- **The rule.** A segment overlapping an ad region by at least 1 character is dropped whole
  (`ad_regions.py:646` `_overlaps_any`). There is no partial trim. 360 regions; each drops at least
  one segment.
- **Talk cut.** 3,958 characters of dropped segments lie outside every region, in 78 of 2,445
  dropped segments. By episode: 94 have 0 characters, 27 have 1-50, 27 have 51-200, 2 have more
  than 200. The 40 largest were read, and all are ad, promo or outro text. 38 small ones are
  unread.
- **Ad text left inside a region:** 0 in all 150, which the rule forces.
- **Ad body left outside its region** (a detector gap, not a cut gap). The definition is fixed in
  `gaplib.py`: a same-voice run after a region, up to its last sponsor cue. It was refined
  once after reading (v2). Measured by `run_pop.py` and `summ.py`:

| Population | Regions | Bodies kept | Episodes | Characters | Reading: flagged right | Reading: unflagged right |
| --- | --- | --- | --- | --- | --- | --- |
| the 150 | 360 | 51 | 41 | 3,062 | 19 of 20 | 6 of 10 |
| 200 English-only episodes (seed 30, 61 feeds, outside the 150) | 81 | 10 | 8 | 1,675 | 8 of 10 | 8 of 10 |

  Both are lower bounds: the reading found misses among unflagged runs. In the 150, 3 regions are
  followed by a second sponsor's whole read that the detector did not find. The gap is in the
  detector shared with the pipeline, so new episodes have it too. Database takes it to the
  operator as "fix the detector or accept". This migration applies the detector as it is.

## 3. Diagnosis by loss

One cause, 150 of 150: the stored ad-free text predates the German pattern row, so its German reads
were not cut. No other loss is in scope: the ad bodies the detector leaves outside its regions
(§2) are the detector's, not this migration's.

## 4. Prediction

Dated: 2026-12-18T23:45Z (UTC), before any code.

Corrected 2026-12-19, still before any code: the first prediction counted 92 `turns` rows
rewritten, from 0030's file plan. On rows every `turns` sidecar of the 150 describes the raw
transcript (149 of 149 name a raw `source.transcript_ref`; `predict30.out`
`sidecar_turns_row_describes_adfree` 0), which the cut does not touch. 0030's 92 were
`.adfree.turns.json` files, which rows do not hold. So 0082 writes 0 `turns` rows, and the total
falls by 92.

Corrected again 2026-12-19, still before the segment code: a new `seq` is a new primary key
(`segments` is keyed on `item_id`, `document_id`, `seq`), and `ctx.rows.update` refuses to change
a primary key (`upgrade/rows.py:580`). Database ruled (A): each renumbered segment is deleted and
inserted at its new seq, in ascending seq order after the 2,058 cut ones are deleted, so no key
collides and the rows end as a re-import of the cut files would leave them (seq 0..n-1). A
text-only change stays an update. `segments` writes rise from 109,095 to 216,118, and the total
from 123,687 to 230,710 (`predict30.out` `segment_writes_*`).

What a segment delete does to the rows that point at it, read on `c_rc_walk`: nothing. No
foreign key references `segments` or any of its partitions, and no trigger is set on `segments`,
`evidence`, `search_chunks`, `documents`, `podcast_ad_maps`, `item_sidecars`, `item_nodes` or
`item_entities` (`pg_constraint` by `confrelid`, `pg_trigger`). `evidence` and `search_chunks`
reference only `documents` (`ON DELETE CASCADE`, and no document is deleted). They hold
`start_seq` and `end_seq` as plain integers, checked by `CHECK` span constraints only, so the
apply updates them to the new seqs in the same transaction, keyed by `evidence_id` and
`chunk_id`. Nothing is cascaded away or refused mid-run. A chunk's `natural_id` names its scope
and index, not the document's text, so it is kept. Undo replays the receipts in reverse
(`rows.py:1308`, `order_by(seq.desc())`), so each insert is removed before its delete is
restored.

The second re-read (fresh sonnet reader, 2026-12-19T00:29Z) asked for six rows, all here:

- A re-inserted segment is its stored full row with only `seq`, and `text` where it changes,
  replaced. `segments` has no serial or generated column, so the insert is exact.
- The framework's own guard makes the no-cascade finding binding at run time: `ctx.rows.delete`
  calls `_refuse_dependents`, which refuses a delete that a foreign key would carry to other rows.
- The 2,058 cut segments of a document are deleted before any insert, and the kept ones are
  processed in ascending old seq within each (`item_id`, `document_id`). A kept segment's new seq
  is its rank among the kept ones, never above its old seq, so the target key is always free.
  Descending order would collide.
- The 14 in-place text updates keep their seq: they are kept segments at their own rank, a key no
  delete or insert of this run touches.
- Evidence written: 10,178, now counted as any row whose seq, character offsets or in-segment
  offsets move (`predict30.out` `evidence_written` 10,178; `evidence_written_offsets_only` 0).
- No foreign key links `embeddings` to chunks or quotes; it keys on `object_id`. The 1 deleted
  chunk's embedding row stays until the next index build, which drops it.

From `predict30.py` on `c_rc_walk`, `predict30.out`. The cut is 0030's fixed file plan per item
(`drops30.py`, `drops30b.py`: the dropped segment indices). Kept segments are re-rendered as rows
hold the screenplay: the first segment is `Label: body`, a same-label continuation is a space then the body, a new
turn is `\nLabel: body`, and the document's final newline stays on its new last segment.

The predictor checks itself against 0030's own plan:

- the new text equals the plan's new `.adfree.txt` byte for byte on 148 of 150. The 2 that differ
  are items 282 and 2113, whose rows lead the files;
- 11,816 evidence rows land on the plan's quote offsets. 133 differ, all in item 282, where the
  rows prediction slices to the quote's text on 133 of 133 and the file plan on 0;
- 1,295 evidence rows have no plan quote; all are in the 16 items with no quote after a cut, and 0
  of them move.

| Rows written | Integer |
| --- | --- |
| `segments` in the 150 ad-free documents, before | 131,630 |
| `segments` deleted | 2,058 |
| `segments` kept unchanged (seq and text; 129,572 kept = 22,535 unchanged + 107,037 updated) | 22,535 |
| `segments` kept, renumbered: deleted, then inserted at the new seq (2 writes each) | 107,023 |
| `segments` kept, text changed (a turn prefix joined or split at a cut: 89; the final newline handed on: 71) | 160 |
| `segments` updated in place (text changed, seq kept) | 14 |
| `segments` kept whose seq or text moves (107,023 re-inserted + 14 updated) | 107,037 |
| voices (`voice_id`) left with no ad-free segment, all on the raw variant still | 51 |
| `documents` corrected in place (version + 1, `change_kind` `corrected`) | 150 |
| `documents.body_sha256` equal to the sha256 of the joined kept segments | 150 of 150 |
| `evidence` removed | 0 |
| `evidence` moved (seq or character offsets) | 10,178 |
| `evidence` whose text is not its new slice | 0 of 13,244 |
| `evidence` retexted (0030's file plan retexts 33 GI quotes; on rows each already equals its new slice) | 0 |
| `insights` left with no support | 0 |
| `search_chunks` in the 150 | 4,954 |
| `search_chunks` spanning a cut (re-bounded 350, wholly cut 1) | 351 |
| `search_chunks` re-bounded whose old range kept segments on both sides of a cut | 171 |
| `search_chunks` re-bounded whose `speakers` change | 3 |
| `search_chunks` wholly cut, deleted | 1 |
| `search_chunks` moved only (seq or offset), not spanning a cut | 3,486 |
| `search_chunks` updated (350 + 3,486) | 3,836 |
| `podcast_ad_maps` rewritten | 150 |
| `item_sidecars` `turns` / `context` / `bridge` rewritten | 0 / 22 / 27 |
| `context` rows rewritten by removing that item's own removed entity names (case-insensitive exact) from its people fields and `companies`; nothing added, no other field moves (matching all 26 names on every item would give 64, the wrong rule) | 22 |
| `item_sidecars` of those kinds in the 150, not rewritten | 149 / 128 / 123 (of 149 / 150 / 150) |
| `item_nodes` / `item_entities` deleted (entities found only in the cut text: 30 Organization, 7 Object, 2 Person; each one `mentions` edge) | 39 / 39 |
| `content_items.updated_at` stamped (readers key caches on it, as 0072) | 150 |
| `content_items` count fields (the file plan rewrites `metadata.json` counts on 27 episodes; `content_items` has no count column) | 0 |
| **`rows_changed_by_table` total**: segments 216,118 (2,058 deleted + 107,023 deleted and 107,023 inserted + 14 updated), evidence 10,178, search_chunks 3,837, documents 150, podcast_ad_maps 150, item_sidecars 49, item_nodes 39, item_entities 39, content_items 150 | 230,710 |

Standing after the apply, on the clone: a second apply writes 0. The undo restores 230,710 rows from
receipts and refuses 0, after which the rows are the snapshot's. 0030's file verify recognises 150
of 150 as closed by the receipts.

Reached and not reached:

- Reached: the 150 items' served ad-free documents. Nothing else.
- Not reached: raw, cleaned and `en` documents; `entities` rows (29 of the 39 also appear in other
  items); `insights` text; `podcast_word_timings` (0 rows for these items); `insight_mentions` (0
  rows for the 39).

What must not move:

- every document outside the 150, and the raw, cleaned and `en` variants of the 150;
- every segment and chunk outside the 150 ad-free documents;
- every kept segment's `voice_id`, `speaker_label`, `speaker_id`, `start_ms`, `end_ms` and
  `source_segment_id`;
- every evidence row's `text`, `speaker_id` and `item_id`, and every `insight_support` row (no
  evidence is removed);
- every insight's text, `grounded`, `visible` and support;
- `entities`, `person_roles`, `insight_mentions`, and every `item_nodes` and `item_entities` row
  other than the 39 pairs;
- every `item_sidecars` row of another kind (`speaker_diagnostics` and the rest), and the 400
  `turns`, `context` and `bridge` rows not rewritten (all 149 `turns` rows among them);
- `content_items` other than `updated_at`: `served` (1 on all 150), `withheld` and `unusable`
  (false on all 150), `audience` (public on all 150), `type_attrs`.

The GI has 13,247 quotes in the 150 and rows have 13,244 evidence rows: the 3 without a row are
not written.

Derived surfaces after the commit:

- the next incremental index build re-embeds the 150 items' chunks, 4,953 after the commit, by item
  fingerprint as for 0072. Of those, 352 have new text (the 350 re-bounded, plus 2 moved chunks
  holding a segment whose prefix changed), and the other 4,601 re-embed to the same text. The moved quotes keep their vectors, since their text is unchanged. The 1 deleted chunk's
  vector goes with the build;
- the projections (`entity_item_counts`, `entity_type_counts`, `entity_weeks`) rebuild after it;
- clusters and identity read the 39 removals at their next build.

0030's file verify: it counts the 150 as closed by this migration's receipts and fails on any of
them this migration did not write. This is database's accepted rule, as for 0049 and 0072.

## 5. Acceptance

Read by a fresh agent (sonnet, read-only), 2026-12-19, minutes 7: `ACCEPTANCE: rows to add (11)`.
All 11 are now in §4, each with an integer from `predict30.py`:

1. Kept segments unchanged: 22,535. The 107,023 are only those whose seq moves. (The first
   answer, 22,549, counted the segments before the first cut; 14 of those take the final newline.)
2. 2,445 against 2,058. §2's census drops from the raw text, which includes 387 segments the stored
   ad-free text had already cut. §4's 2,058 are the ad-free rows this cut deletes. The 351 chunks
   spanning a cut include the 1 wholly cut.
3. Chunks: the 4,954 in the 150, 3 whose `speakers` change, 350 re-bounded and moved, and the
   re-embed count (4,953, 352 with new text). Chunks outside the 150 must not move.
4. `body_sha256` equals the joined kept segments, 150 of 150. The cleaned and `en` variants must not
   move.
5. Metadata counts: `content_items` has no count column, so 0.
6. Evidence `speaker_id` and `item_id` must not move. Retexted 0 (against the file plan's 33). The
   3 GI quotes with no evidence row are stated.
7. KG: each of the 39 `item_entities` rows is the one `mentions` edge, so 39 edges. `entities`,
   `person_roles` and the other nodes must not move.
8. Sidecars not rewritten: 149 / 128 / 123 (57 for `turns` before the correction above).
9. Voices left with no ad-free segment: 51. The raw variant keeps them, and `person_roles` must not
   move.
10. Standing: a second apply writes 0, the undo restores 230,710 rows and refuses 0, and 0030's
    verify reads 150 of 150.
11. `rows_changed_by_table`: 230,710, by table (123,779, then 123,687, before the corrections above).

Revised §4 re-read by a fresh agent (sonnet, read-only), 2026-12-19T00:05Z, minutes 3:
`ACCEPTANCE: rows to add (1)`, the context rule, now in §4. It confirmed the sums, the 0 of 149
`turns` rows naming an ad-free transcript, and the 22 `context` rows on `c_rc_walk`. Not checked:
that 0030's file rebuild of the digest only removes names (a capped list could also add or
reorder). On rows 0082 only removes.

Step-8 spot checks, from the review:

1. Items 282 and 2113 keep their 0072 and 0080 prefixes; item 282's 133 evidence rows each slice to
   their text.
2. One of the 71 documents whose last segment takes the final newline: the body ends in `\n`, and
   `body_sha256` matches the joined segments.
3. The wholly cut chunk is gone; one re-bounded chunk has the range of its first and last kept
   segment and recomputed `speakers`.
4. One of the 89 segments whose prefix changed reads with exactly one `Label:` where a turn starts,
   and none where it joins.
5. One deleted `item_entities` pair is gone, while its `entities` row stays (29 of the 39 appear in
   other items).
6. The undo on the clone returns 2,058 segments, returns the 107,023 re-inserted ones to their old seq byte-equal, and returns the 150
   documents to their prior version.

The open calls, decided before code:

- **Chunks.** A chunk spanning a cut keeps its id and takes the new range from its first to its last
  kept segment. After renumbering, that range is contiguous. `start_offset` is kept when its first
  segment is kept, else 0. `end_offset` is the kept last segment's length when its old last segment
  was cut, else the old offset shifted by that segment's prefix change (as evidence is). `speakers`
  is recomputed.
  - 171 of the 350 kept segments on both sides of a cut, so their text now joins across it.
  - Re-chunking with the indexer would give new chunk ids, which nothing else references (0072's
    record: a chunk is a range plus `speakers`, with no text column). It is not chosen because it
    would also move the boundaries of the 4,603 chunks that do not span a cut.
  - The reviewer of §8 can overrule this.
- **Items 282 and 2113.** They are cut from their rows, not from the file plan; §4's checks show the
  difference.
- **An emptied segment.** The cut drops whole segments, so none is left empty. The final newline
  rule is in §4.
- **Metadata counts and flags.** There is no row target for the counts, and the flags must not move.

## 6. Build

- **Public hook type:** `stage_hooks.AdfreeCutFromRows`, `adfree_cut_from_rows`, held in
  `rc/batch-3-public` (8fb7cf75c; it moves 0068's code digest, re-measured once at the lock).
- **Common owner:** `stage_owners._adfree_cut_from_rows`, Common PR 173, held, light record
  `adfree_cut_from_rows_owner`; `PUBLIC_REF` 8fb7cf75c. CI: `VERDICT GREEN — success 3`.
  Prod needs the Common release carrying it before 0082 can run (§10).
- **Tests first:** `tests/integration/upgrade/test_m0082_adfree_cut_on_rows.py`. Red: `ImportError:
  cannot import name 'm0082_adfree_cut_on_rows'`. Green: `19 passed`. They cover the exact rows
  written, a dry run, undo equal to a snapshot of every touched table, a second apply refused,
  every refusal with nothing written (no hook owner, a hook answering None, dropped seqs not the
  listed ones, a wrong ad-free sha, an unknown item, no raw document, evidence over a dropped
  segment, a KG pair with no `item_nodes` row), and `VerifyFailed` on wrong constants or a wrong
  body sha.
- **Code:** `src/podcast_scraper/upgrade/migrations/m0082_adfree_cut_on_rows.py` and the list
  `src/podcast_scraper/upgrade/lists/0082_adfree_cut_on_rows.json` (ids, shas and seqs only;
  sha256 3f5c022f…8632, the constant `LIST_SHA256`). Not registered: batch 3's migrations register
  in one PR at the end, as 0081's record says.
- **Rules the build added to §4, each tested or counted:**
  - a chunk that began inside a turn prefix the cut removed starts at its segment's start, counted
    as `chunks_start_in_removed_prefix`; one that would end inside one refuses the run;
  - evidence whose shifted in-segment offset would go negative refuses the run;
  - a kept segment with no turn label refuses the run;
  - every refusal of an item is checked before that item's first write; a refusal rolls the whole
    run back.
- The build was written by a sonnet implementer from a written spec and reviewed here; the review
  replaced its silent clamping of chunk offsets with the counted rule above.

## 7. Measure

Measured 2026-12-19 on `c_m0082`, a TEMPLATE copy of `c_rc_walk` (0078 to 0081 applied). Code:
public `feat/m0082-adfree-cut-on-rows` 94c96c748 with Common `feat/adfree-cut-from-rows-owner`
3c25ce42d, loaded through Common's entry-point shim (`extensions: ['mcp', 'intelligence',
'stages']`, `provides_hook: True`).

- **Beside this record:** the gate report `0082_adfree_cut_on_rows.gate.json` (code digest
  86b4e4ee…d07a, `plan_sha256` 8a4e5b51…55bd) and `0082_adfree_cut_on_rows/measure_0082.json`.
  Neither holds transcript text.
- **The scripts, beside this record** in `0082_adfree_cut_on_rows/`: `measure_0082.py`,
  `reapply_check.py` (output `reapply_check.json`) and `after82.py` (output `after82.json`).
  `measure_0082.py` and `reapply_check.py` load Common through 0081's `shim.py`; none names
  Common's package (ADR-170's guard: `5 passed`). The driver, which holds workstation paths, and
  `after82.py`'s excerpts, which hold transcript text, stay in `~/.cache/ptg/m/0082/`.
- **One run before the one reported** failed in the measure script's own before-state digest (a
  1 GB string limit on 6.2 million segment rows), before any write; the clone still read
  `0081_bridge_ids_on_their_rows` as its last migration.

| Number | Predicted (§4) | Measured |
| --- | --- | --- |
| run-time cut drops the listed seqs | 150 of 150 | 150 of 150 (the apply refuses otherwise) |
| `segments` deleted / re-inserted / text updated | 2,058 / 107,023 / 14 | 2,058 / 107,023 / 14 |
| `documents` corrected | 150 | 150 |
| `evidence` written | 10,178 | 10,178 |
| `search_chunks` re-bounded / moved / deleted | 350 / 3,486 / 1 | 350 / 3,486 / 1 |
| chunks starting in a removed prefix | (not predicted) | 0 |
| `podcast_ad_maps` | 150 | 150 |
| `item_nodes` / `item_entities` | 39 / 39 | 39 / 39 |
| `item_sidecars` context / bridge / turns | 22 / 27 / 0 | 22 / 27 / 0 |
| `content_items` stamped | 150 | 150 |
| `rows_changed_by_table` total | 230,710 | 230,710 (gate and apply) |
| segments after, in the 150 | 129,572 | 129,572 |
| chunks after, in the 150 | 4,953 | 4,953 |
| documents with seqs 0..n-1 / sha equal to joined segments | 150 / 150 | 150 / 150 |
| evidence slicing to its text / out of its document's range | 13,244 / 0 | 13,244 / 0 |
| chunks out of their document's range | 0 | 0 |

- **The gate** (`rows.gate_report`, rolled back): class full; "no row scoreboard registered: gated
  on the plan only", so no gating number was measured, as for every rows migration here; verify
  ok; the clone after it equal to before (every digest).
- **What must not move:** every other item's rows in all twelve tables digested (`segments`,
  `documents`, `evidence`, `search_chunks`, `podcast_ad_maps`, `item_nodes`, `item_entities`,
  `item_sidecars`, `content_items`, `insights`, `insight_support`; `entities` whole) equal before
  and after; the 150 items' `insights` and `insight_support`, and `entities`, equal too.
- **A second apply:** refused, "0082_adfree_cut_on_rows is applied already".
- **The undo:** 230,710 receipts, 230,710 restored, 0 kept; every digest equal to the
  before-state, so every segment is back byte-equal at its original key with the evidence and
  chunks that point at it; the migration reads `undone`.
- **The apply again:** the same receipts by table, verify ok. Its `documents` and `item_sidecars`
  rows first differed from the first apply's; `reapply_check.py` (undo, apply, digest, twice)
  shows them equal with `updated_at` left out (`documents`, `item_sidecars`, `segments` all
  True), so the difference is the `now()` stamps only.
- **§4's integers the measure did not print**, from `after82.py` (`c_rc_walk` against
  `c_m0082`, `after82.json`), each equal to §4: voices left with no ad-free segment 51; kept
  segments whose text changed 160, of them prefix changes 89 and final newlines handed on 71;
  chunks whose `speakers` change 3; re-bounded chunks with kept segments on both sides of a cut
  171; chunks after 4,953, of them with new text (re-embedded) 352.
- **Not run:** the full `upgrade verify` (`verify_all`), because 0082, like 0072 to 0081, is not
  registered until batch 3's one registration PR (0081's record says the same); `make ci-fast`,
  which the X3 may not run: CI on the PR is that check.
- **0030's file verify is not built.** §4 says it counts the 150 as closed by 0082's receipts.
  Neither Common's `m0030_adfree_cut_resynced.py` nor public's `src` holds such a rule (grep for
  `0082` and for receipts read from rows: none). Asked of database (§8 condition 2).
- **Re-run from the committed scripts**, 2026-12-19, after their queries were rebuilt with
  psycopg's `sql` composition (bandit B608 on the f-string queries; no suppression): undo, then
  `measure_0082.py`, then `reapply_check.py` on `c_m0082`. The gate report and every count equal
  the first run's; the outputs beside this record are the re-run's. Only the after-digests of
  `content_items`, `documents` and `item_sidecars`, which include `updated_at`, differ, as the
  reapply check shows they do between any two applies.
- **Run time on the X3:** 655 s for the whole measure (digests, gate, apply, checks, undo, reapply); the apply alone was not timed.

The builder's verdict: **GO**. Every §4 number is met exactly; the deciding one is the run-time
cut's drops equal to the list on 150 of 150, which the apply enforces.

## 8. Verdict

Fresh reviewer (sonnet), 2026-12-19, commit d7adc39d2 (`git diff 94c96c748 HEAD -- src` empty),
minutes 7, tokens about 38k of 40k: **GO WITH CONDITIONS**. Prediction against gate: 15 rows, 15
equal. `verify_rows` is independent of the cut's code but does not check which seqs were dropped,
chunk offsets or `speakers`: the cut's correctness rests on the apply's run-time check against the
list and on the tests. The open calls (chunk re-bounding, the start-in-removed-prefix rule, items
282 and 2113 cut from rows, metadata counts 0) accepted. The list holds ids, shas and integers only.

Conditions, and where each stands:

1. **Excerpts read by a fresh reader** (282, 2113, a final-newline document, a turn start, the
   wholly cut chunk, a re-bounded chunk, a surviving `entities` row). Written privately by
   `after82.py` (six excerpts, kept out of the repo) and read by a fresh agent (sonnet, read-only),
   2026-12-19, minutes 1, tokens about 9k: **READ VERDICT: CLEAN**.
   - Item 1654: seqs renumbered by rank, and the final newline handed to the new last segment.
   - Item 1654's chunk 182610: re-bounded from 0..18 to 0..17.
   - Item 282: renumbered by rank, no newline to hand on. The reader could not check one thing:
     the excerpt does not show the label of the turn before the kept `\nSPEAKER_01:` start, so
     whether that turn start is right was not read. The dropped turn was another voice's.
   - Item 578's chunk 146968: 352..367, wholly inside the dropped seqs, deleted.
   - Item 2113: renumbered, the final newline handed on.
   - `org:wistaprint`: its `entities` row is still there, with no `item_entities` rows left
     anywhere.

   Not excerpted: a same-label join, where a cut ad between two turns of one voice turns the
   second into a continuation. The scenario tests cover it; no prod item was read for it.
2. **0030's file verify, the full `upgrade verify`, `make ci-fast`.** Open: 0030's file verify
   is not built (§7); `verify_all` waits for registration; ci-fast is CI on the PR.
3. **§4's unmeasured integers.** Met: all seven equal §4 (§7, `after82.json`).
4. **Prod's own plan diffed, with `chunks_start_in_removed_prefix` 0.** In §10.
5. **`reapply_check.py` and its output beside the record.** Done.
6. **The operator told that the 27 `metadata.json` counts will not match the rows.** In §10.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

- The `migrator` role holds `MAINTAIN` on `corpus.segments`: `ctx.rows.insert` runs `ANALYZE` as the
  table grows (at the 1,000th and 16,000th insert of this run). Without it the run refuses and
  rolls back, writing nothing.
- The Common release carrying the `adfree_cut_from_rows` owner is deployed; without an owner the
  apply refuses.
- Prod's own per-item plan is diffed against this clone's. `chunks_start_in_removed_prefix` must
  be 0 on prod as here; a non-zero count or any refusal is NO-GO for that run.
- **For the operator:** the file plan rewrites `metadata.json` counts on 27 episodes; on rows
  nothing holds those counts, so nothing is written. Wherever a file still carries one of those
  counts, it will not match the rows.

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- **The chunk rule is not measured against the indexer.** §5 decides it: keep the id and re-bound.
  How the indexer would chunk the new text was not compared. For the 171 chunks whose text now joins
  across a cut, a fresh chunking could draw other boundaries.
- **Vector staleness.** The 150 items' chunk vectors are stale between the commit and the next
  incremental index build, as in 0072.
- **Which `metadata.json` counts the file plan rewrites on 27 episodes.** No row column holds a
  count, so nothing is written. Which counts they are was not read.
- **The 33 quotes 0030's file plan retexts.** On rows, all 13,244 evidence texts already equal their
  new slice, so rows need 0. Why the files differ was not traced.
- **The 3 GI quotes with no evidence row** (13,247 against 13,244): not traced.
- **The 51 voices left with no ad-free segment.** They were counted, not read: whether each is an ad
  narrator only, and whether any reader lists a document's voices, are not checked.
- **Prod.** These counts are `c_rc_walk`'s. Prod's own per-item plan is diffed in §10.
- **The detector gap and talk-cut readings.** They rest on samples (20 and 10 per population, the
  40 largest by size), not on a full read.
