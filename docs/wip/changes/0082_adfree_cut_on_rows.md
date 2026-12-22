---
id: 0082_adfree_cut_on_rows
class: full
status: landed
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

- **Revision 2, 2026-12-19: the ad rule changed.** Common PR 186 (`fix/ad-read-body-cut`, e938c1f8,
  build 8) cuts an ad read's body with its opener. Database ruled 0082 the rows-era replacement for
  0030's rerun, with its list rebuilt from the ad rule's run-time cut. `c_rc_walk` and
  rehearsal-final no longer exist, so the list is measured on `rhx` (prod's 2026-12-18 dump) after
  0081, by `scripts/measure/m0082/list_from_rows.py`, and §4 carries a dated second prediction,
  made before any list was built with the new cut. Everything in §2 to §8 that reads "150" or names
  `c_rc_walk` is the first list's and stays as it was measured; it is restated from the new list
  at its measure.

- **Revision 3, 2026-12-19: the list measured on `rhx`, 263 items.** Database ruled (2026-12-19)
  that 0082 takes today's cut, which is the operator's "fix the detector and re-cut". The list
  builder ran on `rhx` (`rhx closelistening: prod restore 2026-12-19T07:24Z (prod 2026-12-18), 0068
  and 0070-0081 applied (lock rehearsal, 0081 pause)`) at the lock (5ff87d482) with 0082 merged and
  Common at `rehearsal/batch-3-common` 17beabf9 (PR 186, the ad read body cut, plus PR 187, the
  seq-keyed owner). Its first run printed `listed 264, dropped_segments 2797, kg_removed 76,
  unchanged 3694`. One of the 264, `091927a2-68c7-11f1-88b4-437c9e7e52a7`, was a false drop of the
  body rule (§3 (ii)); database ruled (a): fix the rule at its cause. The builder was fixed (a
  continuation's inline label is stripped when it is the segment's own speaker label) and re-run
  with the same Common: `listed 263, dropped_segments 2796, kg_removed 76, no_cut 0, no_documents
  0, sha_not_segments 0, served 3958, unchanged 3695`. The shipped list is that output (sha256
  `e2f488d7…b520`) plus the reviewed block (§4 Revision 3), sha256 `f5df42bd…44c8`. §3 splits the 263 by cause. Everything below that reads "150" or names
  `c_rc_walk` is the first list's (or says so); the current numbers are the 263's on `rhx`. The
  apply's `_dropped` and the builder share one function in the module.
- **The first list (150 on `c_rc_walk`), superseded.** The bullets "The 150 on `c_rc_walk`" to
  "Precedent for chunks and vectors" above are the first list's intake. They stay as measured.

## 2. Outcome and baseline

Snapshot for the 263: `rhx` (prod's 2026-12-18 dump restored 2026-12-19T07:24Z, 0068 and
0070-0081 applied), read-only. `c_rc_walk` and rehearsal-final no longer exist; the first list's
numbers below are marked as such.

**The target.** On rows, the outcome is the 263 served ad-free documents equal to today's cut (the
cut Common's `adfree_cut_from_rows` makes on the raw document's rows). Baseline on `rhx` (list
builder, 2026-12-19): of 3,958 served podcast episodes, each with one served raw and one served
ad-free transcript (`no_documents` 0), 3,695 are equal to today's cut (the cut drops none of their
ad-free segments: `unchanged`) and 263 are not (it drops at least one: `listed`); the hook gave no
cut for 0 (`no_cut`), and of the 263 listed 0 hold an ad-free `body_sha256` that is not the sha256
of their segments' joined text (`sha_not_segments`; the builder checks it on the listed only). So the count of equal documents is 3,695 of 3,958 now and 3,958 after. 0030's
verify on files is not read on `rhx` (rows hold no files).

**The first list's target (superseded).** 0030's verify on files: 150 episodes not on today's cut,
on rehearsal-final; on rows, the 150 served ad-free documents equal to today's cut: 0 now, 150
after.

**Cut quality, the baseline across the first list's 150, measured on `c_rc_walk`, not re-measured
on `rhx` or for the 263** (`census.py`, read-only, the real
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

The 263 on the list, by the loss that put each there. Counted by `loss_counts.py` (output
`loss_counts.out`, from the three list files and the rehearsal copy's metadata files; no database)
and, for false drops, by `fp_classify.py` on `rhx` (read-only; it reads transcript text and prints
none; outputs `fp263.json` (ids and seqs) and `fp263.out`, beside this record). The
single-episode checks on `091927a2` (`f305_files.py`, `f305_diag.py`, `f305_rows.py`) load Common's
package, so they stay in `~/.cache/ptg/m/0082/` (ADR-170).

| Cause | Items | Dropped seqs (in today's list) | `kg_removed` pairs |
| --- | --- | --- | --- |
| (i) the first list's 150: stored ad-free text predates the German pattern row | 150 | 2,181 (2,058 before PR 186, +123) | 44 (39 before PR 186, +5) |
| (ii) 17 newer prod episodes, not in the rehearsal copy | 17 | 322 (311 before PR 186, +11) | 6 (5 before PR 186, +1) |
| (iii) PR 186, the ad read body cut: items the old code drops nothing from | 96 | 293 | 26 |
| Total | 263 | 2,796 | 76 |

The list before the body rule was fixed held one more item (264 items, 2,797 seqs); see "The
false drop" below.

**(i) The first 150.** One cause, 150 of 150, as measured on `c_rc_walk`: the stored ad-free text
predates the German pattern row, so its German reads were not cut. On `rhx`, with Common before
PR 186, all 150 are on the list with the same dropped seqs (150 of 150 identical), so prod holds
the same 150 episodes in the same state. PR 186 then adds seqs to 35 of them (123 seqs, 2,058 to
2,181) and, with 3 of the 17 below, widens 38 of the 167 (134 seqs). The superset holds on every
one: today's list drops every seq the list before PR 186 dropped (`True`). Database's 2026-12-19
note said PR 186 "widens 20 of the 168"; the script counts 38 of 167. They do not agree, and the
script's count is the one used here.

**(ii) What `rhx` holds that the first list did not (167 before PR 186, so 17 more).** 17 newer
prod episodes. None of the 17 is among the rehearsal copy's 3,612 metadata files
(`episode.episode_id`, `loss_counts.py`), so they were not on `c_rc_walk` or rehearsal-final:
episodes prod gained after that copy. Their stored ad-free text is not the old code's cut: the old
code drops 311 segments the stored text still holds, each a real drop by `fp_classify.py` (no kept
raw segment at its times has its body, with or without an inline label). Why prod's text lacks
those cuts for these 17 (which pipeline version wrote their ad-free documents, and when) was not
read: it needs `rhx` reads not done (Not covered).

**The false drop, and its fix.** The first run of the builder listed 18 items in this group, not
17: `091927a2-68c7-11f1-88b4-437c9e7e52a7` (item 305), seq 615, a false drop, not a cut.

- It is in the rehearsal copy's files (`episode.episode_id`), and the copy's `.adfree.txt` has the
  same sha256 as `rhx`'s served ad-free document, `450c7f32…` (`sha256sum` on the file;
  `documents.body_sha256` on `rhx`), so the stored text is the same one.
- 0030's file plan, run on that episode with Common before PR 186 (46140555) and with PR 186's
  build 8 (e938c1f8), finds nothing to rewrite (`build_adfree_artifacts` returns the same text,
  sha256 `450c7f32…`, and an equal ad map; scratch `f305_diag.py`, `f305_files.py`). That is why
  0030's verify never flagged it and it is not in the 150.
- On rows the hook (Common 46140555, and 17beabf9) keeps 1,233 of the raw document's 1,255
  segments (drops seqs 0 and 616 to 636), and the ad-free document holds 1,233 segments: the cut
  and the stored text agree in size.
- The cause is the rule that matches an ad-free segment to a kept raw one by `(start_ms, end_ms,
  body)` (the apply's `_dropped`, and the builder's copy of it). Ad-free seq 615 is stored as a
  same-voice continuation that still carries its own turn label inline (a space, the label
  `SPEAKER_00` and a colon, then its sentence; its `speaker_label` is `SPEAKER_00`). The kept raw
  seq 637, with the same `start_ms` and `end_ms` (2,018,060 and 2,021,900), opens a turn (a
  newline, the same label and colon, the same sentence). The rule stripped a turn prefix only from a
  text that starts with a newline, so the ad-free body kept the label, the raw body did not, and the
  pair did not match. Applied, that list would have deleted one real talk segment (81 characters).
- The check over the 264's 2,797 seqs (`fp_classify.py`) found this one false drop and no other (1
  false, 2,796 real; 1 item with only a false drop).
- Database ruled (a): fix the rule at its cause. The rule now strips an inline label (the label, a colon and a space) from a
  continuation (text starting with a space, the label, a colon and a space) only when that label
  is the segment's own `speaker_label`; a continuation carrying another voice's label is still
  compared whole. Tests, red first: the apply's `_dropped` on a fixture of this shape
  (`test_a_continuation_with_its_own_label_inline_is_not_a_dropped_segment`: `assert [1] == []`
  before the fix) and the builder's. The apply's `_dropped` and the builder now call one function,
  `dropped_seqs` in the module (its body rule, `comparable_bodies`); the test that holds them equal
  (`test_a_continuation_with_its_own_label_inline_is_not_listed_as_dropped`) passes.
- Rebuilt, with the same Common (17beabf9) on the same rows: 263 items, 2,796 seqs, 76 pairs.
  `cmp82.py` against the 264-item list: 263 items in both, 263 with the same dropped seqs, 1 only
  in the old (`091927a2…`), 0 only in the new, and the 76 pairs unchanged. The same builder with
  Common before PR 186 (46140555): 167 items against the earlier run's 168, again only `091927a2`
  missing, 167 with the same seqs. `fp_classify.py` on the 263: 0 false, 2,796 real.

**(iii) PR 186 adds 96 items** (293 dropped seqs, 26 pairs) that the old code drops nothing from.
The list before PR 186 (167 items) has none of them: the old code drops nothing from their stored
text, so PR 186's ad read body cut is their only loss. Their stored text and the cut's talk/ad
quality were not read here; the ad-rule record's hand read of the 106 added spans in nine
populations is the evidence (Not covered). Three of these 96 hold GI evidence over segments PR 186 now
cuts: 7 rows, reviewed as ad copy and deleted with the cut by a per-item rule (§4 Revision 3).

**Revision 2's prediction against this list** (made before any list was built, §4 Revision 2):

| Quantity | Predicted (range) | Measured |
| --- | --- | --- |
| items listed | 249 (202 to 306) | 263 |
| items added | 99 (52 to 156) | 113 (17 + 96) |
| of today's 150, items that drop more segments | 41 (38 to 44) | 35 |
| dropped ad-free segments | 2,394 (2,181 to 2,898) | 2,796 |
| `kg_removed` pairs | 44 (39 to 59) | 76 |
| items whose dropped seqs are not a superset of today's | 0 | 0 |

Items, added and segments fall in their ranges; the 150's count (35 against 38 to 44) and the pairs
(76 against 39 to 59) do not. Spans and characters were not measured (the list holds seqs).

No other loss is in scope: the ad bodies the detector leaves outside its regions (§2) are the
detector's, not this migration's.

## 4. Prediction

**Superseded for the shipped list.** Everything in this section down to "Revision 2" is the
first list's prediction (150 items, `c_rc_walk`, 0030's file plan), kept visible as made.
"Revision 2" is the prediction made before the list was rebuilt. "Revision 3", at the end of this
section, is the prediction for the 263 on `rhx`; it is the one the gate is read against.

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

Reached and not reached (the first list's, superseded; the 263's are in Revision 3 below):

- Reached: the 150 items' served ad-free documents. Nothing else.
- Not reached: raw, cleaned and `en` documents; `entities` rows (29 of the 39 also appear in other
  items); `insights` text; `podcast_word_timings` (0 rows for these items); `insight_mentions` (0
  rows for the 39).

What must not move (the first list's, superseded: it says no evidence is removed and no insight changes, which the reviewed rule of Revision 3 contradicts; the 263's list is in Revision 3):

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

Derived surfaces after the commit (the first list's; Revision 3 restates them for the 263):

- the next incremental index build re-embeds the 150 items' chunks, 4,953 after the commit, by item
  fingerprint as for 0072. Of those, 352 have new text (the 350 re-bounded, plus 2 moved chunks
  holding a segment whose prefix changed), and the other 4,601 re-embed to the same text. The moved quotes keep their vectors, since their text is unchanged. The 1 deleted chunk's
  vector goes with the build;
- the projections (`entity_item_counts`, `entity_type_counts`, `entity_weeks`) rebuild after it;
- clusters and identity read the 39 removals at their next build.

0030's file verify: it counts the 150 as closed by this migration's receipts and fails on any of
them this migration did not write. This is database's accepted rule, as for 0049 and 0072.

### Revision 2: the list is rebuilt from the ad rule's cut (Common PR 186, build 8)

Dated: 2026-12-19T12:38Z (UTC), before any list is built with the new cut. Nothing below was
computed on a corpus for this revision: every basis is an output the ad-rule record already holds
(`~/.cache/ptg/t/adbody/`, offsets only; the per-population table `pop_rates.out` beside this
revision's scratch files was made from them, `~/.cache/ptg/t/m0082rev/`).

**What changed.** Database ruled 0082 the rows-era replacement for 0030's rerun, and its list is
rebuilt from the ad rule's run-time cut: Common `fix/ad-read-body-cut` e938c1f8 ("an ad read's body
is cut with its opener, and its sponsor's sentences when the read gives an address"). Today's list
was built with the cut at Common 62c6a071 (the German pattern row); `stages/gi/ad_regions.py` is
byte-identical at 62c6a071 and at the PR's base 84647620 ("the old code" in the ad-rule record), so
the old code's measure is the baseline of this revision. The apply's own cut is unchanged in kind:
`adfree_cut_from_rows` (Common's owner, the pipeline's `build_adfree_artifacts`) on the raw
document's rows, so a list built with the new cut is the list the apply will check against. The
migration's constants (`LIST_SHA256`, `EXPECTED_ITEMS`, `EXPECTED_RECEIPTS`) and §4's first
prediction, above, are the old list's and are restated at the measure.

**Where the measure runs.** On `rhx`, the restore of prod's 2026-12-18 dump, once this rehearsal's
chain has reached 0081; not on `c_rc_walk` (deleted). The list builder is
`scripts/measure/m0082/list_from_rows.py` (read-only). `rhx` is prod's data, not the rehearsal-final
import the first prediction and the ad-rule populations come from, so the population below is
carried over, not measured there.

**The list's population.** Every served podcast item that holds a served raw and a served ad-free
transcript document and whose stored ad-free text the cut changes: at least one ad-free segment
dropped. The old list had that shape (150 items) because 0030's verify on rehearsal-final found the
stored text equal to the old code's cut on every other served episode. A cut that reaches further
adds the items where the new cut drops a segment the stored text still holds.

**Basis, from the ad rule's measure (build 8 against the old code; all offsets):**

| Population | Episodes | Changed | Spans added | Chars added | Spans removed |
| --- | --- | --- | --- | --- | --- |
| the 150 | 150 | 41 | 54 | 4,039 | 0 |
| English sample | 200 | 7 | 9 | 1,232 | 0 |
| German-row episodes | 20 | 4 | 6 | 217 | 0 |
| pop3 to pop8 (six fresh populations of 200) | 1,200 | 3, 7, 3, 9, 5, 6 | 4, 8, 4, 9, 6, 6 | 384; 1,228; 319; 1,119; 255; 574 | 0 |

The nine sum to 106 spans added. Against build 6: 1 span lost (REWE, 116 chars, one episode, seen in
the 150 and in the German-row set), 0 gained, on nine populations. Against the old code build 8
removes 0 spans on every population, so each of today's 150 keeps every segment it drops now and
may drop more. The 1,400 episodes outside the 150 and the German-row set (sample plus pop3 to pop8)
changed on 40 (2.9%; 1.5% to 4.5% by population), 46 spans, 5,111 chars. Applied to the 3,474
served episodes outside the 150 (3,624 served episodes in earlier records, not read on `rhx`).

**Prediction (integers on `rhx`, after 0081):**

| Quantity | Today's list (62c6a071) | Predicted, build 8 | Range |
| --- | --- | --- | --- |
| items listed | 150 | 249 | 202 to 306 |
| of them in today's list | 150 | 150 | 150 to 150 |
| items added | 0 | 99 | 52 to 156 |
| of today's 150, items that drop more segments | 0 | 41 | 38 to 44 |
| ad spans cut beyond the old code's (the 150, then the added items) | 0 | 168 (54 + 114) | 123 to 210 |
| characters in those spans | 0 | 16,700 (4,039 + 12,700) | 8,400 to 27,000 |
| dropped ad-free segments | 2,058 | 2,394 | 2,181 to 2,898 |
| `kg_removed` pairs | 39 | 44 | 39 to 59 |
| items listed whose dropped seqs are not a superset of today's | not applicable | 0 | 0 to 0 |

How each row was reached:

- **Items added, 99.** 40 of 1,400 changed episodes outside the 150 (2.86%) times 3,474 is 99. The
  range takes the lowest (3 of 200) and the highest (9 of 200) population rate: 52 and 156.
- **The 150, 41.** The measured 41 of 150 (54 spans, 4,039 chars) is exact if rhx's raw text of
  those episodes is the files' text the ad-rule measure read. The rows differ from the files on 2
  items (282 and 2113, speaker prefixes), so the range is 38 to 44. On rhx the 150 are the
  episodes whose stored text lacks the German reads; if prod's set differs, the 150 row is wrong
  and the item count with it.
- **Spans and characters.** 54 in the 150, plus 46 of 1,400 scaled to 3,474 episodes (114), 5,111 of
  1,400 scaled (12,700 chars). The characters are the ad ranges the cut adds, not the characters of
  the dropped segments: the whole-segment rule drops the segment that overlaps a range, which is
  never fewer (the census found 3,958 characters of dropped segments outside the old regions).
- **Dropped segments, 2,394.** 2 segments per added span (336) on 2,058. The 2 per span is not
  measured: the ad-rule outputs hold ranges, not rows. Range: 1 to 4 per span, on 123 to 210
  spans. This is the row least backed by a measure.
- **`kg_removed`, 44.** The old 39 stay (every old-code range is kept). New pairs need an entity
  that sits only in a newly cut span, in a named type and a non-speaking role, and the added spans
  are mostly the tails of reads already inside a region. 5 more, 0 to 20, is an estimate with no
  measure behind it.
- **Superset, 0.** Build 8 removed no old-code span in any population, and a cut that only adds
  ranges drops a superset of segments.

**Not predicted:** the number of chunks, evidence rows and receipts the apply writes (they follow the
list and are restated from it at the measure, as 0072's were).

### Revision 3: the 263 on `rhx`, rows as the plan

Dated: 2026-12-19T15:52Z (UTC), revision for the 263, before the gate.

Re-dated after the step-5 reader's conditions: the reviewed block is now in the shipped list file
(so its sha256 changed), two refusal paths are added, and the prediction was re-run with the
read-only role; the integers are unchanged.

The list is the rebuilt one (263 items, 2,796 dropped seqs, 76 pairs; the builder's output has sha256
`e2f488d7…b520`, §3; the shipped file adds the reviewed block below, sha256 `f5df42bd…44c8`).
Revision 2's "Not predicted" (chunks, evidence, receipts) is made here. The plan is the list's own
dropped seqs on the rows of `rhx` (prod's 2026-12-18 dump, 0068 and 0070-0081 applied), read-only
(role `corpus_ro`); 0030's file plan is not used. `predict_rows.py` (output `predict_rows.out`
beside this record) follows §4's rules above (the delete-and-insert renumbering, evidence and
chunk re-bounding, the ad map from the stage hook, the KG pairs, the sidecar rules, `updated_at`)
and the reviewed rule below, and counts the apply's refusals. It was run against the 0082 test
fixtures before `rhx`: its `rows_changed_<table>` equal the apply's receipts on both fixtures (a
throwaway test, not committed; the fixtures are not evidence about prod, and they hold no reviewed
rows, so the reviewed rule is not exercised by it).

Artifacts beside this record, each with the command that made it: `builder_run_264_first.out`,
`builder_run_168_pre186_first.out` (the builder's printed output, saved when run);
`builder_run_263.out` and `builder_run_167_pre186.out` (the same two lines transcribed from the
terminal after the fixed builder ran; the logs were not saved then); `cmp82.out` (`cmp82.py` on the
list files); `facts_rows.sql` with `facts_rows.out` (`rhxpsql.py --ro`: the 5 embeddings, the 0 of
20,834 clusters whose count is not their members, builds 22 and 23, the 58 of 726 segments, the
canonical rows); `predict_rows.out` (`predict_rows.py` on the shipped list, role `corpus_ro`).

**The reviewed rule (database, 2026-12-19).** Three PR 186 items hold evidence over segments the
new cut drops: 7 evidence rows (98271 to 98275, 86302, 46768), each read on 2026-12-19 by the
Public coordinator: all 7 are ad copy (creatine and zinc supplement copy in `3214407a…`, the
Ridgeline sponsor read in `8d466670…`, the tenweb sponsor read in `substack:post:184167026`). They
go with the cut. The list, with each row's item, seqs and basis, is the `reviewed` block of the shipped
list file (a module installed from the package cannot read `docs/wip`), put there by `add_reviewed.py`
from `reviewed_evidence.json` beside this record; the file's sha256 is `LIST_SHA256`. The rule as the
apply does it:

- an evidence row over a dropped segment that is on the reviewed list is deleted with the cut,
  receipted; one that is not on it refuses the run, as before; a reviewed row that is not over a
  dropped segment refuses too (`refusal_reviewed_evidence_not_found`);
- an insight is deleted only if every one of its supports is on the reviewed list; an insight with
  other support is kept, and an `insight_support` row of a kept insight on deleted evidence refuses
  the run (none is in this run: `insights_kept_with_other_support` and
  `refusal_kept_insight_on_deleted_evidence` 0);
- a deleted insight takes its dependents, through `ctx.rows` and in cascade-safe order, since every
  foreign key to `insights` and `evidence` is `ON DELETE CASCADE` (`pg_constraint`) and the framework
  refuses a delete that would cascade: `cluster_members`, then the member count of each cluster it
  was in, then `insight_mentions`, `insight_attribution`, `insight_support`, then `insights`, then
  `evidence`. `cluster_members`, `clusters` and `insight_support` have no `item_id` and are written
  with `item=` the item (`insight_mentions` and `insight_attribution` have one, `schema.py`);
- `canonical_insight_members` and `canonical_insights` (as representative) also key to an insight:
  0 rows on `rhx` (`facts_rows.out`); a non-zero count is a refusal, not a write;
- `embeddings` has a row per insight (5 here, kind `insight`, `facts_rows.out`); the table is insert-only for a
  migration (`PROJECTED_RECEIPTS`), so the index step after the chain drops them (§10).

The 5 insights, each read (`corpus.insights.text`, 2026-12-19): 4 are ad-derived, about the product
sold: `50115` (creatine for strength and brain health), `50116` (zinc carnosine and the gut
lining), `50117` (creatine at 5 g a day), `44153` (Ridgeline for asset managers). The 5th, `23767`,
is a **mis-grounded talk insight**: its text is about the episode's guest, who is named in 58 of the
item's 726 ad-free segments (`facts_rows.out`), and its only quote is the tenweb read, which says nothing of him. It
goes with the cut because re-grounding it needs a judgment stored evidence cannot make; it is
counted apart in the outcome table.

The member counts: the 3 clusters (`22140`, `26678`, `4846`, in builds 22 and 23, so 6 `clusters`
rows) hold 2, 2 and 3 members, each equal to its `cluster_members` rows, in both builds (`facts_rows.out`,
the `cluster_of_the_5_insights` lines; `rhx`: 0 of 20,834
clusters differ, the `clusters_total_and_member_count_not_its_members` line). They fall to 1, 1 and 2. 0066's verify rule (the extension's `_clusters_off`, which reads `corpus.clusters`
`member_count` against `corpus.cluster_members`) is the one kept: a cluster's count equals its
members. (`clusters_member_count_lowered`, `refusal_cluster_count_not_its_members` 0,
`refusal_cluster_left_empty` 0.)

| Rows written | Integer | Key in `predict_rows.out` |
| --- | --- | --- |
| items | 263 | `items` |
| `segments` in the 263 ad-free documents, before | 229,396 | `segments_before` |
| `segments` deleted | 2,796 | `segments_deleted` |
| `segments` kept unchanged (seq and text) | 56,097 | `segments_kept_in_place` |
| `segments` kept, renumbered: deleted, then inserted (2 writes each) | 170,488 | `segments_reinserted` |
| `segments` updated in place (text changed, seq kept) | 15 | `segments_updated_in_place` |
| `segments` kept whose text changes (prefix joined or split at a cut, final newline handed on: 82) | 205 | `kept_segments_text_changed`, `last_segment_takes_final_newline` |
| voices left with no ad-free segment (a `voice_id` with at least one segment in the document before the cut and none after; they stay on the raw variant) | 75 | `voices_wholly_cut` |
| `documents` corrected in place | 263 | `documents_corrected` |
| `documents` whose `body_sha256` is not their segments' joined text now | 0 | `refusal_adfree_sha_not_its_segments` |
| `evidence` moved (seq or character offsets) | 17,830 | `evidence_written` |
| `evidence` moved by in-segment offset only | 0 | `evidence_written_offsets_only` |
| `evidence` not its new slice, or with a negative offset | 0 / 0 | `refusal_evidence_not_its_new_slice`, `refusal_evidence_negative_offset` |
| `evidence` over a dropped segment, on the reviewed list: deleted | 7 | `evidence_reviewed_deleted` |
| `evidence` over a dropped segment, not on the reviewed list (refusal) | 0 | `refusal_evidence_over_a_dropped_segment` |
| `insight_support` deleted | 7 | `insight_support_deleted` |
| `insights` deleted: ad-derived 4, mis-grounded talk insight 1 | 5 | `insights_deleted` |
| `insights` kept with other support | 0 | `insights_kept_with_other_support` |
| `insight_attribution` / `insight_mentions` deleted | 4 / 51 | `insight_attribution_deleted`, `insight_mentions_deleted` |
| `cluster_members` deleted | 6 | `cluster_members_deleted` |
| `clusters` whose `member_count` is lowered | 6 | `clusters_member_count_lowered` |
| `canonical_insight_members` / `canonical_insights` deleted | 0 / 0 | `canonical_*_deleted` |
| insight not reviewed but deleted, reviewed but not deleted, reviewed evidence not found | 0 / 0 / 0 | `refusal_insight_deleted_not_reviewed`, `refusal_insight_reviewed_not_deleted`, `refusal_reviewed_evidence_not_found` |
| `search_chunks` in the 263 | 9,918 | `chunks_in_the_items` |
| `search_chunks` spanning a cut (re-bounded 539, wholly cut 2) | 541 | `chunks_spanning_a_cut` |
| `search_chunks` re-bounded whose old range kept segments on both sides of a cut | 307 | `chunks_rebounded_kept_on_both_sides_of_a_cut` |
| `search_chunks` re-bounded whose `speakers` change | 5 | `chunks_rebounded_speakers_change` |
| `search_chunks` moved only (seq or offset), not spanning a cut | 6,640 | `chunks_moved` |
| `search_chunks` moved holding a segment whose prefix changed | 5 | `chunks_moved_with_new_text` |
| `search_chunks` starting in a removed prefix, ending in one | 0 / 0 | `chunks_start_in_removed_prefix`, `refusal_chunk_ends_in_removed_prefix` |
| `search_chunks` written (539 + 6,640 updated, 2 deleted) | 7,181 | `rows_changed_search_chunks` |
| `podcast_ad_maps` rewritten (inserted 0, already equal to the hook's 0) | 263 | `admaps_rewritten` |
| `item_sidecars` `context` / `bridge` rewritten | 49 / 59 | `sidecar_context_rewritten`, `sidecar_bridge_rewritten` |
| `item_sidecars` of those kinds in the 263 | 263 / 263 | `sidecar_*_rows_in_the_items` |
| `item_nodes` / `item_entities` deleted | 76 / 76 | `item_nodes_rows`, `item_entities_rows` |
| `content_items.updated_at` stamped | 263 | `content_items_stamped` |
| every other refusal (label missing, sha not the list's, hook drops not the list's, pair with no row, no segment left, cluster count off or emptied, canonical representative) | 0 | `refusal_*` |
| **`rows_changed_by_table` total**: segments 343,787 (2,796 deleted + 170,488 deleted and 170,488 inserted + 15 updated), evidence 17,837 (17,830 moved + 7 deleted), search_chunks 7,181, documents 263, podcast_ad_maps 263, item_sidecars 108, item_nodes 76, item_entities 76, content_items 263, insights 5, insight_support 7, insight_attribution 4, insight_mentions 51, cluster_members 6, clusters 6 | 369,933 | `rows_changed_total` |

`turns` sidecars are not rewritten (the first list's finding, 0 of 149; not re-read on `rhx`).
The 3 items are among the 96 PR 186 added; without the reviewed rule the apply refused (the earlier
run of this prediction: 7 evidence rows, 3 items, 369,847 rows).

Derived surfaces after the commit, beyond §4's first list: the 5 `embeddings` rows of the deleted
insights stay until the index step after the chain drops them; the projections (`entity_item_counts`,
`entity_type_counts`, `entity_weeks`) and clusters read the deletions at their next build.

**Reached and not reached, for the 263** (counts from `predict_rows.out`):

- Reached: the 263 items' served ad-free documents and what hangs on them, as the table above; and,
  by the reviewed rule, 7 `evidence` rows deleted, 7 `insight_support` deleted, 5 `insights`
  deleted, 4 `insight_attribution` deleted, 51 `insight_mentions` deleted, 6 `cluster_members`
  deleted, and the `member_count` of 6 `clusters` rows lowered (3 clusters, 2 builds).
- Not reached: raw, cleaned and `en` documents; `entities` rows; `canonical_insights` and
  `canonical_insight_members` (0 rows of either name one of the 5 insights, `facts_rows.out`);
  every cluster other than the 6 rows named; every other `evidence`, `insight_support`, `insights`,
  `insight_attribution`, `insight_mentions` and `cluster_members` row; `podcast_word_timings`; the
  5 `embeddings` rows of the deleted insights, which stay until the index step (§10).

**What must not move, for the 263:**

- every document outside the 263, and the raw, cleaned and `en` variants of the 263;
- every segment and chunk outside the 263 ad-free documents;
- every kept segment's `voice_id`, `speaker_label`, `speaker_id`, `start_ms`, `end_ms` and
  `source_segment_id`;
- every `evidence` row except the 7 on the reviewed list: its `text`, `speaker_id` and `item_id`,
  and its `insight_support` rows;
- every insight except the 5 on the reviewed list: its text, `grounded`, `visible`, support,
  attribution, mentions and cluster membership;
- `entities`, `person_roles`, `canonical_insights`, `canonical_insight_members`, every `clusters`
  row but the 6 (and in those only `member_count`), every `cluster_members` row but the 6, and
  every `item_nodes` and `item_entities` row other than the 76 pairs;
- the 5 `embeddings` rows of the deleted insights;
- every `item_sidecars` row of another kind, the `turns` rows, and the `context` and `bridge` rows
  not rewritten;
- `content_items` other than `updated_at`.

**Step-8 spot checks for the 263**, each of which can fail (SQL on the clone after the apply):

1. `evidence` 98271, 98272, 98273, 98274, 98275, 86302 and 46768 are absent, and no
   `insight_support` row names them.
2. `insights` 50115, 50116, 50117, 44153 and 23767 are absent, with no `insight_attribution`,
   `insight_mentions` or `cluster_members` row left for them.
3. `clusters` 22140, 26678 and 4846 have `member_count` 1, 1 and 2 in build 22 and in build 23, and
   each equals its `cluster_members` rows (the §10 and 0066 rule), on all 20,834 clusters.
4. A run on a clone with one more evidence row over a dropped segment that is not on the reviewed
   list (a seeded one) refuses, and the clone is unchanged (every digest equal).
5. A run on a clone whose reviewed list names an evidence row that is not over a dropped segment
   refuses with nothing written; so does one where a kept insight holds a support row on a deleted
   evidence row.
6. The 7 evidence rows' receipts, and the 5 insights' dependents, are in `migration_receipts`, and
   the undo restores them byte-equal.

**Which text the pipeline grounds GI on** (database asked for this check; the Public coordinator
read it in the extension at 17beabf9, not by me; asked for here so a new episode cannot ground an
insight in an ad the new detector cuts):

- The extension's insight stage (Common `stages/insight_stage/episode.py`, `gi_processing_body`; a
  path, not an import, ADR-170) supplies the GI block's text, segments and transcript reference
  (lines 113 to 117 of that file), and the GI build is handed that text (lines 198 to 206).
- `gi_processing_body` (lines 25 to 63) loads the processing transcript and returns it when an
  ad-free base is stored (or the transcript has no text). Otherwise it asks the save-time producer
  for the ad-free base (`stage_hooks.adfree_base`, when the transcript has segments), or else cuts
  with the deployed detector from the plain text (`excise_ads(text, segments=None)`) and saves
  that, with no segments, as the ad-free base when it removed any characters; then it reloads. So a
  new episode is grounded on the ad-free text its own detector made, and an insight cannot be
  grounded in an ad that detector cuts.
- Residue, three cases. An ad-free base already on disk from an older detector is used as it
  stands: 0082 closes that on rows for the stored items, and a re-run of an old item from files
  would ground on its stale file. A profile without ad cleaning cuts nothing, and the transcript
  is grounded as stored. The `excise_ads(segments=None)` fallback cuts the plain text and saves an
  ad-free base with an empty segment list, which is not the whole-segment cut the rows hold.
- This is the cause of the 7 evidence rows above: they were grounded on ad-free text cut by the
  older detector, and PR 186's cut now removes the text they sit in. That cause is inferred from
  the check above, not shown on those three items.

**The module's change, drafted here (the change gate refuses the edit until a step-5 acceptance is
dated; nothing below is in `src/`).**

1. Constants (the shipped list is the 263 with its `reviewed` block, put there by
   `add_reviewed.py`; `LIST_SHA256` is that file's sha256):

   ```python
   LIST_SHA256 = "f5df42bd2fb488bc41b0589c754ec3d299d5175c8c54b9ec0085d7bd7c4d44c8"
   EXPECTED_ITEMS = 263
   EXPECTED_RECEIPTS: Dict[str, int] = {
       "segments": 343787, "evidence": 17837, "search_chunks": 7181, "documents": 263,
       "podcast_ad_maps": 263, "item_sidecars": 108, "item_nodes": 76, "item_entities": 76,
       "content_items": 263, "insights": 5, "insight_support": 7, "insight_attribution": 4,
       "insight_mentions": 51, "cluster_members": 6, "clusters": 6,
   }  # sum 369,933
   ```

   The test `test_the_shipped_constants_are_the_shipped_list` follows: 263 items, 76 pairs,
   `item_nodes == item_entities == 76`, the `reviewed` block holds 7 evidence rows and 5 insights
   (4 ad-derived, 1 mis-grounded talk insight), `EXPECTED_RECEIPTS["cluster_members"] == 6`, and
   the sum is 369,933.

2. The shared body rule, one function used by `_ItemCut._dropped` and by the list builder (which
   imports it; its own copy goes):

   ```python
   _INLINE_LABEL = re.compile(r"^ ([^\n:]{1,80}): ")

   def comparable_bodies(texts, speaker_labels):
       _, bodies = _labels_and_bodies(texts)
       out = []
       for text_, body, own in zip(texts, bodies, speaker_labels):
           inline = _INLINE_LABEL.match(text_)
           out.append(text_[inline.end():] if inline and own and inline.group(1) == own else body)
       return out

   def dropped_seqs(raw_rows, kept_raw, adfree):
       raw_bodies = comparable_bodies([r.text for r in raw_rows], [r.speaker_label for r in raw_rows])
       keep = set(kept_raw)
       keys = {(r.start_ms, r.end_ms, raw_bodies[n].strip())
               for n, r in enumerate(raw_rows) if r.seq in keep}
       bodies = comparable_bodies([s.text for s in adfree], [s.speaker_label for s in adfree])
       return [s.seq for s, b in zip(adfree, bodies) if (s.start_ms, s.end_ms, b.strip()) not in keys]
   ```

   `_ItemCut._dropped` becomes `dropped_seqs(self.raw_rows, kept_raw, [SimpleNamespace(**s) for s
   in self.segs])`. The two red tests then pass.

3. The reviewed rule. `parse_list` also reads the list's `reviewed` block (`evidence`: item,
   `evidence_id`, `natural_id`; `insights`: `natural_id`); `_ItemCut` gets `reviewed` (this item's
   rows). Two refusals beyond the ones above: a reviewed evidence row that is not over a dropped
   segment refuses (`refusal_reviewed_evidence_not_found` in the prediction), and so does an
   `insight_support` row of a kept insight (one with a support that is not deleted) on deleted
   evidence (`refusal_kept_insight_on_deleted_evidence`); each refuses before the item's first
   write, with nothing written.
   `_plan_evidence` selects `natural_id` too: a row over a dropped segment is planned for
   deletion if `(item, natural_id)` is reviewed (and its `evidence_id` equals the listed one),
   else refuses as now. A new `_plan_reviewed` reads each such evidence row's `insight_support`
   rows, each insight's every support, and keeps the insights whose supports are all planned
   deletions; it refuses if their natural ids are not the listed insights, if one is a
   `canonical_insights` representative or has a `canonical_insight_members` row, or if a cluster's
   `member_count` is not its `cluster_members` rows or would fall below 1. It is read and checked
   before the item's first write. `_write_reviewed` runs after the evidence updates and the
   chunks, in this order, each through `ctx.rows`, with `item=self.item` for the tables that have
   no `item_id` (`cluster_members`, `clusters`, `insight_support`; `insight_mentions` and
   `insight_attribution` have one):

   ```python
   for m in cluster_members_of_gone:            # PK member_id
       rows.delete("cluster_members", {"member_id": m}, item=self.item)
   for (b, c), n in lowered.items():             # new member_count = old - n
       rows.update("clusters", {"build_id": b, "cluster_id": c}, {"member_count": old - n}, item=self.item)
   for key in mentions:                          # insight_mentions, insight_attribution: item_id of their own
       rows.delete("insight_mentions", key)
   for key in attributions:
       rows.delete("insight_attribution", key)
   for key in supports:
       rows.delete("insight_support", key, item=self.item)
   for i in gone:
       rows.delete("insights", {"insight_id": i})
   for e in deleted_evidence:
       rows.delete("evidence", {"evidence_id": e})
   ```

   Counts added: `evidence_deleted`, `insight_support`, `insights`, `insight_attribution`,
   `insight_mentions`, `cluster_members`, `clusters`. `verify_rows` already checks every remaining
   evidence row slices to its text; it gains: no `insight_support` row for a missing insight or
   evidence (the foreign keys already forbid it) and each touched cluster's `member_count` equals
   its `cluster_members` rows.
4. §10 gains: the index step after the chain drops the 5 `embeddings` rows of the deleted insights.

Standing after the apply, on a clone (predicted, not measured): a second apply writes 0; the undo
restores the receipts, evidence and insights included, and refuses 0. The measure is the gate's.

## 5. Acceptance

### The 263 (§4 Revision 3)

Dated: 2026-12-19T16:00Z

Read by a fresh agent (sonnet, read-only) that had not seen the work, on §4 Revision 3 dated
15:42Z: `READ VERDICT: ACCEPT WITH CONDITIONS`, no blocker, two majors:

- Revision 3 did not restate reached and must-not-move for the 263, and the first list's
  "no evidence is removed" contradicted the reviewed rule.
- The reviewed block sat in `docs/wip/`, which an installed module cannot read, so `LIST_SHA256`
  was stale by construction.

Three further conditions:

- step-8 spot checks for the reviewed rule;
- the two unspecified refusal paths, and the false item_id sentence;
- the GI-input check's file, function and full residue.

The implementer met them (Revision 3 re-dated 15:52Z). The same reader re-checked each against the
files: conditions 1, 2, 3 and 5 MET, condition 4 MET with one minor, `READ VERDICT: ACCEPT`.
The minor: the list's own `reviewed.rule` string still read "An insight with other support is
kept." with no mention of the two refusals. The coordinator corrected the string before this
acceptance, so the list's sha256 is now `f5df42bd…44c8`, restated in §4 and §6. The rule's
behaviour, the prediction and every integer are unchanged; only the hashed text moved.

Accepted, with these carried to the gate (step 7) and the reviewer (step 8):

- **Fixture tests:** the drafted pin test and the reviewed-rule write path get tests when the
  module is edited.
- **Integers to equal at the gate:** 263 items, 76 pairs, 7 evidence, 5 insights, 6 members, and
  369,933 rows. A miss is a `MISSED:` line, not an edit of §4.
- **Spot checks:** checks 4 and 5 need seeded clones; they are scenario tests, not reads.
- **Not re-read by the reader:** `predict_rows.py`'s kept-insight refusal logic beyond its keys.
  The step-8 reviewer reads it.

### Earlier lists (superseded)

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
  cannot import name 'm0082_adfree_cut_on_rows'`. Green: `19 passed` on the first list (**superseded**: the count becomes 21 with the two body-rule tests, and more with the reviewed-rule tests the module edit brings). They cover the exact rows
  written, a dry run, undo equal to a snapshot of every touched table, a second apply refused,
  every refusal with nothing written (no hook owner, a hook answering None, dropped seqs not the
  listed ones, a wrong ad-free sha, an unknown item, no raw document, evidence over a dropped
  segment, a KG pair with no `item_nodes` row), and `VerifyFailed` on wrong constants or a wrong
  body sha.
- **Tests for the 263's code** (the module, its list and the tests, as committed after the
  reviewed rule and the `verify_rows` fix), run in the foreground against the dev test database:
  `env -u NODE_OPTIONS PODCAST_TEST_DATABASE_URL=postgresql://podcast:podcast@127.0.0.1:32825/postgres
  TMPDIR=<scratch> PYTHONPATH=src:. python -m pytest -q -o addopts="" -p no:cacheprovider -n0
  tests/integration/upgrade/test_m0082_adfree_cut_on_rows.py
  tests/integration/upgrade/test_m0082_list_from_rows.py` gives `42 passed, 1 skipped, 1
  warning in 9.87s` (the skip is the builder's in-memory test, which needs `M0082_COMMON`). They
  include the reviewed rule's write path and order, its undo, its refusals (unlisted evidence
  over a dropped segment, reviewed evidence not over one, a kept insight's support on deleted
  evidence, an unreviewed insight that loses all support, a reviewed block naming an unlisted
  item, a duplicate reviewed evidence row, a reviewed insight with no reviewed evidence, a
  canonical representative or member, a cluster count off or one that would empty), and a
  failing `verify_rows` for each of its two new checks. The refusal for an insight of another
  item (`m:680`) has no test.
- **Code:** `src/podcast_scraper/upgrade/migrations/m0082_adfree_cut_on_rows.py` and the list
  `src/podcast_scraper/upgrade/lists/0082_adfree_cut_on_rows.json` (ids, shas and seqs only;
  sha256 3f5c022f…8632 for the first list, **superseded**: the shipped list is the 263 with its
  reviewed block, sha256 `f5df42bd…44c8` (§4 Revision 3), the constant `LIST_SHA256` when restated). Not registered: batch 3's migrations register
  in one PR at the end, as 0081's record says.
- **Rules the build added to §4, each tested or counted:**
  - a chunk that began inside a turn prefix the cut removed starts at its segment's start, counted
    as `chunks_start_in_removed_prefix`; one that would end inside one refuses the run;
  - evidence whose shifted in-segment offset would go negative refuses the run;
  - a kept segment with no turn label refuses the run;
  - every refusal of an item is checked before that item's first write; a refusal rolls the whole
    run back.
- **Revision 2, the list builder:** `scripts/measure/m0082/list_from_rows.py` (not committed),
  tests `tests/integration/upgrade/test_m0082_list_from_rows.py` (`5 passed` when written, **superseded**: 6 with the body-rule test). It reads rows only
  (`default_transaction_read_only = on`, checked), hands each served podcast episode's raw rows to
  the `adfree_cut_from_rows` hook (the call the apply makes), drops the ad-free segments no kept raw
  segment has (the apply's own `_dropped` rule), and writes the list in the shipped file's format
  (a round trip of today's list is byte-equal). The KG pairs are 0030's `_surgery` rule read on
  `item_nodes`: a person, org or object that is not a host or guest, named in the dropped text and
  not in the kept text. The cut is not re-implemented. Run with `--common` naming a checkout that
  carries build 8 and the owner; the test's was `fix/ad-read-body-cut` e938c1f8 plus the owner
  commit 3c25ce42, both uncommitted in a scratch worktree (the rehearsal branch's Common imports
  `transcript_writes`, which this public tree does not have, so it could not run here). On a 3-item
  fixture (a read with an address, a read without, no ad) the hook gives in memory
  `with-address: [80, 81, 82]` and nothing for the other two, and the script lists exactly that, with
  the one KG pair (`org:ig`).
- **The list was then built on `rhx`** (Revision 3, §1): the builder ran with Common 17beabf9 (PR
  186 and the seq-keyed owner) and printed `listed 263`. The list shipped is that output. The
  migration's constants and the gate for the 263 follow §4 Revision 3; the gate and a fresh
  reviewer are the coordinator's steps. The builder's tests are 6 with the body-rule test (5 when written).
- The build was written by a sonnet implementer from a written spec and reviewed here; the review
  replaced its silent clamping of chunk offsets with the counted rule above.

## 7. Measure

**This section is the first list's (150 items, `c_m0082`), superseded by the redo on `rhx` with
the 263 (§1 Revision 3, §4 Revision 3). Its numbers are not the shipped list's. The coordinator's
gate for the 263 is added after it.**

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

### The 263: the gate on `rhx` (§4 Revision 3)

Run 2026-12-19 on `rhx`'s `closelistening` as the migrator, through `rhxgate.py` (the URL is read
inside the process, never in argv), with `gate_0082_rhx.py` beside this record: it calls the
`rows.gate_report` that `corpus_change_gate.py` calls (the migration is not registered until batch
3's registration PR, so that script cannot name it). The apply runs in a transaction that is
rolled back. Code: public `feat/m0082-adfree-cut-on-rows` rebased onto `5ff87d482` (the rebase
brought in `workflow/transcript_writes.py`, which Common `17beabf9` imports; the first try, on
the old base, died at that import before any row was read), Common `17beabf9`
(`extensions: ['mcp', 'intelligence', 'stages']`, `provides_hook: True`). The report is
`0082_adfree_cut_on_rows.gate.json` (code digest `ada8faa3…4b51`, `plan_sha256` `b850dc3f…a41b`,
list sha256 `f5df42bd…44c8`); it replaces the first list's report, which is in git history. It
holds no transcript text.

| Number | Predicted (§4 Revision 3) | Gate |
| --- | --- | --- |
| class; verify | full; ok | full; ok ("263 document(s) hold their segments' text, evidence and chunks inside") |
| items cut | 263 | 263 (`documents_corrected`, `admaps`) |
| refusals | 0 | 0 (the apply ran to the end) |
| `segments` | 343,787 (2,796 deleted; 170,488 re-inserted; 15 updated) | 343,787 (2,796 / 170,488 / 15) |
| `evidence` | 17,837 (17,830 moved, 7 deleted) | 17,837 (17,830 / 7) |
| `search_chunks` | 7,181 (539 re-bounded, 6,640 moved, 2 deleted) | 7,181 (539 / 6,640 / 2) |
| `documents`, `podcast_ad_maps`, `content_items` | 263 each | 263 each |
| `item_nodes` / `item_entities` | 76 / 76 | 76 / 76 |
| `item_sidecars` (context 49, bridge 59) | 108 | 108 (49 / 59) |
| `insights`, `insight_support` | 5, 7 | 5, 7 |
| `insight_attribution`, `insight_mentions` | 4, 51 | 4, 51 |
| `cluster_members`; `clusters` lowered | 6; 6 | 6; 6 |
| `rows_changed_by_table` total | 369,933 | 369,933 |
| chunks starting in a removed prefix | 0 | 0 |

Every integer equals §4 Revision 3's; no `MISSED:` line.

**Rolled back, proved from `rhx` with the read-only role after the gate:** `corpus_revision` 2236
before and after; `corpus_migrations` has 0 rows for `0082` and its last row is still
`0081_bridge_ids_on_their_rows` `applied`; `migration_runs` 37 rows, last `run_id` 71 before and
after; `migration_receipts` 1,253,786 before and after; no `migrator` session left open.
Migrator sessions open before the first try: 1 (`application_name` `rhx_clone_twin`, not mine);
before the run reported: 0.

**Not measured by the gate:** the undo and the re-apply (a gate does not write), the after-state
digests of other items (§7's first list did them on a clone), `verify_rows` run against a
failure on `rhx`'s data (the fixture tests make each new check fail), and the 5 `embeddings`
rows (§10).

**A defect `verify_rows` had, found by its test.** The deleted-row check read the receipts of
deleted rows with SQL `after IS NULL`. The column is JSONB and `_write_receipt` writes `None` as
a JSON null, which `IS NULL` never matches, so the check saw no deleted rows and could not fail.
It now reads `after` in Python (`after is None`), and each deleted insight or evidence row put
back is a `VerifyFailed` in the tests. The same defect is in
`docs/wip/item20-census-0058-0061/census_0061_detail.sql:25` (`r.after is null`), which would
read every row as "natural_id changed": a local follow-up for the coordinator, outside 0082.

## 8. Verdict

**This section is the first list's (150 items), superseded by the redo with the 263 (§1 Revision
3). A fresh reviewer's verdict on the 263 is added after it by the coordinator.**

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

### The 263: the step-8 review (§4 Revision 3)

Fresh reviewer (sonnet, read-only; ran no tests and opened no database), 2026-12-19, worktree at
`789fcda01`, diff `5ff87d482...HEAD`: **GO WITH CONDITIONS**, no blocker. It found the code
equal to the accepted §4 Revision 3 draft (the body rule, the reviewed rule, the delete order,
the `member_count` rule), the constants right (list sha256, 263 items, 76 pairs, 2,796 seqs,
`EXPECTED_RECEIPTS` summing to 369,933 and equal to the gate's `rows_changed_by_table` for all 15
tables), the gate sound with limits (no regime, so `_check_plan` is skipped; no lease; no
table-level digest in the rollback proof), `verify_rows`' fix correct, and the secrets scan over
the range PASS. Its findings:

- **MAJOR 1:** no run of the tests was recorded for the final code. Answered in §6 (`42 passed,
  1 skipped`).
- **MAJOR 2:** undo, re-apply and "must not move" are unmeasured for the 263. Open: they are the
  rehearsal apply's (condition 2).
- **MINOR 3:** refusals with no test. Answered for `m:326`, `m:652`, `m:701`, `m:722` and the
  duplicate evidence row (`m:123`); `m:680` (an insight of another item) is still untested, as
  are the first list's (`m:548`, `m:203`, `m:217`, `m:626`, `m:636`, `m:805`, `m:818`, and
  `parse_list`'s duplicates `m:94`, `m:104`); each is 0 on `rhx` by the predictor and the gate.
- **MINOR 4:** the module adds refusals beyond the draft (`m:325-326`, `m:651-652`,
  `m:679-682`, the evidence_id mismatch, and `verify_rows`' deleted-row check) with no predicted
  integer; each fires 0 times on `rhx` (the gate ran all 263 items to the end).
- **MINOR 5 and 6:** the `after IS NULL` defect, now in §7, and `census_0061_detail.sql:25`.
- **MINOR 7:** two "measured" claims are not reproducible (the predictor's equality with the
  apply on two fixtures was a throwaway test; two builder outputs were transcribed), both
  disclosed in §4 and §3.
- **MINOR 8:** `nli_scores` (keyed by insight natural id, no foreign key) was not searched; its
  check is S12. `insights.rank` and `cluster_members.position` keep gaps; whether a reader
  assumes contiguity was not checked.
- **MINOR 9 and 10:** the builder's in-memory test skips without `M0082_COMMON` (never in CI), a
  test compares a function with itself, `insights_kept_with_other_support` is a vestigial
  counter, and the list's `reviewed.rule` reads "refuses.Evidence" with no space (hashed into
  `LIST_SHA256`): kept: cosmetic, hashed; changing it would invalidate the gate.

Conditions, and where each stands:

1. **Tests against a dev engine, the command and `N passed` in §6.** Done (§6).
2. **At the `rhx` rehearsal apply:** before and after digests of the touched tables for the
   items outside the 263, the undo (369,933 restored, 0 refused, digests equal) and the re-apply;
   first confirm no other `migrator` session is open. Open.
3. **S1 to S12 after the apply, outputs pasted; any mismatch is NO-GO.** The queries and their
   expected values are in
   [step10_checks.sql](0082_adfree_cut_on_rows/step10_checks.sql); S14's twin runs S1 to S3
   before the apply. S13 (a seeded clone) and S15 (a writable clone's undo) are not SQL. Open
   until the apply.
4. **One line on the `after IS NULL` fix, and `census_0061_detail.sql:25` a local task.** Done
   (§7).
5. **Before prod (§10):** diff the list's `reviewed` block against prod's rows: 7 evidence, 5
   insights, 6 `cluster_members`, 6 `clusters`, `chunks_start_in_removed_prefix` 0; any other
   count is NO-GO. Open.

**The verdict line** (added 2026-12-19 for the outcome builder, which reads the last `Verdict:`
line; it restates the step-8 reviewer's GO WITH CONDITIONS above, it is not a new read):

Verdict: GO WITH CONDITIONS

- **C1** Tests against a dev engine, in §6 (met: 42 passed).
- **C2** At the `rhx` apply: before and after digests outside the 263, the undo (369,933
  restored, 0 refused, digests equal) and the re-apply (§10).
- **C3** S1 to S12 after the apply, outputs pasted; any mismatch is NO-GO (§10).
- **C4** The `after IS NULL` line and `census_0061_detail.sql:25` (met: §7).
- **C5** Before prod: the list's `reviewed` block against prod's rows (§10).

The spot checks, with expected results: S1 evidence and its supports gone (0, 0); S2 the 5
insights and their supports, attributions, mentions and seats gone (all 0); S3 the six cluster
rows 2/2, 1/1, 1/1 in builds 22 and 23, and 20,834 clusters with 0 whose count is not their
members; S4 receipts by kind (deletes 173,284 segments, 7 evidence, 5 insights, ...; inserts
170,488 segments; `after IS NULL` 0 everywhere); S5 the deleted keys; S6 263 documents bumped,
sha-equal and dense; S7 226,600 segments and 9,916 chunks; S8 every evidence row slices to its
text; S9 no receipt outside the 263; S10 `applied`, revision 2237; S11 the builder lists 0 and a
second apply is refused; S12 5 embeddings stay, the `nli_scores` count recorded; S14 the twin
before the apply (7|7, 5 insights with 7 supports, clusters 2, 2, 3).

**Outcome (2026-12-20, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0081 applied), through Common's gate wrapper (`rehearsal/batch-3-common` 1e88f985,
clean) from the lock at 7c80564f3 (clean tree, the stamped `code.sha`), 00:09:09Z, rolled back:
class `full`, `rows_changed` 369,933, `plan_sha256` `b850dc3f…` and verify, every key equal to
§7's report (list sha256 `f5df42bd…`) but the code, digest, time, clone and snapshot;
`code_digest` `ac154a04…`. `upgrade/outcomes/0082_adfree_cut_on_rows.json`, outcome
bf1aa7203b51153bf2097707f9368bc0276a5cd375156b4d7d6e7f71b0626b73. It replaces outcome f9d237aa,
which this step never named.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 67460dd48, Common at ae99a0005 (clean trees), 2026-12-20T16:16:58Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 369933, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0082_adfree_cut_on_rows.json`, outcome 9833faefb6f18b03a254dac326217a80cc577a03148898f65ece2a14dddf568c. It replaces outcome bf1aa720.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 19f37bd4b, Common at 5f85c1a52 (clean trees), 2026-12-21T10:18:52Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 369933, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0082_adfree_cut_on_rows.json`, outcome 1d319920296276944a11b534c6bccaa5e878f910412a9a293f766687210eaff3. It replaces outcome 9833faef.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at a772e2d28, Common at b0137f77a (clean trees), 2026-12-21T15:55:55Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 369933, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0082_adfree_cut_on_rows.json`, outcome d98bb9260147a70bc65ae42394367b8d9795748177f86afd66a2b83546bd6c7f. It replaces outcome 1d319920.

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
- **The index step after the chain drops the 5 `embeddings` rows** of the insights 0082 deletes
  (kind `insight`; the table is insert-only for a migration). Until it runs they stay, unreferenced.
  The prod run diffs the list's `reviewed` block against its own rows: 7 evidence, 5 insights, 6
  `cluster_members`, 6 `clusters`; any other count is NO-GO.

### The rehearsal on `rhx` (batch 3's lock rehearsal, 2026-12-19; rhx is not prod)

Code: `rehearsal/batch-3-lock` at `3dc2461c9` (0082 registered alone: 0068 revision 5 and a
revision in 0070, 0071, 0072, 0073 and 0075), the image `rhx-lock-common:3dc2461-f19e468`
(Public `3dc2461c9`, Common `f19e468f`), run through `rhxrun.py` as the `corpus-cutover` service
(`upgrade run --database --yes`, first pending, the outcome hook on). The outcome is the shipped
`0082_adfree_cut_on_rows.json`, built from the gate on `rhx_clone_twin` (369,933 rows changed, class
full; that clone's ledger ended on `0081 applied` and its `corpus_revision` was 2236, rhx's).
Later lock commits are run-sheet text only, outside the code closure.

Outcome sha256: `f9d237aacdfa6fedfbcafd63a9ef0179532face54d1e1981bed66f2a75fe0004`

| Step | Ledger run | Result |
| --- | --- | --- |
| dry run | 75 | ok, 369,933 receipts, 263 items; four failed lease beats (below) |
| apply | 76 | ok, 369,933 receipts, 263 items; `corpus_revision` 2236 to 2237 |
| undo | 77 | ok, receipts 369,933, restored 369,933, kept 0; status `undone`, revision 2238 |
| apply again | 78 | ok, 369,933 receipts, 263 items; revision 2239 |

- **Before the apply (S14):** S1 `7|7`; S2 `5|7|4|51|6`; S3 the six cluster rows 3/3, 2/2, 2/2 in
  builds 22 and 23; all 20,834 clusters have `member_count` equal to their members. Digests of every
  table 0082 touches, per table inside and outside the 263 items (`digests_0082.py`,
  `rhx_rehearsal/digests_before.json`), taken read-only as `corpus_ro` in batches of 25 items.
- **After the apply (run 76), S1 to S12:**
  - S1 `0|0`. S2 `0|0|0|0|0`. S3 clusters 22140 and 26678 `1/1`, 4846 `2/2` in both builds;
    20,834 clusters, 0 with a count other than their members.
  - S4 receipts by table equal the 15 expected, deletes: segments 173,284, evidence 7, insights 5,
    insight_support 7, insight_attribution 4, insight_mentions 51, cluster_members 6, item_nodes 76,
    item_entities 76, search_chunks 2; inserts: segments 170,488; `after IS NULL` 0 in every table.
  - S5 deleted evidence `{46768,86302,98271,98272,98273,98274,98275}`, insights
    `{23767,44153,50115,50116,50117}`.
  - S6 263 documents, 263 bumped to `corrected`, 263 sha equal to the joined segments, 263 dense.
  - S7 226,600 segments and 9,916 chunks.
  - S8 (the one-query form passed the read-only role's statement timeout, so per document in
    `after_checks_0082.py`): 24,633 evidence rows, 0 not slicing to their text, 0 out of range; 9,916
    chunks, 0 out of range; 0 documents with seqs not contiguous or a body sha not the joined text.
  - S9 0 receipts outside the 263's documents; 0 other documents updated since the run began.
  - S10 status `applied`, `corpus_revision` 2237.
  - S11 the builder (`list_from_rows.py`, read-only) lists 0: `served 3958, unchanged 3958`.
  - S12 5 `embeddings` rows stay; `nli_scores` rows for the 5 insights: 0.
- **Digests after the apply:** every table's rows outside the 263 equal before, for 15 of the 16 tables
  digested by item. The first `cluster_members` outside digest was wrong: its predicate
  `NOT (insight_id = ANY(...))` drops the rows whose `insight_id` is null (20,232 theme and
  storyline members), so before and after were not comparable. The script is fixed
  (`coalesce`); the before-state of that one digest is shown through the undo instead (below).
- **Undo (run 77):** 369,933 restored, 0 kept, no refusal. Every digest, inside and outside the 263,
  equal to before for the other 15 tables; `cluster_members` inside the reviewed insights equals before
  (`01660db2…`, 6 rows) and its fixed outside digest equals the one after the apply (49,354 rows).
  S1 and S2's counts are back at `7|7` and `5|6`.
- **Apply again (run 78):** the same receipts by table, S1 to S12 as above, `after_checks` equal to
  the first apply's, and every digest equal to the first apply's except `documents`, `item_sidecars`
  and `content_items` inside the 263 (and the revision): the first run's measure showed those
  differ between two applies only in their `updated_at` stamps (`reapply_check.py`); I did not
  repeat that comparison here.
- **Migrator connections, sampled** (`migrator_peak.py`, as `corpus_ro`, every 0.2 s; the lines are
  in `rhx_rehearsal/migrator_peak.log`): apply PEAK 2 (`corpus-cutover`, `corpus-cutover`: the
  chain's connection and a heartbeat's), undo PEAK 2 (the same pair), apply again PEAK 2 (the same
  pair). The apply also showed `public-rhxpsql` as a second session once (another session's
  default-role query, not the chain's). No run showed 3. The sampler is a lower bound: a connection
  open for milliseconds can fall between samples. The dry run (run 75) ran without a sampler, and
  its four tracebacks were a heartbeat refused because another session (`public-rhxcli-m0084`) held
  the second slot; the apply and the re-apply logged no failed beat.
- **Not run:** a second apply of 0082 itself is refused only in the fixture test (`upgrade run`
  takes the next pending migration, and none is registered after 0082 here); the full `upgrade
  verify`; the prod diff of the `reviewed` block against prod's rows (above, C5).

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 11:11:34Z to 11:29:02Z, release b87eef2, migration run 59 ok, verify ok, 369933 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 10:50:50Z (the accept file; the standing go for 0080 to 0084 at 09:54:40Z)
Outcome sha256: d98bb9260147a70bc65ae42394367b8d9795748177f86afd66a2b83546bd6c7f
Accept sha256: a7e2c171c9ca9904a839bd6537cdf1775ea8276b60640f3ba2e28b48a5f25b9e
Module sha256: b4dac850de6c5fe50738b5851e597c063afbd580103554d1dbb6be0b40ab461b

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

Accepted plan diff: 1 entry, item 1860, the reviewed item's clusters rebuilt by the nightlies after the dump (builds 30/31); all 502 other rows hash-equal to the rehearsal; C5 equal to the record.

## 12. Retrospective

_TODO_

## Not covered

Revision 3 (the 263 on `rhx`), not covered:

- **The reviewed rule has no measure yet.** The module and its tests are written (fixtures, not
  prod): the write path, its order, the undo and four refusals are tested on a fixture with
  reviewed rows. The gate on a clone of `rhx` has not run, and `verify_rows`' new checks (the
  clusters' counts, the deleted rows absent) were exercised on the fixture only.
- **The reviewed rule rests on a read by the Public coordinator**: all 7 quotes were read by him,
  not by me; I read the 5 insights' texts and quote 46768. Insight 23767 is
  deleted as a mis-grounded talk insight, a judgment of database's, not mine. `cluster_members`
  rows are deleted by the migration (6) and the clusters' counts lowered; whether any reader
  holds a cluster's members elsewhere (a cached view) was not checked. Other tables that carry an
  insight's natural id without a foreign key were not searched beyond `information_schema` for
  `insight_id`.
- **`fp_classify.py` finds one form of false drop.** It marks a listed seq false when a kept raw
  segment at the same `(start_ms, end_ms)` has the same body, with or without an inline label. A
  false drop of another form (different times, or a body that differs for another reason) counts
  as real; the 2,796 "real" seqs were not read.
- **Why the 17 newer prod episodes lack the cut.** Which pipeline version wrote their ad-free
  documents, and when, was not read on `rhx`; only that the old code's cut drops 311 segments the
  stored text still holds.
- **PR 186's 96 added items and 38 widened items were not read.** Their cuts rest on the ad-rule
  record's hand read of 106 added spans in nine populations (rehearsal-final files), not on a read
  of these items' rows. 35 of the 150 gain 123 seqs from it; those were not read.
- **Database's "20 of the 168 widened" against the script's 38.** Not reconciled: the script's
  count is the one used. What the 20 counted was not asked.
- **The cut-quality census and the detector-gap table (§2) are the first list's**, measured on
  `c_rc_walk`'s files for the 150. They were not re-run on `rhx` or for the 263.
- **The 76 `kg_removed` pairs** are the builder's rule (0030's `_surgery`, read on `item_nodes`);
  the first list's 39 were compared with 0030's file plan (39 of 39), the other 37 were not
  compared with anything.
- **Items 282 and 2113** (rows ahead of the files on speaker prefixes in the first list) were not
  looked for in the 263 or re-read with today's cut.
- **`rhx` is prod's 2026-12-18 dump**, restored 2026-12-19T07:24Z. Episodes prod gained since are
  not in the list; the 17 above are the kind it would add. Prod's own per-item plan is diffed in
  §10.
- **The chunk rule is not measured against the indexer.** §5 decides it: keep the id and re-bound.
  How the indexer would chunk the new text was not compared; for the chunks whose text now joins
  across a cut (171 on the first list's 150), a fresh chunking could draw other boundaries.
- **Vector staleness.** The 263 items' chunk vectors are stale between the commit and the next
  incremental index build, as in 0072.
- **Which `metadata.json` counts the file plan rewrote on 27 episodes of the first list.** No row
  column holds a count, so nothing is written; which counts they are was not read.
- **The first list's 33 retexted quotes and 3 GI quotes with no evidence row** (13,247 against
  13,244) were not traced; for the 263 the same two checks were not run.
- **Voices left with no ad-free segment** (51 on the first list's 150) are counted, not read:
  whether each is an ad narrator only, and whether any reader lists a document's voices, are not
  checked, for the 263 or the 150.
- **The detector gap and talk-cut readings** rest on samples (20 and 10 per population, the 40
  largest by size), not on a full read.
- **The builder was run on a 3-item fixture and on `rhx`.** On `rhx` its output was read by counts
  (§3), not item by item. A raw document with no screenplay label on a row, or an ad-free document
  whose segments are not seq 0..n-1, was not exercised on a corpus (the builder and the predictor
  count the refusals).
- **The migration's constants and the new prediction:** see §4 Revision 3 for what is and is not
  restated; a constant written before the gate is read against the gate, not taken from this
  record.

First list (150, `c_rc_walk`) and Revision 2's own caveats, kept as written for those steps: the
chunk rule, vector staleness, the 27 `metadata.json` counts, the 33 retexted quotes, the 3 GI quotes
with no row, the 51 voices, the detector samples (above), and Revision 2's own: its rates were read
from rehearsal-final files and not on `rhx`; its 2 dropped segments per added span and its 5 added
KG pairs were estimates with no measure behind them (the measured list holds 2,796 dropped
segments and 76 pairs, §3).
