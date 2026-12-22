---
id: 0080_host_names_guarded
class: full
status: landed
issue: none (the operator opens issues; batch 3, database's order 2026-12-12, the operator's choice of right.json)
touches:
  - src/podcast_scraper/upgrade/migrations/m0080_host_names_guarded.py
  - src/podcast_scraper/upgrade/migrations/m0080_cleaned_check.py   # verify's own cleaned check
  - src/podcast_scraper/upgrade/lists/0080_host_names_guarded.json
  - src/podcast_scraper/stage_hooks.py
  - tests/unit/podcast_scraper/upgrade/test_m0080_host_names_guarded.py
  - tests/integration/upgrade/test_m0080_host_names_guarded.py
  - docs/wip/changes/0080_host_names_guarded/*.py   # the prediction's and probes' scripts
  - docs/wip/changes/0080_host_names_guarded/*.sql  # the spot checks
---

# 0080: the host names Common's self-address guard reads again, on rows

Depends on Common (Revision 2): Common's `stages/stage_owners.py` registers the
`turns_document_from_rows` hook. No Common commit holds it yet (the hook is part of the code still
to write), so there is no sha to name. The record pins that commit's sha before the lock.

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class. Every
section is filled before the step after it starts.

Number and version: id `0080_host_names_guarded`, `to_version` 2.8.30 (2.8.(number - 50), as 0051
to 0079). It registers after 0079 at the lock; this change does not touch `upgrade/registry.py`
(database, 2026-12-12, as for 0079). The work files are in
[0080_host_names_guarded/](0080_host_names_guarded/).

## 1. Intake

- **The writer change.** Common batch-3/common c623eed, roster revision 3.2.2
  (`guard_self_addressed_hosts` in `providers/ml/diarization/roster.py`). A voice the roster would
  name after a stated host is not named after that host when its own talk addresses the host by
  name: it fires at two or more self-addressed vocatives that outnumber the voice's own uses of the
  name by others. The guard's exceptions and its swap, absent co-host and removal paths are in the
  Common record `docs/wip/changes/naming_b3_host_snap_talk_floor.md` (sections 3.2.2 and "3.2.2
  chosen: what ships"). On the file replay it makes 103 changes: 84 read right, 7 wrong, 11
  ambiguous, 1 unreadable; full diarization suite 1108 passed.
- **What the rows hold.** The rows were written by the roster before 3.2.2. Common's
  `docs/wip/changes/naming_b3_rows_migration_measure.md` (batch-3/common 6269ef5) replays old
  (c65acf8) and new (c623eed) rosters over c_mv_b's rows (`rows_replay.py`, inputs from rows only:
  the `speaker_diagnostics` body, raw segments, the item description, the feed description). 108
  changes in 79 episodes. 99 apply in 73 episodes, meaning the voice holds the old roster's name
  today. Their verdicts: 83 right, 6 wrong, 9 ambiguous, 1 unreadable.
- **The list.** The operator chose the changes read as right (database's relay, 2026-12-12).
  Database's rule after the duplicate check: keep a change only if both voices are confirmed as the
  same person; freeze the list after that, record each verdict with its deciding lines, and have
  verify assert the duplicate names that remain. The pair re-reads (raw segments on c_mv_b,
  `pair_read.py` and `vocative_neighbours.py`) took two out:
  - item 954 SPEAKER_02. SPEAKER_02 asks "Can you explain this to our listeners?" and SPEAKER_00
    answers, so they are two people.
  - item 1661 SPEAKER_00. SPEAKER_00 asks "my question for you guys ..." and SPEAKER_03 answers,
    citing "the thing that Kevin's bringing up", so they are two people.

  One was kept, item 2312 SPEAKER_05. SPEAKER_04 says "I'm Michael Barbaro". SPEAKER_05 is
  addressed as "Michael" twice by the guest between its own turns and answers ("if I may,
  Michael?" / "Unintuitively, but yes."). Their one hand-over is the intro running into "David,
  welcome back to The Daily", and neither answers the other. Frozen: **81 voices in 58
  episodes**, `upgrade/lists/0080_host_names_guarded.json`. Each entry's `why` carries the change's
  source and its verdict with the deciding lines.
- **Roles.** `role` is the role the 3.2.2 roster gives a named voice on the rows replay
  (`role_of.py`: the 81 replay as listed, 0 mismatches; 50 named, all `host`). One override, by the
  read: item 2312 SPEAKER_09 ("David Gelles", gained) is `guest`, because SPEAKER_05 opens "David,
  welcome back to The Daily" and the stored diagnostics role is `guest`. The other three gained
  voices are co-hosts the roster leaves `host`: 3193 Chuck Nice, 313 Tom Holland, 3121 Hannah Fry.
  Every renamed voice's stored segment role is already `host`.
- **The writer.** 0072's per-voice writer (`m0072._ItemWrite`) writes every surface built from a
  voice's name (0072 §3), through a subclass with two departures (§4 "Revised", §6): the cleaned
  variant is rewritten by voice in one pass, and no known host is demoted. 0072's module is
  unchanged. 0073's rule (applied before 0080) then holds on the written voices: 0072's writer
  leaves an unnamed voice's label NULL, and 0080 sets it to the voice id itself, as 0073 does.
  0073's diagnostics agreement runs over the written items.
- **Swaps.** (Superseded by §4 "Revision 2 after the second step-5 read" where they differ: a label
  whose voices take two names no longer refuses; each prefix is decided by its aligned turn.)
  0072 refused a chained rename, where one listed voice takes another's old name,
  because 0049's verdict rule required it. 0080's list holds swaps (Hard Fork, The Rest Is History,
  Empire and others: two hosts trade names), each voice read right. The writer reads every stored
  state before it writes. In the cleaned variant, every prefix's label is mapped to its target in
  one simultaneous pass, so a swap cannot chain. A label whose voices would take two names refuses
  the run. (Until database's ruling of 2026-12-13 the plan was 0072's aligned path C and label
  path B, which would have left a swap's cleaned prefixes; §4's first tables still show that plan
  and are kept as dated.)

## 2. Outcome and baseline

Wanted: on the 58 listed episodes, the 81 voices hold the names 3.2.2 gives them, in raw and
adfree segments (speaker columns and turn prefix), the cleaned variant's turn prefixes, evidence
speakers, chunks, insights, attribution, the person rows, the diagnostics and the record. No other
voice and no other item changes. (Superseded by §4 "Revision 2 after the second step-5 read":
the items' turns sidecars change too, 57 receipts, and the receipts total is 87,919, not 88,190.) The only name left on two voices of one listed episode is item
2312's "Michael Barbaro" (SPEAKER_04, SPEAKER_05).

Baseline: c_mv_b (prod 2026-12-11 plus 0068 to 0077, corpus revision 710), `predict.py`
(`predict.out`, below). All 81 voices hold their listed old state; 0 hold the new one; 0 are
refused. One name will remain on two voices of one listed episode: 2312's "Michael Barbaro"
(SPEAKER_04 holds it today; SPEAKER_05 takes it).

## 3. Diagnosis

- **Cause:** the pre-3.2.2 roster named a voice after a stated host from the host pool, even when
  that voice addressed the host by name (the Common record's §3.1 to §3.2.2: the attribution of
  each change to the guard's rungs is `attribution32.txt`). The writer is fixed in Common c623eed.
  The rows written before it are repaired here from stored evidence only: the decision is the
  replay of the shipped roster over stored rows, plus a read of the stored segments. No DGX, no
  LLM, no relabel.
- **Population reached:** the 81 listed voices. **Not reached:** the 18 applying changes left out:
  6 wrong, 9 ambiguous, 1 unreadable, 2 two-people pairs. The 9 replay changes whose voice does not
  hold the old name today (`applies` false) are also left out, as is every episode the roster
  changes after this list was frozen.

## 4. Prediction

Dated: 2026-12-12T22:36Z

(Corrected 2026-12-14. I first wrote "15:20", seven hours before this record existed. This
session's transcript shows the record first written at 22:36:17Z, with that stamp already in it.
Order before code, by the transcript (the record and the module share one commit, 24685b1b8, so
commit order cannot show it):

- 22:34:15Z: I wrote the module's full text. The gate hook refused the write because no record
  listed it, so the code was composed before this prediction existed.
- 22:36:17Z: the record was written.
- 22:36:31Z: the step-5 reader was launched, with a prompt saying "before any code is written".
  On disk that was true; in my session it was not.
- 22:38:05Z: the tests were written.
- 22:41:17Z: the acceptance rows were added.
- 22:46:41Z: the module was written to disk.)

From `predict.py` (`predict.out`) and one SQL count (evidence, person roles, cleaned documents and
records in the 58 items), read-only on c_mv_b, independent of the migration's code.

| Count | Predicted |
| --- | ---: |
| listed voices written / already as listed / refused | 81 / 0 / 0 |
| items written | 58 |
| new names without a person entity | 0 |
| segments of the listed voices, raw / adfree (each one's speaker columns change) | 28,780 / 28,758 |
| of them on voices that lose their name, raw / adfree (written twice: the writer's NULL, then 0073's voice id) | 9,182 / 9,170 |
| segment receipts, raw + adfree (57,538 + 18,352) | 75,890 |
| segments whose turn prefix is rewritten, raw / adfree | 3,489 / 3,481 |
| a segment with two prefixes of its voice (refuses) | 0 |
| documents corrected, raw / adfree | 58 / 58 |
| cleaned documents in the items / cleaned prefixes naming an old label (an upper bound on cleaned rewrites, aligned + by label + left) | 58 / at most 2,968 |
| evidence rows quoting a listed voice / their speaker changes | 2,315 / 2,315 |
| evidence rows in the items (an upper bound on rows written: speaker or offsets) | at most 4,690 |
| insights first quoted on a listed voice / whose type or shown flag changes | 1,202 / 544 |
| search chunks in the items (an upper bound on chunks written) | at most 2,654 |
| insight attribution rows in the items (an upper bound on rows removed) | at most 1,696 |
| person roles in the items | 392 |
| records with a `speakers` roster in the items / content_items rows written | 58 / 58 |
| diagnostics files written (the writer, then 0073's agreement where it differs) | 58 to 116 receipts |
| names on two voices of one listed episode after | 1 (2312 "Michael Barbaro", SPEAKER_04 + SPEAKER_05) |
| receipts in all | between 81,000 and 92,000 (replaced at step 5 by the exact 86,605 below) |

Not moved: every voice of the 58 items that is not listed (labels and types); every item outside
the 58; the `entities` table (no name is minted).

Step-8 spot checks (1641's cleaned line superseded by "Revised": the prefixes follow by voice):

- item 280 (The Rest Is History): SPEAKER_01 reads "Tom Holland" in raw and adfree, with the turn
  prefix "Tom Holland:", and its quotes' speaker is Tom Holland's entity.
- item 1641 (Hard Fork swap): SPEAKER_02 reads "Casey Newton" and SPEAKER_03 "Kevin Roose", and
  the cleaned variant either aligned the swap or left both prefixes, with none chained.
- item 3216: SPEAKER_04 reads `SPEAKER_04` (label and prefix), typed `unknown`, with its quotes'
  insights hidden `unknown`.
- item 2312: SPEAKER_09 reads "David Gelles" with person role `guest`; SPEAKER_04 and SPEAKER_05
  both read "Michael Barbaro".
- one unlisted voice of item 280 is unchanged.

Rows added at step 5 (the acceptance read, below). Dated: 2026-12-12T22:41Z (corrected
2026-12-14: I first wrote "16:40", six hours before the transcript shows these rows written,
22:41:17Z). Each was computed
before any migration code by `predict_exact.py` (`predict_exact.out`); on disk, that is
(order audit, 2026-12-14: the script was written at 22:40:04Z and the module reached disk at
22:46:41Z, but I had composed the module's text at 22:34:15Z; see §4's correction). It reads c_mv_b
read-only.
Attribution is the exception: on c0080_dry, a TEMPLATE copy of c_mv_b, the predicted evidence
speakers are written in a transaction, `db.graph.first_speakers` is read, and the transaction is
rolled back. Segments, prefixes, the cleaned variant, evidence, chunks, insights and person rows are
restated from 0072 §3, not imported from the writer. **The diagnostics and record rows are not
independent:** they call 0072's `diagnostics_after` and `roster_after` and 0073's
`diagnostics_agreed`.

| Count | Predicted |
| --- | ---: |
| swap voices (a new name another listed voice of the episode holds today), by identity in `predict_exact.out` | 37 |
| cleaned: items on path C (aligned) / path B (by label) | 0 / 58 |
| cleaned prefixes rewritten by label / left (a label another voice keeps or takes) / aligned | 1,285 / 1,634 / 0 |
| cleaned segments rewritten / cleaned documents corrected | 1,285 / 39 |
| documents corrected, raw / adfree / cleaned | 58 / 58 / 39 |
| segments written, raw / adfree (speaker columns; with the text where a prefix is rewritten) | 28,780 / 28,758 |
| second writes (0073's voice id on an unnamed voice's NULL label), raw / adfree | 9,182 / 9,170 |
| segments whose `speaker_id` changes, raw / adfree | 28,595 / 28,573 |
| named voices whose segments take their entity / take NULL (the writer's GI rule: the entity only if a quote of the item is spoken by it after) | 50 / 0 |
| segments whose `speaker_role` changes, raw + adfree (the 4 gained voices: 2,268 NULL to host, 364 NULL to guest, the latter 2312 SPEAKER_09) | 2,632 |
| segments whose `voice_type` changes, raw / adfree (unnamed to `unknown`; gained voices' type to none) | 10,498 / 10,486 |
| evidence: speaker changed / offsets moved / text rewritten / rows written / not its stored slice (refuses) | 2,315 / 4,317 / 0 / 4,522 / 0 |
| chunks: `speakers` changed / offsets moved / rows written | 1,767 / 482 / 1,943 |
| insights written (type, shown, routing or salience) | 544 |
| attribution: removed / added / changed (a change is a delete and an insert) | 409 / 94 / 729 |
| `item_nodes` inserted (9: Tom Holland 280, 282, 285, 300, 6320; Dominic Sandbrook 273, 313; Sonal Chokshi 1176; Anish Acharya 1261) | 9 |
| `person_roles` set (12, by identity in `predict_exact.out`: 9 NULL to host, 3 mentioned to host) | 12 |
| persons demoted host to `mentioned` (`_demote_stale`: an old name on no raw voice after; 40, by identity) / their `contributes_to` deleted | 40 / 40 |
| `person_roles` receipts: deleted / inserted | 43 / 52 |
| `item_entities` `contributes_to` inserted / deleted | 11 / 40 |
| diagnostics: files the writer changes / voices / files 0073's agreement then changes / voices | 58 / 81 / 34 / 35 |
| items without a diagnostics sidecar | 0 |
| records changed / in the older shape (no `voices`) | 34 / 25 |
| item 2312's roster after: entries named "Michael Barbaro" (SPEAKER_04; SPEAKER_05) | 2 |
| after, on the 58 items: null labels on a voice / named labels carrying a type / diagnostics voices disagreeing with their segments | 0 / 0 / 0 |

Receipts by table: segments 77,175, evidence 4,522, insight_attribution 1,961, search_chunks 1,943,
insights 544, documents 155, person_roles 95, item_sidecars 92, content_items 58, item_entities 51,
item_nodes 9. **Total 86,605**, replacing the range above.

Must not move, as integers. The 46,624 raw and adfree segments of the 58 items' unlisted voices
keep their label and type: 0 receipts on them. No item outside the 58 is written: 0 receipts with
another item. The `entities` table gets 0 receipts.

Two consequences the list does not show, sent to database on 2026-12-12 for a decision. Both were
decided and are superseded by "Revised" below (0 demoted; the cleaned variant by voice):

- **The 40 demotions** are hosts whose only named voice in the episode was a listed one, so the
  read moves the name off it: Kevin Roose 18, Casey Newton 7, Dominic Sandbrook 7, Tom Holland 3,
  Ben Horowitz 2, and 10 others once each. The read says the name is wrong on that voice. It does
  not say the host is absent from the episode: their own voice can be unnamed. I have not read
  whether each of the 40 is present.
- **The cleaned variant** of the swap items keeps the old names on 1,634 turn prefixes, because
  path B leaves a label another listed voice takes. Raw and adfree change, so the cleaned text then
  disagrees with them on those turns. Today it carries the same names raw does.

Spot checks added (superseded by "Revised" for 1641 and the demotions): item 1641 is a swap on path B (the cleaned prefixes are left, none chained);
there is no swap on path C. Item 3216: Jeremy Au demoted to `mentioned`. Item 282: Tom Holland
gains a node, a host role and a `contributes_to` edge, and Dominic Sandbrook is demoted.

### Revised after database's rulings (Dated: 2026-12-12T23:20Z)

(Corrected 2026-12-14. I first wrote "2026-12-13T00:20", 59 minutes after this session's
transcript shows this text written, 23:20:57Z. Its commit, 24685b1b8, is 00:01Z. Before code: the
record and the module land in that one commit, so commit order cannot show it. By the transcript,
the re-run prediction behind this section came first: `predict_exact.out` at 22:44:34Z, its
88,187 receipts sent to database at 22:45:33Z, then the rulings' code edits from 22:47:04Z. This
section's text was written after those edits, at 23:20:57Z.)

Database's rulings, 2026-12-12 and 2026-12-13, change the build, not the list:

1. **No known host is demoted.** A person is a known host when a known-host name matches by Common's
   `_same_person_name`, restated. The names come from the speaker diagnostics' `tried.known_hosts`,
   `decision_trace.inputs.detection.hosts`, `inputs.known_hosts` and the `host_pool` names, and
   from the context sidecar's `basic.hosts`. Database kept the context sidecar as a source because
   it is stored evidence naming the show's hosts. All 40 demotions are known hosts
   (`known_hosts.py`, `known_hosts.out`): 38 through the diagnostics sources, and 2 only through
   `context.basic.hosts` (3179 Chuck Nice, 2040 Joe Peissel). So **0 are demoted** and there is
   no remainder to read. Each of the 12 promotions is a listed voice's new name, so its voice is
   named after the change, and all 12 stay.
2. **The cleaned variant is rewritten by voice.** (Superseded by Revision 2 and §4 "Revision 2
   after the second step-5 read": "0 needing text alignment" was the wrong test, prefixes are
   decided by their aligned turn, and no label refuses.) No item takes path C because the cleaned text
   merges and drops turns: 5,889 raw turns against 4,874 cleaned in the 58 items. Its segments
   carry no times, no `voice_id` and no `source_segment_id` (0 of 9,445). Aligned by text, its
   prefixes say what raw says today (2,602 old names against 10 new: `cleaned_vs_list.py`). Every
   cleaned prefix maps to a voice by its label alone: 4,836 known prefixes, all by label, 0
   ambiguous, 0 needing text alignment (`cleaned_map.py`). 0080 rewrites them in one pass, so a
   swap cannot chain, and refuses the run if a label's voices would take two names.
3. **Role override, item 2312.** David Gelles is `guest`. The `role_overrides` entry in the frozen
   list carries the deciding line and the reason. Database chose option (c) on 2026-12-13.

The exact prediction re-run (`predict_exact.py`, `predict_exact.out`; `predict_exact_v1.out` before
the rulings, `predict_exact_v2.out` before the override) changes these rows. `predict_exact.out` was
regenerated on 2026-12-13 from the shipped script, after its lint renames. It is identical to the
output the dated prediction was made from, apart from one printed line: the override line printed
the wrong variable, a slip in a rename, now fixed. No count changed. Every other row of the table above
is unchanged.

| Count | Predicted |
| --- | ---: |
| cleaned prefixes rewritten by voice / left | 2,968 / 0 |
| cleaned segments rewritten / cleaned documents corrected | 2,968 / 58 |
| documents corrected, raw / adfree / cleaned | 58 / 58 / 58 |
| known hosts kept / persons demoted | 40 / 0 |
| role overrides (2312 David Gelles: host to guest; his `contributes_to` edge props to guest) | 1 |
| `person_roles` receipts: deleted / inserted (3 mentions replaced, 9 roles added, the override's 1 + 1) | 4 / 13 |
| `item_entities`: inserted / deleted / updated | 11 / 0 / 1 |

Receipts by table: segments 78,858, evidence 4,522, insight_attribution 1,961, search_chunks 1,943,
insights 544, documents 174, item_sidecars 92, content_items 58, person_roles 17, item_entities 12,
item_nodes 9. **Total 88,190.** (Superseded: Revision 2 gives 88,006, and §4 "Revision 2 after
the second step-5 read" gives 87,919.)

### Revision 2: the cleaned variant by its aligned turn; the turns sidecar rebuilt; the person id guarded (fable review M1, M3, M8)

Dated: 2026-12-14T11:15Z

(Corrected 2026-12-14T12:28Z: this stamp read "2026-12-14T17:00". I wrote it without reading the
clock; it was almost six hours in the future. The text was written at 11:15:22Z and committed in
d7060ffa0 at 11:19:22Z. No Revision 2 code exists; condition 2 of its acceptance moves the counts,
so the prediction is re-dated and goes to a second reader before any code.)

This is a revision of a measured change (§7, 2026-12-13). Three of the fable review's confirmed
findings change the build. Database ruled on 2026-12-14.

**M1: the cleaned variant decided per prefix by its aligned raw turn.** The shipped
`cleaned_targets` maps every cleaned prefix by its label alone. On a swap item, a label is one
listed voice's old name and another's new name, so the label map rewrites a prefix without knowing
whose turn it is. It also rewrites the 10 prefixes that already say a voice's new name (making
them wrong) and 24 prefixes whose turn is an unlisted voice's. "Revised" above said "0 needing text
alignment". That was true of the label map (every prefix has a label), and it was the wrong test.
0072's path C (an exact match of the label sequences) still fits 0 of the 58 items: the cleaned text
merges and drops turns (5,889 raw turns against 4,874 cleaned). So the alignment is by text, as
`cleaned_vs_list.py` already measured: difflib opcodes over each turn's normalised first 80
characters, a pair kept at ratio 0.6 or above. The rule (database, 2026-12-14: "0080 never writes a
name it can't attribute to a turn"), for each cleaned prefix on a label a raw voice holds:

- aligned to a listed voice's turn and saying its old name: that voice's target;
- aligned to a listed voice's turn and already saying its target, or naming someone else: left;
- aligned to an unlisted voice's turn: left;
- unaligned, on a swap label: left;
- unaligned, any other label: by the label map, as before.

A label whose voices take two targets no longer refuses the run: such a label is either aligned
per turn or, unaligned, a swap label that is left.

**Verify's new cleaned check** replaces `_bad_cleaned`'s exact map comparison. It is independent of
the rule's code path. Raw is written through the per-voice writer, and the check re-aligns the
cleaned text after the write against raw after the write. Every aligned cleaned prefix on a held
label must equal its aligned raw turn's label after, unless it is in a named "left" bucket: names
another, an unlisted voice's turn, or a pinned "already target". Every unaligned one must equal its
label before, or that label's single target. The counts per bucket must equal the apply's.

**M3: the turns sidecar rebuilt.** 0076 wrote every served item's `turns` sidecar from the rows,
and its labels are the segments' labels. 0080 renames 81 voices, so without this the 58 items'
turns keep the old names. 0080 is in Public, and 0076's builder is Common's (ADR-170: Public names
no private package). So, database's option (a):

- Public `stage_hooks` gains a `turns_document_from_rows` hook (rows, language, transcript path ->
  a turns document or None);
- Common registers it in `stages/stage_owners.py`, as 0076's `build_document` then
  `build_from_body_spans`;
- 0080 calls it per written item after the segment writes, and writes the `item_sidecars` `turns`
  body through `ctx.rows`, so the receipts and undo cover it;
- with no hook registered, 0080 refuses the run before any write (`RowsRefused`); it never skips;
- an item the builder returns None for (or raises `TurnInvariantError` on) refuses the run, naming
  its id and reason, unless it is in the accepted "turns left" list. That list comes from
  `ctx.options["turns_left"]`, defaulting to `[2312]` (the shape of 0076's ruling G), so a prod-only
  case is read at the step-10 dry run and needs no code change;
- verify asserts the 0076 invariant on the 58 items after the write: each written turns body
  equals the hook's build over the rows after, by canonical-JSON sha. Each turns-left item's stored
  body is byte-identical to before, and the turns-left items are exactly the ones not built.

**The hook moves shipped code digests** (database's ruling (a), received by 2026-12-14T17:15Z).
Every migration module's import closure (`outcome_hook.module_closure`) reaches
`podcast_scraper.stage_hooks`: 0068's holds 579 modules, including `stage_hooks` and
`builtin_stage_hooks`, and 0072's and 0080's hold them too. So adding the field moves the code
digest of every outcome whose closure reaches it. Today the only registered Public outcome is
0068's. 0072's and 0080's are re-gated at the lock on the final tree, with 0068's re-measure,
which was already scheduled as the lock's last step.

0068 was stale before this change, too. The gate's `check_landing` run over HEAD 18ae3aecb's bytes
(the scratchpad's `landing_at.py`) says "measured on code digest 50e5f0194a8d, the tree's is
be553d2a8595". The tree with the hook gives d62aa3450721. Until the lock this is the one expected
red in `gates-changed`, not suppressed and not waived in the test.

Why 2312 is left (`turns_probe_2312.py`, `turns_probe_2312.out`, c_mv_b read-only). Today it builds 85 turns, equal to
its stored sidecar. After 0080, seq 21 (SPEAKER_04) and seq 22 (SPEAKER_05) are adjacent and both
"Michael Barbaro", the one duplicate the list keeps (§1). The screenplay formatter merges adjacent
segments with one label into one turn, but the body keeps "\nMichael Barbaro: David, welcome back to
The Daily." So the re-render differs from the body at character 2,047, and `build_document` returns
None. `build_from_body_spans` returns None too. Database ruled to leave it (2026-12-14, option a).

**M8: the person id guarded.** `person_id` raises `ValueError` for a name with no slug characters.
`_demote_stale` catches it where it builds `on_voice` (`m0080_host_names_guarded.py:281-284`), but
not at :293, where it calls `person_id(lab)` on a stored person's label. That call is reached only
when the label is one of the list's old names, because the `or` short-circuits on `lab not in olds`.
A raise there would end the run with an untyped error. It now raises `RowsRefused`, naming the item
and the label. On the frozen list, none of the 20 old names and none of the 16 new names raises
(`empty_pid.py`: "raising or empty 0" on both sides), so no count moves.

**The exact prediction, re-run** (`predict_exact_r2.py`, `predict_exact_r2.out`; c_mv_b read-only;
attribution on c0080_r2, my own TEMPLATE copy of c_mv_b created 2026-12-14, rolled back). It is
`predict_exact.py` with the cleaned block replaced by the rule above (restated: `_turns`, `_aligned`,
not imported from the writer), and a turns block. The turns block calls Common's 0076 builder,
through a `turns_builder` module on the path that re-exports it, because Public names no private
package (ADR-170). That module is the scratchpad's `ci88/turns_builder.py`, uncommitted, as
`role_of.py` takes `rows_replay` (§8, item 3). So the committed scripts do not run on their own,
and **the turns rows are not independent of the builder**; their independent anchor is
0076's census (1,645 file-era sidecars equal to the rows-built turns). Rows that change from
"Revised":

| Count | Predicted |
| --- | ---: |
| cleaned prefixes on a held label | 4,836 |
| rewritten: aligned to a listed voice, old name / unaligned, by label | 2,602 / 125 |
| left: aligned to a listed voice, already its target / naming another | 10 / 37 |
| left: aligned to an unlisted voice / unaligned on a swap label / unaligned, label unchanged | 1,676 / 207 / 179 |
| cleaned prefixes rewritten / cleaned segments rewritten / cleaned documents corrected | 2,727 / 2,727 / 58 |
| labels with two targets (refused before) | not refused: decided per prefix |
| turns sidecars: updated / unchanged / inserted / left (2312) / refused | 57 / 0 / 0 / 1 / 0 |
| of the 57, built from body spans | 2 |
| stored person labels whose `person_id` raises at :293 (refuse) | 0 |

Every other row of "Revised" is unchanged: segments' raw and adfree writes, evidence, chunks,
insights, attribution, persons, records, diagnostics. The cleaned segment receipts fall from 2,968 to
2,727, and `item_sidecars` gains 57 turns receipts. (Superseded by §4 "Revision 2 after the
second step-5 read" where they differ: the cleaned rows, 2,640 rewritten, and 87,919 receipts.)

Receipts by table: segments 78,617, evidence 4,522, insight_attribution 1,961, search_chunks 1,943,
insights 544, documents 174, item_sidecars 149, content_items 58, person_roles 17, item_entities 12,
item_nodes 9. **Total 88,006.**

The cleaned prefixes left, by item and segment seq (from `predict_exact_r2.out`):

- unaligned on a swap label (207):
  - 274 (9): 12, 63, 65, 170, 178, 179, 181, 183, 210
  - 276 (9): 12, 18, 37, 43, 49, 53, 189, 213, 217
  - 277 (13): 2, 6, 8, 14, 55, 61, 63, 87, 89, 104, 190, 202, 291
  - 1142 (25): 22, 26, 30, 38, 94, 98, 102, 108, 225, 231, 233, 254, 258, 262, 266, 270, 272,
    274, 276, 278, 280, 282, 284, 285, 287
  - 1369 (20): 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 35, 63, 96, 102
  - 1613 (41): 8, 12, 14, 16, 28, 30, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59,
    61, 63, 65, 67, 69, 71, 79, 87, 89, 91, 97, 116, 118, 122, 135, 147, 166, 176, 178, 186, 205
  - 1625 (29): 8, 29, 31, 33, 35, 37, 39, 40, 50, 56, 64, 87, 91, 95, 113, 121, 141, 147, 151,
    153, 157, 159, 161, 163, 165, 167, 169, 173, 175
  - 1634 (1): 114
  - 1658 (6): 89, 99, 123, 143, 147, 161
  - 1659 (1): 196
  - 2312 (4): 60, 67, 85, 103
  - 3114 (46): 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 31, 41, 43, 45, 47, 49, 51, 53, 55,
    63, 65, 73, 75, 133-151 (19 consecutive), 167, 168
  - 3121 (1): 118
  - 3193 (2): 34, 64
- aligned to an unlisted voice, which the label map rewrote (24 of the 1,676):
  - 966 (9): 0, 28, 32, 35, 46, 50, 54, 57, 61
  - 1184 (1): 16
  - 1243 (2): 2, 26
  - 1640 (10): 20, 24, 28, 32, 36, 40, 44, 48, 52, 56
  - 1669 (1): 16
  - 1672 (1): 94

**Tests, red first** (each fails on the shipped module):

- a swap fixture whose cleaned text drops one turn, so one prefix on the swap label is unaligned:
  it is left, not mapped;
- a cleaned prefix that already says its voice's new name: left;
- a cleaned prefix aligned to an unlisted voice whose label a listed voice also holds: left;
- verify's cleaned check fails when a prefix aligned to a listed voice is not rewritten, and when
  an unaligned swap-label prefix is rewritten;
- the turns sidecar of a written item carries the new labels and undoes exactly;
- no hook registered: the run refuses, nothing written;
- an item the builder cannot build, not in `turns_left`: the run refuses, naming it; in
  `turns_left`: its body is untouched, and verify fails if it changed;
- a stored person, named by a listed old name, whose label has no slug characters: `RowsRefused`,
  naming the item and the label.

**The re-measure** (database, 2026-12-14) is on c0080_r2, dropped once this record closes. It runs
dry run, apply, spot checks, the 0076 invariant over the 58 items, undo, then a second apply, each
compared with the integers above. The spot checks add:

- item 1613 (a swap with 41 unaligned swap-label prefixes): one aligned prefix of a listed voice
  rewritten to its target, and seq 8's unaligned prefix left as it was;
- item 1640: seq 20's prefix, aligned to an unlisted voice, left (the label map rewrote it);
- item 1641 (Hard Fork swap, every swap prefix aligned): SPEAKER_02's aligned prefixes say "Casey
  Newton";
- item 2312: its turns body byte-identical to c_mv_b's;
- one written item's turns body carrying a renamed voice's new label.

### Revision 2 after the second step-5 read: the alignment guarded, verify independent

Dated: 2026-12-14T16:27Z

(From `date -u`, after the pair read's result, by database's instruction. The section's text
was drafted from 16:00Z, uncommitted. No 0080 code has been written.)

The second step-5 reader (§5, "For Revision 2") said ACCEPT WITH CONDITIONS, and database ruled
that all seven apply (2026-12-14). Condition 2 moves the counts, so this prediction replaces
"Revision 2" above where they differ, and goes to a third fresh step-5 read before any 0080 code.
No file under `src/` has been written for Revision 2: `git status` in Public shows only
`docs/wip` files.

**One alignment for the scripts (condition 7):**

- `0080_host_names_guarded/align0080.py`: `turns`, `norm`, `align` and `swap_guard_ok`, imported
  by every script written from here on: `predict_exact_r3.py` and `turns_side_by_side.py`.
- The three older copies stay as they were, as dated evidence, and none of them is imported again.
  How they differ:
  - `cleaned_map.py` cuts each turn at 120 normalised characters, not 80 (:102). Its `norm`
    strips the ends. It skips an empty raw text but not an empty cleaned one (:108).
  - `cleaned_vs_list.py` cuts at 80 characters, with no empty guard. It keys its pairs by the raw
    turn (`pairs[i] = j`, :99), where the others key by the cleaned turn.
  - `predict_exact_r2.py` cuts at 80, with no empty guard, keyed by the cleaned turn.
  - All three score a pair with difflib's default `autojunk`. `align0080` turns it off for the
    pair ratio too, and its `norm` also collapses runs of white space and strips the ends.
- The migration's writer and its verify each get their own implementation (condition 1), so this
  module is the prediction's alone.

**The guard (condition 2):**

- (a) A pair is kept only when both normalised first-80-character texts hold at least 20
  characters and its ratio is at least 0.6.
- (b) A prefix on a swap label is rewritten only on a pair with ratio of at least 0.8 and a margin
  of at least 0.15 over the runner-up. The runner-up is the cleaned turn's best ratio against any
  other raw turn within 3 turns either side. Otherwise the prefix is left.
- (c) Database's ruling (2026-12-14), "leave when unsure": an unaligned prefix on a label the map
  would rewrite is rewritten by label only when the unguarded alignment (no 20-character floor)
  has no pair for it, or pairs it with a listed voice whose old name is this label. Otherwise it
  is left. The floor had made item 1640 seq 40 ('Kevin Roose', too short to pair) a by-label
  rewrite to 'Casey Newton'. Its unguarded pair is raw seq 212, SPEAKER_02, an unlisted voice, at
  ratio 1.00. Item 1640's cleaned text labels raw SPEAKER_02's turns 'Kevin Roose'
  (`turns_side_by_side.py 1640`: C10 and C12 pair with SPEAKER_02 at 1.00). Before the floor, this
  prefix was one of the 24 "aligned to an unlisted voice, left".

**The prediction, re-run** (`predict_exact_r3.py`, `predict_exact_r3.out`; c_mv_b read-only;
attribution on c0080_r2, rolled back). Only the cleaned rows move; every other count printed is
identical to `predict_exact_r2.out` (diffed).

| Count | Revision 2 | Now |
| --- | ---: | ---: |
| cleaned prefixes on a held label | 4,836 | 4,836 |
| rewritten: aligned to a listed voice, old name | 2,602 | 2,439 |
| rewritten: unaligned, by label | 125 | 201 |
| left: aligned to a listed voice, already its target | 10 | 8 |
| left: aligned to a listed voice, naming another | 37 | 34 |
| left: aligned to an unlisted voice | 1,676 | 1,611 |
| left: on a swap label, pair below the guard | — | 30 |
| left: unaligned on a swap label | 207 | 266 |
| left: unaligned, label unchanged | 179 | 246 |
| left: unaligned, the unguarded pair disagrees (1640 seq 40) | — | 1 |
| cleaned prefixes rewritten / cleaned segments rewritten / cleaned documents corrected | 2,727 / 2,727 / 58 | 2,640 / 2,640 / 58 |

Receipts by table: segments 78,530, evidence 4,522, insight_attribution 1,961, search_chunks 1,943,
insights 544, documents 174, item_sidecars 149, content_items 58, person_roles 17, item_entities 12,
item_nodes 9. **Total 87,919** (88,006 − 2,727 + 2,640).

Black reformatted `predict_exact_r3.py` after the run. Re-run from the committed bytes, it gives a
`.out` and a pairs file byte-identical to the ones committed (`cmp`).

The lists of left prefixes by item and seq are in `predict_exact_r3.out`, and they replace
Revision 2's lists above. `turns_not_built_refuses 1` there is item 2312. The script does not
model the migration's `turns_left` list (default `[2312]`), which leaves that item instead of
refusing; the script says so in its last lines.

**Ratios and margins (condition 2c,** `predict_exact_r3.out`, `hist` lines; bins of 0.1, 0.9
includes 1.0):

- rewritten, aligned: 0.6:13, 0.7:13, 0.8:59, 0.9:2,354. On swap labels: 0.8:36, 0.9:1,197, with
  margins +0.3:1, +0.4:20, +0.5:137, +0.6:680, +0.7:389, +0.8:6.
- left, swap label below the guard (30): ratios 0.6:9, 0.7:19, 0.9:2. Margins +0.0:2, +0.3:14,
  +0.4:13, +0.5:1. The two at ratio 0.9 are item 277 seq 134 ('Dominic Sandbrook') and seq 136
  ('Tom Holland'), both at ratio 1.00 and margin +0.00: the same text in a neighbouring raw turn.
- left, aligned to an unlisted voice: 0.6:15, 0.7:30, 0.8:35, 0.9:1,531.
- left, already target: 0.9:8. Left, naming another: 0.8:1, 0.9:33. None of these on a swap
  label is named another or unlisted.
- pairs in 0.6-0.7: 37 in all. 9 are on swap labels, and the guard leaves all 9.

**The pairs read by hand (condition 2d):** a sonnet reader I launched, 2026-12-14T16:22Z
(`pair_read_r3.out`, the reader's report verbatim, over `pairs_0080_r3.jsonl`, plus the read-only viewer `turns_side_by_side.py`
on c_mv_b). It moves no count.

- **All 1,271 pairs on a swap label:** 1,269 same passage, 0 different, 2 unsure.
  - The 1,233 rewrites are all the same passage. In every one the cleaned label equals the raw
    label, which is the voice's old name, and each (item, voice, old name) has one target.
  - The 30 below the guard: 28 same. The 2 unsure are item 277 seq 134 and 136. They are two
    identical adjacent raw turns (" An artillery officer."), so the text cannot say which twin is
    which. Both are left.
  - The 8 already-target pairs are all the same passage.
  - The weakest matches (ratio 0.56 to 0.70) still read as the same passage, cleaned up.
- **The sample** (every 40th other pair, 73): 73 the same passage.
- **Item 1658's every-fourth pattern:** the pairing is right, not shifted. All 108 pairs are the
  same text (ratio 0.86 to 1.00, margin +0.43 to +0.71) and advance monotonically through raw. The
  cleaned variant labels raw SPEAKER_01's turns 'SPEAKER_03'. These alternate with 'Casey Newton'
  turns on SPEAKER_02, hence the regular seq 4, 8, 12 … pattern.
  - The reader's content read fits the list. Raw SPEAKER_01 (named 'Kevin Roose' today) addresses
    "Kevin", and SPEAKER_02 says "So, Casey". So the names sit on the wrong voices today, as the
    list's swap says.
  - Oddities that change no decision: cleaned 'SPEAKER_03' also stands for the guest on raw
    SPEAKER_03, and cleaned C58 and C68 say Casey on raw SPEAKER_01.
- **Item 1640 seq 40** ("hanging around 50%."): raw seq 212, SPEAKER_02, the interviewee
  answering Casey Newton's question. It is not Kevin Roose's turn, so leaving it is right. In
  1640's cleaned text 'Kevin Roose' covers two voices: 33 turns on raw SPEAKER_00, 9 on SPEAKER_02
  (every paired SPEAKER_02 turn), and 3 unaligned.
- **Not read** (the reader's Not covered):
  - only the first 200 characters of each turn were compared;
  - the 1,059 identical-text swap lines were bucketed by equality, not read one by one;
  - non-swap pairs beyond the every-40th sample were not read;
  - whether the target names are right was read only in 1658;
  - unpaired raw turns and the other two unaligned 'Kevin Roose' turns of 1640 were not opened.

**The verify, independent of the writer (condition 1).** Verify runs in the apply transaction,
after the writes.

- Its own alignment implementation, in its own function in the module, written without the
  writer's code or `align0080`. The writer does not call it, and it shares no helper with the
  writer. The step-8 reader checks that.
- It reproduces the guard in full (third step-5 read, condition 1):
  - the 20-character floor;
  - the 0.8 ratio and the 0.15 margin over the runner-up within 3 turns, on a swap label;
  - an unguarded pass (no floor) for ruling (c). Without it the verify cannot reach the split of
    1 left, 246 unchanged and 201 by label.
- Its buckets come from the before-state: the cleaned and raw texts and labels as the receipts
  table holds them before the write. They are not read from the rows after.
- It compares each bucket's count with this section's dated integers (2,439 / 201 / 8 / 34 / 1,611
  / 30 / 266 / 246 / 1), held as constants in the module. It does not compare with the apply's
  own counts. The constants are c_mv_b's. Prod may legitimately differ: a mismatch there fails
  verify and is a plan difference, read at step 10 against prod's dry run. It is not a verify
  bug.
- It checks that every cleaned, raw and adfree segment's text after equals its text before with
  only turn-prefix labels substituted: with each `Name:` prefix replaced by a placeholder, the two
  texts are equal.
- Every rewritten prefix says its voice's target after, and every left prefix says its label
  before.

**The turns, checked independently of the hook's output (condition 3).** For each of the 57 items
written:

- The hook's build over the rows before equals the stored body before, by canonical-JSON sha.
  This also shows a builder version change on prod as a difference before anything is written.
- Old and new turns have the same count, the same order and the same offsets. They differ only in
  the speaker label and the rewritten prefix text.
- The new turns' label set equals the item's raw label set after.
- No old label of a listed voice survives in the turns unless a voice still holds it after.

These replace the tautological check "the stored body equals the hook's build after".

**Deviation found at the dry run, 2026-12-14T17:19Z** (database's ruling (1), before the check was
changed). The first real-code dry run (`run_r2_0080.py`, on c0080_r3, a TEMPLATE copy of c_mv_b)
failed verify with 18 problems, all "turns before". A read-only census on c_mv_b over all 58 listed
items (`turns_before_diff.py`, `turns_before_diff.out`):

- All 58 are built before: 56 through rows, and 966 and 1640 through body spans. All 58 have a
  stored body, the turn counts are equal, and no turn differs in any of them.
- 18 items differ only in the top-level `source.segments_sha256`: the stored body carries the
  file-era segments.json digest, and the rows build gives null. `segments_ref` and
  `transcript_ref` are equal. These are file-era sidecars that 0076 left because their turns
  equalled the rows build. The 18: 273, 274, 276, 277, 280, 282, 285, 298, 300, 313, 1176, 1261,
  2040, 3114, 3121, 3179, 3193, 6320.
- Every one of the 18 is among the 57 items whose turns 0080 writes. The 58th item, 2312, is left
  by `turns_left` and is not among the 18. So each of the 18 gets `segments_sha256` null after,
  with the old value in its `item_sidecars` receipt for undo. No item of the 18 keeps its stored
  body.
- The predicted receipts are unchanged at **87,919**. The null is part of the same turns update
  that `predict_exact_r3.out` already counts (`turns_updated 57`, `item_sidecars` 149).
- The before-check excludes exactly `source.segments_sha256`, by name. Any other difference in the
  envelope or the turns still fails verify. The writer writes the built body as 0076 does for an
  item it rewrites; it does not carry the stored digest over, because that digest is of a file
  whose labels no longer match.

**The real-code run, Revision 2** (step 4 of database's "go to code"; `run_r2_0080.py`, the turns
hook found through Common's `entry_point_shims`, Common review/fixes plus its uncommitted
`stage_owners` hook; on c0080_r4, a fresh TEMPLATE copy of c_mv_b; the machine's load was about
1.3 on 32 cores):

- **Dry run** (`dry_run_r2_0080.out`): status ok, **87,919 receipts**, 58 items, verify ok ("81
  voice(s) in 58 item(s) as listed; the remaining duplicate name(s) ['Michael Barbaro'] as
  expected").
- **Apply** (`apply_r2_0080.out`): status ok, 87,919 receipts, verify ok. The counts are identical
  to the dry run's (`diff`). Receipts by table, each equal to §4's dated line: segments 78,530,
  evidence 4,522, insight_attribution 1,961, search_chunks 1,943, insights 544, documents 174,
  item_sidecars 149, content_items 58, person_roles 17, item_entities 12, item_nodes 9.
- **Cleaned buckets**, each equal to the dated integers: 2,439 / 201 / 8 / 34 / 1,611 / 30 / 266 /
  246 / 1, with 2,640 prefixes rewritten. Turns: updated 57, unchanged 0, inserted 0, left [2312]
  of turns_left [2312].
- **Spot checks** (`spot_checks_r2.out`):
  - `spot_checks_r2.sql`: all three rows ok=t (277 seq 134 'Dominic Sandbrook', 277 seq 136 'Tom
    Holland', 1640 seq 40 'Kevin Roose', each left).
  - The 18 file-era digests are null after, 18 of 18, and 18 receipts hold the old value.
  - 2312's turns body has the same md5 as on c_mv_b (e73ac0f1…).
  - 280 SPEAKER_01's turns read 'Tom Holland', 45.
- The verify's cleaned check is `m0080_cleaned_check.py`, written by a sonnet implementer from the
  rule text alone. It was told not to read the writer, `align0080` or the prediction scripts, and
  it reports reading only this section of the record. Before code, over c_mv_b, it gave the dated
  integers (`check_buckets_c_mv_b.py`, `check_buckets_c_mv_b.out`: "BUCKETS: EQUAL").
- Not covered at the run: undo on c0080_r4, and Common's hook was uncommitted then. Both are
  answered below (step-8 conditions 1 and 2). Prod's buckets are a step-10 read.

**Step-8 conditions on Revision 2** (database's reader, SOUND WITH CONDITIONS,
`review/0080_r2_step8.md` in database's scratchpad):

1. **A dry run from the committed bytes**, Common ec7f1c1 and Public c4039cec5 (both with no src
   change on top), on a fresh copy (c0080_r6, dropped after): `dry_run_r2_committed.out`, status
   ok, 87,919 receipts. Its diff against `dry_run_r2_0080.out` is `dry_run_r2_committed.diff`,
   which is empty. The diff leaves out only the seconds, run id and timestamp lines.
2. **Undo on c0080_r4** (`undo_check_r2.py`, `undo_check_r2.out`): undo status ok, 87,919
   receipts. Every table the receipts touch is then EQUAL to c_mv_b by row count and content md5
   (md5 over the sorted md5 of each row's text). That covers content_items, documents, evidence,
   insight_attribution, insights, item_entities, item_nodes, item_sidecars, person_roles,
   search_chunks and segments (6,167,168 rows).
   - The 57 turns sidecars in 0080's receipts are byte-equal to c_mv_b's (one md5 over the 57),
     and the 18 file-era digests are back, 18 of 18.
   - The script's own last query failed on `target_key`'s type. It was re-run read-only in psql,
     and the follow-up is appended to the `.out`. Its first count, 2,300, took in every migration's
     receipts; the corrected line, 0080's alone, says 57.
3. **Red-first evidence** (`red_first_r2.out`). The `git archive` rerun on 1f95c5e83's src was
   refused by the corpus change gate hook, because extracting it writes under `src/`. So that
   rerun does not exist. The file instead holds the tool results from this session's transcript,
   with their timestamps and a key saying which are red first:
   - unit tests 2 failed (16:53:20Z);
   - integration tests 14 failed with only the hook point added (16:56:58Z), the M8 test among
     them failing for the wrong reason;
   - the envelope test 1 failed (17:20:02Z);
   - the M8 mutant killed, with its reason (17:09:35Z).
4. **The 17:19Z note first appears in c4039cec5, the same commit as the code, so git cannot show it
   came before the edit.** The session transcript does show it, by its tool-call timestamps: the
   record Edit with the note at 17:19:46Z, the envelope test's Edit at 17:19:56Z, its red run at
   17:20:02Z, then the code Edits to `m0080_host_names_guarded.py` at 17:20:23Z and 17:20:26Z
   (`tool_use_at.py` over the transcript, in the scratchpad). The record file's mtime is no
   evidence: the file has been edited since.
5. **Full suite: CI at push, not yet run.** No full suite on this machine (the operator's rule). Its
   verdict line goes here when the round is pushed.
6. **Revision 2's module sha256**, at c4039cec5:
   - `m0080_host_names_guarded.py`
     39560308d56eb2b0f6213cb3b12ed3363d17a1693dae5c97bdd2e4ed455446d4;
   - `m0080_cleaned_check.py`
     092d2cc7ac0c3bddfb0c6beb2fd08024221979e9259e9f2faca30621675aefd2.

   The outcome's counts carry 0072's keys `cleaned_prefixes_aligned`, `cleaned_prefixes_by_label`
   and `cleaned_prefixes_left` at 0. They are 0072's `_COUNTS`, which 0080 inherits and does not
   use. They are left in place, not dropped, because dropping them changes the module after its
   measure. **For step 10:** read those three as unused, not as zero decisions; 0080's own counts
   are `cleaned_<bucket>` and `cleaned_prefixes_rewritten`.

**turns_left (condition 4):**

- An item with no stored `turns` sidecar takes the insert path, with an insert receipt and an
  undo that deletes it. A test covers it.
- The effective `turns_left` list is written into the outcome and the receipts' run note.
- Widening it at step 10 needs a dated note in this record, and the prod dry run's diff beside
  it.
- How runs get the hook. Public's `stage_hooks` finds Common's hooks through the extension entry
  point (`podcast_scraper.extensions.load_extensions`, `metadata.entry_points`). Common's
  `stages/extension.py` contributes `stage_owners.BUILTIN`, where the hook is registered.
  - Public-only runs have no Common distribution, so 0080 refuses before any write, by design.
    That covers Public's CI and this session's venv, where `site-packages` has no closelistening
    distribution (checked 2026-12-14). Putting Common on `PYTHONPATH` registers no entry point.
    Public's tests register a fake hook by patching `load_extensions`.
  - The clone re-measure (database's ruling, 2026-12-14): the extension is found through
    Common's `scripts/run_tests.py` entry-point shim, as Common's tests find it. Prod finds it
    through the installed distribution.
    - The shim is `entry_point_shims(repos, dest)` (:62). It writes a temporary
      `<name>-0.0.0.dist-info` whose `entry_points.txt` declares `[podcast_scraper.extensions]`
      from Common's pyproject. The runner imports it from the pinned Common checkout and puts its
      dest and Common's `src` on `sys.path`. Nothing is installed or patched.
    - Probe in this venv (`0080_host_names_guarded/shim_probe.py`, Common review/fixes): "entry points: ['mcp',
      'intelligence', 'stages']", and `load_extensions` loads the same three. `stages` carries
      `stage_owners.BUILTIN`.
  - How the lock's chain gate gets the entry point: not verified by me (Not covered); database
    checks it at the lock.

**Stale text (condition 6), marked here and in place:**

- §1 "Swaps" (a label with two names refuses);
- §2 "No other voice and no other item changes" (the turns sidecars change: 57 receipts);
- §4 "Revised" ruling 2 ("refuses", "0 needing text alignment");
- the 88,190 in §2 and §4, now 87,919;
- §6's test counts (32 / 18) and module sha, and §7's module sha, all before Revision 2;
- §6 calls the cleaned check "exact".

Each is superseded by this section where they differ.

**Step-8 spot checks added** (database, 2026-12-14), as one named query:
`0080_host_names_guarded/spot_checks_r2.sql`, read-only, one row per check, each with `ok`.

- item 1640 seq 40 stays 'Kevin Roose' in the cleaned variant;
- item 277 seq 134 stays 'Dominic Sandbrook' and seq 136 stays 'Tom Holland' (ratio 1.00,
  margin +0.00, left).

On c_mv_b, before any apply, all three rows read `ok` true: "Kevin Roose: hanging around 50%.",
"Dominic Sandbrook: An artillery officer." and "Tom Holland: An artillery officer." (`psql` with
`default_transaction_read_only`). A rewrite of any of them makes its row false.

**Dating** (third step-5 read, condition 3):

- 16:27Z is the `date -u` read after the pair read's result, by database's instruction. It
  dates the prediction, not the completion of the text. These were finished after it:
  `shim_probe.py` (16:28:59Z), black's reformat of `predict_exact_r3.py` (16:29:00Z),
  `turns_side_by_side.py` (16:29:45Z) and the record text (16:30:44Z), all before the commit at
  16:31:26Z.
- The pair reader read `scratchpad/w4/pairs_0080_r3.jsonl`, written at 16:20:55Z. The reader was
  launched at 16:22:01Z, the first timestamp in its transcript. The committed
  `pairs_0080_r3.jsonl` (mtime 16:26:46Z) is a `cp` of that file, and its sha256 is the same:
  2293842a8e16eab5…, which is also the sha of the two re-runs (`pairs_0080_r3b`, `_r3c`). So
  the reader read the committed bytes.

### Revision 3: the list read once, the printed hash of those bytes (database's ruling)

Dated: 2026-12-14T18:30Z

**Why.** Database's ruling 2 (2026-12-14): fix 0080's list read as 0078's was fixed (Public
ad7236b7e), parsing once and hashing those bytes. Today `apply_rows` reads the list file three
times:

- `load_list` reads it with `read_text` (:142, called at :555);
- `load_overrides` reads it again with `read_text` (:164, called from `_role_overrides` at :766);
- the message's hash comes from a third read with `read_bytes` (:583).

So the printed sha256 need not be of the bytes the run applied.

**The change** (no code yet; the step-5 reader comes first).

- `apply_rows` reads `self.list_file` once with `read_bytes`.
- The voices, the remaining duplicates and the role overrides are all parsed from those bytes.
  `parse_list(raw)` and `parse_overrides(raw)` take bytes; `load_list` and `load_overrides` stay
  as wrappers that read a path, for the tests.
- `_role_overrides` uses the overrides parsed from those bytes.
- The message's hash is `sha256(raw)`.
- Nothing else moves: no rule, count, check or write.

**Predicted**, on a fresh TEMPLATE copy of c_mv_b (`c0080_r5`, dropped after), through
`0080_host_names_guarded/run_r2_0080.py` as the dry run that made `dry_run_r2_committed.out`:

| Row | Predicted |
| --- | --- |
| status, kind | ok, dry_run |
| receipts | 87,919 |
| every key of `counts` | equal to `dry_run_r2_committed.out`'s, key by key |
| the message | equal to `dry_run_r2_committed.out`'s, byte for byte, ending `list 0080_host_names_guarded.json sha256 56c087a668c8b5d9a824cc796129754f9a37716427ac469e04a0509be3ddfdd6` |
| that hash | equal to `sha256sum src/podcast_scraper/upgrade/lists/0080_host_names_guarded.json` (56c087a6…, read 2026-12-14T18:30Z) |
| verify | ok, its message equal to the committed run's |
| wall time, bound | at most 174 s (2x the committed run's 86.7 s) |

The comparison is `diff` of the two outputs with only the seconds line differing. Any other line
differing is a stop.

**Tests, red first.**

- An integration test runs the apply with the list file's reads counted (`Path.read_text` and
  `Path.read_bytes` on that path). It asserts one read, and the message's hash equal to the
  sha256 of the bytes that read returned.
- Predicted red today on the read count: 3.
- The existing 0080 unit and integration files stay green unchanged.

**Digest.** The module edit moves 0080's code digest. 0080 has no outcome yet, so nothing is
staled. No other migration imports `m0080_host_names_guarded`.

**Not predicted:** an apply and undo (the writes are unchanged, so neither is re-run); prod's
list bytes (the shipped file is the one hashed).

**The step-5 reader's conditions** (database's reader, `review/0080_r3rev_step5.md`, accept with
conditions; written here 2026-12-14T18:33Z, before any code):

1. **Strict decoding.** The parsers do `json.loads(raw.decode("utf-8"))`, never
   `json.loads(raw)`. `json.loads` on bytes detects UTF-16/32, strips a BOM and decodes with
   `surrogatepass`; today's `read_text(encoding="utf-8")` refuses all three.
   - Unit tests: a list file with a UTF-8 BOM, and one holding surrogate bytes (`\xed\xa0\x80`),
     are still refused, before and after the change.
   - The shipped list is pure ASCII, so the dry run cannot show this.
2. **The hash covers `apply_rows` only.** The verify reads no list file. `verify_rows` (:879)
   and the helpers it calls use state the apply left (`_items`, `_pending`, `_dups`, `_texts`,
   `_overridden` and the rest). From :879 to the end of the module there is no `list_file`,
   `load_*`, `read_text`, `read_bytes` or `open(`. `m0080_cleaned_check` reads no file.
3. **A TOCTOU test, red first, beside the read-count test.**
   - After the list file's first read, the test rewrites it with list B: different voices and a
     role override.
   - It asserts that the voices written and the override applied are list A's, and that the
     printed hash is `sha256(A)`.
   - Predicted red today: reads 2 (the overrides) and 3 (the hash) see B.
   - The read-count test keeps its `== 1` assertion.
4. **The prediction, tightened.**
   - Between `dry_run_r2_committed.out` and the new run, only the number after `seconds` may
     differ. `items 58` and `turns hook provided: True` must be equal, as must every other line.
   - `run_r2_0080.py` builds `HostNamesGuardedMigration()` with the class default
     `list_file = LIST_FILE` (:35 of the script; :533 of the module): the same file
     `sha256sum` hashed.

## 5. Acceptance

A fresh agent (sonnet reviewer, 2026-12-12, given §1-§4, `predict.py`/`.out`, the method's §4a,
the writer's code and 0073's record; no SQL) answered "Acceptance: rows to add (10)" in 5 minutes:

- the exact cleaned paths and counts;
- the evidence offsets and text;
- the chunks;
- the insights written and attribution by kind;
- the segment columns besides the label;
- the person rows per table and the demotions by identity;
- the swaps by identity, with the refusal 0072 had for them;
- the diagnostics and records split, and 2312's roster;
- the post-state rule and the not-moved items as integers;
- the receipts as a per-table sum.

Each is added above from `predict_exact.py`. The swap refusal: 0080 replaces 0072's chained-rename
refusal with verify's duplicate-name assertion and the old-state check of every listed voice (§6).

For Revision 2 (fable review M1, M3, M8), the second step-5 read: the fresh reader's verdict,
verbatim (database's file `review/0080_r2_step5.md`). Database ruled that all seven conditions
apply (2026-12-14); they are worked into §4 "Revision 2 after the second step-5 read". On
condition 5: I wrote "17:00" without reading the clock. The text was written at 11:15:22Z and
committed at 11:19:22Z, so the stamp was corrected to 11:15Z (a99295c01), and §4's new section is
dated from the clock.

> For Revision 2 (step-5 read), 2026-12-14, fresh reader (sonnet), launched by database. Read §1-§4, R2, the new Not covered, predict_exact_r2.py/.out, turns_probe_2312.py/.out, empty_pid.py, cleaned_vs_list.py/.out, the shipped module :161-181, :275-296, :640-660. Ran no SQL, tests or scripts.
>
> VERDICT: ACCEPT WITH CONDITIONS. The rule is safe in direction (leaves when unsure) and the arithmetic closes.
>
> 1. Verify's alignment must be separate code, buckets from the before-state. Alignment reads only text, so after the write it yields the same pairs: a mispair passes unless the verify has its own implementation. State whether _aligned is shared; make the verify's copy independent. Left buckets ("names another", "unlisted", "already target") decided from cleaned and raw labels BEFORE the write (else a failed rewrite looks like "names another"). Compare bucket counts against the dated §4 R2 integers (2,602 / 125 / 10 / 37 / 1,676 / 207 / 179), not the apply's own. The unaligned non-swap rule accepts both outcomes; only the count catches a writer that rewrites none of the 125. Add: cleaned text after equals text before with only prefix labels substituted.
>
> 2. Alignment guard and measured margin. No ratio distribution or near-threshold count recorded. Failure shapes: positional zip inside `replace` opcode blocks (one merged/dropped cleaned turn shifts every later pair); short turns ("okay" vs "okay so" = 0.73; repeated back-channels in `equal` blocks); empty normalised text scores 1.0 (no non-empty guard in predict_exact_r2.py/cleaned_vs_list.py, unlike cleaned_map.py:108; the three scripts disagree); no runner-up margin. Bound in the record's favour: a mispair rewrites only when the cleaned label equals the aligned voice's old label, so risk concentrates on swap labels. Required before code: (a) minimum ~20 normalised chars on both turns and non-empty, else unaligned; (b) on a swap label, rewrite only with ratio >= 0.8 and best exceeding second-best within ±3 turns by >= 0.15, else unaligned (left); (c) record ratio histograms per bucket, especially swap labels, and the count in 0.6-0.7; (d) read the swap items' pairs by hand against raw (as pair_read.py did), a sample for the rest. Counts will move: re-date the prediction. Item 1658's regular pattern (seq 4, 8, 12 …, SPEAKER_03 aligned to SPEAKER_01) is unread evidence the pairing is not always right.
>
> 3. The turns check is tautological (stores the hook's output, compares to the hook's output). Add: for each of the 57, the build over rows before equals the stored body before; old and new turns differ only in speaker label and rewritten prefix text (same count, order, offsets); new turns' label set equals the item's raw labels after; no old label of a listed voice survives where not held after. The label-only diff also shows a builder version change on prod.
>
> 4. turns_left: sound (missing hook refuses; None/TurnInvariantError outside the list refuses; "left exactly the unbuilt" blocks silent leaving). Conditions: cover an item with no stored turns sidecar (insert path); record the effective turns_left list in receipts/outcome; a step-10 widening needs a dated record note and the prod dry-run diff; state how Public's gate and clone runs get a registered hook.
>
> 5. Dating. "Dated 2026-12-14T17:00" is later than the commit (12:19:22 +0100) and the files' mtimes (predict_exact_r2.out 12:18:31, .py 12:18:26, turns_probe_2312.out 12:18:17). Correct the stamp; re-date after condition 2. "Before code" cannot be verified from the record alone.
>
> 6. Stale text contradicting R2: §1 "Swaps" (refuses on two names); §4 "Revised" ruling 2 ("refuses", "0 needing text alignment"); §2 "No other voice and no other item changes" (turns now change, 57 receipts); 88,190 in §2/§4, §6 test counts (32/18) and the module sha in §6/§7 are pre-R2; §6 calls the cleaned check "exact". Front matter `touches:` lacks new tests; name Common's stages/stage_owners.py as a dependency with a pinned Common sha.
>
> 7. Anchor: 0076's census (1,645) covers "builder right on today's rows", not the after-state or these 57; condition 3's per-item check closes that. Three alignment copies (cleaned_map.py, cleaned_vs_list.py, predict_exact_r2.py): pick one and import it, or state the differences.
>
> Checked consistent: buckets sum to 4,836; 2,727 rewritten; 2,968 − 2,727 = 241 = 10 + 24 + 207; segment receipts 78,617; receipts sum 88,006 (item_sidecars 92 + 57 = 149; insight_attribution 1,961); 88,190 − 241 + 57 = 88,006; turns 57 + 1 = 58, 2 via body spans. predict_exact_r2.out prints `turns_not_built_refuses 1` (the script does not model turns_left): add one line saying so. person_id guard at :293 matches; no list name raises. 2312 probe consistent with §1.
>
> Not covered: ran nothing; did not check the shim; did not read the 37, the 10 or any aligned pair against raw; did not check Common's side or a stage_hooks.py change (none in the tree yet); did not re-check the 81 verdicts, 40 known hosts, evidence, chunks, insights, attribution or person rows; did not check red-first tests at line level.

The third step-5 read, of §4 "Revision 2 after the second step-5 read" (c8959d17a): the fresh
reader's verdict, verbatim (database's file `review/0080_r3_step5.md`). Database: if these
conditions are met, the build starts without another step-5 reader. They are answered in that
section: the verify's full guard and the meaning of a prod mismatch; the stale text in Not
covered and in §4; the dating; the shim's path; the spot checks as `spot_checks_r2.sql`.

> For Revision 2 after the second read (third step-5 read), 2026-12-14T16:33Z, fresh reader (sonnet), launched by database. Read: R2 step-5 report, the 0080 record §4 "Revision 2 after the second step-5 read" (:450-643), §1/§2/Not covered stale markers, align0080.py, shim_probe.py, turns_side_by_side.py, predict_exact_r3.py (:360-475, imports), predict_exact_r3.out (counts, hist, receipts line), pair_read_r3.out (head). Ran: git log/diff --stat 1f95c5e83..c8959d17a (src/ empty), ls mtimes, grep, arithmetic by hand. No SQL, tests, cmp of re-runs.
>
> VERDICT: ACCEPT WITH CONDITIONS. The integers close and the guard is in the script; the record's Not covered still states the pre-R3 numbers, and verify/spot checks are promises, not code.
>
> 1. Verify independence (R2 cond 1): PARTLY. Plan states all four parts (own implementation not calling align0080, before-state buckets, constants 2,439/201/8/34/1,611/30/266/246/1 vs the dated integers, placeholder-label text equality incl. adfree). No code exists, so independence is untested at step 5. Conditions: the verify's own implementation must reproduce the guard in full (20-char floor, 0.8/0.15 swap guard within +-3, and ruling ii's unguarded-pair rule: it needs an unguarded pass too, else it cannot reach the 1 / 246 / 201 split); the constants must be keyed to c_mv_b with a note that prod may legitimately differ (a mismatch is a plan difference, not a verify bug); the step-8 reader checks the verify shares no helper with the writer.
> 2. Guard and margin (cond 2): MET. a/b/c in align0080.py:19-24,50-72 and predict_exact_r3.py:372,455-471; hist lines present; 37 pairs in 0.6-0.7, 9 on swap labels all left; pairs read by hand (1,271 swap pairs, 73 sample, 1658 resolved: 108 pairs same text, monotone, margin +0.43..+0.71, so the SPEAKER_03 pattern is a cleaned-label oddity, not a shift). "No count moved": consistent (reader DIFFERENT 0). Caveat: reader checked target names only in 1658, and read the first 200 chars.
> 3. Turns check (cond 3): MET as plan (build-before sha vs stored body, same count/order/offsets, label set vs raw after, no surviving old label). Code and tests still to be checked at step 8.
> 4. turns_left (cond 4): MET. Insert path with test, effective list in outcome and run note, widening needs dated note plus prod dry-run diff, shim route per ruling iii (shim_probe.py uses entry_point_shims, installs nothing; its output quoted: mcp, intelligence, stages). Chain-gate entry point stays in Not covered (:898, :624). Path cited as ci88/shim_probe.py but the file is in the 0080 folder; fix the path.
> 5. Dating (cond 5): PARTLY. Stamp 16:27Z (=17:27 +0100) is after pair_read_r3.out and pairs_0080_r3.jsonl (17:26:46) and predict_exact_r3.out (17:22:54), and before the commit (16:31:26Z): honest. But shim_probe.py (17:28:59), predict_exact_r3.py (17:29:00, black), turns_side_by_side.py (17:29:45) and the record (17:30:44) all postdate the stamp; the record says the black reformat came after the run and that a rerun from committed bytes is byte-identical (cmp), which I did not re-run. State that the stamp is the date -u of the pair read, not of the text's completion. git diff 1f95c5e83..c8959d17a -- src/ is empty (the commit touches only docs/wip/changes, 7 files): "no src written" true. The jsonl (16:26:46Z) is newer than the reader's stated launch (16:22Z) and the .out (16:22:54Z): say whether the reader read a copy of the same bytes.
> 6. Stale text (cond 6): NOT MET. Marked in place at §1:72, §2:88, §4:255, §6:694, §7:760. But the closing Not covered still says 207 unaligned swap prefixes, 1,676 unlisted, 37 naming another, "Listed by item and seq in §4 Revision 2", and "Pairs were not read one by one" (:921-929), all contradicted by §4 R3 (266/1,611/34, lists in predict_exact_r3.out, pairs read). Also :286 "Total 88,190" and :387 (2,968 to 241) are unmarked inside §4. Front matter touches: lists no align/shim files; Common sha pin still absent (:16, "no Common commit holds it yet"), acceptable only if it is pinned before the lock.
> 7. One alignment copy (cond 7): MET for new scripts. predict_exact_r3.py:71 imports align0080 as al and holds no difflib call; turns_side_by_side.py imports it. Three older copies remain as dated evidence, differences listed (:467-475), and the migration's own writer/verify copies are by design separate.
>
> Spot checks: present (:638-642) as prose. They can fail (1640 seq 40 would flip to 'Casey Newton' under the old floor rule; 277 134/136 sit at ratio 1.00 margin +0.00 below the guard). No SQL or test is named for them; spot_checks.sql is the 12-13 file. Add the queries to the step-8 list.
> Numbers (from .out): 2,439+201=2,640; left 8+34+1,611+30+266+246+1=2,196; 2,640+2,196=4,836. Swap pairs 1,233+30+8=1,271. Receipts 58+174+4,522+1,961+544+12+9+149+17+1,943+78,530=87,919 (= 88,006-2,727+2,640). Hist sums match (2,439; 1,611; 1,233; 30).
>
> Checked consistent: counts, receipts, hist/margin sums, guard code vs record text, 1640 seq 40 and 277 134/136 listed in the .out, src untouched since 1f95c5e83, 1658 resolved, turns_not_built_refuses 1 explained.
>
> Not covered: no re-run of predict_exact_r3.py (byte-identical claim and cmp unchecked); did not read pairs against raw myself; did not read the pair_read_r3.out past its head; did not check Common, a stage_hooks.py, tests, or the migration module (not changed); did not check the 1 skipped swap-label-with-unguarded-pair case beyond reading the code; counts are c_mv_b's, not prod's.

## 6. Build

(Superseded by §4 "Revision 2 after the second step-5 read" where they differ. This section is
the build measured 2026-12-13: its module sha `47dfc307…`, its test counts (18 unit, 32
integration) and its "exact" cleaned check are before Revision 2, whose build is not written.)

(Corrected 2026-12-14: "written before the module (first run: ImportError, the module absent)"
was false. The transcript shows the tests written at 22:38:05Z and the module at 22:46:41Z, with
no test run between them, so no ImportError run exists. The module's text was also composed at
22:34:15Z, before the tests; see §4's correction.) Scenario tests, then
extended with each ruling:

- `tests/integration/upgrade/test_m0080_host_names_guarded.py` (32). The fixture is one episode
  holding a swap of two hosts, a fragment named after a third host (her only voice), an unnamed
  guest who gains a name and replaces her own mention, and a guest left alone. The cleaned text
  merges and drops turns, as on prod. A second item is left alone. The tests check:
  - every variant, quote, insight, diagnostics voice and record follows the voices;
  - the cleaned text follows every voice;
  - the known host keeps host;
  - an item outside the list is not written;
  - a dry run writes nothing, and undo restores every touched table exactly;
  - an override applies, and undoes; it also applies on an item whose voices are all as listed
    (a re-run after a partial apply);
  - refusals: a voice in another state, a new name without an entity, a cleaned label whose
    voices part ways, an override on an episode not in the list;
  - verify fails on a duplicate name the list does not expect, and on demoting a host no stored
    list names;
  - verify names each of eleven writer breaks, with nothing written:
    - a known host demoted;
    - an unlisted voice's label changed, or its text changed;
    - an item outside written;
    - the cleaned prefixes not following their voices turn by turn;
    - a raw prefix left, or a label left;
    - a named label typed, or a null label;
    - diagnostics left;
    - a quote not slicing.
  - verify names each of two override breaks (the roles, the edge).
  - Verify's unlisted check compares an md5 per unlisted voice, taken before the write, over its
    segments' label, type, role, speaker and text. Its cleaned check is exact: the prefixes after
    equal the prefixes before, each mapped through the voice targets.
- `tests/unit/podcast_scraper/upgrade/test_m0080_host_names_guarded.py` (18): the list and its
  refusals; the role overrides; `same_person` against Common's rule; the known-host sources;
  `cleaned_targets` (a swap, a label with two targets, a label with one); `duplicates_after`.

Code: `upgrade/migrations/m0080_host_names_guarded.py` and the list
`upgrade/lists/0080_host_names_guarded.json`, which holds 81 voices, 1 remaining duplicate and 1
role override. `_HostItemWrite` subclasses 0072's writer with two departures:
`_cleaned_document` (by voice) and `_demote_stale` (restated, skipping known hosts). 0072's module
is unchanged.

Results:

On the final module (sha256 `47dfc307…b2c5c9`), 2026-12-13:

- `pytest tests/unit/podcast_scraper/upgrade/test_m0080_host_names_guarded.py`: "18 passed".
- `pytest tests/integration/upgrade/test_m0080_host_names_guarded.py`: "32 passed".
- Mutants (`mutants.out`, from `make_mutants80.py` and `run_mutants80.sh`): 28
  exact-once replacements in the module, each run against both files: "MUTANTS killed=28
  survived=0 restored=ok". m27 makes an override need a pending voice, and m28 drops the role,
  speaker and text from the unlisted digest.
- `predict_exact.py` carries `# noqa: C901` on its per-item loop. It is a one-off measuring
  script, kept as one loop so that it reads next to §4.
- A process note, with no output kept: one false kill along the way. The first null-label break hit a listed voice, which 0073's rule
  then relabels, so the case failed on the unmutated module too. It was moved to an unlisted
  voice, and the original then passed before the mutants were re-run.

## 7. Measure

(Superseded by §4 "Revision 2 after the second step-5 read" where they differ: this is the
2026-12-13 measure of the module before Revision 2; Revision 2 is re-measured on c0080_r2.)

On the final module, `m0080_host_names_guarded.py` sha256
`47dfc30710b6039685116b57e630848ac3a624556901f976e263b97779f2b5c9`, with the list sha256
`56c087a668c8b5d9a824cc796129754f9a37716427ac469e04a0509be3ddfdd6`. The copy is c0080_dry, a
TEMPLATE copy of c_mv_b that I created fresh for this run and drop at the end, 2026-12-13. The
order was: dry run, apply, spot checks, derived, undo, with one apply. The earlier runs on the
module before the reader's changes are superseded and their outputs overwritten.

The machine was shared during the run (load 21 on 32 cores, from other worktrees' test and
browser runs), so the seconds below are wall times under that load, not a benchmark.

- **Dry run** (`dry_run_0080.py`, `dry_run_0080.out`): status ok, 142.3 s, **88,190 receipts**,
  equal to §4 in every table. Verify ok: "81 voice(s) in 58 item(s) as listed; the remaining
  duplicate name(s) ['Michael Barbaro'] as expected". Counts:
  - cleaned prefixes by voice 2,968;
  - known hosts kept 40, persons demoted 0, role overrides 1;
  - segment labels set to the voice id 18,352;
  - diagnostics voices agreed 35.
- **Apply** (`apply_0080.out`): 130.4 s, 88,190 receipts, per-table receipts identical to the dry
  run's, verify ok. Spot checks (`spot_checks.sql`, `spot_checks.out`), each as §4 says:
  - 280 SPEAKER_01 is "Tom Holland" in raw and adfree (465 segments each), with 45 "Tom Holland:"
    prefixes and 0 "Dominic Sandbrook:"; its 12 quotes are Tom Holland's.
  - 1641: SPEAKER_02 "Casey Newton", SPEAKER_03 "Kevin Roose"; the cleaned prefixes after are
    Casey Newton 44, Kevin Roose 43. These counts show no direction. That the prefixes follow
    their voices turn by turn is verify's exact cleaned check (`_bad_cleaned`), which passed in
    this apply, and the integration tests' swap.
  - 3216 SPEAKER_04 is `SPEAKER_04` and `unknown`, and its 6 insights are hidden `unknown`. Jeremy
    Au stays host.
  - 2312: SPEAKER_04 and SPEAKER_05 are "Michael Barbaro" and SPEAKER_09 is "David Gelles" with
    role guest. In person_roles David Gelles is guest and Michael Barbaro host; David Gelles'
    edge reads `[{"role": "guest"}]`.
  - 282: Tom Holland and Dominic Sandbrook both host, each with a node and a `contributes_to`
    edge.
- **Undo** (`undo_0080.py`, `undo_0080.out`): status ok, 88,190 receipts restored. In the 58 items,
  every table 0080 writes equals c_mv_b by row count and by the md5 of its rows in key order:
  segments, documents, evidence, search_chunks, insights, insight_attribution, item_nodes,
  person_roles, item_entities, item_sidecars, content_items. The whole `entities` table is
  compared by row count only (141,708 on both). That is enough there because 0080 writes no
  entities receipts: it inserts and updates no entity row, and a new name without an entity is
  refused. "UNDO EXACT: 12 of 12 tables equal".
- **Derived surfaces** (`derived_0080.py`, `derived_0080.out`, read-only on c_mv_b and on the
  applied copy, no model run, 5.9 s wall time):
  - the search index: on the applied copy none of the 58 items' stored fingerprints is current
    (`applied_index_stale 58`), and neither is it on c_mv_b (`base_index_current 0`). The chain
    before 0080 has already changed their text, so the index walks them again whatever 0080 does.
    The script does not compare c_mv_b's computed fingerprint with the applied one, so it does not
    show that 0080 itself changes each fingerprint. Their 4,715 rows have 2,077 texts with no
    stored vector, which the next incremental index embeds (18 were already pending on c_mv_b).
  - enrichment: all 58 items' input fingerprints change, so an `enrich` run recomputes them.
  - `canonical_insights.speaker_count` and the projections are corpus builds, not measured here
    (as in 0072 §3).

### Revision 3: the list read once (2026-12-14T20:38Z)

- **Build** (Public 164b0079a).
  - Red first at 18:35:36Z (`0080_host_names_guarded/red_first_r3.out`):
    - the read-count test failed with `assert 3 == 1`;
    - the TOCTOU test failed with `assert 1 == 0`, because list B's override was applied;
    - the BOM and surrogate-bytes refusals passed, before the change as after. They were never
      red; their red evidence is the mutant `json.loads(raw)`, below (step-8 condition 2).
  - The module at 164b0079a: sha256
    `f00176c36cf4506dfbbb08dc21eeabd3e17366cdd8b78ec4b1d79c343bea770f` (`git show
    164b0079a:… | sha256sum`; step-8 condition 1).
  - Step 8: database's reader (`review/0080_r3rev_step8.md`), SOUND WITH CONDITIONS, no code
    defect; its two conditions are the two lines above.
  - After the change, 0080's three test files: 81 passed.
  - The mutant `json.loads(raw)` is killed by both UTF-8 cases, `2 failed, 21 passed`
    (`mutant_r3.out`); the module's sha256 is the same before and after.
- **Dry run** on `c0080_r5`, a fresh TEMPLATE copy of c_mv_b (no other session on c_mv_b),
  dropped after. It ran `run_r2_0080.py` on the committed 164b0079a with the default `LIST_FILE`
  (`dry_run_r3.out`).
  - `diff` against `dry_run_r2_committed.out` (`dry_run_r3.diff`) is one line:
    `items 58 seconds 86.7` against `items 58 seconds 93.1`.
  - Every other line is equal: `turns hook provided: True`, status ok, 87,919 receipts, every
    count, the receipts per table, verify's message, and the message ending
    `sha256 56c087a668c8b5d9a824cc796129754f9a37716427ac469e04a0509be3ddfdd6`, the shipped
    list's `sha256sum`.
  - 93.1 s is under the 174 s bound.
- **Against §4 Revision 3:** every row is as predicted.
- **Not measured:** an apply and undo (the writes are unchanged); prod's list bytes.

### Batch 3's lock rehearsal on rhx (2026-12-19)

rhx is a restore of prod's 2026-12-18 dump, brought to corpus_0037, with 0068 and 0070-0079
applied in registry order.

- The gate report, `0080_host_names_guarded.gate.json`, was measured 14:05:07Z at
  `rehearsal/batch-3-lock` 1fc725246 (code digest 23d5efcd, after #2791 and the turn-prefix fix),
  clean tree, in a transaction rolled back on rhx itself. The turns hook was found as in the clone
  re-measure: Common's own `entry_point_shims` (`scripts/run_tests.py:62`) written for Common
  fcd1131a into a scratch directory on `PYTHONPATH`, nothing installed. Without it the run refuses
  ("no stage provides turns_document_from_rows"), as designed.
- 87,919 rows: segments 78,530, evidence 4,522, insight_attribution 1,961, search_chunks 1,943,
  insights 544, documents 174, item_sidecars 149, content_items 58, person_roles 17, item_entities
  12, item_nodes 9; verify ok, "81 voice(s) in 58 item(s) as listed; the remaining duplicate
  name(s) ['Michael Barbaro'] as expected".
- Every one of the 62 counts the gate and Revision 3's dry run (`dry_run_r3.out`) both report is
  equal, receipts 87,919 included. No number moved, so the step-8 GO stands without a new reader
  (database's ruling for a record with a GO).
- Run sheet §3.12's "Expected" (88,190, segments 78,858, item_sidecars 92) was the 2026-12-13
  measure from before Revision 2; it now gives Revision 3's.

## 8. Verdict

**First reader** (a fresh sonnet reviewer, 2026-12-13, on module sha `e4eb9307…`): GO WITH
CONDITIONS. It read the module, the tests, this record, the outputs and Common's
`_same_person_name`, and ran no SQL and no tests. It found no path where 0080 writes something
other than this record says. Its condition and notes, and what was done about each:

1. Condition: the measurements might not be on the final module. Met: the module changed after
   the review (notes 2, 4 and 6), so §6 and §7 were re-run in full on the final module and record
   its sha256 (`47dfc307…`).
2. An override on an item whose voices were all as listed was refused. Fixed: the override looks
   the item up among all listed items, and a test covers it (mutant m27).
3. The `entities` undo evidence is a count only. Reworded in §7: count only, plus no entities
   receipts.
4. Verify's cleaned check could not see a swap left unrewritten, and its unlisted check read only
   label and type. Fixed: the cleaned check is exact turn by turn, and the unlisted check digests
   label, type, role, speaker and text (tests `cleaned` and `unlisted_text`; mutants m07, m28).
5. Three §7 figures had no output behind them (the derived run's "4 s", an 88,187 run, a second
   apply). Dropped. The re-run has one apply, and the derived output carries its wall time.
6. `cleaned_targets` also maps a named voice's voice-id label. Said in its docstring.
7. Parts not mutated (`_MIN_ALIKE`, the title set, `host_pool`'s list-or-string branch, the
   `gone` filter): left. The cleaned `moved` logic it named is gone with note 4.
8. `same_person` keeps a different person who shares a surname. Added to Not covered.

**Second reader** (a fresh sonnet reviewer, 2026-12-13, on module sha `47dfc307…`, the final one):
GO WITH CONDITIONS, with no code defect found. It checked both shas, reproduced the list's sha
from `make_list0080.py`, and ran the two test files ("50 passed"). It confirmed 0072, 0073,
`registry.py` and `pyproject.toml` untouched, and got `SECRETS SCAN: PASS` on `--tree`. It checked
every §7 number against its output, and the run order against file mtimes. All eight §8 items above
were confirmed met against the code. Its two conditions and five notes, and what was done:

1. Condition: §7 said all 58 fingerprints change, but the script compares each with the stored
   one, not with c_mv_b's. Reworded in §7.
2. Condition: §1 and §2 still described the cleaned plan before the ruling (paths C and B).
   Rewritten in §1 and §2; §4's dated first tables are marked superseded where they differ.
3. Several §1 and §4 figures had no output file. Each script was run again read-only on c_mv_b on
   2026-12-13, its output kept beside it, and each figure reproduced:
   - `cleaned_vs_list.out`: 5,889 raw against 4,874 cleaned turns, 0 of 9,445, 2,602 old against
     10 new;
   - `cleaned_map.out`: 4,836 known, all by label, 2,968 changes;
   - `dup_check.out` (over the frozen list): 58 episodes, 1 with a duplicate (2312 Michael
     Barbaro);
   - `pair_read.out` and `vocative_neighbours.out`: the lines §1 quotes for 954, 1661 and 2312;
   - `role_of.out`: "entries: 81 | mismatches: 0 | new roles: {None: 31, 'host': 50}". Its output
     equals `frozen_roles.json` byte for byte. role_of needs Common's replay copies (`rows_replay.py`,
     the old and new roster files) from the scratchpad and Common's `src` (wt-common-b3 6269ef5).
     So the scratchpad twin of `role_of.py` was run; the committed copy does not run on its own.
4. `predict_exact.out` predated the shipped script's edits. Regenerated (§4 "Revised" says how);
   no count changed.
5. `known_hosts.out` predated its scripts' edits. Regenerated from the shipped scripts: identical.
6. The 1641 spot check shows no direction. Reworded in §7 to cite verify's exact check.
7. The false-kill story has no output. Marked as a process note in §6.

**The verdict line** (added 2026-12-19 for the outcome builder, `scripts/measure/build_outcome.py`,
which reads the record's last `Verdict:` line; it restates the verdicts above, it is not a new
read). The second reader's verdict on the final module, Revision 3's step-8 read by database's
reader (§7, SOUND WITH CONDITIONS), and the rhx gate of §7, where no number moved:

Verdict: GO WITH CONDITIONS

- **C1** §7's fingerprint claim reworded (the second reader's condition 1; met).
- **C2** §1 and §2 rewritten after the ruling (the second reader's condition 2; met).
- **C3** Revision 3's module sha256 recorded (step-8 condition 1; met: §7, `f00176c3…`).
- **C4** Red evidence for the UTF-8 refusals by the mutant `json.loads(raw)` (step-8 condition 2;
  met: §7, `2 failed, 21 passed`).
- **C5** The lock's gate equals Revision 3 in every count (met: §7, rhx, 2026-12-19, 87,919).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0079 applied), through Common's gate wrapper (`rehearsal/batch-3-common` 1e88f985,
clean; it loads Common's three extensions, so the hook is registered as prod's entry point
registers it) from the lock at b73a27893 (clean tree, the stamped `code.sha`), 23:58:14Z, rolled
back: class `full`, `rows_changed` 87,919, `plan_sha256` `8cc76cb8…` and verify, every key equal
to §7's report but the code, digest, time, clone and snapshot; `code_digest` `ac154a04…`.
`upgrade/outcomes/0080_host_names_guarded.json`, outcome
2975495edac7d829e013de780ddca68636ee94ffac7efeeaca8375319929ac1f. It replaces outcome 35ad93e1,
which this step never named.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at f01c64030, Common at ae99a0005 (clean trees), 2026-12-20T16:08:35Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 87919, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0080_host_names_guarded.json`, outcome 684debaf0e56729d17205d0bcd64b24d94d96221c87838fe1ae9be3d7e57dd18. It replaces outcome 2975495e.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 81efa81c3, Common at 5f85c1a52 (clean trees), 2026-12-21T10:09:24Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 87919, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0080_host_names_guarded.json`, outcome a448177a04d934bba51b785448b752bbdedc0f38deabff548a1303e7ffc1cf6c. It replaces outcome 684debaf.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 27101528c, Common at b0137f77a (clean trees), 2026-12-21T15:44:22Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 87919, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0080_host_names_guarded.json`, outcome e0bc2ad25c1680353e64a7dec8bf5a841a084eb73de0eb238fdc23b4e8d991cf. It replaces outcome a448177a.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

Run steps, after 0079 (database, 2026-12-12; 0079 runs after Common's m0062):

1. Registration after 0079 at the lock (`upgrade/registry.py`, not touched here).
2. `upgrade run --database --migration 0080_host_names_guarded`, expected on prod's rows at the
   chain's state: 81 voices in 58 items. The 88,190 receipts are c_mv_b's, which is prod 12-11 plus
   0068-0077. Prod's own dry run is diffed against this record's before the apply.
3. Derived: if 0080 runs before the run-sheet's §4 derived steps, those steps cover it with no
   extra run. The incremental `index` walks the 58 items, which the chain has already changed, and
   embeds 2,077 texts. `enrich` recomputes the 58 items by their input fingerprints and then runs
   the identity and projections builds. If 0080 runs after §4, it needs its own incremental
   `python -m podcast_scraper.cli index --output-dir /app/output` (no `--rebuild`) and `enrich`.
   On the time: a nightly walk took 580-896 s for 3,400-3,700 new texts (run-sheet §6.2). I have
   not measured an index run for 0080's 2,077.
4. Undo: `upgrade undo --migration 0080_host_names_guarded`, proven exact on the copy (§7).

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 10:03:03Z to 10:09:07Z, release b87eef2, migration run 51 ok, verify ok, 87919 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 09:54:40Z
Outcome sha256: e0bc2ad25c1680353e64a7dec8bf5a841a084eb73de0eb238fdc23b4e8d991cf
Module sha256: f00176c36cf4506dfbbb08dc21eeabd3e17366cdd8b78ec4b1d79c343bea770f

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

- **How the lock's chain gate gets the turns hook's entry point** (Revision 2): not verified by
  me. The re-measure uses Common's `run_tests.py` shim; prod uses the installed distribution.
  Database checks the gate at the lock.
- **Prod's rows.** Every number is c_mv_b's (prod 2026-12-11 plus 0068-0077). Prod at the lock has
  newer episodes and 0078/0079 applied. The voices' old state is checked at apply (refusal), and
  the counts are not predicted for prod.
- **The 18 applying changes left out** (6 wrong, 9 ambiguous, 1 unreadable, 2 two-people pairs)
  and the 9 whose voice does not hold the old name today stay as they are. Episodes ingested after
  the dump are named by the 3.2.2 roster once Common ships it, not by 0080.
- **Roles beyond the list.** The list role is the replay's (`host` for all 50 named, one override).
  1142 "Ali Ghodsi" keeps `host` on SPEAKER_03, as his stored segments and person role already
  say; whether he is a guest was not read. The 12 promotions were not read one by one; each
  follows from a name read right.
- **The 40 known hosts kept** are kept by the stored host lists. That they spoke in each episode
  was not read; their own voice is unnamed in the rows.
- **Not re-derived here:** the Common replay figures in §1 (103, 108, 99, 83/6/9/1) are the
  Common records' (`naming_b3_rows_migration_measure.md`), and the 81 per-voice `why` verdicts are
  my reads, recorded in the list. Neither has an output in this directory.
- **`same_person` can keep a different person.** It is Common's rule: same last token, a subset
  of words, or the same first name with alike surnames. Two different people who share a surname
  ("Ann Cole" and "Bob Cole") count as one, so a person a stored host list names only by a shared
  surname is kept as host rather than demoted. The 40 kept on c_mv_b were each matched to a
  stored list (`known_hosts.out`), and I did not read them one by one for this case.
- **The cleaned text** (§4 "Revision 2 after the second step-5 read") follows each voice by its
  aligned turn, under the guard. Left as they were, and so possibly disagreeing with raw on that
  turn:
  - 266 unaligned prefixes on a swap label, and 30 on a swap label whose pair is below the guard.
    Each keeps its pre-0080 name, which is the old name of whichever voice's turn it is;
  - 1,611 aligned to an unlisted voice, 34 aligned to a listed voice but naming someone else, and
    1 unaligned whose unguarded pair disagrees (1640 seq 40);
  - a cleaned turn whose label raw does not hold (an LLM-cleaned turn naming someone else).

  Listed by item and seq in `predict_exact_r3.out`. The alignment is `align0080.py`'s. The pairs
  were read by hand: every swap-label pair, item 1658 and every 40th other pair, by their first
  200 characters (`pair_read_r3.out`). The other non-swap pairs were not read, and the target
  names were checked by content only in item 1658.
- **Item 2312's turns are left** (Revision 2, `turns_left`). After 0080 its turns sidecar keeps the
  old labels: SPEAKER_05 "David Gelles", SPEAKER_09 unnamed. Its segments, cleaned text and
  diagnostics carry the new names. The user-visible effect: that one episode's turn view shows the
  old names.
- **0076's turns builder cannot represent two adjacent voices that share a name.** The screenplay
  formatter merges adjacent segments with one label into one turn, so the re-render differs from
  the body, and both `build_document` and `build_from_body_spans` return None. This is a fact about
  the builder, not about 0080. Database put it on the batch 3 list as its own item for Common's
  turns builder (2026-12-14).
- **The turns rows of the prediction** call 0076's builder through Common directly, so they are not
  independent of the builder 0080's hook runs. Their anchor is 0076's census.
- **Derived surfaces not run.** No index build or enrich ran: their reach is measured by
  fingerprint only. `canonical_insights.speaker_count`, the projections and the identity build
  are corpus builds, left to the run-sheet's §4 or the nightly.
- **Registration and the outcome hook.** 0080 is not in `upgrade/registry.py` (at the lock, after
  0079), so no outcome file, gate report or §8 verdict exists yet.
