---
id: 0073_voice_records_agree
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 20, database's queue, 2026-12-11)
touches:
  - src/podcast_scraper/upgrade/migrations/m0073_voice_records_agree.py
  - src/podcast_scraper/upgrade/lists/0073_voice_records_agree.json
  - src/podcast_scraper/upgrade/registry.py
---

# 0073: every record of a voice says the same thing on rows (rebuild of withdrawn 0057)

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class. Every
section is filled before the step after it starts.

Number and version: id `0073_voice_records_agree`, `to_version` 2.8.23, set by database on
2026-12-11. Batch 3 item 20, the operator's option (a): each still-needed withdrawn change is
rebuilt as a new rows migration from stored evidence, not a rerun of its file record. Registration
waits for 0068 to land (the change gate refuses `upgrade/registry.py` while 0068's open record
lists it). The work files are in [0073_voice_records_agree/](0073_voice_records_agree/).

## 1. Intake

- **What 0057 was.** Common's 0057 (`docs/wip/changes/0057_voice_records_agree.md` on
  batch-3/common, withdrawn 2026-12-10, never applied on prod: in neither prod ledger) made, per
  served episode and voice, the segments of both variants, the `speaker_diagnostics` voice and the
  record's `speakers` entry agree on the name and the type, with the type following the roster's
  rule (roster.py:1174, a named voice is `person`; :1186-1200, an unnamed one is commercial,
  cameo, unidentified or unknown). Its §3 authority, restated here unchanged: the segments' label
  is the name (every naming migration rewrote it, and the GI writer, turns and the player read
  it); a null label becomes the voice id (`label_for`); the type is the rule over the name; the
  diagnostics and the record follow.
- **The organisation unnamings: the operator's decision, carried to 0073 (database, 2026-12-12).**
  Quoted from 0057's record, lines 28-49:

  > The decision as recorded (database, 2026-11-29) is "the frozen list plus the 2 organisation
  > unnamings": "World Economic Forum" and "JPMorgan Chase". The census finds 3. The third is new:
  > "Wiz" (Curious Cases, "Making Waves", SPEAKER_03, 17 segments per variant). The corpus kind vote
  > calls all three organisations: Wiz 7:0, World Economic Forum 8:0, JPMorgan Chase 10:0. [...]
  > The blind reader, unlike for the other two, judged Wiz CORRECT: "My name is Wiz, but people
  > generally know me as Elizabeth at work" ([219s], a listener's letter). So for Wiz the writer's
  > rule and the review disagree. Whether a reviewed self-introduction outranks the corpus vote
  > belongs to the reviewed-names ADR [...]. Until then 0057 follows the writer.
  >
  > Operator decision 2026-11-30: go on the third organisation unnaming (Wiz). Given in the
  > operator's own words in database's session and relayed to this one by database; not given in
  > this session.

  The caveat carries: for Wiz the review and the writer's rule disagree, and the operator chose
  the writer's rule; the reviewed-names ADR may reverse it. Database's relay (2026-12-12): "0073
  is the same fix on the same data".
- **Two names 0057 sent to review.** Database (2026-12-12): a reviewer verdict is method; a fresh
  reviewer judged both from stored evidence (`reviewer_verdicts.md`): "David Clark)" becomes
  "David Clark" (item 1148), "Chris Orenay" becomes "Chris Odinet" (item 2893).
- **The writer is fixed; 0073 repairs rows written before it.** Common 1f4304be (2026-12-01, "a
  voice's type is decided on its final name": `types_follow_names`, run last in pipeline.py
  `_after_naming`) is on main and live since the cut-over (Ingestion, 2026-12-12). Ingestion's
  prod traces on c0069_base, by ingest day: rule breaks every day 11-25 to 12-08 (0 of 357
  episodes with a `types_follow_names` step), none on 12-10 (1 of 47 with the step) and 12-11 (2
  of 16). This record's own census by ingest month (`arrivals.out`) agrees: 0 breaks among the 63
  episodes ingested after the cut-over import. An earlier message of mine to ingestion said new
  runs keep adding disagreements; that was wrong after the cut-over.
- **0072 first.** 0072 (2.8.22) writes 52 voices' names on 46 episodes and leaves an unnamed voice
  with a NULL label; 0073's rule then gives it its voice id. 0068 and 0071 write no column 0073
  reads.

## 2. Outcome and baseline

Wanted: on every served podcast episode, every voice's raw and adfree segments, its diagnostics
voice and its record entry agree, and its type follows its name; the listed voices hold the
operator's and the reviewer's names.

Baseline: m0068_measure (prod's 2026-12-11 dump), `census.sql` (3 s, `census.out`): 3,842 served
episodes; voices with segments 18,502 raw, 18,321 adfree; 18,670 diagnostics voices; 5,702
voices placed in a record. Classes (voices / episodes; a voice can be in several):

| Class | Voices | Episodes |
| --- | ---: | ---: |
| B diagnostics voice, no segments in either variant (they stay: the writer lists every roster voice) | 168 | 135 |
| C raw and adfree labels differ (all raw null labels) | 20 | 19 |
| G null labels in raw | 730 | 586 |
| I diagnostics type is not the raw segments' | 909 | 747 |
| J named, typed non-person in the diagnostics | 443 | 397 |
| K unnamed, typed person in the diagnostics | 525 | 445 |
| L the record places a name the raw segments do not carry (Ron Alfa, 3687) | 1 | 1 |
| N a named label carrying a segment type (Dalrymple, 1403) | 1 | 1 |
| organisation labels on a voice (Wiz 35, World Economic Forum 2863, JPMorgan Chase 3481) | 3 | 3 |

Not a disagreement: 1,040 episodes keep the older record shape (no `voices`, no `placed`); their
names match the segment labels on 1,981 of 1,992 voices (`m_class.out`). Of the record mismatches
in today's shape (`per_voice.out`), 5 are named voices with no adfree segment (Kaiser Kuo twice,
Nisha Chital, Jonathan Wolf twice): the record is built from the analysis variant, so it rightly
does not place them (0057 §3 found the same). 0073 leaves them.

## 3. Diagnosis

- **Cause A, the writer** (0057 §3): the roster typed a voice before its last naming rungs. Fixed
  in Common 1f4304be (§1). The rows written before it carry the J and K classes.
- **Cause B, migrations** that rewrote one record of a voice and not the others: m0012:148,
  m0016:349, m0025:984 pop `speaker_label` and set the segment type without the diagnostics (the
  730 null labels); m0016 `_partial` typed segments `commercial` and left the diagnostics `unknown`
  (the 45).
- **What a label fix reaches on rows.** Segment text: no. A null-label segment's turn prefix is
  already its voice id where it has one (`body_check.out`: 9,775 adfree, 10,121 raw); 6 items
  carry a bare `SPEAKER:` prefix instead (`bare_speaker.out`: 59 raw, 57 adfree segments; Empire
  items 269, 295, 305, 306, 322 and METR 2113). Their text is left as stored (Not covered).
  Documents: no version moves (no text changes). `search_chunks.speakers`: the distinct
  `segments.speaker_id` of a range (`db/search_chunks_writer.py:16, :140`), not labels, so the
  rule changes no chunk. Insights: a segment typed `unknown` from an untyped voice-id label reads
  as `unknown` already (RFC-131 S3), so no insight moves under the rule; only the listed voices
  move insights (§4).
- **The listed voices** go through 0072's per-voice writer, which writes every surface built from
  a voice's name (0072 §3). 0073 adds one step 0072 refuses: a reviewed name with no person entity
  ("Chris Odinet") is minted as the importer mints it (`db/corpus_entities.py:57` `entity_row`,
  `canonical_id` its own id).

## 4. Prediction

Dated: 2026-12-12T00:40

From `predict.sql` (`predict.out`) and `predict_insights.sql` (`predict_insights.out`), SQL
independent of the migration's code, on m0068_measure.

| Count | Predicted |
| --- | ---: |
| listed voices written / refused | 7 / 0 |
| person entities minted | 1 ("Chris Odinet") |
| segments of the listed voices, raw / adfree | 504 / 480 |
| rule: segments given the voice id as label, raw / adfree | 89,304 / 85,679 |
| rule: segments typed `unknown`, raw / adfree | 5,194 / 5,181 |
| segment rows whose speaker columns differ after, raw / adfree | 94,939 / 91,277 |
| after: null labels on a voice / named labels carrying a type | 0 / 0 |
| diagnostics voices / files changed | 1,019 / 835 |
| of them person to unknown / unknown to person / unidentified to person / unknown to commercial / commercial to person / unidentified to unknown | 528 / 259 / 182 / 45 / 2 / 1 |
| diagnostics voices left disagreeing with their segments | 0 |
| insights first quoted on an organisation voice, shown to hidden `unknown` (2863: 16, 3481: 7) | 23 |
| insights first quoted on Dalrymple, hidden `unidentified` to shown person (63251-63258), S1n | 7 to 0 |
| insights first quoted on the renamed voices, type unchanged (1148: 4, 2893: 14) | 18 |
| insights first quoted on Ron Alfa's voice, unchanged hidden `unknown` | 3 |
| segment text, documents, chunks moved by the rule | 0 / 0 / 0 |

Rows added at step 5 (the acceptance read, below), each computed before any code:

| Count | Predicted |
| --- | ---: |
| diagnostics voices whose name changes and type does not (1,019 - 1,017 transitions): the two renames, 1148 and 2893 (by key in `diagnostics_voices.tsv`; the list of all 1,019 is that file) | 2 |
| insights first quoted on Wiz (item 35) | 0 |
| insights whose `speaker_voice_type` the rule moves (the rule writes no `insights` row; only the per-voice writer does, for the 7 listed voices) | 0 |
| records (`type_attrs.speakers`) changed: 1148 and 2893 (older shape: an entry for the new name appended, as 0072's `roster_after` does with no `voices` key), 3687 (Ron Alfa's entry, voices `SPEAKER_03` only, dropped); 35, 2863, 3481 unchanged (the organisations are in no entry); 1403 unchanged (Dalrymple already placed); the 5 ad-cut voices unchanged | 3 |
| `content_items` rows written (the 7 listed items: `updated_at`, plus the 3 records) | 7 |
| `entities`: inserted ("Chris Odinet") / updated (its `canonical_id`) / other entity rows | 1 / 1 / 0 |
| `evidence.speaker_id`: Chris Orenay to Chris Odinet (2893) / organisation voices (their quotes hold no person now: 2863 32, 3481 9 already none) | 28 / 0 |
| `insight_attribution`: Chris Orenay to Chris Odinet (2893) / elsewhere | 15 / 0 |
| `person_roles`: Chris Odinet inserted guest / Chris Orenay guest to mentioned / other | 1 / 1 / 0 |
| `item_entities` `contributes_to` inserted: Chris Odinet (2893) and William Dalrymple (1403, who has a host role and no edge today) | 2 |
| `item_nodes` inserted: Chris Odinet | 1 |
| segments whose text is rewritten (a listed voice's turn prefix), raw / adfree / cleaned, from `predict_text.sql` (`predict_text.out`): 35: 1/1/0, 1148: 12/12/0, 2863: 12/12/12, 2893: 18/18/33, 3481: 2/2/0 | 45 / 45 / 45 |
| documents corrected (version + 1): raw / adfree / cleaned (items with a rewritten segment in that variant) | 5 / 5 / 2 |
| evidence rows on or after the first rewritten adfree segment (an upper bound on offsets that move: 35 89, 1148 9, 2863 82, 2893 87, 3481 9) | at most 276 |
| `search_chunks`: rows the rule writes / chunks whose `speakers` change (2893: the 30 chunks holding Chris Orenay's segments, his entity to Chris Odinet's) / chunks with a boundary in a segment whose prefix is rewritten, offsets that may move (1148 2, 2863 1, 2893 3), from `predict_chunks.sql` (`predict_chunks.out`) | 0 / 30 / at most 6 |

Not moved, as integers: `search_chunks` by the rule 0; document versions by the rule 0; the 168
diagnostics voices with no segments 0; the 1,040 older-shape records 0 (outside 1148, 2893); the 6
bare-`SPEAKER:` items' text (59 raw, 57 adfree segments) 0.

Step-8 spot checks: items 1148 and 2893 read "David Clark" and "Chris Odinet" in segments, the
diagnostics voice and the record, and their insights keep their type; item 35's voice reads
`SPEAKER_03`, `unknown`; item 3481 shows no "JPMorgan Chase" speaker; item 1403 Dalrymple has no
segment type and the 7 insights are shown; one null-label episode has equal raw and adfree labels
and no NULL; one older-shape record is unchanged.

### Revision: `registry.py` registers 0082

Dated: 2026-12-19T17:07Z

`upgrade/registry.py` is a path this record lists, so registering 0082 is a revision of it (0068's
record, revision 5, carries the change). `registry.py` gains the import
`m0082_adfree_cut_on_rows.AdfreeCutOnRowsMigration` and one entry after
`BridgeIdsOnTheirRowsMigration()`; no other line.

- **This migration's module, list and plan do not change:** no line of its file, its list or its
  plan inputs is touched, and its behaviour is not (the registry only names classes).
- **Its code digest does change.** `upgrade.registry` is in every migration's import closure here
  (`outcome_hook.module_closure`: 597 modules, `podcast_scraper.upgrade.registry` among them), so
  any edit to `registry.py` moves the one digest they share (now `23d5efcd5d88`, the same for
  0068 and 0070 to 0081). Its shipped outcome (code digest `2caccc7b…`) is already stale against
  the tree (`23d5efcd5d88`) and stays so; it is rebuilt on the chain
  at the lock (run sheet §2 item 3), as revision 4 of 0068's record already says.
- **Must not move:** this record's gate integers, the order of the registered ids.

## 5. Acceptance

A fresh agent (sonnet reviewer, 2026-12-12, given §1-§4, `predict*.sql`/`.out`, `census.out`,
the method's §4a; no SQL) answered "Acceptance: rows to add (7)": the transitions' sum against
1,019; the record entries; Wiz's insights; the entity and per-table rows; the rule's insight moves
by identity; the voice-key lists; the not-moved integers; and the step-8 spot checks. Each is
added above, the chunk rows from `predict_chunks.sql`.

### Acceptance of the `registry.py` revision

Dated: 2026-12-19T17:10Z

One fresh reader (sonnet reviewer, `Review budget: 8 minutes`) read this revision and 0068's,
0070's, 0071's, 0072's and 0075's in one pass: "RECORD 0073: accept". It confirmed the stored
outcome's digest `2caccc7b` and the closure claim (the parent package's `__init__.py:30`, a
`TYPE_CHECKING` import that `outcome_hook._imports` counts). Its note: line 20 says the code waits
for 0068 to land, the same earlier history as in 0072.

## 6. Build

Scenario tests, written before the migration (first run: ImportError, the module absent):

- `tests/integration/upgrade/test_m0073_voice_records_agree.py` (8): one episode with a voice in
  each census class (J, K, an untyped voice-id label, m0016's commercial, a voice with no
  segments), an organisation to unname and a reviewed rename whose name has no entity. Apply:
  every record of every voice agrees; the organisation's quote still slices after its prefix is
  rewritten and its insight is hidden `unknown`; the new name is minted as its own canonical; the
  record follows the segments; a dry run writes nothing; undo restores every touched table
  exactly; a listed voice in another state is refused and writes nothing; an entry without an
  authority is refused.
- `tests/unit/podcast_scraper/upgrade/test_m0073_voice_records_agree.py` (5): `voice_state` and
  `diagnostics_agreed` alone, including segments that disagree among themselves (left to a reader)
  and a diagnostics voice with no segments (unchanged).

Code: `upgrade/migrations/m0073_voice_records_agree.py` and its list
`upgrade/lists/0073_voice_records_agree.json` (7 entries, each with its authority). The listed
voices go through `m0072._ItemWrite` unchanged; 0073 adds the entity mint, the rule's segment
pass, and the diagnostics pass.

One test expectation was mine and wrong: the dry-run test first expected 2 labels set to the voice
id and the run gave 4. The 4 is right: an unnamed listed voice is left with a NULL label by the
per-voice writer (0072's shape) and the rule then labels it, in both variants.

Results: `pytest tests/integration/upgrade/test_m0073_voice_records_agree.py` "8 passed";
`pytest tests/unit/podcast_scraper/upgrade/test_m0073_voice_records_agree.py` "5 passed".

Dry run on `c0073_dry`, a `TEMPLATE` clone of m0068_measure, 2026-12-12 (`dry_run_0073.py`,
`dry_run_0073.out`): status ok, verify ok ("the rule holds on every served episode; 7 listed
voice(s) as listed"), 185 s, 187,974 receipts, 1,000 items. Against §4:

| Count | Predicted | Dry run |
| --- | ---: | ---: |
| listed voices / entities minted | 7 / 1 | 7 / 1 |
| segments typed `unknown` by the rule | 10,375 | 10,375 |
| segments labelled with the voice id | 174,983 by the rule | 175,381 |
| diagnostics voices agreed by the rule + by the per-voice writer's renames / files | 1,019 / 835 | 1,017 + 2 / 835 |
| segments whose text is rewritten, raw + adfree / cleaned | 90 / 45 | 90 / 45 |
| documents corrected | 12 | 12 |
| evidence offsets moved (bound) / speakers changed | at most 276 / 28 | 189 / 28 |
| insights changed / attribution changed | 30 / 15 | 30 / 15 |
| records changed / an entry dropped (Ron Alfa) | 3 / 1 | 3 / 1 |
| `person_roles` demoted / persons added / `contributes_to` added / `item_nodes` | 1 / 1 / 2 / 1 | 1 / 1 / 2 / 1 |
| chunks whose `speakers` change / offsets moved (bound) | 30 / at most 6 | 46 / 2 |

The two differences, recounted on m0068_measure (`dry_run_check.sql`, `.out`):

- Labels: the rule's 174,983 plus the 398 segments of the 4 unnamed listed voices, which 0072's
  per-voice writer leaves with a NULL label and the rule then labels: 175,381, exact. §4 did not
  count those 398 under this row.
- Chunks: 16 in 1148 and 30 in 2893, 46, exact. §4's chunk predictor counted only segments whose
  `speaker_id` was not NULL before; David Clark's segments in 1148 held none, and the per-voice
  writer gives them his entity. The predictor was wrong, not the migration.

Cleaned turn prefixes the per-voice writer leaves naming an old label (its rule B, 0072 §3): 9,
not predicted in §4.

**Corrected 2026-12-12 (Dated: 2026-12-12T09:10; ingestion's lock-rehearsal finding).** §4's
prediction and the dry run above are both on the state **without 0072**: the prediction ran on
m0068_measure, and the dry run is `c0073_dry`'s run 23 (00:30:07Z), before run 24, 0072's apply
(00:32:58Z). I wrote "0072 applied" for it, and the run-sheet carried that; it was false. Prod runs
0073 after 0072 (registry order), so the integers to expect are run 25's, 0073's apply after 0072
(`after_0072.sql`, `after_0072.out`): status ok, verify ok, 203,281 receipts, 1,032 items. By table:
segments 202,055, item_sidecars 877, evidence 217, search_chunks 46, insights 30,
insight_attribution 30, documents 12, content_items 7, person_roles 3, item_entities 2, item_nodes 1,
entities 1. Its message: 190,651 segment labels set to the voice id, 10,375 typed `unknown`, 1,062
diagnostics voices in 872 files agreed. Ingestion's rehearsal (a fresh TEMPLATE of m0068_measure
with 0068, 0070, 0071 and 0072 applied) gives the same receipts by table.

The labels split exactly: 175,381 were NULL before the chain (the dry run's figure) and 15,270 are
segments run 24 (0072) set to NULL, which 0073's rule then labels. The 43 more diagnostics voices
(1,062 against 1,019) and 37 more files are not split here: I believe they are the same unnamed
voices' diagnostics, and have not run the check.

## 7. Measure

On `c0073_dry` after 0072: run 25 above (203,281 receipts, verify ok). The undo of run 25 and the
measurement on the fresh dump are not done here; the lock's rehearsal runs the chain in order.

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068, 0070, 0071 and 0072 applied in registry order.

- The gate report, `0073_voice_records_agree.gate.json`, was measured 11:31:26Z at
  `rehearsal/batch-3-lock` 08edd17c0 on a clean tree, in a transaction rolled back on rhx itself.
  - `rows_changed` 203,281; verify ok, "the rule holds on every served episode; 7 listed
    voice(s) as listed".
  - `applied_before`: 0055, 0063, 0066, 0068, 0070, 0071, 0072.
- Receipts by table equal run 25 and run sheet §3.5 table by table: `segments` 202,055,
  `item_sidecars` 877, `evidence` 217, `search_chunks` 46, `insights` 30,
  `insight_attribution` 30, `documents` 12, `content_items` 7, `person_roles` 3,
  `item_entities` 2, `item_nodes` 1, `entities` 1.
- Counts: 7 listed voices, 1 entity minted, 190,651 labels set to the voice id, 10,375 typed
  `unknown`; segments changed 1,029, text rewritten 90; diagnostics voices agreed 1,062 in 872
  files, 5 changed; documents corrected 12; evidence offsets moved 189, speaker changed 28;
  insights changed 30, attribution changed 15.
- prod's 2026-12-18 data gives the same integers as c0073_dry (prod's 2026-12-11 rows): no
  served episode those rules read changed between the two dumps, as far as these counts show.
- **The 43 more diagnostics voices and 37 more files than §4** (1,062 / 872 against 1,019 /
  835), split 2026-12-19 from the gate's plan (one entry per item, by natural id) against §4's
  `diagnostics_voices.tsv` (835 items) and 0072's gate plan (46 items), with rhx's
  `content_items` for the id map:
  - all 835 predicted items are among the gate's 872;
  - the 37 more are 37 of 0072's 46 items, and none is outside them. 0072 sets the unnamed
    voices' labels to NULL (Cross-change below), so their diagnostics disagree with the rule
    only after 0072, and §4 was predicted before it;
  - the 43 voices are in those 37 items if the 835 still give §4's 1,019; the plan carries no
    per-voice count, so that is not shown.
- **Receipts against §4's change counts:** `person_roles` 3 for 1 person added (1 insert) and 1
  demoted (a delete and an insert); `insight_attribution` 30 for 15 rows changed (a delete and
  an insert each).
- **The search index:** 0073's five items whose adfree text changes (35, 1148, 2863, 2893,
  3481: `1_2766026`, `6eb845ef…`, `cf679038…`, `https://feedhost.fm/cefd570ee736`,
  `urn:bbc:podcast:m0032qlc`) are none of 0072's 46, so the lock-time check of 0072's re-embeds
  (run sheet §4 step 1) does not count them. Their chunk count is not measured.

## 8. Verdict

A fresh reader (sonnet reviewer, launched by Public, 3 minutes, 95k tokens) read this record,
the gate report of §7, the migration from line 95, the registry, run sheet §3.5 to §3.8, §4
and §5, and the method's step 8.

- Its findings:
  - receipts by table sum to 203,281 and equal run 25 and §3.5 table by table;
  - the labels (+15,668) and chunks (+16) against §4 are explained in §6; the 43 voices and 37
    files were not (split above);
  - `applied_before` is a prefix of the registry order;
  - `13 passed` on the module's 5 unit and 8 integration tests;
  - no test drives a verify failure in any of its five branches, a voice listed twice, or an
    item not served;
  - undo and a second apply are not recorded on prod's data;
  - the 43 bodies 0073 leaves out of step had no owner or date ("with Public", in Public's own
    record);
  - its after-state read of changed voices was 0: it had no database access.

Verdict: GO WITH CONDITIONS

- **C1** The 43 voices and 37 files split (met in part, §7: the 37 files are 37 of 0072's
  items; the 43 voices' split by item is not shown).
- **C2** Undo and a second apply recorded on rhx (met 2026-12-19, image
  `rhx-lock-common:c5dfd64-a68ea65`, the outcome below):
  - dry run 33 and apply 34: ok, 203,281 receipts, 1,032 items, verify ok;
  - a second `upgrade run` reaches the next pending migration, not 0073, and is refused there
    (exit 3, "0074_quotes_inside_one_turn: no shipped outcome"); no run is written (the last run
    stays 34). The CLI has no way to name an applied migration; the "applied already" refusal
    is the integration test's;
  - undo, run 35: ok, 203,281 receipts;
  - apply again, run 36: ok, 203,281 receipts, verify ok;
  - runs 34 and 36 compared table by table as multisets of `(table, key, before, after)` on rhx:
    all 12 tables equal once the minted entity's id (`person:chris-odinet`, 1380683 in run 34,
    1380684 in run 36: the undo deletes it and the apply mints it again) and today's `*_at`
    write times are masked. The `before` values being equal shows the undo restored every
    touched row to its state before run 34.
  - A first comparison ordered by key alone differed: 0073 writes some segments twice in a run
    (receipt seq 2 and 2018 for one key), so that ordering paired them arbitrarily.
- **C3** 0073's index items in run sheet §4 step 1 and compared with 0072's 46 (met: §7 and the
  run sheet; disjoint).
- **C4** An owner and a date for the 43 out-of-step bodies (met: Public reads them on rhx right
  after 0076 applies in this rehearsal, 2026-12-19: the served transcript view and segment
  labels of each; run sheet §3.5).
  - **Read on rhx, 2026-12-19, after 0076 (run 48), read-only SQL over the 43 items** (0076's
    `from_body_spans` list):
    - every segment that opens with a printed name (`Name:`) carries that name as its label:
      1,826 in raw and 1,826 in adfree, 0 differ;
    - 6,712 segments in raw and 6,712 in adfree open with no printed name and sit under a printed
      name that is not their own label, in all 43 items. These are the second voice's lines that
      0073 relabelled without a turn break: the stored text shows them under the first voice's
      name;
    - corpus-wide the same shape is in 96 of 3,958 served items (raw: 14,293 segments); the
      other 53 items predate 0073 and are not this record's.
  - What a reader sees: a reader of segment rows (`server/segments_view.py` reads
    `speaker_label` and `speaker_id`) shows each segment's own voice; a reader of the joined text
    shows those lines under the other name. Which served surfaces read the joined text (the
    transcript download, snippets) is not checked here. Reported to database; no fix is in this
    record.

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0072 applied) from the lock at a3b2f5998 (clean tree), 23:29:26Z, rolled back:
class `full`, `rows_changed` 203,281, `plan_sha256` `52909f23…` and verify, every key equal to
§7's report but the code, digest, time, clone and snapshot; `code_digest` `ac154a04…`.
`upgrade/outcomes/0073_voice_records_agree.json`, outcome
6d2cc09e397570c6864c2416832df5a4e85f2e3f7e8ed4435186eedd8c39c20e. It replaces outcome 192a923b.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0073_voice_records_agree` on the gate report of §7. `upgrade/outcomes/0073_voice_records_agree.json`,
outcome 192a923bfb0570fbf1221ea5888abea1160a1f24cd52bf6ae1a8c49f6a782f8f. It is rebuilt at the lock from the gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 834e55742 (clean trees), 2026-12-20T15:47:12Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 203281, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0073_voice_records_agree.json`, outcome f80682b857ce210b25a20834110701ddc047785a66390cc21dbac0c97cced947. It replaces outcome 6d2cc09e.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 721f4084f (clean trees), 2026-12-21T09:41:34Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 203281, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0073_voice_records_agree.json`, outcome 09cc2ba01ee49e1a45eb37a44498f962a96ad41bb6f3cc3e69d2b8da9419f232. It replaces outcome f80682b8.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 5531534f3 (clean trees), 2026-12-21T15:20:32Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 203281, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0073_voice_records_agree.json`, outcome bbe5b6a2e8a2e7df78065320661245c0a8f4c682ff33676309602dc52b0f278d. It replaces outcome 09cc2ba0.

## Derived surfaces

Added 2026-12-15 (the lock run-sheet's §5 item 5: this record had no such section). From §3, §4
and the code at batch-3/public; no clone run was made for this section.

| Surface | What 0073 changes there | Refreshed by |
| --- | --- | --- |
| Served segment and graph views (`server/segments_view.py`, `server/kg_view.py` read `speaker_label`) | the rule's labels and types (94,939 raw, 91,277 adfree rows) and the 7 listed voices | nothing: they read the rows at request time |
| `item_sidecars` `speaker_diagnostics` | 835 files, 1,019 voices | 0073 writes them itself |
| `search_chunks` rows | 2893's 30 chunks' `speakers`, and offsets past a rewritten prefix | 0073 writes them itself |
| Search vectors (the index fingerprint hashes each row's id and text only, `search/two_tier_indexer.py:263-281`) | the rule moves no text, so no item's fingerprint; the listed voices rewrite 45 raw, 45 adfree and 45 cleaned turn prefixes in items 35, 1148, 2863, 2893 and 3481, so those 5 items' adfree text and fingerprints change | the incremental index (lock run-sheet §4 step 1), which re-embeds every chunk of those 5 items; how many chunks that is was not counted |
| Enrichment inputs (`enrichment/staleness.py:98-119`, the GI and KG docs built from rows) | the 7 listed items: insights, `evidence.speaker_id` (28 rows) and `insight_attribution` (15). The rule's label-only rows: `enrichment/rows_inputs.py` reads no `speaker_label` or `voice_type`, so from the code those items' fingerprints do not move; not measured | §4 step 2's `enrich --only` run, by fingerprint |
| Projections (`topic_speakers`, `person_rankings`, `entity_item_counts`, `entity_weeks`) | `person_roles` (Chris Odinet guest, Chris Orenay to mentioned), `item_entities` (2 `contributes_to`), `item_nodes` (1) | the projections build inside §4 step 2 |
| Identity (`identity_*`, `entities.canonical_id`) | 1 entity minted, "Chris Odinet", its own canonical | the identity build inside §4 step 2 |
| `canonical_insights.speaker_count` | the insights of the 7 listed items whose speaker moves | the first nightly groupings build (no per-item run) |
| Caches keyed on `content_items.updated_at` | 7 items stamped | the next read |

Not settled here: the 43 bodies left out of step with their segments (lock run-sheet §3.5, the
0076 record §6), where 0073 relabels one of two voices that shared a name without adding the turn
break. Whether that shows in the transcript view, search snippets or evidence offsets is with
Public and is not checked in this record.

## Cross-change: 0072 and 0073

0072 leaves an unnamed voice's `speaker_label` NULL (the shape 0049 left on prod); 0073's rule then
gives every such segment its voice id. The registry applies them in order (2.8.22, then 2.8.23),
so the chain ends consistent; 0072 is left as it is (database, 2026-12-12).

## 10. Before apply / deploy

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 08:41:47Z to 08:54:31Z, release b87eef2, migration run 26 ok, verify ok, 203281 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: bbe5b6a2e8a2e7df78065320661245c0a8f4c682ff33676309602dc52b0f278d
Module sha256: 2fb3e38ca2ab67791db5ca1ef65ffca014b705c08c0bcac5a26bafd0c1ad280f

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

## Not covered

- The 6 items with a bare `SPEAKER:` turn prefix: the label becomes the voice id, the text still
  says `SPEAKER:`. Rewriting it changes document text and quote offsets; not decided.
- The older record shape (1,040 episodes) is not rebuilt: 0057 §3 found a wholesale rebuild
  changes 1,579 records for reasons that are not this change's.
- The 5 ad-cut named voices stay unplaced in the record.
- The diagnostics `role` and `source` beyond the rule in the migration's docstring are not
  measured here.

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `src/podcast_scraper/upgrade/outcomes/0073_voice_records_agree.json`: sha256 `03728cc604b11eac3b9eb50a5897b8412398631e5a970842dc965ae6695420f6`.
