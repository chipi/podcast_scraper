---
id: 0072_published_names_completed
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 20, database's queue, 2026-12-11)
touches:
  - src/podcast_scraper/upgrade/migrations/m0072_published_names_completed.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0072: 0049's reviewed speaker names, completed on rows (rebuild of withdrawn 0064)

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class. Every
section is filled before the step after it starts.

Number and version: id `0072_published_names_completed`, `to_version` 2.8.22, set by database on
2026-12-11 (2.8.19 and 2.8.20 are reserved for 0069 and 0070; 0073 to 0075 follow at 2.8.23 to
2.8.25). Batch 3 item 20, the operator's option (a): each still-needed withdrawn change is rebuilt as a
new rows migration from stored evidence, not a rerun of its file record. Registration waits for 0068
to land (the change gate refuses `upgrade/registry.py` while 0068's open record lists it).

## 1. Intake

- **What 0064 was.** Common's 0064 (9d1625f8, withdrawn 2026-12-10, never applied on prod: in
  neither prod ledger) copied 0049's list and verdicts for the 47 episodes 0049 left (54 voices) and
  wrote them on files. The operator ruled on 2026-12-02 that 0057 to 0062 and 0064 are not rerun.
- **The evidence.** 0049's final list, 610 entries (Common 186c247a,
  `stages/upgrade/lists/0049_published_names_corrected.json`), and its verdicts TSV (blind second
  reviews; per-line sha256). 0049's record says 672 in places: that was the first draft (eca59129),
  cut by second reviews to 640 (2afcdda8), 633 (2052ff4e) and 610 (186c247a, "0049 leaves the
  spelling of a name to the identity ledger"). Gate 7 and prod ran the 610-entry list (517 episodes
  targeted, 471 written, 46 refused). Both files are copied unchanged into
  `0072_published_names_completed/` (`0049_list.json`, file sha256 3640a0b1…; `0049_verdicts.tsv`,
  Common 165a4342, 616 lines, sha256 f8c13ede…). They belong together: the verdicts header's
  `list_sha256` 4d20b0a0… is `reviewer_verdicts.list_sha256` of the 610 entries, recomputed by
  `list_fingerprint.py`. Each of the 52 voices 0072 writes has its verdict line there
  (`pending_verdicts.tsv`: 43 `WRONG_PERSON`, the unnamings; 9 `CORRECT`, the namings and renames),
  for example "Hannah Fry" on 26e8d56c SPEAKER_00: "Hannah Fry is SPEAKER_01 [3] 'with me,
  Professor Hannah Fry'; SPEAKER_00 is the interviewee ... Demis Hassabis".
- **What prod holds today** (m0068_measure, prod's 2026-12-11 dump; database's census query,
  re-run by public read-only; scripts and outputs in `0072_published_names_completed/` beside this record): of the 610 voices, 543 hold the list's
  state, 52 in 46 episodes do not (43 unnamings, 7 renames, 2 namings), and 15 hold an identity
  ledger respelling of the list's name.
  - The 46 episodes are 0064's 47 (record 0059's 42 unblocked plus the 5 it refuses, Common
    9237d07 `0064_published_names_completed.md` §1) less cf679038, and the list names 52 voices in
    them; cf679038's two listed voices are the other 2 of 0064's 54 (`compare_0064.py`,
    `compare_0064.out`). Both already hold the list's state on rows: SPEAKER_00 unnamed (203
    segments), SPEAKER_01 "Chris Orenay" as listed (186), not 0057's respelling "Chris Odinet"
    that 0064's file dry run met (`cf679038.sql`, `cf679038.out`).
  - The 15 respellings ("Ara Karazan" stored as "Ara Kharazian", "Noah Krabitz" as "Noah Kravitz",
    ...) are as designed: 0041 writes the ledger's group spelling after 0049 (operator,
    2026-11-18). The rule 0072 runs: a voice is the ledger's respelling of its listed name when
    the entity `person_id(listed name)` exists and the published identity build's cluster holding
    it has the stored label as its `display_name`. 15 of 15 pass it (`resp_rule.py`,
    `resp_rule.out`); any other stored state refuses the run.
  - Every target name of the 9 namings and renames has a person entity already (by normalized
    label), so 0072 creates no entity.
  - **Which entries apply** is 0049's rule, restated whole in public (which cannot import Common):
    a rename or naming applies on `CORRECT` / `CORRECT_MISSPELLED`, an unnaming on `WRONG_PERSON`
    (Common m0035 `_reviewed`); an applying verdict whose basis is `undecidable` refuses the run
    (m0035 `_verdicts`); a swap group with a member not applied is dropped whole (m0037
    `_reviewed`); a two-voice swap that moves one person's name within itself applies although its
    unnaming is `CORRECT` (m0047 `_reviewed`, `moves_a_name_within_one_person`). On this list the
    last two layers decide nothing: 610 entries, 610 verdicts, every rename and naming `CORRECT`,
    every unnaming `WRONG_PERSON`, no `undecidable` basis, 20 directed swap links (one voice's old name is another's new
    name in the same episode, both directions, as m0037's `swap_groups` links them) whose members
    all apply (`verdict_layers.py`, `verdict_layers.out`;
    the step-6 tests exercise each layer).
  - **The run refuses** (nothing written): an entry with no verdict; an applying `undecidable`
    verdict; a chained rename in one item (`chain_check.out`: 0); a named target with no entity
    at `person_id(name)` (predictor: 9 of 9 have one); a listed voice in a state that is neither
    the list's, its pre-list state, nor the ledger's respelling; a raw or adfree segment with two
    turn prefixes; a quote that does not slice after the write in either coordinate system.

## 2. Outcome and baseline

Wanted: every one of the 610 listed voices holds the list's state on rows (its name, or none), in
every transcript variant, and every surface built from a voice's name agrees with it; the 558
already right are not touched.

Baseline: m0068_measure (prod's 2026-12-11 dump), `scoreboard_rows.sql` (the method's gating rows
restated over rows; provisional, Not covered), 37 s:

| Row | Definition (served podcast episodes) | Before |
| --- | --- | ---: |
| population | insights | 171,691 |
| S1 | hidden (`surfaceable` false), type `unknown` | 21,935 |
| S1n | first quote's segment carries a name, yet hidden as `unknown` or `unidentified` (by id: `s1n_ids.sql`, `s1n_ids.out`) | 7 |
| S1c | type person or none yet hidden, or type `unknown` yet not hidden (must be 0) | 0 |
| S2 | hidden, by type: unknown / unidentified / commercial | 21,935 / 15,452 / 124 |
| S12 | quotes whose `char_start:char_end` slice of the joined body is not their text | 0 |
| S3 | hidden `unidentified` insights whose first quote's voice holds at least 30% of the talk (diagnostics `talk_time_s`; `s3_rows.sql`, 0 population gap) | 10,183 |
| S6 / S7 (gold, by voice) | the listed voices 0072 writes that a gold set labels (`gold_check.py` over `naming_speakers_v1` dev_v1, val_v1, val_v2, val_v3: 17 of the 46 episodes, 22 voices): wrong person / correct / unnamed / gold not nameable | 16 / 0 / 2 / 4 |
| 0072's own | listed voices not in the list's state (census) | 52 of 610 |

S7 here is by voice, over the gold cases that fall in the 46 episodes, not the method's
insight-weighted corpus S7: the committed gold measure (Common `scripts/measure/gold_insights.py`)
reads a files corpus and has no rows mode. The insights per voice are in `per_voice.tsv`. Two S6
figures appear: this row's wrong-person count over the gold voices (`gold_check.py`), and §4's
row scored by the naming gate's own `outcome` and `SEVERITY` (`s6_gate.py`), which is the one the
method's S6 means.

## 3. Diagnosis: what a voice's name reaches on rows

Measured on the 46 episodes by `predict_0072.py` (`predict_0072.out`) and `kgp.sql`; code read in
this repo and in Common `wt-common-b3`. An earlier `reach.sql` tested only the newline form of a
turn prefix and found no cleaned prefix; it is withdrawn, and the predictor's counts replace it.

| Surface | Keyed by | What 0072 writes |
| --- | --- | --- |
| `segments` speaker columns (raw, adfree; cleaned has no voice ids) | document, seq; `voice_id` | 19,480 segments of the 52 voices (0064 predicted `segments_relabelled` 19,480): named, `speaker_label` the name, `speaker_role` as listed, `voice_type` NULL; unnamed, `speaker_label` NULL, `voice_type` `unknown`, role kept (as 0049 left its applied voices, §4); `speaker_id` by the GI rule (the one entity of that label among the item's quote speakers, else NULL) |
| `segments.text`, raw and adfree | document, seq | 862 segments (431 per variant) name the voice at a turn start (`document_cut.py`: the characters between two segments, a newline and `Name:`, belong to the next): the label becomes the new name, or the voice id when unnaming (what 0049 left on prod, `unnamed_text.out`: of its applied unnamed voices' 42,265 raw segments, 4,725 carry the voice id as a turn prefix and 0 the old name). No segment of a listed voice holds two turn prefixes (the predictor's refusal counter: 0); the migration refuses an item where one does |
| `segments.text`, cleaned | document, seq (no `voice_id`) | a cleaned turn's voice is known only by its label. Rule (database, 2026-12-11): (C) where the cleaned turn labels equal the raw ones in order, each cleaned turn takes its raw turn's voice exactly (8 items align; 7 of them have a prefix to rewrite, 41 prefixes); else (B) a label is rewritten only where no other voice keeps it after the change (3 items, 56 prefixes). 97 cleaned segments change, one prefix each, in 10 documents (7 + 3 items). 690 prefixes in 36 items are left naming an old label: their voice cannot be told from stored evidence (per item in `cleaned_left.tsv`). 0049's file rule (0023's `_cleaned`) renamed a label on every line even where another voice kept it; database ruled it out |
| `documents` | document_id | the 39 raw, 39 adfree and 10 cleaned documents whose text changes, in place, as a podcast's corrected transcript is (`corpus_writer.DOCUMENT_VERSIONS`, operator 2026-11-29): `version` + 1, `change_kind` `corrected`, `body_sha256` of the joined segments, `updated_at`. A document whose segments change only in their speaker columns keeps its version: its body is unchanged |
| `evidence` | document; seq + offset; `char_start`/`char_end` | every evidence row on rows is on the adfree variant (334,245 of 334,245, `census_rows.out`), so a quote is joined to its adfree segment. 2,924 quotes' `char_start`/`char_end` move; 73 have `start_seq` or `end_seq` in a rewritten segment (this record counts either end; 72 by `start_seq` alone), and 70 of them have a `start_offset` or `end_offset` past the rewritten prefix, which moves. Each offset is shifted by the rewritten prefixes before it; 2 quotes' own text reaches into a turn prefix and takes its new slice as text: 208972 begins `Mags McCarthy:`, and 135868 ends one character into the next turn's label (`taken\nA` becomes `taken\nS`). An item where any other quote's shifted slice is not its text is refused. `speaker_id`: the new person's entity (`person_id(name)`) for a named voice, NULL for an unnamed one (no placeholder: 0049's applied unnamed voices hold NULL) |
| `insights` | insight | for insights whose first supporting quote is the voice's: `speaker_voice_type`, `surfaceable` (false when unnamed, NULL when named), `routing_tag` and `salience` by Common `gi/pipeline.py:2226` `_apply_route_and_tag` (a function of `tier`, `grounded`, `surfaceable`; `TIER_FILLER` 0, `TIER_USEFUL` 2, `value_gate.py:34-36`), restated. It reads `surfaceable` as `props.get("surfaceable", True)`, so a NULL (a named voice) is True: the migration passes NULL as True, not as None, which `bool()` would make False and route `connect` (a step-6 test) |
| `insight_attribution` | insight, person | the attribution rule itself, `db.graph.first_speakers()` (the first current supporting quote, by `ord` then evidence id, whose speaker's canonical person has a shown label that is not raw; the expression `derive_attribution` uses, `corpus_attribution.py:40`), read for the 46 items after their evidence speakers are written, and the difference with the stored rows written through `Rows` (delete and insert, key `(insight_id, person_id)`) so undo restores it. `derive_attribution` itself is not called: it deletes and inserts with raw SQL, outside the receipts |
| `item_entities`, `item_nodes`, `person_roles` | item, entity | Common m0025 `_graph_people` (`:1191-1250`) adapted to rows, with one deliberate departure (a stale person is demoted, not removed, below): a named voice's person gets `contributes_to` with the voice's role (guest by default; a host is never demoted to guest), and its `person_roles` row; a person the list leaves on no voice loses its speaking role, keeping a `mentions` edge it has. On rows that is: its `contributes_to` row deleted, its host or guest `person_roles` row replaced by `mentioned`, its `item_nodes` row and `mentions` edge kept, which is how a mentioned person stands on rows today (1444846f's Tyler Cowen). This departs from the file rule, which drops the stale node and its edges unless the voice was renamed (`_edges_moved_off`): every one of the 5 is still mentioned in the episode (a `mentions` edge; Mags McCarthy also in 2 `insight_mentions`), so removing it would drop a true mention. The 5 such persons are all unnamings, and each keeps a `mentions` edge and a node (`stale_speakers.py`, `stale_speakers.out`). A named voice's person: `item_nodes` inserted when absent (next position, `props` `{"label": name}`), `person_roles` set to the role (a host is never demoted), `contributes_to` inserted when absent with `edge_props` `[{"role": role}]` and the item's `published_at` and `content_type`. Example 1444846f: SPEAKER_00 Julia Ioffe (host) becomes Tyler Cowen; Tyler Cowen goes from `mentioned` to host; Julia Ioffe stays on SPEAKER_01 (guest) |
| `item_sidecars` `speaker_diagnostics` | item | `voices[]`: `named`, `resolved_name`, `voice_type`, `role` for the voice |
| `content_items.type_attrs.speakers` | item | the roster entry of the voice (Common m0025 `_record_by_voice`, case-insensitive name match in place of its fuzzy one), with one departure found at the step-6 dry run: a named voice on an entry held under another name, beside voices the list leaves alone, leaves that entry and is placed on its own name's (an unplaced entry of that name takes it, else a new one). m0025 left it there, and 4 rosters would have named the old person for the voice (1444846f SPEAKER_00 under "Julia Ioffe", 7ce140c9 SPEAKER_02 under "A.J. Jacobs", e5b7caa6 SPEAKER_01 under "Adia Sowho", 49f5f343 SPEAKER_00 under "Frederic Besse"; `roster_cases.py`, `roster_cases.out`) |
| `content_items.updated_at` | item | stamped (readers key caches on it) |
| `search_chunks` | document; seq + offset | adfree only; a chunk is a segment range and its `speakers`, with no text column. 0072 writes: `start_offset`/`end_offset` of the 38 chunks with a boundary past a rewritten prefix in its segment (shifted as evidence's are), and `speakers` recomputed for every chunk of the 46 items, changing on 537, so every chunk row agrees with the segments at commit. 1,457 chunks lie in the 39 adfree documents whose text changes; 378 of them span a rewritten segment, so the text their range reads changes, and their vectors are re-embedded by the next index build (below) |
| `corpus_revision`, `corpus_migrations`, `migration_runs`, `migration_receipts` | the run | the framework's own writes in the apply's transaction (`upgrade/rows.py:1-10`): the revision + 1, the ledger and run rows, and one receipt (whole row before and after) per row 0072 writes, from which undo restores |
| `podcast_word_timings` | (item_id, document_id); `words` per segment | nothing: entries are `[start_ms, end_ms, word, p]` per segment, no character offsets and no labels, and no segment is added, removed or reordered |
| projections (`entity_item_counts`, `person_rankings`, `topic_speakers` (`projections.py:541`), `entity_weeks`) | build, entity | the projections build after the commit |
| `canonical_insights.speaker_count` | groupings build | Common's groupings build (`insight_stage/canonical_insights.py:354`, MiniLM and NLI over the whole corpus) has no per-item run; the count is stale until the next nightly groupings build, which the record's §6 checks |
| identity (`identity_*`, `entities.canonical_id`) | build | nothing: 0072 creates no entity and moves no member; the next identity build reads the new speakers |

The search index. Search chunks exist only on the adfree variant (132,010 of 132,010,
`census_rows.out`), so the raw
and cleaned text changes reach no index row. The adfree chunk's text is the joined segment text with
the label (`search/rows_source.py:185-215`; no `turn_text` call under `search/`), so the 46 items'
fingerprints change and the next incremental index build re-embeds their chunks only
(`search/two_tier_indexer.py:263-283`); the 2 rewritten quotes' vectors (kind `quote`) are stale
until then too. The fingerprint is per item over its documents' text, so the build re-embeds every
chunk of the 39 items whose adfree text changes: 1,457 chunks, of which 378 have new text, and the
2 quotes; the 7 items whose segments change only in their speaker columns keep their fingerprint
and are not re-embedded. The chunk rows themselves (offsets, `speakers`) are 0072's to write, not
the build's: only the vectors wait for it. Database's
condition (2026-12-11): the record shows, on the clone, that the build re-embeds exactly those and
nothing else.

## 4. Prediction

Dated: 2026-12-11T21:36

First dated 2026-12-11 (date only), accepted at step 5 that day. Revised 2026-12-11T21:36 UTC,
before the migration code and before any apply, from a read-only measurement
(`attribution_after.py`) made after the advisor's review of the code plan: the attribution row was the predictor's first-quote count (495 / 111 / 13);
the rule takes the first named quote, and its own count replaces it. The predictor's
`insight_attribution` counter is superseded by `attribution_after.out`. Later the same evening,
also before the code (21:41 UTC): §1's verdict-rule and refusal bullets and §3's row-level KG rule
were added; they change no count in this table. After the step-6 dry run on a clone of
m0068_measure (`dry_run_0072.py`, `dry_run_0072.out`; before any apply), the roster row changed:
its rule departs from m0025 for the 4 voices the dry run showed left under another person's
name, and its entries-dropped count is 3 entries, not the predictor's 4 voice counts. Every other
count in this table the dry run reproduced exactly; its first run missed the cleaned (C) count
(0 of 41) through a fault in the code (raw's turns read after raw was rewritten), fixed before the
run recorded there.

From `0072_published_names_completed/predict_0072.py` (one READ ONLY transaction on m0068_measure, code
independent of the migration's), over the 610-entry list (sha256
3d8c0f22aba8cd66c18f23cf96633c0b3b9e26c81e9ac8eab223a8164f1e31df). 0068 and 0071, applied before
0072 in the chain, write no column this reads (summaries in `type_attrs`, `sources.publisher_id`),
so the counts on the dump stand for the chain.

What an applied voice looks like is taken from the 543 that 0049 applied on prod
(`applied_shape2.sql`, `applied_shape2.out`): a named voice holds the name, `voice_type` NULL, the
list's role, and a `speaker_id` by the GI rule (45 of the 338 named and renamed hold none, where
the rule finds no single entity; 338 + 205 unnamed = 543); an unnamed one holds `speaker_label` NULL,
`voice_type` `unknown`, its role kept and no `speaker_id` (205 voices, 42,265 raw segments, all of
that shape), and its turn prefix in the text is the voice id (`unnamed_text.out`: 4,725 raw
segments carry `SPEAKER_nn:` for their own voice, 0 the old name; 3 more carry some other prefix).
§3's table is corrected to that: an unnamed voice's label is NULL, not the voice id, and its role
is kept.

| Count | Predicted |
| --- | ---: |
| 0072's own: listed voices not in the list's state | 52 to 0 |
| S1 / S2 unknown (+493, all "leaving a wrong name", by id in `insight_trades.tsv`) | 21,935 to 22,428 |
| S2 unidentified (-15, named by the list) / commercial | 15,452 to 15,437 / 124 |
| S3 (13 of the 15 shown-again insights are in it today; the 493 become `unknown`, not `unidentified`) | 10,183 to 10,170 |
| S6 / S7 by voice (gold): wrong person / correct / unnamed / gold not nameable | 16 / 0 / 2 / 4 to 0 / 4 / 14 / 4 |
| S6 with the naming gate's own scoring (`s6_gate.py`, `s6_gate.out`: Common `scripts/measure/naming_gate.py` `is_scored`, `outcome`, `SEVERITY`, per gold-labelled voice, stored name and role before, 0072's after): voices worse / better / same / not scored | 0 / 21 / 0 / 1 |
| S1n: 0072's 619 insights, computed by the predictor with the values 0072 writes (segment label, `speaker_voice_type`, `surfaceable`): in S1n before / after 0 / 0. The corpus's 7 are outside the 46 items, which 0072 does not write (`s1n_ids.out`: c9a0b23a SPEAKER_01 "William Dalrymple", insights 63251-63256, 63258; cause in Not covered) | 7 to 7 |
| S12, segment coordinates (`start_seq`/`start_offset` to `end_seq`/`end_offset`): computed before and after by the predictor over the 3,654 quotes in the 39 adfree documents whose text changes: quotes not their slice before / after (`predict_0072.out`, printed as 0) | 0 / 0 |
| S12, absolute coordinates (`char_start:char_end`): before, 0 corpus-wide (§2) and 0 over the 3,654 (printed as 0). After, by construction for 2 of the 3,654: the predictor shifts each quote's offsets by the rewritten prefixes before it (2,924 move) and compares the new slice with the quote's stored text; 3,652 equal it, and the 2 whose text reaches into a turn prefix (135868, 208972; the `problems` lines show the differing characters) are written with their new slice as text, which is what makes them slice. Not re-run corpus-wide after; no row outside the 46 items is written | 0 to 0 |
| S1c / population | 0 / 171,691, unchanged |
| voices written / unchanged (as listed) / unchanged (the ledger's respelling) / refused | 52 / 543 / 15 / 0 |
| episodes written | 46 |
| segments changed, raw / adfree (any speaker column) | 9,740 / 9,740 |
| of which `speaker_label` / `speaker_id` / `voice_type` / `speaker_role`, per variant | 9,740 / 9,740 / 8,164 / 1,577 |
| segments whose text is rewritten (a turn prefix), raw / adfree | 431 / 431 |
| cleaned turn prefixes rewritten: aligned by turn order (8 items align, 7 rewrite) / by a label no other voice keeps (3 items) | 41 / 56 |
| cleaned segments whose text changes (one prefix each) | 97 |
| cleaned turn prefixes left naming an old label (36 items; per item in `cleaned_left.tsv`) | 690 |
| documents corrected (version + 1, `corrected`), raw / adfree / cleaned | 39 / 39 / 10 |
| evidence whose `char_start`/`char_end` move | 2,924 |
| evidence with `start_seq` or `end_seq` in a rewritten segment / whose `start_offset` or `end_offset` moves | 73 / 70 |
| evidence whose text is rewritten (the quote reaches into a turn prefix: 135868, 208972) | 2 |
| evidence whose `speaker_id` changes | 1,218 |
| insights whose first quote is a listed voice's / `speaker_voice_type` and `surfaceable` change | 619 / 508 |
| insights `routing_tag` surface to connect / connect to surface | 493 / 15 |
| insights whose `salience` changes (the 0.1 surfaceability term) | 508 |
| `insight_attribution` rows removed / changed / added, by the rule itself over the 2,237 insights of the 46 items (`attribution_after.py`, `attribution_after.out`; the rule on today's speakers equals the stored rows for 2,237 of 2,237; 20 insights whose first quote's voice is unnamed keep a person through a later named quote) | 445 / 132 / 14 |
| insight trades, by id (`insight_trades.tsv`): shown to hidden `unknown`, "leaving a wrong name" (the 43 unnamed voices) / hidden `unidentified` to shown, named by the list | 493 / 15 |
| must not move: segments of unlisted voices; insights not first-quoted on a listed voice; any row outside the 46 items; S1n; S1c; S12 | 0 |
| KG persons added to the item / given a role (mentioned to host or guest) / stale speaker demoted to `mentioned` (its `contributes_to` removed where held: 4 of 5) | 4 / 5 / 5 |
| `contributes_to` added | 8 |
| diagnostics voices changed | 52 |
| roster: named voice on its new name's entry (5 by its voice list, 4 by a name entry in an older record with no voice lists) / unnamed voice removed from its entry / entries dropped (3 entries; the predictor counted 4, once per voice, and "Zhao Yang" on 1_272187 holds two) | 9 / 24 / 3 |
| search_chunks spanning a rewritten segment (the text their range reads changes) / whose `start_offset` or `end_offset` moves / whose `speakers` change | 378 / 38 / 537 |
| chunks the next index build re-embeds (every chunk of the 39 items whose adfree text changes) / elsewhere | 1,457 / 0 |
| quote vectors stale until the next build | 2 |
| quotes that do not slice after the write | 0 |

Against 0064's own file prediction on clone-m61 for the same voices (quoted from Common 9237d07
`docs/wip/changes/0064_published_names_completed.md` §4, lines 75-97; not re-run here):
`segments_relabelled` 19,480
(equal), `kg_persons_added` 4, `kg_roles_set` 5, `kg_persons_removed` 5, `diagnostics_voices_renamed`
52 and `insights_shown` 15 (equal); `voices_unnamed_from_entry` 20 plus `roster_entries_unnamed` 5
against 24 removed and 4 dropped here; `quotes_reattributed` 1,124 against 1,218; `insights_reattributed` 578 against 619. Why
those three differ is not known now: the file and rows surfaces are counted differently and the
causes are not measured. §6 explains each from the run's receipts.

Standing: a second apply writes nothing (52 unchanged become 610 unchanged); undo restores every
row from the receipts; after undo, the census gives 52 pending again.

Spot checks for the step-8 reader, each read from the rows after the apply:

1. 1444846f: SPEAKER_00 is Tyler Cowen, his `person_roles` row is host; Julia Ioffe stays on
   SPEAKER_01 as guest.
2. Quotes 135868 and 208972 slice to their new text; 208972 begins `SPEAKER_02:`.
3. 7ce140c9 SPEAKER_03 is Kevin Roose and its 13 connect-to-surface insights are shown.
4. The 5 "Luigi Zingales" unnamings: their insights are `unknown` and hidden; Luigi Zingales stays
   on the voices the list does not name.
5. One aligned cleaned item (C) reads its rewritten prefixes in its raw turn order; one (B) item
   with prefixes left matches its `cleaned_left.tsv` count.
6. 26e8d56c SPEAKER_00 ("Hannah Fry", the voice the verdict says is Demis Hassabis) is unnamed.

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

Reviewed by fresh readers (Sonnet), each reading cold: REVISE at the third, fourth and fifth
readings, each point fixed; ACCEPT at the sixth (2026-12-11). The step-6 revisions (attribution
row, verdict rule, refusals, KG row rule) were read again by two more fresh readers: REVISE (the
revision note's wording, the swap-link count), fixed; then ACCEPT (2026-12-11, 21:45 UTC).

- Every count in §4 equal, or the miss recorded with its cause before the verdict.
- `verify_rows`, in the apply's transaction, on the 46 items: every evidence row's text equals its
  `char_start:char_end` slice of the joined body and its segment-range slice; every corrected
  document's `body_sha256` is the sha256 of its joined segments; every listed voice holds the
  list's state in every variant; no segment of an unnamed listed voice names it at a turn start.
- Database's condition: on the clone, the next incremental index build re-embeds the 1,457
  transcript chunks of the 39 items whose adfree text changes and the 2 quotes, and nothing else
  (fingerprints changed for exactly those natural ids).
- The projections build after the commit records the corpus revision 0072 bumped.

### Acceptance of the `registry.py` revision

Dated: 2026-12-19T17:10Z

One fresh reader (sonnet reviewer, `Review budget: 8 minutes`) read this revision and 0068's,
0070's, 0071's, 0073's and 0075's in one pass: "RECORD 0072: accept". It confirmed the stored
outcome's digest `2caccc7b` and the closure claim (the parent package's `__init__.py:30`, a
`TYPE_CHECKING` import that `outcome_hook._imports` counts). Its note: lines 20 and 284 of this
record still say "Not registered" and that it waits for 0068; that is the earlier history and
revision 4 of 0068's record, not a contradiction.

## 6. Build

Built 2026-12-11:

- `src/podcast_scraper/upgrade/migrations/m0072_published_names_completed.py`; the list
  `upgrade/lists/0072_published_names_completed.json` (0049's 610 entries, only the `migration`
  field changed) and verdicts `upgrade/verdicts/0072_published_names_completed.tsv` (0049's at
  Common 165a4342, only the `# migration:` line changed). Not registered: `registry.py` is
  refused while 0068's record is open.
- Order, stated: the code was written before the scenario tests, not after as the method asks.
  The tests were written by a separate agent from the record's §1 and §3 rules, told not to
  change the module.
- Tests: `tests/unit/podcast_scraper/upgrade/test_m0072_published_names_completed.py` (44: the
  verdict layers, the prefix rewrite and offset shift, routing with a NULL `surfaceable`,
  diagnostics, the roster with its departure, the shipped list and verdicts) and
  `tests/integration/upgrade/test_m0072_published_names_completed.py` (14, Postgres: every
  surface of an apply, the attribution equal to `derive_attribution`'s, dry run writes nothing,
  undo restores every touched table, a second apply refused, cleaned (B), the ledger respelling,
  each refusal writing nothing, tier routing, a host kept host). `pytest` on both: "58 passed".
- The tests found one fault the record's rule forbids: a quote whose text was not its stored slice
  took the new slice as its text instead of refusing. Fixed: such a quote refuses the run (0 on
  prod's rows, the dry run below).
- Mutation run (`mutation_run.py`, `mutation_run.out`): 17 mutants, one per rule; 17 killed after
  a test was added for the one that survived first ("a host is never demoted").
- Dry run on `m0072_dry` (a clone of m0068_measure, prod's 2026-12-11 rows): status ok, verify ok,
  24,803 receipts, 46 items, 35 s (`dry_run_0072.out`, run on the final code). Every §4 count reproduced; the two misses
  on the way are in §4's revision note (a code fault in cleaned (C), fixed; the roster rule and
  count, revised).

## 7. Measure

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068, 0070 and 0071 applied in registry order, and 9b's registry in
place.

- The gate report, `0072_published_names_completed.gate.json`, was measured 11:17:47Z at
  `rehearsal/batch-3-lock` 83f202c5e on a clean tree, in a transaction rolled back on rhx itself.
  - `rows_changed` 24,803; verify ok, "52 voice(s) in 46 item(s) hold the list's state".
  - `applied_before`: 0055, 0063, 0066, 0068, 0070, 0071.
- Against §4, every count the run reports is equal:
  - voices written / as listed / respelled: 52 / 543 / 15; episodes 46;
  - segments changed 19,577 (9,740 raw + 9,740 adfree + 97 cleaned); text rewritten 862
    (431 + 431);
  - cleaned prefixes aligned / by label / left: 41 / 56 / 690; documents 88 (39 + 39 + 10);
  - evidence offsets moved 2,924, speaker changed 1,218, text rewritten 2;
  - insights changed 508; attribution removed / changed / added 445 / 132 / 14;
  - KG persons added 4, roles set 5, demoted 5, `contributes_to` added 8; diagnostics voices 52;
  - roster: on the new name 5 + 4 (name entries without voices), voices removed 24, entries
    dropped 3;
  - search_chunks offsets moved 38, speakers changed 537.
- Receipts by table: `segments` 19,577, `evidence` 3,231, `insight_attribution` 723,
  `search_chunks` 544, `insights` 508, `documents` 88, `content_items` 46, `item_sidecars` 46,
  `person_roles` 24, `item_entities` 12, `item_nodes` 4. The run sheet's §3.4 expectation (voices
  52, episodes 46, receipts 24,803, documents 39 / 39 / 10) is equal.
- **§4 rows the run does not report,** so "equal" above does not cover them: insights
  first-quoted on a listed voice 619; `routing_tag` 493 / 15; the per-column segment splits
  8,164 / 1,577; evidence reach 73 / 70; quotes that do not slice 0 (verify's slice check covers
  it in the transaction); S12 after; chunks spanning a rewritten segment 378; the 1,457 chunks
  and 2 quotes the index re-embeds; the whole scoreboard (S1, S2, S3, S6/S7, S1n, S1c,
  population: the gate has no rows scoreboard, "gated on the plan only"). They are checked by the
  step-8 spot checks where §4 lists one, the 1,457 and 2 at the lock (run sheet §4 step 1), and
  the rest not at all on rhx.
- **`person_roles` 24,** which §4 did not predict as rows: a role change is a delete and an
  insert (`m0072_published_names_completed.py:972-978`), a demotion the same (`:1029-1033`), and
  a person added gets one insert. 4 added (4) + 5 roles set (10) + 5 demoted (10) = 24, if none of
  the 5 demoted already held `mentioned`; the gate does not split it further.

## 8. Verdict

A fresh reader (sonnet reviewer, launched by Public, 3 minutes, 77k tokens) read this record,
the gate report of §7, the registry, run sheet §3.4 and §4, and the method's step 8.

- Its findings:
  - every count the gate reports equals §4; receipts by table sum to 24,803;
  - `applied_before` is consistent with the registry order (0066 is Common's);
  - `44 passed` on the unit tests; every refusal path has a test, the first two at the verdict
    loader, not as a whole-run "writes nothing";
  - database's §5 condition (the index re-embeds exactly 1,457 chunks and 2 quotes) is not shown
    anywhere, and had no owner or query;
  - run sheet §3.4 was stale on the headings and the index's place;
  - the gate does not fingerprint the verdicts TSV (`verdicts_sha256` null).

Verdict: GO WITH CONDITIONS

- **C1** Run sheet §3.4's two stale lines fixed (met: this commit).
- **C2** An owner, a query and a stop rule for §5's index condition at the lock (met: run sheet
  §4 step 1, "Owner and query"; the query is not yet run on any copy, see Not covered).
- **C3** §7 lists the §4 rows the gate does not report and explains `person_roles` 24 (met:
  §7).
- **C4** The integration tests run at 83f202c5e (met: `58 passed, 1 warning in 4.37s`, the 14
  integration and 44 unit tests, against a local Postgres 18 test database, 2026-12-19).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068, 0070 and 0071 applied) from the lock at 75d17111d (clean tree), 23:24:04Z, rolled back:
class `full`, `rows_changed` 24,803, `plan_sha256` `466ec418…` and verify, every key equal to §7's
report but the code, digest, time, clone and snapshot; `code_digest` `ac154a04…`.
`upgrade/outcomes/0072_published_names_completed.json`, outcome
ad91e5c82234f279581c29071d3da49706d40a8aab6716dbef62616e13dc04cb. It replaces outcome 4fd96f4f.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0072_published_names_completed` on the gate report of §7.
`upgrade/outcomes/0072_published_names_completed.json`, outcome 4fd96f4f230f4369ca072c7de84ab3570ef6bd64f62c2dea0abe1048699b3021. It is rebuilt at the
lock from the gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 02d18fe82 (clean trees), 2026-12-20T15:42:28Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 24803, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0072_published_names_completed.json`, outcome 534eb1bad2345ed3c457a618c0df4c5f70630978405a6274104542dcf17bc112. It replaces outcome ad91e5c8.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 30e020666 (clean trees), 2026-12-21T09:36:01Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 24803, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0072_published_names_completed.json`, outcome 25f4841edf4385c03b8137707393149d6c257df00fd5606f038cfc70f8e23a15. It replaces outcome 534eb1ba.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at d742cee47 (clean trees), 2026-12-21T15:15:56Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 24803, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0072_published_names_completed.json`, outcome 44bed415d1c7750922abc0491361e690ea6c7945e8adf19ea69327d06924c99c. It replaces outcome 25f4841e.

## 9. Operator review

Not started.

## 10. Before apply / deploy

Run sheet §3.4.

**The index's re-embed at the lock: a wrong prediction** (2026-12-20, run sheet §4 step 1 on rhx
`closelistening`, which had 0072 applied 2026-12-19 11:26Z and no embedding written between the
dump and the index).

- §3 and §4 predicted that the next index build re-embeds every chunk of the 39 items whose adfree
  text changes, 1,457, and the 2 rewritten quotes. That count came from the file build
  (`search/two_tier_indexer.py:263-283`): a changed fingerprint re-embeds the item. Prod's index
  is the rows build (`search/two_tier_rows.py`). It re-reads a changed item but embeds only a text
  that has no stored vector of the same `text_hash` (`db/embeddings.lookup_vectors`), so 1,457
  counted the 39 items' whole chunk sets, not what is embedded.
- **Measured:** 463 `transcript` rows of the 46 items were embedded again (all keys that existed
  before), 0 `quote` rows, and 2 new `kg_entity` keys. The record's 378 chunks with new text is
  not 463 either; the 537 chunks whose `speakers` change carry the label in their text (§3). Which
  chunks make the 463 is not reconciled.
- **The gate that replaces it** (database, 2026-12-20): completeness. Read-only in the lock image,
  the index's own `item_docs_from_rows` and `item_lookups` over the 46 items found 0 texts without
  a stored vector of their exact hash in every kind (`transcript` 0 of 1,739, `quote` 0 of
  4,238, `insight` 0 of 2,155, `kg_entity` 0 of 650, `kg_topic` 0 of 457, `summary` 0 of 371,
  title, description and `summary_short` 0 of 46 each), and each item's chunk ids equal its
  `search_chunks` rows. The 2 rewritten quotes' text equals a stored vector's, so "stale until
  then" (§3) did not hold either.

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 08:26:34Z to 08:28:38Z, release b87eef2, migration run 23 ok, verify ok, 24803 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: 44bed415d1c7750922abc0491361e690ea6c7945e8adf19ea69327d06924c99c
Module sha256: 533ef86cc70e32f81983dabef81020ceb3e828d5730568dbd1bdc742da8e4591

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
- **0072's completeness gate after the index** (section 10; `gate_0072_completeness.py`, run by
  prod read-only): `GATE0072 PASS`. Items 46 of 46, transcript chunk ids equal on 46 of 46, 0
  texts without a vector of their exact hash in every kind; the totals per kind equal rhx's of
  2026-12-20.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

## 12. Retrospective

Not started.

## Cross-change: 0072 and 0073

0072 leaves an unnamed voice's `speaker_label` NULL (the shape 0049 left on prod); 0073's rule then
gives every such segment its voice id. The registry applies them in order (2.8.22, then 2.8.23),
so the chain ends consistent; 0072 is left as it is (database, 2026-12-12).

## Not covered

- **Cleaned text left naming an old label:** 690 turn prefixes in 36 items, where the cleaned
  turns do not align with the raw ones and another voice keeps the label. Some are the kept voice's
  own lines (right), the rest the listed voice's (wrong); stored evidence cannot tell which. The
  cleaned variant is served only on an explicit `.cleaned.txt` request
  (`server/rows_transcript_files.py:54`) or a segment read that names it (`db/intents.py:1576`).
- **A label shared with an unlisted voice:** 571 raw and 571 adfree segments of voices the list
  does not name carry a listed old label in a turn prefix (`predict_0072.out`). They keep it: an
  unlisted voice is not 0072's to judge. The adfree ones feed search chunks, so search can still
  match an old name on those turns. The cleaned variant has no voice ids; its left prefixes are
  the 690 above.
- **Person rows are predicted by person, not by row:** 4 persons added to an item, 5 given a role,
  5 stale speakers demoted to `mentioned`, 8 `contributes_to` added. The row counts of `person_roles`,
  `item_entities` and `item_nodes` are read from the receipts at step 6, not predicted.
- **Projections are rebuilt, not predicted:** `topic_speakers`, `person_rankings`,
  `entity_item_counts` and `entity_weeks` come from the projections build after the commit; §6
  records that it ran on the corpus revision 0072 bumped, and not the size of their change.
- **S7 is by voice, over 22 gold voices in 17 of the 46 episodes,** not the insight-weighted corpus
  S7: the committed gold measure has no rows mode. S8 (undecidable): 7ce140c9 SPEAKER_02 goes from
  "A.J. Jacobs" to "Casey Newton" on a voice gold labels `unknown`, confidence low.
- **The (B) count assumes no chained rename in one item** (an old label X renamed to Y where Y is
  another listed voice's old label would be counted as left). None of the 9 new names is another
  listed voice's old name in the same item (`chain_check.py`, `chain_check.out`: 52 checked, 0
  chained); the migration
  refuses an item where one is.
- **Speech that names a person** mid-turn ("I'm Kevin Roose", 1294ea90 SPEAKER_02 segment 41) is
  left alone: only a turn prefix (`^Name:` or a newline and `Name:`) is rewritten, and verify checks
  only prefixes.
- **Stale until the next build:** the 46 items' transcript vectors and the 2 rewritten quotes'
  vectors (next incremental index build), and `canonical_insights.speaker_count` (next nightly
  groupings build). Neither is checked in this record. This line said "§6 checks both"; §6 is the
  build and holds no such check (corrected 2026-12-15, the lock run-sheet's §5 item 4). Where
  each is run: the incremental index is the lock run-sheet's §4 step 1, right after 0080; the
  groupings build is the first nightly. Database's §5 condition (the index build re-embeds
  exactly the 1,457 chunks of the 39 items and the 2 quotes, and nothing else) has no stored run
  here: it is still to be shown.
- **Named voices without a person link** corpus-wide (73,372 raw segments in 573 items with a name,
  no type and no `speaker_id`, `census_rows.out`) are the GI writer's rule, not a defect; noted
  because the plan once called them a finding. An earlier figure here (78,566 in 640) came from a
  query not stored and is withdrawn.
- **S1n's 7 are not 0072's:** c9a0b23a is not in 0049's list. Its SPEAKER_01 segments hold the
  label "William Dalrymple" with `voice_type` `unidentified` and a `speaker_id` (77 raw segments),
  and its 7 insights are `unidentified`, hidden, `connect` (`s1n_cause.sql`, `s1n_cause.out`). Why
  a named voice is typed `unidentified` there is not investigated; it is a separate change.
- **The rows scoreboard is provisional:** the committed scoreboard reads GI files only; §2's rows
  are restated over rows by `scoreboard_rows.sql`, which is not the committed command.
- **The GI and KG files on disk** keep the old names; a later file re-import of these 46 episodes
  would revert them. Rows are the corpus.
- **§5's index condition at the lock** (run sheet §4 step 1): the query counts new `embeddings`
  rows by `created_at`; whether a re-embedded text keeps an older `created_at` is not verified,
  and the query does not see those items' other kinds. Not run on any copy.
- **The gate does not fingerprint the verdicts TSV** (`verdicts_sha256` null); only the list's
  sha256 is in the run's message.

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `docs/wip/changes/0072_published_names_completed/0049_list.json`: sha256 `3640a0b1d69a9a79c8f5f7ec198f67de92529fa7ad759b5b159608e03fe10dc2`.
