---
id: 0092_quote_speakers_attributed_again
class: full
status: open
issue: none (the operator's decision, 2026-12-26, through the database session; batch 4 item A16 4e (a))
touches:
  - src/podcast_scraper/upgrade/migrations/m0092_quote_speakers_attributed_again.py
  - src/podcast_scraper/upgrade/lists/0092_quote_speakers_attributed_again.json
---

# 0092: one feed's quotes take the speaker GI's own rule gives them today, by a measured list

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change would write `evidence.speaker_id`, `segments.speaker_id` and the rows
derived from them, which a listener sees (a quote's speaker, an insight's attribution, a
transcript turn's person, a search hit's speakers). The gate report decides the class at step 7.

Status: §1 to §6 are filled; 0092 is not registered yet, and the replay script's Common commit
is to come (§6).

## 1. Intake

- The defect. In 35 served items of one feed (source 11 on `rhx_clone_rebuild4`), no quote is
  credited to anyone (`evidence.speaker_id` NULL on every row). Yet the stored adfree text carries a
  line-start `Name:` turn marker for each named voice, and the item's roster names those people.
  The 35 items' GI files came from runs dated 2026-08 and 2026-09 (ingestion session, 2026-12-26:
  `q4e_87c.py`, `q4e_s11.py`, `q4e_s11b.py`, read against prod's GI copy `prod-gi-20261225`, which
  Infra deleted later that day on the operator's go). The run dates of the feed's credited items
  were not tabulated, and with the copy gone they cannot be now.
- GI's rule today. Common `stages/gi/speakers.py` `attribute_quote_speakers` (:189-:231, read at
  52ac36d0) credits a quote to the person named by the last line-start marker before it, when that
  name is one of the roster's hosts or guests (`_detected_person_lookup`, `build_named_turns`). The
  roster is `content.speakers`, through `edges_cli._speaker_infos` and
  `speaker_stage/record._speaker_lists_for_graph` (`edges_cli.py:422-:423`). There is no LLM and no
  model.
- The operator's decision (2026-12-26, through the database session): re-run GI's deterministic
  attribution for these items, ladder rung 4. First list, read-only, which quotes it would credit
  and to whom. Then a reader checks a sample against the stored text. If the reader agrees, a rows
  migration applies exactly that list, with receipts and undo.
- Reading list:
  - `docs/guides/CORPUS_CHANGE_METHOD.md`;
  - the 0083 record (a measured list over `segments.speaker_id`, `search_chunks.speakers`,
    receipts);
  - the 0072 record and `m0072_published_names_completed.py` (re-credits quotes and rewrites
    `insight_attribution` row by row with receipts, :19 and :905-:919);
  - Public `db/corpus_attribution.py` (`derive_attribution`) and `db/graph.py`
    (`first_speaker`, `first_speakers`, `_named_quotes`);
  - Common `stages/gi/db_write.py` (`_name_segment_speakers`: segments follow quote credit);
  - `upgrade/rows.py`;
  - Common `stages/gi/speakers.py` (`attribute_quote_speakers`, `_person_node_id`),
    `stages/insight_stage/edges_cli.py` (`_speaker_infos`) and `stages/speaker_stage/record.py`
    (`_speaker_lists_for_graph`): the rule replayed;
  - Public `db/labels.py` (`comparable`: how a label and a name compare, the writer's own);
  - the 0090 record's §3 (the readers of `segments.speaker_id`);
  - the 0075 record (the insights' voice flags, which this change does not write);
  - 0093 (reserved: the misattributed quotes of items 2754 and 2419, kept out of this list);
  - 0072's `scoreboard_rows.sql` (the gating rows over rows, §4);
  - Public `db/search_chunks_writer.py` (`refresh_item_chunk_speakers`, :123: the writer of
    `search_chunks.speakers`);
  - Public `db/corpus_checks.py` (`check-corpus`'s checks, §4);
  - the reads named in §2, and `q92_vt.py`, `q92_step5.py`, `q92_apos.py`, `q92_art.py`,
    `q92_cc.py` and `q92_conv.py` (§4, §5).
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: quotes in the 35 items that GI's rule credits today and the rows credit
to nobody.

Baseline: `rhx_clone_rebuild4`, read-only, as `corpus_ro`, 2026-12-26. The clone has no snapshot
id; it is named by its newest applied migrations, 0082 to 0084 (2026-12-21). Scripts in the ingestion session's scratchpad, `item82/`:

- `q92_replay.py`: the rule replayed over each item's stored rows;
- `q92_fix.py`: credit against the label of the quote's start segment;
- `q92_sample.py`, `q92_redo.py`: the reader's sample;
- `q92_excl.py`, `q92_s14.py`: the exclusion rule and the label census;
- `q92_ents.py`, `q92_surf.py`: entities, segments and derived rows.

**The replay.** For each item: the transcript is the adfree document's segments joined in `seq`
order. That is the text `evidence.char_start` indexes, and 1,964 of 1,964 stored quotes slice it
exactly. The roster is `content_items.type_attrs.speakers`, read through Common's own functions with
source 11's title and language. Common's `attribute_quote_speakers` is called unchanged.

| Number | Value |
| --- | --- |
| items | 35 (all served, all source 11) |
| quotes in them | 1,964, all with `speaker_id` NULL |
| quotes the rule credits | 1,608 |
| credits whose person equals the label of the segment the quote starts in | 1,608 of 1,608 |
| roster | 1 or 2 hosts and 0 to 3 guests per item |
| matched marker lines per item | 38 to 184 |
| credits per item | from 2 of 17 (item 491) and 2 of 62 (item 442) to all of them (22 items) |

Where the 356 uncredited quotes sit relative to the markers was not measured.

**The reader's sample** (fresh sonnet readers, 2026-12-26, read-only, from local packets).

- 40 quotes from 16 items (420, 423, 427, 428, 433, 434, 435, 449, 475, 476, 479, 480, 488, 494,
  496, 497), stratified: 12 from the credits the first check had flagged (all in item 494; that flag
  was the builder's lookup error below), 10 from low-credit items, 8 from items with two guests,
  10 from the rest. Some samples are different quotes over the same segments.
- Result: RIGHT 37, WRONG 0, UNCLEAR 3.
- Samples 1 to 12 were read twice. The first packet showed "None" as their credit, because the
  builder's lookup from a person id back to a name failed on a name with an apostrophe. Read again
  with the credit resolved by Common's `_person_node_id`, all 12 are RIGHT.
- The 3 UNCLEAR:
  - samples 18 (item 488) and 19 (item 433) start right after an unlabelled voice whose text
    continues into the quote, which reads as one speaker split by diarization;
  - sample 14 (item 497) sits inside the named voice's own run (seq 84-90). The reader's doubt was
    the content ("when I was reporting at …" after an unlabelled voice at seq 82-83), not the turn.

**The exclusion rule** (the database session's ruling: take it, measured in full). Drop a credit
when the segment right before the quote's start, or right after its end, belongs to another voice
with no person's name on it (label NULL or `SPEAKER_nn`) whose `voice_type` is NULL, `person`,
`unidentified` or `unknown`. (That set of voice types is the builder's choice, written in
`q92_excl.py`.)

| Number | Value |
| --- | --- |
| credits dropped | 31 of 1,608, in 12 items: 426 (2), 476 (4), 449 (3), 478 (4), 497 (4), 410 (1), 488 (5), 423 (2), 421 (2), 442 (1), 420 (2), 433 (1) |
| credits kept (the list) | 1,577, in 35 items |
| UNCLEAR samples it drops | 18 and 19 |
| UNCLEAR samples it keeps | 14: no unlabelled voice adjoins the quote; the doubt is the content's |

**The label census** (the database session's ask: a census, not a sample, for labels like 2754's,
where a guest voice carried the host's first name). Since every credit equals its segment's label,
a misnamed label is a wrong credit. The check: in each of the 35 items, is any named voice's label
a strict token subset of another roster person's name, or of another named voice's label? Hits: 0.

**The persons.** The kept credits name 35 distinct person ids. All 35 have an `entities` row, each a
`person` and its own canonical.

## 3. Diagnosis by loss

One cause: the 35 items' GI files carry no quote speaker. They come from the 2026-08 and 2026-09
runs; the rule as it stands credits them. Which writer of that time left them uncredited, and
why, is not recoverable from stored evidence: the run's metadata and transcript files are not in
the rows, and prod's GI copy is gone.

The loss, per surface (readers of `evidence.speaker_id` and `segments.speaker_id`, as listed in
0083 §3 and 0090 §3, re-read on 84ae14276):

| Surface | Reads | Today, the 35 items | After 0092 |
| --- | --- | --- | --- |
| A quote's speaker (person pages, person tools, projections' inputs) | `evidence.speaker_id` | 0 of 1,964 quotes name a person | 1,577 do |
| `insight_attribution` (`db/corpus_attribution.py:28`, `derive_attribution`: the first supporting quote naming a person) | `evidence.speaker_id` | 0 rows | 1,021 rows, of 1,598 insights |
| `item_segments`' `speaker` and `search_chunks.speakers` | `segments.speaker_id` | the 75 credited voices' segments name nobody | they name the credited person (db_write's own rule: segments follow quote credit) |
| Transcript text (`shown_speakers`) | display name, else label | the label | the label, or the person's decided display name where one exists |
| `person_rankings`, `topic_speakers` | projections built from `evidence`, `insights`, `insight_support`, per build | these items add nothing | rebuilt at the next projections build. Not written by 0092 |
| `turns` sidecar, raw transcript entries | label and voice id | — | unchanged |

So a listener gains, in 35 items, 1,577 quotes and 1,021 insights shown under the person who says
them.

## 4. Prediction

Dated: 2026-12-26T08:45Z

The rule (migration `0092_quote_speakers_attributed_again`, to be written at step 6):

- **The selection** is the shipped list `upgrade/lists/0092_quote_speakers_attributed_again.json`.
  - Each entry is `{item, quote, person}`: the item's natural id, the quote's `evidence.natural_id`
    and the person's entity natural id. 1,577 entries, the replay's credits less the 31 the
    exclusion rule drops.
  - The list is built by a committed script that runs §2's replay. `EXPECTED` in the code holds the
    count and a sha256 of the sorted entries for verify.
- **One transaction, every check before the first write.** Apply refuses the whole run, naming
  item, quote and why, unless every entry holds all of these:
  1. the item exists and is served; the quote exists in the item, and its `speaker_id` is NULL;
  2. the person exists, is a `person`, and is its own canonical;
  3. the quote's start segment (`start_seq` on its document) has a label that compares equal to the
     person's stored label (§2: 1,608 of 1,608 credits do), and every segment of the quote's span has
     that label;
  4. no segment right before the start or right after the end belongs to another voice with an
     unnamed label and a person-like `voice_type` (the exclusion rule; 0 entries fail it by
     construction);
  5. the list file is the shipped one and the selection is exactly it.
- **The write, in one transaction:**
  - `evidence.speaker_id` set to the person's `entity_id` on each listed quote, receipted;
  - `segments.speaker_id` set to the person's `entity_id` on every segment (raw and adfree) whose
    label compares equal to a person the item's list credits, where `speaker_id` and `voice_type`
    are NULL. This is db_write's rule: segments follow quote credit (`_name_segment_speakers`).
    Receipted;
  - `search_chunks.speakers` recomputed for the items' chunks as the writer derives it, written
    only where it differs, receipted;
  - `insight_attribution` re-derived for the 35 items by `derive_attribution`, its difference
    written row by row, receipted, as 0072 does;
  - each item stamped (`content_items.updated_at`), receipted.
- **Verify** reads `EXPECTED` and the rows: every listed quote carries its person; the items'
  `insight_attribution` equals `derive_attribution`'s output; `search_chunks.speakers` equal the
  writer's derivation; receipts cover exactly the tables below.
- **Undo** restores from the receipts, refusing if a row no longer holds its receipt's after-image.
- **A second apply** refuses by rule 1 (no listed quote has a NULL `speaker_id`) and writes 0
  receipts.

Integers on `rhx_clone_rebuild4` (read-only, 2026-12-26; `q92_ents.py`, `q92_surf.py`):

| Number | Before | After |
| --- | --- | --- |
| list entries | — | 1,577 |
| entries refused | — | 0: rule 3 holds over the whole span for 1,577 of 1,577, with `comparable` (`q92_step5.py`); rule 4 fails 0 by construction (the list is what it keeps) |
| items stamped | — | 35 |
| `evidence` rows changed | — | 1,577 (of 1,964 in the items) |
| `evidence` of the 35 items naming a person | 0 | 1,577 |
| `segments` rows changed | — | 45,770 = 22,919 raw + 22,851 adfree: every segment whose label equals a credited person's; all unbound, all `voice_type` NULL (`q92_vt.py`). By identity: 75 voices with their entity and row counts in `voices.tsv` |
| item-entity pairs the write binds to more than one voice | — | 3 of 72: items 416 and 428 (entity 9796) and 419 (entity 10061), two voices each sharing one label (`voices.tsv`). None converses by roster.py's rule (≥10 alternations and each ≥5% of talk; Common's `_alternations` over the stored raw segments, `q92_conv.py`): 416 13 alternations, shares 0.191 / 0.011; 419 75, 0.591 / 0.024; 428 21, 0.019 / 0.165. Each has one voice under 5%, so no entry is held out |
| `segments` of the 35 items not written | — | every segment not in `voices.tsv`'s voices |
| `insight_attribution` rows of the 35 items | 0 | 1,021 (of 1,598 insights), by id in `0092_quote_speakers_attributed_again/attribution_after.tsv` (`q92_step5.py`) |
| dropped quotes whose start segment the segment rule still binds | — | 22 of the 31 (the other 9 start on a label no listed person carries): the quote stays uncredited while its segment names the person |
| `search_chunks` rows of the 35 items | 1,336 | 1,336 |
| `search_chunks` rows rewritten | — | 1,191, by chunk id with speakers before and after in `chunks_rewritten.tsv` (the builder's derivation: the set of bound `speaker_id`s over each chunk's segment range). Criterion: the gate's rewritten chunk ids equal that file's |
| `search_chunks` rows of the 35 items unchanged | — | 145 |
| insights of the 35 items with no attribution row after | 1,598 | 577 (no supporting quote names a person) |
| listed persons whose canonical has a decided display (build 11) | — | 4 of 37 person ids, none differing from the stored label (`q92_art.py`), so the transcript text a listener reads does not change |
| receipts | 0 | 49,594 = `evidence` 1,577 + `segments` 45,770 + `search_chunks` 1,191 + `insight_attribution` 1,021 + `content_items` 35 |
| rows changed in any other table | — | 0 (the framework's own tables and `corpus_revision` aside) |
| a second apply | — | refused by rule 1, 0 receipts |

The `insight_attribution` count is the rule replayed in memory over stored `insight_support`
(first by `ord` then `evidence_id`, among quotes naming a person). The writer's
`first_speakers` also passes over a person whose shown label is raw and a superseded quote.
Step 7 measures it with `derive_attribution` on the clone, and any difference reopens this
section.

Population reached: 35 items (all served, one feed), 1,577 quotes, 75 voices. Not reached: the 387
other quotes of the 35 items (356 the rule leaves uncredited, 31 the exclusion rule drops), and
every other item.

Must not move (counts on the clone before, `q92_step5.py`):

- the gating rows. 0092 writes none of the columns they read: `insights.surfaceable` and
  `speaker_voice_type`, the first quote's segment label, the offsets and segment text. Each holds,
  corpus-wide over served podcast episodes (0072's `scoreboard_rows.sql`):
  - insights 177,079;
  - S1 23,967;
  - S1n 0;
  - S1c 0;
  - S2 unknown / unidentified / commercial 23,967 / 16,127 / 67 (S2's unknown row and S1 are
    the same population by definition in that SQL: hidden and `unknown`);
  - S12 0;
- the 387 quotes of the 35 items not on the list: `speaker_id` stays NULL;
- every `evidence` column other than `speaker_id`, every `search_chunks` column other than
  `speakers`, every `content_items` column other than `updated_at`;
- segments with a credited label that are already bound or carry a `voice_type`: 0 today
  (`q92_vt.py`), 0 written;
- `insight_attribution` outside the 35 items;
- which insights are shown or hidden: `insights` is not written;
- every segment label, `voice_type`, `speaker_role`, text and time, and every segment of the items
  that is not of a credited voice;
- `insights` rows (no `grounded`, `surfaceable`, `routing_tag`, salience or voice flag is written),
  `insight_support`, `insight_mentions`, `entities`, `item_entities`, `person_roles`, `identity_*`,
  `cluster_*`;
- every item outside the 35;
- the cleaned documents of the 35 items;
- `embeddings`;
- the `turns`, `context`, `speaker_diagnostics`, `asr` and `bridge` sidecars;
- `check-corpus`: the failing set after equals the before set, with the same counts. Before, on the
  clone (`q92_cc.py`: `db.corpus_checks.run_checks` over all 37 checks in one read-only transaction,
  `PODCAST_PUBLISHERS_FILE` set to infra-common's `config/news/publishers.yaml`): 2 failing,
  `natural_id_refs` 377 and `news_publisher_ids` 160. The registry's source: prod's images read
  `PODCAST_PUBLISHERS_FILE=/app/output/publishers.yaml` (infra-common `docker/api/Dockerfile:22`,
  `docker/pipeline-llm/Dockerfile:19`), a copy on the corpus volume seeded by hand from that same
  infra-common file (its header). Whether prod's copy has drifted from the seed was not read (no
  prod reads). 0092 writes no news item, so the count is the same before and after either way.

Trade-rule moves by identity: none from one person to another. All 1,577 quotes move from no
person to the person the list names (the list file, by quote id). All 1,021 attribution rows are
new, by insight id and entity id in `attribution_after.tsv`.

Step-8 spot checks (each can fail):

- (a) Read the 10 changed quotes in `0092_quote_speakers_attributed_again/spot_a.tsv` in the
  after-state: the speaker equals the file's `predicted_entity_id`, and the start segment's label
  and the marker before it name that person. Picked by sorting the 35 items by id, taking every
  third (12) and the first 10 of those, and in each the quote with the lowest natural id.
- (b) The 31 dropped and the 356 uncredited quotes still have no speaker.
- (c) A rule-3 control: change one listed quote's start segment label; apply refuses with 0
  receipts.
- (d) A list control: add or remove an entry; apply refuses with 0 receipts.
- (e) The apply-undo-apply drill: a hash of the 35 items' `evidence`, `segments`,
  `search_chunks`, `insight_attribution` and `content_items` rows before; the undo restores it; a
  second apply gives the same after-state.
- (f) `derive_attribution` over the 35 items after the apply equals the stored rows.
- (h) 0093's items (2754, 2419) are not in the list, and no listed quote is in them.
- (i) (step 5) Samples 14, 18 and 19 in the after-state: 14 credited, 18 and 19 NULL.
- (j) (step 5) 3 kept credits next to an unlabelled voice whose `voice_type` is outside the
  exclusion rule's set, since the 31 depends on that set.
- (k) (step 5) 2 credits of the roster guest whose name has an apostrophe (the builder's lookup
  failed on that name).
- (l) (step 5) 3 uncredited quotes from items 491 and 442 (2 of 17 and 2 of 62 credited) against
  the markers.
- (m) (step 5) The 31 dropped quotes' start segments after the apply: 22 bound, 9 not (§4
  table).
- (n) (second step-5 read) Three voices from `voices.tsv` (one of them 419 SPEAKER_03), read in the
  after-state: segment speaker against the marker before each turn.
- (o) (second step-5 read) Three chunks from `chunks_rewritten.tsv` and one unchanged chunk: stored
  speakers equal the file's after column, and the unchanged one equals its before.
- (p) (second step-5 read) A rule-4 negative control: add one of the 31 dropped quotes to the
  list; apply refuses with 0 receipts.
- (g) At step 10, on prod's restore, the replay runs again read-only. A different list, a quote
  that already has a speaker, or a label census hit reopens this section.

## 5. Acceptance

The step-5 reader (a fresh sonnet reviewer, 2026-12-26, read-only, 4 minutes) read §1 to §4 against
the how-to's checklist and 0072's §4. Its 8 items, in brief, and what was done:

1. The reading list omitted 0090 §3, 0093, 0075 and the Common speaker modules. Added to §1.
2. "The gating scoreboard rows have no integers", and "the scoreboard numbers move by design" was
   unsupported. That sentence was wrong: no gating row reads a speaker id. Replaced by the integers
   on the clone and why each holds.
3. No snapshot id; the `check-corpus` before set deferred. The clone has no snapshot id, which §2
   now says; `check-corpus` was not run, which §4 now says.
4. Rule 3 had no count over the whole span, the 1,191 and the 1,021 had no artefact, and "compares
   equal" was undefined. Rule 3: 1,577 of 1,577 with `comparable`. The 1,021: `attribution_after.tsv`.
   The 1,191 remains the builder's re-derivation, measured at step 7 by the writer's code.
5. Must-not-move rows missing. Added: the other columns of `evidence`, `search_chunks` and
   `content_items`; already bound or typed segments (0); `insight_attribution` outside the 35; shown
   and hidden insights.
6. The trade-rule row was not by identity. Now `attribution_after.tsv` and the list file.
7. Spot checks (i) to (m). Added. (m) found the 22 dropped quotes that sit on segments the segment
   rule binds: a row in §4 and an open call below.
8. Spot check (a) did not name its quotes. Now `spot_a.tsv`.

No row was removed.

Decided (the database session, 2026-12-26; confirmed by the operator in the ingestion session the
same day: "1 yes to all"):

- The 22 dropped quotes on bound segments stay uncredited, and the exclusion rule stays as measured.
  Narrowing it now would be a rule picked after seeing its result. A bound segment with an
  uncredited quote is the state today's 648 unquoted named voices are in (0090 §3).
- `check-corpus` runs at step 7, before and after the apply.

Order. The first step-5 read (above) ran on the draft before §4 carried its `Dated:` stamp. The
stamp was then read from the clock (08:45Z, after the read), so by the method that read does not
count as step 5. A second step-5 read, of the dated record, follows below.

The second step-5 read (a fresh sonnet reviewer, 2026-12-26, read-only, 4 minutes) read the dated
§1 to §4. It returned 9 items, and each was done as follows:

1. The reading list omitted `scoreboard_rows.sql`, the chunk speakers writer and `check-corpus`.
   Added to §1.
2. The 1,191 had no artefact, and "step 7 measures it with the writer's own code" is a void
   criterion. Now `chunks_rewritten.tsv`, by chunk id, and the criterion is that file's ids.
3. The segment and chunk moves were counts only. Now `voices.tsv` (75 voices, by entity) and
   `chunks_rewritten.tsv`. That turned up a new row: 3 item-entity pairs bind two voices that
   share one label.
4. `check-corpus` had no before set. It now has one: 2 of 37 failing, with counts.
5. Missing rows: the decided displays (4 of 37, none differing from the label), the 577 insights
   with no attribution, the 145 unchanged chunks and the unwritten segments. Added.
6. S1 and S2's unknown row are equal. That is the same population by definition, and §4 now says
   so.
7. No spot check covered the segment and chunk writes. Added (n) and (o).
8. `spot_a.tsv` had no predicted person and no stated method, and its mtime looked later than the
   stamp. It now has `start_seq` and `predicted_entity_id`, and the method is in (a). The mtime
   (08:46:51Z) is the rebase that rewrote the files. Both tsvs were in commit 3e854a850 at
   08:45:07Z; they were written at the first read's fixes and regenerated with more columns at
   this one.
9. Rule 4 "0 fail by construction" was circular. Added the negative control (p).

No row was removed.

Notes:

- The apostrophe-name guest (item 494, entity 11937, 14 credits; `q92_apos.py`): the stored label
  has no apostrophe and is not equal to the roster name, but is `comparable`-equal to it, so rule 3
  and the segment rule match it. Spot check (k) reads it.

## 6. Build

Tests first: `tests/integration/upgrade/test_m0092_quote_speakers_attributed_again.py`, written
before the module. Red: `ImportError` on the missing `m0092_quote_speakers_attributed_again`
(module-wide, every test red for that one reason).

- **The list** `src/podcast_scraper/upgrade/lists/0092_quote_speakers_attributed_again.json`:
  1,577 entries `{item, quote, person}` by natural id, sorted by item and quote. They are §2's
  replay credits less the 31 the exclusion rule drops, 35 items and 35 persons, none in 0093's items.
  The sha256 of the sorted `item<TAB>quote<TAB>person` lines is
  `0c5d187be04ffb260bd729e0bec25c519226c4c258046dfb7a9dfcea72eda2b4`, held as `EXPECTED_SHA256`
  beside `EXPECTED_COUNT` 1,577. The list was written from the replay's stored output
  (`q92_list.py`). The replay script itself is committed in the extension's repo under `scripts/`
  (the database session's ruling, 2026-12-26), and it must print the same sha. It is
  `scripts/measure/m0092_quote_speakers_replay.py`, commit `0017a3ec8a6d`, landed with the
  extension's batch 4 branch on 2026-12-26. Run on the clone, it printed "credits 1608, dropped
  31, entries 1577" and entries sha256 `0c5d187be04f…2b4`, and wrote the shipped list byte for
  byte (`m92_replay_check.sh`).
- **The migration** `src/podcast_scraper/upgrade/migrations/m0092_quote_speakers_attributed_again.py`
  (`to_version` 2.8.42).
  - Apply: rule 5 first (the file's count and sha256), then rules 1 to 4 for every entry, reasons
    collected before the first write. Any refusal refuses the whole run, naming item, quote and why.
  - The write is §4's, per item: each listed quote's `speaker_id`; the person's id on every
    segment of the item (every document) whose label is `comparable`-equal to a listed person's
    stored label, with `speaker_id` and `voice_type` NULL; the item's chunks with the writer's
    `range_speakers`, where they differ; the item's `insight_attribution` by `first_speakers` (the
    rule `derive_attribution` writes), row by row where it differs, as 0072 does; the stamp. Every
    row goes through `ctx.rows`.
  - Verify reads the list file only after holding it to the count and sha. It checks that every
    listed quote carries its person; that no unbound, untyped segment of a listed item has a
    listed person's label; that each item's stored attribution equals `first_speakers` over the
    stored rows; and that the SQL drift query finds no chunk off its segments. The receipts must
    be only listed uncredited quotes, the items' unbound segments with a listed label, the items'
    chunks and attribution, and exactly the items' stamps.
- **Where the code differs from §4's words:**
  - Rule 3 also refuses an item where two listed persons share a `comparable` label, or a listed
    person's label is empty, so the segment write is one person per label. 0 entries trip it on
    the clone (the dry run below refused none).
  - Rule 1's "served" is read through the visibility rule, `graph._served(content_items,
    Viewer.ADMIN)` (`served = 1`, whatever the audience). The guard test
    `test_no_read_bypasses_served.py` refuses a bare read of `served`.
  - A second apply is refused first by the framework (`applied already`). Rule 1 would refuse it
    too, which the test checks on the applied rows.
- **A correction to §4:** "4 of 37 person ids" counted the persons of the replay's 1,608 credits,
  before the exclusion rule. The list's 1,577 credits name 35 persons, and 4 of their canonicals
  have a decided display in build 11 (`q92_recount.py`: "replay credits: 1608 persons: 37", "list
  entries: 1577 persons: 35 persons only in dropped credits: 2", "list persons' canonicals: 35
  with a decided display: 4").
- **Tests** (30), on a small corpus: a host, a guest whose segment label keeps an apostrophe its
  stored label drops, an unnamed voice, a commercial voice and a host-labelled commercial segment,
  four insights (one with a stale attribution row), and an unlisted twin item.
  - The apply credits exactly the 3 listed quotes, binds 14 segments, rewrites 4 chunks (one
    chunk stays empty), adds 2 attribution rows and removes the stale one: 24 receipts, verify ok.
  - Ten refusals with 0 receipts and the rows unchanged: not served, no such quote, already
    credited, no such person, not a person, not its own canonical, the start label, a span label,
    an excluded quote added (§4 spot check p), two persons sharing a label.
  - An unnamed segment of the quote's own voice does not exclude it. A quote listed twice is
    refused. Three selections that are not the list (missing, extra, another person).
  - The dry run. A second apply refused; undo (24 receipts, digests equal) and apply writing the
    same.
  - Verify failing before the apply and passing after; failing, with nothing landing, when the
    chunks, the segments or the attribution do not follow; refusing five receipts the apply does
    not write and a list file that is not the expected one.
  - After the apply, the chunk writer's `refresh_item_chunk_speakers` changes 0 rows and
    `derive_attribution` writes the stored rows again.
  - The shipped list is 1,577 entries with the expected sha, 35 items, none of 0093's.
- **Mutants** (`mutate.py`, `mut_m92.sh`): 23, one per rule and per derived write or verify check.
  Before the first run, two paths had no test: the write's `voice_type` filter and the attribution
  delete. The host-labelled commercial segment and the stale row were added for them. The first run
  left one alive: rule 4's "another voice", which the own-voice test now kills. After the
  formatter, the full run again: 23 of 23 killed.
- **Gates:** `make gates-changed SINCE=origin/batch-4/public` printed `GATES: PASS`.
- **A development dry run** on `rhx_clone_rebuild4` as `migrator`, 2026-12-26, after the database
  session's re-gate ended and with 0 migrator sessions live (`q92_dry.py`): `dry_run` ok, 49,594
  receipts, 35 items; counts quotes 1,577, segments 45,770, chunks 1,191, attribution added 1,021,
  removed 0, refused 0; verify ok, receipts by table `content_items` 35, `evidence` 1,577,
  `insight_attribution` 1,021, `search_chunks` 1,191, `segments` 45,770. Each equals §4. This is
  not the step-7 gate.
- **Registration:** done at 44173eda5 with 0091, 0093 and 0094 (0094's record, §6), with the
  operator's go ("1-2 yes", 2026-12-26).

## 7. Measure

Dated: 2026-12-26T21:19Z

**The gate (2026-12-26, ingestion).** `scripts/measure/corpus_change_gate.py` on `g92` (`g90`, the
infra session's copy, with 0091 applied for real at 21:14:56Z, run 136, 151 receipts, verify ok)
at 99a8940fb (clean tree; docs only since 44173eda5), rolled back, 21:15:19-21:16:15Z: exit 0,
`computed_class: full`, `rows_changed` 49,594, `gating_moves` {}, verify ok, `code_digest`
`3f8f8f295e29…`. The report is `0092_quote_speakers_attributed_again.gate.json`. The password
came from libpq's pgpass by path, with a URL that carries none.

**Measured against §4:**

| Count | Measured | §4 | Difference |
| --- | --- | --- | --- |
| list entries applied | 1,577 | 1,577 | 0 |
| entries refused | 0 | 0 | 0 |
| `evidence` rows changed | 1,577 | 1,577 | 0 |
| `segments` rows changed | 45,770 | 45,770 | 0 |
| `search_chunks` rows rewritten | 1,191 | 1,191 | 0 |
| `insight_attribution` rows added | 1,021 | 1,021 | 0 |
| items stamped (`content_items`) | 35 | 35 | 0 |
| rows changed in all | 49,594 | 49,594 (receipts) | 0 |

**§4's chunk criterion** ("the gate's rewritten chunk ids equal that file's"). The gate's report
carries per-item counts, not chunk ids, so it was read from the receipts of 0092's real apply on
`g93`, a copy of `g92` (21:18:28-21:19:24Z, 49,594 receipts, verify ok, the same counts as the
gate). `check_0092_chunks_g93.py`, read-only: 1,191 receipts on `search_chunks` against 1,191 rows
of `chunks_rewritten.tsv`; 0 ids in the file and not rewritten, 0 rewritten and not in the file, 0
whose `speakers` after differ from the file's. PASS.

**Next:** 0093's gate runs on `g93`.

## 8. Verdict

Dated: 2026-12-27T01:08Z

**`make ci-fast`.** Met (Database, 2026-12-27, at a81bb4209 on public/b4-land-0095, with the test database): `make ci-fast` exit 0 (`=== ci-fast DONE 2026-12-27 09:12:14 ===`; mypy `Success: no issues found in 2419 source files`; tests 15,497, 2,081, 105 and 33 passed; docs and build exit 0). The security audit printed `SECURITY AUDIT FAILED - reported, NOT blocking (local run)` for the shared venv's filelock 4.2.11, lxml-html-clean 0.4.6 and transformers 5.13.1, which pyproject's floors already exclude; CI resolves them fresh. This migration's own file, `tests/integration/upgrade/test_m0092_quote_speakers_attributed_again.py`, run alone on the same tree: 30 passed, 0 failed.

Review budget: minutes 5, tokens 60000

**The builder's evidence (ingestion, 2026-12-26 to 27).** Scripts in the ingestion session's
scratchpad, `item82/`. Each reads as `migrator` with the password from libpq's pgpass by path, and
the URL carries none.

- **The real apply on `g93`** (a copy of `g92`, `apply_0092_g93.py`), run 138,
  21:18:28-21:19:24Z: ok, 49,594 receipts, verify ok. The counts are the gate's (§7).
- **Every table, `g92` against `g93`** (`s8_digest.py`, 83 tables, the 4 ledger tables apart).
  Only `content_items`, `evidence`, `insight_attribution`, `search_chunks` and `segments` (and its
  partitions) differ. `embeddings`, `insights`, `insight_support`, `insight_mentions`, `entities`,
  `item_entities`, `person_roles`, every sidecar, the `identity_*` and `cluster_*` tables and every
  projection table are equal.
- **Column by column** (`s8_cols.py`, `g93` against `g90`, with 0091 and 0092): PASS. Every
  changed row is a receipt of 0091 or 0092, and it differs only in the column the migration
  writes:
  - `evidence`: 1,577 rows, in `speaker_id`;
  - `segments`: 45,920 rows (45,770 + 0091's 150), in `speaker_id`;
  - `search_chunks`: 1,191 rows, in `speakers`;
  - `content_items`: 36 rows, in `updated_at`;
  - `insight_attribution`: 1,021 rows added, 0 removed.

  No item outside the 36 differs in these tables. This is §4's "every `evidence` column other than
  `speaker_id`, every `search_chunks` column other than `speakers`, every `content_items` column
  other than `updated_at`", and "every segment label, `voice_type`, `speaker_role`, text and time".
- **The gating rows** (0072's `scoreboard_rows.sql`, `s8_score.py`, read-only, about 40 s a clone): the same on `g90`, `g92`, `g93`, `g94`
  and `g95`:
  - insights 177,077;
  - S1 23,966;
  - S1n 0;
  - S1c 3,130;
  - S2 unknown / unidentified / commercial / `<none>` 23,966 / 16,127 / 67 / 3,130;
  - S12 0.

  0091 to 0094 move none of them. §4's numbers, from 0092's record on `rhx_clone_rebuild4` before
  0085 to 0089, are insights 177,079, S1 23,967 and S1c 0, with no `<none>` row. Those differences
  are already present on `g90`. The 3,130 in S1c and in `<none>` equals 0087's `rows_changed`
  (3,130 insights made not surfaceable); that 0087 is their cause is not traced row by row.
- **`check-corpus`** (`s8_cc.py`, the 37 checks): the same result for every check on `g92` and
  `g93`. Failing on both: `natural_id_refs` 387 and `news_publisher_ids` 160. §4's before set has
  `natural_id_refs` 377, measured on `rhx_clone_rebuild4` before 0085 to 0089. On `g90`, which has
  0085 to 0089 applied, it is already 387. So the 10 come before 0091, and nothing in 0091 to 0094
  moves them (database session, 2026-12-26).
- **The after-state** (`s8_after.py`, `g92` against `g93`, through `intents.item_segments`, raw and
  adfree): 67,779 segment rows on each side. Of these, 45,770 changed, in `speaker` only. No text
  changed. 72 (item, label) voices changed, which is §4's 75 voices less the 3 item-entity pairs
  whose two voices share one label. 1,191 chunks and 1,577 quotes changed speaker, and
  `updated_at` moved for exactly the 35 items.
- **The second apply, undo and re-apply on `g93`:**
  - runs 140 (2026-12-26T22:02:26Z, a runner stopped for Robotics lab's measurement) and 141
    (2026-12-27T00:04:48Z): each refused, "0092_quote_speakers_attributed_again is applied
    already";
  - run 142, undo: ok, 49,594 receipts. Against `g92`'s digest only the 8 projection tables differ.
    They were rebuilt by the undo (`upgrade/rows.py:1398`, `:1453-1457`) as build 36, at 00:05:08Z;
  - run 143, re-apply, 00:09:55Z: ok, 49,594 receipts, the same counts (quotes 1,577, segments
    45,770, chunks 1,191, attribution added 1,021, refused 0) and verify. Against `g93`'s digest
    before the undo, `content_items` and the 8 projection tables differ;
  - `content_items` (`s8_stamps.py`, against `g90`): no row outside 0091's and 0092's receipts
    differs, and the 36 rows with a new `updated_at` are their receipts' (1 + 35). Apply runs 138
    and 143 name the same 35 rows, and their `after` states without `updated_at` are equal. PASS.
- **Projections** (`s8_proj.py` on `g93`; Database's ask). Build 36 holds the rows without 0092.
  Against a fresh build (37; the only input that differs is `corpus_revision`), compared by content
  with `build_id` left out:
  - `person_rankings` goes from 2,832 to 2,858 rows and `topic_speakers` from 66,110 to 66,732;
  - `entity_item_counts`, `entity_type_counts`, `entity_weeks`, `cluster_reach` and
    `topic_relations` are equal.

  0092 moves projection content in those two tables. §3 said "rebuilt at the next projections
  build", and Not covered said the after-numbers were not predicted. Those are the numbers.
- **Disjointness** (`disjoint_g95.py`): 0092's 49,594 receipts and 35 items share no row and no item
  with 0091, 0093 or 0094. `DISJOINT: PASS`.
- **The ledger on `g93`** (`s8_ledger_runs.py`): 136 (0091), 138 apply ok, 140 and 141 apply
  refused, 142 undo ok, 143 apply ok, and no lease. Step 8 added 140 to 143.

**§4's spot checks** (`s8_spot_0092.py` on `g93`, after the re-apply, and `g92` for (o)'s unchanged
chunk). The excerpts are in the scratchpad (`s8/spot_0092_excerpts.txt`), not here, because they
hold names.

- (a) PASS: the 10 quotes of `spot_a.tsv` carry `predicted_entity_id`, start at its `start_seq`, and
  the start segment is bound to the same person, with that person's label. The marker before the
  turn is in the excerpt for 2 of the 10 (items 429 and 435), and it names the person. For the other
  8 the 2-segment window falls inside the voice's own run, so the marker before the turn was not
  read.
- (b) PASS: of the 35 items' 1,964 quotes, 387 are not listed: the 31 dropped and 356 others. All
  387 have no speaker.
- (c), (d), (p): the cases of `tests/integration/upgrade/test_m0092_quote_speakers_attributed_again.py`
  on its seeded corpus: the start label (c), the three selections that are not the list (d), and an
  excluded quote added (p). Each refuses with 0 receipts. Their result is in the ci-fast log (owed
  above). They were not run on a clone.
- (e) PASS: the undo restored `g92`'s state, the projections apart, and the re-apply wrote the same
  rows (above).
- (f) PASS: the stored `insight_attribution` of the 35 items is 1,021 rows, equal to
  `attribution_after.tsv` row for row, and verify checks it against `first_speakers` on both apply
  runs.
- (g) At step 10.
- (h) PASS: no listed quote is in 2754 or 2419. The list's 35 items share none with 0093's 3
  (disjointness above).
- (i) PASS: sample 14 is credited, and samples 18 and 19 have no speaker.
- (j) 1, not 3. Only one kept credit sits next to an unlabelled voice whose `voice_type` is outside
  the exclusion rule's set: item 427, a `commercial` voice of one line before it. The credit begins
  at a marker line naming its person. No other credit has that shape, so 2 of §4's 3 could not be
  read.
- (k) PASS: the guest whose name has an apostrophe holds 14 credits. Two were read. Both carry the
  person and sit on segments with the person's label. In one, a marker naming the person opens the
  turn two segments before the quote starts. In the other, the marker is outside the 2-segment
  window.
- (l) PASS: items 491 and 442 hold 75 uncredited quotes (15 + 60, §2). Three were read, 2 from 491 and
  1 from 442. Each lies in an unnamed voice (`unidentified` or `unknown`) with no name marker, so the
  rule has no one to credit.
- (m) PASS: of the 31 dropped quotes' start segments, 22 are bound and 9 are not, as §4.
- (n) PASS: 419 SPEAKER_03, 421 SPEAKER_02 and 421 SPEAKER_05, three turns each. Each turn's marker
  names the person its segments are bound to.
- (o) PASS: chunks 127293, 127294 and 127295 equal `chunks_rewritten.tsv`'s after column, and the
  unchanged chunk 127013 equals its value on `g92`.

MISSED: §5 decided that `check-corpus` runs at step 7, before and after the apply. It first ran at
step 8, on `g92` and `g93`, and the gate's scoreboard is empty (`{}`). The step-8 reads stand in:
`check-corpus` and the gating rows are the same before and after, and the column check shows no
other column moved. The MISSED line stands until the operator accepts it.

Operator accepted: 2026-12-27, in Database's chat, the MISSED line above (check-corpus and the gating rows at step 8, not step 7).

**The builder's verdict: GO WITH CONDITIONS.** Every count is §4's, the class is full, the undo and
re-apply reconcile, and the spot checks that ran pass, (j) with 1 of its 3 cases existing. The
conditions:

- **C1** The operator accepts the MISSED line above.
- **C2** A green `make ci-fast` on the landing tree, from Database, with the test cases above among
  its passes.

**The gate, run again at the landing tree (2026-12-27, the database session's ask).** The first
gate (§7) ran at 99a8940fb (clean tree), with `code_digest` `3f8f8f295e29…`. The landing tree, a58452017,
differs from it in `src` by one commit, 4e4f38eee. That commit adds `forget_item_fingerprints` to
`search/two_tier_rows.py` and the `--reindex-items` flag to `search/cli_handlers.py`, and it only
adds lines: 344 added and none removed, over 4 files, 2 of them tests. The digest moved, so the
migration's import closure reaches those modules. The migration module and its list file have no
commit since 99a8940fb. The gate ran again on `g92` at a58452017 (clean tree), rolled back, at
01:15:22Z: `computed_class: full`, `rows_changed` 49,594, verify ok, `code_digest` `1c598573bb03…`,
snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`,
`code_digest` and `measured_at` differ, compared key by key. The report beside this record is the
new one.

**The step-8 review (2026-12-27).** One fresh reviewer: a sonnet agent, not the builder, launched
with the budget above, on the record at a58452017. Its block follows as it returned it, with the
scratchpad paths shortened: `$R` is the `public/b4-land-0095` worktree and `$S8` is `item82/s8/` in
the ingestion session's scratchpad.

```text
REVIEW 0092_quote_speakers_attributed_again  2026-12-27  commit a58452017  reviewer sonnet step-8 reviewer  minutes 6 (estimate, not clocked; inside the 10-minute stop)

INPUTS READ: all under R=$R and S8=$S8.
- $R/docs/guides/CORPUS_CHANGE_HOWTO.md (lines 170-370)
- $R/docs/changes/0092_quote_speakers_attributed_again.md (all)
- $R/docs/changes/0092_quote_speakers_attributed_again.gate.json (all; I summed its plan counts)
- $R/src/podcast_scraper/upgrade/lists/0092_quote_speakers_attributed_again.json (header, counts only)
- The four artefact tsvs in $R/docs/changes/0092_quote_speakers_attributed_again/ (headers, row counts, all of spot_a.tsv)
- $S8/after_0092.json, excerpts_0092.txt, spot_0092_excerpts.txt, spot_0092.json, undo_0092.json, reapply_0092.json, stamps_g93.json, cols_g93.json, proj_g93.json, cc_g92.json and cc_g93.json (diffed), score.json
- $R/tests/integration/upgrade/test_m0092_quote_speakers_attributed_again.py (case names and the refusal and second-apply asserts)
- `git -C $R show` and `log` on 4e4f38eee, and the stat from 99a8940fb to a58452017
- `code_digest` and `migration_digest` in `upgrade/outcome_hook.py`

PREDICTION vs GATE: 28 rows (§4's 18 table rows, 8 gating numbers, 2 check-corpus numbers), 17 equal.

Gate report against §4:
- The gate's `rows_changed_by_table` and `apply_counts` equal §4 on every row: 1,577 evidence, 45,770 segments, 1,191 chunks, 1,021 attribution, 35 stamps, 49,594 receipts, 0 refused, 0 rows in other tables.
- The plan's 35 per-item counts sum to the same totals.
- The chunk ids equal `chunks_rewritten.tsv` (§7, read from `g93` receipts, 1,191 of 1,191).

Differences and gaps:
- **72 voices measured / 75 predicted / "3 item-entity pairs share a label" / §8 / accepted.** The cause is in the record (§8: 75 less the 3 pairs whose two voices share one label).
- **Decided display "4 of 37" / 4 of 35 / §6 correction (`q92_recount`) / accepted.** It was not re-measured at step 8.
- **Not measured by anyone, no cause needed, but not equal either:** the 1,336 chunks before and after, the 145 unchanged chunks, the 577 insights with no attribution row, and "segments of the 35 items not written". The 577 is 1,598 minus 1,021, arithmetic only. The column check (`cols_g93`) covers the segments row indirectly (every changed row is a receipt).
- **Second apply:** the outcome matches (refused, 0 receipts). The path differs: §4 said rule 1, the framework's "applied already" refuses first. §6 states this, and a test asserts rule 1 on the applied rows. Accepted.
- **Insights 177,079 predicted / 177,077 measured.** The cause is not stated; §8 says only that it is already present on `g90`. Accepted as not 0092's, since it is identical on `g90`, `g92` and `g93`.
- **S1 23,967 / 23,966, and S2 unknown 23,967 / 23,966.** The cause is not stated (same wording as above). Accepted as not 0092's.
- **S1c 0 / 3,130, and a new `<none>` row 3,130 that §4 did not predict.** The cause is the 3,130 `rows_changed` of 0087, which is equality of two numbers and "not traced row by row" (§8). The value is the same on `g90`, `g92` and `g93`, so 0092 does not move it. Accepted for 0092. See DOUBTED NUMBER.
- **`natural_id_refs` 377 / 387.** The cause is the 0085-0089 state of `g90` (already 387 there). The cause of the 10 is not named, only "before 0091". Accepted as not 0092's.
- Equal: S1n 0, S12 0, S2 unidentified 16,127, S2 commercial 67, `news_publisher_ids` 160.
- The gate report holds no scoreboard (`scoreboard_*` `{}`, "no row scoreboard registered"). The gating rows come from the builder's own `s8_score.py`, not the gate. This is the record's MISSED line and C1.

REQUIRED ITEMS: segment per verdict 0/1,577 stored (no verdicts file: `verdicts_sha256` null; each entry carries item, quote and person only, and rule 3 re-reads the start segment live at apply; thin, see OPEN CALLS); refusals 31 dropped counted per item in §2 but not listed by quote id in the record or its directory (356 uncredited likewise), and 0 refused at apply, so partial; code clean 99a8940fb (`dirty` false) at the gate, ships at a58452017 (see OPEN CALLS); undo recorded (run 142, ok, 49,594 receipts; against `g92` only the 8 projection tables differ, explained by the build 36 rebuild); second apply recorded (runs 140 and 141 refused "applied already"; re-apply run 143 ok with the same counts and verify; `stamps_g93` PASS); census vs gate suffixes equal (`rows_changed_by_table` = §4 = `cols_g93` receipts, 45,920 segments = 45,770 + 0091's 150, and 36 stamps = 35 + 1; 83-table digest differs only in the five tables and the projections); not-covered present (9 lines, each tied to a §8 or §4 item, but see OPEN CALLS on the 2-of-10 marker read); ci-fast log missing (owed, C2). The record has a `Review budget: minutes 5, tokens 60000` line.

AFTER-STATE READ: 10 changed voices read from `excerpts_0092.txt` (items 410, 411, 413 x3, 415 x2, 416 x2, 419), 10 right on what the change does (the speaker is the person and equals the segment's stored label, the turn marker names the same person, and the text is unchanged), 0 wrong; 1 doubtful on content (item 410, see OPEN CALLS). Spot checks 13 of 13 PASS as the record reports them: (a), (b), (e), (f), (h), (i), (j), (k), (l), (m), (n), (o), plus (c), (d) and (p), which are test-only.
- Of those, 3 passes have a weaker read than §4 wrote: (a)'s marker leg was read for 2 of 10, (j) found 1 of 3 credits, and (c), (d) and (p) ran on the seeded test corpus, not a clone.
- I counted the test file by name: 30 cases (13 functions, with 10, 3, 3 and 5 parametrized cases), matching §6's "30". (c), (d) and (p) map to `start_label`, the three "selection is not the list" cases (plus the listed-twice case) and `excluded`. I did not run them.
- `spot_0092.json` and the excerpts agree: speaker equals prediction for the 10 quotes, 387 non-listed quotes have no speaker, and the stored attribution equals `attribution_after.tsv` at 1,021.

OPEN CALLS:
- Digest drift: the gate's `code_digest` 3f8f8f295e29 is over the migration's import closure plus its list. Between the gate sha 99a8940fb and the landing sha a58452017 the only `src` change is 4e4f38eee (search, 4 files). It adds `forget_item_fingerprints` to `search/two_tier_rows.py` and a CLI flag in `search/cli_handlers.py`, and changes no existing function. `upgrade/` and `db/` are untouched. I judge it does not change 0092's behavior, so it does not move the verdict. The record must still say so, because the closure moved. This is condition C3.
- Deciding evidence per entry is live, not stored. The list has no per-entry start segment or marker, and the 40-sample reader packets are not in the record. I read rule 3 plus the dry run (1,577 of 1,577, 0 refused) as satisfying the standing check for a rule-based list. A strict reading of "a deciding segment per verdict" would call it missing.
- The refusals (the 31 dropped credits) are named by item only. The quote ids exist only in scratchpad output and the replay script in another repo. The record should hold them (C4).
- Item 410's voice binds every segment with the guest's label. In the excerpt, seq 1 is the show-intro line ("Podcasts. Radio. News."), and seq 23 and 30 read like a host's lines under that label. Item 421's host says the same intro line, so in 410 it looks like an inherited diarization mislabel. The label already shows today and 0092 does not write it, but the segment write now also binds `speaker_id` to the guest on those rows. The label census (0 hits) tests token subsets only. Accept, and log it as a follow-up for a label fix, not for 0092.
- Spot check (a): 8 of 10 PASS lines did not read the marker before the turn (the excerpt window falls inside the voice's own run). The marker leg of the spot check is verified for items 429 and 435 only. This is acceptable, because rule 3 requires the start-segment label and the 1,608 of 1,608 replay equality is the main evidence. It is disclosed in Not covered.
- Gating-row differences (177,077 / 23,966 / S1c 3,130 / `<none>` 3,130) and `natural_id_refs` 387 are not 0092's, but their causes (the -2, the -1, the +10) are unstated in the record. 0092's own must-not-move claim holds. The method asks each difference to carry a cause, and the record gives one only for the 3,130.
- The 22 of 31 dropped quotes that sit on bound segments (credit withheld, segment named) was decided on 2026-12-26 and is in §5. I have no objection.
- 0092's projection moves (`person_rankings` 2,832 to 2,858 and `topic_speakers` 66,110 to 66,732) are measured and §10 routes them to one build after the last migration. Fine.

DOUBTED NUMBER: S1c 3,130 (and the matching `<none>` 3,130 row). The score script labels S1c "must be 0". The record's cause is equality with 0087's `rows_changed`, not traced row by row. It is identical on `g90`, `g92`, `g93`, `g94` and `g95`, so it is not a 0092 number and I do not hold 0092 on it. The doubt is particular to 0087's change. The one re-measure is a count of 0087's receipts (or the S1c query on the pre-0087 clone), run once by the builder with the operator's approval. It belongs to 0087's record, not here. I did not re-measure it. Separately, the -2 and -1 in insights and S1 are unattributed.

VERDICT: GO WITH CONDITIONS  Every gate and step-8 count equals the dated prediction and the undo, second-apply and re-apply, census and column checks are recorded; the gaps are the owed ci-fast log, the unstated digest move and the unlisted refusals.

C1 The operator accepts the MISSED line (`check-corpus` and the gating rows ran at step 8, not step 7).
C2 A green `make ci-fast` on the landing tree, attached to the record, with the 30 cases of `test_m0092_quote_speakers_attributed_again.py` among its passes. §8 must say whether `ci-fast` ran on a tree at a58452017 or later.
C3 §8 states that the gate measured `code_digest` 3f8f8f295e29 at 99a8940fb, that the landing closure's digest has since moved, and the cause: 4e4f38eee, additive in the search package, with no `upgrade/` or `db/` change since 99a8940fb. Or re-run the gate (the second option is not required if the first sentence stands).
C4 The 31 dropped credits are listed by quote id, with the item and the reason, in `docs/changes/0092_quote_speakers_attributed_again/`, built from the stored replay output with no corpus walk.
```

Verdict: GO WITH CONDITIONS

- **C1** The operator accepts the MISSED line above. Met: accepted by the operator in Database's chat, 2026-12-27.
- **C2** A green `make ci-fast` on the landing tree, with the 30 cases of
  `test_m0092_quote_speakers_attributed_again.py` among its passes, and the tree it ran on named.
  Owed: the database session, once on the landing tree (a58452017 or later).
- **C3** The digest statement. Met: the gate paragraph above, and the gate run again at a58452017.
- **C4** The 31 dropped credits listed by quote id, with the item and the reason. Met:
  `0092_quote_speakers_attributed_again/dropped_credits.tsv`, 31 rows in 12 items, the per-item
  counts of §2. It is written from the stored replay output, `q92_dropped.json` (sha256
  `d81fb33c3f33…`, written by `q92_excl.py` on 2026-12-26), with no corpus read. The reason is the
  same for all 31: the exclusion rule (§2). Which side of the quote met the rule, and whether the
  start segment is bound, are not in the stored output; (m)'s 22 bound and 9 not are counts only.

**Outcome (2026-12-27):** built from the gate on `g92` at a58452017 (clean tree; `code_digest` `1c598573bb03…`) by `scripts/measure/build_outcome.py`: `src/podcast_scraper/upgrade/outcomes/0092_quote_speakers_attributed_again.json`, outcome 3c07447b8e19747799b30743dd149e915793a479bdaa17919cc6f358303b487e (rebuilt 2026-12-27 once the operator accepted C1; it replaces 71902994).

**Outcome (2026-12-27, after 0093's added-edge KG node fix):** 89de924fb (0093 writes an added edge's KG node before the edge; measured at 13c3839ba) changes a module in the digest closure that every migration shares. The gate on `g92` (`g90` with 0091 applied) at 13c3839ba (clean tree), rolled back: `computed_class: full`, `rows_changed` 49594, `gating_moves` {}, `code_digest` `d47dc7f0cc0a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 643a674deec64eb2506205d16a010446a434b90f0596828696f13ca3a8132776. It replaces outcome 3c07447b.

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate on `g92` (`g90` with 0091 applied) at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 49594, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome a8277014a639087d5c5d2ea94c603802e71cb068ba7297d797895e00cc272698. It replaces outcome 643a674d.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate on `g92` (`g90` with 0091 applied) at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 49594, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 5846563a8f15acb5072fb83388cd37cfef44e7ade3427535c9c4a088a66480f0. It replaces outcome a8277014.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `content_types.py`, `upgrade/registry.py`). The gate on `g92` (`g90` with 0091 applied) at c04764011 (clean tree), rolled back: `computed_class: full`, `rows_changed` 49594, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 3b47efebfe9d3de72aa91c868137036259550ce5152b13ba88205e663b81c48f. It replaces outcome 5846563a.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

1. Prod applies 0092 in registry order (2.8.42, after 0091), as `migrator`, on the operator's go in
   the acting session's chat. Before it, §4 (g): the replay runs again on prod's restore,
   read-only. A different list, a quote that already has a speaker, or a label census hit reopens
   §4.
2. Projections: 0092 moves `person_rankings` and `topic_speakers` (§8). The deploy builds them once,
   after the last migration (A30 in `docs/wip/batch4-plan-20261225.md`, the database repo, checked
   as published), as 0087's §10 step 5 (`docs/changes/0087_unquoted_insights_not_surfaceable.md`,
   "10. Before apply / deploy").
3. Search index: no step. `_episode_fingerprint` (`search/two_tier_indexer.py:285`) hashes each
   row's id and text, and 0092 changes no text. No LanceDB row holds a speaker, because
   `_episode_documents` (`:725-757`) sets none and the aux table has no speaker column. A quote's
   `speaker_id` reaches only `search/metadata.json`, through Common's `index_rows_db.py`. That
   file's two readers, the chunk-offset verifier and the interest index, read no speaker, and it is
   rewritten whole by every build that writes (`two_tier_indexer.py:1173-1175`). Which rows the
   index holds does not depend on a speaker (`db/graph.py:515-541`). `search_chunks.speakers` is
   0092's own write (agreed with the database session, 2026-12-26).

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Prod: every number is the clone's.
- The writer and run that left the 35 items uncredited (§3).
- The reader read text, not audio, and a sample of 40, not every credit.
- Projections (`person_rankings`, `topic_speakers`) are rebuilt at the next build, not by this
  change. Their after-numbers are not predicted here.
- Whether `insights`' voice flags (0075's rule) should follow the new speakers is not decided here.
  This record writes none.
- §4's negative controls (c), (d) and (p) ran on the integration test's seeded corpus, not on a
  clone (§8).
- Spot check (j) found 1 credit of its shape, not 3 (§8).
- (a)'s marker before the turn was read for 2 of the 10 quotes (§8).
- Item 410's voice carries the guest's label on segments the step-8 review read as the host's:
  seq 1 (the show's intro line) and seq 23 and 30. 0092 binds those segments to the guest. That is a
  diarization label to fix later, not 0092's write.
- Insights 177,079 to 177,077 and S1 23,967 to 23,966, between `rhx_clone_rebuild4` and `g90`:
  the cause is not traced. Both numbers are the same on `g90` and `g92` to `g95`.
- For each dropped credit, which side of the quote met the exclusion rule (§8, C4).
