---
id: 0093_misattributed_quotes_listed
class: full
status: open
issue: none (the operator's decision, 2026-12-26, route (b), through the database session; batch 4 item A16 4e)
touches:
  - src/podcast_scraper/upgrade/migrations/m0093_misattributed_quotes_listed.py
  - src/podcast_scraper/upgrade/lists/0093_misattributed_quotes_listed.json
---

# 0093: a guest's quotes, credited to the host, go to the guest by a confirmed list

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change would write `evidence.speaker_id`, a voice's `segments.speaker_label` and
`speaker_id`, and the rows derived from them, which a listener sees: a quote's speaker, the name
on a transcript turn, an insight's attribution, a search hit's speakers, a person's role in an
episode. The gate report decides the class at step 7.

Status: §1 to §5 are filled, and all of §3's decisions are confirmed by the operator. No module
exists.

## 1. Intake

- The defect. In two served interviews (items 2754 and 2736), the guest's diarized voice carries
  the host's name as its label. The GI file credited that voice's quotes to the host (entity 11):
  70 in 2754 and 61 in 2736. In a third item (2419), one host-voice quote is credited to the guest.
  Found by the 0091 reader's refusals (0091 §2, "What the refusals found") and by the 2736 check
  the database session asked for.
- How it came about, as far as stored evidence goes:
  - 2754: the roster record's guest entry (source `self_intro`, placed on SPEAKER_01) carries the
    host's short first name. The reader read seq 28: the guest addresses the host by that name.
    The roster's other guest entry (source `episode_metadata`, unplaced) is the guest that seq 4-5
    introduce and seq 578 thanks.
  - 2736: one roster host entry (source `llm_resolution`) is placed on both voices. Both voices
    carry the host's full label, and an unplaced `episode_metadata` guest is on the roster.
  - The GI file credited the guest voice's quotes to the host's person node (read against prod's
    GI copy `prod-gi-20261225` by `q4e_87b.py`). Which GI writer and which run did it is not
    recoverable from stored evidence: the run's metadata are not in the rows, and Infra deleted
    the GI copy on 2026-12-26 on the operator's go.
- The operator's decision (2026-12-26, relayed by the database session): route (b). Credit the
  guest voice's quotes to the named guest by a reader-confirmed list, fix the voice's wrong label in
  the same record, and re-credit 2419's seq 186 to the host (104326). Today's GI rule and the reader
  agree on that one. 2736 joins under the same route (the database session, 2026-12-26).
- Reading list:
  - `docs/guides/CORPUS_CHANGE_METHOD.md`;
  - the 0091 record (§2: the refusals of 2419 and 2754);
  - the 0092 record (§4: the gating rows and `check-corpus`'s before set on this clone) and 0072's
    `scoreboard_rows.sql`;
  - the 0072 record and `m0072_published_names_completed.py` (re-crediting quotes and rewriting
    `insight_attribution` with receipts);
  - Common's 0074 record (quotes spanning two voices are removed);
  - the 0083 record (a measured list writing `segments.speaker_id` and `search_chunks.speakers`);
  - Common `stages/gi/db_write.py` (`_name_segment_speakers`: segments follow quote credit, by
    label) and `stages/gi/speakers.py` (`attribute_quote_speakers`);
  - Public `db/importers/corpus_kg.py` (the writer of `person_roles` and `item_entities`) and
    `kg/pipeline.py` (`_append_pipeline_entities`: the builder's host and guest edges);
  - Public `db/search_chunks_writer.py`, `db/corpus_attribution.py`, `db/labels.py`;
  - `upgrade/rows.py`;
  - the reads named in §2.
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: quotes in the three items credited to someone who did not say them, and
voices whose label names the wrong person.

Baseline: `rhx_clone_rebuild4`, read-only, as `corpus_ro`, 2026-12-26. The clone has no snapshot id;
it is named by its newest applied migrations, 0082 to 0084 (2026-12-21). Scripts in the ingestion
session's scratchpad, `item82/`:

- `q93_trace.py`: the rosters, markers and today's rule;
- `q93_guest.py`, `q93_2736.py`, `q93_2736b.py`: the guests' entities and the voices;
- `q93_packet.py`: the reader's packet;
- `q93_list.py`, `q93_final.py`, `q93_final2.py`: the list and its effect;
- `q93_ct.py`: the guest pairs without a `contributes_to` row;
- `q93_sc.py`, `q93_turns.py`: the sidecars that store a voice's name or role.

**The candidates.** Every quote whose start segment is in the voice:

| Item | Voice | Quotes | Credited today | Proposed | Voice's segments |
| --- | --- | --- | --- | --- | --- |
| 2754 | SPEAKER_01 | 70 | entity 11 (host) | entity 5091 (the `episode_metadata` guest) | 770 = 385 raw + 385 adfree, all unbound |
| 2736 | SPEAKER_01 | 61 | entity 11 (host) | entity 50958 (the `episode_metadata` guest) | 772 = 386 raw + 386 adfree, bound to 11 |
| 2419 | SPEAKER_00 | 1 (seq 186) | entity 58423 (guest) | entity 104326 (host) | 286 = 143 raw + 143 adfree, all unbound |

Every candidate's span lies wholly in its voice (`q93_list.py`, `q93_2736b.py`). The proposed
persons:

- 5091 and 50958 are each a `person` and its own canonical. Each is found by Common's
  `_person_node_id` from the roster name. 50958 is the only person with its label; 5091 shares its
  label with 65854, whose canonical is 5091. They are credited elsewhere, 84 and 58 quotes. Each is in its item's KG only as `mentioned`.
- 104326 is a `person`, its own canonical, and its label is `comparable`-equal to SPEAKER_00's.

No entity needs making.

**The reader** (a fresh sonnet reviewer, 2026-12-26, read-only, 7 minutes, from a local packet: each
item's roster, opening and closing, and every candidate with one segment either side).

- Per item: 2754 YES, 2736 YES, 2419 YES. Its evidence (no names):
  - 2754: the host introduces the guest (seq 4-5) and asks the questions from SPEAKER_00 (seq 23,
    32, 36, 47, 92); SPEAKER_01 answers in the first person about the guest's own career (seq 33,
    326-328, 337-340).
  - 2736: SPEAKER_00 gives the introduction (seq 3-7) and the questions (seq 166, 203, 244, 345,
    444, 465); SPEAKER_01 tells the guest's own story in the first person (seq 19-25, 67-69,
    167-168). An earlier fresh reader of 2736 alone also found SPEAKER_00 to be the host (seq 3-16,
    485-495) and SPEAKER_01 the roster guest (seq 17-24, 250-255, 375-380).
  - 2419: the host names themself in the first person (seq 1) and introduces the guest from
    SPEAKER_00 (seq 4-5). Seq 186 is the host confirming a question, and the guest answers at
    seq 187.
- Per candidate: RIGHT 126, WRONG 3, UNCLEAR 3 (of 132).

| Item | Quote | Span (seq) | Reader | Why |
| --- | --- | --- | --- | --- |
| 2754 | `quote:b949e6803da29507` | 95-97 | WRONG | seq 95 is the host's question inside the guest's voice; 96-97 the guest's answer |
| 2754 | `quote:f60a36e173cf8ad8` | 103-104 | WRONG | seq 104 is the host's remark; the guest answers at 105 |
| 2736 | `quote:a4cb55ed6ea59031` | 19-24 | WRONG | seq 20 holds the host's interjection inside the guest's story |
| 2754 | `quote:2d28fd9cd300734f` | 276-280 | UNCLEAR | seq 277 may be a host interjection or the guest's own rhetorical question |
| 2736 | `quote:1c663015c65331e3` | 0-2 | UNCLEAR | a cold-open teaser before the host's welcome; nothing confirms whose clip it is |
| 2736 | `quote:2c377a7b247e7bbb` | 24-26 | UNCLEAR | the end of seq 26 reads like a host aside |

**The list** (`0093_misattributed_quotes_listed/list_by_id.tsv`, by ids only), 129 rows:

- 126 re-credits, the RIGHT candidates:
  - 2754: 67 quotes, 11 → 5091;
  - 2736: 58 quotes, 11 → 50958;
  - 2419: 1 quote, 58423 → 104326.
- 3 uncredits, the WRONG candidates: 2754's two, 11 → none; 2736's one, 11 → none.
- The 3 UNCLEAR stay as stored, credited to 11.

**The labels.** SPEAKER_01 of 2754 and SPEAKER_01 of 2736 take their guest's stored label, by
voice: 770 and 772 segment rows. The reader found speech of the other person inside each voice,
which a by-voice fix cannot separate (Not covered):

- host speech in SPEAKER_01: 2754 seq 95 and 104; 2736 seq 0-2, 20, 26 and 183;
- guest speech in SPEAKER_00: 2754 seq 7.

**The KG rows of these items today** (`q93_final2.py`):

| Item | Person | `person_roles` | `item_entities` |
| --- | --- | --- | --- |
| 2754 | 11 (host) | `host` | `contributes_to` with roles host and guest; `mentions` |
| 2754 | 5091 (guest) | `mentioned` | `mentions` |
| 2736 | 11 (host) | `host` | `contributes_to` with role host; `mentions` |
| 2736 | 50958 (guest) | `mentioned` | `mentions` |
| 2419 | 58423 (guest) | `guest` | `contributes_to` with roles host and guest; `mentions` |
| 2419 | 104326 (host) | none | none |

How the KG writes a placed guest elsewhere: 2,937 of the 3,624 `person_roles` `guest` pairs on the
clone also have an `item_entities` `contributes_to` row whose `edge_props` hold `{"role": "guest"}`.

## 3. Diagnosis by loss

One cause per item: a naming error. In 2754 and 2736 the guest's voice took the host's name, and
in 2419 the host's quote took the guest's credit. Each surface carries that error on to a listener.

| Surface | Today | After 0093 |
| --- | --- | --- |
| A quote's speaker (person pages, person tools, projections' inputs) | 131 of the guests' quotes shown under the host; 1 host quote under the guest | 126 under the person who says them; 3 mixed ones under nobody; 3 unclear ones unchanged |
| `insight_attribution` | 2754: 37 insights attributed to the host; 2736: 37; 2419: 1 to the guest | to the guest (74) and to the host (1) |
| Transcript turn names (`shown_speakers`: display name, else label) | the guest's turns show the host's name | the guest's turns show the guest's name |
| `item_segments`' `speaker`, `search_chunks.speakers` | the guest's turns name the host (2736) or nobody (2754); 2419's host turns name nobody | the person, as the writer's rule binds by label; chunks: 31 of 32 (2754), 30 of 31 (2736), 27 of 33 (2419) rewritten (builder's derivation) |
| `person_roles`, `item_entities` (the episode's people) | the guest is `mentioned`, not a guest; 2754's host also carries the guest role; 2419's host is absent | see the decisions below |

Decisions (the database session's rulings, 2026-12-26; confirmed by the operator in the ingestion
session the same day: "1 yes to all"):

1. The 3 WRONG quotes are uncredited, with receipts (rung 2). They span two speakers, which is
   0074's reason for removing a quote, and their stored credit to 11 is wrong.
2. The 3 UNCLEAR quotes stay as stored and are listed in Not covered.
3. The label fix is by voice only. The mixed segments are listed in Not covered.
4. `person_roles`: 5091 in 2754 and 50958 in 2736 go from `mentioned` to `guest`, with receipts.
5. 2754: host 11's `contributes_to` row drops the guest role (its `edge_props` keep only
   `{"role": "host"}`), with a receipt. The guest role came from the misnamed voice.
6. 2419: 104326 is added as host (`person_roles` `host`, and the `contributes_to` row by the rule
   below), and 58423's `contributes_to` drops the host role, keeping guest. Both are receipted.
7. `item_entities` `contributes_to` rows follow the KG builder's rule, below. 5091 in 2754 and
   50958 in 2736 gain a row with `{"role": "guest"}`, and 104326 in 2419 a row with
   `{"role": "host"}`.

**The `contributes_to` rule.** The import (`db/importers/corpus_kg.py`, :10-16 and :210-237)
writes an `item_entities` `contributes_to` row for each `CONTRIBUTES_TO` edge in the item's KG file.
`person_roles` comes separately, from the Person node's `role` (:239-244). Those edges are written
by the KG builder: `kg/pipeline.py` `_append_pipeline_entities` (:959-1025) turns every name in the
speaker pipeline's detected hosts and guests into a Person node with that role. When the item has a
show node, it also writes a show edge (`HOSTS` / `GUESTS_ON`, KG 3.0's `CONTRIBUTES_TO` with that
role; `stages/kg/v3_read.py:24`). So a roster host or guest gets both rows, or, in an item with no
show node, neither.

The clone's guest pairs without the row (`q93_ct.py`; 687 of 3,624):

| Pairs | The item has a show edge for anyone | Reading |
| --- | --- | --- |
| 190 | no | no show node, so the rule writes no row for anyone |
| 493 | yes | the guest role did not come through the builder's roster path; where it came from was not traced (one candidate, not verified: Common's m0009 role backfill) |
| 3 | yes | their `person_roles` have receipts (a migration set them) |
| 1 | yes | the person has a `contributes_to` row with another role |

All three items here have show edges (host 11 in 2754 and 2736, 58423 in 2419), and in each the
person is the roster's host or guest by the reader. So the builder's rule writes the row, and 0093
does too.

Decisions 8 to 10 (the database session, 2026-12-26, on calls this record raised after the first
seven; confirmed by the operator in the ingestion session the same day: "Yes", to "Confirm 0093's
decisions 8-10 and 0094's decisions 1-3?"). Each extends the label fix to a surface that stores the voice's name or
role itself (`q93_sc.py`, `q93_turns.py`):

- **8. The `turns` sidecar.** Each turn stores its own `speaker_label` and `speaker_role`. 2754's 56
  SPEAKER_01 turns take the guest's label (their role is already `guest`), and 2736's single turn
  (SPEAKER_01's) takes the guest's label and role `guest`. Both are receipted. 2419's 22
  SPEAKER_00 turns already carry the host's label and role, so nothing changes there. 2736's
  sidecar holds one turn for the whole episode, a turns defect of its own, which 0093 does not fix
  (Not covered).
- **9. 2736's `segments.speaker_role`.** All 772 SPEAKER_01 rows go from `host` to `guest`, in the
  same write as the label, with receipts. 2754's voice is already `guest` and 2419's `host`.
- **10. `speaker_diagnostics`** stays as stored, as the naming stage's trace of the error (2754
  SPEAKER_01's `resolved_name` is the current label, source `self_intro`). Listed in Not covered.

`context` and `bridge` hold the current label 3 and 1 times in 2754. That is the host's short first
name, which the text also says; it is not a speaker field and is left as stored.

Samples read: the two readers' packets (`q93_packet.py`, `q93_2736p.py`), and the facts in §2.

## 4. Prediction

Dated: 2026-12-26T09:25Z

The rule (migration `0093_misattributed_quotes_listed`, to be written at step 6):

- **The selection** is the shipped list `upgrade/lists/0093_misattributed_quotes_listed.json`, 129
  entries `{item, quote, person}`: item and quote by natural id, the person by entity natural id,
  or null for an uncredit. It holds one voice entry per relabelled item as well:
  `{item, voice, label, role}` (2754 SPEAKER_01 and 2736 SPEAKER_01, with the guest's stored label;
  2736's role `guest`). The KG rows of §3's decisions 4 to 7 are entries too. `EXPECTED` in the code
  holds the counts and a sha256 of the sorted entries. By id, the list is `list_by_id.tsv`.
- **One transaction, every check before the first write.** Apply refuses the whole run, naming
  the entry and why, unless all of these hold:
  1. each item exists and is served, and each listed quote exists in it with the stored credit
     `list_by_id.tsv`'s baseline names (11 in 2754 and 2736, 58423 in 2419);
  2. each person is a `person` and its own canonical (5091, 50958, 104326);
  3. each listed quote's span lies wholly in the listed voice (129 of 129 today);
  4. each relabelled voice has one label today, the one §2 names, and no segment of it carries a
     `voice_type`;
  5. the KG rows are as §2's table says (the roles and `edge_props` named there);
  6. the list file is the shipped one and the selection is exactly it.
- **The write, in one transaction, each row through `ctx.rows.update` or `insert` with a receipt:**
  - `evidence.speaker_id` on the 129 quotes: 126 to the listed person, 3 to NULL;
  - `segments` of the three voices, every document: `speaker_label` to the guest's stored label
    (2754, 2736), `speaker_role` to `guest` (2736), `speaker_id` to the listed person (all three);
  - the `turns` sidecar of 2754 and 2736: the 57 turns' fields of decision 8;
  - `search_chunks.speakers` recomputed for the three items' chunks as the writer derives it,
    written where it differs;
  - `insight_attribution` re-derived for the three items by `derive_attribution`, its difference
    written row by row;
  - `person_roles` and `item_entities` per decisions 4 to 7;
  - each item stamped (`content_items.updated_at`).
- **Verify** reads `EXPECTED` and the rows: every listed quote carries its person or none; the
  voices carry their label, role and person; the items' `insight_attribution` equals
  `derive_attribution`'s output; `search_chunks.speakers` equal the writer's derivation; the KG
  rows are decisions 4 to 7's; the receipts cover exactly the tables below.
- **Undo** restores from the receipts, refusing if a row no longer holds its receipt's after-image.
- **A second apply** refuses by rule 1 (the listed quotes no longer hold their baseline credit) and
  writes 0 receipts.

Integers on `rhx_clone_rebuild4` (read-only, 2026-12-26; `q93_art.py`, `q93_final2.py`):

| Number | Before | After |
| --- | --- | --- |
| list entries (quotes) | — | 129 = 126 re-credits + 3 uncredits |
| entries refused | — | 0 |
| items stamped | — | 3 (2754, 2736, 2419) |
| `evidence` rows changed | — | 129: 2754 67 to 5091 and 2 to none; 2736 58 to 50958 and 1 to none; 2419 1 to 104326 |
| quotes of the three items credited to 11 that are the guests' | 125 | 0 (the 3 UNCLEAR stay with 11) |
| `segments` rows changed | — | 1,828 = 2754 770 (label, person) + 2736 772 (label, role, person) + 2419 286 (person), by id in `segments_changed.tsv`. 2736's role part rests on decision 9 |
| `item_segments`' `speaker` (a read over `segments`, `db/intents.py:2183`, not a table) | — | changes for the same 1,828 segments: 2754 and 2419 from none, 2736 from 11's natural id, to the listed person's |
| `item_sidecars` rows changed (`turns`) | — | 2 (2754, 2736): 57 turns, by id in `turns_rewritten.tsv`. Rests on decision 8 |
| `search_chunks` rows rewritten | — | 88 of 96 = 31 + 30 + 27, by chunk id in `chunks_rewritten.tsv` (the builder's derivation); 8 unchanged |
| `insight_attribution` rows changed | — | 75 of the three items' 123 insights: 37 from 11 to 5091, 37 from 11 to 50958, 1 from 58423 to 104326, by id in `attribution_changed.tsv` |
| `person_roles` rows | — | 3: 2 updated (5091/2754, 50958/2736 to `guest`), 1 inserted (104326/2419 `host`), by id in `kg_rows.tsv` |
| `item_entities` rows | — | 5: 3 inserted (`contributes_to` for 5091, 50958, 104326) and 2 `edge_props` updated (11 in 2754 drops guest; 58423 in 2419 drops host), by id in `kg_rows.tsv` |
| readers of `evidence.speaker_id` (person pages, person tools) | — | read the 129 changed quotes; no row of theirs is written |
| projections (`person_rankings`, `topic_speakers`) | — | 0 rows written; rebuilt from these rows at the next projections build |
| receipts | 0 | 2,133 = `evidence` 129 + `segments` 1,828 + `item_sidecars` 2 + `search_chunks` 88 + `insight_attribution` 75 + `person_roles` 3 + `item_entities` 5 + `content_items` 3 |
| rows changed in any other table | — | 0 (the framework's own tables and `corpus_revision` aside) |
| a second apply | — | refused by rule 1, 0 receipts |

Population reached: 3 items (all served), 129 quotes, 3 voices. Not reached: every other item,
including the 22 shared-name pairs (item 3, 0094) and 0091's and 0092's items.

Must not move:

- the gating rows (0072's `scoreboard_rows.sql`, measured on the clone for 0092): insights
  177,079; S1 23,967; S1n 0; S1c 0; S2 23,967 / 16,127 / 67; S12 0. 0093 writes no
  `insights` column, no quote text or offset, and a first quote's segment that carried a person's
  name before carries one after, so S1n's "named" holds;
- `check-corpus`: the failing set after equals the before set measured for 0092 on the same clone
  (2 of 37 failing: `natural_id_refs` 377, `news_publisher_ids` 160);
- the 3 UNCLEAR quotes (credited to 11) and every other quote of the three items;
- every other voice's segments in the three items, and every segment column not named above
  (text, times, `voice_type`, `voice_id`);
- the cleaned documents of the three items;
- the 8 unchanged chunks; `embeddings`;
- the `speaker_diagnostics`, `context`, `bridge` and `asr` sidecars; every `turns` entry not in
  `turns_rewritten.tsv`;
- `insights`, `insight_support`, `insight_mentions`, `entities`, `identity_*`, `cluster_*`;
- the three items' other `person_roles` and `item_entities` rows (11's `host` role and its
  `mentions` rows; the guests' `mentions` rows).

Trade-rule moves by identity: 125 quotes and 74 attribution rows move from the host (11) to the
guest who says them (5091, 50958). 1 quote and 1 attribution row move from guest 58423 to host
104326. 3 quotes move from 11 to none. All are by id in `list_by_id.tsv` and
`attribution_changed.tsv`.

Step-8 spot checks (each can fail; each names the artefact it reads):

- (a) The after-state excerpts (step 7) of these turns and segments: 2754 turns `t0001` and
  `t0111`, 2736 turn `t0000`; segments (document, seq) 2754 (8262, 13) and (8262, 574), 2736
  (8208, 0) and (8208, 479), 2419 (7257, 0) and (7257, 459). The guest's turns and segments show
  the guest's label and person (2736: role `guest`), and 2419's show 104326. 2736 seq 0 is host
  speech inside the guest's voice (Not covered); the check is that the write reached it.
- (b) Listed quotes in the after-state excerpts: for 2754 and 2736, the first, the middle (by
  `list_by_id.tsv` order) and the last two of each; for 2419, its one quote. The speaker equals
  `list_by_id.tsv`.
- (c) The 3 uncredited quotes (empty third column of `list_by_id.tsv`) have no speaker, and the 3
  UNCLEAR ones still read 11.
- (d) The KG rows of the three items equal `kg_rows.tsv`, and the gate's `rows_changed_by_table`
  shows `person_roles` 3 and `item_entities` 5.
- (e) Chunks 216335, 216350 and 216365 (2754), 215733, 215748 and 215762 (2736), 206202,
  206218 and 206234 (2419) equal `chunks_rewritten.tsv`'s after column; 216366, 215763 and 206205
  are unchanged.
- (f) The gate's verify result for `insight_attribution`: the three items' rows equal
  `derive_attribution`'s output, and the changed ones equal `attribution_changed.tsv`.
- (g) The step-6 tests' results in the ci-fast log, one per negative control: a listed quote whose
  span is moved into another voice, a voice given a second label, and a list with an entry added
  or removed. Each refuses with 0 receipts.
- (h) The apply-undo-apply drill's recorded output in §7: a hash of the three items' rows in every
  table above before; the undo restores it; a second apply gives the same after-state.
- (i) The receipts by table in the gate's `rows_changed_by_table` equal the receipts total as §6
  corrects it (2,210; the 2,133 predicted above missed 75 `insight_attribution` and 2
  `person_roles` rows).

At step 10, not step 8: on prod's restore, the §2 reads run again before the apply. A different
count, credit, label or KG row reopens this section.

### Revision 1: an added edge's person gets its KG node first

Dated: 2026-12-27T22:59Z (first written 22:52Z; the prediction corrected after the step-5 reader's
first read, before any measured run)

Found by public after 0093 was built: `_write_kg` inserted the `contributes_to` edge
(2419, 104326) with no `item_nodes` row for 104326 in 2419. Every reader names an edge from the
item's nodes, and `db/artifacts_from_rows.py:238` raised `KeyError` on it, which failed each whole
enrichment run and returned a 500 on the relational routes whose scope holds 2419 (public's read at
6963412a0). Prod has never applied 0093 (registration 44173eda5 is not an ancestor of prod's public
c9103c1e2), so the fix goes in 0093 itself, the database session's route (a), on the operator's go
(2026-12-27, Ingestion's chat). The code and its tests were written before this revision, on
`batch-4/public-0093` from 6963412a0; no measured run has happened since. §7's measurement,
§7 (h)'s undo and re-apply and §8's GO WITH CONDITIONS are of the module before this revision, so
they are reopened: the clone run repeats them on the revised module.

- **The change.** In `_write_kg`, an edge to add whose person has no `item_nodes` row in its item
  gets one first, through `ctx.rows`: position = the item's highest plus 1, `props`
  `{"label": <the listed voice's label for that item and person>}`, as 0072 writes a node
  (`m0072_published_names_completed.py:950-966`). The counts gain `kg_persons_added`. Rule 5 gains
  one check: an edge to add is to one of the item's nodes, or to the person of a listed voice of
  the item (whose label names the node); otherwise the run is refused. Verify gains one: every
  listed edge's person has an `item_nodes` row in its item. `item_nodes` joins the tables whose
  receipts verify reads, held to the listed people.
- **The shipped list against the new rule 5.** All 3 edges to add have a listed voice for their
  item and person (read from the list file), so the rule refuses none of them.
- **The prediction, integers, on a clone at 0092 (g92).** `item_nodes` rows inserted: 1, for
  104326 in 2419, from public's read. The other two added edges (5091 in 2754, 50958 in 2736) are
  predicted to have their node already. That is an inference, not a read: each person has a
  `person_roles` row in its item (§4's `person_roles` row: 2 updated), and the KG import writes a
  node for each entity of the item's KG; a `person_roles` row alone does not prove a node. The
  clone run confirms it first with one read (below). `kg_persons_added` 1. Receipts 2,211 = 2,210 plus
  `item_nodes` 1: §6 corrects §4's 2,133 to 2,210, and §7 and §8 measured 2,210; §4's 2,133 is
  superseded. Every other number of §4's table, as §6 corrects it, is unchanged. If the clone shows
  a second node added, this prediction was wrong and the revision says so.
- **The clone reads before the run**, both read-only:
  `select item_id, entity_id from corpus.item_nodes where (item_id, entity_id) in (...)` over the
  five listed edges' (item, person) pairs, expecting exactly 4 rows: every listed edge's person but
  104326 in 2419 already has a node. That covers the two added edges this revision predicts hold
  their node, and the two changed edges (11 in 2754, 58423 in 2419), whose node the equivalent
  mutant below rests on.
- **Derived surfaces.** The node is a new KG fact of 2419: the next search index build adds one
  `kg_entity` row for 104326 in 2419 (`search/rows_source.py:85-102` builds one row per canonical
  entity of the item's nodes), so 2419's episode fingerprint changes and the next incremental build
  re-embeds 2419 (§10 step 3, revised); and the enrichment run reads it through
  `artifacts_from_rows`. Other
  readers of `item_nodes` are not enumerated here.
- **The tests**, red on 6963412a0's module (6 failed, 35 passed, of 41), then green (42 passed:
  the 41, and `unlisted_node`, added after the mutants showed the receipt check untested):
  - the test world now seeds each item's KG nodes, as the KG import writes them, and item `b`
    (2419's shape) has none for the person whose edge 0093 adds;
  - `test_an_added_edge_to_a_person_with_no_node_writes_the_node_first`: `b` gains that node at
    the next position with the voice's label, `a`'s nodes are unchanged, `kg_persons_added` is 1,
    and `kg_artifacts_from_rows` reads both items;
  - rule 5 refuses an added edge with no node and no listed voice (`edge_without_node`);
  - verify refuses a run whose added node is gone (`node_gone`) and an `item_nodes` receipt the
    list does not name (`unlisted_node`);
  - the receipts by table gain `item_nodes` 1, and the undo digest covers `item_nodes`.
- **Mutants** (mutate.py, a py_compile precheck, the 0093 test file): 9 of 10 killed.
  - Killed: no node written; a node for every added edge; position 0; the label the entity's id;
    not counted; rule 5's node check off; verify's node check off; `item_nodes` not a written
    table; the receipt check skipping `item_nodes` (it survived until `unlisted_node`).
  - Survived, equivalent: writing the node for a changed edge too. A changed edge's person always
    has a node, since the KG import writes a node for each edge's entity
    (`artifacts_from_rows.py:212-214`), so no corpus row tells the two apart.
- **Must not move:** every row §4 lists other than the one node; the list file and its sha256.

## 5. Acceptance

The step-5 reader (a fresh sonnet reviewer, 2026-12-26, read-only, 4 minutes) read the dated §1
to §4. Its 5 items, and what was done:

1. The reading list omitted the 0092 record and `scoreboard_rows.sql`, which §4 draws on. Added.
   No snapshot id: the clone has none, which §2 says.
2. The segment and KG moves were not by identity. Now `segments_changed.tsv` (1,828 rows) and
   `kg_rows.tsv` (8 rows).
3. `item_segments`' `speaker` and the person pages, tools and projections had no row. Added:
   `item_segments` is a read over `segments`, not a table, and changes for the same 1,828; the
   person readers read the 129 quotes; projections write 0 rows.
4. Spot checks (f) to (i) named no artefact or needed a run, and (a), (b) and (e) named no ids.
   Each now names its artefact and ids; the step-10 read is out of the step-8 list.
5. Decisions 8 to 10 rested on the database session's word. The rows that depend on them say so
   (the turns row and 2736's role part of the segments row). The operator confirmed them in the
   ingestion session, 2026-12-26 (§3).

The reader named the spot checks it will read at step 8: the uncredits and the UNCLEAR quotes (here
(c)); the artefacts' row counts against §4 and the gate's receipts by table (here (d) and (i)); and
two 2754 turns and 2736's turn (here (a)).

No row was removed.

### Revision 1's acceptance

Dated: 2026-12-27T23:00Z

One fresh reader (a sonnet reviewer, read-only, launched by the ingestion session; about 12
minutes, then 4 for the second read) read Revision 1 against §4, §6 to §8, §10 and the staged
diff of the module and its tests at `batch-4/public-0093` (from 6963412a0). It ran no test and no
database read.

- First read: NOT ACCEPTED, the code judged correct. Its findings, each fixed in Revision 1 before
  the second read:
  1. the receipts prediction started from §4's superseded 2,133: now 2,211 = 2,210 plus 1;
  2. §10 step 3 said 0093 writes no `item_nodes`: now 2419 gains a `kg_entity` row and is
     re-embedded by the next incremental index build;
  3. §7, §7 (h) and §8 were not reopened: now they are, for the revised module;
  4. the red and green test counts did not reconcile: now 41 at red, 42 with `unlisted_node`;
  5. "the other two added edges have their node" read as a fact: now an inference, with a clone
     read named;
  6. the equivalent mutant rested on the importer, not the corpus: that read covers the two
     changed edges too (5 pairs, 4 rows expected).
- Second read: ACCEPT. Its notes, none blocking: the clone run should confirm that 2419's
  fingerprint changes and no other item's does; the new `kg_entity` row exists because the node's
  label is non-empty (`_kg_vector_row`); the test and mutant counts rest on runs it could not
  repeat, which the reopened clone run verifies.
- Code, confirmed by the reader at m0093:455-461 (rule 5), :618-632 (the node write), :807-808
  (verify) and :84, :844 (receipts): no defect. The `{"label"}` props are enough for every reader
  it traced (`kg_node_properties`, `rows_source._kg_rows`, `_kg_embed_text_entity`,
  `intents.py:1123`, `:1182`).

## 6. Build

Tests: `tests/integration/upgrade/test_m0093_misattributed_quotes_listed.py`, written before the
module.

MISSED: the red run before the module. The test file was written first but first run only after
the module existed: 28 passed and 1 failed, the shipped-list test on the placeholder sha. No run
showed the tests failing on the old code. The mutants below are the evidence that they can fail.

After the build, not before it (2026-12-26T12:01Z): the same test file over Public 2a6c4797c,
which has no `m0093` module or list, is red with `ImportError` on the missing
`m0093_misattributed_quotes_listed` (module-wide: collection stops, every test red for that one
reason; `red_m93.sh`). This shows the file cannot pass without the module. It is not the red run
before the module, so the MISSED line above stands until the operator accepts it.

Operator accepted: 2026-12-26 the red run before the module was missed (the ingestion session, "2 i accept").

- **The list** `src/podcast_scraper/upgrade/lists/0093_misattributed_quotes_listed.json`, by
  natural id, written from the clone (`q93_listfile.py`):
  - `quotes`: 129 entries `{item, quote, credited, person}`, `credited` being the stored credit
    rule 1 checks and `person` null for the 3 uncredits;
  - `voices`: 3 entries with the label, role and person before and after (2754 and 2736 take the
    guest's label, 2736 the role `guest`; 2419 keeps its label and role and takes 104326);
  - `person_roles`: 3 entries and `contributes_to`: 5 entries, `kg_rows.tsv`'s rows.

  `q93_listcheck.py` read it back to ids on the clone and found it equal to `list_by_id.tsv` (129
  rows), `kg_rows.tsv` (8 rows), and §4's voices (770, 772 and 286 segments): "CHECK PASS". The
  sha256 of its sorted entry lines (`listed_sha256`, one tab-separated line per entry, kind first)
  is `27c809b6a95843e6d4b7925ee413c327b4315e488464f41f5ef8b826942ea8eb`. The code holds it as
  `EXPECTED_SHA256`, beside `EXPECTED_COUNTS` (quotes 129, uncredits 3, voices 3,
  `person_roles` 3, `contributes_to` 5).
- **The migration** `src/podcast_scraper/upgrade/migrations/m0093_misattributed_quotes_listed.py`
  (`to_version` 2.8.43).
  - Apply checks the list against the expected counts and sha first (rule 6). It then collects
    every entry's failures of rules 1 to 5 before the first write. Any refusal refuses the whole
    run, naming the item and why.
  - The write is §4's, every row through `ctx.rows`. It covers the quotes; the voices' segments in
    every document; the voices' turns in the `turns` sidecar, with the sidecar's `updated_at`, as
    0088 writes a sidecar; `person_roles` and the edges; then, per item, the chunks with
    `range_speakers`, `insight_attribution` by `first_speakers`, and the stamp.
  - Verify reads the list only after holding it to the counts and sha. It checks that every quote
    carries its person or none; that each voice's segments carry its label, role and person and
    its turns its label and role; and that the KG rows are the listed after-state, with the old
    role gone. It checks that each item's attribution is the readers' rule and that the SQL drift
    query finds no chunk off its segments. The receipts must be only of the listed quotes, the
    listed voices' segments, the items' `turns` sidecars, chunks and attribution, the listed
    persons' KG rows, and exactly the items' stamps.
- **Corrections to §4's receipts row**, found before the build and agreed with the database
  session (2026-12-26):
  - `person_roles`' key is `(item_id, person_id, role)`, and `Rows.update` refuses a key change
    (`upgrade/rows.py`, "update changes its primary key"). So decision 4's `mentioned` to `guest`
    is a receipted delete and a receipted insert. The table is 5 receipts (2 deletes, 3 inserts),
    not 3. Before the build, a read of the clone found no `(2754, 5091, guest)` or
    `(2736, 50958, guest)` row to collide, and no `(2419, 58423, host)` row for the 2419 ruling to
    delete. 58423's host role in 2419 is only in its edge's `edge_props`, which §4 counts. Rule 5
    refuses an existing after-role.
  - `insight_attribution`'s key is `(insight_id, person_id)`, so each of its 75 changes is a
    delete and an insert, as 0072 writes it: 150 receipts, not 75. §4 counted rows changed as
    receipts.
  - The receipts total is therefore 2,210, not 2,133. Every rows-changed figure of §4 stands.
- **Where the code differs from §4's words:**
  - Rule 2 is checked for every person the list writes: quotes, voices, roles and each edge it
    adds.
  - An edge added carries its item's `published_at` and `content_type`, as the KG import writes
    one (`db/importers/corpus_kg.py`).
  - Rule 1's "served" is read through `graph._served(content_items, Viewer.ADMIN)`, as 0092.
  - A second apply is refused first by the framework (`applied already`). Rule 1 refuses it too,
    which a test checks on the applied rows.
- **Tests** (38), on a small corpus with three items. Item `a` has 2736's shape: the guest's voice
  carries the host's name and role and is bound to the host. Item `b` has 2419's shape: the
  host's voice is unbound and one of its quotes is credited to the guest. Item `u` is `a`'s
  unlisted twin. Each item has a raw and an adfree document, insights, chunks, KG rows and a
  `turns` sidecar.
  - The apply writes exactly the listed quotes, voices, turns, chunks, attribution, roles, edges
    and stamps: 33 receipts by table, verify ok. The twin and every other voice and turn are
    unchanged.
  - Thirteen refusals with 0 receipts and the rows unchanged: not served, a moved credit, no
    such quote, not a person, not its own canonical, a span out of the voice, a second label, a
    `voice_type`, a role already held, a role missing, other `edge_props`, an existing edge, and
    an edge to an entity that is not a person.
  - Four selections that are not the shipped list (a quote missing, a quote added, a voice's
    label, a KG entry missing). The dry run. A second apply refused; undo (33 receipts, digests
    equal) and apply writing the same.
  - Verify failing before the apply and passing after. It fails, with nothing landing, when the
    chunks, the attribution, the voice, the turns or the KG rows do not follow. After the apply
    it refuses an old role put back, old `edge_props` put back, seven receipts the apply does not
    write, and a list that is not the expected one.
  - After the apply, `refresh_item_chunk_speakers` changes 0 rows and `derive_attribution` writes
    the stored rows again. The shipped list has the expected counts and sha and names §4's three
    items.
- **Mutants** (`mutate.py`, `mut_m93.sh`): 40, one per rule, write and verify check. The first
  run left 11 alive, each a missing test:
  - rule 2 for an edge-only entity;
  - an added edge's `published_at` and `content_type`;
  - verify's old-role and `edge_props` checks;
  - six receipt checks (other tables, stamps, quotes, sidecars, items, KG rows).

  The tests above were added for them. One of the 11, `write_edge_type`, was an equivalent mutant
  under the seed: it wrote `news_article`, the seeded items' own type. It was changed to write
  `podcast_episode` after it survived. That is a change to a check after seeing its result, put
  to the operator, who accepted it in the ingestion session the same day ("1 yes"). With
  that mutant, all 11 were killed, each by the test meant for it. After `_why_not` was split by
  rule (flake8's complexity limit), the full run again: 40 of 40 killed.
- **Gates:** `make gates-changed SINCE=origin/batch-4/public` printed `GATES: PASS`.
- **A development dry run** on `rhx_clone_rebuild4` as `migrator`, 2026-12-26, after the database
  session's re-gate ended and with 0 migrator sessions live (`q93_dry.py`): `dry_run` ok, 2,210
  receipts, 3 items, verify ok. Counts: quotes 126 re-credited and 3 uncredited, segments
  1,828, turns 57, chunks 88, attribution changed 75, `person_roles` 3, edges 5, refused 0.
  Receipts by table: `content_items` 3, `evidence` 129, `insight_attribution` 150,
  `item_entities` 5, `item_sidecars` 2, `person_roles` 5, `search_chunks` 88, `segments`
  1,828. Each equals §4 with the corrections above. A read after it found the rows as before (the
  three voices still unbound, bound to 11 and unbound; the quotes' credits unchanged). This is
  not the step-7 gate.
- **Registration:** done at 44173eda5 with 0091, 0092 and 0094 (0094's record, §6), with the
  operator's go for its line ("6 yes", 2026-12-26).

## 7. Measure

Dated: 2026-12-26T21:21Z

**The gate (2026-12-26, ingestion).** `scripts/measure/corpus_change_gate.py` on `g93` (`g92`, the
infra session's copy, with 0092 applied for real at 21:18:28-21:19:24Z, 49,594 receipts, verify
ok; so 0085-0089, 0091 and 0092 applied) at 133c64a87 (clean tree; docs only since 44173eda5),
rolled back, 21:20:42-21:20:47Z: exit 0, `computed_class: full`, `rows_changed` 2,210,
`gating_moves` {}, verify ok, `code_digest` `3f8f8f295e29…`. The report is
`0093_misattributed_quotes_listed.gate.json`. The password came from libpq's pgpass by path, with
a URL that carries none.

**Measured against §4, with §6's corrections:**

| Count | Measured | Predicted | Difference |
| --- | --- | --- | --- |
| quotes re-credited / uncredited | 126 / 3 | 126 / 3 | 0 |
| `evidence` rows changed | 129 | 129 | 0 |
| `segments` rows changed | 1,828 | 1,828 | 0 |
| turns rewritten (`item_sidecars`) | 57 turns, 2 rows | 57, 2 | 0 |
| `search_chunks` rows rewritten | 88 | 88 | 0 |
| `insight_attribution` rows (75 changed) | 150 | 150 | 0 |
| `person_roles` rows (3 roles) | 5 | 5 | 0 |
| `item_entities` rows (5 edges) | 5 | 5 | 0 |
| items stamped (`content_items`) | 3 | 3 | 0 |
| entries refused | 0 | 0 | 0 |
| rows changed in all | 2,210 | 2,210 | 0 |

0091 and 0092 ran before it on this clone. Every count equals the development dry run's on
`rhx_clone_rebuild4`, where neither had run. Whether either wrote a row of 0093's three items was
not checked by item id.

**Next:** 0093 is applied for real on `g94`, a copy of `g93`; 0094's gate then runs on `g94`.

### Revision 1: the measure again, on the revised module

Dated: 2026-12-27T23:11Z

Everything above this heading is of the module before Revision 1 (§4) and stands as written. This
block repeats it on 89de924fb (branch `db/b4-0093-measure`, clean tree), `PYTHONPATH` the
worktree's `src` (`podcast_scraper.__file__` is in the worktree), on the same rhx databases:
`g93` (0092 applied, 0093 not) as the gate's base, and `g94` (`g93` plus the old 0093). The
migrator's password came from libpq's pgpass by path, with URLs that carry none; the migrator
allows 2 connections, so each command ran alone.

**The clone read before the run** (23:03Z, read-only, `corpus_ro`): `select item_id, entity_id,
position from corpus.item_nodes where (item_id, entity_id) in ((2754,5091), (2736,50958),
(2419,104326), (2754,11), (2419,58423))` on `g93` returned 4 rows: (2419, 58423), (2736, 50958),
(2754, 11), (2754, 5091). Only (2419, 104326) has no node, as Revision 1 predicted; the
inference that the other two added edges have their node held.

**The gate** (`corpus_change_gate.py --migration 0093_misattributed_quotes_listed --database-url
postgresql+psycopg://migrator@127.0.0.1:33400/g93 --snapshot prod-pg-20261218T203156Z-2661f7e219c6
--out docs/changes/0093_misattributed_quotes_listed.gate.json`), rolled back, 23:03:10-23:03:16Z:
exit 0, `computed_class: full`, `rows_changed` 2,211, `gating_moves` {}, verify ok, code
89de924fb (`dirty: false`), `code_digest` `d47dc7f0cc0a…`, `plan_sha256` `dd506b82975e…`. The
report beside this record is the new one. Against the one it replaces, the differences are
`kg_persons_added` 1, `item_nodes` 1 in `rows_changed_by_table`, `rows_changed` 2,211, the verify
message's receipts (now naming `item_nodes` 1), the code, digest, plan and written hashes (item
2419's), and `measured_at`.

| Count | Measured | Revision 1's prediction | Difference |
| --- | --- | --- | --- |
| `item_nodes` rows inserted (entity 104326, item 2419) | 1 | 1 | 0 |
| `kg_persons_added` | 1 | 1 | 0 |
| quotes re-credited / uncredited | 126 / 3 | 126 / 3 | 0 |
| `evidence` rows changed | 129 | 129 | 0 |
| `segments` rows changed | 1,828 | 1,828 | 0 |
| turns rewritten (`item_sidecars`) | 57 turns, 2 rows | 57, 2 | 0 |
| `search_chunks` rows rewritten | 88 | 88 | 0 |
| `insight_attribution` rows (75 changed) | 150 | 150 | 0 |
| `person_roles` rows | 5 | 5 | 0 |
| `item_entities` rows (5 edges) | 5 | 5 | 0 |
| items stamped (`content_items`) | 3 | 3 | 0 |
| entries refused | 0 | 0 | 0 |
| rows changed in all | 2,211 | 2,211 | 0 |

The outcome (`build_outcome.py --migration 0093_misattributed_quotes_listed`, exit 0): see §8.

**The real apply on `g94`**, as `migrator` (`PODCAST_DATABASE_MIGRATOR_URL` a URL with no
password):

- before: the digest of `g94` with the old 0093 (`digest.sh`, below) differs from `g93`'s in
  `content_items`, `evidence`, `insight_attribution`, `item_entities`, `item_sidecars`,
  `person_roles`, `search_chunks`, `segments` and the projection tables;
- `upgrade undo --migration 0093_misattributed_quotes_listed --yes`, 23:05:26Z: exit 0, run 146:
  ok, 2,210 receipts, 3 items (the old apply's, run 144);
- `g94` against `g93`: equal in every table the digest reads except `content_items`, the 7
  projection tables (`cluster_reach`, `entity_item_counts`, `entity_type_counts`, `entity_weeks`,
  `person_rankings`, `topic_relations`, `topic_speakers`) and `corpus_revision` and
  `projection_builds`. The undo rebuilt the projections. `content_items` differs in 35 rows'
  `updated_at` only (the hash over the other columns is equal, 8,186 rows on both) and in none of
  the three items: `g93` took a later 0092 write (`updated_at` 2026-12-27 00:09:55Z) after `g94`
  was copied from it. So `g94` equals `g93` in every table 0093 writes, `item_nodes` included;
- `upgrade run --database --to 2.8.43 --yes`, 23:06:59Z: exit 0, run 147: ok, **2,211 receipts**,
  3 items; its stored result has `kg_persons_added` 1, `item_nodes` 1 in `receipts_by_table`, and
  verify ok;
- undo again, 23:07:49Z: exit 0, run 148: ok, 2,211 receipts. `g94` against the first undo's
  state: only the projection tables, `corpus_revision` and `projection_builds` differ (rebuilt);
  `item_nodes` is back to 180,405 rows, as `g93`;
- re-apply, 23:09:07Z: exit 0, run 149: ok, 2,211 receipts, the same counts, verify ok;
- the receipts of runs 147 and 149: 2,211 each; the same hash over target table, key, and the
  before and after images with `updated_at` left out, `-64333077541569847500` on both;
- the receipts of run 149 without `item_nodes`: 2,210, the same hash (`-71242354055171517895`) as
  the old apply's run 144, so the revision adds the one node and changes no other receipt;
- the corpus ledger on `g94`: 0093 `applied`, last run 149.

One command was not what §7's drill did. After run 147 I ran `upgrade run --database --to 2.8.43
--yes` again meaning to repeat §7's refused second apply (run 142). It did not refuse on "applied
already": it chose the next pending migration, 0094, and the outcome hook stopped it ("OUTCOME
HOOK: 0094_shared_name_voices_unnamed: the installed code is not the code that was measured"),
exit 3. No ledger row was written for it (runs 146 to 149 are the four above, 0094 has no run on
`g94`), and the refused second apply of 0093 itself was not repeated on the revised module.

**The digest** (`digest.sh` in the scratchpad: for each of 67 tables of schema `corpus`, the row
count and the sum of the first 64 bits of `md5(row::text)`, order independent; the four ledger
tables `migration_receipts`, `migration_runs`, `corpus_migrations` and `job_leases` and the
`segments_p*` partitions apart). `embeddings` and `podcast_word_timings` are counted only: the
read-only role's statement timeout cancelled their hash. The repo has no `s8_digest.py`; §8's
earlier scripts were in the ingestion session's scratchpad.

**Checks after the real apply on `g94`** (run 149, read-only, `corpus_ro`):

- (a) the edges with no node: `select count(*) from corpus.item_entities ie where ie.role in
  ('mentions','contributes_to') and not exists (select 1 from corpus.item_nodes n where
  n.item_id = ie.item_id and n.entity_id = ie.entity_id)`: **0** on `g94` (and 0 on `g93`). Not
  measured: its value with the old 0093 applied, which I did not read before the undo;
- (b) `item_nodes` holds (2419, 104326), position 26, props `{"label": "John"}`; the item's other
  24 nodes before it end at position 25. `item_nodes` has 180,406 rows on `g94`, 180,405 on `g93`;
- (c) `kg_artifacts_from_rows` (`db/artifacts_from_rows.py`) over all 8,186 items in chunks of 500
  (`check_cd.py`): no exception, 8,175 artifacts, 4.2 s. Item 2419's artifact has 27 nodes
  (`g93`: 26), including `person:john`, and a `CONTRIBUTES_TO` edge from `person:john` to its
  podcast. 2736: 28 nodes and 29 edges (`g93`: 28 and 28); 2754: 27 and 28 (`g93`: 27 and 28).
  2419's edge count is 27 on both: `g93` had two `CONTRIBUTES_TO` edges for 58423 (its roles host
  and guest), `g94` one for 58423 and one for 104326;
- (d) the reader's note, from rows (`check_cd.py`, `item_docs_from_rows` with the defaults 250
  and 50 tokens and `_episode_fingerprint` with a fixed model id, `g93` against `g94`): for the
  three items and 40 other items (a random sample of seed 93), the fingerprint changes for 2419
  alone. Item 2419 has 76 documents on `g93` and 77 on `g94`: the one added is
  `kg_entity:sha256_b9a72e57…__brilliantexperience.podbean.com/d38b8e68-…:person:john`; none is
  removed and none changed. The fingerprints of 2736 and 2754 and of the 40 others are equal. So
  2419's fingerprint input changes, by exactly the one `kg_entity` row. **Not measured:** an index
  build (no LanceDB index was read or written), so 2419's re-embedding by the next incremental
  build is read from the fingerprint, not seen; and the other 8,143 items' fingerprints, which no
  receipt touches (the receipts name 3 items) and which I did not compute.

**Not covered here:** the old module's §7 numbers are not repeated beyond the table above (every
other count equals them); the column-by-column read, the gating rows, `check-corpus`, the
after-state read through `intents.item_segments`, the stamps and the projections comparison of
§8 were not re-run on the revised module; the search index; prod.

## 8. Verdict

Dated: 2026-12-27T01:08Z

**`make ci-fast`.** Met (Database, 2026-12-27, at a81bb4209 on public/b4-land-0095, with the test database): `make ci-fast` exit 0 (`=== ci-fast DONE 2026-12-27 09:12:14 ===`; mypy `Success: no issues found in 2419 source files`; tests 15,497, 2,081, 105 and 33 passed; docs and build exit 0). The security audit printed `SECURITY AUDIT FAILED - reported, NOT blocking (local run)` for the shared venv's filelock 4.2.11, lxml-html-clean 0.4.6 and transformers 5.13.1, which pyproject's floors already exclude; CI resolves them fresh. This migration's own file, `tests/integration/upgrade/test_m0093_misattributed_quotes_listed.py`, run alone on the same tree: 38 passed, 0 failed.

Review budget: minutes 5, tokens 60000

**The builder's evidence (ingestion, 2026-12-26 to 27).** Scripts in the ingestion session's
scratchpad, `item82/`. Each reads as `migrator` with the password from libpq's pgpass by path, and
the URL carries none.

- **The real apply on `g94`** (a copy of `g93`, `apply_0093_g94.py`), run 140,
  21:24:06-21:24:11Z: ok, 2,210 receipts, verify ok. The counts are the gate's (§7).
- **Every table, `g93` against `g94`** (`s8_digest.py`, 83 tables, the 4 ledger tables apart).
  Only `content_items`, `evidence`, `insight_attribution`, `item_entities`, `item_sidecars`,
  `person_roles`, `search_chunks` and `segments` (and its partitions) differ. `embeddings`,
  `insights`, `insight_support`, `insight_mentions`, `entities`, the `identity_*` and `cluster_*`
  tables and every projection table are equal.
- **Column by column** (`s8_cols.py`, `g94` against `g90`, with 0091 to 0093): PASS. Every
  changed row is a receipt of 0091 to 0093, and it differs only in the columns they write. With
  0093's share given as the total less 0091's and 0092's:
  - `segments`: 47,748 rows (1,828), in `speaker_id`, `speaker_label` and `speaker_role`;
  - `evidence`: 1,706 (129), in `speaker_id`;
  - `search_chunks`: 1,279 (88), in `speakers`;
  - `content_items`: 39 (3), in `updated_at`;
  - `item_sidecars`: 2, in `body` and `updated_at`;
  - `insight_attribution`: 1,096 added and 75 removed (75 and 75);
  - `person_roles`: 3 added and 2 removed;
  - `item_entities`: 3 added and 2 changed in `edge_props`.

  No item outside the 39 differs in these tables. The allowed columns are the union over 0091 to
  0093, so on this clone 0092's rows are held only to that union; `g93`'s check holds them to
  `speaker_id`. This is §4's "every other voice's segments in the three items, and every segment
  column not named above"
- **The gating rows** (0072's `scoreboard_rows.sql`, `s8_score.py`): the same on `g90`, `g92`, `g93`, `g94`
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
  (3,130 insights made not surfaceable); that 0087 is their cause is not traced row by row
- **`check-corpus`** (`s8_cc.py`, the 37 checks): the same result for every check on `g93` and
  `g94`. Failing on both: `natural_id_refs` 387 and `news_publisher_ids` 160. §4's before set,
  from 0092's record, has `natural_id_refs` 377, measured on `rhx_clone_rebuild4` before 0085 to
  0089. On `g90`, which has 0085 to 0089 applied, it is already 387. So the 10 come before 0091,
  and nothing in 0091 to 0094 moves them (database session, 2026-12-26).
- **The after-state** (`s8_after.py`, `g93` against `g94`, through `intents.item_segments`, raw and
  adfree): 3,108 segment rows on each side. Of these, `speaker` changed in 1,828, `speaker_label`
  in 1,542 (770 + 772) and `speaker_role` in 772. No text changed and 3 voices changed. 88 chunks
  and 129 quotes changed speaker, and `updated_at` moved for exactly the 3 items.
- **The second apply, undo and re-apply on `g94`:**
  - run 142, 2026-12-27T00:15:50Z: refused, "0093_misattributed_quotes_listed is applied already";
  - run 143, undo: ok, 2,210 receipts. Against `g93`'s digest only the 8 projection tables differ.
    They were rebuilt by the undo (`upgrade/rows.py:1398`, `:1453-1457`) as build 36, at 00:15:52Z;
  - run 144, re-apply, 00:20:48Z: ok, 2,210 receipts, the same counts (quotes 126 and 3
    uncredited, segments 1,828, turns 57, chunks 88, attribution changed 75, `person_roles` 3,
    edges 5, refused 0) and verify. Against `g94`'s digest before the undo, `content_items`,
    `item_sidecars` and the 8 projection tables differ;
  - `content_items` and `item_sidecars` (`s8_stamps.py`, against `g90`):
    - no row outside the receipts differs, and every row with a new `updated_at` is a receipt's:
      39 `content_items` rows (1 + 35 + 3) and 2 `item_sidecars` rows;
    - the two sidecar bodies differ from `g90`'s, which is 0093's turns write;
    - apply runs 140 and 144 name the same rows, 3 and 2, and their `after` states without
      `updated_at` are equal.

    PASS.
- **Projections** (`s8_proj.py` on `g94`; Database's ask). Build 36 holds the rows without 0093.
  Against a fresh build (37; the only input that differs is `corpus_revision`), compared by content
  with `build_id` left out:
  - `entity_item_counts` differs by content, at 112,329 rows on both;
  - `entity_type_counts` goes from 117,309 to 117,310 rows, `entity_weeks` from 149,923 to 149,924,
    `person_rankings` from 2,858 to 2,859 and `topic_speakers` from 66,732 to 66,761;
  - `cluster_reach` and `topic_relations` are equal.

  0093 moves projection content in those five tables, from its edges and roles.
- **Disjointness** (`disjoint_g95.py`): 0093's 2,210 receipts and 3 items share no row and no item
  with 0091, 0092 or 0094. `DISJOINT: PASS`. This closes §7's "whether either wrote a row of
  0093's three items was not checked by item id".
- **The ledger on `g94`** (`s8_ledger_runs.py`): 136 (0091), 138 (0092), 140 apply ok, 142 apply
  refused, 143 undo ok, 144 apply ok, and no lease. Step 8 added 142 to 144.

**§4's spot checks** (`s8_spot_0093.py` on `g94` after the re-apply, and `g93` for (e)'s unchanged
chunks). The excerpts are in the scratchpad (`s8/spot_0093_excerpts.txt`), not here, because they
hold names.

- (a) PASS: segments 2754 (8262, 13) and (8262, 574) and 2736 (8208, 0) and (8208, 479) carry the
  guest's label and person, with role `guest`. 2419 (7257, 0) and (7257, 459) carry 104326. Turns
  2754 `t0001` and `t0111` and 2736 `t0000` carry the guest's label and role `guest`. 2736 `t0000`
  spans segments 0 to 499, the one-turn sidecar of Not covered, and the write reached it.
- (b) PASS: for 2754 and 2736, the first, the middle and the last two credited quotes of
  `list_by_id.tsv`, and 2419's one quote, carry the listed person.
- (c) PASS: the 3 uncredited quotes have no speaker, and the 3 UNCLEAR quotes still read 11.
- (d) PASS:
  - `person_roles` holds (2754, 5091, guest), (2736, 50958, guest) and (2419, 104326, host), and no
    `mentioned` row for the first two;
  - the `contributes_to` edges carry `kg_rows.tsv`'s `edge_props`;
  - the gate shows `person_roles` 5 and `item_entities` 5. §4 (d) says `person_roles` 3; §6's
    correction makes it 5, because a role change is a delete and an insert.
- (e) PASS: the 9 listed chunks equal `chunks_rewritten.tsv`'s after column. 216366, 215763 and
  206205 are not in the file and equal their values on `g93`.
- (f) PASS: the 75 insights of `attribution_changed.tsv` are attributed to their `person_after`
  only. Verify checks every attribution row of the three items against `first_speakers`.
- (g) The cases of `tests/integration/upgrade/test_m0093_misattributed_quotes_listed.py`: a span out
  of the voice, a second label, and the four selections that are not the list. Their result is in
  the ci-fast log (owed above). They were not run on a clone.
- (h) PASS: the undo restored `g93`'s state, the projections apart, and the re-apply wrote the same
  rows (above).
- (i) PASS: the gate's `rows_changed_by_table` sums to 2,210, equal to the receipts. §4 (i) says
  2,133; §6's correction makes it 2,210.

**The builder's verdict: GO WITH CONDITIONS.** Every count is §4's with §6's corrections, the class
is full, the undo and re-apply reconcile, and the spot checks that ran pass. The condition:

- **C1** A green `make ci-fast` on the landing tree, from Database, with the test cases above among
  its passes.

**The gate, run again at the landing tree (2026-12-27, the database session's ask).** The first
gate (§7) ran at 133c64a87 (clean tree), with `code_digest` `3f8f8f295e29…`. The landing tree, a58452017,
differs from it in `src` by one commit, 4e4f38eee. That commit adds `forget_item_fingerprints` to
`search/two_tier_rows.py` and the `--reindex-items` flag to `search/cli_handlers.py`, and it only
adds lines: 344 added and none removed, over 4 files, 2 of them tests. The digest moved, so the
migration's import closure reaches those modules. The migration module and its list file have no
commit since 133c64a87. The gate ran again on `g93` at a58452017 (clean tree), rolled back, at
01:15:28Z: `computed_class: full`, `rows_changed` 2,210, verify ok, `code_digest` `1c598573bb03…`,
snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`,
`code_digest` and `measured_at` differ, compared key by key. The report beside this record is the
new one.

**The step-8 review (2026-12-27).** One fresh reviewer: a sonnet agent, not the builder, launched
with the budget above, on the record at a58452017. Its block follows as it returned it, with the
scratchpad paths shortened: `$R` is the `public/b4-land-0095` worktree and `$S8` is `item82/s8/` in
the ingestion session's scratchpad.

```text
REVIEW 0093_misattributed_quotes_listed  2026-12-27  commit a58452017  reviewer sonnet step-8 reviewer  minutes 7
INPUTS READ: $R/docs/guides/CORPUS_CHANGE_HOWTO.md (Step 8, lines 170-370); $R/docs/changes/0093_misattributed_quotes_listed.md (all); $R/docs/changes/0093_misattributed_quotes_listed.gate.json; $R/src/podcast_scraper/upgrade/lists/0093_misattributed_quotes_listed.json (counts, voices, KG entries); $R/docs/changes/0093_misattributed_quotes_listed/{list_by_id,kg_rows,chunks_rewritten,attribution_changed,turns_rewritten}.tsv (heads and row counts) and segments_changed.tsv (header and 1,828 rows); $S8/{after_0093,excerpts_0093.txt,spot_0093_excerpts.txt,spot_0093,undo_0093,reapply_0093,stamps_g94,cols_g94,proj_g94,cc_g93,cc_g94,score}.json; $R/tests/integration/upgrade/test_m0093_misattributed_quotes_listed.py (lines 620-730, case names); `git -C $R log --stat 133c64a87..a58452017 -- src scripts tests`; the migration's import block. (R and S8 as in the launch prompt.) Not read: disjoint_g95.py output, digest_g9x.json, 0094's files.

PREDICTION vs GATE: 17 rows in §4's table, 14 equal; differs: 
- `insight_attribution` receipts: predicted 75 / measured 150 / cause in record (§6: key is (insight_id, person_id), so each change is a delete plus an insert) / accepted.
- `person_roles` rows: predicted 3 / measured 5 / cause in record (§6: key is (item_id, person_id, role), and Rows.update refuses a key change, so 2 delete+insert pairs and 1 insert) / accepted.
- receipts total: predicted 2,133 / measured 2,210 / cause in record (§6: 2,133 + 75 + 2 = 2,210; I checked the arithmetic) / accepted.
- second apply: predicted refusal by rule 1 / measured refusal by the framework ("applied already", run 142) / cause in record (§6 says the framework refuses first, and a test covers rule 1) / accepted. The refused run's receipt count is not printed. Undo reverses exactly 2,210 receipts, which are the apply's alone, so the refused run wrote none.
- Unchanged: evidence 129, segments 1,828, sidecars 2 (57 turns), chunks 88, `item_entities` 5, stamps 3, refused 0, other tables 0 (the gate's `rows_changed_by_table` has exactly 8 tables), `item_segments` speaker 1,828 (after_0093.json), the voice and turn counts.
- Two predicted rows are not a gate number: "quotes credited to 11 that are the guests': 125 to 0" and "readers: 0 rows". The first rests on the list (67 + 58 = 125) and spot (b) and (c). Neither is a gate row.
- Gating rows: the record's §8 reports insights 177,077, S1 23,966 and S1c 3,130, against §4's 177,079, 23,967 and 0. Cause in record: already present on g90, and the same on g90 through g95 (score.json confirms). 0093 moves none of them. The attribution of the S1c 3,130 to 0087 is stated as "not traced row by row". Accepted for 0093, but see OPEN CALLS.
- `check-corpus`: g93 and g94 identical (cc_g93.json, cc_g94.json). Failing: `natural_id_refs` 387 and `news_publisher_ids` 160. §4 said 377; the record's cause is that 0085-0089 moved it before 0091. Accepted.

REQUIRED ITEMS: segment per verdict 3/3 voices, 6/6 non-RIGHT quotes, but not per RIGHT quote (126 of 126 absent; `verdicts_sha256` is null and no verdicts file is attached); refusals 0 at the gate, and 6 non-credited candidates listed (3 uncredits, 3 UNCLEAR) plus 13 test refusal cases listed; code clean 133c64a875357da735c26828c8d3ffd34f9aa350 (`dirty: false`; the landing tree is a58452017, see OPEN CALLS); undo recorded (run 143, 2,210 receipts, g94 equals g93 except the 8 projection tables, which the undo rebuilds); second apply recorded (run 142 refused, 0093 "applied already"; re-apply run 144 wrote the same 2,210 and the same counts, verify ok); census vs gate suffixes equal (`rows_changed_by_table` content_items 3, evidence 129, insight_attribution 150, item_entities 5, item_sidecars 2, person_roles 5, search_chunks 88, segments 1,828 = 2,210, matching §6's corrected receipts row and the dry run; derived surfaces in §8 and §10: 5 projection tables move, search index no step, `check-corpus` unchanged); not-covered present (8 items) but thin on the two points under OPEN CALLS 3 and 4; ci-fast log missing (owed; this is the record's C1).

AFTER-STATE READ: 3 changed voices read (the full set; the cap is 10), 3 right, 0 wrong. I read each as before and after at 3 segments (excerpts_0093.txt): the 2754 guest voice now carries the guest's label and person (role guest); the 2736 voice carries the guest's label, person and role guest (was host); the 2419 voice carries the host person, label and role unchanged. Spot checks 8 of 9 pass as the record reports them (a, b, c, d, e, f, h, i). (g) is unrun, pending ci-fast; the test file has the matching cases (`span_out_of_voice`, `second_label`, and `quote_missing`, `quote_extra`, `voice`, `kg`, each asserting a digest unchanged and 0 receipts). For (b) and (e), spot_0093.json holds a pass boolean (the nine quote ids read are listed for (b)), not the per-row values, so I read those two as the builder's flags.

OPEN CALLS:
1. Digest moved (3f8f8f295e29 at the gate; the landing tree's has changed). Judgment: not material to the migration. `git log --stat 133c64a87..a58452017 -- src` shows only `search/cli_handlers.py` and `search/two_tier_rows.py` (plus 2 tests), and m0093 imports only `db.graph`, `db.schema`, `db.search_chunks_writer`, `db.viewer` and `upgrade.rows`. I did not check transitive imports or how the digest is computed. The record must say this (C2), and any digest-equality check at landing will fail on it.
2. 126 RIGHT quotes carry no per-quote deciding segment in the record. Judgment: the voice-level reader evidence plus rule 3 (span wholly in the voice, 129 of 129) is defensible, but the method asks for a segment per verdict, so I read this as a gap to close or have accepted (C3).
3. By-voice relabel makes host speech inside the guest voices wrong. 2736 seq 0-2, 20, 26, 183 and 2754 seq 95 and 104 carried the host's name before and now carry the guest's. In the 2736 excerpt, seg 0's text still opens with the host's inline name while the label is now the guest's. The record's Not covered says only that the label fix "keeps" them. Accepted as the operator's decision 3, but the not-covered line should say the count flips from host-named to guest-named (C4).
4. Segment text keeps the old inline "Name:" prefix. In the 2754 excerpt (8262, seq 13), the guest's answer text still opens with the host's short name while the label is the guest's. The record does not address inline prefixes (it covers `context` and `bridge` only). I do not know whether a transcript view shows the prefix, or how many segments carry it. Accepted only if the record says so (C4).
5. The 3 UNCLEAR quotes stay credited to the host (11), but their start segments (2736 seq 0-2 and 24-26, 2754 seq 276-280) are now labelled and bound to the guest. This is a quote-vs-segment disagreement in served rows, and writer rule `_name_segment_speakers` makes segments follow quote credit. Accepted as decided (§3 decision 2); worth stating in Not covered.
6. S1c is 3,130 on every clone from g90 to g95, and the report template says it must be 0. 0093 does not move it. The record attributes it to 0087, untraced row by row. Not 0093's, but the operator should see it at step 9.
7. The record's "Verdict" line is "The builder's verdict:", not a line starting `Verdict:`. Irrelevant if this is not a regime migration; I did not check build_outcome's matcher.
8. 2736's one-turn `turns` sidecar (a turn spanning segments 0-499) now reads as guest for the whole episode. Listed in Not covered, and the write reached it (spot a).

DOUBTED NUMBER: none. S1c 3,130 and `natural_id_refs` 387 differ from §4's baseline, but the record shows them identical on g90, g93 and g94, so they are not 0093's. No re-measure is requested.

VERDICT: GO WITH CONDITIONS  Every gate and census number equals §4 with §6's recorded corrections and the undo and re-apply reconcile, but ci-fast is still unrun and three record gaps (digest, per-entry evidence, not-covered) are open.

C1 A green `make ci-fast` on the landing tree (Database's run), with the 38 cases of `tests/integration/upgrade/test_m0093_misattributed_quotes_listed.py` among its passes, its line written into §8. This stays the record's C1.
C2 §8 states that the gate was measured at code digest 3f8f8f295e29 on 133c64a87, and that the landing tree (a58452017) differs only in `search/cli_handlers.py` and `search/two_tier_rows.py`, none imported by m0093. Alternatively, the gate is re-run on the landing tree.
C3 The record attaches the reader's per-candidate verdicts (so `verdicts_sha256` is not null), or states that the 126 RIGHT quotes rest on the voice-level evidence plus rule 3, with the operator accepting that.
C4 Not covered gains: (a) the host speech inside the guest voices (2736 seq 0-2, 20, 26, 183; 2754 seq 95, 104) now carries the guest's label, where it carried the host's before; (b) the inline "Name:" prefix in segment text (e.g. 2754 seq 13) still names the host for the guest's turns, with whether a listener sees it, or why not; (c) the 3 UNCLEAR quotes' start segments are bound to the guest while the quotes stay credited to the host.
```

Verdict: GO WITH CONDITIONS

- **C1** A green `make ci-fast` on the landing tree, with the 38 cases of
  `test_m0093_misattributed_quotes_listed.py` among its passes. Owed: the database session, once on
  the landing tree.
- **C2** The digest statement. Met: the gate paragraph above, and the gate run again at a58452017.
- **C3** The per-quote verdicts. There is no verdicts file (`verdicts_sha256` is null). The 126
  RIGHT quotes rest on the reader's verdict for each of the 3 voices plus rule 3, each quote's span
  wholly inside its voice (129 of 129). No quote has a deciding segment of its own. Owed: the
  operator's acceptance of that, at step 9.
- **C4** Not covered gains the three items. Met: (a), (b) and (c) below.

**Outcome (2026-12-27):** built from the gate on `g93` at a58452017 (clean tree; `code_digest` `1c598573bb03…`) by `scripts/measure/build_outcome.py`: `src/podcast_scraper/upgrade/outcomes/0093_misattributed_quotes_listed.json`, outcome ac2d2b64b13b29bfbe1cd51fb2ec0a30b6d233ff684762f34940420b7bfb884d.

### Revision 1: the verdict again

Dated: 2026-12-27T23:12Z

Everything above this heading is of the module before Revision 1: the `make ci-fast` line, the
step-8 review at a58452017, its verdict and its outcome. None of it is evidence for the revised
module (§4, Revision 1). What is measured on the revised module is in §7's Revision 1 block.

**The builder's verdict on Revision 1: GO WITH CONDITIONS.** The deciding number: 2,211 receipts
and every count of §4's table as §6 corrects it, with `item_nodes` 1 and `kg_persons_added` 1, are
Revision 1's dated prediction exactly (0 differences in 13 rows); the edges with no node are 0; item
2419's KG reads from rows; the undo and re-apply write the same 2,211 receipts. The conditions:

- **C5** A green `make ci-fast` on the landing tree of the revised module, with its tests among the
  passes (42 in `test_m0093_misattributed_quotes_listed.py`, by §4's count). I did not run it, and
  I ran no test in this measure.
- **C6** A fresh step-8 review of Revision 1, never the builder, the step-5 agent or the
  Revision 1 acceptance reader, with a `Review budget:` line and the step-8 block. None was
  launched here.
- **C7** The outcome below, built from the gate on `g93` at 89de924fb, named in the record's last
  `Verdict:` line (`outcome <sha256>`). `build_outcome.py` accepted the record's existing last
  `Verdict:` line, the one for the module before the revision; the line does not name this
  outcome.

**Outcome (2026-12-27, Revision 1):** built from the gate on `g93` at 89de924fb (clean tree;
`code_digest` `d47dc7f0cc0a…`) by `scripts/measure/build_outcome.py --migration
0093_misattributed_quotes_listed` (exit 0): `src/podcast_scraper/upgrade/outcomes/0093_misattributed_quotes_listed.json`,
outcome 29bc33f56560e00b39fc431fb82b8072c3d7b4377e44505a5c4185bae6190777. It replaces the outcome
of the paragraph above (ac2d2b64…).

**Not covered by this verdict:** §8's column-by-column, gating-row, `check-corpus`, `item_segments`
after-state, stamps and projections reads, and §4's spot checks (a) to (c) and (e) to (g), were
not re-run on the revised module. Their results above are of the module before the revision; the
digest comparison here shows `evidence`, `segments` and the other tables 0093 writes equal to the
old apply's, except `item_nodes`, which gains the one row (and `content_items`' and
`item_sidecars`' `updated_at`, which move with each apply). The index build, prod, and the
projections after the new apply (which were not rebuilt) are not measured.

### Revision 1's step-8 review

Run by a fresh agent launched by the public session (it took no part in building, step 5 or the fix
proposal), from files only; the public session checked the outcome sha256 and check-corpus's
`item_nodes` reads itself, and wrote the node's label as the listed voice's after-label to keep a
name out of this record.

Review budget: minutes 10, tokens 150000

```text
REVIEW 0093_misattributed_quotes_listed  2026-12-27  commit 13c3839ba  reviewer sonnet subagent (fresh, revision 1, 23:14Z)  minutes 2
INPUTS READ: docs/guides/CORPUS_CHANGE_HOWTO.md (Step 8); this record's §4, §5, §7 and §8 Revision 1 blocks, the original §8, §10 and Not covered; the gate report and its diff from 6963412a0; git diff 6963412a0..13c3839ba -- src tests; db/artifacts_from_rows.py:205-250
PREDICTION vs GATE: 13 rows, 13 equal; differs: none
REQUIRED ITEMS: refusals 0 at the gate, the new rule-5 refusal tested (edge_without_node); code clean 89de924fb; undo recorded (run 148, 2,211); second apply PARTIAL (re-apply runs 147 and 149, 2,211 each, same hash; the refused second apply not repeated on the revised module); census vs gate equal; not-covered present; ci-fast log missing (C5)
AFTER-STATE READ: the node (2419, 104326) at position 26, label the listed voice's after-label: right; the 3 voices' excerpts unchanged by the revision, not re-read
OPEN CALLS: the node takes the after-label: right; the label is the voice's label, as 0072 writes: accepted; the refused second apply not repeated: accepted (rule 1 and the applied-already refusal are untouched code); C3 still owes the operator at step 9
DOUBTED NUMBER: none
VERDICT: GO WITH CONDITIONS  the 13 predicted numbers equal the gate and the code change is right; ci-fast is unrun on the revised tree and check-corpus must be re-run, read-only, because it reads item_nodes
```

Conditions: C5 (`make ci-fast` green on the landing tree, 0093's integration tests among the passes),
C7 (the last `Verdict:` line names the outcome sha), C8 (check-corpus, read-only, on the clone after
the revised apply, equal to its earlier result). C3 carries over. Findings 3-5 are low: the outcome
JSON's `conditions` and `verdict` fields still carry C1-C4's text (accepted stale below, so the
outcome sha named in C7 does not move); `assert eid is not None` in `_write_kg` is documentation only,
since rule 2 refuses a non-person first; `_voice_label` takes the first listed voice of a person in
an item, and no listed item has two.

### C8: check-corpus on the revised apply

2026-12-27T23:20Z, the database session, read-only as `corpus_ro`, code 13c3839ba: `db check-corpus`
on `g93` (at 0092) and on `g94` (after runs 146-149), all 37 checks (36, then `news_publisher_ids`
with `PODCAST_PUBLISHERS_FILE` set to the registry the clone is served with). Every check gives the
same result on both: 36 PASS, `natural_id_refs` FAIL 387 on both, as before the revision (§7). The
new `item_nodes` row changes no check's result. C8 is met.

The outcome JSON's `conditions` and `verdict` fields are accepted stale: they carry the first
measure's C1-C4, and rebuilding them would move the outcome sha this record names.

### C5: make ci-fast on the landing tree

2026-12-28, the ingestion session on the X3, a clean detached checkout at c60f3121b: `make ci-fast`
EXIT=2 on one case. Every static stage passed; the unit tier gave 1 failed, 15,496 passed, 87
skipped. The failure is `test_rows.py::test_the_gate_script_writes_the_report_for_a_migration_on_rows`,
which asserts a masked password in the clone URL, and that run's test URL carries none (its password
comes from a pgpass file); it is proven by CI on the push, not here. The later stages, run by
test-fast's own commands without coverage: integration 2,085 passed, 46 skipped (0093's cases among
them); e2e 136 passed and 33 passed (ML); `make docs` and `make build` exit 0. Not covered here:
the coverage combine, and the masked-password case under a URL with a password.

Verdict: GO WITH CONDITIONS, revision 1, outcome ff77ae7831f9f0c33bfdf56d4f4f171c1b72e293cfd488c88ed96fd749bb135e.

- **C3** The per-quote verdicts: open, owed to the operator at step 9.
- **C5** A green `make ci-fast` on the landing tree: met (above), but for test_rows' masked-password case, which CI proved on 9f5192c49.
- **C7** This line names the outcome: met.
- **C8** check-corpus on the revised apply equal to before: met (above).

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate on `g93` (at 0092) at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 2211, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. The outcome was built with `--root` on the record as of 7ec3669c2, the version the stale-accepted `conditions` and `verdict` fields come from; against outcome 29bc33f5 only `code_sha` and `code_digest` differ. Outcome 60b350cf. It replaces outcome 29bc33f5.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate on `g93` (at 0092) at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 2211, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome c3159ec0cde2ca432a8cd678859571750cfe0b82d87b524e7a70877be771469c. It replaces outcome 60b350cf.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `content_types.py`, `upgrade/registry.py`). The gate on `g93` (at 0092) at c04764011 (clean tree), rolled back: `computed_class: full`, `rows_changed` 2211, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome ff77ae7831f9f0c33bfdf56d4f4f171c1b72e293cfd488c88ed96fd749bb135e. It replaces outcome c3159ec0.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

1. Prod applies 0093 in registry order (2.8.43, after 0092), as `migrator`, on the operator's go in
   the acting session's chat. Before it, the §2 reads run again on prod's restore. A different
   count, credit, label or KG row reopens §4.
2. Projections: 0093 moves `entity_item_counts`, `entity_type_counts`, `entity_weeks`,
   `person_rankings` and `topic_speakers` (§8). The deploy builds them once, after the last
   migration (A30 in `docs/wip/batch4-plan-20261225.md`, the database repo, checked as published),
   as 0087's §10 step 5 (`docs/changes/0087_unquoted_insights_not_surfaceable.md`, "10. Before
   apply / deploy").
3. Search index: no step. `_episode_fingerprint` (`search/two_tier_indexer.py:285`) hashes each
   row's id and text, and 0093 changes no text. No LanceDB row holds a speaker, because
   `_episode_documents` (`:725-757`) sets none and the aux table has no speaker column. A quote's
   `speaker_id` reaches only `search/metadata.json`, through Common's `index_rows_db.py`. That
   file's two readers, the chunk-offset verifier and the interest index, read no speaker, and it is
   rewritten whole by every build that writes (`two_tier_indexer.py:1173-1175`). Which rows the
   index holds does not depend on a speaker (`db/graph.py:515-541`). `search_chunks.speakers` is
   0093's own write (agreed with the database session, 2026-12-26). The KG edges 0093 adds
   reach the index's `kg_entity` rows only through `item_nodes`. Revision 1 (§4) writes one node,
   104326 in 2419, so 2419 gains one `kg_entity` row, its fingerprint changes, and the next
   incremental index build re-embeds 2419 alone; no separate step is needed, and no other item's
   fingerprint moves.

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Prod: every number is the clone's.
- The writer and run that credited the guests' quotes to the host (§1).
- The 3 UNCLEAR quotes: 2754 seq 276-280, 2736 seq 0-2 and 24-26 (§2), left as stored.
- Speech of the other person inside a voice, which the by-voice label fix keeps: host speech in
  SPEAKER_01 at 2754 seq 95 and 104 and at 2736 seq 0-2, 20, 26 and 183; guest speech in
  SPEAKER_00 at 2754 seq 7.
- Other items of the same feeds with the same naming shape: not searched beyond the item-3 pairs
  and 2736.
- `speaker_diagnostics` keeps the naming stage's trace (decision 10).
- 2736's `turns` sidecar holds one turn for the whole episode: a turns defect of its own.
- The reader read text, not audio.
- §4's negative controls (g) ran on the integration test's seeded corpus, not on a clone (§8).
- (C4 a) Host speech inside the guest voices, 2736 seq 0-2, 20, 26 and 183 and 2754 seq 95 and
  104, carried the host's label before the apply and carries the guest's after it.
- (C4 b) Segment text keeps its inline name prefix: for example 2754 seq 13, the guest's answer,
  still opens with the host's short name while its label is the guest's. Whether a listener or
  reader sees that prefix where the transcript is served, and how many segments carry one, is
  not checked.
- (C4 c) The 3 UNCLEAR quotes stay credited to the host, while their start segments (2736 seq 0-2
  and 24-26, 2754 seq 276-280) are now labelled and bound to the guest.
- A deciding segment for each of the 126 RIGHT quotes (§8, C3).
