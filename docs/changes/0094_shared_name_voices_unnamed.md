---
id: 0094_shared_name_voices_unnamed
class: full
status: open
issue: none (the database session's item 3, batch 4 item A16 4e; confirmed by the operator in the ingestion session, 2026-12-26)
touches:
  - src/podcast_scraper/upgrade/migrations/m0094_shared_name_voices_unnamed.py
  - src/podcast_scraper/upgrade/lists/0094_shared_name_voices_unnamed.json
---

# 0094: in three episodes, the voice that wrongly shares a host's name is unnamed

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change would write a voice's `segments.speaker_label`, `speaker_id` and
`speaker_role`, and the rows derived from them, which a listener sees: the name on a transcript
turn, a quote's speaker, a search hit's speakers. The gate report decides the class at step 7.

Status: §1 to §5 are filled, and §3's decisions are confirmed by the operator. No module exists.

## 1. Intake

- The defect. In 22 served items, two diarized voices that converse are bound to one person
  (roster.py's conversing rule: at least 10 alternations, each voice at least 5% of the talk). Two
  people who talk to each other cannot both be that person.
- The check (item 3, the database session, 2026-12-26). For each pair, the stored adfree text of
  either voice was searched for a first-person self-statement of the bound name ("I'm", "I am",
  "my name is", "this is", "it's", "<name> here"; `q94_self.py`). 19 pairs have none in either
  voice. 3 pairs have one, and a fresh reader confirmed all 3 (§2). The confirmed voice keeps the
  name, and the other voice is the wrong one.
- The decision (the database session, 2026-12-26; confirmed by the operator in the ingestion
  session the same day: "1 yes to all"): a list migration unnames the wrong voice of the 3
  confirmed pairs. The 19 unconfirmed pairs stay as they are in batch 4, listed in §2 as not
  confirmed by any stored evidence; the rank change for them is batch 5's.
- Reading list:
  - `docs/guides/CORPUS_CHANGE_METHOD.md`;
  - the 0083 and 0091 records (a measured list over `segments`, `search_chunks.speakers`,
    receipts);
  - the 0093 record (a voice's label, role and `turns` entries corrected by voice; quotes
    uncredited when they are another person's);
  - Common `stages/providers/ml/diarization/roster.py` (`_alternations`, the conversing rule,
    :1770-:1800);
  - Common `stages/gi/db_write.py` (`_name_segment_speakers`);
  - `upgrade/rows.py`;
  - the reads named in §2.
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: voices bound to a person whom stored evidence shows to be another voice
of the same item.

Baseline: `rhx_clone_rebuild4`, read-only, as `corpus_ro`, 2026-12-26. The clone has no snapshot id;
it is named by its newest applied migrations, 0082 to 0084 (2026-12-21). Scripts in the ingestion
session's scratchpad, `item82/`:

- `q4e_read1b.py`: the 22 conversing pairs;
- `q94_self.py`, `q94_ctx.py`: the self-statement search and the reader's packet;
- `q94_facts.py`: the voices, quotes, turns and diagnostics;
- `q94_packets2.py`: the second readers' packets (1612, 3328);
- `q94_art.py`: the list's effect and the by-id files.

**The reader** (a fresh sonnet reviewer, 2026-12-26, read-only, 4 minutes, from a packet: each
self-statement hit with 4 segments either side, and each episode's opening). It confirmed 3 of 3,
refused 0, and found 0 unclear. Its evidence per pair, with which segments are merged:

| Item | Keeps the name | Unnamed | The reader's evidence | Merged segments |
| --- | --- | --- | --- | --- |
| 1612 | SPEAKER_02 | SPEAKER_00 | SPEAKER_02 addresses the other host by name (seq 14, 17); SPEAKER_01 addresses the next speaker by the bound name (seq 15) and SPEAKER_02 answers (seq 17) | seq 13, the hit itself, holds both hosts' "I'm …" lines, so the confirmation rests on seq 14, 15 and 17 |
| 3328 | SPEAKER_01 | SPEAKER_00 | seq 15 "I'm <name>." in a clean single-voice segment, then the show's intro (seq 16); seq 0 opens the show in the same voice | none; but the packet held no SPEAKER_00 text, so the reader could not test the call from that side |
| 3538 | SPEAKER_04 | SPEAKER_02 | seq 138 "I'm <first name>", then first-person on-site narration (seq 139-142); SPEAKER_02 at seq 2 names the person as someone else | seq 138 mixes in the interviewee's lines; seq 30 and 224 (SPEAKER_02) hold both hosts' sign-on and sign-off |

**The voices** (`q94_facts.py`; every voice has one label, the same as its twin's, and no
`voice_type`):

| Item | Voice | Segments (raw + adfree) | Bound to | `speaker_role` | Diagnostics source, talk | Quotes starting in it | `turns` entries |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1612 | SPEAKER_00 (unnamed) | 182 = 91 + 91 | 38719 | host | `known_hosts`, 494.8 s | 3, credited to 38719 | 8 of 95 |
| 1612 | SPEAKER_02 (keeps) | 356 = 178 + 178 | 38719 | host | `llm_resolution`, 1,585.3 s | — | — |
| 3328 | SPEAKER_00 (unnamed) | 1,836 = 918 + 918 | 79661 | host | `voice_identity`, 1,116.3 s | 39, credited to 79661 | 0 of 1 |
| 3328 | SPEAKER_01 (keeps) | 540 = 270 + 270 | 79661 | host | `self_intro`, 817.5 s | — | — |
| 3538 | SPEAKER_02 (unnamed) | 108 = 54 + 54 | 85344 | host | `self_intro`, 469.5 s | 22, credited to 85344 | 8 of 62 |
| 3538 | SPEAKER_04 (keeps) | 166 = 83 + 83 | 85344 | host | `self_intro`, 510.0 s | — | — |

No quote spans both voices. The rosters: 1612 names two hosts, and `person_roles` holds a second
host, 16969, beside 38719. 3328 and 3538 each name one host, placed on both voices.

**The 19 unconfirmed pairs** stay as they are, not confirmed by any stored evidence (no
self-statement in either voice): items 133, 297, 737, 1022, 1111, 1371, 1372, 1393, 1717, 1719,
1720, 1721, 2068, 2469, 2736, 3090, 3275, 3295, 3651. Item 2736's pair is 0093's (a guest named as
the host), and 0093 fixes it.

**Calls for the database session, before §3:**

1. **What "unnamed" writes.** The proposal is the state of a voice the naming stage could not name:
   `speaker_label` to the voice id (`SPEAKER_nn`), `speaker_id` NULL, `speaker_role` NULL, and the
   voice's `turns` entries to the same. Each is receipted.
2. **The 64 quotes credited to the person from the unnamed voices** (3 in 1612, 39 in 3328, 22 in
   3538). They are not that person's, by the same evidence. The proposal is to uncredit them
   (rung 2), as 0093 does for quotes that are another person's. One exception may apply: in 1612,
   SPEAKER_00 may be the roster's second host (16969), whom SPEAKER_02 addresses by name. If a
   reader confirms that, SPEAKER_00 takes 16969 (a naming decision, 0093's route (b)), not "unnamed".
3. **3328's confirmation is one-sided.** The voice to unname has the most talk in the item (1,116
   s against 817 s, 918 segments a document) and 39 quotes, and the reader saw none of its text.
   The proposal: a second fresh reader reads SPEAKER_00's own turns before 3328 enters the list. If
   that reader cannot say who SPEAKER_00 is, or finds it is the named host, 3328 stays out.

## 3. Diagnosis by loss

Decisions (the database session, 2026-12-26, on §2's three calls; confirmed by the operator in
the ingestion session the same day: "Yes", to "Confirm 0093's decisions 8-10 and 0094's decisions
1-3?"):

1. **"Unnamed"** is the state of a voice the naming stage could not name: `speaker_label` to the
   voice id, `speaker_id` and `speaker_role` to NULL, and the voice's `turns` entries the same.
   Every row is receipted.
2. **The quotes credited from an unnamed voice** are uncredited, with receipts (rung 2), as 0093
   does. The 1612 exception: a fresh reader checks whether SPEAKER_00 is the second host, 16969.
   If it confirms, SPEAKER_00 takes 16969 (0093's route (b) shape), its 3 quotes are re-credited
   to 16969, and its role stays `host`. If the reader cannot say, SPEAKER_00 is unnamed as in 1.
3. **3328:** a second fresh reader reads SPEAKER_00's own turns first. If it cannot say who
   SPEAKER_00 is, or finds it is the named host, 3328 leaves 0094 and is recorded in §2. Its
   one-turn `turns` sidecar goes in Not covered either way.

**The second readers** (two fresh sonnet reviewers, 2026-12-26, read-only, 2 and 3 minutes):

- **1612, REFUSED as the second host.** SPEAKER_00 is the interviewed guest. Both hosts question
  it: SPEAKER_02 at seq 376, 397, 400, 429, 443, 464 and 490, and SPEAKER_01 (the second host) at
  seq 389, 414, 453, 479, 483 and 495. It answers in the first person about its own work, it
  arrives at seq 365 ("thank you for having me"), and the hosts address it by a first name that is
  neither host's (seq 400, 483, 498). Mixed segments: seq 0 is a one-word fragment of the second
  host's opening line; seq 449 and 498 have host speech merged in. By decision 2, SPEAKER_00 is
  unnamed and its 3 quotes are uncredited. The guest is not on the roster, and naming it would be
  a decision of its own (Not covered).
- **3328, THE HOST.** SPEAKER_00 speaks as the show's own presenter: it recaps the host's own
  interview in the first person (seq 124-125, 161-162, 168-169) and signs off with the host's
  name (seq 1172-1174). The two voices split single sentences between them (seq 125-126, 179-180),
  so they are one speaker split by diarization, not two people conversing. By decision 3, **3328
  leaves 0094**, and its two voices stay bound to the host. The earlier confirmation of SPEAKER_01
  stands.

What 3328 shows about the method: roster.py's conversing rule (alternations and talk shares) cannot
tell a diarizer's split of one speaker from two people talking. Some of the 19 unconfirmed pairs
may be such splits; none of them was read for it (Not covered).

The list, after the readers: 2 voices, 1612 SPEAKER_00 and 3538 SPEAKER_02.

The loss, per surface: a listener reads the host's name on turns the host does not speak, and the
host's person pages carry another person's quotes.

| Surface | Today | After 0094 |
| --- | --- | --- |
| Transcript turn names (`shown_speakers`; the `turns` sidecar) | the guest's (1612) and the second host's (3538) turns show the bound host's name | they show the voice id, as an unnamed voice does |
| A quote's speaker (person pages, person tools) | 25 quotes credited to the bound host that it did not say | credited to nobody |
| `insight_attribution` | 10 insights attributed to the bound host through those quotes | 10 rows removed (no other supporting quote names a person) |
| `item_segments`' `speaker`, `search_chunks.speakers` | the two voices name the bound host | they name nobody; 2 chunks of 1612 lose the host, and every other chunk keeps it through the voice that keeps the name |
| `person_roles`, `item_entities` | the bound host is `host` | unchanged: the host keeps its role through the voice that keeps the name |

## 4. Prediction

Dated: 2026-12-26T09:33Z

The rule (migration `0094_shared_name_voices_unnamed`, to be written at step 6):

- **The selection** is the shipped list `upgrade/lists/0094_shared_name_voices_unnamed.json`: 2
  entries `{item, voice, label, entity, evidence}` (item and entity by natural id; the label is the
  voice's stored label today; `evidence` the deciding segments and the reader's verdict, D13, as in
  `0094_shared_name_voices_unnamed/entries.tsv`), with the quotes to uncredit by natural id. `EXPECTED` holds the counts and a
  sha256 of the sorted entries. By id: `0094_shared_name_voices_unnamed/segments_changed.tsv` and
  `quotes_uncredited.tsv`.
- **One transaction, every check before the first write.** Apply refuses the whole run unless:
  1. each item exists and is served; each listed voice has one label, the listed one, equal to
     the label of the item's other voice bound to the listed entity (the voice that keeps the name);
  2. each listed voice's segments carry the listed entity's id and no `voice_type`;
  3. each listed quote starts in the listed voice and is credited to the listed entity;
  4. the list file is the shipped one and the selection is exactly it.
- **The write, each row receipted:** the listed voices' segments, every document: `speaker_label` to
  the voice id, `speaker_id` and `speaker_role` to NULL; their `turns` entries the same;
  `evidence.speaker_id` to NULL on the listed quotes; `search_chunks.speakers` recomputed as the
  writer derives it, written where it differs; `insight_attribution` re-derived for the two items
  by `derive_attribution`, its difference written; each item stamped.
- **Verify** reads `EXPECTED` and the rows; **undo** restores from the receipts, refusing if a row
  no longer holds its after-image; **a second apply** refuses by rule 1 (the voice's label is no
  longer the listed one) and writes 0 receipts.

Integers on `rhx_clone_rebuild4` (read-only, 2026-12-26; `q94_art.py`):

| Number | Before | After |
| --- | --- | --- |
| the change's own outcome: voices among the 22 conversing shared-name pairs bound to a person whom stored evidence shows to be another voice of the item | 2 (1612 SPEAKER_00, 3538 SPEAKER_02) | 0 |
| list entries (voices) | — | 2, each with its deciding segments in `entries.tsv` |
| entries refused | — | 0 |
| items stamped | — | 2 (1612, 3538) |
| `segments` rows changed | — | 290 = 1612 182 (91 + 91) + 3538 108 (54 + 54), by id in `segments_changed.tsv` |
| `evidence` rows changed | — | 25 = 1612 3 + 3538 22, from the bound host to none, by id in `quotes_uncredited.tsv` |
| `item_sidecars` rows changed (`turns`) | — | 2: 16 turns (8 + 8), by id in `turns_rewritten.tsv` |
| `search_chunks` rows rewritten | — | 2 of 67 (both 1612), by id in `chunks_rewritten.tsv` (the builder's derivation) |
| `insight_attribution` rows | — | 10 removed: 1612 1 of 10 insights, 3538 9 of 40, by id in `attribution_changed.tsv` |
| segments of the two items still bound after | — | 1612 836, 3538 166 (the voices that keep the name, and the items' other bound voices) |
| `item_segments`' `speaker` (a read over `segments`, `db/intents.py:2183`, not a table) | — | changes for the same 290 segments, to none |
| 3328's rows written (`segments`, `evidence`, `item_sidecars`, `search_chunks`, `insight_attribution`, `content_items`) | — | 0, and it is not stamped |
| `person_roles`, `item_entities` rows | — | 0 |
| receipts | 0 | 331 = `evidence` 25 + `segments` 290 + `item_sidecars` 2 + `search_chunks` 2 + `insight_attribution` 10 + `content_items` 2 |
| rows changed in any other table | — | 0 (the framework's own tables and `corpus_revision` aside) |
| a second apply | — | refused by rule 1, 0 receipts |

Population reached: 2 items, 2 voices, 25 quotes. Not reached: 3328 (one speaker, §3), the 19
unconfirmed pairs, every other item.

Must not move:

- the gating rows as measured on this clone for 0092 (insights 177,079; S1 23,967; S1n 0; S1c 0;
  S2 23,967 / 16,127 / 67; S12 0). 0094 writes no `insights` column. A first quote whose segment
  becomes unnamed (label = voice id) could move S1n only if its insight is hidden as `unknown` or
  `unidentified`, and S1n reads "named" before; it is 0 before, so it stays 0;
- `check-corpus`: the failing set equals the before set (2 of 37: `natural_id_refs` 377,
  `news_publisher_ids` 160);
- the voices that keep the name (1612 SPEAKER_02, 3538 SPEAKER_04): every column;
- every other segment, quote, chunk and turn of the two items; their cleaned documents;
- `person_roles`, `item_entities`, `insights`, `insight_support`, `entities`, `identity_*`,
  `embeddings`, the `speaker_diagnostics`, `context`, `bridge` and `asr` sidecars;
- 3328: nothing of it is written (the §4 row above).

Order with the other records of this batch: 0094 shares no item with 0091 (2375), 0092 (the 35
items of one feed, 410 to 497) or 0093 (2754, 2736, 2419), so it applies before or after any of
them with the same counts.

Trade-rule moves by identity: 25 quotes and 10 attribution rows move from the bound host (38719 in
1612, 85344 in 3538) to none, by id in `quotes_uncredited.tsv` and `attribution_changed.tsv`.

Step-8 spot checks (each names what it reads):

- (a) After-state excerpts of 1612 seq 366 and 400 and 3538 seq 2, 30 and 224 (adfree): the label
  is the voice id and no person is bound. 1612 SPEAKER_02 and 3538 SPEAKER_04 still name the host,
  with their segment counts unchanged (356 and 166). The gate shows no changed row for 3328.
- (b) The 25 quotes of `quotes_uncredited.tsv` have no speaker (the gate's `evidence` row count, and
  3 read in the excerpts).
- (c) The 2 chunks of `chunks_rewritten.tsv` equal its after column, and one unchanged chunk of
  each item keeps the host. The after column is checked against the writer's own code path
  (`db/search_chunks_writer.py` `refresh_item_chunk_speakers`) by a step-6 test, whose result is in
  the ci-fast log.
- (d) The gate's verify result for `insight_attribution` equals `attribution_changed.tsv`, and
  none of the 10 removed insights has a supporting quote credited to another person (each goes to
  none because no other quote of the insight names one, `q94_art.py`).
- (e) The step-6 tests' results in the ci-fast log: a voice whose label is not its twin's, a quote
  not credited to the listed entity, and a changed list each refuse with 0 receipts.
- (f) The apply-undo-apply drill's recorded output in §7, with its receipts counts by table.
- (g) The gate's `rows_changed_by_table` equals the receipts row (331).

At step 10, not step 8: on prod's restore the §2 reads run again before the apply.

## 5. Acceptance

The step-5 reader (a fresh sonnet reviewer, 2026-12-26, read-only, 4 minutes) read the dated §1 to
§4. It found the reading list complete and the artefacts' row counts equal to §4. Its 5 rows, and
what was done:

1. The change's own outcome had no before and after integer. Added: 2 to 0, among the 22
   conversing shared-name pairs.
2. D13: the entries carried no deciding evidence. Added `evidence` to the entry shape, with the
   deciding segments and verdict per entry in `entries.tsv`.
3. 3328 had no must-not-move row. Added: 0 rows in each table, not stamped.
4. `item_segments` was not said to be a read. Added: a read over `segments`, changing for the same
   290.
5. The order with 0093. 0094 shares no item with 0091, 0092 or 0093, which §4 now says.

Spot checks, from the reader: (a) drops 1612 seq 498 (a mixed segment) and adds the kept voices'
counts and 3328's zero; (c) is tied to the writer's code path through a step-6 test; (d) adds the
check that no removed insight has another credited quote; (f) adds the drill's receipts counts.

No row was removed.

## Not covered

- Prod: every number is the clone's.
- The 19 unconfirmed pairs (§2).
- The reader read text, not audio; two of the three confirmations rest partly on merged segments.
- 3328's `turns` sidecar holds one turn for the whole episode, as 2736's does in 0093.
- 1612's guest is not on the roster; whether to name it is not decided here.
- The 19 unconfirmed pairs were not read for diarizer splits of one speaker (3328's shape).
- Mixed segments inside the unnamed voices: 1612 seq 0, 449 and 498.
