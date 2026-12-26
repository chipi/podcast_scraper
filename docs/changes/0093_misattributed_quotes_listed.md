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

Status: §1 to §3 are filled. §3 holds the database session's decisions and two KG calls still open.
No module exists.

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
  - the 0072 record and `m0072_published_names_completed.py` (re-crediting quotes and rewriting
    `insight_attribution` with receipts);
  - Common's 0074 record (quotes spanning two voices are removed);
  - the 0083 record (a measured list writing `segments.speaker_id` and `search_chunks.speakers`);
  - Common `stages/gi/db_write.py` (`_name_segment_speakers`: segments follow quote credit, by
    label) and `stages/gi/speakers.py` (`attribute_quote_speakers`);
  - Public `db/importers/corpus_kg.py` (the writer of `person_roles` and `item_entities`);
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
- `q93_list.py`, `q93_final.py`, `q93_final2.py`: the list and its effect.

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

Decisions (the database session, 2026-12-26):

1. The 3 WRONG quotes are uncredited, with receipts (rung 2). They span two speakers, which is
   0074's reason for removing a quote, and their stored credit to 11 is wrong.
2. The 3 UNCLEAR quotes stay as stored and are listed in Not covered.
3. The label fix is by voice only. The mixed segments are listed in Not covered.
4. `person_roles`: 5091 in 2754 and 50958 in 2736 go from `mentioned` to `guest`, with receipts.
5. `item_entities`: since the KG writes a placed guest as a `contributes_to` row with
   `{"role": "guest"}` (2,937 of 3,624 guest pairs), 0093 adds that row for 5091 in 2754 and for
   50958 in 2736. The database session's condition was "if a contributes_to row with role guest is
   what the KG writes for a placed guest". Whether it holds for the remaining 687 pairs was not
   read. The decision is the database session's, at its read of this section.

Open calls (for the database session):

- 2754's host row. Entity 11's `contributes_to` in 2754 carries the roles host and guest. The guest
  role came from the misnamed voice. Drop it, so the host carries only host, or leave it to a KG
  re-import.
- 2419's KG. The real host 104326 has no `person_roles` or `item_entities` row in 2419, and the
  guest 58423 carries `contributes_to` with roles host and guest. The relayed decision covered only
  seq 186's re-credit. Adding 104326 as host, and dropping host from 58423, would make the KG agree
  with the reader. That is outside what was decided, so it is put here, not done.

Samples read: the two readers' packets (`q93_packet.py`, `q93_2736p.py`), and the facts in §2.

## 4. Prediction

_TODO_

## 5. Acceptance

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
- The reader read text, not audio.
