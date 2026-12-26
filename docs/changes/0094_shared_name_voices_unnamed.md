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

Status: §1 and §2 are filled. §2 ends in three calls for the database session. No module exists.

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
- `q94_facts.py`: the voices, quotes, turns and diagnostics.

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

_TODO_

## 4. Prediction

_TODO_

## 5. Acceptance

_TODO_

## Not covered

- Prod: every number is the clone's.
- The 19 unconfirmed pairs (§2).
- The reader read text, not audio; two of the three confirmations rest partly on merged segments.
- 3328's `turns` sidecar holds one turn for the whole episode, as 2736's does in 0093.
