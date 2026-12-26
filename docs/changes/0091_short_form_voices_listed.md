---
id: 0091_short_form_voices_listed
class: full
status: open
issue: none (the operator's decision, 2026-12-26, through the database session; batch 4 item A16 4e (c))
touches:
  - src/podcast_scraper/upgrade/migrations/m0091_short_form_voices_listed.py
  - src/podcast_scraper/upgrade/lists/0091_short_form_voices_listed.json
---

# 0091: a voice labelled with a short form of its person's name takes that person, by a confirmed list

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change would write `segments.speaker_id` of a served item, which a listener sees
(the transcript's speaker per segment). The gate report decides the class at step 7.

Status: §1 and §2 are filled. Of the three candidates, the reader confirmed one and refused two. The
two refusals show quotes credited to the wrong person, which is a different defect and is not this
record's to fix (§2, "What the refusals found"). No module exists.

## 1. Intake

- The defect. Common's GI row writer binds a segment label to a quote speaker only when the label
  compares equal to the speaker's GI name, its stored label or its id's slug (`stages/gi/db_write.py`
  `_name_segment_speakers`, :363-:406, read at 52ac36d0). A voice labelled with a short form of
  the name (one token of the stored label) equals none of them. Its segments stay unbound while the
  item's quotes in that voice are credited to the person.
- The operator's decision (2026-12-26, through the database session): close these by a list with a
  reader's hand confirmation, as 0083 closed its `hand_confirmed` entries. The reader confirms each
  entry before any module is written.
- The stored identity rows do not tie the short form to the person in any candidate. Each label's
  entities are their own canonicals in their own clusters; there are no `entity_identifiers` rows
  and no `identity_changes` row between the two sides (ingestion session's read, 2026-12-26,
  `q4e_c1.py`). So a rows-only rule cannot decide these; the list and the reader do.
- Reading list:
  - `docs/guides/CORPUS_CHANGE_METHOD.md`;
  - the 0083 record and migration (its `hand_confirmed` entries, rules 1-5 and 3b, its
    `search_chunks` recomputation, receipts and undo);
  - `upgrade/rows.py`;
  - the reads named in §2.
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: segments of a confirmed short-form voice that carry no `speaker_id` while
the item's quotes in that voice are credited to the confirmed person.

Baseline: `rhx_clone_rebuild4`, read-only, as `corpus_ro`, 2026-12-26 (newest applied migrations
0082 to 0084, 2026-12-21). Scripts in the ingestion session's scratchpad, `item82/`:

- `q4e_87a.py` to `q4e_87c.py`: how the candidates were found;
- `q91_facts.py`, `q91_voices.py`, `q91_2375.py`: the facts per candidate;
- `q91_packets.py`: the reader's packets.

How the candidates were found: named voices on adfree with no `speaker_id` while a quote starts
inside them, 87 voices. Of those, the 3 whose quotes are credited to a person whose stored label is
a different name, with one name's tokens a subset of the other's.

| Item | `content_items.natural_id` | Voice | Talk on adfree | Quotes starting in it, credited to | The person's other voice |
| --- | --- | --- | --- | --- | --- |
| 2375 | `c22e3a01-0e27-4d49-b742-1fc7ae94d4f3` | SPEAKER_08, sidecar `guest`, `self_intro` | 158 s | 9, entity 53595 | SPEAKER_07 (`host`, `self_intro`, 706 s), labelled with the entity's stored label, bound to 53595, 33 quotes |
| 2419 | `brilliantexperience.podbean.com/d38b8e68-6623-381a-ad55-d229941f82e8` | SPEAKER_00, `host`, `self_intro` | 837 s | 1, entity 58423 | SPEAKER_01 (`guest`, `self_intro`, 1,844 s), bound to 58423, 91 quotes |
| 2754 | `20177d24-05ee-4c8a-92ea-5e7dd479e3c0` | SPEAKER_01, `guest`, `self_intro` | 1,948 s | 70, entity 11 | SPEAKER_00 (`host`, `known_hosts`, 715 s), bound to 11, 7 quotes |

All three items are served. In each, the entity is a `person` and its own canonical, and no other
evidence speaker of the item has the voice's label or the entity's stored label (0083's rule 3).

**Hand confirmation** (a fresh sonnet reader, 2026-12-26, read-only, about 9 minutes). It read each
item's stored adfree segments in order, every quote, and the sidecar voices, from local packets
written from the clone. Its verdicts, quoted with names left out:

- **2375, CONFIRMED.** "Same person. The question voice (SPEAKER_08) and the full-name voice
  (SPEAKER_07) look like one reporter." The full-name voice narrates in the studio, and the
  short-form voice is the same "I" on field tape:
  - seq 38-40: the narration's "I went behind the scenes…" runs straight into the field tape's
    first person;
  - seq 400-403: the short-form voice says "Hi, I'm [short form]" to a volunteer, and the
    full-name voice carries on the same exchange;
  - seq 257-258 and 466-467: narration, then the field tape it describes.
  Nobody introduces the two as different people, and the full-name voice closes the episode in the
  host's name (seq 634). Quote credit: right.
- **2419, REFUSED.** "Different people."
  - seq 1: the short-form voice introduces itself with a different surname, as the founder of the
    host's firm;
  - seq 4-5: it introduces the entity, by full name, as its guest;
  - seq 10, 185 and 202: the two voices address each other by the same first name.
  The quote at seq 186 is the host's question, credited to the guest.
- **2754, REFUSED.** "Different people."
  - seq 0: the host introduces herself with a title and a full name;
  - seq 4-5 and 578: she introduces and thanks a named guest;
  - seq 28: the short-form voice addresses the host by exactly that short form, so the label is
    the other person's name.
  The quotes in the short-form voice (seq 22, 33, 326-327, 426-429 among them) are the guest's
  words credited to the host.

**The list** (one entry; the file is written at step 6 from this table, with natural ids, never the
clone's integer ids):

| Item natural id | Voice | Label | Entity | Basis |
| --- | --- | --- | --- | --- |
| `c22e3a01-0e27-4d49-b742-1fc7ae94d4f3` | SPEAKER_08 | the voice's short-form label (one token of the entity's stored label) | entity 53595 (natural id sha256 starts `f86b8a4495ba`), own canonical | `hand_confirmed` |

The entry's numbers (`q91_2375.py`):

- segments to write: 150, all with the label, `speaker_id` NULL and `voice_type` NULL (75 on raw
  document 7123, 75 on adfree document 7125);
- short-label segments already bound: 0;
- the entity's 42 evidence spans: 33 lie only in segments with the entity's own label and 9 only
  in segments with the short label, and none touches a third label;
- evidence speakers of the item: 1, the entity;
- `search_chunks` of the item: 23, all consistent with today's segments. None would be rewritten,
  because every chunk holding a short-label segment already lists 53595 through the full-name
  voice.

0083's rule 3b ("no span of the entity covers a segment with another label") would refuse this
entry, because the person's spans sit in two labels. §4 restates it: every span of the entity lies
in segments with the listed label or the entity's own stored label.

**What the refusals found** (not this record's to fix; reported to the database session):

- In 2754, 70 quotes that start in the guest's voice are credited to the host's entity. In 2419, 1
  quote that starts in the host's voice is credited to the guest's entity. Those are quotes
  credited to the wrong person (`evidence.speaker_id`), a gating kind of error (the scoreboard's
  misattributed count), and a change of its own.
- The two refused voices keep their segments unbound, as today.

## 3. Diagnosis by loss

_TODO_

## 4. Prediction

_TODO_

## 5. Acceptance

_TODO_

## Not covered

- Prod: every number is the clone's.
- Candidates beyond the 87: a short-form voice with no quote starting in it is not found by this
  selection.
- The reader read text only; no audio was heard.
- Why GI credited 2754's guest quotes to the host is not traced. The roster and the turn markers
  the attribution saw at the time are not in the rows.
