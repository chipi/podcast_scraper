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

Status: §1 to §4 are filled, and §5 holds the step-5 read. Of the three candidates, the reader
confirmed one and refused two, so the list holds one entry. The two refusals show quotes credited to
the wrong person, which is a different defect (0093) and not this record's to fix (§2, "What the
refusals found"). No module exists.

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
  - Common `stages/gi/db_write.py` (`_name_segment_speakers`, §1) and Public `db/intents.py`
    (`shown_speakers`, `item_segments`, `_display_name`, §3);
  - the 0090 record's §3 (the readers of `segments.speaker_id`, re-read for §3 here);
  - the reads named in §2, and `q91_s4.py` and `q91_s4b.py` (§3 and §4).
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: segments of a confirmed short-form voice that carry no `speaker_id` while
the item's quotes in that voice are credited to the confirmed person.

Baseline: `rhx_clone_rebuild4`, read-only, as `corpus_ro`, 2026-12-26 (newest applied migrations
0082 to 0084, 2026-12-21). Scripts in the ingestion session's scratchpad, `item82/`:

- `q4e_87a.py` to `q4e_87c.py`: how the candidates were found;
- `q91_facts.py`, `q91_voices.py`, `q91_2375.py`: the facts per candidate;
- `q91_packets.py`: the reader's packets;
- `q91_s4.py`, `q91_s4b.py`: the display, the baseline counts and rule 4b (§3, §4).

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
  (SPEAKER_07) look like one reporter." The full-name voice narrates the episode, and the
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

One cause, one item. In 2375 one reporter is two diarized voices: a narration voice labelled with
the full name and bound to 53595, and a field-tape voice labelled with a short form of the name.
The writer's equality test (§1) cannot match the short form, so the field-tape voice's 150 segments
name nobody. Meanwhile its 9 quotes are credited to 53595.

The loss, per surface (the readers as listed in 0090 §3, re-read on 84ae14276):

| Surface | Today, for the 150 segments | After 0091 |
| --- | --- | --- |
| Transcript text and turn names (`intents.shown_speakers`, `db/intents.py:1175`) | The stored short-form label | The same label. 53595's display in identity build 11 is undecided (`display_evidence` `{}`), so `shown_speakers` falls back to the label (`:1155`, `:5002`) |
| `item_segments`' `speaker` (`db/intents.py:2183-2184`) | NULL | 53595's natural id (it is its own canonical) |
| `search_chunks.speakers` | 53595 is already listed on all 23 chunks of document 7125, through the narration voice | Unchanged: 0 rows rewritten |
| `turns` sidecar, raw transcript entries | Read the label and voice id, not `speaker_id` (0083 §3) | Unchanged |
| Person pages' quotes, person tools, projections | Read `evidence.speaker_id`; the 9 quotes are already credited to 53595 | Unchanged |
| `person_roles`, `item_entities` | Written by the KG import, not from segments | Unchanged |

So a listener gains one thing: the field-tape turns link to the reporter, as the narration turns
already do. No name a listener reads changes.

Samples read: the reader's packets for all three candidates (§2), and the facts per candidate
(`q91_facts.py`, `q91_voices.py`, `q91_2375.py`, `q91_s4.py`).

## 4. Prediction

Dated: 2026-12-26T08:29Z

The rule (migration `0091_short_form_voices_listed`, to be written at step 6), 0083's shape:

- **The selection** is the shipped list `upgrade/lists/0091_short_form_voices_listed.json`: one
  entry `{item, voice, label, entity, basis}`. The item and the entity are given by natural id, the
  label is the exact segment label, the voice is the voice id, and the basis is `hand_confirmed`.
  `EXPECTED` in the code holds the same entry for verify.
- **One transaction, every check before the first write.** Apply refuses the whole run, naming the
  item, the label and why, unless the entry holds all of these:
  1. the item exists; the entity exists, is a `person`, and is its own canonical;
  2. the entity, or an entity whose canonical it is, is the `speaker_id` of at least one of the
     item's `evidence` rows;
  3. no other entity that speaks in the item's `evidence` has a stored label equal to the listed
     label or to the entity's stored label;
  3b. (restated from 0083) every `evidence` span of the entity lies in segments whose label is the
     listed label or the entity's own stored label, and at least one span lies in the listed label;
  4. at least one segment of the listed voice has the label, `speaker_id` NULL and `voice_type`
     NULL; none with the label carries another `speaker_id` or any `voice_type`;
  4b. every segment with the listed label belongs to the listed voice. The label is not shared with
     another voice that the list does not name;
  5. the list file is the shipped one and the selection is exactly it.
- **The write.** Set `speaker_id` to the entity's `entity_id` on the item's segments, every
  document, where `speaker_label` is the label, `speaker_id` is NULL and `voice_type` is NULL. Each
  row goes through `ctx.rows.update`, with a receipt. Then recompute `search_chunks.speakers` for the
  item's chunks as the writer derives it, and write a row only where it differs. Then stamp the item
  (`content_items.updated_at`, receipted).
- **Verify** reads `EXPECTED` and the rows: the listed segments carry the entity's id; the item's
  `search_chunks.speakers` equal the writer's derivation; the receipts cover exactly the tables
  below.
- **Undo** restores from the receipts, refusing if a row no longer holds its receipt's after-image.
- **A second apply** refuses by rule 4 (no segment with the label and a NULL id) and writes 0
  receipts.

Integers on `rhx_clone_rebuild4` (read-only, 2026-12-26):

| Number | Before | After |
| --- | --- | --- |
| list entries | — | 1 (`hand_confirmed`) |
| entries refused | — | 0 |
| items stamped (`content_items.updated_at`) | — | 1 (2375) |
| documents written into | — | 2 (7123 raw, 7125 adfree) |
| `segments` rows changed | — | 150 = 75 (7123) + 75 (7125) |
| `segments` of 2375 bound to 53595 | 366 (183 on 7123, 183 on 7125; the narration voice) | 516 |
| `segments` with the listed label, by voice | 150, all SPEAKER_08 (rule 4b holds) | 150, all SPEAKER_08 |
| `segments` with a label and no `speaker_id`, corpus-wide | 1,565,516 | 1,565,366 |
| `search_chunks` rows of 2375 | 23 (all on 7125) | 23 |
| `search_chunks` rows rewritten | — | 0 |
| receipts | 0 | 151 = `segments` 150 + `content_items` 1 |
| rows changed in any other table | — | 0 (the framework's own tables and `corpus_revision` aside) |
| a second apply | — | refused by rule 4, 0 receipts |
| rule 3b: 53595's evidence spans of 2375 | 42 = 33 in the entity's own label + 9 in the listed label; 0 touch a third label | unchanged (no evidence is written) |
| rule 4: segments with the listed label and another `speaker_id` or any `voice_type` | 0 (all 150 have `speaker_id` NULL and `voice_type` NULL) | 0 |

The entity, by identity: entity 53595 on `rhx_clone_rebuild4`, a `person`, its own canonical. Its
natural id's sha256 is
`f86b8a4495ba7f681344c0307a030a9084cbbd125de5a865b2539e2b861845f3`. The list file carries the natural
id itself. This record names no person, so the hash stands for it here. Step 6's test and verify
check the list's id against this hash.

Population reached: 1 item (served), 2 documents, 150 segments. Not reached: every other item,
including the refused 2419 and 2754 and the 84 other voices of the 87 (§2).

Must not move:

- every gating scoreboard number (no `evidence`, `insights`, `insight_support`, `insight_mentions`,
  `entities`, `item_entities`, `person_roles`, `identity_*` or `cluster_*` row is written). Each
  number's integer on the clone is taken at step 7 before the apply and compared after, as 0083 §5
  did (its reader's finding 6). This record does not carry them yet;
- 2375's cleaned document 7124: 211 segments, no labels, none written;
- 2375's 366 segments already bound to 53595 (183 on 7123, 183 on 7125; the narration voice):
  label, `speaker_id` and every other column unchanged;
- 2375's 42 `evidence` rows credited to 53595, among them the 9 that start in the listed voice:
  unchanged;
- every other segment of 2375: label, `voice_type`, `speaker_role`, text, times, and any
  `speaker_id`;
- `search_chunks` (all 23 rows of 2375 and every other row) and `embeddings`;
- the transcript text a listener reads (the label stays; the display is undecided);
- the `turns`, `context`, `speaker_diagnostics`, `asr` and `bridge` sidecars;
- 2419: its 286 short-label segments (143 on 7255, 143 on 7257) stay unbound; 2754: its 770
  short-label segments (385 on 8260, 385 on 8262) stay unbound; nothing else of either is written;
- `check-corpus`: the set of failing checks equals the before set. The before set (check ids and
  count) is taken at step 7 on the clone before the apply, as 0083 did; this record does not carry
  it yet.

Trade-rule moves by identity: none to a voice's name or role or to an insight. The one change: the
150 segments of 2375 SPEAKER_08 (item natural id `c22e3a01-0e27-4d49-b742-1fc7ae94d4f3`) read
the entity whose natural id hashes to `f86b8a4495ba…45f3` (above) through `item_segments`'
`speaker`, where they read NULL.

Step-8 spot checks (each can fail):

- (a) `item_segments` of 2375, both documents: the 150 segments read 53595, and every other segment
  reads as before (a row-for-row diff of the before and after reads).
- (b) A rule-3b negative control on a clone: move one of 53595's spans onto a segment with a third
  label; apply refuses with 0 receipts.
- (c) A rule-4b negative control: give one segment of another voice the listed label; apply refuses
  with 0 receipts.
- (d) A list control: add an entry (2419 SPEAKER_00, the refused one) or remove the entry; apply
  refuses with 0 receipts.
- (e) The apply-undo-apply drill: an aggregate hash of 2375's `segments`, `search_chunks` and
  `content_items` rows before; the undo restores it; a second apply gives the same after-state.
- (f) `search_chunks.speakers` of 2375 equal the writer's derivation after the apply (23 of 23).
- (g) At step 10, on prod's restore, the §2 SELECTs run before the apply. A different count, a
  clashing evidence label, or a segment already carrying another id reopens this section.
- (h) (step 5) `shown_speakers` and the turn text of 2375's 150 segments, before and after: the
  same text (§3's claim that no name a listener reads changes).
- (i) (step 5) A rule-3 control: add a second evidence speaker whose stored label equals the listed
  label or the entity's label; apply refuses with 0 receipts.
- (j) (step 5) Rule-1 and rule-4 controls, as 0083 had: a non-person entity, a listed entity that is
  not its own canonical, and a listed segment given a `voice_type`; each refuses with 0 receipts.
- (k) (step 5) The full `check-corpus` result set equals the before set.
- (l) (step 5) `content_items.updated_at` changes for 2375 only; `embeddings` and document 7124 are
  unchanged.

## 5. Acceptance

The step-5 reader (a fresh sonnet reviewer, 2026-12-26, read-only, 4 minutes) read §1 to §4 against
the how-to's checklist and 0083's §4. Its output, quoted (6 items, in brief):

1. "Step 1's reading list omits sources the record relies on: 0090 §3 …, `stages/gi/db_write.py`
   and `db/intents.py` …, and `q91_s4.py`." Added to §1 and §2.
2. "The trade-rule move is not by identity … Name the full canonical natural id, as 0083 did."
   Added: the full sha256 of the natural id, since this record names no person. The list file
   holds the id, and step 6 checks it against the hash.
3. "Two must-not-move rows have no integer or named baseline": the gating numbers and the
   `check-corpus` before set. Both rows now say they are taken at step 7 before the apply, as 0083
   did. They are not filled here.
4. "Must-not-move rows lack populations." Added: 2419's 286 and 2754's 770 short-label segments,
   7124's 211, the 366 narration-voice segments, and the 42 credited quotes (9 in the listed voice).
5. "The rule 3b and 4 integers sit in §2, not in the §4 table." Added as two rows.
6. Spot checks it will read at step 8, beyond (a) to (f): (h) to (l). Added.

No row was removed. Open from it: the gating integers and the `check-corpus` before set (item 3),
taken at step 7.

## Not covered

- Prod: every number is the clone's.
- Candidates beyond the 87: a short-form voice with no quote starting in it is not found by this
  selection.
- The reader read text only; no audio was heard.
- Why GI credited 2754's guest quotes to the host is not traced. The roster and the turn markers
  the attribution saw at the time are not in the rows.
