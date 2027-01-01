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

Status: §1 to §6 are filled; 0091 is not registered yet (§6). The step-7 gate waits on a
clone in prod's applied order.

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

## 6. Build

Tests first: `tests/integration/upgrade/test_m0091_short_form_voices_listed.py`, written before the
module. Red: `ImportError: cannot import name 'm0091_short_form_voices_listed'` (module-wide, as
0083's: every test red for that one reason).

- **The list** `src/podcast_scraper/upgrade/lists/0091_short_form_voices_listed.json`: §2's one
  entry `{item, voice, label, entity, basis, evidence}`, written by `q91_list.py` from the clone's
  rows (read-only): item `c22e3a01-0e27-4d49-b742-1fc7ae94d4f3`, voice SPEAKER_08, the voice's one
  label, the entity by natural id (sha256 `f86b8a4495ba…45f3`, as §4), basis `hand_confirmed`, and
  the reader's deciding segments and verdict as `evidence` (D13).
- **The migration** `src/podcast_scraper/upgrade/migrations/m0091_short_form_voices_listed.py`
  (`to_version` 2.8.41, 2.8.(number - 50)). `EXPECTED` holds the same entry, and `ENTITY_SHA256`
  the record's hash.
  - Apply, in §4's order: rule 5 first, then rules 1, 2, 3, 3b (restated), 4 and 4b for the entry
    (reasons collected, every check before the first write), then the write. Any refusal refuses
    the whole run, naming item, label and why.
  - The write is §4's: the entity's id on the item's segments with the label, `speaker_id IS NULL`
    and `voice_type IS NULL`, every document, through `ctx.rows.update`. Then each written
    document's chunks, with the writer's own `search_chunks_writer.range_speakers`, written only
    where they differ. Then the item's `updated_at`.
  - Verify reads `EXPECTED` and the rows: the entity's natural id hashes to `ENTITY_SHA256`; every
    segment with the label carries the entity and is the listed voice's; rule 3b still holds; the
    receipts are on `segments` (the listed voice's NULL segments with the label), `search_chunks`
    and `content_items` (exactly the listed item); and the SQL drift query finds no chunk of the
    item off its segments.
  - Undo is the framework's.
- **A second apply:** §4 says it refuses by rule 4. In the code the framework refuses it first
  (`applied already`, the ledger); rule 4 would refuse it too, which the test checks by reading
  `_why_not` on the applied rows.
- **Tests** (35):
  - the apply names exactly the field voice's 8 segments on a small corpus (raw and adfree, one
    chunk rewritten, the unlisted twin item untouched; 10 receipts);
  - twelve refusals with 0 receipts and the rows unchanged: not a person, not its own canonical,
    no evidence of the entity, a second evidence speaker with the short label and with the full
    label, a span onto a third label, no span in the listed label, no span at all, a `voice_type`,
    another `speaker_id`, nothing left to name, another voice with the label;
  - five selections that are not the list; another basis and a repeated item;
  - the dry run; a second apply refused, then undo (10 receipts, digests equal) and apply writing
    the same;
  - verify failing before the apply and passing after; verify failing, nothing landing, when the
    chunks do not follow; the writer's own `refresh_item_chunk_speakers` finding 0 rows to change
    after the apply;
  - verify re-checking the span rule, a segment of another voice with the label, the entity's
    hash, and five receipts the apply does not write;
  - the shipped constants are the shipped list, which is the record's one entry with its evidence.
- **Mutants** (`mutate.py` of the replay skill, `mut_m91.sh`): 12, each removing one check. The
  first run left two alive:
  - verify's 4b check, which no test reached. Added the test with a segment of another voice
    bound to the person;
  - a voice filter in the write, which rule 4b made redundant. It was removed, so the write is §4's,
    and the mutant now removes the label filter instead.

  Second run: 12 of 12 killed. Each fails for the reason it should: the apply is not refused, and
  verify or the refusal test fails.
- **Gates:** `make gates-changed SINCE=origin/batch-4/public` printed `GATES: PASS` (the formatter,
  isort, flake8, mypy, bandit, docstrings, test-policy, pytest "789 passed, 75 skipped",
  markdownlint, docs, codespell).
- **A development dry run** on `rhx_clone_rebuild4` as `migrator`, 2026-12-26, with no other
  migrator session live (`q91_dry.py`): `dry_run` ok, 151 receipts, 1 item, counts `{'entries': 1,
  'segments': 150, 'chunks': 0, 'refused': 0}`, verify ok. That is §4's 150 + 1. Afterwards 2375
  still holds 366 segments bound to 53595 and 150 SPEAKER_08 segments unbound. This is not the
  step-7 gate, which runs on a clone in prod's applied order.
- **Registration:** not yet. Registering 0091 in `upgrade/registry.py` adds it to
  `tests/unit/upgrade/test_batch3_registry_order.py`'s list, which is a change to a test and waits
  on the operator's go in the ingestion session. Done at 44173eda5 (0094's record, §6), with the
  operator's go ("1-2 yes", 2026-12-26).

## 7. Measure

Dated: 2026-12-26T21:12Z

**The gate (2026-12-26, ingestion).** `scripts/measure/corpus_change_gate.py` on `g90` (0085, 0087,
0088 and 0089 applied, newest ledger row 0089, run 134) at 44173eda5 (clean tree), rolled back,
21:10:20-21:10:22Z: exit 0, `computed_class: full`, `rows_changed` 151, `gating_moves` {}, verify
ok, `code_digest` `3f8f8f295e29…`, the digest the database session's re-gate of 0085-0089 ran on.
The report is `0091_short_form_voices_listed.gate.json`. The password came from libpq's pgpass by
path (`PGPASSFILE`, written by the infra session), with a URL that carries none; the report's
`clone` is `postgresql+psycopg://migrator@127.0.0.1:33400/g90`.

**Measured against §4:**

| Count | Measured | §4 | Difference |
| --- | --- | --- | --- |
| list entries applied | 1 | 1 | 0 |
| entries refused | 0 | 0 | 0 |
| `segments` rows changed | 150 | 150 | 0 |
| `content_items` rows changed | 1 | 1 | 0 |
| `search_chunks` rows rewritten | 0 | 0 | 0 |
| rows changed in all | 151 | 151 (receipts) | 0 |
| rows changed in any other table | 0 | 0 | 0 |

Verify: "1 listed voice(s) carry their entity on every segment of the label, the span rule holds,
150 segment, 0 chunk and 1 item receipt(s), 0 chunk(s) off their segments".

**Next (the database session's chain, 2026-12-26):** 0091 is applied for real on `g92`, a copy of
`g90` the infra session makes; `g90` stays the untouched gate clone. 0092's gate then runs on `g92`.

## 8. Verdict

Dated: 2026-12-27T01:08Z

**`make ci-fast`.** Met (Database, 2026-12-27, at a81bb4209 on public/b4-land-0095, with the test database): `make ci-fast` exit 0 (`=== ci-fast DONE 2026-12-27 09:12:14 ===`; mypy `Success: no issues found in 2419 source files`; tests 15,497, 2,081, 105 and 33 passed; docs and build exit 0). The security audit printed `SECURITY AUDIT FAILED - reported, NOT blocking (local run)` for the shared venv's filelock 4.2.11, lxml-html-clean 0.4.6 and transformers 5.13.1, which pyproject's floors already exclude; CI resolves them fresh. This migration's own file, `tests/integration/upgrade/test_m0091_short_form_voices_listed.py`, run alone on the same tree: 35 passed, 0 failed.

Review budget: minutes 5, tokens 60000

**The builder's evidence (ingestion, 2026-12-26 to 27).** Scripts in the ingestion session's
scratchpad, `item82/`. Each reads as `migrator` with the password from libpq's pgpass by path, and
the URL carries none.

- **The real apply on `g92`** (a copy of `g90`, `apply_0091_g92.py`), run 136, 21:14:56Z: ok, 151
  receipts, 1 item, counts `{'entries': 1, 'segments': 150, 'chunks': 0, 'refused': 0}`, verify ok.
  The counts are the gate's (§7).
- **Every table, `g90` against `g92`** (`s8_digest.py`: per table, the row count and an md5 over
  every row's jsonb; 83 tables, the 4 ledger tables apart). Only `content_items` and `segments` (its
  partition `segments_p06`) differ. `embeddings`, `search_chunks`, `evidence`, `insights`,
  `insight_support`, `insight_mentions`, `entities`, `item_entities`, `person_roles`, the
  `identity_*` and `cluster_*` tables and every projection table are equal.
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
- **`check-corpus`** (`s8_cc.py`, the 37 checks of `db.corpus_checks`): the same result for every
  check on `g90` and `g92`. Failing on both: `natural_id_refs` 387 and `news_publisher_ids` 160.
  Both fail on `g90` already, before 0091.
- **The after-state** (`s8_after.py`, `g90` against `g92`, through `intents.item_segments`, raw and
  adfree): 1,296 segment rows of 2375 on each side. Of these, 150 changed, in `speaker` only, from
  NULL to the listed entity. No text changed, 1 voice changed, 0 chunk speakers and 0 quote
  speakers changed. `content_items.updated_at` moved for 2375 only. The excerpts are in the
  scratchpad (`s8/excerpts_0091.txt`), not here, because they hold names. In them the label and role
  are unchanged and the speaker is the entity.
- **The second apply, undo and re-apply on `g92`:**
  - run 138: refused, "0091_short_form_voices_listed is applied already";
  - run 139, undo: ok, 151 receipts. Against `g90`'s digest only the 8 projection tables differ
    (`cluster_reach`, `entity_item_counts`, `entity_type_counts`, `entity_weeks`,
    `person_rankings`, `projection_builds`, `topic_relations`, `topic_speakers`). The undo drops
    every projections build and builds one from the undone rows (`upgrade/rows.py:1398`,
    `:1453-1457`); that build is 36, built at 21:54:44Z. This is the pattern the operator accepted
    for 0087 (2026-12-24);
  - run 140, re-apply, 2026-12-27T00:00:50Z: ok, 151 receipts, the same counts and verify. Against
    `g92`'s digest before the undo, `content_items` and the 8 projection tables differ;
  - `content_items` (`s8_stamps.py`, against `g90`): no row outside 0091's receipts differs, and
    the one row with a new `updated_at` is 2375's. Apply runs 136 and 140 name the same row, and
    their `after` states without `updated_at` are equal. PASS.
- **Projections** (`s8_proj.py` on `g92`, 2026-12-27; Database's ask). Build 36 was built at the
  undo, so it holds the rows without 0091. Its 7 tables, compared by content (`build_id` left out),
  equal a fresh build's (37, published, the only input that differs being `corpus_revision`). 0091
  moves no projection content.
- **Disjointness** (`disjoint_g95.py`, on `g95` with 0091 to 0094 applied): 0091's 151 receipts and
  1 item share no row and no item with 0092, 0093 or 0094. `DISJOINT: PASS`.
- **The ledger on `g92`** (`s8_ledger_runs.py`): 136 apply ok, 138 apply refused, 139 undo ok, 140
  apply ok, and no lease. Step 8 added 138 to 140.

**§4's spot checks:**

- (a) PASS: the after-state read above. The 150 segments read 53595, and every other segment of 2375
  reads as before.
- (b), (c), (d), (i), (j): not run on a clone, as §4 asks. They are the cases of
  `tests/integration/upgrade/test_m0091_short_form_voices_listed.py`, on its seeded corpus:
  - `test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing`, the cases:
    - `span_third_label`, `span_none_in_listed` and `no_span` for (b);
    - `other_voice` for (c);
    - `clash_short` and `clash_full` for (i);
    - `not_a_person`, `not_own_canonical` and `voice_type` for (j);
  - `test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing`, the cases `missing`,
    `extra`, `other_voice`, `other_label` and `other_entity`, for (d). §4's example adds 2419
    SPEAKER_00; the test's `extra` adds the unlisted twin item.

  Each case refuses with 0 receipts and the rows unchanged. Their result is in the ci-fast log
  (owed above).
- (e) PASS: the undo restored `g90`'s state, the projections apart, and the re-apply wrote the same
  rows (above).
- (f) PASS: verify "0 chunk(s) off their segments" on runs 136 and 140, and 0 chunk speakers changed
  (§4: 0 rewritten).
- (g) At step 10.
- (h) PASS (`s8_shown_0091.py`): `intents.shown_speakers` gives no name for 53595 on `g90` or `g92`,
  because its display is undecided, so every segment of 2375 shows its stored label. The labels and
  the text are unchanged (a). The entity's natural id hashes to §4's `f86b8a44…45f3` on both. Its
  bound segments go from 366 to 150 + 366.
- (k) PASS: `check-corpus` above.
- (l) PASS: `updated_at` moved for 2375 only, and `embeddings` is equal. Document 7124 is not checked
  on its own: the digest covers `segments` as a whole, which differs, and the after-state reads the
  raw and adfree documents only.

MISSED: §5 item 3's two before-sets were to be taken at step 7, before the apply. They were not. The
gate report's scoreboard is empty (`scoreboard_before` and `scoreboard_after` are `{}`,
`gating_metrics` is `[]`), and `check-corpus` first ran at step 8. The step-8 reads stand in for
them. The digest shows none of the gating tables moved, the gating rows are the same on `g90` and
`g92`, and `check-corpus` on `g90`, the clone 0091 was applied from, equals `g92`'s. The MISSED line stands until the operator accepts it.

Operator accepted: 2026-12-27, in Database's chat, the MISSED line above (the step-7 before-sets, replaced by the step-8 reads).

**The builder's verdict: GO WITH CONDITIONS.** Every count is §4's, the class is full, the undo and
re-apply reconcile, and the spot checks that ran pass. The conditions:

- **C1** The operator accepts the MISSED line above.
- **C2** A green `make ci-fast` on the landing tree, from Database, with the test cases above among
  its passes.

**The gate, run again at the landing tree (2026-12-27, the database session's ask).** The first
gate (§7) ran at 44173eda5 (clean tree), with `code_digest` `3f8f8f295e29…`. The landing tree, a58452017,
differs from it in `src` by one commit, 4e4f38eee. That commit adds `forget_item_fingerprints` to
`search/two_tier_rows.py` and the `--reindex-items` flag to `search/cli_handlers.py`, and it only
adds lines: 344 added and none removed, over 4 files, 2 of them tests. The digest moved, so the
migration's import closure reaches those modules. The migration module and its list file have no
commit since 44173eda5. The gate ran again on `g90` at a58452017 (clean tree), rolled back, at
01:14:21Z: `computed_class: full`, `rows_changed` 151, verify ok, `code_digest` `1c598573bb03…`,
snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`,
`code_digest` and `measured_at` differ, compared key by key. The report beside this record is the
new one.

**The step-8 review (2026-12-27).** One fresh reviewer: a sonnet agent, not the builder, launched
with the budget above, on the record at a58452017. Its block follows as it returned it, with the
scratchpad paths shortened: `$R` is the `public/b4-land-0095` worktree and `$S8` is `item82/s8/` in
the ingestion session's scratchpad.

```text
REVIEW 0091_short_form_voices_listed  2026-12-27  commit a58452017  reviewer sonnet step-8 reviewer  minutes 5
INPUTS READ: $R/docs/guides/CORPUS_CHANGE_HOWTO.md (lines 170-370); $R/docs/changes/0091_short_form_voices_listed.md (all); $R/docs/changes/0091_short_form_voices_listed.gate.json; $R/src/podcast_scraper/upgrade/lists/0091_short_form_voices_listed.json; $S8/after_0091.json, excerpts_0091.txt, undo_0091.json, reapply_0091.json, stamps_g92.json, proj_g92.json, cc_g90.json, cc_g92.json, score.json, digest_g90.json and digest_g92.json (table list, compared name by name); $R/tests/integration/upgrade/test_m0091_short_form_voices_listed.py (lines 286-500, case names and asserts); `git -C $R log/diff --stat/show --stat` for 44173eda5..a58452017 and the migration's imports. Not read: the migration body beyond its imports. ci-fast log: none, as briefed.
PREDICTION vs GATE: 15 rows in §4's table, 8 equal on a measured artefact (list entries 1, refused 0, items stamped 1 [stamps_g92], segments changed 150, search_chunks rewritten 0, receipts 151, other tables 0, second apply refused); 7 rows have no measured value in the gate report or the step-8 outputs; differs: (1) second apply: predicted "refused by rule 4" / measured refused by the ledger ("applied already", run 138) / cause in record §6, and a test reads `_why_not` for rule 4 / accepted. (2) Documents written into 2 (75 raw + 75 adfree): predicted 2 / not measured (the gate plan and after_0091 give only 150 segments) / no cause in record / not accepted, minor, 150 is equal. (3) 2375 bound to the person 366 -> 516: not reported (after_0091 shows 150 changed NULL -> entity, which does not state the total) / no cause / minor. (4) Segments with the listed label by voice, 150 all one voice: not reported as a number; verify's 4b check passed, no integer. (5) Corpus-wide segments with a label and no id 1,565,516 -> 1,565,366: not measured / no cause / minor. (6) search_chunks of 2375 = 23: not reported; the digest shows the table equal, "0 chunk speakers changed". (7) Rules 3b (42 = 33 + 9) and 4 (0): verify says "the span rule holds"; the integers are not reported. Also, §4's baseline differs from the gate clone (insights 177,079 / S1 23,967 / S1c 0 on the old clone vs 177,077 / 23,966 / 3,130 on g90); the record gives the cause (0085-0089 already applied, S1c 3,130 = 0087's rows_changed, "not traced row by row"). Accepted: the same on g90 and g92 and on g93-g95 per score.json.
REQUIRED ITEMS: segment per verdict 1/1 (the list entry carries its deciding seqs 38-40, 400-403, 634); refusals 2 listed (§2, each with its deciding segments; the list file holds only the confirmed entry); code clean 44173eda5 (gate: dirty false). The landing tree is a58452017. Between them the only src change is 4e4f38eee (search/cli_handlers.py, search/two_tier_rows.py). The migration and list file are untouched since 359fa597d, and the migration imports only db.schema, db.search_chunks_writer and upgrade.rows; undo recorded (run 139, 151 receipts; only the 8 projection tables differ from g90, explained by the framework's projections rebuild at rows.py:1398/1453-1457, the 0087 pattern the operator accepted 2026-12-24); second apply recorded (run 138 refused, run 140 re-apply 151 receipts, same counts, verify ok, stamps PASS); census vs gate suffixes equal (gate rows_changed_by_table = content_items 1 + segments 150; the g90/g92 digests differ in exactly content_items, segments and its partition segments_p06; search_chunks, embeddings, evidence and the rest equal; proj_g92: old and new projection digests equal); not-covered present, 6 bullets (prod, candidates beyond the 87, text-only reader, 2754's attribution cause, negative controls on the seeded corpus not a clone, document 7124 not read on its own). Thin on one point: the MISSED before-sets (below) are not in it. ci-fast log MISSING (owed; the record's C2). Also missing for step 8: the gate's scoreboard is empty (gating_metrics [], "no row scoreboard registered") and the check-corpus before-set was not taken at step 7; the record marks this MISSED, with substitutes (score.json equal g90/g92 across all 9 rows; cc_g90 and cc_g92 identical, same 2 failing checks, 387 and 160, already failing before 0091).
AFTER-STATE READ: 1 changed voice read (the only one), 1 right, 0 wrong; the excerpts show 3 of the 150 changed segments (adfree seq 37, 40, 41), each with speaker NULL -> the entity, label and role unchanged, text unchanged (after_0091: speaker 150, text 0, quotes 0, chunk speakers 0, 1,296 rows read each side, stamps moved for 2375 only). The reader's confirmation supports the 150 segments as a voice, but I read only 3 of them. spot checks 6 of 12 pass as evidenced (a, e, f, h, k, l); 5 (b, c, d, i, j) rest on tests whose result is owed to the ci-fast log, and I confirmed the named cases exist with the asserts "refuses, 0 receipts, rows unchanged"; (g) is for step 10. (l) is stated PASS but document 7124 is not checked on its own, which the record admits.
OPEN CALLS: (1) Seq 41 in the excerpt is a bystander-style line ("Good job! Everybody keep moving forward!") inside the confirmed voice; binding is by voice, as the label already credits it, and the 9 quotes in the voice are already credited to the person: accept, but the record should say a diarized voice may carry other people's words. (2) The bound voice keeps role `guest` while the person's other voice is `host`; the change writes only the id, so no role moves: accept. (3) The excerpt sample is 3 of 150, not by a stated rule: accept for a one-voice change, ask the builder to say how the three were picked. (4) The code-digest move (3f8f8f295e29 at the gate, since moved by the search change 4e4f38eee): not material to 0091. The change touches no file the migration imports, and the migration and list are byte-identical in history since the gate. The record's §8 does not say it; it must, with the commit named, before the operator reads it. (5) MISSED (before-sets for the gating numbers and check-corpus): the substitutes are equal on g90/g92 and the digest shows no gating table moved. Reasonable, but it is the operator's to accept (C1). (6) The negative controls ran only on the seeded test corpus (declared in §8 and the not-covered list): accept, conditional on C2. (7) A single reader confirmed the entry (text only, no audio): same standard as 0083's hand_confirmed; accept. (8) The `extra` case replaces §4's "2419 SPEAKER_00" list control with the unlisted twin item: accept, since both are a selection that is not the list.
DOUBTED NUMBER: none (no number was re-derived; the 7 unmeasured §4 rows above are absences, not doubts. If the operator wants them closed, the builder adds them as a read of the existing g90/g92 clones, at a cost of seconds, with approval).
VERDICT: GO WITH CONDITIONS  Every measured count equals the prediction and the census equals the gate suffixes, but the ci-fast log that carries the 5 control-case results is missing and the step-7 before-sets are a MISSED line the operator has not yet accepted.

C1 The operator accepts the MISSED line in §8 (the empty step-7 scoreboard and check-corpus before-sets, replaced by the step-8 reads); the record then carries `Operator accepted: <date> <what>`.
C2 A green `make ci-fast` on the landing tree is attached, with the cases of test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing and test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing among the passes; until then (b), (c), (d), (i), (j) are unverified.
C3 §8 states that the gate was measured at code digest 3f8f8f295e29 / sha 44173eda5, that the landing tree differs by 4e4f38eee (search only, nothing the migration imports), and that the migration and list file are unchanged since the gate.
C4 §8 either measures or marks "not measured" the 7 §4 rows that have no value (documents 2, 366 -> 516, per-voice 150, corpus-wide 1,565,516 -> 1,565,366, search_chunks 23, the rule 3b and rule 4 integers), and says how the 3 excerpted segments were picked.
```

Verdict: GO WITH CONDITIONS

- **C1** The operator accepts the MISSED line above. Met: accepted by the operator in Database's chat, 2026-12-27.
- **C2** A green `make ci-fast` on the landing tree, with the cases of
  `test_m0091_short_form_voices_listed.py` (35 collected at a58452017), among them
  `test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing` and
  `test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing` among its passes. Owed: the
  database session, once on the landing tree.
- **C3** The digest statement. Met: the gate paragraph above, and the gate run again at a58452017.
- **C4** §4's rows with no measured value, and how the excerpts were picked. Marked: not measured.
  These are: documents written into, 2 (75 raw and 75 adfree); 2375's segments bound to the person,
  366 to 516; segments with the listed label by voice, 150 in one voice; segments corpus-wide with a
  label and no id, 1,565,516 to 1,565,366; `search_chunks` of 2375, 23; and the rule 3b (42 = 33 + 9)
  and rule 4 (0) integers. The gate counts the 150 segments and verify's rule checks pass, but none
  of these integers was read. A read-only read of `g90` and `g92` would close them in seconds; it
  runs only on the operator's approval. The excerpts are `s8_after.py`'s: the first 10 changed voices
  in (item, document variant, seq) order, and the first 3 changed segments of each. 0091 has one
  voice, so they are its first 3 changed segments: adfree seq 37, 40 and 41.

**Outcome (2026-12-27):** built from the gate on `g90` at a58452017 (clean tree; `code_digest` `1c598573bb03…`) by `scripts/measure/build_outcome.py`: `src/podcast_scraper/upgrade/outcomes/0091_short_form_voices_listed.json`, outcome 3cb251dfd963f21b92ff47baa248451f88eb1d5392a680d9e99c83444161b512 (rebuilt 2026-12-27 once the operator accepted C1; it replaces 5ab9d955).

**Outcome (2026-12-27, after 0093's added-edge KG node fix):** 89de924fb (0093 writes an added edge's KG node before the edge; measured at 13c3839ba) changes a module in the digest closure that every migration shares. The gate on `g90` (0085, 0087, 0088 and 0089 applied) at 13c3839ba (clean tree), rolled back: `computed_class: full`, `rows_changed` 151, `gating_moves` {}, `code_digest` `d47dc7f0cc0a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 39ec11dbbc60f2a020553bb1c25da23c45c9156d3f26ee9b80b2c94efdd084e5. It replaces outcome 3cb251df.

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate on `g90` (0085, 0087, 0088 and 0089 applied) at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 151, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 80a91303b009362b05fbf2e34fa780be0a6819489d251f98f2280282274d587a. It replaces outcome 39ec11db.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate on `g90` (0085, 0087, 0088 and 0089 applied) at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 151, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome e803249fd19353dade72a4aefc8136f5d3fefaff569bee8dbbe2e34dc32cbca9. It replaces outcome 80a91303.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `content_types.py`, `upgrade/registry.py`). The gate on `g90` (0085, 0087, 0088 and 0089 applied) at c04764011 (clean tree), rolled back: `computed_class: full`, `rows_changed` 151, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 4827b1bc06496b1bad3e9fce63e81a9dfb17ab838dd270cb53341b79246c8a3b. It replaces outcome e803249f.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

1. Prod applies 0091 in registry order (2.8.41, after 0089, before 0092), as `migrator`, on the
   operator's go in the acting session's chat. Before it, §4 (g): the §2 reads on prod's restore,
   read-only. A different count, a clashing evidence label or a segment already carrying another id
   reopens §4.
2. Projections: 0091 moves none (§8). The deploy builds them once, after the last migration (A30 in
   `docs/wip/batch4-plan-20261225.md`, the database repo, checked as published), as 0087's
   §10 step 5 (`docs/changes/0087_unquoted_insights_not_surfaceable.md`, "10. Before apply /
   deploy").
3. Search index: no step. `_episode_fingerprint` (`search/two_tier_indexer.py:285`) hashes each
   row's id and text, and 0091 changes no text. No LanceDB row holds a speaker, because
   `_episode_documents` (`:725-757`) sets none and the aux table has no speaker column.
   `search_chunks.speakers` is 0091's own write, and the nightly's `_write_chunks`
   (`search/two_tier_rows.py:299-313`) derives it again for every item (agreed with the database
   session, 2026-12-26).

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Prod: every number is the clone's.
- Candidates beyond the 87: a short-form voice with no quote starting in it is not found by this
  selection.
- The reader read text only; no audio was heard.
- Why GI credited 2754's guest quotes to the host is not traced. The roster and the turn markers
  the attribution saw at the time are not in the rows.
- §4's negative controls (b), (c), (d), (i) and (j) ran on the integration test's seeded corpus,
  not on a clone (§8).
- Document 7124 (2375's cleaned document) is not read on its own after the apply (§8, (l)).
- A diarized voice can carry another person's words. The bind follows the voice, so they are
  bound with it: 2375 adfree seq 41 reads as a bystander's line (the step-8 review).
- §4's rows marked not measured in §8 (C4).
