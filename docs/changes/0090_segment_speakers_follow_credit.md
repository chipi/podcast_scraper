---
id: 0090_segment_speakers_follow_credit
class: full
status: withdrawn
issue: none (database's ask, 2026-12-26, batch 4 item A16 4e)
touches:
  - src/podcast_scraper/upgrade/migrations/m0090_segment_speakers_follow_credit.py
---

# 0090: segments stop naming a speaker whom no quote of the item credits any more

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change would write `segments.speaker_id` of served items and the `search_chunks`
rows cut from them, which a listener sees (the transcript's speaker per segment, a search hit's
speakers). The gate report decides the class at step 7.

Status: withdrawn 2026-12-26, after §3. No module was written, and none will be.

## Withdrawn

Withdrawn 2026-12-26. Decision: the operator's answer to §3's call, relayed by the database session
the same day: "0090: withdraw it. Record the 5 bindings as consistent with their labels, with your
§3 evidence: every stored name agrees, and applying 0090 would cost 502 segments and 74 chunks.
The record stays as the account and has no module." Confirmed by the operator in the ingestion
session, 2026-12-26 ("1 yes to all").

The 5 bindings in items 194, 221, 486 and 2553 are recorded as consistent with their labels (§3):

- for each voice, the segment label, the bound entity's label, the canonical's label, the
  identity display name and the KG host role all name the same person;
- applying 0090 would have removed that person from 502 segment rows and 74 `search_chunks` rows.

What stays open is not this record's. §3's option (c), whether a named voice should carry its
person when no quote credits it (648 voices in 556 items on the clone), is a rule question for its
own change.

## 1. Intake

- The rule the rows follow. A segment carries a `speaker_id` only for a person that one of the
  item's quotes is credited to.
  - Common `stages/gi/db_write.py` (read at 52ac36d0): `write_item` passes `_name_segment_speakers`
    only the speakers of the item's placed quotes (:315). The function first sets every
    `speaker_id` of the item to NULL (:390), then binds a label's segments to an entity only when
    the label compares equal to one of those speakers (:391-:406).
  - Public `upgrade/migrations/m0072_published_names_completed.py` follows the same rule for the
    voices it writes: a voice takes its entity only when that entity is a speaker of one of the
    item's quotes (:612-:631).
  - `db/search_chunks_writer.py` derives `search_chunks.speakers` from the segments of the chunk's
    range (:16).
- The defect. Two rows migrations changed which quotes credit an entity, and did not re-derive the
  segments of voices outside their own scope:
  - 0072 re-credits the quotes of the voices on its list, to the voice's new person or to none.
    It binds segments only for its listed voices.
  - Common `m0074_quotes_inside_one_turn` removes a quote whose segment range holds two voices,
    with its `insight_support` rows. It rewrites `insight_attribution`, and it never writes
    `segments.speaker_id`.
  - Where those changes took away every quote crediting an entity, the segments of the item's
    other voice with that entity's label kept the binding. The segments now name a speaker whom no
    quote of the item credits. A fresh GI write of the item would clear it (db_write.py:390).
- The inverse already exists. 0083 (`m0083_segment_speakers_by_stored_label`) adds bindings, from
  a measured list, where the rows' quotes name an entity and the segments carry none. It never
  removes a binding. This change is the other direction.
- Reading list:
  - `docs/guides/CORPUS_CHANGE_METHOD.md`;
  - the 0083 record and migration (a rows migration over `segments.speaker_id` with receipts and a
    recomputation of `search_chunks.speakers`);
  - the 0072 and 0074 records and migrations;
  - `upgrade/rows.py` (`Rows.update`, receipts, `verify_rows`, `undo_migration`);
  - the reads in §2.
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: segments bound to an entity whose canonical is not the canonical of any
speaker of the item's quotes (`evidence.speaker_id`). The comparison goes by canonical, as db_write
binds.

Baseline: `rhx_clone_rebuild4`, read-only, as `corpus_ro`, 2026-12-26. The newest applied
migrations there are 0082, 0083 and 0084 (2026-12-21). The clone has no `corpus_revision` key in
`corpus_meta`. The scripts sit in the ingestion session's scratchpad, under `item82/`:

- `q4e_stale.py`: the corpus-wide count, split by whether 0072's or 0074's evidence receipts moved
  a quote off that entity in that item;
- `q4e_stale2.py`: per voice, the segment rows, the quotes credited now, the receipts and the
  `search_chunks` rows;
- `q4e_stale3.py`: what each receipt did (re-credit or removal) and whether the evidence row
  exists today.

Result, corpus-wide: 5 voices in 4 items, all served. All 5 are in items where 0072's or 0074's
receipts moved the credit; there are none outside that class. The cleaned variant carries no voice
ids, and none of its segments is in the set.

| Item | `content_items.natural_id` | Voice | Entity (own canonical) | Segments (raw + adfree) | Quotes credited now | `search_chunks` holding the entity |
| --- | --- | --- | --- | --- | --- | --- |
| 194 | `a17b5dc0-ec22-11f0-b110-bf9afc804d86` | SPEAKER_00 | 3862 (yes) | 45 + 45 | 0 | 29 |
| 221 | `e45c3256-1b1a-11f0-a6b5-fbc22f1b9874` | SPEAKER_02 | 3862 (yes) | 22 + 22 | 0 | 12 |
| 486 | `77d27e49-f26e-4c79-8913-b4cf01192cf5` | SPEAKER_01 | 9797 (yes) | 23 + 23 | 0 | 18 (the item's, both voices) |
| 486 | `77d27e49-f26e-4c79-8913-b4cf01192cf5` | SPEAKER_03 | 9797 (yes) | 70 + 70 | 0 | (counted above) |
| 2553 | `tag:blogger.com,1999:blog-1793063735579568706.post-2177619757114602526` | SPEAKER_09 | 61440 (no) | 91 + 91 | 0 | 15 |

Totals: 251 segment rows per variant, 502 in all, on 8 documents. 74 `search_chunks` rows. Every
listed segment has `voice_type` NULL.

What moved the credit (evidence receipts whose `before.speaker_id` is the entity and whose
`after` differs):

| Item | Migration | Receipts | What the receipt did | Evidence row today |
| --- | --- | --- | --- | --- |
| 194 | 0072 | 65 | re-credited to none | 60 exist, 5 gone |
| 194 | 0074 | 4 | removed (`after` is JSON `null`) | gone |
| 221 | 0072 | 22 | re-credited to another entity | exist |
| 221 | 0074 | 1 | removed | gone |
| 486 | 0074 | 1 | removed | gone |
| 2553 | 0074 | 1 | removed | gone |

None of the 5 voices has a segment receipt from any migration. 0072, 0073 and 0084 have segment
receipts on other voices of items 194, 221 and 486 (2,096, 1,452 and 34). So each binding predates
the receipted migrations and was written when quotes still credited the entity.

The proposed rule, for §3 and §4 to test: on an item where 0072's or 0074's evidence receipts moved
a quote off an entity, set `speaker_id` to NULL on every segment bound to an entity that no speaker
of the item's quotes resolves to. Then recompute `search_chunks.speakers` of the chunks of the
documents written, as 0083 does, stamp the items, and record a receipt per row so undo restores the
binding. Inputs: the rows only (`segments`, `evidence`, `entities`, `migration_receipts`).

Open for §3 and the reader, not decided here:

- Whether an unbound segment keeps its label. The label is the name; db_write keeps labels and
  sets only `speaker_id`, so this rule would keep them.
- Item 2553's entity 61440 is not its own canonical. The comparison by canonical covers it, but
  how 61440 came to be bound is not traced.
- Scope. The rule as written reaches only items those two migrations touched. A stale binding with
  no receipt behind it would need another rule; the count above found none on this clone.

## 3. Diagnosis by loss

Read 2026-12-26 on `rhx_clone_rebuild4`, read-only, as `corpus_ro`. Scripts in the ingestion
session's scratchpad, `item82/`: `q4e_s4.py` (segments, chunks, the writer's derivation replayed,
61440) and `q4e_s4b.py` (labels against entities).

**What a listener sees today, per surface.** Re-checked on this branch (84ae14276) for the readers
below; the other rows are 0083's table (§3 of its record), whose lines this change does not move.

| Surface | Reads `segments.speaker_id`? | Today, for the 502 segments | If 0090 applied |
| --- | --- | --- | --- |
| Transcript text and turn names (`intents.shown_speakers`, `db/intents.py:1175`; the snippet readers at `:298-302` and `:440-444`) | Yes: the canonical's decided display name, else the segment's `speaker_label` | The display name, which equals the label (all 5, below) | The label: the same text |
| `item_segments`' `speaker` (`db/intents.py:2183-2184`, the canonical's natural id) | Yes | `person:…` of the bound entity's canonical | NULL |
| `search_chunks.speakers` and a search hit's speakers, and a speaker filter | Yes (`db/search_chunks_writer.py:103`, `:111-120`) | The person, on 74 chunks | Gone from 74 chunks; 30 of them hold no speaker after |
| Served raw transcript entries (`db/transcript_segments.py:40`) | No: label, voice type, role, voice id | — | — |
| `turns` sidecar | No: Common `m0076_turns_from_rows` reads `speaker_label` and `voice_id` (0083 §3) | — | — |
| Person pages' quotes, person tools, projections (`db/graph.py`, `db/projections.py`, the person intents) | No: they read `evidence.speaker_id` (0083 §3) | No quote credits the person in these items, so none lists a quote | — |
| `person_roles` and `item_entities` (`contributes_to`, `mentions`) | No: written by the KG import (`db/importers/corpus_kg.py:1-30`, `:283-:306`) from the item's KG file | The person is `host` in `person_roles` in all 4 items; `contributes_to` with `role: host` in 194, 221 and 486; `mentions` in all 4. No migration receipt wrote any of them | Unchanged: they are the KG's, not derived from segments, and 0090 does not write them |

**Is any of the 5 bindings wrong?** The rows give no sign of it. For every one of the 5 voices:

- the voice carries one label;
- the bound entity's stored label equals the segment label;
- its canonical's label equals the segment label;
- the newest identity build's display name for that canonical equals the segment label;
- the item's KG makes the same person a host of the item (`person_roles` `host` in all 4 items,
  the bound entity's own id; `item_entities` `contributes_to` with `role: host` in 194, 221 and
  486). Script `q4e_s4c.py`.

| Item | Voice | How the credit left | What that says about this voice |
| --- | --- | --- | --- |
| 194 | SPEAKER_00 | 0072 re-credited 65 quotes of the item's other voices to none; 0074 removed 4 quotes that span two voices | 0072's list judged other voices; this voice is not on it. 0074 judges a quote's span, not its speaker |
| 221 | SPEAKER_02 | 0072 re-credited 22 quotes of other voices to entity 5282; 0074 removed 1 | The same |
| 486 | SPEAKER_01, SPEAKER_03 | 0074 removed 1 | The same |
| 2553 | SPEAKER_09 | 0074 removed 1 | 0049's reviewed list renamed this voice to today's label (role host) |

So the stale bindings cost a listener nothing that the rows can show. Search finds the person where
the label, the entity and the display name all say the person speaks. The change would remove that
on 74 chunks, and the transcript would show the same name with no person behind it. What the change
buys is agreement with the writer's rule: a fresh GI write of these items would clear the same 502
segments (`db_write.py:390`).

**The three points left open in §2, settled:**

- Keep the label: yes. db_write keeps `speaker_label` and writes only `speaker_id`
  (`db_write.py:390-:406`), and `shown_speakers` falls back to the label. So the transcript text
  would not change. That is why the change shows a listener no gain: the name stays and only its
  link goes.
- Scope, only the receipted items: yes. The corpus-wide count (§2) finds the same 5 voices with or
  without the receipt condition, so the condition changes nothing today. It keeps a future run from
  unbinding a voice whose binding came by a route these receipts don't explain.
- Item 2553's entity 61440: it is a person whose canonical is 61377. Importer rule merges joined it
  there (identity_changes, nine `merge` rows, `rule`, `accepted`, 2026-12-08 to 12-21), after the
  binding was written. db_write would bind the canonical (`db_write.py:385`, `canonical.get(...)`).
  So the binding to a non-canonical id is older than the merges. No quote of 2553 credits 61377 or
  anything resolving to it. Comparing by canonical selects the voice either way; 61440 is bound in
  4 items.

**The writer's rule itself.** db_write binds only quote speakers because those are the only ids it
holds for the item: it gets `entity_ids` from the GI file's quote speakers (`db_write.py:315`). No
record I found says that an unquoted named voice must stay unbound. Corpus-wide, 648 named voices
in 556 items are unbound and unquoted today. That is the state this change would put the 5 into.

**The call** (for the database session, before §4):

- (a) Go on with 0090. The 502 segments and 74 chunks lose the person, and the rows agree with the
  writer's rule.
- (b) Withdraw 0090 and record the 5 as consistent with their labels.
- (c) The other direction, as its own change: whether a named voice should carry its person when no
  quote credits it (the 648). That is a rule question, not this record's.

§4 is not written until the call is made.

## 4. Prediction

Not written: withdrawn after §3.

## 5. Acceptance

Not written: withdrawn after §3.

## Not covered

- Prod. Every number above is the clone's; prod's rows are not read.
- Whether more 0072 or 0074 runs are pending on prod that would add to the class.
- How the 5 bindings were first written (which run of the GI writer, and when). The receipts show
  only that each one predates 0072.
- Search: only `search_chunks.speakers` is counted. Other surfaces built from segment speakers
  (the transcript view's speaker per turn, the turns sidecar, the person pages) are not counted for
  these 4 items.
