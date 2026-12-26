---
id: segment_speakers_follow_credit   # a draft; the migration number comes from the database session
class: full
status: open
issue: none (database's ask, 2026-12-26, batch 4 item A16 4e)
touches:
  - src/podcast_scraper/upgrade/migrations/mNNNN_segment_speakers_follow_credit.py
---

# Segments stop naming a speaker whom no quote of the item credits any more

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change would write `segments.speaker_id` of served items and the `search_chunks`
rows cut from them, which a listener sees (the transcript's speaker per segment, a search hit's
speakers). The gate report decides the class at step 7.

Status: §1 and §2 are filled. §3 onwards is not started, and no module exists.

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

_TODO_

## 4. Prediction

_TODO_

## 5. Acceptance

_TODO_

## Not covered

- Prod. Every number above is the clone's; prod's rows are not read.
- Whether more 0072 or 0074 runs are pending on prod that would add to the class.
- How the 5 bindings were first written (which run of the GI writer, and when). The receipts show
  only that each one predates 0072.
- Search: only `search_chunks.speakers` is counted. Other surfaces built from segment speakers
  (the transcript view's speaker per turn, the turns sidecar, the person pages) are not counted for
  these 4 items.
