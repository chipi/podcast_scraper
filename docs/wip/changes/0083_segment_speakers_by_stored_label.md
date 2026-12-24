---
id: 0083_segment_speakers_by_stored_label
class: full
status: landed
issue: none (database's ruling, 2026-12-18; Common's held branch fix/gi-segments-named-by-stored-label)
touches:
  - src/podcast_scraper/upgrade/migrations/m0083_segment_speakers_by_stored_label.py
  - src/podcast_scraper/upgrade/lists/0083_segment_speakers_by_stored_label.json
---

# 0083: a segment whose label is its speaker's stored label takes that speaker

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change writes `segments.speaker_id` of eight served items and the `search_chunks`
rows cut from them, which a listener sees (the transcript's speaker per segment, a search hit's
speakers). The gate report decides the class at step 7.

Steps 1 to 8 are filled: the step-5 reader accepted §4 (revision 4), §6 holds the build, §7 the
measure on a clone, §8 the step-8 reviewer's verdict.

## 1. Intake

- The defect. Common's GI row writer sets `corpus.segments.speaker_id` only where
  `segments.speaker_label` equals the name the GI file gives the speaker.
  - Common's `stages/gi/db_write.py`, `_name_segment_speakers` (the function
    starts at :362 on Common's `main` checkout in `wt-common-reg`, 3426fc35; its caller is at :314).
    It groups the item's quote speakers by `labels.get(written, written)` (the GI name), clears
    every `speaker_id` of the item, and sets it only on segments whose `speaker_label == name`,
    and only when exactly one entity has that name (:370-:380).
  - An entity that already existed keeps its stored `entities.label`. Where the GI spells the name
    another way (GI "David", the entity's label "David Tizzard"), the segments stay unnamed while
    the item's `evidence` rows name that entity.
- Database's ruling (2026-12-18): Common's fix matches the stored label from now on (held branch
  `fix/gi-segments-named-by-stored-label`); the rows already written are fixed by a rows migration
  here, 0083, from stored evidence, under the prod-corpus rule (no DGX, no relabel, no rebuild).
- Why a shipped list and not a rows-only rule. The GI names are not in the rows, so a rows-only rule
  ("a NULL segment whose label equals the stored label of exactly one of the item's evidence
  speakers") cannot see an ambiguity the GI shows. Read on c_rc_walk, item 2780 (`1_2766140`,
  served) has 330 NULL segments labelled `Yushan`, and its evidence speakers are
  `person:fei-fei` ("Fei Fei"), `person:unresolved-yushan-1-2766140` ("Yushan", not its own
  canonical) and `person:yushan` ("Yu Shan", its own canonical). The writer leaves the 330
  unnamed (per the measure: its GI holds two speaker ids both named "Yushan"). A rows-only rule
  would name them to `person:unresolved-yushan-1-2766140`, a placeholder that is not its own
  canonical. Revision 3 lists 2780 as a `canonical_twin` naming the canonical `person:yushan`, on
  database's ruling that the two ids are one person, which the rows can check (both resolve to
  66889) but a rows-only label rule cannot. So the change is the measured list; the rows only
  check it.
- The reading list: `docs/guides/CORPUS_CHANGE_METHOD.md`; the 0081 record and migration
  (`upgrade/migrations/m0081_bridge_ids_on_their_rows.py`: a shipped list, `EXPECTED` in the code
  for verify, a refusal of any other selection), `upgrade/rows.py` (`Rows.update`, receipts,
  `verify_rows`, `undo_migration`); the measure's script `~/.cache/ptg/m/0082/noid_corpus.py`
  and its output `noid_corpus.json`.
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: the segments whose label is a stored entity label and that carry no
speaker. Baseline = c_rc_walk (the rehearsal-final import plus the rows migrations to 0081), read-only. It is batch 3's state, the one 0083 runs on: 0083 applies after
0081.

How it was measured: `~/.cache/ptg/m/0082/noid_corpus.py CORPUS_ROOT DB_URL`, output
`~/.cache/ptg/m/0082/noid_corpus.json`. For each of the 3,610 served `.gi.json` files it parses the
file with Common's own reader (`read_item_values`), replays `_name_segment_speakers`' grouping twice
(by the GI name, today's rule; by the GI name or the entity's stored label, the proposed rule; a name
still mapped to more than one entity stays unnamed), and counts the segments the second names and
the first does not. Result: `gi_files 3610`, `items_gaining 2`, `segments_gaining 1098`,
`distinct_labels 2`, `items_losing []` (no item loses a name it has today).

| `content_items.item_id` (c_rc_walk) | `content_items.natural_id` | Segment label | Entity natural id (id, label) | Segments |
| --- | --- | --- | --- | --- |
| 1019 | `cbd19afe-4f0a-4c12-82b4-dd79afd8d5a5` | `David Tizzard` | `person:david-tizzard` (24275, "David Tizzard", own canonical) | 680 |
| 1961 | `0f5fa6cc-9139-43f1-98fc-34b28f9e12c2` | `João Jaroszynski Silva` | `person:joao-jaroszynski-silva` (47423, "João Jaroszynski Silva", own canonical) | 418 |

The GI spellings the measure saw: item 1019 "David"; item 1961 "Professor João Jaroszynski Silva".
Both items have `served = 1`.

**Three more entries, by hand (database's ruling, 2026-12-19: known issues close in batch 3 by
list, not by a looser rule).** The §10 query `unnamed_by_stored_label.sql`, check B (an evidence
speaker with no segment by id or label, in an item with a name-like label no evidence speaker
holds), found three items on c_rc_walk where the speaker is unnamed under a spelling neither the GI
name nor the stored label matches:

| `content_items.item_id` | `content_items.natural_id` | Segment label | Entity natural id (id, stored label) | Segments |
| --- | --- | --- | --- | --- |
| 1046 | `ad9a591b-bcaa-40e6-8a1c-353e1bbb0704` | `Tatiana Teixeira` | `person:tatiana-teixeira` (25145, "Tatiana", own canonical, 98 evidence rows) | 1,444 (722 on 3136, 722 on 3138) |
| 3513 | `https://feedhost.fm/ff1ee4be417e` | `Dr Carla Mitchell` | `person:carla-mitchell` (80949, "Dr. Carla Mitchell", own canonical, 94) | 276 (138 on 10537, 138 on 10539) |
| 3684 | `01a1c6f7-44d3-7eaf-95ea-cb9de51baff2` | `swyx` | `person:unresolved-swyx-01a1c6f7-44d3-7eaf-95ea-cb9de51baff2` (88835, "Swyx", own canonical, 14) | 1,204 (602 on 11050, 602 on 11052) |

Every listed segment is `speaker_id` NULL and `voice_type` NULL. Each entry is listed only on a
reader's hand confirmation that the label's segments and the entity's quotes are one person.

**Three canonical twins (database's ruling (c), 2026-12-19).** `twin_speakers.sql` finds the items
whose evidence names two person entities under one normalised stored label: 3 corpus-wide. In each,
the GI file carries two speaker ids for one person (an ASR-spelled id or an unresolved placeholder
beside the real one, both given one name by a later respelling; ids never move with a spelling),
and `entities` already resolves both to one canonical. The writer's ambiguity rule counts entity
ids, so it named neither.

| `content_items.item_id` | `content_items.natural_id` | Segment label | Evidence speakers (stored label) | Canonical (id) | Segments |
| --- | --- | --- | --- | --- | --- |
| 2780 | `1_2766140` | `Yushan` | `person:unresolved-yushan-1-2766140` ("Yushan"), `person:yushan` ("Yu Shan") | `person:yushan` (66889) | 330 (165 on 8338, 165 on 8340) |
| 3581 | `43627a93-796f-4805-89ae-76c7bed4997d` | `Amanda Aronczyk` | `person:amanda-aronchik`, `person:amanda-aronczyk` (both "Amanda Aronczyk") | `person:amanda-aronchik` (84980) | 386 (193 on 10741, 193 on 10743) |
| 3609 | `84e80865-2556-470a-9f62-d1106c5aede6` | `Jeff Guo` | `person:jeff-guo`, `person:jeff-kuo` (both "Jeff Guo") | `person:jeff-guo` (84981) | 128 (64 on 10825, 64 on 10827) |

No segment with these labels carries a `speaker_id` today.

**Hand confirmation** (a fresh sonnet reader, 2026-12-19, read-only on c_rc_walk: each evidence
span of the entity joined to the segments it covers, a sample of the label's segments, the
episode's addresses and introductions, and the item's other speakers):

- 1046, CONFIRMED. All 98 evidence spans (document 3138, seqs 8 to 963) sit only in `Tatiana
  Teixeira` segments. The host addresses "Tatiana" (seq 33-34) and the next turn is that label
  (seq 37). The only evidence speaker of the item is 25145. The other voices are an ad read, the
  host and short unidentified back-channel.
- 3513, CONFIRMED. All 94 spans (document 10539, seqs 7 to 173) sit only in `Dr Carla Mitchell`
  segments. The interviewer introduces "Dr. Carla Mitchell" (seqs 1-3) and seq 7 answers as her.
  Caveat, not on the list's account: seq 174, the interviewer's closing thanks, is labelled `Dr
  Carla Mitchell`; no evidence row covers it, and 0083 names it with the rest of the label.
- 3684, CONFIRMED with a caveat. All 14 spans (document 11052) sit in `swyx` segments, in the
  host's voice and first person; the guest (Zeno Rocha) and a second questioner (RJ Honicky) have
  their own labels and evidence. Caveat: with two interviewers, a co-host's short back-channel turns
  ("Yeah.", "Okay.") could sit under `swyx`; text alone cannot rule that out.

Read-only checks on c_rc_walk (`psql postgresql://podcast:podcast@127.0.0.1:32784/c_rc_walk -XAtc`,
2026-12-19), each a plain SELECT:

```sql
select i.item_id, s.document_id, d.kind, d.variant, d.supersedes_id is not null as sup,
       s.speaker_label, s.speaker_id is null as nullid, s.voice_type is null as novt, count(*)
from corpus.segments s join corpus.documents d using(item_id,document_id)
join corpus.content_items i using(item_id)
where i.item_id in (1019,1961)
  and s.speaker_label in ('David Tizzard','João Jaroszynski Silva')
group by 1,2,3,4,5,6,7,8 order by 1,2,6,7,8
```

```text
1019|3055|transcript|raw|f|David Tizzard|t|t|340
1019|3057|transcript|adfree|f|David Tizzard|t|t|340
1961|5881|transcript|raw|f|João Jaroszynski Silva|t|t|209
1961|5883|transcript|adfree|f|João Jaroszynski Silva|t|t|209
```

So items 1019 and 1961 each have 2 labelled current documents (raw and adfree; their cleaned
documents carry no labels), the label on every one of their segments, `speaker_id` NULL and
`voice_type` NULL on all 1,098; no segment with either label carries another `speaker_id`
(`select item_id, speaker_label, speaker_id, count(*) ... group by 1,2,3` returns `1019|David
Tizzard||680` and `1961|João Jaroszynski Silva||418`).

The evidence that each person speaks in the item (`evidence.speaker_id` joined to `entities`):

```text
1019|person:david-tizzard|David Tizzard|t|6
1019|person:jihoon-suk|Jihoon Suk|t|144
1961|person:diego-chaves-gonzalez|Diego Chaves-González|t|28
1961|person:joao-jaroszynski-silva|João Jaroszynski Silva|t|23
```

The last column is the evidence rows, the 4th "its own canonical". No other evidence speaker of
either item has the listed label (the clash query, `e.label = label and e.entity_id <> entity`,
returns 0 rows for both).

Corpus-wide baseline: `segments` with a label and no `speaker_id`: 1,527,977; `search_chunks`
132,005. Item 2780's 330 `Yushan` segments are NULL; revision 3 lists them as a canonical twin.

## 3. Diagnosis by loss

Three causes. Items 1019 and 1961 (1,098 segments): the writer's name equality against the GI name
only (§1). Items 1046, 3513 and 3684 (2,924 segments): a segment label that equals neither the GI
name nor the stored label (an added surname, a full stop, case); the stored-label fix does not
reach them, and database ruled they close by hand-confirmed list entries. Items 2780, 3581 and 3609 (844
segments): two speaker ids of one person under one name in the GI, already one canonical in
`entities`, which the writer's ambiguity rule counts as two people (the canonical twins above). The
loss is each item's transcript showing those segments with no person, and its `search_chunks`
carrying no speaker for the ranges they sit in.

- Ranked by outcome lost: item 1019, 680 segments (`David` against "David Tizzard"); item 1961,
  418 (`Professor João Jaroszynski Silva` against "João Jaroszynski Silva"). The stored-label
  measure finds no third item; the two other causes add 1046, 3513, 3684 and the twins.
- Not a loss: an item that names the person today by another route loses nothing (`items_losing`
  is empty).
- The samples read: the two examples in `noid_corpus.json` (§2); the four document rows above.
  Item 2780 is a loss of the third cause (two ids of one person), not of the first.

### The derived surfaces of `segments.speaker_id`

Found by reading every reader and writer of the column in this repository (`git grep -n
"speaker_id\|speaker_label" -- src`, then the table `segments` in `db/`, `search/`, `server/`,
`enrichment/`), and by listing the columns named `*speaker*` in schema `corpus` on c_rc_walk
(`information_schema.columns`: `canonical_insights.speaker_count`, `evidence.speaker_id`,
`insights.speaker_voice_type`, `search_chunks.speakers`, `segments.speaker_id`, `.speaker_label`,
`.speaker_role`) and the materialized views of `corpus` (`pg_matviews`: none).

| Surface | file:line | Derived from `segments.speaker_id`? | What 0083 does |
| --- | --- | --- | --- |
| `search_chunks.speakers` (a stored array) | writer `db/search_chunks_writer.py:101-108` (`_cuts` reads `segments.c.speaker_id`), `:140-146` (`speakers` = the sorted distinct ids over `start_seq..end_seq`), compared at `:162-174`, replaced at `:177-199`; column `db/schema.py:921` | Yes. The one stored derivative. | Rewrites `speakers` of exactly the affected items' chunks, by `ctx.rows.update('search_chunks', {chunk key}, {speakers: ...})` with a receipt per row, computed as the writer does (the sorted distinct non-NULL `speaker_id` of the chunk's document over its seq range, after the segment update, in the same transaction). Other columns of the row and the vectors (`embeddings`, keyed by the chunk's `natural_id` and text hash, not by speakers) are not touched. No `replace_item_chunks` call: it deletes and reinserts, and deletes vectors of gone chunks (`:194-198`); here no chunk goes. |
| search hit's `speakers` | read `db/intents.py:271-314` (`_chunks_statement`: lateral over `search_chunks.speakers` to the canonical natural ids), `:349-353` (`chunks_by_natural_ids`); `search/corpus_search.py:579` | At read time, from `search_chunks.speakers`. | Nothing stored; follows from the row above. |
| a transcript's `speaker` per segment | read `db/intents.py:1771` (`item_segments`), `:1824-1831` (outer join `entities` on `s.speaker_id`, then the canonical); `SEGMENT_COLUMNS` `:1719` | At read time. | Nothing stored. After the migration the 4,866 segments read the entity's canonical natural id. Its other caller, `search/news_index.py:186`, reads article bodies only. |
| the served raw transcript entries | `db/transcript_segments.py:33-41` (`_ENTRY_COLUMNS`) | No: it reads `speaker_label`, `voice_type`, `speaker_role`, `voice_id`, not `speaker_id`. | Nothing. |
| `check-corpus` `array_entity_ids` | `db/corpus_checks.py:254-259` | Reads `search_chunks.speakers` for ids with no entity row. | Stays passing: the ids written are `entities.entity_id` of the eight listed rows. |
| `check-corpus` `segment_voice_ids`, `evidence_ms` | `db/corpus_checks.py:593-612`, `:387-404` | No: label and ms only. | Nothing. |
| `check-corpus` `present_speakers` | `db/corpus_checks.py:583-592` | No: `evidence.speaker_id`. | Nothing. |
| the person tools, speaker projections | `db/graph.py:202-224`, `:476`, `:797-806`, `:2017`; `db/projections.py:39`; `db/intents.py:459`, `:561`, `:3303`, `:3343`, `:4361-4504`; `db/intents_explore.py:126-136` | No: every one reads `evidence.speaker_id`. | Nothing. |
| `item_sidecars` of the eight items: `turns`, `context`, `speaker_diagnostics`, `asr`, `bridge` (each item has these five kinds, one each) | `db/importers/podcast_modules.py:130-131` (the kinds) | Not read from `segments.speaker_id`. Read on c_rc_walk: a `turns` entry carries `speaker`, `speaker_label`, `speaker_role`, `voice_type` and `segment_idx`, no entity id; `context.people` are names; a text match of `person:david-tizzard`, `person:joao-jaroszynski-silva` and `"speaker_id"` over both items' sidecar bodies hits `bridge` only (an identity written by the bridge builder from the KG and GI, not from segments). `turns` is built by Common's `m0076_turns_from_rows`, which reads `speaker_label` and `voice_id`, never `speaker_id` (`m0076_turns_from_rows.py:75, 88, 168, 251`). | Nothing. |
| the `corpus` materialized views | `pg_matviews` where schemaname = 'corpus' | None exists. | Nothing. |
| `person_rankings`, `topic_speakers`, `canonical_insights.speaker_count` | `db/schema.py:2092`; `db/projections.py` | Built from `evidence`, `insights`, `insight_support`; not from segments. | Nothing. |
| the search index's rows source | `search/rows_source.py:192-194` | Reads `text`, `start_ms`, `end_ms` only. | Nothing. |
| LanceDB's `speaker_id` column | `search/backends/lancedb_backend.py:140`, `search/cli_handlers.py:328` | It holds a GI quote's speaker from the GI payload; the aux table "stores no speaker_id". A transcript hit's speakers are read from `search_chunks` rows (`corpus_search.py:579`). | Nothing; no full index rebuild. |

**The name a listener can see change** (the step-8 reviewer's finding, traced 2026-12-19):

- The transcript view and its highlights name a segment from `speaker_label`, which 0083 does not
  write. The segments contract takes its `speaker` text from Common's `_segment_speaker`
  (`speaker_stage/display.py:29-62`: a named voice shows its `speaker_label`), through
  `server/segments_view.py:97` (`read_hooks.segment_speaker`); Player's highlights read that
  contract's `speaker` (`highlight_here.py:75`, `:106`). So a transcript keeps showing "Yushan",
  "swyx" and the rest as today.
- A search hit's `speakers` are canonical natural ids (row 2 of the table). Wherever a surface
  turns them into a name, it gets that canonical's shown label (`intents.shown_label`: the
  identity build's decided display name, else `entities.label`), the same as every other named
  speaker in search. Four entries' shown labels differ from their segment label:
  - 1046: segment "Tatiana Teixeira", shown label "Tatiana" (`person:tatiana-teixeira`);
  - 2780: segment "Yushan", shown "Yu Shan" (`person:yushan`; ruling (5) is about this display);
  - 3684: segment "swyx", shown "Swyx";
  - 3513: segment "Dr Carla Mitchell", shown "Dr. Carla Mitchell".
- So on those 240 chunks a hit that showed no speaker (89) or another speaker only (151) gains
  the person, named by the shown label, and a speaker filter on that person now matches them.
- Not verified: which Player, Studio or MCP views print a search hit's speaker names. None of them
  is in this repository.

If a derivative cannot be rebuilt from stored rows the builder stops and reports it. None found:
`search_chunks.speakers` is rebuildable from the stored segments, which is its writer's own rule.

## 4. Prediction

Dated: 2026-12-19T02:55Z (revision 4: the step-5 reader's conditions; the integers are revision 3's).
Revision 3, 2026-12-19T02:48Z, listed eight entries; revision 2,
2026-12-19T02:46Z, held five entries (the three canonical twins were not yet listed); revision 1,
2026-12-19T02:36Z, held two. Each earlier reader was stopped before a verdict.

The rule (migration `0083_segment_speakers_by_stored_label`, to be written at step 6):

- **The selection** is the shipped list `upgrade/lists/0083_segment_speakers_by_stored_label.json`:
  entries `{item, label, entity}`: an item natural id, the exact segment label, an entity natural id.
  Each entry also carries `basis`: `stored_label` (1019, 1961), `hand_confirmed` (1046, 3513,
  3684) or `canonical_twin` (2780, 3581, 3609). The list holds the eight rows of §2, items named by their natural ids, never the dump's
  integer ids. `EXPECTED` in the code holds the same eight entries for verify (0081's shape).
- **One transaction, every check before the first write.** Apply checks every entry first and
  refuses the whole run, naming item, label and why, unless
  every entry holds all of these:
  1. the item exists; the entity exists, is of type `person`, is its own canonical
     (`canonical_id = entity_id`); for a `stored_label` entry its `entities.label` equals the
     listed label byte for byte; for a `hand_confirmed` entry the label may differ (§5 holds the
     reading that ties them);
  2. the entity, or an entity whose canonical it is, is the `speaker_id` of at least one of the
     item's `evidence` rows;
  3. no other entity that speaks in the item's `evidence` has a stored `label` equal to the listed
     one, or to the listed entity's stored label; for a `canonical_twin` entry, "other" means an
     entity whose `canonical_id` is not the listed entity: at least two of the item's evidence
     speakers resolve to it, and every evidence speaker whose stored label equals the listed label
     resolves to it; and at least one evidence speaker of the item has the listed label as its
     stored label, and at least two distinct evidence speakers' entity ids resolve to the listed
     entity;
  3b. for a `hand_confirmed` or `canonical_twin` entry, the rows' own tie between label and person:
     the item has at least one `evidence` span of the listed entity (for a twin, of an entity that
     resolves to it), and no such span covers a segment whose label is not the listed one
     (`spans_inside_label.sql`: on c_rc_walk 98, 94, 14, 60, 20 and 18 spans for 1046, 3513, 3684,
     2780, 3581 and 3609, 0 touching another label). Verify re-checks it;
  4. the item has at least one segment with that `speaker_label`, `speaker_id IS NULL` and
     `voice_type IS NULL`; a segment with that label that already carries a different
     `speaker_id`, or a non-NULL `voice_type`, refuses (Common's writer does not test
     `voice_type`; 0083 does, and on c_rc_walk every listed segment has it NULL);
  5. the list file is the shipped one and the selection is exactly it (0081 refuses another
     selection; an entry the file lacks, or one it adds, refuses).
- **The write.** For each entry, `speaker_id` := the entity's `entity_id` on that item's segments
  (every document, so raw and adfree) where `speaker_label` = the label, `speaker_id IS NULL`,
  `voice_type IS NULL`; each changed row through `ctx.rows.update` (a receipt with its before
  image, so undo restores NULL exactly). Then, for the touched items' `search_chunks`, `speakers`
  recomputed as the writer does and written only where it differs, by `ctx.rows.update`. Then each
  touched item stamped through `ctx.rows.update('content_items', ..., {'updated_at': func.now()})`
  (0081's stamp, receipted).
- **Verify** reads `EXPECTED` and the rows, not the list file: each expected entry's segments
  (label, `voice_type IS NULL`) all carry the entity's id; the touched items' `search_chunks.speakers`
  equal the writer's derivation over the stored segments; receipts are the three tables below; the
  counts equal `EXPECTED`'s entries (as 0081, no hard segment count beyond what the rows give).
- **Undo** restores from the receipts, refusing if a row no longer holds its receipt's after-image.
- **A second apply** finds nothing pending (every listed segment carries the id) and refuses by
  rule 4 (no segment with that label and NULL id), as 0081's second run does; it writes 0 receipts.

Integers on c_rc_walk (the rehearsal-final import plus the rows migrations to 0081), read-only, 2026-12-19:

| Number | Before | After |
| --- | --- | --- |
| list entries | — | 8 (2 `stored_label`, 3 `hand_confirmed`, 3 `canonical_twin`) |
| items stamped (`content_items.updated_at`) | — | 8 (1019, 1961, 1046, 3513, 3684, 2780, 3581, 3609) |
| documents written into | — | 16 (3055, 3057, 5881, 5883, 3136, 3138, 10537, 10539, 11050, 11052, 8338, 8340, 10741, 10743, 10825, 10827) |
| `segments` rows changed | — | 4,866 = 680 (1019) + 418 (1961) + 1,444 (1046) + 276 (3513) + 1,204 (3684) + 330 (2780) + 386 (3581) + 128 (3609), half on each item's raw and adfree document |
| `segments` with a label and no `speaker_id`, corpus-wide | 1,527,977 | 1,523,111 |
| `search_chunks` rows of the eight items | 276 (69 on 3057, 26 on 5883, 45 on 3138, 10 on 10539, 64 on 11052, 18 on 8340, 21 on 10743, 23 on 10827; none on the raw documents) | 276 |
| `search_chunks` rows rewritten | — | 240 = 52 + 16 + 45 + 10 + 58 + 18 + 19 + 22: 151 gain the entity beside another speaker, 89 from none |
| `search_chunks` rows not rewritten | — | 36 = 17 (1019) + 10 (1961) + 6 (3684) + 2 (3581) + 1 (3609) |
| receipts | 0 | 5,114 = `segments` 4,866 + `search_chunks` 240 + `content_items` 8 |
| receipts per item | — | 1019: 733; 1961: 435; 1046: 1,490; 3513: 287; 3684: 1,263; 2780: 349; 3581: 406; 3609: 151 |
| entries refused | — | 0 |
| rows changed in any table other than `segments`, `search_chunks`, `content_items` | — | 0 (the framework's own tables aside, and `corpus_revision`, as 0081) |
| a second apply | — | refused by rule 4, 0 receipts |

The `search_chunks` split (SQL below): of the 240 rewritten rows, 151 held another speaker and gain
the entity beside it (52 of 1019, 4 of 1961, 58 of 3684, 17 of 2780, 20 of 3609) and 89 held none
(12 of 1961, 45 of 1046, 10 of 3513, 1 of 2780, 19 of 3581, 2 of 3609). In all 240 the stored array
is a subset of the new one (`old <@ new`): no chunk loses a speaker.

The SQL (read-only, c_rc_walk, files beside this record in
`0083_segment_speakers_by_stored_label/`; revision 3 lists the eight entries):

- `chunks_by_document.sql` (item, document, chunks, chunks that differ):

  ```text
  1019|3057|69|52
  1046|3138|45|45
  1961|5883|26|16
  2780|8340|18|18
  3513|10539|10|10
  3581|10743|21|19
  3609|10827|23|22
  3684|11052|64|58
  ```

- `chunks_baseline_drift.sql`: the same replay over today's stored segments; `…|0` for all eight
  documents, so the migration changes nothing but what the 4,866 segments change.
- `chunks_changed_kind.sql` (item, old empty, old subset of new, rows): `1019|f|t|52`,
  `1046|t|t|45`, `1961|f|t|4`, `1961|t|t|12`, `2780|f|t|17`, `2780|t|t|1`, `3513|t|t|10`,
  `3581|t|t|19`, `3609|f|t|20`, `3609|t|t|2`, `3684|f|t|58`.

Population reached: 8 items (all served), 16 current documents, 4,866 segments, 240 chunks. Not
reached: the other 6,868 items.

Must not move:

- every gating scoreboard number (the migration writes no `evidence`, `insights`, `insight_support`,
  `insight_mentions`, `entities`, `item_entities`, `identity_*`, `cluster_*` or projection row);
- the eight items' cleaned documents (3056, 5882, 3137, 10538, 11051, 8339, 10742, 10826): their
  segments carry no label, and none is written;
- the 6,868 items it does not list: no `content_items.updated_at`, no segment, no chunk;
- every segment of the eight items other than the 4,866: label, `voice_type`, `speaker_role`, text,
  times, and a `speaker_id` they already carry;
- `search_chunks` columns other than `speakers`; `embeddings` (0 rows written or deleted);
- the served transcript text, and `turns`, `context`, `speaker_diagnostics`, `bridge` sidecars;
- `check-corpus`: the set of failing checks equals the before set (no new failure; in particular
  `array_entity_ids` and `segment_voice_ids` stay as they are);

Trade-rule moves by identity: none to a voice's name, role or an insight. The one change a listener
sees: the 4,866 segments carry a person where they carried none, read through `item_segments`'
`speaker` (the entity's canonical natural id: `person:david-tizzard`,
`person:joao-jaroszynski-silva`, `person:tatiana-teixeira`, `person:carla-mitchell`,
`person:unresolved-swyx-...`, `person:yushan`, `person:amanda-aronchik`, `person:jeff-guo`), and
the 240 chunks list that person among their speakers.

Step-8 spot checks (each can fail):

- (a) `item_segments` of the eight items, the raw and adfree documents: the 4,866 segments read
  the expected `speaker`, every other segment is as before (a row-for-row diff of the before and
  after reads).
- (b) The rows-only negative control on a clone: add a second evidence speaker whose stored label
  equals a listed label; apply refuses, names the item and label, and writes 0 receipts.
- (c) A negative control for the list: remove an entry, add an entry; apply refuses, 0 receipts.
- (d) The apply-undo-apply drill on a clone: an aggregate hash of the `segments`, `search_chunks`
  and `content_items` rows of the eight items before; after the undo the hash equals the before hash
  and the migration reads pending; a second apply gives the same after-state as the first.
- (e) `chunks_by_document.sql`'s counterpart after the apply returns `…|0` for all eight documents (the
  stored `speakers` equal the writer's derivation); a count by SQL that shares nothing with the
  migration.
- (f) The full `check-corpus` result set equals the before set.
- (g) Negative controls on a clone, each refusing with 0 receipts: a twin's `canonical_id`
  repointed elsewhere; a `canonical_twin` label no evidence speaker holds; a span of a
  `hand_confirmed` entity moved onto another label's segment (rule 3b); a non-person entity; a
  listed entity that is not its own canonical; a listed segment given a `voice_type`.
- (h) At step 10, on prod's restore, the same SELECTs of §2 run before the apply; a different
  count, a clashing evidence label, or a segment already carrying another id reopens this section.

## 5. Acceptance

The fresh reader (a sonnet reviewer, 2026-12-19, read-only on c_rc_walk) read revision 3 after two
earlier readings were stopped by revisions. Verdict, quoted: **"ACCEPT WITH CONDITIONS. The numbers
are correct and the rule is deterministic from stored rows. The conditions below are four missing
guards, one known wrong attribution, and stale text."** It re-ran the segment counts (4,866;
1,527,977 to 1,523,111), every chunk query (240 of 276, split 151 and 89, drift 0), the receipts
(5,114) and §10's A = 5, B = 3, and found every evidence span of the hand-confirmed and twin entities
inside the listed label's segments.

Its conditions and what revision 4 does with each:

1. The `hand_confirmed` and `canonical_twin` guards were not deterministic. Revision 4 adds rule 3b
   (the span check, `spans_inside_label.sql`, in apply and verify), requires a `canonical_twin`
   label to be held by at least one evidence speaker and at least two distinct ids resolving to the
   listed canonical, and lists the negative controls in (g).
2. A known wrong attribution, 3513 seq 174 (the interviewer's closing thanks, labelled `Dr Carla
   Mitchell`, on both documents), and 3684's untestable risk that a co-host's short back-channel
   turns sit under `swyx` (about 217 short `swyx` segments on 11052). Both accepted by the
   operator in the public session's chat, 2026-12-19:
   - Operator accepted: 3513's 276 segments are named Carla Mitchell, seq 174 of documents 10537
     and 10539 (the interviewer's closing thanks, labelled `Dr Carla Mitchell`) among them, as a
     known wrong attribution the label already carries.
   - Operator accepted: 3684's 1,204 `swyx` segments are named swyx; a co-host's short
     back-channel turns under that label cannot be told apart from text.
3. A re-import clears what 0083 sets. Closed by Common's #175, whose rules reproduce all 8 entries
   (§10).
4. §10's prod re-check was incomplete. §10 now measures prod's candidate set rather than assuming
   the eight, runs the span check there, names B as the proxy count of GIs renamed while their
   segments were not re-cut, and states the snapshot and the order after 0072 and 0081.
5. Stale text: corrected (the two-item wording, 2780, §1, c_rc_walk's description, the cleaned
   documents added to must-not-move). Also rule 4's `voice_type` and the one-transaction
   precondition order.

Not done from its findings: integers for the gating scoreboard and the `check-corpus` before-set
(its finding 6) are taken at step 7 on the clone before the apply, and compared after.

## 6. Build

Tests first: `tests/integration/upgrade/test_m0083_segment_speakers_by_stored_label.py`, written
before the module. Red: `ImportError: cannot import name 'm0083_segment_speakers_by_stored_label'`
(module-wide, as 0081's: every test red for that one reason).

- **The list** `src/podcast_scraper/upgrade/lists/0083_segment_speakers_by_stored_label.json`: the
  eight entries of §4, each `{item, label, entity, basis}` with the item's and the entity's natural
  ids, read read-only on c_rc_walk (1019 `cbd19afe-...`, 1961 `0f5fa6cc-...`, 1046 `ad9a591b-...`,
  3513 `https://feedhost.fm/ff1ee4be417e`, 3684 `01a1c6f7-...`, 2780 `1_2766140`, 3581 `43627a93-...`,
  3609 `84e80865-...`). 3513 and 3684 carry the operator's acceptance of §5 as
  `operator_accepted`. The three twins name the canonical (`person:yushan`,
  `person:amanda-aronchik`, `person:jeff-guo`). Every listed label has the §2 count of segments
  with a NULL `speaker_id` and `voice_type` on c_rc_walk (680, 418, 1,444, 276, 1,204, 330, 386,
  128).
- **The migration** `src/podcast_scraper/upgrade/migrations/m0083_segment_speakers_by_stored_label.py`
  (`to_version` 2.8.33, 2.8.(number - 50)). `EXPECTED` in the code holds the same eight entries.
  - Apply, in the order of §4: rule 5 first (the file's entries are exactly `EXPECTED`), then for
    every entry rules 1 to 4 and 3b (reasons collected for all entries, every check before the
    first write), then the write. Any refusal refuses the whole run with item, label and why.
  - The write: the entity's id on the item's segments with the label, `speaker_id IS NULL` and
    `voice_type IS NULL`, every document, each through `ctx.rows.update` (a receipt with its before
    image). Then `search_chunks.speakers` of the chunks of the documents written, as
    `search_chunks_writer.document_chunk_rows` derives it (sorted distinct non-NULL `speaker_id`
    over `start_seq..end_seq`), written through `ctx.rows.update` only where it differs. Then each
    item's `updated_at` through `ctx.rows.update`, as 0081 stamps.
  - Verify reads `EXPECTED` and the rows, not the list file: every expected label's segments carry
    the entity's id (with at least one segment), rule 3b still holds for the non-`stored_label`
    entries, the receipts are on `segments`, `search_chunks` and `content_items` only (segments:
    the expected items' labelled NULL segments; chunks: the expected items; stamps: exactly the
    expected items), and a SQL derivation of the chunks' speakers over the stored segments equals
    the stored arrays for every chunk of the expected items (the drift query, as
    `chunks_baseline_drift.sql`).
  - Undo is the framework's.
- **Registration:** none, as 0081: batch 3's migrations register in one PR at the lock (run sheet
  §2); `registry.py` lists none of 0069 to 0081.
- **Tests** (26): apply names exactly the listed segments (28 on a small corpus of a
  `stored_label`, a `hand_confirmed` and a `canonical_twin` item, plus an unlisted item with the
  same label left alone) and the chunks follow (9 rewritten, none loses a speaker, 40 receipts);
  eleven refusals with 0 receipts and the rows unchanged (label differs, twin repointed, twin label
  held by no evidence speaker, span moved onto another label, non-person entity, entity not its
  own canonical, listed segment with a `voice_type`, a segment with the label carrying another id,
  no evidence of the entity, a second entity with the label in the evidence, no segment left to
  name); five selections that are not the list (missing, extra, another entity, another label,
  another basis); an unknown basis and a repeated item; the dry run; a second apply refused and
  undo then apply writing the same (undo digests equal, chunks and stamps included); verify failing
  before the apply and passing after; verify failing, nothing landing, when the chunks do not
  follow; verify re-checking the span rule; the shipped constants are the shipped list, the list is
  the record's eight entries, and the two acceptances ride on their entries.

## 7. Measure

Measured: 2026-12-19T08:34Z, on `c_m0083`, a `CREATE DATABASE ... TEMPLATE c_rc_walk` copy (the
rehearsal-final import plus the rows migrations to 0081; `corpus_migrations` lists 0078 to 0081
`applied`). Script `0083_segment_speakers_by_stored_label/measure_0083.py` (counts and md5 digests
only, never transcript text), then `receipts_per_item.sql` read-only on the reapplied clone. The
gate report is `0083.gate.json` (kept with the run in `~/.cache/ptg/m/0083/`, not committed).

| Number | Predicted (§4) | Measured |
| --- | --- | --- |
| gate class | full | `computed_class: full` ("4866 row(s) of segments written", "240 row(s) of search_chunks written", "8 row(s) of content_items written", "no row scoreboard registered: gated on the plan only") |
| the gate left the state unchanged | — | `True` (every digest equal) |
| entries refused | 0 | `refused: 0` |
| `segments` rows changed | 4,866 | 4,866; per entry after: 680, 418, 1,444, 276, 1,204, 330, 386, 128 named, 0 pending, 0 carrying another id |
| labelled segments with no `speaker_id`, corpus-wide | 1,527,977 → 1,523,111 | 1,527,977 → 1,523,111 |
| `search_chunks` rows rewritten | 240 = 52 + 16 + 45 + 10 + 58 + 18 + 19 + 22 | 240; per item 52, 16, 45, 10, 58, 18, 19, 22 |
| items stamped | 8 | 8 |
| documents written into | 16 | 16 (2 per item) |
| receipts | 5,114 = 4,866 + 240 + 8 | 5,114 = 4,866 + 240 + 8 |
| receipts per item | 733, 435, 1,490, 287, 1,263, 349, 406, 151 | 733, 435, 1,490, 287, 1,263, 349, 406, 151 |
| rows of other items changed | 0 | 0: `segments`, `search_chunks`, `content_items` and `evidence` digests over every other item equal before and after; `entities` (whole table) equal |
| verify after apply | passes | `ok: true`, "8 listed label(s) carry their entity on every segment, the span rule holds, 4866 segment, 240 chunk and 8 item receipt(s), 0 chunk(s) off their segments" |
| a second apply | refused by rule 4, 0 receipts | refused, 0 receipts, but by the framework first: "0083_segment_speakers_by_stored_label is applied already". Rule 4 is not reached on a second apply. It is tested on its own by `nothing_pending` (the listed segments given the id by hand before apply) |
| undo | every row restored | 5,114 receipts, 5,114 restored, 0 kept; every digest equal to the before-state |
| apply after undo | the first apply's after-state | equal on every digest (the `content_items` stamps aside, which carry `now()`); 5,114 receipts again, verify passes |

The one difference from §4 is the second apply's refusal message: §4 named rule 4, the run shows
the framework's "applied already" first. The outcome predicted (refused, nothing written) holds.

**The spot checks of §4, on the same clone** (after the step-8 reviewer's conditions; measured
2026-12-19T07:53Z and 07:55Z; `measure2_0083.py` loads Common's extensions through 0081's `shim.py`, as 0081 did;
`measure3_0083.py` needs none; output in `~/.cache/ptg/m/0083/run2.log`, `run3.log` and their JSON,
not committed). Each control breaks one thing in the rows with 0083 undone, applies, and puts the
thing back; "nothing written" is a digest of the eight items' segments and chunks, every entity and
the receipt count, equal before and after the refused apply.

| Check | Result |
| --- | --- |
| (a) `item_segments` of the eight items, raw and adfree, before against after | 13,954 rows, the same keys; `speaker` changed on 4,866 (2,433 raw, 2,433 adfree), every one from NULL to one of the eight listed entities; every other column of every row equal (0 changed). After undo and a reapply, the reads equal the first apply's. |
| (b) another evidence speaker of 1961 (entity 47420) given the listed label "João Jaroszynski Silva" as its stored label | refused: "another entity speaks in the item's evidence with the label: [47420]"; nothing written; restored |
| (c) the list with an entry removed / an entry added | refused: "the entries are not the shipped list (7 in the file, 8 expected) ..." / "(9 in the file, 8 expected) ..."; nothing written |
| (d) apply, undo, apply | §7's table above: undo equal to before on every digest; the reapply equal to the first apply |
| (e) `chunks_by_document.sql` after the apply | `…\|0` on all eight documents (3057, 3138, 5883, 8340, 10539, 10743, 10827, 11052) |
| (f) the full `check-corpus` set before (0083 undone) and after | every check equal; the one failing check, `news_publisher_ids`, is 2,703 on both sides (not 0083's tables); after the reapply equal again |
| (g) a twin's group member that speaks in 2780's evidence repointed to itself | refused: "twin rule: 1 evidence speaker(s) resolve to person:yushan" and "another entity speaks in the item's evidence with the label: [66901]"; nothing written; restored |
| (g) the 1961 entity made an `org` / made not its own canonical | refused: "is not a person (org)" / "is not its own canonical"; nothing written; restored |
| (g) a listed segment of 3684 given a `voice_type` | refused: "1 segment(s) with the label have a voice_type"; nothing written; restored |
| (g) a stored label changed (1961's entity, " (control)" appended) | refused: "stored label ... is not the listed label"; nothing written; restored |
| (g) a span moved onto another label's segment; a twin label no evidence speaker holds | not run on the clone; the test file covers both (`span_moved`, `twin_label_unheld`) |

A first run of the twin control repointed a group member that does not speak in that item (the
lowest id of the cluster). 0083 then applied, as it should: that member touches no entry. The
control was rebuilt to take a member from the item's own evidence and run again; the run above is
the second. The apply the first run made was undone by the second run's first step.

**Per-voice excerpts** (`measure2_0083.json`, the first three listed segments of each item's adfree
document; seq, label, speaker, shown label; no text): before, all 24 have no speaker and no
`voice_type`; after, each has its entity: "swyx" → `person:unresolved-swyx-01a1c6f7-…` shown
"Swyx"; "João Jaroszynski Silva" → shown the same; "Yushan" → `person:yushan` shown "Yu Shan";
"Amanda Aronczyk" → `person:amanda-aronchik` shown "Amanda Aronczyk"; "Jeff Guo" → the same;
"Tatiana Teixeira" → `person:tatiana-teixeira` shown "Tatiana"; "David Tizzard" → the same; "Dr Carla
Mitchell" → `person:carla-mitchell` shown "Dr. Carla Mitchell". §3 names where those shown labels
reach a listener.

**Tests:** 32 passed after the step-8 test gaps were closed (the twin `others` rule, verify's four
receipt guards, rule 2 and rule 3b each named), each new guard shown failing with the guard
disabled.

MISSED: `make ci-fast`. The operator's rule for this machine (X3) is changed-file and named-file
gates only, never `make ci-fast`; `gates_changed.sh` ran instead (`GATES: PASS` at e85ae610) and CI
runs the suite on push.

MISSED: the full `upgrade verify` over every applied migration (`verify_all`). 0078 to 0083 are not
registered (batch 3 registers at the lock), so the registry's verify does not reach them; 0083's own
verify ran after every apply.

**Builder's verdict: GO.** The deciding numbers: 4,866 segments and 240 chunks change, every
§4 integer as predicted; `item_segments` changes `speaker` only, on exactly those segments;
`check-corpus` equal before and after; every control refuses with nothing written; undo restores.

Not measured here: the apply's time on prod (here 29 s for apply plus verify on this machine, between the script's 30 s and 59 s stamps); a
re-import of a listed item after Common's #175 (§10); the read paths that serve
`segments.speaker_id` (§3's surfaces) on the clone.

## 8. Verdict

A fresh sonnet reviewer, read-only, on commit e85ae610 (2026-12-19). Verdict, quoted: **"GO WITH
CONDITIONS. The code and the measured numbers hold. The conditions are missing step-7 artefacts
and stale record text, not defects in the migration."** It re-ran six numbers itself (the NULL
count on both databases, receipts per item, receipts by table for both runs, its own chunk-drift
query: 0, the 3513 and 2780 named counts, `embeddings` 769,483 on both), ran the test file (26
passed), and checked all eight entries on c_rc_walk by the rows (spans, 0 on another label, 0
refusing).

Its conditions and what was done:

1. Medium, step-7 artefacts missing (builder's verdict, `verify_all`, per-voice excerpts,
   `check-corpus` before and after, the `item_segments` diff, the ci-fast log). Done in §7: the
   spot checks (a) to (g), the excerpts, the builder's verdict; `verify_all` and ci-fast written
   `MISSED:` with the reason.
2. Medium, a listener-visible change not named: the canonical's shown label differs from the
   segment label on four entries. Named in §3 ("The name a listener can see change"): the
   transcript keeps showing `speaker_label`; a search hit's speakers get the shown label.
   Whether that is accepted is the operator's call at §9.
3. Low, stale lines 21-22 and the rule-4 sentence in §7: corrected.
4. Low, test gaps (the twin `others` branch, verify's receipt guards, `no_evidence` naming two
   rules): closed, 32 passed, each new guard shown failing with it disabled.

The fixes after the verdict were not re-reviewed.

**The verdict line** (added 2026-12-20 for the outcome builder, which reads the last `Verdict:`
line; it restates the step-8 reviewer's GO WITH CONDITIONS above, it is not a new read):

Verdict: GO WITH CONDITIONS

- **C1** Step-7 artefacts (met in §7: spot checks (a) to (g), excerpts, the builder's verdict;
  `verify_all` and ci-fast written `MISSED:` with the reason).
- **C2** The listener-visible label change named (met in §3); whether it is accepted is the
  operator's call at §9.
- **C3** Stale lines 21-22 and §7's rule-4 sentence corrected (met).
- **C4** Test gaps closed (met: 32 passed, each new guard shown failing with it disabled).

**Outcome (2026-12-20, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0082 applied), through Common's gate wrapper (`rehearsal/batch-3-common` 1e88f985,
clean) from the lock at c2fd7c0d1 (clean tree, the stamped `code.sha`), 00:18:45Z, rolled back:
class `full`, `rows_changed` 5,114, `plan_sha256` `c56604ad…` and verify, every key equal to the
rhx gate after 0082 (§7; never committed until now) but the code, digest, time, clone and
snapshot; `code_digest` `ac154a04…`. The gate report is committed beside this record.
`upgrade/outcomes/0083_segment_speakers_by_stored_label.json`, outcome
80c15eabeeb5721e2e8778e0c512274f194f83d8f6310ae3c56adeea8e63aa41.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at f2b9033e3, Common at ae99a0005 (clean trees), 2026-12-20T16:26:49Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 5114, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0083_segment_speakers_by_stored_label.json`, outcome c1c55593d685422dd11f22b12a84f10402755963faab75ecc7ca7aad04608962. It replaces outcome 80c15eab.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at db772fe38, Common at 5f85c1a52 (clean trees), 2026-12-21T10:28:22Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 5114, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0083_segment_speakers_by_stored_label.json`, outcome bb74019dcd1769741267256f22b1ed8407c4820f63cfbc9e445d2b6af012d3d8. It replaces outcome c1c55593.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at f41cd4a52, Common at b0137f77a (clean trees), 2026-12-21T16:08:27Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 5114, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0083_segment_speakers_by_stored_label.json`, outcome c71be94c11f816de10abef479df37528fd945ce74258039f20eabe06316885bc. It replaces outcome bb74019d.

## 9. Operator review

Pending.

## 10. Before apply / deploy

Pending. Known so far:

- The order: Common's fix (#175, `fix/gi-segments-named-by-stored-label`) ships before or with
  0083. The writer clears every `speaker_id` of an item before it names them, so a re-import of a
  listed item keeps what 0083 set only if the writer reproduces it. #175's rules (stored label;
  case and punctuation; the id's slug, which names 1046's `Tatiana Teixeira` for
  `person:tatiana-teixeira`; one canonical for two ids) reproduce all 8 entries by reading: the
  slug rule alone was measured to gain exactly 1046's 1,444 segments and lose none
  (`noid_slug.py`, 3,610 GI files). Not run: the writer on these 8 items. The twins are reproduced
  only while their ids share a canonical at write time.
- Prod's restore, before the apply: prod's candidate set is measured, not assumed to be these eight.
  The three `noid_*.py` scripts import Common's GI reader, so ADR-170 keeps them out of this
  repository: they are in `~/.cache/ptg/m/0083/common-scripts/` on the X3, and their output is
  quoted in this record. Run `noid_corpus.py` (stored-label gains), `noid_norm.py`, `unnamed_by_stored_label.sql` (A and B:
  B is the count of GIs renamed while their segments were not re-cut, by proxy: an evidence speaker
  with no segment by id or label in an item with a name-like label no evidence speaker holds) and
  `twin_speakers.sql`, then `spans_inside_label.sql` over the entries found. A candidate outside
  the eight is brought to database before the list changes; one of the eight that does not hold
  there drops out.
- The snapshot: the integers above are c_rc_walk's (rehearsal-final plus 0055 to 0081, the last
  applied 2026-12-18 19:15). 0083 runs after 0081 in batch 3; 0072 also writes
  `segments.speaker_id` and chunk speakers (`m0072_published_names_completed.py:845-864`), so
  0083's prediction holds only for a state after 0072.
- The run's derived surface: `search_chunks.speakers` of the eight items (in the migration's
  transaction); nothing after the commit.
- Prod's list re-check: prod's GI names may differ from the copy's. On the dump the apply runs on,
  before the apply, re-run §2's SELECTs for all eight entries and `noid_corpus.py` (stored-label
  gains) and `twin_speakers.sql`; the list holds only if they give exactly these eight (item, label,
  entity) rows.
- Two queries for prod's restore, both read-only, beside this record:
  - `unnamed_by_stored_label.sql`: (A) an evidence speaker whose stored label is a segment label
    in the item while every such segment is NULL; (B) an evidence speaker with no segment by id or
    label, in an item with a name-like label no evidence speaker holds (a GI renamed while its
    segments were not re-cut, or a spelling no rule matches). On c_rc_walk: A = 5 items (1019,
    1961, and the twins 2780, 3581, 3609), B = 3 (1046, 3513, 3684).
  - `twin_speakers.sql`: items whose evidence names two person entities under one normalised
    stored label. On c_rc_walk: 3 (2780, 3581, 3609), each pair already one canonical.
- The writer rule for new episodes, measured (`noid_norm.py`, all 3,610 served GI files): a match
  normalised for case and punctuation, on top of the stored-label fix, gains 2 pairs, 1,480
  segments (3513 `Dr Carla Mitchell`, 3684 `swyx`), loses none, changes no speaker, and makes no
  name ambiguous. 1046 (`Tatiana Teixeira` for "Tatiana") is not reached: that needs a prefix
  extension, which database excluded.

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 11:34:41Z to 11:35:10Z, release b87eef2, migration run 62 ok, verify ok, 5114 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 09:54:40Z
Outcome sha256: c71be94c11f816de10abef479df37528fd945ce74258039f20eabe06316885bc
Module sha256: 2db64465c57d85d284aaa6bd085554aabcfc8872a5533cb666c7462fff43ea4b

## 11. After apply / deploy

Pending.

On prod on 2026-12-22: the apply run ok and its verify_rows ok (migration_runs.result.verify), and the shipped outcome sha256 equals the one the run was stamped with.

The lock's after-measures on prod, 2026-12-22 (the run sheet; prod's values, relayed by the database
session):

- **Identity step (run sheet 3.12c), 13:47:47Z to 14:08:52Z:** build 16 published, 119,949
  clusters, 132 canonicals moved, twin repairs 0, `write_plan` 115.5 s, total 1,257.5 s;
  projections build 33. The dry build had counted 110 moves; the other 22 are members created
  after build 8, and each one's live canonical equals the dry build's target.
- **Section 4 step 1, the incremental index, 14:51:19Z to 16:38:16Z:** exit 0, peak memory 2.73
  GiB of 6 GiB. An earlier start at 14:20:51Z exited 2 on a command-line flag and wrote nothing.
  `check-corpus` PASS 37 of 37, `natural_id_refs` PASS.
- **Section 4 step 2:** the feeds spec 33ea4273; `enrich` 16:41:09Z to 16:53:01Z, status ok,
  566.6 s (`insight_density` and `insight_sentiment` 662 of 662, `guest_coappearance` and
  `grounding_rate` 1 of 1); projections build 34; `corpus_revision` 2874; `config_hosts_feeds` 1.
  A dry identity build after it: 0 moves, rolled back. The identity step after it: inputs
  unchanged, build 16 stays, twin repairs 0.
- **Run sheet 3.13 spot checks:** pass on build 16. Two wrong merges are known (squire with
  square; one canonical of kominers) and are batch 4's item 68.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

## 12. Retrospective

Pending.

## Not covered

- Prod is not measured: every integer is c_rc_walk (the rehearsal-final import plus the rows migrations to 0081)'s; it is not a restore of prod. The list comes from
  the copy's served GI files; a prod item that was not in the copy, or whose GI file changed since,
  is not in it.
- The measure replays Common's grouping offline (`noid_corpus.py`); it is not a run of the writer on
  a clone.
- The 2780 ambiguity (two speaker ids named "Yushan" in the GI) is the measure's finding, quoted
  from the coordinator's spec; this record read 2780's rows (the three evidence speakers above)
  but not its GI file.
- The sidecars' key lists were read for item 1019's `turns`, `context`, `speaker_diagnostics` and
  `asr`; for item 1961 only the text match for the two person ids and `"speaker_id"` was run.
- LanceDB's rows were not read; that a transcript hit's speakers come from `search_chunks` rows
  rests on `corpus_search.py:579` and `cli_handlers.py:328`.
- `batch-3/public`'s `m0076_turns_from_rows` does not exist in this tree (`upgrade/migrations/`
  has no such file); no sidecar derived from segments by another migration was found.

**Audit C9 (2026-12-24, the operator's go: "clean text, keep keys").** Real feed, episode and media addresses and the real host in corpus paths (`rss_<host>_<hash>`) were replaced in the files below (`https://<host with feedhost>/<12 hex of the address's sha256>`, and `rss_<host with feedhost>_<hash>`), the same replacements in each outcome and gate report, so they stay equal. This record's sha256 lines name the cleaned files. What was measured or applied ran on the bytes before the cleanup:

- `src/podcast_scraper/upgrade/outcomes/0083_segment_speakers_by_stored_label.json`: sha256 `95d9c02d1ec95156bb10624a638d7cdfd0efc2e4c45a403909ab09d43130d1cf`.
