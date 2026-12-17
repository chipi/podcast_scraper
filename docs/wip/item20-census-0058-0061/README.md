# Item 20 census: withdrawn 0058 and 0061 on rows

Database's request, 2026-12-17: does the problem each withdrawn change would have fixed still exist
on rows, and does the lock chain fix it? Read-only; nothing was built. Database rules afterwards:
rebuild under the method, or not needed.

## The two databases

- **The dump side: `m0068_measure`** (127.0.0.1:32784), prod's 2026-12-11 dump. It is not
  untouched: 0068 was applied on it and undone on 2026-12-11 (`corpus_migrations` row 10, status
  `undone`, 674,461 receipts over 14 runs). Its 0055, 0063 and 0066 rows are prod's own history
  of 2026-12-08. No copy of the dump file is on this machine, so no cleaner copy could be made.
  0068 writes summaries; nothing below reads them.
- **The chain side: `c_mv_b`**, the same dump with 0068 and 0070 to 0077 applied (0074 included).
  `c_mv_81` (through 0081) was dropped on 2026-12-16, so 0078 to 0081 are not in this side.

## 0058: a quote's speaker against the voice at its start

Rule (0058 record §1, Common `gi/pipeline.py` `_resolve_quote_speaker`): a quote's speaker is the
voice at its start. A typed voice (`unknown`, `unidentified`, `commercial`, `cameo`; `unknown` is
typed at `pipeline.py:906-922`) gets no person; a person voice gets that person. On rows the quote
is `corpus.evidence`, its start segment `segments(item_id, document_id, seq = start_seq)`.

`census_0058.sql` → `census_0058.out`; every quote with evidence is on a served item, so the served
and all counts are equal.

| Class | Dump: quotes / items | Chain: quotes / items |
| --- | --- | --- |
| a. a person credited on a typed voice | 34 / 4 | 33 / 3 |
| b. another person than the voice's | 2 / 2 | 0 / 0 |
| c. a person voice left uncredited | 0 / 0 | 0 / 0 |
| u. the voice's label resolves to no person (not judged) | 2,493 / 74 | 2,073 / 47 |

- **The chain fixes 3 of the 36:** 0074 rewrote those three items' quotes (`census_0058_fixed_by.sql`:
  3, 8 and 3 evidence receipts, `1_2766053`, `4388d737…`, `4791b7dd…`).
- **The 33 left** are three Machine Learning Street Talk episodes (`78ae3b32…` 12, `8e9fff8c…` 9,
  `bd9c4159…` 12), each crediting an episode-scoped placeholder,
  `person:unresolved-machine-learning-street-<item>`, labelled "Unidentified speaker", on a voice
  typed `unknown` (`census_0058_items.out`). These are 0058 record §1's "33 Machine Learning Street
  Talk quotes". Today's writer would credit no person and type the voice `unknown`.
- What a listener sees for them now: the placeholder's label, "Unidentified speaker". The difference
  is a Person entity that today's writer would not create, and whatever reads quote speakers as
  people (attribution, rankings). Not traced here.

## 0061: derived outputs naming ids not served

Served: an item with `served = 1`; an entity a served item names (`item_entities`,
`insight_mentions`, `insight_attribution`, a quote's `speaker_id`); an insight or quote on a served
item. Published builds only. `census_0061.sql` → `census_0061.out`; the details in
`census_0061_detail.out` and `census_0061_canonical.out`.

| Output | Dump | Chain |
| --- | --- | --- |
| enrichment outputs, 10 enrichers (item and entity) | 5 rows, all `person_web` | the same 5 |
| `entity_pairs` (guest co-appearance, topic co-occurrence) | 0 of 14,791 | 0 of 14,791 |
| insight and topic clusters (`cluster_members`, `canonical_insight_members`) | 0 of 23,752 | 0 of 23,752 |
| `search_chunks`, `index_fingerprints` | 0 | 0 |
| `embeddings`, 9 kinds (storyline not checked) | 0 | 0 unserved; 363 quote embeddings name no quote |
| projections: `entity_item_counts`, `entity_weeks`, `entity_type_counts` | 1 entity (`entity_type_counts` absent) | the same 1, in all three |
| projections: `person_rankings`, `topic_speakers`, `topic_relations` | 0 | 0 |

- **The 5 `person_web` rows** are about `person:alexander-altmann`, `person:city-hall`,
  `person:fanny-braun`, `person:negin-farsad` and `person:owen-zidar`. Each is its own canonical
  with no item row at all, served or not. The chain does not change them. The run sheet leaves
  `person_web`'s rerun at the lock to the operator (0074 record §10).
- **The 1 projection entity is not a problem:** `person:anant-nageswaram` has no item row itself,
  but it is the canonical of one entity a served item names (an identity merge).
- **The 363 quote embeddings are the chain's own, and already planned for:** 0074 changed 363
  quotes' natural ids (`census_0061_detail.out`), and 0074's record §10 names them ("orphan quote
  embeddings: 363", `check-corpus natural_id_refs` fails until the sweep) and removes them by the
  index sweep at the lock. 0072's receipts also name 147 of the same quotes.
- 0061 §1's file-side figures (105 org_web, 23,393 topic pairs, 5,425 insight-cluster members) do
  not appear on rows: the importer dropped every row whose id had no row (0061 §1, "The rows
  already drop every such row").

## Not covered

- **The dump side is not pristine** (0068 applied and undone on it); I did not check that every
  receipt's undo restored its row.
- **The chain side stops at 0077.** 0078 to 0081 (0080 writes host names on items' nodes, 58
  items) and 0069's identity build are not in it.
- **0058 on rows has no `speaker_name` column**: the file-era half of 0058 (a quote
  `speaker_name` beside a `speaker_id`, `SPOKEN_BY` edges, orphan Persons) has no row to check.
  Whether the 33 placeholder persons reach `insight_attribution`, rankings or people pages was not
  traced.
- **Class u is not judged:** 2,073 quotes start on a voice whose label resolves to no person. That
  is an unresolved name, not 0058's rule; segments' `speaker_id` comes from the quotes' own
  speakers (Common `gi/db_write.py:35`), so the comparison is partly circular for class c.
- **0061: only the ids in each row's own columns were checked.** Ids inside an output's JSON
  (`enrichment_outputs.output`, `entity_pairs.detail`, `clusters.detail`, `person_rankings.top_topic_ids`)
  were not read. Storyline embeddings and fingerprints were not checked. Values were not compared,
  only whether the named ids are served.
- `entity_type_counts` does not exist on the dump (0070 creates it): its statement errors there,
  last in the file, and `census_0061.out` keeps that error.
- The census ran with `max_parallel_workers_per_gather=0`: the test server's shared memory was too
  small for a parallel hash ("could not resize shared memory segment … No space left on device").
