---
id: 0084_cleaned_documents_deleted
class: full
status: landed
issue: none (database's ruling (2), 2026-12-19; the "Not covered" of 0072)
touches:
  - src/podcast_scraper/upgrade/migrations/m0084_cleaned_documents_deleted.py
  - src/podcast_scraper/upgrade/lists/0084_cleaned_documents_deleted.json
  - src/podcast_scraper/db/corpus_writer.py
  - src/podcast_scraper/db/importers/corpus_documents.py
  - src/podcast_scraper/db/importers/corpus_items.py
---

# 0084: the cleaned transcript of 36 items that still names an old speaker label is deleted

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change deletes `documents` and `segments` rows, two of the method's content
tables (§4, "The change gate"), of 36 served items. What a listener or reader is shown changes in
one place only: a request for `<stem>.cleaned.txt` or `<stem>.cleaned.segments.json` of those
items stops answering (§3). The gate report decides the class at step 7.

Steps 1 to 4 are filled (builder, 2026-12-19), in three revisions (§4). The migration, its list
file, `corpus_0038_documents_retired` and the tests are on the branch (commits `63f893544`,
`44d92bb4d`, `35ec5740f` and the one that carries this line); steps 7 to 8 for revision 3 have
not run. Step 5's acceptance is database's to write; this record does not.

## 1. Intake

- The defect. 0072 renamed 52 voices in 46 episodes and rewrote the cleaned transcript's
  `<label>:` turn prefixes only where it could tell which voice a prefix belongs to. Where the
  cleaned turns do not align with the raw ones and another voice keeps the label, it left them:
  690 prefixes in 36 items (`0072_published_names_completed.md` §4 table, "cleaned turn prefixes
  left naming an old label"; per item in `0072_published_names_completed/cleaned_left.tsv`; and
  its "Not covered", first bullet). Some are the kept voice's own lines (right), the rest the
  listed voice's (wrong); "stored evidence cannot tell which".
- Database's ruling (2), 2026-12-19: delete, as a rows change, the current `cleaned` transcript
  document of each of those 36 items, with its segments, each delete receipted so undo restores
  them. Not a rewrite, not a relabel, not a rederive (the prod-corpus rule: stored evidence, no
  DGX).
- The pipeline's own answer to a cleaned file whose labels do not map is to delete it. Found:
  - `workflow/episode_processor.py:3356` `_relabel_cleaned_transcript` (#2075, commit
    `11213135c`): rewrites `<stem>.cleaned.txt` only when every label maps to one new label, "or
    REMOVED: a derivative with wrong names is worse than none; the server falls back to the raw
    transcript and the next summary run rewrites it" (docstring :3359-3372); the delete is
    `cleaned.unlink()` at :3410. `git grep` over `src`, `tests` and `scripts` on this branch finds
    no caller of the function: the rule is written, not wired here.
  - `workflow/episode_processor.py:4066` `_remove_stale_derivatives` (called at :4430,
    `repunctuate_only`) deletes `.cleaned.txt` unconditionally ("rewritten by the next summary");
    `docs/guides/CORPUS_REPROCESSING.md:162` says the same.
  - The other answer, Common's `m0023_transcript_speaker_prefixes_resynced.py` `_cleaned`
    (`wt-common-b3` at `84647620`): an unambiguous map rewrites the prefixes, an ambiguous one is
    counted `cleaned_ambiguous` and the file is left untouched. So the repositories hold two
    answers to an ambiguous cleaned file (delete, leave); the ruling takes the first.
- Tracker (step 1's "every open issue on the topic"; the first draft of this record did not read
  it). `chipi/podcast_scraper#2294`, "Transcript text still names 3 removed speakers on 17
  episodes (shared-voice / quote-span cases m0023 refused)", OPEN, read 2026-12-19 with
  `gh issue view 2294 --repo chipi/podcast_scraper --json title,body,state,comments` (the plain
  `--comments` form printed nothing here; the JSON has 0 comments). It is a prod, files-era
  measure (2026-10-07, sha-d6b7c02, corpus 2.7.17) of 17 served episodes whose `.txt`,
  `.adfree.txt` or `.cleaned.txt` prefixes still name one of three removed names: "Machine
  Learning Street" (5 episodes), "Norman Conquest" (6), "Andreessen Horowitz" (6). Its case A is
  the cleaned-only case: "one name on two voices, `.cleaned.txt` only (7 eps)", where the cleaned
  file has no voice ids so which host a line belongs to is unknowable. Its proposed fix (not
  applied, "operator wants to think it over") is a neutral label `SPEAKER` for a name that sat on
  two or more voices. So the options on an ambiguous cleaned file are three: **delete** (the
  pipeline's `_relabel_cleaned_transcript`; the operator's ruling (2) for 0084), **leave** (Common's
  `m0023`), and **relabel neutrally** (#2294's proposal). The operator ruled delete for these 36;
  the neutral label is recorded here as the answer not taken, and it is #2294's, not 0084's.
  - Overlap with the 36: none found. The issue body lists no episode ids (it says the evidence is
    "per episode" but holds none), so which 17 it means cannot be read from it. On c_rc_walk's rows
    the three names as a line-start prefix exist in 1 item only, in its cleaned document, 1
    segment (`9bf253f6-43cd-11f1-8dd5-7794b75c8042`; 0 in any raw or adfree document); it is not
    one of the 36 (`issue_2294_names.sql`: `cleaned|1|1|0`, the last column the count among the
    36). None of the three names is an old label in 0072's list (`jq` over its 610 voices: 0).
    So 0 of the 36 are #2294 episodes by name; the other 16 of its 17 are not visible in the rows
    as prefixes at all, which is not the same as being fixed (those rows may differ from prod's).
    0084 does not close #2294, and I did not comment on or edit it.
- The line-by-line check of the list (`~/.cache/ptg/fix/0084/`, scripts `a_list.py` to `h_sub.py`):
  the list is exactly the tsv's 36 items, one current cleaned document each. `38c1d164-cc01-11f1-b260-1f602f3533d5`
  and `substack:post:174609513` are not in it because every old-label prefix there names a kept
  voice still named that way; `1294ea90-59b0-4b49-b54d-e93d748b53c5` and
  `7cada47a-7f40-497a-ae75-5ffcac63a634` are in it with 10 and 9 prefixes now because 0080 rewrote
  35 and 13 after 0072. Re-run for this record: `g_all.py` on c_rc_walk with 0072's list file and
  the tsv prints `sums: rule-at-start 690 tsv 690 census-now 656`, `items: rule-at-start 36 tsv 36
  census-now 38`, and `items with tsv>0 equal rule-at-start: True`. The two extra items with a
  census hit (13 and 1 prefixes) have `predictor-rule-at-start=0`. I did not re-read those two
  items' prefixes line by line; the "kept voice" reading is the check's conclusion.
- The reading list: `docs/guides/CORPUS_CHANGE_METHOD.md` §4 to §6; the model record
  `0083_segment_speakers_by_stored_label.md` (§1 to §4: its shape); `upgrade/rows.py` (`Rows.delete`
  :603, `_refuse_dependents` :615, `undo_migration` :1286, `_restore` :1252);
  `upgrade/migrations/m0081_bridge_ids_on_their_rows.py` (a shipped list, `EXPECTED`, the stamp);
  `m0072_published_names_completed.py:546-547` (it already refuses evidence or a chunk on a cleaned
  document).
- Not an open GitHub issue; none is opened.

## 2. Outcome and baseline

The change's own outcome: the 36 items have no `cleaned` transcript document, and nothing else
moved. Baseline: c_rc_walk (the rehearsal-final import plus the rows migrations to 0081; migration
ledger max id 27 = `0081_bridge_ids_on_their_rows`, applied), read-only,
`psql postgresql://podcast:podcast@127.0.0.1:32784/c_rc_walk -c "SET default_transaction_read_only = on" -f FILE`,
2026-12-19. Each SQL file is in `0084_cleaned_documents_deleted/`; the 36 natural ids are the first
column of `0072_published_names_completed/cleaned_left.tsv`.

A document is current when no row supersedes it: `graph.not_superseded` (`db/graph.py:343-346`:
`NOT EXISTS` a document of the same item whose `supersedes_id` is this `document_id`), which
`served_document` uses (`corpus_documents.py:205-223`); `intents.served_variants_of` holds the same
predicate inline (`intents.py:1743-1745`). (An earlier draft cited `corpus_writer.py:246`: that is
the withdrawal check, not this predicate.)

### The 36 items and their cleaned documents (`cleaned_per_item.sql`)

All 36 items exist, all have `served = 1`, each has exactly one cleaned transcript document, and
none is superseded. 4 of the 36 documents are at version 2, `change_kind` `corrected` (the others:
version 1, `created`): `1294ea90` and `7cada47a` by 0080, `aebd96be` and the SoundCloud track by
0072 (`prior_receipts_on_cleaned.sql`). Prefix counts: `cleaned_left.tsv` (at 0072's apply) and
the census on today's rows (`g_all.py`; equal to the tsv except where noted).

| `natural_id` | `item_id` | cleaned `document_id` | version | segments | prefixes (0072 tsv) | prefixes now |
| --- | --- | --- | --- | --- | --- | --- |
| `08d037ad-6238-44db-b44e-3e0667902a9b` | 969 | 2906 | 1 | 76 | 16 | 16 |
| `0abbdc7e-4cb3-11f1-bb0f-9b67bad2c789` | 181 | 542 | 1 | 116 | 9 | 9 |
| `1_2721875` | 2569 | 7706 | 1 | 71 | 19 | 19 |
| `1294ea90-59b0-4b49-b54d-e93d748b53c5` | 1640 | 4919 | 2 | 179 | 45 | 10 |
| `2db7a0b3-2dba-4ae5-b9a3-f7ca66dd90ff` | 2244 | 6731 | 1 | 79 | 19 | 19 |
| `3657644a-8430-4141-a2a8-fea14b7ea956` | 934 | 2801 | 1 | 107 | 14 | 14 |
| `3d7a255c-b75d-11f1-82d0-eb0132a6fe0b` | 782 | 2345 | 1 | 180 | 25 | 25 |
| `3e537123-f463-4ed2-bbea-daf5665ea07f` | 2328 | 6983 | 1 | 131 | 30 | 30 |
| `4f95e928-160b-11f0-aa3f-274526c9c1b6` | 222 | 665 | 1 | 98 | 16 | 16 |
| `5e9b28ec-515c-11f1-9c25-0f0b6a95800b` | 2011 | 6032 | 1 | 128 | 20 | 20 |
| `6c7b60ec-d660-4c3f-8ad5-d5dd5619e159` | 1653 | 4958 | 1 | 139 | 19 | 19 |
| `6e09d5ae-4028-499d-9606-734aadb982d4` | 2152 | 6455 | 1 | 3 | 1 | 1 |
| `6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b` | 167 | 500 | 1 | 63 | 11 | 11 |
| `7cada47a-7f40-497a-ae75-5ffcac63a634` | 966 | 2897 | 2 | 89 | 22 | 9 |
| `7ce140c9-7e6e-4311-93e3-0ada83baecc2` | 1668 | 5003 | 1 | 167 | 29 | 29 |
| `8476d0dc-a726-11f1-86e6-bbc25e1787ef` | 234 | 701 | 1 | 91 | 10 | 10 |
| `893b7961-1ef9-48a1-9f99-060cfcf41a04` | 967 | 2900 | 1 | 66 | 16 | 16 |
| `8b2dad70-e056-4c97-8148-bd268403a413` | 74 | 221 | 1 | 29 | 2 | 2 |
| `994123ec-c395-11f1-b01e-fff03490a570` | 204 | 611 | 1 | 147 | 30 | 30 |
| `a17b5dc0-ec22-11f0-b110-bf9afc804d86` | 194 | 581 | 1 | 34 | 18 | 18 |
| `aebd96be-c44a-11f1-80a0-ef65a15b8484` | 708 | 2123 | 2 | 183 | 32 | 32 |
| `b7fc46a8-85fc-11f1-93fb-87bf05fbd91c` | 714 | 2141 | 1 | 131 | 28 | 28 |
| `c89d8533-9397-49b1-9849-0bc560b5a443` | 2355 | 7064 | 1 | 69 | 20 | 20 |
| `e43e3788-5d55-4e10-94a9-e5df4c166a68` | 2120 | 6359 | 1 | 112 | 4 | 4 |
| `e5b7caa6-7e5e-44a1-a1a6-ff97ff75bd4f` | 1908 | 5723 | 1 | 26 | 4 | 4 |
| `e621b736-97e3-11f1-8a28-2368c4b59a1d` | 761 | 2282 | 1 | 107 | 5 | 5 |
| `e74f9244-8901-47fb-a189-dcaeb92c0547` | 960 | 2879 | 1 | 90 | 18 | 18 |
| `e8457907-7885-4f02-bcb4-f2a213d743cf` | 2384 | 7151 | 1 | 116 | 39 | 39 |
| `e8c277d7-54d2-4aba-9ac6-e923037c4b61` | 1902 | 5705 | 1 | 107 | 8 | 8 |
| `substack:post:167052986` | 2692 | 8075 | 1 | 133 | 2 | 2 |
| `substack:post:212802973` | 3750 | 11249 | 1 | 161 | 20 | 20 |
| `tag:soundcloud,2010:tracks/2178767775` | 1576 | 4727 | 2 | 89 | 24 | 24 |
| `urn:bbc:podcast:m002qth3` | 2987 | 8960 | 1 | 95 | 25 | 25 |
| `urn:bbc:podcast:m002v19c` | 2976 | 8927 | 1 | 147 | 38 | 38 |
| `urn:bbc:podcast:m002wkhq` | 2974 | 8921 | 1 | 73 | 21 | 21 |
| `urn:bbc:podcast:m002xgz1` | 2993 | 8978 | 1 | 99 | 31 | 31 |
| Total | 36 items | 36 documents | 4 at v2 | 3,731 | 690 | 642 |

The totals: 36 documents and 3,731 segments (`cleaned_per_item.sql`, `keyed_rows.sql`); 690 at
0072's apply (tsv); 642 now (656 over the 38 items of the census, minus 14 on the two items not
listed). The prefix counts are context: the delete does not read them.

The listed document's body sha256 (`documents.body_sha256`) is the key the list will carry with
the item's natural id (a document has no natural id of its own). All 36 stored shas equal the
sha256 of the document's segments joined in `seq` order, recomputed in SQL
(`sha_matches_segments.sql`: `36|36|0`). The 36 values are the column `body_sha256` of
`cleaned_per_item.sql`'s output; they are written into the list file at step 6, not here.

### Other document rows of these items (`other_documents.sql`)

- Each of the 36 items has 3 transcript documents (`transcript|raw|36`, `|adfree|36`,
  `|cleaned|36`) and no article document (the query lists no `article` row); versions: raw 1 to 3,
  adfree 1 to 3, cleaned 1 to 2.
- No document of these items has `supersedes_id` set, and none is superseded. Corpus-wide
  `supersedes_id` is set on 0 of 11,532 transcript and 5,533 article rows (`0|0`; the query's
  second output). A version change on rows replaces in place (`corpus_writer.py:871-886`,
  `keeps_versions`), so no older version of a cleaned document exists as a row. Answer to the
  question "older versions the current one supersedes: kept, deleted, or must go too": there are
  none; nothing else has to go.

### Rows keyed to a listed cleaned document (`keyed_rows.sql`)

Every foreign key to `corpus.documents` in the live schema (`pg_constraint`, `confrelid =
corpus.documents`): `segments` (partitioned, `segments_p00` to `p15`), `evidence`, `insights`,
`podcast_ad_maps`, `podcast_word_timings`, `search_chunks` (all `ON DELETE CASCADE`) and
`documents.supersedes_id` (`NO ACTION`). No foreign key points at `segments`; no trigger exists on
`documents` or `segments`. `db/schema.py` names the same: `:883`, `:926`, `:1153`, `:1199`,
`:1455` (`["documents.item_id", "documents.document_id"]`) and the self key `:651-659`.

| Table keyed to the 36 documents | Rows |
| --- | --- |
| `documents` | 36 |
| `segments` | 3,731 (0 with a `speaker_id`, 0 with a `speaker_label`, 0 with a `voice_id`) |
| `documents.supersedes_id` pointing at one | 0 |
| `evidence` | 0 |
| `insights` | 0 |
| `search_chunks` | 0 |
| `podcast_ad_maps` | 0 |
| `podcast_word_timings` | 0 |
| `embeddings` (kind `transcript`, joined by chunk natural id) | 0 |

`embeddings` has no foreign key: a transcript embedding's `object_id` is a chunk's `natural_id`.
Proven a second way, `chunks_and_embeddings_by_variant.sql`: the 36 items' chunks are 1,325 on
their adfree documents, 0 on raw and 0 on cleaned; the transcript embeddings whose object id names
one of the 36 items are 1,325, each with a chunk row, 0 on a cleaned document.
The other stored forms: no `item_sidecars` body of the 36 items (5 kinds, 36 each) names
`cleaned`, nor does any `content_items.type_attrs` or `source_attrs`
(`rows_naming_cleaned.sql`: 0 of 36 for each kind, 0 attrs). Of those items' evidence (3,356 rows)
and insights (1,790), every row sits on an adfree document.

### Corpus-wide context (`cleaned_corpus_wide.sql`, `kept_documents.sql`)

- Cleaned documents: 3,844 transcript (465,041 segments) and 2,501 article (75,413 segments, not
  touched). Every one of the 3,844 podcast items has a cleaned document.
- Rows keyed to any cleaned document corpus-wide: evidence 0, insights 0, search_chunks 0,
  podcast_ad_maps 0, podcast_word_timings 0.
- The 36 items' other documents: adfree 36 documents with 24,598 segments, raw 36 with 24,608
  (`kept_documents.sql`). Corpus-wide: adfree 3,844 / 2,767,851, raw 3,844 / 2,778,456.
- Corpus totals the change must leave: `content_items` 6,876, `search_chunks` 132,005, `evidence`
  333,882, `insights` 171,691, `embeddings` 769,483.
- 0072 and 0080 wrote these documents: receipts on the 36 cleaned documents are 0072 documents 2,
  segments 24; 0080 documents 2, segments 93 (`prior_receipts_on_cleaned.sql`). 0073 wrote none.
  Migrations that have written `documents` rows at all: 0072 (88 receipts), 0073 (12), 0080 (174):
  a document write is not new to the framework; a document **delete** is (see §3, undo).
- The 690 and 656. 690 is 0072's count at its apply, 36 items; 656 is today's census over the
  38 items of `g_all.py` (36 listed with 642, plus 14 on `38c1d164` and `substack:post:174609513`).

## 3. Diagnosis by loss

One cause, the one 0072 named: the cleaned transcript carries its speaker names only as text, in
turn prefixes (`segments.speaker_label`, `speaker_id` and `voice_id` are NULL on all 3,731 of these
segments), so a rename cannot reach it by id; 0072 and 0080 rewrote what stored evidence decided,
and 642 prefixes remain, some right and some wrong, that evidence cannot tell apart. The loss is a document that, where read, can
name the wrong person. Ranked by outcome lost (prefixes now): `e8457907` 39, `urn:bbc:podcast:m002v19c`
38, `urn:bbc:podcast:m002xgz1` 31, `3e537123` 30, `994123ec` 30; the whole list in §2's table.
Script: `~/.cache/ptg/fix/0084/g_all.py` (counts and ids only), output quoted in §1.

### Who reads a cleaned document on rows, and what it serves after the delete

Found by `git grep -n cleaned` over `src/podcast_scraper/{db,server,search,enrichment,gi,kg}` and
`upgrade/*.py`, then `git grep` for every caller of `variant_for`, `served_variants_of`,
`served_variant`, `item_segments` and `raw_segments`, on this branch (`5df13690a`), and a grep of
the sibling checkouts.

| Surface | file:line | Reads a cleaned document? | After the delete |
| --- | --- | --- | --- |
| `GET /api/corpus/text-file` for `<stem>.cleaned.txt` | `server/routes/corpus_text_file.py:181-184` (rows branch), `server/rows_transcript_files.py:54-56` (`_candidates`: a `.cleaned` name means variant `cleaned` only), `:118-125`, `db/importers/corpus_documents.py:205` `served_document` | Yes: the only reader that names it | `served_document(..., "cleaned")` returns None, `rows_text_file` returns None, the route raises `HTTPException(404, "File not found.")`. **No fallback to the raw text on rows** (`_candidates` gives one variant for a `.cleaned` name; the `.cleaned.txt` to `.txt` fallback, `corpus_text_file.py:68-77` and `:137-147`, runs only in file mode, past the rows branch) |
| the same for `<stem>.cleaned.segments.json` | `rows_transcript_files.py:105-106`, `:117-119`, `db/transcript_segments.py:51-61` `raw_segments` | Yes | `raw_segments` returns None, 404 as above |
| which paths a rows client is handed | `rows_transcript_files.py:42-47` `derived_transcript_relpath`; `server/content_source.py:150-162`; `server/routes/corpus_library.py:737` | No | Hands out `<stem>.txt` only; a quote's `document_ref` is not rebuilt on rows (`db/artifacts_from_rows.py:41`), so no rows read tells a client a `.cleaned.txt` name. The workbench's `web/workbench/src/utils/transcriptViewerModel.ts:30` is a path helper (maps `.cleaned.txt` to `.cleaned.segments.json`) that is given a path, never one from rows; `TranscriptViewerDialog.vue:466` is a comment |
| `variant_for(purpose, ...)` | `db/importers/corpus_documents.py:120-150` | Never picks `cleaned` for `analysis` (:134-141: adfree, else en, else raw), `playback` (raw) or `reading` (en, raw, adfree) | Unchanged. Callers: `db/intents.py:1768` (`served_variant`), `:1810` (`item_segments`), `search/rows_source.py:141` (`_chunked_documents`), `server/app_episode_search.py:320` and `:347`, the Player's `server/episode_rows.py:84-86` |
| `item_segments(variant=...)` | `db/intents.py:1708` (`VARIANTS`), `:1771`, `:1789-1790`, `:1795-1803` | Only for an explicit `variant="cleaned"`; no caller in `src` passes it (`git grep "item_segments("`: `search/news_index.py:186`, `kind=ARTICLE`, and the definition) | An explicit `cleaned` read of these items returns `[]` (no document); no caller does it |
| `served_variants_of` | `db/intents.py:1726-1756` | Returns every served variant, so `cleaned` is a key for 3,844 items today | Absent for the 36; every consumer picks through `variant_for`, which ignores it |
| search index build | `search/rows_source.py:119-141`, `:128-142` `_chunked_documents`; `db/search_chunks_writer.py:84-100` | No: analysis is adfree (else en, raw). 0 chunks, 0 embeddings sit on a cleaned document | Nothing. The per-episode fingerprint hashes the analysis `(doc_id, text)` pairs (`rows_source.py:1-8`), which are unchanged, so no episode re-embeds; no full index rebuild |
| `check-corpus` (36 checks, `db/corpus_checks.py`) | `one_served_document` :82-95; `item_flags` :322 and `_item_flag_offenders` :687 (`has_transcript` = a transcript document exists: raw and adfree stay); `transcript_has_chunks` :366-374 (chunks of the adfree); `evidence_ms` :388 (evidence, 0 on cleaned); `segment_voice_ids` :594-612 (served transcripts' labelled segments: the 3,731 have no label) | Document tables only; none keys on a cleaned document | The failing set should equal the before set; **not run** (step 7). No check requires a cleaned document |
| enrichment, GI, KG, bridge, `turns`, `context`, `asr`, `speaker_diagnostics` | `grep cleaned` over `enrichment/`, `gi/`, `kg/` (`kg/as_v3.py:49` names the file suffix for the file-era variant), sidecar bodies (`rows_naming_cleaned.sql`) | No | Nothing |
| `m0072_published_names_completed.py:546-547` | | Refuses evidence or a chunk on a cleaned document | Consistent: there are none |
| Player (`wt-player-b3` at `f816c449`), Studio (`wt-studio-b3` at `07a3d14`), Common (`wt-common-b3` at `84647620`) | Player: `episode_rows.py:84-86` (`variant_for(READING)`), a test inserting an `article`/`cleaned` row (`tests/integration/server/test_app_board_article.py:214`); Studio: `web/src/utils/giV4.test.ts:36,93-94,152` (a fixture's `document_ref` and `variant: 'cleaned'`); Common: `gi_as_v4.py:61` (`_SPOKEN_VARIANTS` includes `cleaned`: a quote-origin rule), `m0023`/`m0024`/`m0057`/`m0062` (file-era text migrations) | None reads a podcast transcript's cleaned document from rows | Nothing |

### A re-import recreates the document: what files exist, and what that means at the lock

- Writers: `db/corpus_writer.py:836-911` `sync_documents` writes a document for each transcript
  file whose body differs from "its variant's served version" and, where there is no served
  version (`newest is None`), inserts version 1, `change_kind` `created` (:857-897). So a sync or
  import of one of these items whose `.cleaned.txt` is on disk recreates a cleaned document.
  Callers: the per-episode sync `sync_rows` (:1035, document write at :1163), the one-shot
  importer `db/importers/corpus_items.py:283,296`.
- Files. On `/work/closelistening/snapshots/rehearsal-final/corpus` (the import source of
  c_rc_walk; files from before 0072, 0073 and 0080), found by a fixed-string search of each
  natural id in `feeds/*/*/metadata/*.metadata.json` and a test for `<stem>.txt`,
  `<stem>.cleaned.txt` and `<stem>.adfree.txt` in the sibling `transcripts/` (a script in the
  session scratchpad, `m0084_files.sh`; existence only): 36 of 36 items have a
  metadata file with all three transcript files beside it. 5 items are named by two metadata
  files (`0abbdc7e`, `2db7a0b3`: the three files beside one of them only; `6e2afd94`, `c89d8533`,
  `e621b736`: beside both). The match is on the quoted id anywhere in a metadata file, so a second
  file could be a mention and not a copy; not checked. Those files hold the pre-0072 prefixes: the
  files that exist are the stale ones.
- A guard stops one path, under conditions. In `sync_rows` the guard (`corpus_writer.py:1127-1135`,
  `RowRefused`) fires only when all of these hold:
  1. the process is served from rows: `PODCAST_CORPUS_SERVED_FROM_ROWS` is `1`/`true`/`yes`
     (`db/settings.py:25`, `:118`; `stored` at `corpus_writer.py:1112` also needs the item to be
     stored);
  2. the item has `insights` rows (`_kept_kinds`, :1003-1016: `GI` is kept when rows exist and
     the item's `.gi.json` is not among this run's written files);
  3. this run wrote no GI file for the item (`done`, the `written` files);
  4. `_replaced_in_place` (:1019-1032) names at least one variant: a file whose sha256 differs from
     the served document's `body_sha256` (podcast episodes keep no versions, `DOCUMENT_VERSIONS`
     :784, so the replacement is in place).
  Without any one of them the sync goes on to `sync_documents`, which writes the missing cleaned
  document back (:857-897). The importer does not have the guard: `corpus_items.py:283-296`
  (`_write_documents`, `import_documents`) raises `DocumentRefused` for a body that differs from the
  stored one (`corpus_documents.py` docstring, "an existing document ... whose newest version has
  another body") and has no `RowRefused` and no GI-kept check; a cleaned document that is simply
  missing is written. Its `_upsert_item` (:302-316) refuses an item already stored with other
  column values, so a re-import of a stored item stops there unless the metadata is identical.
  - Measured (step 5, re-derived): for each metadata file naming a listed item on
    `/work/closelistening/snapshots/rehearsal-final/corpus`, `sha256sum` of `<stem>.txt`,
    `.cleaned.txt` and `.adfree.txt` against `documents.body_sha256` of that item's raw, cleaned
    and adfree rows (`m0084_shacmp.sh`, with `m0084_stored.txt` from one `SELECT`; the three files'
    contents were hashed, not read). 41 metadata files for 36 items (5 items have two), 39 with
    all three files present (2 with none). The cleaned file equals the stored cleaned body for 32
    of the 39 and differs for 7: `1294ea90`, `7cada47a`, `aebd96be`, the SoundCloud track (0072
    and 0080 corrected their cleaned documents) and `c89d8533`, `e621b736` and `6e2afd94` (one
    copy each). Raw and adfree both equal their files in **6 files of 6 items**: `3e537123`,
    `4f95e928`, `5e9b28ec`, `8476d0dc`, `994123ec` and `6e2afd94` (its second metadata file only;
    its first differs on all three). For those six the guard's condition 4 is false, so a sync
    writes the cleaned document back, with the listed sha (the file equals the stored cleaned
    body). For the other 30 items a raw or adfree file differs from its row (no file equals it
    where 0072 or 0080 moved the text), so condition 4 is true and a sync is refused while the
    conditions 1 to 3 hold. The reader's own comparison (`r84_cmp.txt`) gives the same six.
  - What the guard does not cover: a prod sync with condition 1, 2 or 3 false (for example a run
    that writes the item's GI file: then `GI` is not kept and nothing refuses; that run also
    rewrites the evidence). I did not trace that path to a write of a cleaned document.
- At the lock. Prod is at 0066 (rhx). After the lock the rows are the corpus (ADR-169); whether
  the prod file tree is read again by a sync or import is not verified here. The change is not
  stable against a re-import of these items from their old files: it is stable against everything
  that reads rows. That is a reason to state the lock order in §10: 0084 applies after 0072 and
  0080 on prod, and no import of these 36 items from the old files runs after it.
- What the pipeline writes later is not stale: the next summary run on an item rewrites its
  `.cleaned.txt` from the then-current labels (`episode_processor.py:3359-3372`, the docstring's
  words), and a later sync would then write a new cleaned document. Not verified: whether that
  path is live on rows.

### Prod's files (read by the prod session, on the operator's go, 2026-12-19)

- All 41 metadata files that name the 36 items exist on prod.
- `<stem>.cleaned.txt`, `<stem>.txt` and `<stem>.adfree.txt` exist for 39 of the 41 paths, covering
  all 36 items on at least one run. The 2 run dirs without them are `0abbdc7e…`
  `run_20260805-172711_7a69fc41` and `2db7a0b3…` `run_20260805-180032_7a69fc41`, whose
  `transcripts/` hold no file with that stem.
- No `corpus_sync_deferred*` file exists under `/srv/podcast-scraper` (assets excluded).
- So a forced reprocess, a relabel or a backfill of any of the 36 would write its cleaned document
  back today; the nightly's GUID skip does not reach them. That is what `documents_retired`
  (revision 3, §4) stops.

### Undo, and what the delete is for the framework

- `Rows.delete` (`rows.py:603-613`) reads the row, calls `_refuse_dependents` (:615-635: refuses
  a delete that would cascade to a row with no receipt), deletes, and writes a receipt whose
  `before` is the whole row (`segments` and `documents` are not in `PROJECTED_RECEIPTS`, :463).
  So the segments must be deleted through `ctx.rows.delete` before their document, else the
  document's delete is refused (the six cascading keys above). Undo walks the receipts newest
  first (`rows.py:1308`), so the document is re-inserted before its segments, as the foreign
  key needs; the stamp (a `content_items` update) is undone before both.
- A delete's undo is `_restore(..., exists=False)`, an `INSERT ... FROM jsonb_populate_record`
  (:1252-1283). `undo_migration` refuses (`UndoRefused`, nothing restored) a row whose state is
  neither its receipt's before nor after; for a delete the after is None, so a document or segment
  re-created since under its old key is refused, but one re-created under a **new** `document_id`
  (an identity column, a re-import's insert) is not seen as a refusal: the restore insert would
  hit `documents_series_root_key` (`schema.py:670-677`, one row per item, kind, variant with
  `supersedes_id IS NULL`) and fail as an exception, the transaction rolling back. Not run.
- Two ways an undo does not run, by code (neither run on a clone):
  - Path A, no stamp (or with): a cleaned document re-created after the apply under a new
    `document_id` (the six items of §3's guard measure; any item where the guard is off). The
    undo's restore insert violates `documents_series_root_key` (one row per item, kind, variant
    with `supersedes_id IS NULL`), the error is generic (`IntegrityError`, recorded as a failed
    undo by `undo_migration`'s `except Exception`), and the whole undo rolls back: nothing is
    restored, for any of the 36. Way out: stop the re-sync, delete the re-created document and its
    segments (through a rows change with receipts, as 0084 deletes them), then undo.
    A second **apply** is not a way out while 0084 reads `applied`: `rows.py:1029-1030` refuses
    ("applied already"). Only when 0084 reads `undone` does an apply run again, and then a
    re-created document with the listed sha passes rule 1 and is deleted again (the six items);
    one that was re-created from a different body is refused by rule 2.
  - Path B, with the stamp: the undo compares each row with its receipt's after-image
    (`rows.py:1329-1338`, `UndoRefused` at :1346), and the stamp's after-image holds `updated_at = now()` of the apply. Any
    later write to one of the 36 items that stamps it (a sync's `stamp_item`,
    `corpus_writer.py:912-913`, which writes no receipt; a later migration's stamp) leaves
    `content_items` unequal to both images, so `UndoRefused` names the item and nothing is
    restored, for all 36. Way out: undo the later migration first (its receipts), or, for a sync's
    stamp, an operator update of `updated_at` back to the receipt's value, then undo.
  - Without the stamp path B does not exist; path A remains. This is the reader's reason for
    recommending no stamp (§5).
- Precedent. `feat/m0082-adfree-cut-on-rows` (record `docs/wip/changes/0082_adfree_cut_on_rows.md`,
  migration `m0082_adfree_cut_on_rows.py:585-593`) deletes and re-inserts segments rows through
  `rows.delete` and `rows.insert`: 2,058 segments deleted and 107,023 deleted and re-inserted at
  a new seq, 230,710 receipts, "undo restores 230,710 rows and refuses 0" on a clone (its §4, §7).
  It applies to the segments half of 0084: the cascade finding (a segment delete carries nothing
  with it; no foreign key points at `segments`), the order (deletes before inserts; undo replays
  newest first, `rows.py:1308`), and the receipt volume (0084's 3,731 is 1.6 % of 0082's). It does
  not apply to the document half: 0082 says "no document is deleted" and writes `documents` only
  as an update, so deleting a `documents` row (six cascading keys, the root-key index on restore)
  has no precedent in a migration. It also stamps (`m0082:425`, `content_items.updated_at`), so the
  stamp itself has precedent in 0082, 0081 and 0083. 0082's list shares no item with the 36 (0
  of 36 natural ids appear in `upgrade/lists/0082_adfree_cut_on_rows.json`, 3,122 lines) and
  neither does 0083's (0 of 36 in `0083_segment_speakers_by_stored_label.json`, 56 lines).
- Receipt size: the 3,731 segment before-images hold 1,462,064 bytes of text (largest segment
  31,421 bytes) (`receipt_size.sql`).
- Order against other migrations' undo: 0072 and 0080 receipts name these documents and segments,
  and their after-images will not match once 0084 deleted them: 0084 must be undone before either.

## 4. Prediction

Dated: 2026-12-19T08:58Z (revision 2: the step-5 reader's rows, folded in; the integers below are
measured again on c_rc_walk. Revision 1, 2026-12-19T08:43Z, held the stamp as settled and none of
the rows marked "step 5" below. Nothing was removed from revision 1; its stamp row is now two
variants until the stamp is ruled.)

The rule (migration `0084_cleaned_documents_deleted`, to be written at step 6):

- **The selection** is the shipped list `upgrade/lists/0084_cleaned_documents_deleted.json`:
  36 entries `{item, sha256}`, an item's natural id and the `body_sha256` of its current cleaned
  transcript document, the values of `cleaned_per_item.sql`. Items are named by natural ids, never
  by the dump's integer ids (§2's `item_id` column is the clone's). `EXPECTED` in the code holds
  the same 36 natural ids with each document's segment count (3,731 in all) for verify, written
  in the code and not read from the list file (0081's shape).
- **One transaction, every check before the first write.** Apply checks every entry first and
  refuses the whole run, naming the item and why, unless every entry holds all of these:
  1. the item exists, and has exactly one transcript document of variant `cleaned`, and no row
     supersedes it and it supersedes none (`supersedes_id IS NULL`, so the series is that one
     row);
  2. that document's stored `body_sha256` equals the listed sha **and** equals the sha256 of its
     segments joined in `seq` order (`sha_matches_segments.sql`: 36 of 36 today), so an edited
     segment refuses;
  3. 0 `evidence`, 0 `insights`, 0 `search_chunks`, 0 `podcast_ad_maps`, 0 `podcast_word_timings`
     rows on the document, 0 transcript `embeddings` whose chunk is on it, 0 rows keyed to it in
     any other table (the check reads the foreign keys from `pg_constraint`, as `rows.py`'s
     `_DEPENDENTS` does, not a hard-coded list), and every one of its segments has `speaker_id`,
     `speaker_label` and `voice_id` NULL (a segment that names a speaker is not what the ruling
     deletes);
  4. the item keeps a `raw` and an `adfree` transcript document, so it still has a transcript
     (`has_transcript`);
  5. the selection is exactly the list: the 36 entries, no more, no fewer, no item twice.
- **The write.** Per entry, in this order: each segment of the document through
  `ctx.rows.delete("segments", {item_id, document_id, seq})`, then the document through
  `ctx.rows.delete("documents", {document_id})`, then, **in the with-stamp variant only**, the item
  stamped through `ctx.rows.update("content_items", {"item_id": ...}, {"updated_at": func.now()})`
  (the stamp 0072, 0073, 0080, 0081, 0082 and 0083 write, so a reader that keys a cache on it
  sees the change; `corpus_writer.sync_documents` stamps on a write too, :912-913). Which variant
  ships is the stamp call, open until the operator rules it (§5 records the question and the
  reader's recommendation, no stamp). No `search_chunks`, `evidence`, `embeddings`, nor any index
  row is written.
- **Verify** reads `EXPECTED` and the rows, not the list file: each expected item has no cleaned
  transcript document; no segment is left on a document that does not exist (no orphan: the keys
  make that impossible, checked by count); each item keeps its raw and adfree document and their
  segment counts; each item keeps `has_transcript` true and `served` 1; the receipts are
  `segments`, `documents` and (revision 3) `documents_retired` only, with the counts of the
  table below (revision 2: `segments` and `documents`, and `content_items` in the with-stamp
  variant); each `documents` receipt's before-image has the listed sha.
  **A re-created cleaned document (step 5; the rule, no code yet).** `verify_rows` is called only
  inside the apply's transaction (`rows.py:1066`, the one caller), where any cleaned transcript
  document of an expected item is a hard failure (`VerifyFailed`, the apply rolls back): nothing
  can be re-created inside it. Afterwards no framework call re-runs it, so the same classification
  is a read-only function of the migration module (the same code `verify_rows` calls), run by the
  step-11 re-measure and named in an undo refusal. It classifies a cleaned document that is back,
  and does not fold it into a pass or a silent failure. It is `RECREATED` (a known re-sync) when
  all of: its `document_id` is not one
  of this run's `documents` receipts' ids; its `created_at` is after the apply run's
  `finished_at`; its stored `body_sha256` equals the listed sha (the stale file's body, §3: the six
  items); its `change_kind` is `created` and its version 1. Verify then returns the message
  `recreated by a re-sync after the apply: <natural id>, ...` naming each item, and the result's
  `recreated` list carries the same ids, with the pass/fail decided by the operator's ruling
  (default: not ok, so a re-sync never passes unnoticed). Any other cleaned document of an
  expected item (another sha, an earlier `created_at`, a reused id) is `REGRESSION`, named the same
  way, and not ok. Items whose document is `RECREATED` are also listed by the later undo's
  refusal message (path A, §3). Spot check (k) exercises both classes.
- **Undo** (`upgrade undo`) restores ~~the 3,803 (with stamp) or 3,767 (without)~~ (struck:
  revision 2's counts; revision 3 restores 3,803 receipts, variant S would be 3,839) rows from
  the receipts, newest first (marker, document, segments; revision 2: stamp, document, segments), refusing, with nothing restored, if a row is
  not in its receipt's state. Restored rows equal their before-images, and the migration reads
  pending again. Two ways it cannot run are in §3 (paths A and B).
- **`corpus_revision`** is advanced by 1 on the apply (`rows.py:1070`, once, if the run wrote
  receipts) and by 1 on the undo (`:1361`): 729 today (`must_not_move.sql`), 730 after the apply,
  731 after the undo. A dry run is rolled back, so it does not advance it.
- **A second apply** finds no cleaned document to delete for any entry and refuses by rule 1
  (the item has no cleaned transcript document), writing 0 receipts, as 0081's and 0083's second
  runs do.

Integers on c_rc_walk (the rehearsal-final import plus the rows migrations to 0081), read-only,
2026-12-19:

| Number | Before | After |
| --- | --- | --- |
| list entries | | 36 |
| documents deleted (the 36 cleaned transcripts) | | 36 (`documents` receipts), either variant |
| `segments` deleted | | 3,731 (`segments` receipts), either variant |
| **Variant S, with the stamp** (revision 1's rule): items stamped (`content_items.updated_at`) | | 36 |
| ~~Revision 2, variant S: receipts~~ struck: superseded by revision 3 (with its 36 marker rows variant S would total 3,839, and variant N was ruled) | ~~0~~ | ~~3,803 = `segments` 3,731 + `documents` 36 + `content_items` 36~~ |
| ~~Revision 2, variant S: receipts per item~~ struck | | ~~the item's segments + 2 (e.g. `6e09d5ae`: 5; `aebd96be`: 185)~~ |
| **Variant N, without the stamp**: items stamped | | 0 |
| ~~Revision 2, variant N: receipts~~ struck: superseded by revision 3's 3,803 (this 3,767 + 36 `documents_retired`) | ~~0~~ | ~~3,767 = `segments` 3,731 + `documents` 36 (3,803 minus the 36 stamps)~~ |
| ~~Revision 2, variant N: receipts per item~~ struck: revision 3 is segments + 2 | | ~~the item's segments + 1 (e.g. `6e09d5ae`: 4; `aebd96be`: 184)~~ |
| rows changed in any table other than `segments` (3,731 deleted), `documents` (36 deleted) and `documents_retired` (36 inserted) | | 0 (the framework's own tables aside, and `corpus_revision`, below) |
| `documents_retired` rows (revision 3) | 0 | 36 after the apply; 0 after the undo; 36 after a re-apply (rows by any other migration: 0 throughout) |
| receipts by table (revision 3) | 0 | 3,803: `segments` 3,731, `documents` 36, `documents_retired` 36; none on any other table; per item the item's segments + 2 (`6e09d5ae` 5, `aebd96be` 185) |
| Alembic head; `schema_history` rows (revision 3) | `corpus_0037_segments_commercial`; 37 | `corpus_0038_documents_retired`; 38 (+1) |
| `corpus_revision`, revision 3 | N | the corpus_0038 upgrade itself +0 (no `bump_corpus_revision` call in the revision or `migrate.py`); apply +1, undo +1, re-apply +1 (N+1, N+2, N+3) |
| `check-corpus` checks (revision 3) | 35 | 36 (`retired_series_have_no_document`, passes 0 offenders) |
| `corpus_revision.revision` | 729 | 730 after the apply (+1, `rows.py:1070`); 731 after an undo (+1, `:1361`), either variant (`must_not_move.sql`) |
| index staleness input, `intents.index_source_state` `newest` (the newest `updated_at` among the 3,842 served podcast items; 12 items carry it today; the newest of the 36 is 2026-12-18 19:13:49 UTC) | 2026-12-18 19:38:55 UTC | S: the apply's instant, so 36 items are newer than today's newest and the "artifacts newer" reason can recommend a reindex (`index_staleness.py:109-117`, a 1.0 s margin, `:18`); N: unchanged, 0 items newer (`must_not_move.sql`) |
| what a reindex would re-embed because of this change | | 0 episodes either way (the fingerprint hashes the analysis documents' `(doc_id, text)`, `rows_source.py:1-8`, which do not change) |
| the 36 items' `has_transcript`; `served` | 36 of 36 true; 36 of 36 = 1 | unchanged (`must_not_move.sql`: items 36, has_transcript 36, served 36, withheld 0, unusable 0, raw and adfree stay) |
| the two unlisted items with cleaned prefixes: `38c1d164-cc01-11f1-b260-1f602f3533d5` (item 695, cleaned document 2084, version 2, 43 segments) and `substack:post:174609513` (item 3287, document 9860, version 1, 1 segment) | both `updated_at` 2026-12-12 07:51:11.551582 UTC | unchanged: the same document ids, versions, segment counts and `updated_at` |
| rows deleted from `evidence`, `insights`, `search_chunks`, `podcast_ad_maps`, `podcast_word_timings`, `embeddings` | | 0 each (there are none on these documents) |
| cleaned transcript documents, corpus-wide | 3,844 | 3,808 |
| cleaned transcript segments, corpus-wide | 465,041 | 461,310 |
| cleaned article documents / segments | 2,501 / 75,413 | 2,501 / 75,413 |
| the 36 items' raw / adfree documents; segments | 36 / 36; 24,608 / 24,598 | 36 / 36; 24,608 / 24,598 |
| items with a cleaned transcript document, of the 3,844 | 3,844 | 3,808 |
| `content_items`, `search_chunks`, `evidence`, `insights`, `embeddings` | 6,876; 132,005; 333,882; 171,691; 769,483 | the same |
| text bytes held by the delete receipts | 0 | 1,462,064 |
| entries refused | | 0 |
| a second apply | | refused by rule 1, 0 receipts |
| a `<stem>.cleaned.txt` or `<stem>.cleaned.segments.json` request, rows mode, the 36 items | the text / the segment entries | 404 `File not found.` (72 requests, 36 of each form) |
| the same two requests for the two unlisted items | answer | still answer (4 requests, 2 of each form) |

Population reached: 36 items (all served), 36 documents, 3,731 segments. Not reached: the other
6,840 items (3,808 podcast items and 3,032 news items; 6,876 minus 36). Their cleaned documents are
not read or changed.

Must not move:

- every gating scoreboard number: the migration writes no `evidence`, `insights`,
  `insight_support`, `insight_mentions`, `entities`, `item_entities`, `identity_*`, `cluster_*` or
  projection row (0 evidence and 0 insights sit on these documents; §2);
- the 36 items' raw and adfree documents and segments: ids, versions, `body_sha256`, every
  segment's text, labels, ids and times (an aggregate hash before and after, spot check (d));
- the served `<stem>.txt`, `<stem>.adfree.txt` and their `.segments.json` of the 36 items
  (byte-identical bodies, spot check (a));
- every `search_chunks` row, `evidence` row, embedding and index fingerprint; the search index
  (no re-embed, no rebuild);
- `content_items` columns of the 36 items other than `updated_at`; every column of the other
  6,840 items;
- the other 3,808 cleaned transcript documents and the 2,501 article ones;
- `item_sidecars` (`turns`, `context`, `asr`, `speaker_diagnostics`, `bridge`) of every item;
- `check-corpus`: the set of failing checks equals the before set;
- (step 5) the 36 items keep `has_transcript` true and `served` = 1 (36 of 36 each today;
  `withheld` and `unusable` 0), so every served listing and the `item_flags` check read them as
  before;
- (step 5) the two unlisted items, `38c1d164-cc01-11f1-b260-1f602f3533d5` and
  `substack:post:174609513`, keep their cleaned document (ids 2084 and 9860, with their versions
  and 43 and 1 segments) and their `updated_at`;
- (step 5) `corpus_revision` moves by exactly +1 on the apply and +1 on an undo, and by 0 on a dry
  run or a refused run.

Lock order (step 5; the lists share no item with the 36: 0 of 36 natural ids appear in either
file, `grep -c -F -f` of the 36 over `0082_adfree_cut_on_rows.json` and
`0083_segment_speakers_by_stored_label.json` on their unmerged branches
`feat/m0082-adfree-cut-on-rows` and `feat/m0083-segment-speakers-by-stored-label`): on prod, after
0066 and its successors (0070 to 0081) and **0082, then 0083, then 0084**. The re-measure of §2
(spot check (h)) runs after 0082 and 0083 apply, so the segment counts of the 36 items' raw and
adfree documents it quotes are the ones the lock will see. The undo order is the reverse: 0084
before 0083, 0082, and before 0072 and 0080 (their receipts name these documents and segments,
§3).

Trade-rule moves by identity: none to a voice's name, role, type or an insight. The one change a
reader sees: the cleaned transcript of 36 named items stops being served. The 642 prefixes in it
that still name an old label, among them lines that are right (a kept voice's own), go with it;
a prefix is not judged one by one (§1).

Spot checks (each can fail; on a snapshot clone unless it says otherwise):

- (a) Serve `GET /api/corpus/text-file` from the clone's rows for each of the 36 items, six
  names: `<stem>.cleaned.txt`, `.cleaned.segments.json`, `.txt`, `.adfree.txt`, `.segments.json`,
  `.adfree.segments.json`. Before: 6 of 6 answer. After: the two cleaned names 404 with `File not
  found.`, and the other four are byte-identical (sha256 of the response body) to before. The
  same two cleaned names for `38c1d164-cc01-11f1-b260-1f602f3533d5` and
  `substack:post:174609513` (the unlisted items) must still answer, with the same body sha256 as
  before (4 requests).
- (b) Negative control, a clone: add an `evidence` row on one cleaned document (and, in a second
  run, a `search_chunks` row, an `insights` row, a `podcast_ad_maps` row, a `podcast_word_timings`
  row, a transcript `embeddings` row whose chunk is on it): apply refuses, names the item and the
  table, and writes 0 receipts.
- (c) Negative control for the list: remove an entry, add a 37th (the cleaned document of an item
  not listed, e.g. `38c1d164-cc01-11f1-b260-1f602f3533d5`), repeat an entry, change one listed
  sha by one character: each refuses with 0 receipts.
- (d) The apply-undo-apply drill: an aggregate hash of the `documents`, `segments` and
  `content_items` rows of the 36 items before; after the undo it equals the before hash, the
  migration reads pending and the restored rows equal their receipts' before-images; a second
  apply gives the same after-state as the first. A second hash of all 3,844 items' raw and
  adfree documents and segments is equal before and after the apply.
- (e) After the apply, SQL that shares nothing with the migration: `cleaned_per_item.sql` returns
  36 rows with no document; the corpus-wide counts of §4's table (3,808; 461,310; search_chunks
  132,005; embeddings 769,483); `keyed_rows.sql`'s counterpart returns 0 documents and 0 segments
  for the 36 items' cleaned variant.
- (f) The full `check-corpus` result set, 36 checks, equals the before set.
- (g) Negative controls, each refusing with 0 receipts: a cleaned document with a segment text
  edited (stored sha equal, recomputed not); a segment given a `speaker_id`; a listed item with
  no adfree document; a listed item with a second cleaned row, one superseding the other; a
  listed document superseded by a newer row.
- (h) At step 10, on prod's restore, the SELECTs of §2 run before the apply: a different item, a
  different `body_sha256`, a segment count off by one, or any row in `keyed_rows.sql`'s other
  tables reopens this section.
- (i) A sync drill on a clone, to settle §3's re-import question, with the clone served from rows
  (`PODCAST_CORPUS_SERVED_FROM_ROWS=1`) and no GI file in the run. After the apply, run
  `sync_rows` for each of the **6 items where the guard does not fire**, their raw, cleaned and
  adfree files equal to the rows (re-derived by `sha256sum` against `documents.body_sha256`,
  `m0084_shacmp.out`): `8476d0dc-a726-11f1-86e6-bbc25e1787ef`,
  `6e2afd94-9f0c-11f0-92e7-6bdf4b704a3b` (its second metadata file), `5e9b28ec-515c-11f1-9c25-0f0b6a95800b`,
  `994123ec-c395-11f1-b01e-fff03490a570`, `4f95e928-160b-11f0-aa3f-274526c9c1b6`,
  `3e537123-f463-4ed2-bbea-daf5665ea07f`. Expected: each writes a cleaned document back (version
  1, `created`, the listed sha, new `document_id`), `RowRefused` does not fire. Record what is
  written, and what the §4 verify classification says (`RECREATED`, spot check (k)).
- (l) The same drill for all 36 items, each against the metadata file(s) naming it: expected,
  the other 30 refused by `RowRefused` (`corpus_writer.py:1127-1135`) with 0 rows written, and the
  6 above not. A count that differs (a 7th item written back, or one of the 6 refused) reopens
  §3's guard measure.
- (k) A re-created document, both classes, on a clone: after the (i) drill, the classification
  returns `RECREATED` for each of the 6 and the undo then fails as path A (§3), naming the
  `documents_series_root_key` violation, with nothing restored; a cleaned document inserted with
  another sha is `REGRESSION`.
- (j) After the apply, per item the receipts' `seq` order is its segments, then its document,
  then (variant S) its stamp (`select ... order by seq`), so the undo's newest-first walk re-inserts the
  document before its segments.

Prod is at 0066 (rhx), not at c_rc_walk's 0081. 0072, 0073, 0080 and the rest apply there before
the lock, and 0072 and 0080 rewrite cleaned text and bump documents (0072 corrects 10 cleaned
documents by its record, and 0080 wrote 174 `documents` receipts), so the 36 shas, the 3,731 segments, the 4 at version 2 and the 642
prefixes are measured on c_rc_walk and **must be re-measured on rhx after 0072 and 0080 apply
there, at the lock**, by the §2 SELECTs. Prod's list may differ in items and shas. A re-measure
that differs reopens this record; so does an item that gains a row keyed to its cleaned document,
a change to how 0072's or 0080's rule decides a cleaned prefix, or any decision that the cleaned
variant is served again.

### Revision 3: the retired marker (database's ruling on drill (i), option 1)

Dated: 2026-12-19T18:16Z

Written before any code of this revision. Drill (i) on `rhx_clone_m0084` wrote 6 cleaned documents
back from their stale `.cleaned.txt` files, so a sync of an old item reverses the migration. The
ruling: a small marker table the writers read. Nothing above is removed; the rows below are added.

- **Schema.** Revision `corpus_0038_documents_retired` after `corpus_0037_segments_commercial`
  (the head moves from 0037 to 0038; the run sheet's step 0 and both pins carry it). One new
  table `corpus.documents_retired (item_id, kind, variant, migration_id, retired_at)`; primary key
  `(item_id, kind, variant)`; `item_id` references `content_items` (on delete cascade, as
  `documents` does); `migration_id` references `corpus_migrations`; `kind` and `variant` carry
  `documents`' check lists. Expand-only: no existing table, row or index is touched; the table is
  empty on creation. Grants come from the corpus schema's default privileges
  (`compose/postgres/stack-roles.sql`, and prod's `roles.sql`), as for corpus_0035's table: the
  writer role gets DML and the reader SELECT, with no grant written in the revision.
  Prod's answer (read by the prod session, relayed by database, 2026-12-19): no explicit GRANT is
  needed. The default ACL for tables the migrator creates in `corpus` gives `pipeline_rw` `arwdm`
  (MAINTAIN included) and `corpus_ro` `r`, and for sequences `pipeline_rw` `rwU`;
  `corpus.documents` is owned by migrator with `corpus_ro` SELECT and `pipeline_rw` DELETE,
  INSERT, SELECT, UPDATE; none of migrator, `pipeline_rw` and `corpus_ro` is a member of another.
  Not covered: a test that reads and writes the new table as `pipeline_rw` and reads it as
  `corpus_ro`.
- **0084 writes the marker.** Per entry, after the segments and the document, one
  `ctx.rows.insert("documents_retired", {item_id, kind: transcript, variant: cleaned,
  migration_id})`, receipted (an insert's before is JSON null). Receipts, variant N: 3,803 =
  `segments` 3,731 + `documents` 36 + `documents_retired` 36 (the 3,767 of revision 2 plus 36).
  Per item: its segments, its document, its marker row, in `seq` order. The undo walks them newest
  first, so the marker goes before the document returns; undo restores 3,803 receipts' rows and
  leaves `documents_retired` empty. `corpus_revision` is +1 on the apply and +1 on the undo, as
  before. Verify adds: the 36 marker rows exist, one per listed item, `migration_id` this
  migration's, `(transcript, cleaned)`; no marker names another item. A second apply after an undo
  writes the same 36 marker rows again.
- **The writers.** `sync_documents` and the importer's `import_documents` look up each file's
  `(item_id, kind, variant)` in `documents_retired` by its primary key, one lookup per document
  write, and skip that file only: the item's other documents sync, `stamp_item` runs for them,
  and the skip is a logged warning naming item, kind and variant, counted in
  `corpus_writer.OUTCOMES["retired_document"]`. It is not an exception and does not fail the
  episode or defer it. Predictions: (i) the drill's 6 items, with their equal `.cleaned.txt`
  on disk, write 0 documents, count 6 retired, and `sync_rows` returns `unchanged` for each (raw and
  adfree match their rows); (l)'s other 30 items are as before (refused by `RowRefused` or
  `unchanged`, none written); `check-corpus` `cleaned_documents_stay_deleted` stays 0 after both;
  a retired variant with a different body is also not written. An item not listed, with a cleaned
  file, still writes its cleaned document.
- **Cost.** One primary-key lookup on an empty-but-36-row table per document written or compared;
  measured on the dev database, not predicted here (§7).
- **What it does not do.** A relabel (`_relabel_cleaned_transcript`) still rewrites or removes the
  `.cleaned.txt` file; the marker stops the file reaching the rows. No file is touched. The marker
  has no way out except the undo (or a later migration that deletes the row through `ctx.rows`).
- **0068's digest** moves again with `db/schema.py` and `rows.py` in its import closure; it is
  re-measured at the lock (database's ruling).

Dated: 2026-12-19T18:50Z

This addition was written after the code: revision 3's code is commit `35ec5740f` (2026-12-19
18:41Z), 25 minutes before it; only the block above this line, dated 18:16Z, was written before
any code. It folds in the step-5 reader's conditions. Revision 3's counts, refusal shape and
receipt total above are not changed by anything below.

- **Reached.** Every document write by `sync_documents` (`sync_rows`, `corpus_writer.py` news and
  podcast calls, 2 call sites) and by `import_documents` (`importers/corpus_items.py`, 2 call
  sites): 4 call sites, one primary-key lookup per file each time. The pairing callers
  (`write_modules`, `import_podcast_modules`) are handed the files that have a document, so an
  adfree document keeps its ad map and a raw one its word timings when a variant between them is
  skipped.
- **Refused.** Exactly the 36 `(item, 'transcript', 'cleaned')` series. Any other (item, kind,
  variant) refused: 0, an article's `cleaned` included (the marker's `kind` is part of its key,
  and no marker names an article). `documents_retired` rows: 0 before the apply, 36 after it, 0
  after the undo, 36 again after a re-apply; rows by any migration other than 0084: 0.
- **Not reached.** The item's other transcript variants, KG, flags, bridge, sidecars, the GI hooks
  and the search index: none changes. Common's stage code was not read for another documents
  writer.
- **Receipts per item** are the item's segments + 2 (the document and its marker): `6e09d5ae` 5
  (3 segments), `aebd96be` 185 (183 segments); total 3,803.
- **History and head.** `schema_history` gains 1 row (`corpus_0038_documents_retired`) on the
  upgrade; the Alembic head goes from `corpus_0037_segments_commercial` to
  `corpus_0038_documents_retired`; the revision count goes from 37 to 38.
- **`content_items.updated_at` and `corpus_revision` on a sync of a retired item.** Traced in
  `corpus_writer.py`: the refusal writes nothing and stamps nothing. `sync_documents` stamps only
  when it wrote a document (`stamp_item` after the loop); `upsert_item` sets `updated_at` only when
  a column differs from the stored row; `mark_has_transcript` only when `has_transcript` changes;
  `write_flags` only when a flag changes; `bump_revision` bumps only for a written document, a
  card, or an `updated_at` this transaction set to `now()`. So a retired-series sync of an item
  whose rows equal its metadata moves neither: the unit test
  `test_a_retired_document_is_logged_counted_and_never_raised_through_the_episode_sync` reads both
  before and after and finds them equal. §7 saw a file-less sync move both (+1 revision per call,
  the items' digest, 41 of 41 calls): that came from a write other than a document (the stored rows
  differ from the metadata files, which 0072 and later rows migrations changed on the rows only),
  and I have not isolated which write. ~~Predicted for the drill on the clone: the 6 syncs of (i)
  write 0 documents and move `corpus_revision` and the items' `updated_at` exactly as §7's file-less
  drill did (+1 per call) if the same non-document write recurs; that part is carried over from §7,
  not derived.~~ Struck: replaced by revision 5's binary prediction.
- **The importer counts its skip** in `corpus_documents.IMPORT_OUTCOMES["retired_document"]`, as the
  sync counts it in `OUTCOMES`.
- **A new check, `retired_series_have_no_document`** (`check-corpus`, 36 checks, was 35): a
  `documents_retired` row with a document of the same (item, kind, variant). Predicted 0 on the
  clone after the apply, after drill (i) and (l), and after the undo.
- **A marker already there.** If `documents_retired` already holds a row for one of the 36 series
  (another migration retired it), the apply's insert fails on `documents_retired_pkey` and the whole
  apply rolls back, with 0 receipts (database accepted this; no rule of its own checks for it).

### Revision 4: the blind reader's changes (record only; no code or test touched)

Dated: 2026-12-19T19:01Z

Written after the code (`35ec5740f`, `9d7b75518`). The numbers below are predictions for a run of
the revision 3 code on `rhx_clone_m0084`, or of tests, and none has run on the clone. Revision 3's
counts, refusal shape and receipt total are as above.

- **Drill (i) on the clone: `corpus_revision` and the 6 items' `updated_at`.** Struck as a
  prediction: the "0 to 6" bound is withdrawn, and revision 5's binary one stands in its place.
  Derived from the code: `bump_corpus_revision` is called at most once per `sync_rows`
  (`corpus_writer.py`, `bump_revision`), so each call moves `corpus_revision` by 0 or 1, and
  an item's `updated_at` moves or not. The refusal itself writes nothing (§4, revision 3,
  and the unit test that reads both before and after a refused-cleaned sync on rows equal to their
  metadata: equal). What I cannot derive is whether a non-document write recurs on the clone's
  items: §7's file-less drill moved the revision by 41 over 41 calls (2,245 to 2,286) and the 36
  items' digest, with no document written, and the cause was not isolated. If it recurs: delta 6
  for the revision and 6 of 6 items stamped. If not: 0 and 0. The start value is the clone's
  revision when the drill begins, read then. The measurement that isolates it: before the drill,
  `sync_rows` on one listed item with no files (`no_files`), reading its `content_items` row
  column by column (`updated_at`, `has_*`, `type_attrs`, `source_attrs`), `sources.updated_at` and
  `corpus_revision` before and after, and the `changes` dict `upsert_item` computes. Line
  "`sync_rows` returns `unchanged` for each" in revision 3 is about documents: `_outcome` reads the
  documents written, so `unchanged` holds whether or not an `updated_at` or the revision moves.
- **Revision 3's integers in the table above** (rows added, lines corrected): `documents_retired`
  0, 36, 0, 36; receipts 3,803 by table; head 0037 to 0038, history +1 (37 to 38); the
  corpus_0038 upgrade itself moves `corpus_revision` by 0 and the re-apply by +1 (N+1 after the
  apply, N+2 after the undo, N+3 after the re-apply).
- **Counters, per call and per file.** `OUTCOMES["retired_document"]` is +1 for each file refused
  in each call of `sync_documents`; `IMPORT_OUTCOMES["retired_document"]` the same for
  `import_documents`. A retried or repeated call counts again; an item with two metadata files
  (5 of the 36: `0abbdc7e`, `2db7a0b3`, `6e2afd94`, `c89d8533`, `e621b736`) counts once per call,
  so the 41 metadata files are 41 calls for 36 items. Drill (i), 6 calls, one equal `.cleaned.txt`
  each: `OUTCOMES["retired_document"]` 6, `IMPORT_OUTCOMES` 0. Drill (l), 35 calls: 0 and 0, since
  `RowRefused` (`corpus_writer.py:1127-1135`) is raised before `sync_documents` is reached, so a
  refused call counts nothing. Together, 41 calls: 6 and 0.
- **Spot checks, each with an integer for no refusal elsewhere** (predicted; only 4 and the raw-and-cleaned part of 5 are
  already held by the dev-database unit tests named, the rest are to run):
  1. a news item (kind `article`) with `.txt` and a `.cleaned.txt` and no marker: written 2,
     refused 0, `OUTCOMES["retired_document"]` 0;
  2. `article`/`cleaned`: an item with a `(transcript, cleaned)` marker syncs a kind `article`
     document of variant `cleaned`: written 1, refused 0 (the marker's key holds the kind);
  3. a raw or adfree write of one of the 36: a listed item's `.txt` with another body, with its
     `.cleaned.txt`, through `sync_documents`: raw written 1 (a new version, or replaced in place
     where the type keeps no versions), cleaned skipped 1, `OUTCOMES["retired_document"]` 1, 0
     other documents refused. Through `sync_rows` on the clone the `RowRefused` guard refuses it
     first, as in (l);
  4. an unlisted item with a cleaned file: cleaned written 1, refused 0 (held by
     `test_a_retired_variant_stays_out_whatever_the_file_holds_and_another_item_is_free`); the two
     unlisted items with cleaned prefixes (`38c1d164-cc01-11f1-b260-1f602f3533d5`,
     `substack:post:174609513`): 0 refused;
  5. the importer: a listed item with `.txt`, `.cleaned.txt` and `.adfree.txt`: written 2, skipped
     1, `IMPORT_OUTCOMES["retired_document"]` 1 (held by
     `test_the_importer_skips_a_retired_variant_only_and_logs_it` for raw and cleaned); an unlisted
     item: written 3, skipped 0.
- **Drill (i): what must not move.** Documents written 0 and segments written 0 (revision 2's (i)
  wrote 6 documents and 658 segments); the 6 items' `podcast_ad_maps` and `podcast_word_timings`
  rows unchanged (delta 0 in each table, the counts per item read from the clone before the drill by
  a `must_not_move.sql` query); `documents` and `segments` row counts unchanged (delta 0);
  `check-corpus` `cleaned_documents_stay_deleted` 0 and `retired_series_have_no_document` 0.
- **A pre-existing marker (control).** With one `documents_retired` row already present for one
  of the 36 series (the clone, as the migrator): the apply raises on `documents_retired_pkey`
  at that item's insert, the transaction rolls back, 0 receipts (`migration_receipts` for 0084:
  0 rows), `corpus_revision` +0, `documents_retired` still holds the 1 row, the `segments` and
  `documents` digests equal before and after; the ledger run is recorded `failed`
  (`migration_runs` +1). No test of this exists yet; database accepted the behaviour.
- **`corpus_revision` for the schema upgrade and the re-apply:** the corpus_0038 upgrade +0; the
  re-apply +1 (once per apply, `rows.py`), as in §7's run 75, 79, 102 (2,237, 2,238, 2,239).
- **One check count: 36** (35 and `retired_series_have_no_document`). §7's "35 checks" and "33 PASS,
  2 FAIL" are what the tree held when they were measured; with 36 checks and rhx's registry the
  failing set is `natural_id_refs` 363 alone (1 FAIL, 35 PASS). With the tree's example registry
  `news_publisher_ids` measured 3,897 (2 FAIL, 33 PASS of 35) before the example-registry guard of
  this branch; with the guard, `db check-corpus` on the example registry refuses (`CheckRefused`, exit 1,
  no result set) and so has no failing count.
- **D17, the readers of `documents_retired`** (`git grep documents_retired -- src`, apart from its
  definition in `db/schema.py` and `corpus_0038`): `db/importers/corpus_documents.py`
  (`retired_by`, read through `refuse_retired` by `corpus_writer.sync_documents` and
  `import_documents`), `db/corpus_checks.py` (`retired_series_have_no_document`),
  `upgrade/migrations/m0084_cleaned_documents_deleted.py` (verify's read; the apply's write).
  Four, counting `retired_by`, the check, verify's read and the apply's write separately (three
  files, the migration's being both reader and writer); 0 in the search index, the API, the
  projections or the views.
- **Lock order.** The lock sheet's step 0 brings prod to `corpus_0038_documents_retired` before the
  0084 apply: the migration inserts into `documents_retired`, so without the table the apply raises
  and rolls back.

### Revision 5: the blind reader's second round (record only; no code, test or database touched)

Dated: 2026-12-19T19:05Z

Written after the code (`35ec5740f`, `9d7b75518`). Predictions for a run of the revision 3 code,
none run.

- **Drill (i) is binary.** Either `corpus_revision` +6 and 6 of 6 items' `updated_at` moved, or
  `corpus_revision` +0 and 0 of 6. A delta of 1 to 5, or a split among the 6, is a MISS and reopens
  this record. (Revision 4's "0 to 6" bound is withdrawn; so is revision 3's carried-over
  sentence, struck above.) The clone's start values are read when the drill begins.
- **The isolating measurement, a row of its own, run before the drill:** `sync_rows` of one listed
  item with no files (`no_files`), reading `content_items` column by column, `sources.updated_at`
  and `corpus_revision` before and after, and the `changes` dict of `upsert_item`
  (`corpus_writer.py`). Predicted, if §7's cause is a non-document write: `corpus_revision` +1,
  that item's `updated_at` moved, the `changes` dict non-empty and naming the columns whose stored
  value differs from the metadata file (the columns the rows migrations changed on the rows
  only); the outcome is `no_files`. If instead `changes` is empty and no column moves, the
  prediction is wrong: the cause is another writer (`write_kg`, `write_flags`, `write_bridge`,
  `merge_source` or the sidecars), and drill (i) is read from that. Binary again: this row either
  holds or it does not.
- **Check count.** The two "40 checks" lines, §3's reader table and §4's spot check (f), now read 36.
  §7's quotation of the missed "40 checks" prediction is left as measured history.
- **D17 census, by grep over `src/`, `scripts/`, `Makefile` and `compose/` of this repository.**
  `infra` is a separate repository (`/work/infra`), not read here.
  1. Backup, restore and snapshot tooling that lists corpus tables: ticked, none found. `git grep
     -ln "podcast_word_timings\|item_sidecars" -- scripts compose Makefile` returns only
     `scripts/ops/cut_w2/cw2_backfill.sql` and `cw2_undo.sql` (the cut-over W2 context-row
     backfill, which does not name `documents`: 0 hits), so it is unaffected; `pg_dump` and
     `pg_restore` appear in `src/podcast_scraper/upgrade/cli_handlers.py:97` only, a docstring
     about the whole-database dump before the one-shot, with no table list.
  2. The `rows_changed_by_table` gate census: ticked, generic. It is `result["receipts_by_table"]`
     (`upgrade/rows.py`, `gate_report`), built from the run's receipts with no list of tables, so
     the table appears by itself: predicted `{"documents": 36, "documents_retired": 36,
     "segments": 3,731}` (3,803 rows) in the gate report; `scripts/measure/corpus_change_gate.py`
     only calls it.
  3. `rows.py`'s receipt and dependents handling: ticked. `_DEPENDENTS` reads foreign keys from
     `pg_constraint` and refuses a `ctx.rows.delete` that would cascade to a child with no receipt:
     `documents_retired` has no foreign key to `documents` (its two reference `content_items` and
     `corpus_migrations`), so the 36 document deletes are not refused by it; a later migration
     that deletes a `content_items` row would be, and would have to delete the marker through
     `ctx.rows` first. `PROJECTED_RECEIPTS` holds `embeddings` only, so the marker's receipts keep
     the whole row (`retired_at` included); the undo of an insert deletes by key.
- **A control: 0084 applied on a database at corpus_0037** (no `documents_retired`). Predicted: the
  apply raises at the first `ctx.rows.insert("documents_retired", ...)` (the table does not
  exist), the transaction rolls back, 0 receipts, `corpus_revision` +0, 0 markers (the table is
  absent), `documents` and `segments` digests equal before and after; the run is recorded `failed`.
- **Spot checks, evidence of each.** None is clone-measured; the clone's drills are (i) and (l)
  only. All five are dev-database unit tests, and 4 and the raw-and-cleaned part of 5 are tests
  that exist today:
  1. a news item with a cleaned file: unit test only, not yet written;
  2. `article`/`cleaned` with a `(transcript, cleaned)` marker: unit test only, not yet written;
  3. the raw write of a listed item through `sync_documents`: the integer is 1 (raw documents
     written); the cleaned skip (1) and the counter (1) are as in revision 4; unit test only, not
     yet written (through `sync_rows` on the clone the `RowRefused` guard refuses first, which is
     drill (l));
  4. an unlisted item with a cleaned file: unit test only, exists
     (`test_a_retired_variant_stays_out_whatever_the_file_holds_and_another_item_is_free`);
  5. the importer: unit test only, exists for raw and cleaned
     (`test_the_importer_skips_a_retired_variant_only_and_logs_it`), the three-file case not yet
     written.

### Revision 6: the blind reader's third round (record only; no code, test or database touched)

Dated: 2026-12-19T19:06Z

Written after the code (`35ec5740f`, `9d7b75518`). Predictions, none run.

- **The isolating row runs on all 6 drill-(i) items, before the drill, and decides it.** For each
  of the 6 (`3e537123`, `4f95e928`, `5e9b28ec`, `8476d0dc`, `994123ec`, `6e2afd94`'s second
  metadata file): a `no_files` `sync_rows`, reading the item's `content_items` columns, the
  source's `updated_at` and `corpus_revision` before and after, and `upsert_item`'s `changes`
  dict. The row holds for an item when `corpus_revision` is +1, its `updated_at` moved and
  `changes` is non-empty. If it holds on all 6, drill (i) is +6 and 6 of 6. If it holds on none,
  drill (i) is +0 and 0 of 6. A split is a MISS and names the items on each side. If the row fails
  for an item with `changes` empty but a column or the revision moving, the record names the other
  writer (`write_kg`, `write_flags`, `write_bridge`, `merge_source` or the sidecars) from that
  measurement, and the record reopens before the drill is run: nothing is read from a drill that
  follows an unexplained row.
- **§7's "Predicted (§4)" cell** for the `check-corpus` result set reads "40 checks"; it now says
  so, with "§4 read 40 then; corrected to 36 in revision 5". The MISSED line is unchanged.
- **The corpus_0037 control's failure shape is a raw database error, accepted.** Applying 0084 on
  a database at corpus_0037 raises `UndefinedTable` from the first marker insert, not a named
  refusal, and the transaction rolls back; it is the same class as the pre-existing-marker case
  (`IntegrityError` on `documents_retired_pkey`), whose shape database accepted. No precheck is
  added. Step 0 of the lock sheet (revision 4, "Lock order") is what prevents it.

### Revision 7: the isolating row runs on its own copy (record only)

Dated: 2026-12-19T19:09Z

Corrected 19:09Z: the 19:08Z text said drill (i) runs on `rhx_clone_m0084`, "whose 6 items no
isolating sync has touched". That was false: §7 had already synced them there.

The isolating row is a sync that writes: after it, an item's stored columns equal its metadata,
so a drill (i) on the same rows would move nothing and read +0 even when the cause is the
non-document write. The §7 clone cannot serve: its 41-call no-file drill and its drill (i)
already synced these items (§7, revision 2 to 2,292). So the step-7 re-measure of revision 3
runs on a clone freshly made from rhx (after 0081), brought to corpus_0038, with the 0084 apply
of the revision 3 code and no sync of any of the 6 items. The isolating row runs on its own
`CREATE DATABASE … TEMPLATE` copy of that fresh clone, made after the apply and before any
drill, and dropped after the row is read. Drill (i) runs on the fresh clone itself. Revision 6's
tie holds unchanged: all 6 hold means drill (i) is +6 and 6 of 6; none means +0 and 0 of 6; a
split is a MISS.

### Revision 8: the lock chain on rhx (database's ruling, step-8 condition 3)

Dated: 2026-12-19T21:49Z

Written after the step-7 re-measure (gate report `measured_at` 2026-12-19T20:16:46Z) and before
0084 is merged into the lock or applied there. The lock merge re-commits 0084's code, so the
change-gate hook treats it as a revision; this is that revision's prediction.

**Where.** The lock rehearsal's chain on rhx `closelistening`. 0082 is already applied there
(2026-12-19, runs 76 to 78; `corpus_revision` 2239). Then 0083, then 0084, each run, verified, and
followed by `check-corpus`. 0083's 8 items and 0084's 36 share none by name. 0083's gate on that
state reproduced every one of its integers (rolled back, `~/.cache/ptg/m/0083/rhx/0083.gate.rhx.json`).

**The code that runs is not only the measured code.** The lock merge has one conflict resolved by
hand, in the shared undo (`upgrade/rows.py`, `undo_migration`). The lock's
`_drop_projection_builds` (it deletes every projections build, a write) and 0084's collision
pre-check (`UndoRefused` before any write) meet at the same place. Resolved so that the pre-check
runs first and the projection drop after it. That changes the order of the shared undo for every
migration: an undo that would collide now refuses before the projections are dropped, where on
the lock it would have dropped them first. On an undo that does not collide, the order changes
nothing that is written. 0084's own code (`code_digest` 60d9c83d…8535) is unchanged by the
merge; the undo it calls is.

**Predicted for 0084 in the chain**, as deltas from the state 0083 leaves:

- receipts 3,803: segments 3,731, documents 36, documents_retired 36; per item segments + 2;
- markers 0 before, 36 after;
- `corpus_revision` +1;
- `rows_changed_by_table` {segments 3,731, documents 36, documents_retired 36};
- verify ok;
- schema head `corpus_0038_documents_retired` before 0084 runs (step 0 of the lock brings it).

**check-corpus on the lock** has 37 checks, not 36: the base's 34, the twin's 1, and 0084's 2
(`cleaned_documents_stay_deleted`, `retired_series_have_no_document`). After 0082 on rhx the
failing set is `natural_id_refs` 377 (cause traced in §7). After 0083 and after 0084 it must
equal that set, with 0084's two checks at 0.

**The undo in the chain.** If the chain undoes 0084, the order above is what runs: the collision
pre-check finds 0 collisions (no cleaned document of the 36 is re-created on rhx; drill (i) was on
the clone), then the projections are dropped and rebuilt, then 3,803 receipts restore.

**The stop rule.** Any difference from these numbers, in 0083's step or 0084's, stops the chain
before the next step and reopens this §4. A difference is a MISS, not a pass.

### Revision 9: the blind reader's changes to revision 8

Dated: 2026-12-19T21:52Z

Written after revision 8 and before any run of the merged code. Where it and revision 8 differ,
this one holds.

**1. The undo-order change, measured before the chain, on `rhx_clone_m0084b`** (0084 applied,
`corpus_revision` 2248, 36 markers; one projections build, id 27, published, read as corpus_ro
2026-12-19), with the lock's merged code (the lock tree with 0084 merged, the conflict resolved
as revision 8 says). 0 migrator sessions are checked before each step.

- (a) A colliding undo. First a cleaned transcript document is inserted for one listed item, the
  first in the list's order, with the listed sha, so the undo's restore of its deleted series
  root would collide. Its marker row is removed for this, in the same committed setup, and both
  are put back after. Then `upgrade undo --migration 0084_cleaned_documents_deleted` runs.
  Predicted: `UndoRefused` naming that item. 0 rows written by the undo: receipts, markers,
  `corpus_revision` and the segments and documents digests equal before and after the undo.
  `projection_builds` stays 1 row, id 27, published. On the lock's code before the merge the
  projections build would have been dropped before the refusal, inside the undo's transaction.
  That transaction rolls back either way, so the difference is not visible in committed rows, and
  this measurement cannot tell the two orders apart by rows alone. What it can fail on is any
  committed write.
- (b) A non-colliding undo, after (a)'s setup is removed: receipts restored 3,803 (segments 3,731,
  documents 36, documents_retired 36), 0 kept; markers 36 to 0; `corpus_revision` +1 (2248 to
  2249). `projection_builds` goes from 1 row (id 27) to 1 row with a new id, published; the undo's
  result names `"projections": {"dropped": [27], "built": <new id>}`. Then a re-apply: 3,803
  receipts, markers 36, `corpus_revision` +1. The segments and documents digests after the undo
  equal the clone's start of step 3 (before run 82's apply).
- (c) A test on the dev database, in the merged tree's undo test files: a colliding undo with a
  projections build present raises `UndoRefused`, and the build's row is still there after
  (`projection_builds` count 1 before and after). It fails on the lock's pre-merge order only if
  the drop is visible to the test's read, which it is when the test reads inside the same
  connection before the rollback. Red against the pre-merge order is the evidence that it can
  fail; if it cannot be made red, the record says so.

**Which undos go through the changed order:** every rows migration's undo. `undo_migration` is
shared. It changes the outcome only for an undo whose receipts hold a deleted row (`after` JSON
null) whose restore would collide on a unique key. For every other undo the pre-check finds
nothing and the projections drop runs as before.

**2. The undo's integers in the chain**, if the chain undoes 0084: receipts restored 3,803, 0
kept; markers 36 to 0; `corpus_revision` +1; `projection_builds` 1 row to 1 row with a new id;
check-corpus' failing set back to the one after 0083.

**3. `natural_id_refs` 377.** An observed state on rhx after 0082. Its 363 are 0074's and its 14
are 0082's deletes, each tied to one 0082 receipt: §7, "Revision 3 re-measured on
`rhx_clone_m0084b`", and the query `~/.cache/ptg/m/0084/rhx/b/natural_id_refs_14.sql`. "Cause
traced in §7" in revision 8 means that section, not the earlier 363 one.

**4. Statements revision 8 took from outside this record:**

- 0083's gate after 0082: file `~/.cache/ptg/m/0083/rhx/0083.gate.rhx.json`, output
  `"rows_changed_by_table": {"content_items": 8, "search_chunks": 240, "segments": 4866}`,
  `"refused": 0`, verify ok. Not re-verified here.
- "share none by name": `comm -12` of the two lists' items on the lock tree. 0083 vs 0084 printed
  nothing; 0082 vs 0083 printed `ad9a591b-…`. Not re-verified here.
- "no cleaned document of the 36 is re-created on rhx": not verified on rhx. The chain's
  check-corpus check `retired_series_have_no_document` (0 required) is what tests it.
- The digest: `60d9c83de5171568d16a1da9ce005cd2aea20d2174e38cade4a12ffed00a8535`, from
  `outcome_hook.migration_digest(CleanedDocumentsDeletedMigration())` on the merged tree, to be
  computed before the merge commit. It must equal the gate report's `code_digest`.

**5. Terms.** "The twin" is the twin repair: Common `fix/fresh-twin-named-after-publish` and
Public `fix/fresh-twin-public-redo`, accepted by the operator into batch 3. Its Public half adds
one check-corpus check. 0083's step is judged by 0083's own record
(`docs/wip/changes/0083_segment_speakers_by_stored_label.md`, §4 and §7): segments 4,866,
search_chunks 240, content_items 8, 5,114 receipts, per item 733, 435, 1,490, 287, 1,263, 349,
406, 151; `corpus_revision` +1.

### Revision 10: check-corpus' failing set per chain step (database's ruling, 2026-12-19)

Dated: 2026-12-19T22:16Z

Written after the merged-tree measure in §7 ("Revision 9, measured on the merged tree") and before
the chain. Where it differs from revision 8's check-corpus paragraph and from condition 2 of the
acceptance of revisions 8 and 9, this one holds. No 0084 count, refusal shape or receipt total
changes.

**The MISS it answers.** On the lock's code, `rhx_clone_m0084b` fails two checks, not one:
`natural_id_refs` 377 and `gi_labelled_segments_unnamed_for_a_shared_canonical` 3, the same after
0084's undo and after its re-apply. Revision 8 predicted `natural_id_refs` alone. The 3 are the
twin repair's check reading the three known twins: items 2780 ("Yushan"), 3581 ("Amanda
Aronczyk") and 3609 ("Jeff Guo"). Their ids were one canonical before the identity step, so the
pipeline repair does not select them; 0083 names them (database, citing the twin record's
Revisions 8 and 10). The twin record does not predict a check-corpus count in those words: the
3 and the 0 below are database's reading of it, not a number that record states.

**Predicted failing set of check-corpus (37 checks) at each step of the chain on rhx
`closelistening`:**

1. Before 0083: {`natural_id_refs` 377, `gi_labelled_segments_unnamed_for_a_shared_canonical` 3}.
2. After 0083: {`natural_id_refs` 377}. The twin check goes to 0: 0083 names the three twins'
   segments.
3. After 0084: {`natural_id_refs` 377}. `cleaned_documents_stay_deleted` and
   `retired_series_have_no_document` are 0.

Each is a stop gate: a failing set other than the one stated stops the chain before the next step,
and reopens this §4.

## 5. Acceptance

A fresh reader (2026-12-19, read-only on c_rc_walk and the snapshot files) read revision 1 of §1 to
§4. Its evidence files are `r84_cmp.txt` (per metadata file and variant, SAME or DIFF of the
snapshot file's sha256 against the row's) and `r84_rows.txt` (the rows' shas); its verdict text
reached the builder through the coordinator's message, not as a file, so what is quoted here is
that message's content, and every number it carried was derived again by the builder (the
`sha256sum` comparison, the lists' overlap, `corpus_revision`, the issue). The reader's rows, and
what revision 2 did with each; none removed:

1. Two variants of the prediction until the stamp is ruled. Done: §4's table, Variant S 3,803
   receipts, 36 stamped, segments + 2 per item; Variant N 3,767, 0, segments + 1.
2. The 36 keep `has_transcript` and `served`. Done: §4 must not move; `must_not_move.sql`.
3. The two unlisted items keep their cleaned document and `updated_at`. Done.
4. `corpus_revision` +1 on the apply and +1 on the undo (`rows.py:1070`, `:1361`). Done: 729, 730,
   731.
5. The index staleness as a number under each variant. Done: S moves `newest` and puts 36 items
   past today's newest; N moves nothing; a reindex re-embeds 0 episodes either way.
6. Lock order 0082, 0083, then 0084; undo order 0084 before 0072 and 0080. Done; the overlap grep
   is 0 of 36 for both lists.
7. A verify rule for a re-created cleaned document. Done: §4, `RECREATED` and `REGRESSION`; no
   code.
8. Spot check (i) names the 6 items where the re-sync guard does not fire. Done, and the 6 are
   re-derived: `3e537123`, `4f95e928`, `5e9b28ec`, `8476d0dc`, `994123ec`, `6e2afd94` (second
   metadata file).
9. Spot check (a) adds the two unlisted items. Done.
10. A `sync_rows` drill for each of the 6 and for all 36. Done: (i) and (l).

**The stamp question (ruled: variant N, database's ruling, 2026-12-19, quoted in the migration
module's docstring as "No stamp: `content_items.updated_at` is not written"; what follows is the
question as it stood at revision 2).** Variant S writes `content_items.updated_at`
of the 36 items (the pattern of 0072, 0073, 0080, 0081, 0082 and 0083); variant N does not.
The reader recommends **N**, for two reasons, both checked in code by the builder:

- the stamp moves the search index's staleness input (`intents.index_source_state` `newest`), so
  `index_staleness` can set `reindex_recommended` (36 items past today's newest) for a change
  that re-embeds 0 episodes: a recommendation to rebuild an index that nothing in it changed
  (§4, row "index staleness input");
- the stamp is a receipted row whose after-image holds the apply's `updated_at`, so any later
  restamp of one of the 36 items (a sync's `stamp_item`, which writes no receipt, or a later
  migration) makes the undo refuse for all 36 (`UndoRefused`, path B, §3). Without it the undo
  of N has one way not to run (path A), with it two.

Against N, as the builder reads it: a reader that keys a cache on `updated_at` does not see the
36 items change. The only served change is a `.cleaned.txt` request that now 404s; the catalog row
and `has_transcript` do not change. I did not trace whether any cache (the server's
`catalog_cache`, Player, Studio) is keyed on `updated_at` for a response that includes the
cleaned text, so N may lose a cache signal I did not look for; the only request class that
changes is the `.cleaned.*` one, which §3 found no client asking for. My call is N; the ruling
is the operator's.

The builder adds to this reader's rows from its own reading: the tracker (#2294, §1), the guard's
four conditions and the importer's lack of one (§3), path A and path B (§3), and 0082 as the
precedent for the segments half only (§3).

### Acceptance of revisions 3 to 7

Dated: 2026-12-19T19:09Z

Read 2026-12-19 by a fresh, blind agent (a reviewer subagent on the sonnet tier, never the
builder), one reader resumed across five rounds: on revision 3, then after revisions 4, 5, 6 and
7. Blind scope each time: this record, `docs/guides/CORPUS_CHANGE_METHOD.md`, and only the
`_DATED_AT` pattern of `src/podcast_scraper/quality/change_gate.py`. It opened no other src, no
tests, no git diff or log, no migration module, no other record and no database, and it produced
no numbers. An earlier reader of revision 3 had read the code before the blind rule reached it;
its prediction verdict was not counted. Revisions accepted: 3 (the `documents_retired` marker,
corpus_0038, the marker writes and the writer refusal; Dated 18:16Z, with the 18:50Z addition), 4
(19:01Z), 5 (19:05Z), 6 (19:06Z) and 7 (19:09Z). The reader's verdict after revision 7: ACCEPT.
Revisions 3 to 7 were written after the code of revision 3 (commits `35ec5740f` and `9d7b75518`),
except the 18:16Z block; the reader judged them as predictions of runs not yet made.

MISSED: step 5's acceptance of revision 3 came after its module edit. The coordinator's
instruction to the builder was ambiguous ("implement it" beside "write the prediction first"),
and the change-gate hook did not stop the edit because no gate report existed yet. Database's
ruling, 2026-12-19: additions to a prediction count as changes, so the code was written against
an incomplete prediction. The code is set aside on local branch
`saved/m0084-code-before-acceptance` (`35ec5740f`, `9d7b75518`), and the module edit is redone
from `44d92bb4d` after this acceptance, the tests first and red against the pre-change code. This
line goes to the operator in database's report.

Conditions for step 8, each checked against the gate report and the clone runs by integer:

1. Receipts 3,803 (segments 3,731, documents 36, documents_retired 36), per item segments + 2.
   documents_retired rows 0, 36, 0, 36 across the apply, the undo and the re-apply.
   `corpus_revision` +1 on the apply, the undo and the re-apply, and +0 on the corpus_0038
   upgrade, a dry run, a refused run, the pre-existing-marker control and the corpus_0037
   control. Alembic head and `schema_history` 37 to 38. check-corpus 36 checks, with rhx's
   registry 1 FAIL (`natural_id_refs` 363). The gate report's `rows_changed_by_table` equals
   {documents 36, documents_retired 36, segments 3,731}.
2. Drill (i) is binary: +6 and 6 of 6 items stamped, or +0 and 0 of 6. A delta of 1 to 5, or a
   split among the 6, is a MISS that reopens the record. The step-7 re-measure runs on a clone
   freshly made from rhx after 0081, brought to corpus_0038, with the 0084 apply of the revision
   3 code and no sync of any of the 6 items. The isolating row runs first on all 6 items, on its
   own `CREATE DATABASE … TEMPLATE` copy of that clone, made after the apply and before any drill
   and dropped after it is read; its result decides which side drill (i) must land on. Drill (i)
   runs on the fresh clone itself. Drill (i) writes 0 documents and 0 segments,
   `OUTCOMES["retired_document"]` is 6 and `IMPORT_OUTCOMES` 0, drill (l) is 0 and 0, and the ad
   maps and word timings of the 6 items are unchanged.
3. The refusal-shape checks (a news item, article/cleaned, the raw write of a listed item,
   unlisted items, the importer) are dev-database unit tests; those recorded as not yet written
   exist and pass before step 8. The pre-existing-marker control (0 receipts, revision +0, 1
   marker row left) and the corpus_0037 control (raw `UndefinedTable` accepted, 0 receipts,
   revision +0, 0 markers) are run with the integers stated.
4. Spot checks (a) to (l) of §4 run as written, each able to fail.
5. §7's measured numbers are revision 2's (3,767 receipts, 35 checks, the §7 clone's drills) and
   are re-measured under revision 3's code on the fresh clone before step 8. They are not
   evidence for revision 3's totals.

Not accepted by this reader: anything about the code, the tests, prod, or the lock order of
corpus_0038 against 0082 and 0083.

### The fresh clone's state (database's ruling, 2026-12-19)

Dated: 2026-12-19T19:45Z

"rhx after 0081" no longer exists: 0082 was applied to rhx's `closelistening` on 2026-12-19
(runs 76 to 78). Database ruled the fresh clone is taken from rhx as it is, after 0081 and 0082,
which is the lock's order. Infra copied it as `rhx_clone_m0084b` (TEMPLATE of `closelistening`,
7,118 MB, 166 s, compose-api stopped for the copy window). Read on it before any write:
`corpus_revision` 2239, `corpus.alembic_version` `corpus_0037_segments_commercial`, the last two
ledger rows `0082_adfree_cut_on_rows` and `0081_bridge_ids_on_their_rows`, both `applied`, and
no sync of the 6 drill items. 0082's 263 items and 0084's 36 are disjoint (§4, the overlap grep,
0 of 36). No count, refusal shape or receipt total changes: every condition above is a delta
from the clone's own start values, which the measure reads first. Wherever condition 2 says "rhx
after 0081", read "rhx after 0081 and 0082". The old `rhx_clone_m0084` (the §7 clone) was
dropped on the operator's go, 2026-12-19.

### Acceptance of revisions 8 and 9 (the lock chain on rhx)

Dated: 2026-12-19T21:53Z

Read 2026-12-19 by the same fresh, blind agent as revisions 3 to 7 (a reviewer subagent on the
sonnet tier, never the builder, resumed for each round), twice: on revision 8, then on revision
9. Blind scope each time: this record, `docs/guides/CORPUS_CHANGE_METHOD.md` and only the
`_DATED_AT` pattern of `src/podcast_scraper/quality/change_gate.py`. It opened no other src, no
tests, no git diff or log, no migration module, no other record and no database, and it produced
no numbers.

Accepted:

- revision 8 (Dated 2026-12-19T21:49Z), the prediction for 0084 in the chain 0082 (applied), 0083,
  0084. It was written after the step-7 gate report (`measured_at` 2026-12-19T20:16:46Z) and before
  the apply there;
- revision 9 (Dated 2026-12-19T21:52Z), where it differs from revision 8.

The reader's verdict on revision 8 was ACCEPT WITH CHANGES (five changes); on revision 9, ACCEPT,
with condition 6.

Conditions for the chain and step 8:

1. 0084 in the chain, as deltas from the state 0083 leaves: receipts 3,803 (segments 3,731,
   documents 36, documents_retired 36), per item segments + 2; markers 0 to 36; `corpus_revision`
   +1; `rows_changed_by_table` {segments 3,731, documents 36, documents_retired 36}; verify ok;
   head `corpus_0038_documents_retired` before 0084 runs.
2. check-corpus has 37 checks (34 base, 1 twin, 2 of 0084's). After 0082, 0083 and 0084 the
   failing set is `natural_id_refs` 377 (363 of 0074's, 14 of 0082's), with
   `cleaned_documents_stay_deleted` and `retired_series_have_no_document` at 0.
3. 0083's step is judged by its own record: segments 4,866, search_chunks 240, content_items 8,
   5,114 receipts, `corpus_revision` +1.
4. The undo, if the chain undoes 0084: 3,803 receipts restored and 0 kept, markers 36 to 0,
   `corpus_revision` +1, `projection_builds` 1 row to 1 row with a new id, the failing set back to
   the one after 0083.
5. The undo-order measurements (a), (b) and (c) of revision 9 run on `rhx_clone_m0084b` and on the
   dev database before the chain, with the lock's merged code. The code digest of 0084 equals the
   gate report's `code_digest` (`60d9c83d…a8535`).
6. Measurement (a) cannot tell the two undo orders apart by committed rows: the undo's transaction
   rolls back either way. The order claim is therefore carried by (c). It must be recorded as run
   red against the pre-merge order (or the merge with the two steps swapped) and green against the
   merged order. Without that record the order claim is unmeasured, and the chain does not run on
   its strength. A statement-level log of the colliding undo, showing no delete of
   `projection_builds` before `UndoRefused`, is an acceptable second evidence.
7. Any difference from these numbers stops the chain before the next step and reopens §4. A
   difference is a MISS, not a pass.

Not accepted by this reader: the code, the tests, the prod state, the merge itself beyond (a) to
(c), and any statement the record labels "not re-verified here".

### Acceptance of revision 10 (check-corpus' failing set per chain step)

Dated: 2026-12-19T22:18Z

Read 2026-12-19 by the same fresh, blind agent as revisions 3 to 9 (a reviewer subagent on the
sonnet tier, never the builder, resumed for this round). Its blind scope was the same: this
record (the lock worktree's copy), `docs/guides/CORPUS_CHANGE_METHOD.md`, and only the
`_DATED_AT` pattern of `src/podcast_scraper/quality/change_gate.py`. It read no other src, no
tests, no git diff or log, and no database, and it produced no numbers. Verdict: ACCEPT.

Revision 10 (Dated 2026-12-19T22:16Z) was written after a MISS on the merged-tree measure. It
supersedes condition 2 of the acceptance of revisions 8 and 9, and revision 8's check-corpus
paragraph.

Condition: check-corpus (37 checks) fails exactly these sets, with 0084's two checks at 0:

- before 0083: {`natural_id_refs` 377, `gi_labelled_segments_unnamed_for_a_shared_canonical` 3};
- after 0083: {`natural_id_refs` 377};
- after 0084: {`natural_id_refs` 377}.

A failing set other than the stated one stops the chain before the next step and reopens §4. The
twin check's 3 and 0 are database's reading of the twin record, not a number that record states.
The 0 after 0083 is tested only by the chain's run. No 0084 count, refusal shape or receipt total
changes.

The reader's caveats:

- Step 1's set is predicted for rhx `closelistening` from the clone `rhx_clone_m0084b`. They are
  the same state (rhx after 0082), but they were not compared.
- The step-2 zero is not checked against 0083's list in this record. Checked by the coordinator
  after the read: 0083's list labels include "Yushan", "Amanda Aronczyk" and "Jeff Guo" (`jq -r
  '.entries[].label'` on the lock's list), the three twins.

## 6. Build

Revision 3 (the retired marker), built 2026-12-19, tests first:

- `corpus_0038_documents_retired` (`db/migrations_corpus/versions/`, `schema.py`
  `documents_retired`), expand-only. Like corpus_0035 to 0037 it has no record of its own: those
  were recorded by their commit message and the run sheet's step 0 (checked: `git show 93e005008`).
  Its shape is in `test_db_corpus.py` (columns, key, the two foreign keys, the checks, empty).
- `sync_documents` and `import_documents` skip a retired (item, kind, variant) and no other
  document (`importers/corpus_documents.py` `refuse_retired`: a warning naming item, kind, variant
  and the migration, no exception); `sync_documents` counts it in `OUTCOMES["retired_document"]`.
  The callers that pair files with documents (`write_modules`, `import_podcast_modules`) now get
  the files that have one.
- 0084 inserts the marker through `ctx.rows.insert` after each document delete, and verify reads
  the marker rows and their receipts.
- Red first: 10 new tests (5 integration: the marker's apply, receipts and order, re-apply, verify, the sync after the apply; 4 unit: the sync and importer
  skips, the strict-mode episode sync; 1 shape) and the updated head, history, table and receipt-count tests, failing for the missing table
  or marker, then green.

Timing, on an empty fixture database (the dev engine, a database made for the run and dropped
after; script `~/.cache/ptg/m/0084/rhx/timing_0038.py`, output
`~/.cache/ptg/m/0084/rhx/timing_0038.log`, the second of two runs, saved): the whole corpus history
to 0038 in 0.21 s; `schema_history` for corpus_0038 2 ms (corpus_0037 3 ms). The lookup, with 36
rows: the planner chose a sequential scan of the one page (`Execution Time: 0.007 ms`, 1 buffer);
0.045 ms per lookup round trip on a local connection, 20,000 lookups. The first run (not saved)
read 0.238 s, 4 ms, 0.009 ms and 0.054 ms, so the figures vary by about a factor of two between
runs. At 36 rows the primary key is not what runs; the key is what an enlarged table would use.
Not measured on prod's size.

## 7. Measure

Measured 2026-12-19 on `rhx_clone_m0084`: a TEMPLATE copy of rhx's `closelistening` after 0081
(prod restore 2026-12-19T07:24Z of prod 2026-12-18; 0068 and 0070-0081 applied), as migrator.
The apply, undo and re-apply ran on the clone only. Outputs are under
`~/.cache/ptg/m/0084/rhx/` (not in the repository). The list's 36 cleaned documents were read on
this base before the run: `listed 36, sha_equal 36, no_cleaned 0` (the coordinator's read-only
check, 2026-12-19), so the list's `measured_on` now names rhx after 0081, not `c_rc_walk`.

The prediction in §4 is **not changed**. It was written on `c_rc_walk`, whose absolute numbers
differ from rhx's (8,186 items, not 6,876), so each absolute number of §4 that is a corpus-wide
count carries a `MISSED:` line below with its measured value and the delta, which is the
prediction's content and held.

**How 0084 ran alone.** It is not in the registry (batch 3 registers at the lock, as 0081 and
0083), so `upgrade run --database` answered `Up to date — no pending migration on rows.`, exit 0.
Selecting it needs a registry edit, and `prepare_regime` refuses it before this measure because
the outcome file it reads is written after step 7 (`OUTCOME HOOK: no shipped outcome`, exit 3,
`dry_attempt1_with_regime.log`). The runs below call the CLI's own functions for the one
migration, as `_cmd_run_rows` and `_cmd_undo` do with `pending` fixed to `[0084]`
(`run_migration(..., regime=None)`, `undo_migration`, the CLI's `_rows_call` for the exit codes
and `_print_rows_outcome`): the way 0083's record ran. `check-corpus` is the CLI itself
(`python -m podcast_scraper.cli db check-corpus`). No code changed for the measure.

**Commands and exits** (run ids are the ledger's):

| Step | Result |
| --- | --- |
| gate report (`rows.gate_report`, rolled back) | `computed_class: full`, `segments` 3,731 and `documents` 36 written, verify ok; the clone's state unchanged |
| dry run | run 74, `dry_run`, ok, 3,767 receipts, 36 items, exit 0; state, revision (2,236), ledger and the 35 check results unchanged |
| apply | run 75, `apply`, ok, 3,767 receipts, 36 items, verify ok, exit 0; revision 2,237 |
| `db check-corpus` after the apply | 33 PASS, 2 FAIL (`natural_id_refs` 363, `news_publisher_ids` 3,897 with the tree's example registry; that one passes with rhx's, see "check-corpus, traced"), exit 1; the same two, with the same counts, fail before the apply |
| second apply | the CLI answers `Up to date`, exit 0; `run_migration` on the applied ledger: `Refused: 0084_cleaned_documents_deleted is applied already`, exit 1, receipts 3,767 and revision 2,237 unchanged |
| undo dry run | run 78, ok, 3,767 receipts, 36 items, exit 0; state unchanged |
| undo | run 79, `undo`, ok, 3,767 receipts, 36 items, exit 0; revision 2,238, ledger `undone` |
| negative controls, on the undone clone | 12 of 12 refused or parser-refused with 0 rows written, each restored (table below) |
| re-apply | run 102, ok, 3,767 receipts, 36 items, verify ok, exit 0; revision 2,239 |
| second apply after the re-apply | `Refused: ... is applied already`, exit 1 |
| `db check-corpus`, final state | 33 PASS, 2 FAIL (the same two), exit 1 |

**Predicted against measured** (variant N, the ruling; variant S is not chosen and was not run):

| Number | Predicted (§4) | Measured | |
| --- | --- | --- | --- |
| list entries | 36 | 36 | equal |
| `documents` deleted | 36 | 36 (36 receipts) | equal |
| `segments` deleted | 3,731 | 3,731 (3,731 receipts) | equal |
| receipts | ~~3,767~~ (struck: revision 2's prediction, superseded by revision 3's 3,803) | 3,767 (run 75 and run 102 each; `segments` 3,731 + `documents` 36; none on any other table) | equal |
| receipts per item | the item's segments + 1 | 36 of 36 items; `6e09d5ae` 4, `aebd96be` 184 | equal |
| items stamped (`content_items.updated_at`) | 0 | 0 (the 36 items' `content_items` digest is equal before and after) | equal |
| rows changed in any table other than `segments`, `documents` | 0 | 0: digests of `content_items` (36 and the other 8,150), `documents` and `segments` of every other item, the 36 items' raw and adfree documents and segments, `search_chunks`, `evidence`, `insights`, `item_sidecars`, `embeddings` are equal before and after | equal |
| rows deleted from `evidence`, `insights`, `search_chunks`, `podcast_ad_maps`, `podcast_word_timings`, `embeddings` | 0 each | 0 each (`keyed_rows.sql` after the apply: 0 on every table) | equal |
| entries refused | 0 | 0 | equal |
| text bytes held by the delete receipts | 1,462,064 | 1,462,064 (`octet_length`; 1,455,453 characters) | equal |
| the 36 items' raw / adfree documents; segments | 36 / 36; 24,608 / 24,598 | 36 / 36; 24,608 / 24,598, before and after | equal |
| the 36 items' `has_transcript`; `served` | 36 of 36; 36 of 36 | 36 of 36 and 36 of 36, `withheld` 0, `unusable` 0, before and after | equal |
| the two unlisted items: document ids, versions, segments | 2084 v2 43; 9860 v1 1 | 2084 v2 43; 9860 v1 1, before and after | equal |
| cleaned transcript documents, corpus-wide | 3,844 to 3,808 | 3,960 to 3,924 | delta -36 equal; MISSED (absolute) |
| cleaned transcript segments, corpus-wide | 465,041 to 461,310 | 478,617 to 474,886 | delta -3,731 equal; MISSED (absolute) |
| items with a cleaned transcript document | 3,844 to 3,808 | 3,960 to 3,924 | delta -36 equal; MISSED (absolute) |
| cleaned article documents / segments | 2,501 / 75,413, unchanged | 3,441 / 105,648, unchanged | MISSED (absolute) |
| `content_items`; `search_chunks`; `evidence`; `insights`; `embeddings` | 6,876; 132,005; 333,882; 171,691; 769,483, unchanged | 8,186; 135,557; 344,580; 177,084; 793,649, unchanged | MISSED (absolute) |
| `corpus_revision` | 729; 730 after the apply; 731 after an undo | 2,236; 2,237; 2,238 (2,239 after the re-apply); a dry run, a refused run and 12 controls moved it 0 | +1 and +1 equal; MISSED (absolute) |
| index staleness input `newest` | 2026-12-18 19:38:55 UTC, 12 items carry it; N: unchanged | 2026-12-19 14:09:22.529859 UTC, 58 of 3,958 served podcast items carry it; unchanged by the apply (the counts are equal) | unchanged equal; MISSED (absolute) |
| the two unlisted items' `updated_at` | 2026-12-12 07:51:11.551582 UTC, unchanged | 2026-12-19 12:20:59.050625 UTC, unchanged | unchanged equal; MISSED (absolute) |
| a second apply | refused by rule 1, 0 receipts | refused by the ledger (`applied already`) before any rule ran, 0 receipts | MISSED (reason) |
| `.cleaned.txt` and `.cleaned.segments.json`, the 36 items, after | 404 `File not found.`, 72 requests | `rows_text_file` answers `None` for 72 of 72 | equal |
| the same two names for the two unlisted items | "still answer", 4 requests | 2 of 4 answer (`.cleaned.txt`), before and after; `.cleaned.segments.json` answers `None` for both, before and after | MISSED |
| the 36 items' six names, before | 6 of 6 answer | 5 of 6: 36 of 36 `.cleaned.txt` answer, 0 of 36 `.cleaned.segments.json` (it answers `None` before the apply too) | MISSED |
| the other four names, 36 items and 2 unlisted | byte-identical | 144 of 144 and 8 of 8 have the same sha256 and length before and after | equal |
| `check-corpus` result set | equals the before set, "40 checks" (§4 read 40 then; corrected to 36 in revision 5) | 35 checks in this tree (with `cleaned_documents_stay_deleted`); failing before, after the apply and after the re-apply: `natural_id_refs` 363 and `news_publisher_ids` 3,897 (the example registry; passes with rhx's); the new check passes in each | set equal; MISSED (count of checks) |

MISSED: the absolute corpus-wide counts of §4 (cleaned transcript documents 3,844 to 3,808,
segments 465,041 to 461,310, items 3,844 to 3,808, cleaned article 2,501 / 75,413, `content_items`
6,876, `search_chunks` 132,005, `evidence` 333,882, `insights` 171,691, `embeddings` 769,483). The
base is rhx, not `c_rc_walk`; measured 3,960 to 3,924, 478,617 to 474,886, 3,960 to 3,924,
3,441 / 105,648, 8,186, 135,557, 344,580, 177,084, 793,649. The changes (-36, -3,731, 0 elsewhere)
are as predicted.

MISSED: `corpus_revision` 729, 730, 731. Measured 2,236, 2,237, 2,238 on rhx; +1 on the apply and
+1 on the undo as predicted.

MISSED: the index staleness input (2026-12-18 19:38:55 UTC, 12 items) and the two unlisted items'
`updated_at` (2026-12-12 07:51:11.551582 UTC). Measured 2026-12-19 14:09:22.529859 UTC (58 items)
and 2026-12-19 12:20:59.050625 UTC, on rhx's base; none moved by 0084 (equal before and after).

MISSED: "a second apply is refused by rule 1". The framework refuses it first, on the ledger
(`applied already`, exit 1), so rule 1 (no cleaned document for the item) is not what stops it on
an applied migration. Rule 1 on a missing cleaned document is exercised by no control here.

MISSED: "the 36 items' six names answer 6 of 6 before". `rows_text_file` answers `None` for
`<stem>.cleaned.segments.json` before the apply too (0 of 36; and for the two unlisted items), so
5 of 6 answered before, and the two unlisted items answer 2 of 4 names, not 4 of 4, before and
after. The after-state (72 of 72 `None` for the 36) and the unchanged four other names are as
predicted.

MISSED: "40 checks". `check-corpus` has 35 checks in this tree. The failing set is equal in every
state; the CLI exits 1 in all of them because two checks fail before 0084: `natural_id_refs` (real, traced to 0074) and `news_publisher_ids` (the example registry).

**Scripts.** The digests, counts, receipts shape, gate report and negative controls are this
directory's `measure_0084.py` functions, run one mode at a time (`snap`, `gate`, `receipts`,
`controls`) from a copy in `~/.cache/ptg/t` with the clone's URL passed by a wrapper that never
prints it; the apply, undo and re-apply are `m84drive.py` there (the CLI functions named above);
spot check (a) is `spot_a_0084.py` unchanged but for a type annotation. The interpreter used
Common at `84647620` (the commit before `3c25ce42`, "Common answers public's adfree_cut_from_rows
hook"), because the rehearsal Common (`17beabf9`) builds `PipelineHooks(adfree_cut_from_rows=...)`
and this tree's `PipelineHooks` has no such field: `check-corpus` and `rows_text_file` load the
installed extensions and failed with `TypeError` on it.

**Must not move** (digests: order-free sum of `hashtextextended` over each
row's text, per scope; before, after the apply, after the undo, after the re-apply): equal before
and after the apply for `documents_kept_of_36` (72 rows), `segments_kept_of_36` (49,206),
`content_items_36` (36), `content_items_other` (8,150), `documents_other` (19,439),
`segments_other` (6,346,457), `search_chunks`, `evidence`, `insights`, `item_sidecars` (23,810),
`embeddings`, and the two unlisted items' rows; the 36 items' cleaned documents and segments go
from `36:...` and `3,731:...` to `0:0`. After the undo every digest is equal to the before-state
(18 state keys: 15 equal, 3 differ: the ledger status, the receipt count and `corpus_revision`),
and after the re-apply every key but the receipt count and the revision equals the first apply's.

**Receipts.** Per run (75 and 102): `segments` 3,731 and `documents` 36, no other table; per item
`seq` order is its segments, then its document (36 of 36, `segments_before_document_in_seq`);
one `documents` receipt per item (36 of 36). The undo restored, by sha256 of each row's jsonb
against its receipt's before-image: `segments` 3,731 of 3,731 and `documents` 36 of 36, and the
state equals the before-state.

**After the apply, SQL that shares nothing with the migration** (`cleaned_per_item.sql`,
`keyed_rows.sql`, `must_not_move.sql`): `cleaned_per_item.sql` returns 36 rows, none with a
document; `keyed_rows.sql` returns 0 documents, 0 segments and 0 in every keyed table for the 36;
`must_not_move.sql` returns 36 / 36 / 36 / 0 / 0 for the 36 items and the two unlisted items'
documents 2084 (v2, 43 segments) and 9860 (v1, 1 segment).

**Negative controls** (on the undone clone, each applied through `run_migration`, each break put
back, the state digests equal afterwards, `corpus_revision` 2,238 before and after, 0 rows
written): (b) an `evidence`, `insights`, `search_chunks`, `podcast_ad_maps` or
`podcast_word_timings` row on `08d037ad` refused naming the item and table (5 of 5); (c) an entry
removed, a 37th entry (`38c1d164`), one sha changed by one character refused as "not the shipped
list" (3 of 3), an entry repeated refused by the list parser; (g) a segment text edited (the
joined sha differs), a segment given a `speaker_id`, a second cleaned row superseding the listed
one (refused: "2 cleaned transcript documents, not exactly one") (3 of 3).

**Lock order** (§4): the 36 items share no natural id with 0082's shipped list (150 entries,
`feat/m0082-adfree-cut-on-rows`), with 0082's redo list for rhx (264 entries,
`~/.cache/ptg/t/0082_list_rhx.json`) or with 0083's (8 entries): 0 shared in each
(`overlap.log`). 0082 writes `segments` (delete, insert and update of the ad-free documents'
segments), `search_chunks`, `evidence`, `podcast_ad_maps`, `item_nodes`, `item_entities` and
`content_items.updated_at` of its items. 0083 writes `segments.speaker_id`,
`search_chunks.speakers` and `content_items.updated_at` of its 8 items. 0084 writes the cleaned
`documents` and their `segments` of its 36 items. No row of 0084 can be a row of either, and
0084's rules read only an item's cleaned document, its raw and adfree documents' presence, and
rows keyed to the cleaned document, none of which 0082 or 0083 writes for another item. 0082 and
0083 were not applied on the clone, so this is read from the lists and the migrations' code, not
from a run of the three in order.

**Three more controls** (second round, run by this directory's edited `measure_0084.py` in its
`undo` mode on the undone clone; 15 controls in all, each refused with 0 rows written, each break
put back, `state after the controls equals before: True`, revision 2,240 before and after;
`undo_mode/undo_mode.log`):

- (b) a transcript `embeddings` row: a `search_chunks` row and the `embeddings` row of its chunk on
  `08d037ad`'s cleaned document, refused as "1 search_chunks row(s) are on its cleaned document".
  The migration has no `embeddings` rule of its own (the table has no key to `documents`); an
  embedding of a chunk on the document implies the chunk row, which the `search_chunks` rule
  refuses. §4's "0 transcript `embeddings` whose chunk is on it" is held through that rule.
- (g) a listed item with no adfree document (its adfree document set to variant `en`, then set
  back): refused, "no adfree transcript document would be left".
- (g) a listed document superseded by a newer row **cannot be built** so that the count rule does
  not fire first. `documents_supersedes_fkey` is `(item_id, kind, variant, supersedes_id)`, so a
  row that supersedes the cleaned document is itself a cleaned transcript document of the item,
  and `_why_not` refuses at `len(cleaned) != 1` first ("2 cleaned transcript documents, not
  exactly one"). The two supersession branches after it were unreachable, and are removed from
  the module (a comment there says why); rule 1 is held by the count alone. The guarantee is
  tested where it lives: `test_the_documents_key_refuses_a_row_that_supersedes_a_cleaned_transcript_and_is_not_one`
  (a raw, an adfree and an article row superseding the cleaned document are each refused by
  `documents_supersedes_fkey`; the same row as a cleaned transcript is accepted and makes the
  count 2). The module edit was the coordinator's (the change-gate hook refused mine); the
  integration file has 33 tests passing. The control I ran is "a second cleaned row superseding
  the listed one".

**check-corpus, traced.**

- `natural_id_refs` 363: `orphans74.sql` on the clone returns `363|363|363` (quote embeddings
  with no evidence row; of those, deleted by 0074; evidence deleted by 0074, whose receipts store a
  delete as `after` = JSON null). The 363 orphans are exactly the evidence 0074 deleted. The run
  sheet's index step sweeps them (§4 step 1; 0074's record §10). 0084 does not touch them
  (`orphans74.log`).
- `news_publisher_ids` 3,897 comes from the registry source, not from the data. The check
  compares each news item's `publisher_id` with `publishers.load_registry()`, and the host run
  loaded `config/publishers.yaml` of this tree (`PODCAST_PUBLISHERS_FILE` unset, so
  `registry_path()` is `DEFAULT_PATH`): 4 example publishers (`org:example-*`). rhx serves
  `/work/infra/rhx/corpus/publishers.yaml`, 21 publishers. With
  `PODCAST_PUBLISHERS_FILE=/work/infra/rhx/corpus/publishers.yaml`, `db check-corpus --only
  news_publisher_ids` prints `PASS news_publisher_ids` / `CHECK-CORPUS: PASS`, exit 0, on the
  re-applied clone (`news_publisher_ids_rhx_registry.log`; the first lines of that file are an
  attempt that failed on the `migrator` role's connection limit). The 3,897 in every table above
  is the example registry's count; with rhx's registry the failing set is `natural_id_refs` 363
  alone (`measure_0084_snap_final_reapplied.json`), the same before and after 0084.

**The check refuses the example registry.** `db check-corpus` is run with the registry the corpus
is served with (`PODCAST_PUBLISHERS_FILE`; for rhx `/work/infra/rhx/corpus/publishers.yaml`).
`news_publisher_ids` now refuses to run, with `CheckRefused` naming `PODCAST_PUBLISHERS_FILE` and
the file it loaded (exit 1, no traceback), when the registry is the shipped example one (empty, or
only `org:example-*` ids) and the corpus has news items with a `publisher_id`. Tests
(`test_db_check_corpus.py`, red first on the missing `CheckRefused`): the shipped registry with a
news item refuses; a registry of only example ids refuses and names its path; the example registry
with no news item runs; a real registry passes a known id and fails an unknown one; the CLI exits 1
with the message; the broken-row test now runs with a real registry.

**The `sync_rows` drills (i), (k), (l).** First attempt, on rhx's file-less corpus: a scratch copy
of rhx's corpus (`cp -a /work/infra/rhx/corpus ~/.cache/ptg/m/0084/corpus-copy`, 214 MB;
`sync_rows` was pointed at the copy only) holds no transcript text file (0 `.txt` among 28,657
json, 9,033 jsonl and 3 yaml). 41 of 41 calls returned `no_files` and wrote no document, but they
did write: `corpus_revision` 2,245 to 2,286 (+1 per call) and the 36 items' `content_items`
digest moved, with no receipt (`measure_0084_snap_after_drills.json` against
`measure_0084_snap_final_reapplied.json`): a sync of an item with no file still stamps the item and
advances the revision.

Second attempt, with files (operator's go for `drill_files_0084.py` on `rhx_clone_m0084` and the
copy only): `drill_files_0084.py` wrote, beside each of the 41 metadata files, `<stem>.txt`,
`<stem>.adfree.txt` and `<stem>.cleaned.txt` from the rows (the cleaned body joined from the
apply's segment receipts): `.adfree` 41 of 41 and `.cleaned` 41 of 41 equal the rows' sha256
(`drill_files.log`). **The stale files are a construction, not the real pre-0072 files**: the six
files of (i) hold the rows' bodies byte for byte, and each of the other 35 has its raw body ended
by one more newline. So (l) shows the guard on a body that differs from its row, not on real
stale prod files, which are not on this machine.

- **(l), the 35 files of the 30 other items** (`drill_l.log`): 35 of 35 `refused` by `RowRefused`
  ("its raw transcript would be replaced while its GI rows are kept (no GI file of this run's):
  its insights would lose their evidence", `corpus_writer.py:1127-1135`), 0 cleaned documents
  written, `cleaned_documents_stay_deleted` 0. The clone's state digests, counts and revision
  are equal before and after (`measure_0084_snap_after_drills.json` against
  `measure_0084_snap_after_drill_l.json`: 0 keys differ): the refusals wrote 0 rows.
- **(i), the six files** (`drill_i.log`): the guard does **not** refuse. 6 of 6 `written`: each
  of `3e537123`, `4f95e928`, `5e9b28ec`, `6e2afd94`, `8476d0dc`, `994123ec` has a cleaned
  transcript document again (version 1, `created`, the listed sha, a new `document_id`). The
  clone moved: revision 2,286 to 2,292, 6 cleaned documents and 658 segments back, the 36 items'
  `content_items` digest. `check-corpus` `cleaned_documents_stay_deleted` reports 6, naming 5 of
  them in its examples (it prints the first five; the log line is `6 [...]`). So the sync can
  recreate the cleaned document of these six, and the check that reports it is what stands
  between that and an unnoticed return; the lock-sheet rule (database's ruling (a): no `sync_rows`
  or import of the 36 items after 0084) was the rule that prevented it. Superseded by revision 3:
  the `documents_retired` marker stops the writers, so the rule no longer stands between the
  stale file and the rows.
- **(k), the undo after (i)** (`drill_k.log`, `undo --dry-run`): not the clean `UndoRefused` of
  §3 path A. The undo raised an unhandled `IntegrityError`, `UniqueViolation` on
  `documents_item_kind_variant_version_key`, key `(204, transcript, cleaned, 1)` already exists,
  from `_restore` (`rows.py:1271`, called at `:1340`), and the traceback ends the command. It is
  a dry run, so nothing was restored; the undo cannot run while a cleaned document is back, and it
  fails by a database error, not by a refusal that names the items. The `REGRESSION` /
  `RECREATED` classification of §4 does not exist in code.

**The undo refuses a restore that cannot land (fix for drill (k)).** `undo_migration` now checks,
before it writes (the dry run too), every deleted `documents` row against the rows that exist: a
row of the same item, kind and variant that holds `documents_item_kind_variant_version_key` (the
same version) or `documents_series_root_key` (both series roots) refuses the whole undo with
`UndoRefused`, one line per document naming the item (`rows.py`, `_restore_collision`). Tests, red
first on the raw `IntegrityError` the drill showed: a cleaned document back at the same version
and at version 2, each through `undo` and `undo --dry-run`, refuse naming the item and the key,
with the digest, receipts and revision unchanged (4 cases).

**`RECREATED` / `REGRESSION` (§4), in code.** `CleanedDocumentsDeletedMigration.classify_returned(conn)`
is read-only and silent until 0084 reads `applied`. For each expected item's cleaned transcript
document it answers `recreated` when the document is not one of the run's deleted documents,
was created after the run finished, holds the listed body, is version 1 and `created`; any other
cleaned document of an expected item is `regression`. `verify_rows` is unchanged (it runs only
inside the apply, where any such document fails). Tests, red first on the missing method: back
with the listed body is recreated; another body, version 2 and another change kind are each a
regression; the unlisted item's cleaned document is not classified; nothing before the apply or
right after it. It is not wired to `check-corpus` or to the undo's message (the undo refusal above
names the item and key).

**Lock order, 0082 and 0083.** "0082 and 0083 applied first is covered at C1, the in-order apply
on rhx": the read above is from the lists and the code, and the run of the three in order is C1's.

**Spot checks.** (a), (b) (all six cases, including the embeddings one), (c), (d), (e), (f), (g)
(all four cases that can be built), (j), and the drills (i), (k) and (l) ran as stated above; (h)
is prod's lock re-measure.

**State of the clone at the end.** After the second round it was re-applied (run 135, revision
2,245, `check-corpus` with rhx's registry failing `natural_id_refs` only; digest in
`measure_0084_snap_final_reapplied.json`); the drills then moved it (no-file drill: revision 2,286;
drill (i): 2,292, six cleaned documents back; 0084 still reads `applied`). It is a throwaway; the
apply, undo and re-apply evidence is from before the drills.

### Revision 3 re-measured on `rhx_clone_m0084b` (steps 1 to 5; steps 6 to 10 not run)

Measured 2026-12-19, 20:14Z to 20:25Z, code `91c8a289f` (record `10b219f12`), on the fresh clone
(rhx after 0081 and 0082). Outputs: `~/.cache/ptg/m/0084/rhx/b/` (one log per step, the snap JSONs
`measure_0084_snap<label>.json`, the gate report `0084_cleaned_documents_deleted.gate.json`).
Before each step that opened a migrator connection, `pg_stat_activity` showed 0 migrator sessions
(`migfree.sh`, read as `corpus_ro`). "Predicted" is §4 revision 3 to 7 and the acceptance's
conditions; every number is a delta from the clone's own start values unless it says absolute.

| Step | Predicted | Measured | |
| --- | --- | --- | --- |
| 1 start values | `corpus_revision` 2,239; head `corpus_0037_segments_commercial`; no sync of the 6 | revision 2,239; head `corpus_0037_segments_commercial`; `schema_history` 37 rows; ledger last `0082_adfree_cut_on_rows`, `0081_bridge_ids_on_their_rows`, `0080_host_names_guarded`, all `applied`; `documents_retired` absent; the 6 items' `updated_at` all 2026-12-19 12:20:59.050625+00; ad maps 1 each (6), word timings 0, 0, 1, 0, 0, 1 (2), documents 3 each, segments 975, 682, 2,324, 843, 931, 1,537; cleaned transcript documents 3,960 and segments 478,617 corpus-wide (`step1_start.log`) | equal |
| 2 `db upgrade --plane player` | head `corpus_0038_documents_retired`; `schema_history` +1; `corpus_revision` +0 | head 0038; 38 rows (+1); revision 2,239 (+0); `shared`, plane and `identity` "applied: nothing"; `schema_history` 15 ms for corpus_0038 (corpus_0037 took 1,053 ms on its own run); the command 2 s end to end; PEAK 0 in 9 samples (the DB window is shorter than the 0.2 s sample) (`step2_upgrade.log`, `step2_snap_after_upgrade.log`) | equal |
| 2 readiness | not predicted | `corpus_ro_engine()` refuses to start before the head: `DatabaseNotReady: schema 'corpus' is at revision corpus_0037_segments_commercial, behind head corpus_0038_documents_retired` (`spot_a_before.log`'s first attempt, overwritten by the run after the upgrade) | observed |
| 3 gate (`rows.gate_report`, rolled back) | class full; `rows_changed_by_table` {documents 36, documents_retired 36, segments 3,731}; verify ok | class full; {segments 3,731, documents 36, documents_retired 36}; verify "36 listed item(s) have no cleaned transcript document, keep their raw and adfree ones, 36 document and 3731 segment receipt(s), 36 series retired"; the clone's state unchanged after it (True); 28 s; PEAK 1 (`step3_gate.log`) | equal |
| 3 dry run | 3,803 receipts, 36 items, `corpus_revision` +0 | run 81, `dry_run`, ok, 3,803 receipts, 36 items; PEAK 1; the revision read 2,240 after the apply, so the dry run moved 0 (inferred, not read: no revision was read between the dry run and the apply; 2,239 after the upgrade, 2,240 after the apply) | equal |
| 3 apply | receipts 3,803 (segments 3,731, documents 36, documents_retired 36); markers 36; revision +1; per item segments + 2 | run 82, `apply`, ok, 3,803 receipts, 36 items, verify ok; by table {segments 3,731, documents_retired 36, documents 36}; markers 36; revision 2,239 to 2,240 (+1); per item segments + 2 in 36 of 36 (`6e09d5ae` 5, `aebd96be` 185); each item's receipts in the order segments, document, marker (36 of 36); the 36 marker receipts' before-image JSON null (36 of 36); PEAK 1 (`step3_apply.log`, `step3_receipts.log`) | equal |
| 3 what moved | cleaned documents and segments of the 36 only | cleaned transcript documents 3,960 to 3,924 (-36), segments 478,617 to 474,886 (-3,731), `documents` 19,547 to 19,511; of 18 digests 13 equal and 5 differ: `documents_cleaned_of_36` and `segments_cleaned_of_36` to `0:0`, `receipts_0084` 0 to 3,803, `revision`, `status`; the 6 items: documents 3 to 2, segments down by 131, 98, 128, 63, 91 and 147 (658), their `content_items` columns, `updated_at`, ad maps and word timings equal (`six_start_vs_reapply.log`) | equal |
| 4 undo (dry run, then run) | markers 0; revision +1; digests equal to before | run 84 dry, run 85 `undo`, 3,803 receipts, 36 items; the dry run's +0 is inferred, not read (revision 2,240 before the dry run and 2,241 after the undo, none between); markers 0; revision 2,240 to 2,241 (+1); 15 of 18 digests equal to the start's, the 3 that differ are `receipts_0084`, `revision` and `status` (`undone`); restored rows against the receipts' before-images by sha256: segments 3,731 of 3,731, documents 36 of 36 | equal |
| 4 re-apply | markers 36; revision +1 | run 86, ok, 3,803 receipts; markers 36; revision 2,241 to 2,242 (+1); state equal to the first apply's but `receipts_0084` 3,803 to 7,606 (cumulative over two applies) and the revision | equal |
| 5 `check-corpus` | 36 checks; 1 FAIL, `natural_id_refs` 363; the failing set equal before and after | 36 checks, 35 PASS, 1 FAIL: `natural_id_refs` **377**, exit 1, with rhx's registry; the same 377 after the upgrade, the apply, the undo and the re-apply (36 of 36 equal in each comparison); `cleaned_documents_stay_deleted` 0 and `retired_series_have_no_document` 0 in each | MISSED (absolute 363 vs 377, delta 0 holds) |
| 5 example registry | refuses | `db check-corpus` without `PODCAST_PUBLISHERS_FILE` prints the `news_publisher_ids` refusal and exits 1 | equal |
| (a) served names | the 2 cleaned names 404 for the 36, the other four byte-identical, the unlisted 2 unchanged | before: `.cleaned.txt` 36 of 36 answer, `.cleaned.segments.json` 0 of 36; after: 0 of 72; `.txt`, `.adfree.txt`, `.segments.json`, `.adfree.segments.json` 144 of 144 same body; the 2 unlisted: `.cleaned.txt` 2 of 2 same body | equal |
| (d), (f), (j) | the hash equal after the undo and after the second apply; the check set equal; receipts in seq order | as the rows above | equal |

MISSED: `natural_id_refs` is 377 on this clone, not 363. The delta, 0 across the apply, undo and
re-apply, is what §4 predicted. I did not trace the 14 extra refs, so I do not know what they are;
the §7 clone was a different snapshot (rhx after 0081), and that is a difference, not a cause I
have measured.

Cause of the 14, traced row by row (read-only, as `corpus_ro`, on rhx `closelistening`, not on
the clone, whose id list I did not read during the copy window; `closelistening` reads revision
2,239 and the same 377: quote 370, insight 5, transcript 2, against the earlier 363 quote
orphans; query `b/natural_id_refs_14.sql`): each of the 14 orphan `embeddings` rows (7 quote, 5
insight, 2 transcript) has an `after` = JSON null delete receipt of `0082_adfree_cut_on_rows`
(migration_id 58) for the evidence, insight or search chunk it names, and the other 363 are
0074's (printed on `closelistening`: `quote|0074_quotes_inside_one_turn|evidence|363`, from
`b/natural_id_refs_14.sql`'s first run; on the clone not printed, see below). The 14: evidence receipts at seq 54848, 54849, 54850, 54851, 54852, 140377,
280110 (`quote:da2981ca...`, `39cef625...`, `d0a0c666...`, `7158da48...`, `bdec6774...`,
`ce4e83fb...`, `217a323c...`); insights at 54845, 54846, 54847, 140376, 280109
(`insight:42801da5...`, `1c844ecf...`, `05b56424...`, `7660c305...`, `fc54e542...`); search chunks
at 16291 and 50937 (chunk ids 146968 and 255442). Each key has two receipt rows, runs 76 and 78 of
the same migration (for example evidence key 98271: receipts 3453567 and 3823500). Per the
coordinator, runs 76 and 78 were the 0082 apply and re-apply on rhx `closelistening` that day, with
run 77 the undo between them, so two delete receipts per key is expected (not read by me). So 0082's deletes leave the 14 orphan embeddings that 0084 does not
touch; the count of 363 predates 0082.

The 14 are 0082's deletes on this clone, left for the index step: `embeddings` is insert-only for
a migration, and 0082's record leaves its embeddings to the index step after the chain
(database, 2026-12-19). 0082's record names 5 insight embeddings and 1 chunk's, and no quote
embeddings; this clone shows 5 insight, 7 quote and 2 chunk. The difference is not traced here:
the 14 come from runs 76 and 78 on rhx `closelistening`, whose state may differ from 0082's §7
clone. For 0082's owner (Public): does the index step drop quote embeddings too? Read in code by
the coordinator, not run: the index step's sweep (`search/two_tier_rows.py:157-187`,
`_sweep_vectors`) deletes every vector of `BUILD_KINDS` and the build's model that no live key
names and that was stored before the build started. `BUILD_KINDS` (:107-109) includes `quote`,
`insight` and `transcript`. So a full index build of that model would drop all 14. The 363
older quote orphans (0074's) are still present on rhx, so no such sweep has run since 0074 there.
That is consistent with the code, not a test of it.

PEAK per run (the sampler reads `pg_stat_activity` as `corpus_ro` every 0.2 s; a heartbeat
connection shorter than that can be missed, and `run_migration` holds two): upgrade 0, snap 1,
gate 1, dry run 1, apply 1, undo dry run 1, undo 1, re-apply 1, receipts 0 and 1, spot (a) 2 and 2,
`db check-corpus` 4 (with rhx's registry) and 3 (the refused run): the sessions are named
`podcast-pipeline`, which is the CLI's own name; I did not verify that the extra ones are
parallel workers of one session (the migrator's limit is 2, `pg_roles`), and the twin's work on
rhx was running in parallel, so I cannot say they were all mine.

(Superseded by the next section: Infra made the copy and steps 6 to 10 ran.) Not run: steps 6 to
10. `CREATE DATABASE rhx_clone_m0084b_iso TEMPLATE rhx_clone_m0084b` as the
migrator: `ERROR:  permission denied to create database` (`b/step6_create_copy.log`). The copy,
which the isolating row and the pre-existing-marker control need, has to be made by Infra. Not
measured for that reason: the isolating row, the pre-existing-marker control, drills (i) and (l),
and spot checks (b), (c), (g), (i), (k) and (l). The clone at the end: 0084 `applied` (run 86),
`corpus_revision` 2,242, 36 markers, no sync of any of the 6 items, 0 migrator sessions of mine.

### Revision 3 re-measured on `rhx_clone_m0084b`, steps 6 to 10

Measured 2026-12-19, 20:35Z to 20:55Z, same code (`91c8a289f`), after Infra made
`rhx_clone_m0084b_iso` (TEMPLATE of the clone at revision 2,242, after the re-apply and before any
drill). Outputs in `~/.cache/ptg/m/0084/rhx/b/` (`step6_*` to `step10_*`, `iso_row.json`,
`drill_i.json`, `drill_l.json`). 0 migrator sessions before every step (`migfree.sh`). The copy
(`_iso`) took the isolating row and the controls; the clone took the drills.

| Step | Predicted | Measured | |
| --- | --- | --- | --- |
| 6 isolating row, `_iso`, `no_files` `sync_rows` of the 6 | per item `corpus_revision` +1, `updated_at` moved, `changes` non-empty; outcome `no_files` (decides drill (i)) | 6 of 6 `no_files`; revision 2,242 to 2,248, +1 per call; each item's `updated_at` moved (12:20:59 to 20:37:08); `sources.updated_at` moved for 0; `upsert_item`'s changed columns (a wrapper diffing the stored row around the real call): `type_attrs` for each of the 6; the columns that moved by the end of the call: `has_moments`, `type_attrs`, `updated_at` (`has_moments` is not in `upsert_item`'s `changes`; it moved by another writer in the same call, which I did not name) | equal: holds 6 of 6, so drill (i) must land on +6 and 6 of 6 |
| 8 drill (i), the clone, 6 files, `PODCAST_CORPUS_SERVED_FROM_ROWS=1` | `corpus_revision` +6 and 6 of 6 stamped; 0 documents and 0 segments written; `OUTCOMES["retired_document"]` 6; ad maps and word timings unchanged | revision 2,242 to 2,248 (+6); `updated_at` moved for 6 of 6 (no split); `documents` 19,511 to 19,511; the digests of every segment, document and `content_items` row outside the 36 equal; cleaned documents given back 0 of 6; `OUTCOMES` {"retired_document": 6, "unchanged": 6}; `IMPORT_OUTCOMES` {} ; ad maps 3,960 and word timings 2,756 before and after, and per item equal; `cleaned_documents_stay_deleted` 0; `check-corpus` 36 checks, `natural_id_refs` 377 only, equal before and after (`step8_*.log`) | equal |
| 9 drill (l), the clone, the 35 files of the 30 other items | 35 of 35 `refused` by `RowRefused`, 0 rows written, `OUTCOMES["retired_document"]` 0, `IMPORT_OUTCOMES` 0 | 35 of 35 `refused`; `OUTCOMES` {"refused": 35}; `IMPORT_OUTCOMES` {}; revision 2,248 before and after; `state` 18 of 18 and counts 14 of 14 equal; `cleaned_documents_stay_deleted` 0 | equal |
| 10 (b), five cases, `_iso` | each refuses, names the item and the table, 0 receipts | evidence, insights, search_chunks, podcast_ad_maps, podcast_word_timings: each "1 refusal(s), nothing written" naming `08d037ad-...` and the table; receipts 7,606 before and after (no new), revision 2,249 to 2,249, rows restored equal | equal |
| 10 (c), `_iso` | each refuses, 0 receipts | entry removed (35 of 36), a 37th (the unlisted item), one sha changed by one character: refused with the list's message, 0 new receipts, revision +0; an entry repeated: refused by the parser | equal |
| 10 (g), `_iso` | each refuses, 0 receipts | segment text edited, a segment given a `speaker_id`, a second cleaned row superseding the listed one (all in `step10_controls_iso.log`), and the listed item with no adfree document ("no adfree transcript document would be left", `step10_g_adfree.log`): 4 of 4 refused, 0 new receipts, revision +0; the fifth case (a listed document superseded by a newer row) cannot be built, as before | equal |
| pre-existing marker, `_iso` | the apply fails on `documents_retired_pkey`, 0 receipts, revision +0, 1 marker row left | `IntegrityError` `UniqueViolation` on `documents_retired_pkey`; markers 1 before and 1 after the failed apply; receipts 7,606 to 7,606; revision 2,249 to 2,249; the cleaned document of the item still present (1); the marker removed by hand afterwards (`step10_marker_control.log`) | equal |
| corpus_0037 control | `UndefinedTable`, 0 receipts, revision +0, 0 markers | not run on a database: unit test only, as the record says | not measured |
| 10 (i) | as drill (i) | as the drill (i) row | equal |
| 10 (k) | the recreated and regression classes are code, read-only | on the clone after drills (i) and (l): `classify_returned` recreated 0, regression 0; on `_iso` (applied, rolled back transaction): a cleaned document with the listed sha, version 1, `created`: recreated 1, regression 0; another sha: recreated 0, regression 1; nothing left (cleaned documents of the item 0). The sync cannot re-create a document under a marker, so the old path to this state (§7's drill) is closed by the markers, not by `classify_returned` | equal |
| 10 (l) | as drill (l) | as the drill (l) row | equal |

Corrections from the step-8 review (2026-12-19):

- The sampler's PEAK lines in `b/*.log` for the steps from `check-corpus` on print 0 (the
  `backend_type` filter); the `n=` lines in `b/migrator_peak2.log` (a copy of
  `~/.cache/ptg/t/migrator_peak2.log`) are the evidence. The steps 1 to 5 PEAK lines used the first
  sampler (`usename = 'migrator'`) and stand.
- (k): the first run crashed with `InvalidRequestError` (a `conn.begin()` after an autobegun read);
  the re-run after the fix is the one recorded (`b/step10_k.log` holds both).
- (b): the sixth case (a transcript `embeddings` row on a chunk of the cleaned document) was not
  re-run in steps 6 to 10; the five cases above were.
- (e): re-compared by digest only (the counts and state digests of `m84cmp.py`), not by running
  `cleaned_per_item.sql` and `keyed_rows.sql`.
- Drill (l) cannot reach the marker: the raw-transcript guard ("its raw transcript would be
  replaced while its GI rows are kept") refuses the 35 files first, so (l)'s 0 for
  `retired_document` is that guard's, not the marker's.
- The isolating row, the controls and (k) ran on `_iso`, the same copy, in that order.
- The gate report's `measured_at` (2026-12-19T20:16:46Z) was added to the committed report after
  the run. `m84b.py`, a scratch tool outside this repository
  (`~/.cache/ptg/t/`), calls `rows.gate_report` and writes its result without the field that
  `rhxgate.py` adds. The time is the original report's mtime in `~/.cache/ptg/m/0084/rhx/b/`
  (`2026-12-19T21:16:46+0100`), consistent with `b/step3_gate.log` (written 21:17:11+0100, "28 s").
  No other byte of the report was changed. `m84b.py` is not fixed: it is not used again.
- The migrator rows above 2 during `check-corpus` (4 at the first sampler, 3 at the second): the
  cause is parallel workers. Measured by Infra's superuser read during one `check-corpus` run on
  rhx_clone_m0084b, 2026-12-19, 21:44:36Z to 21:45:07Z: 1 client backend (the run's), and parallel
  workers with `leader_pid` set to it, 2 at the peak. The total peak was 3. That parallel workers
  do not count toward `rolconnlimit` is Infra's reading of the Postgres documentation, quoted from
  memory, and is not tested here. Infra also saw `application_name` `podcast-pipeline` on every
  row, not the `public-rhxcli-m0084b` the wrapper passed, so the CLI sets its own name after
  connecting. At Infra's 1.5 to 2 s interval, a session shorter than that could be missed.

The clone's own `natural_id_refs` ids (`step10_nid_clone.log`): the 14 are the same 14 as on
`closelistening`, each tied to 0082's `after` = JSON null delete receipt at the same seq and key (5
insights 5 of 5, 2 chunks 2 of 2, quotes 370 of which 7 are 0082's and the other 363 are not tied
to 0082, as the 0074 count). That the 363 are 0074's is inferred on the clone from that filter (no
0082 receipt, and the number equals the earlier 363), not printed there. The cause stands for the
14.

PEAK per run, migrator rows in `pg_stat_activity` read as `corpus_ro`, counted from
`migrator_peak2.log` (the PEAK line the sampler printed is wrong for these runs: it counted only
`backend_type = 'client backend'`, and `backend_type` and `leader_pid` read NULL to `corpus_ro` for
another role's sessions, so it printed 0; the sampler now counts every migrator row): the chain
runs and drills 1 each (isolating row 1, drill files 1, drill (i) 1, drill (l) 1, snaps 1, undo 1,
re-apply 1, `m84b.py controls` 3), `db check-corpus` 4, all named `podcast-pipeline` on
`rhx_clone_m0084b` for the check-corpus run (`[cc2]` has 22 log lines, 18 with migrator rows, as `b/migrator_peak2.log` shows; an earlier draft said 38 log lines, which does not reproduce), none on another database. So migrator rows
exceeded `rolconnlimit` 2 twice (check-corpus 4, controls 3). Whether the extra rows are parallel
workers (which would carry the leader's role and not count against the limit) I could not read:
`backend_type` is NULL to `corpus_ro`. Circumstantial: `m84b.py` already sets
`max_parallel_workers_per_gather=0` on its own engine because check-corpus' attribution query
hit `DiskFull` on a parallel worker's /dev/shm segment, and `max_parallel_workers_per_gather` is 2
here; an `EXPLAIN` of one orphan query as migrator shows a merge anti join with no Gather. Unknown.

State at the end: `rhx_clone_m0084b` 0084 `applied` (run 86), `corpus_revision` 2,248 (2,242 plus
the 6 drill-(i) stamps), 36 markers, the 6 items' `updated_at` and `type_attrs` and `has_moments`
moved by the drill; `rhx_clone_m0084b_iso`: 0084 `applied` (re-applied for (k)), 0 left-over
control rows, the 6 items stamped by the isolating row. `_iso` was reused after the isolating row
for the controls, (g) and (k) and was not dropped right after the row, as revision 7 said; Infra
drops it now. Not run: the
corpus_0037 control on a database, the same-clone `sync_rows` with real stale prod files (the
files are a construction, see §7), a migrator-filtered re-sample of the chain runs under a working
sampler (the rows above are counted from the log, not from a PEAK line).

### Revision 9, measured on the merged tree (the lock tree with 0084 merged, uncommitted)

Measured 2026-12-19, 22:00Z to 22:15Z, in `wt-lock` (`rehearsal/batch-3-lock` at `2a5c391c1` with
`git merge --no-commit` of 0084; `rows.py` resolved so the collision pre-check runs before
`_drop_projection_builds`; 37 checks). Outputs: `~/.cache/ptg/m/0084/lock/` (`c_red.log`,
`c_green.log`, `t_*.log`, `gates_changed.log`, `step4_*.log`, `lock_a.json`, the snap JSONs, the
digest and closure files). 0 migrator sessions before each clone step; every clone run had 1 migrator
row in `migrator_peak2.log` (`l_a`, `l_undo`, `l_snap_undo`, `l_reapply`, `l_snap_reapply`).

| Item | Predicted | Measured | |
| --- | --- | --- | --- |
| (c) test, red against the swapped order | the test fails when the drop runs before the pre-check | `test_a_refused_colliding_undo_runs_no_projections_drop_before_it_refuses` with the two steps swapped: 1 failed, `assert not ['DELETE FROM corpus.projection_builds RETURNING corpus.projection_builds.build_id']` (`c_red.log`) | red, for the right cause |
| (c) test, merged order | passes | 1 passed (`c_green.log`); `rows.py` restored byte for byte (sha256 prefix `00e8d2306ae5` before and after the swap) | equal |
| (c) why not a row read | the build's row is still there after | it is there after either order: the refusal rolls the transaction back, so the committed row (count 1) cannot tell the orders apart. The test therefore records the statements (a `before_cursor_execute` listener on the migrator engine, §5 condition 6) and also asserts the count is 1 | the revision-9 sentence "it fails ... if the test reads inside the same connection" cannot be done from a test that calls `undo_migration`; the statement listener is what fails |
| named tests, merged tree | green | rows and undo (`tests/unit/podcast_scraper/upgrade/test_rows.py`, `tests/integration/upgrade/test_rows_undo_projections.py`, `test_rows_plan_stable.py`): 87 passed; 0083's own (`test_m0083_segment_speakers_by_stored_label.py`): 32 passed; 0084's own (`test_m0084_cleaned_documents_deleted.py`, 49 plus the new one): 50 passed; the undo tests of 0072, 0080, 0081 and 0083 (`-k undo`, 6 files): 10 passed, 172 deselected | equal |
| `gates_changed.sh --since 2a5c391c1` | red only `test_every_registered_migration_under_the_regime_is_allowed_to_land` | `1 failed, 6637 passed, 80 skipped`; the failed test is that one; black, isort, flake8, mypy, bandit, docstrings, test-policy, markdownlint, record-stamps and docs PASS; `GATES: FAIL` (`gates_changed.log`) | equal |
| digest on the merged tree | `outcome_hook.migration_digest(CleanedDocumentsDeletedMigration())` = `60d9c83d…a8535` | `af6c5e6ef0c62196f7922cf2e960830b0acc6e351ba2ed1958b95e37e1869928`. NOT equal. The closure on this tree has 600 files against 581 on the 0084 branch (`closure_lock.txt`, `closure_m0084.txt`): the lock tree's own differences (other migrations 0070 to 0082 reached through the registry, `labels.py`, `fk_free.py`, `analyze.py`, `files_listener_guard.py`, `transcript_writes.py`, `reviewer_verdicts.py`, and about 30 files with other content, among them `rows.py`, `corpus_writer.py`, `registry.py`). I did not isolate the merge's own share. Not fixed, as asked | MISSED (digest differs; the gate report's `code_digest` is for the 0084 branch's tree and must be re-measured on the lock tree) |
| clone (a) | `UndoRefused` naming the first listed item; 0 rows written: receipts, markers, revision and the digests equal before and after the undo; `projection_builds` stays 1 row, id 27, published | setup committed (a cleaned transcript document, version 1, `created`, the listed sha, for `08d037ad-6238-44db-b44e-3e0667902a9b`; its marker removed in the same transaction: markers 36 to 35, `documents` of the 36 72 to 70 rows); undo: `UndoRefused: item 08d037ad-...: cleaned transcript document 2906 cannot be restored, document 19548 (version 1) holds documents_item_kind_variant_version_key`; before the undo and after it, all 8 read values equal (receipts 7,606, markers `35:1813b731...`, revision 2,248, ledger `applied:86`, builds `27:published`, documents digest, segments 48,378); the setup then removed (document deleted, the marker put back with its saved `retired_at`): all 8 values equal the start (`final == before: True`) (`step4_a.log`, `lock_a.json`) | equal |
| clone (b) undo | receipts restored 3,803, 0 kept; markers 36 to 0; revision +1 (2,248 to 2,249); `projection_builds` 1 row (id 27) to 1 row with a new id, published; `"projections": {"dropped": [27], "built": <new id>}`; segments and documents digests equal the start of step 3 | run 88: `restored` 3,803, `kept` 0, 36 items; markers 0; revision 2,249 (+1); `"projections": {"dropped": [27], "built": 28}`; builds read after: `28 published`; against the snap after the corpus_0038 upgrade (before run 82's apply): 14 of 18 digests equal (segments and documents digests equal); the 4 that differ: `content_items_36` (drill (i) stamped 6 of the 36 on this clone; not predicted to be equal), `receipts_0084` (cumulative), `revision`, `status` (`undone`) (`step4_b_undo.log`, `step4_b_builds_after_undo.log`, `step4_b_snap_after_undo.log`) | equal |
| clone (b) re-apply | 3,803 receipts, markers 36, revision +1 | run 89: 3,803 receipts (segments 3,731, documents 36, documents_retired 36), markers 36, revision 2,249 to 2,250 (+1); builds still `28 published` (the apply does not touch them; not predicted either way); the snap after it against the snap after drill (l): all but `receipts_0084` (7,606 to 11,409) and `revision` equal | equal |
| `check-corpus` on the merged code | 37 checks; failing set back to the one after 0083 (revision 9, point 2) | 37 checks; failing: `natural_id_refs` 377 and `gi_labelled_segments_unnamed_for_a_shared_canonical` 3, the same after the undo and after the re-apply. The second is the twin's new check; the clone has no 0083, so "the set after 0083" is not what this clone is. The undo state has the 36 documents and segments equal to before the apply, so the 3 is not 0084's; I did not run that check on the clone before 0084 | not the predicted set (no 0083 here) |

Not covered in this run: a chain with 0082 and then 0083 applied (condition 3 of the review);
which of the 30 differing closure files are the merge's own; the merge itself (uncommitted, not
mine); `check-corpus` on the clone before 0084 under this code; the lock's outcome rebuild and
the 0068 digest. Slips of mine in this run: an empty heredoc was piped into `python` once and a
zero-byte file was made in `/tmp` once (removed); neither touched the clone.

## 8. Verdict

The step-8 reviewer's text reached me through the coordinator's message, not as a file; it is
quoted verbatim.

> VERDICT: GO WITH CONDITIONS (1 commit the gate report; 2 clear the 0068 digest and get gates
> green; 3 measure after 0083; 4 correct the record's stale statements and the corpus_0037 control
> gap)

Its conditions, and what was done for each:

1. > Commit the gate report for the final code digest.

   Done: `docs/wip/changes/0084_cleaned_documents_deleted.gate.json`, byte for byte from
   `~/.cache/ptg/m/0084/rhx/b/`. Its `code_digest` is
   `60d9c83de5171568d16a1da9ce005cd2aea20d2174e38cade4a12ffed00a8535`, measured at `91c8a289f`; the
   tree's digest, computed with `outcome_hook.migration_digest` on
   `CleanedDocumentsDeletedMigration()` (the outcome hook's function), prints the same value: equal.
   No peer commits a separate inputs file (0081's directory holds its measure files and scripts, as
   this record's does), so none is added.
2. > Re-measure 0068's outcome at the lock and get the local gates green.

   Not done here: it is the lock's outcome rebuild. Until then the one red gate is
   `test_every_registered_migration_under_the_regime_is_allowed_to_land` (0068's stale digest),
   named in each commit message of this branch.
3. > Run 0084 once, with 0082 and then 0083 applied, on a clone. The measured clone has 0082 but
   > not 0083, and the 0083 lists only overlap 0 of 36 by name.

   Ruled by database (2026-12-19): the lock rehearsal's chain on rhx `closelistening` serves,
   with no extra copy. The order there is 0082 (applied 2026-12-19, runs 76 to 78), then 0083,
   then 0084. 0083's gate on that state after 0082 reproduced every one of its integers (rolled
   back, `~/.cache/ptg/m/0083/rhx/0083.gate.rhx.json`).

   Dated: 2026-12-19T21:45Z

   Predicted for 0084's apply in that chain, from the rhx_clone_m0084b measure (0083's 8 items and
   0084's 36 share none):
   - receipts 3,803: segments 3,731, documents 36, documents_retired 36, per item segments + 2;
   - markers 0 before, 36 after;
   - `corpus_revision` +1 on the apply;
   - `rows_changed_by_table` {segments 3,731, documents 36, documents_retired 36};
   - verify ok.

   check-corpus runs after each step of the chain: after 0083, then after 0084. Its failing set
   must equal the one before the step (`natural_id_refs` 377 on rhx after 0082, the cause traced
   in §7). Any difference from these numbers, in 0083's or 0084's step, stops the chain before
   the next step and reopens 0084's §4. A difference is a MISS, not a pass.
4. > Fix the stale Not-covered lines, and state the dry-run revision readings as inferred.

   Done: §"Not covered" now says what ran (steps 3 to 10 of §7's re-measure) and what did not; the
   dry run's and the undo dry run's +0 are marked "inferred, not read" in §7. The corpus_0037
   control was not run on a database (unit test only), as §7 and "Not covered" say.

Its non-condition notes:

- The red tests fail at the table (27 `KeyError: 'corpus.documents_retired'`, 11
  `UndefinedTable`), not at the refusal assertions.
- The undo's pre-check does not cover `documents_supersedes_key`; that does not matter for 0084's
  series-root rows.
- `cleaned_documents_stay_deleted` overlaps `retired_series_have_no_document` and imports
  `upgrade.migrations` from `db`.

**The verdict line** (added 2026-12-20 for the outcome builder, which reads the last `Verdict:`
line; it restates the step-8 reviewer's GO WITH CONDITIONS above, it is not a new read):

Verdict: GO WITH CONDITIONS

- **C1** Commit the gate report for the final code digest (met; re-committed by the rebuild below).
- **C2** Re-measure 0068's outcome at the lock and get the local gates green (the lock's outcome
  rebuild, run sheet §2; 0068's outcome rebuilt 2026-12-19).
- **C3** Run 0084 once, with 0082 and then 0083 applied: met for the gate by the rebuild below
  (0082 and 0083 applied before it, plan equal to the one measured without 0083); the rhx
  `closelistening` chain's check-corpus after 0083 and
  after 0084 stays open.
- **C4** The stale Not-covered lines and the inferred revision readings (met).

**Outcome (2026-12-20, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0083 applied), through Common's gate wrapper (`rehearsal/batch-3-common` 1e88f985,
clean) from the lock at 4c71b1346 (clean tree, the stamped `code.sha`), 00:20:46Z, rolled back:
class `full`, `rows_changed` 3,803, `plan_sha256` `888523f8…` and verify, every key equal to the
committed report (measured on `rhx_clone_m0084`) but the code, digest, time, clone, snapshot and
`applied_before`, which adds 0083 (the committed report's already ended at 0082); `code_digest`
`ac154a04…`. `upgrade/outcomes/0084_cleaned_documents_deleted.json`, outcome
da73b0cebbb87f3e5682e6f3559083089abdfe35abe06fb03edb1b6e46d79932.

**C3 closed (2026-12-20, the lock chain on rhx `closelistening`, run sheet §4 "As run"):** 0082
was already applied there (2026-12-19), 0083 went first (apply run 82, 5,114 receipts, verify ok),
then 0084 (dry run 84, apply run 85, 3,803 receipts, 36 items, this outcome, verify ok;
`documents_retired` 0 rows before, 36 after). `db check-corpus` after 0083: FAIL `natural_id_refs`
377 only, 36 PASS. After 0084: the same, `cleaned_documents_stay_deleted` and
`retired_series_have_no_document` among the 36 PASS. The 377 are orphan vector references the
index sweeps (0074's 363, 0082's 14), predicted before the run. After §4 step 1, `CHECK-CORPUS:
PASS` with all 37.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at d9b6b0411, Common at ae99a0005 (clean trees), 2026-12-20T16:27:20Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 3803, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0084_cleaned_documents_deleted.json`, outcome 0ba4a51eb8c784bf14f88defa3ceabfd52de2c012950f4507032a256549a0603. It replaces outcome da73b0ce.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at e50cd410e, Common at 5f85c1a52 (clean trees), 2026-12-21T10:28:49Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 3803, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0084_cleaned_documents_deleted.json`, outcome fae569173b5fb814b07aa0ca75ef2b83c907d3e2983e68207a5eedb6dbab5811. It replaces outcome 0ba4a51e.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 28abb8ca5, Common at b0137f77a (clean trees), 2026-12-21T16:09:13Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 3803, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0084_cleaned_documents_deleted.json`, outcome 0d3948883180afdcbfd90080307d66eebca30951fd869e0e3d05a1fe6644b840. It replaces outcome fae56917.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 11:35:49Z to 11:36:09Z, release b87eef2, migration run 65 ok, verify ok, 3803 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 09:54:40Z
Outcome sha256: 0d3948883180afdcbfd90080307d66eebca30951fd869e0e3d05a1fe6644b840
Module sha256: ac64549742185347987360e9559605b7dc604eae4512f303ccc6a5fc14c27c29

## 11. After apply / deploy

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

_TODO_

## Not covered

- **Whether the 642 prefixes are right or wrong, one by one.** Not measured, by the ruling and by
  0072's own account (stored evidence cannot tell). The delete removes the whole cleaned document:
  3,731 segments of cleaned text, including every line whose prefix is right and every line
  with no prefix. That text is recoverable only by undo (receipts, 1,462,064 bytes of text) or, on
  the file side, from the stale `.cleaned.txt` files, which hold the pre-0072 prefixes.
- **The two items not listed** (`38c1d164-cc01-11f1-b260-1f602f3533d5`, 13 prefixes now;
  `substack:post:174609513`, 1): their reading ("a kept voice still named that way") is the check's
  conclusion in `~/.cache/ptg/fix/0084/`; I re-ran its counts (`rule-at-start 0` for both) and did
  not re-read those prefixes. They keep their cleaned documents.
- **The other 3,808 podcast items' cleaned documents and the 2,501 article ones.** Not examined
  for stale or wrong prefixes from any earlier rename (0049 and others), in a rows or a text
  sense. Whether the same delete is wanted for them is not asked or answered here.
- **Every reader outside the four checkouts.** `public`, Player, Studio and Common were grepped;
  the `database`, `ingestion`, `infra` and `main` checkouts under `/work/closelistening` were
  grepped for `cleaned.txt` and `'cleaned'` and hold only older copies of this repository's docs
  and configuration. Not examined: the Close Listening MCP tools' own server code and any client
  of `GET /api/corpus/text-file` that is not in a repository here. A client that asks for a
  `.cleaned.txt` name gets 404 after the change.
- **A running server.** The 404 and the unchanged `.txt` and `.adfree.txt` bodies are read from
  code (`rows_transcript_files.py`, `corpus_text_file.py`), not from a request. Spot check (a).
- **The per-episode plan and the derived-surface census (D17).** Not run. `check-corpus`, the gate
  report, the full-clone apply, undo and re-apply, spot checks (a), (b) (five of six), (c), (g),
  (i), (k), (l) and the isolating row ran in steps 3 to 10 of §7's "Revision 3 re-measured"; (e)
  by digest only; the corpus_0037 control and the embeddings case of (b) were not run.
- **The apply, the undo and the receipts' behaviour for a 3,731-row delete.** (Run since on the
  clone, §7 revision 3 re-measured: 3,803 receipts, apply, undo and re-apply; the text below is
  the earlier statement.) `Rows.delete`,
  `_refuse_dependents` and `_restore` were read, not run; `_restore` of a deleted `segments` row
  into a partitioned table, the receipt size and the time of 3,731 single-row deletes with their
  dependents counts are not measured. 0072, 0073 and 0080 wrote `documents` rows through
  `ctx.rows`; no migration has deleted a `documents` or `segments` row (receipts: `documents`
  receipts by 0072, 0073, 0080 only), so this is the framework's first delete of either table.
- **The unique-index case in the undo** (a re-created document under a new id): now tested on the
  dev database (4 cases, `UndoRefused` before any write, dry run included); not run on a clone
  with real files.
- **Prod.** Prod is at 0066 (rhx). Nothing here was read on rhx: its 36 items, shas, segment
  counts, version numbers and prefix counts, and whether prod's cleaned documents are the same
  documents, are not measured.
- **Whether anything on rows or on the lock's path writes a cleaned document again** (the
  nightly sync, a summary run, an import of the stale files). The writers exist (§3);
  whether they run on these items after the lock is not verified.
- **The two pipeline answers disagree** (delete in `episode_processor.py`, leave in Common's
  `m0023`), and `_relabel_cleaned_transcript` has no caller on this branch; I did not look for
  its caller in other branches or in the file-era runs that the pipeline made on prod.
- **Line numbers** are for this branch (`5df13690a`) and the sibling commits named; file:line
  of `intents.py` differ from 0072's record (`:1576`) and from the task's (`~1828`), which are
  stale.
- **#2294's 17 episodes.** Which 17 it means is not in the issue; only "0 of the 36 by name" and
  "1 other item on c_rc_walk shows its three names as a prefix" are measured (§1). Whether the
  other 16 are fixed, absent from c_rc_walk's rows, or in a form the line-start pattern misses is
  not known. Its cases B to D (quote spans, partial labels) are not touched by 0084.
- **The guard measure (§3) is a hash comparison on the rehearsal snapshot's files, not a
  `sync_rows` run.** Which of the 36 a real sync writes back was run as drills (i) and (l) on the
  clone with constructed files (§7, steps 8 and 9), not prod's; prod's files (a different tree, at 0066) were not read.
- **The stamp, the index-staleness number and the caches.** The stamp is the operator's call;
  `index_staleness` was read, not run; whether any cache or client keys on `updated_at` for these
  requests is not traced.
- **The `RECREATED` / `REGRESSION` classification** is code now (`classify_returned`, read-only,
  tested on the dev database), but nothing calls it: `verify_rows` runs only inside the apply
  (`rows.py:1066`), the undo's refusal names items and keys without the class, and `check-corpus`
  reports through its own check. With the marker, a re-created cleaned document of a listed item
  should not occur; the class is for the case the marker misses.
- **0082 and 0083 are unmerged**: their lists were compared by natural id on their branches; their
  applied behaviour on prod is not read, and a 0084 apply order on prod is a plan until they merge.
