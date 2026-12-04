# The search index and its vectors: gap assessment (2026-11-29)

The operator asked for every gap around the vectors and the index built from rows (#2681) to be
assessed and fixed: "what we have is very brittle and not production ready". This is that
assessment, with what this branch fixes and what stays open.

## Fixed on `feat/search-rows-build`

| # | Gap | What happened before | Fix | Test |
| --- | --- | --- | --- | --- |
| 1 | Dead vectors after a lost or cleared index | Stale vectors were found by reading the item's old rows from the index. A deleted index, and every `index-two-tier` run (it always passes `drop_existing=True`), had no old rows, so the vectors of dropped chunks, bullets and withdrawn items stayed in `embeddings` for good. | A full walk ends with a sweep: every vector of the build's kinds and model whose key no served item or storyline has, stored before the build started, is deleted. The per-item stale delete and the withdrawal's vector delete are gone; the sweep is the one path. | `test_a_dropped_objects_vector_goes_though_the_index_that_held_it_is_gone[deleted,cleared]`, `test_the_sweep_leaves_another_model_and_another_writers_kinds_alone`, `test_a_vector_stored_after_the_build_started_is_not_swept`, `test_the_storylines_vectors_are_live_and_kept_while_their_rows_are_unchanged`, `test_a_limited_walk_sweeps_no_vector` |
| 2 | A stored fingerprint trusted when the index lost the item's rows | A tier table that lost an item's rows (or a lost table) left the item skipped on every build, missing from search for good. | A fingerprint is trusted only while the index has the item's rows in every logical tier its documents go to (one scan of the index, before anything is written, also used for the withdrawal). | `test_an_item_whose_rows_a_tier_lost_is_written_again_with_no_new_embedding` |
| 3 | `index-two-tier` without the index write lock | The CLI built without the lock `index_corpus` holds, so it could overlap a pipeline run's update or the API's rebuild on the same index, fingerprints and vectors. | It takes the same lock with the same wait; exit 5 (`EXIT_INDEX_BUSY`) when it is held for the whole wait. | `test_run_waits_for_the_index_write_lock_and_gives_up_without_building` |
| 4 | A missing database recorded as a non-fatal build error | `index_corpus` put `NoCorpusDatabase` in `stats.errors` and went on, against database's rule that such a process fails. | It is raised. | `test_an_update_with_no_corpus_database_fails_rather_than_records_an_error` |
| 5 | `index-two-tier` with no database | A traceback, after the CLI had created `search/`. | Checked first: exit 2, the variable named, nothing created. | `test_index_two_tier_without_a_database_is_refused` |
| 6 | GI rows never imported outside the cut-over | `db import-corpus` and `tests/_corpus_rows.ensure()` wrote no insights, evidence or support rows (Common's importers), so an index built from those rows had no insights. Common's tests failed 6 on d802b7102 (ingestion). | Stage hook `corpus_rows_imported(conn, root)`, run inside `import_corpus` when `derived=True`, after the items and before the groupings. Common registers its identity and GI bodies on it (ingestion, in progress). | `test_the_corpus_rows_hooks_write_in_the_import_after_its_items_and_only_with_derived`, `test_a_hook_that_raises_rolls_the_whole_import_back` |
| 7 | `db import-corpus` took no lease | It relied on "the pipeline is stopped". Common's identity import needs `corpus` exclusive. | `corpus` exclusive, taken as a row migration takes it, released at the end; exit 1 when another holder refuses it. | `test_it_is_refused_while_another_holder_has_the_corpus_lease_and_releases_its_own` |
| 8 | The e2e index tests had no database | `TestIndexTwoTierCliE2E` failed 2 on CI (test-e2e-fast; coverage-unified then lacked the e2e data). | They import into the test database through `db import-corpus` and build with the pipeline URL. | `tests/e2e/test_upgrade_cli_e2e.py` |
| 9 | The CLI summary hid the prune and the sweep | Only episodes, segments, insights, aux. | Also `stale_rows_pruned` and `stale_vectors_deleted`. | — |

Mutation check of fixes 1 and 2 (a sed-and-pytest run over `two_tier_rows.py`, not kept in the
repo): each of six mutants fails at
least one test: no presence check, no sweep, no start-time filter, no kind filter, a sweep on a
limited walk, storylines left out of the live set.

## Open

| # | Gap | Why it is open | What closes it |
| --- | --- | --- | --- |
| A | The first rows build on prod embeds every text | The seed (0055, #2685) is not registered: its gate report needs a clone with prod's index. | The operator's go for the gate run on a clone. |
| B | Vectors of an earlier model are never swept | The sweep is per model; deleting another model's vectors would remove a rollback. | A decision: keep them for rollback, or sweep them after a model change is final. |
| C | The `corpus` lease of a long import | The lease's TTL is 10 minutes and is extended at the start of the one transaction (as a row migration does); an import longer than that holds a lease others see as expired. Same limitation as row migrations. | A heartbeat outside the transaction, for imports and migrations alike, if the prod import is longer than the TTL. Not measured. |
| D | The sweep's memory | The live key set holds one key per embedded document of every served item: the same order as `index_metadata`, which the build already holds. | A measurement on prod's size. Not run. |
| E | The sweep's window | A vector of a swept kind stored before the build started, for an item not served when the walk read the served set, is deleted. Common writes no `embeddings` rows (ingestion: `git grep get_or_embed` 0 hits on f500706). | Ingestion tells public before any Common writer stores a swept kind. |
| F | `index --rebuild` removes the live index directory | Search has no index while the rebuild runs. Unchanged by this branch. | A build into a new directory and a swap, if rebuild downtime matters on prod. |
| G | Storylines and news are still built from files | Their own steps of nf-w-public-search. | Steps 4-7. |
| H | Podcast transcripts replaced in place (operator, 2026-11-29) | Versioning becomes a per-content-type policy: `podcast_episode` replaces in place, `news_article` keeps versions. A design for database and public over `corpus_writer`, the importer, graph/projections and the FK chain to segments. | A design with database; Common's part then goes to ingestion. |
| I | 9,311 stale `SPOKEN_BY` edges (ingestion) | Ingestion's: a rule in Common's GI import on `speaker_voice_type`. The search rows carry no speaker. | Ingestion. |
| J | The stack end to end | `run-local-stack.sh` checked with `bash -n` only. | A planned full validation: the e2e API image, the stack, the Firefox operator suite. |
