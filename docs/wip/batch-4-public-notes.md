# Batch 4: Public's notes

Open questions found during batch-4 work, with what was measured, so nobody rediscovers them.

## Rows from one test file visible to a later file's build (test isolation)

Found 2026-12-22 while fixing the perf_cache stale gap (database's stall plan, item 5).

- **Setup:** a first version of `perf_cache._build` read `_hidden_now()` (`catalog_cache.hidden_items`)
  inside every `stale_ok` build, before `compute()`. It was never committed; `049d93dcf` has no
  such read.
- **Symptom:** one process, `pytest -p no:randomly tests/unit/podcast_scraper/server` against the
  test DB: 1 failed,
  `test_canonical_topics_and_orgs.py::test_served_from_rows_the_umbrella_topics_are_the_data_layers`
  (`frozenset() == {'topic:u', 'topic:u-alias'}`). The base, batch-4/public, passed 890 in the
  same run. `test_umbrella_groups_rows.py::test_served_from_rows_a_theme_and_a_storyline_on_every_episode_are_umbrellas`
  failed the same way in the gate run.
- **Bisect:** over the 37 files before it, the failing file is `test_app_kg_index.py`. That file
  then the umbrella test is enough to fail.
- **Measured inside the umbrella build** (temporary prints, reverted):
  - after `test_app_kg_index.py`: the build's own `corpus_ro` connection counted 23
    `content_items`: `item:0` to `item:19` and `e0`, `e1`, `e2`, all `public`; 0 published
    projection builds; `intents.umbrella(conn)` returned `set()`;
  - alone: 20 `content_items`, `intents.umbrella(conn)` returned `{1}`.
  - In both runs the umbrella build ran inline (`inline_builds` 1, `failed_builds` 0), and no
    exception reached the guard in `app_umbrellas.umbrella_tokens`.
- **Not established:** why the in-build read left `e0`–`e2` in the rows a later test reads, and
  whether the same leak can happen without that read (for example, a different test order). The
  three extra items are below the umbrella share, so they change the umbrella result; any
  rows-backed test that counts items could be affected.
- **Next step:** find which fixture writes `e0`–`e2` for `test_app_kg_index.py` and why it isn't
  removed before the next file. Reproduce by putting the read back into `_build`, then run
  `test_app_kg_index.py` followed by the umbrella test.

## The corpus change method pages miss the batch-3 docs pass's wording

Found 2026-12-23 while folding `docs/batch-3-statuses` (4f1205e01) onto batch-4/public.

- **What happened:** batch-4 split `docs/guides/CORPUS_CHANGE_METHOD.md` into four pages (item 27,
  7329ef290): the method, `CORPUS_CHANGE_HOWTO.md`, `CORPUS_CHANGE_SCOREBOARD.md` and
  `CORPUS_CHANGE_METHOD_CHANGELOG.md`. The docs pass edited the old single page in three commits
  (originals 38a3610e0, 52dc200cc, f9576d36e). Each conflict there kept the split pages as they
  were.
- **Carried over by hand:** the changelog's 1.5 row (CI's lint job and `make gates-changed` run
  the record hook: `python-app.yml:469`, `scripts/tools/gates_changed.sh:134`) and the 0.1 row's
  "independent review".
- **Not carried over:** the rest of that pass's wording on those pages. Lines it rewrote still
  stand: the D1-D18 table's evidence column (dates, incident counts), the changelog rows 0.2-1.4,
  and the scoreboard's S7 row and committed-command paragraph. The pages pass
  `test_public_names_no_denied_term.py` and `test_public_names_no_private_package.py`; what is
  missing is wording for an outside reader, not a leak found by those tests.
- **Next step:** re-apply the three commits' edits to the four pages, section by section
  (`git show 52dc200cc -- docs/guides/CORPUS_CHANGE_METHOD.md` and the same for the other two).

## Item 53: an envelope a cancelled run wrote is published by the next run (closed)

Closed 2026-12-23 by d7b64fe17 (audit D35/A12; item 53 was closed by mistake on 12-23 from notes,
with no ruling).

- **The defect, over files:** a cancel of the run task while an envelope write ran on its worker
  thread (since 7d0bdc7c7) let the file land and skipped the run's publish. The next run read the
  file as current, skipped the episode, and never published it. The same followed a cancel or
  crash after any of the run's envelopes landed, before its publish.
- **The fix:** before an enricher's first envelope write of a run, the executor marks it pending
  (`enrichment_rows.keep_pending`); the publish that lands clears it. No mark without a pipeline
  database. Over rows nothing changes: no file is written.
- **Existing damage: none.** Over rows (prod since the cut-over, run sheet
  `batch3-lock-data-runsheet.md:846`) the executor writes no envelope file. Before the cut-over,
  a files-mode publish read every envelope file of its enricher (`enrichment_rows._publish`,
  `read_enrichments`), and the cut-over's import read every envelope file on disk again:
  `import-intelligence` calls `import_enrichments` (`db/importers/corpus_enrichments.py:388-404`),
  which reads the files through `read_enrichments` (`:127-147`, the `<stem>.*.json` and
  `enrichments/*.json` globs) and writes every enricher with no published build. The import ran
  on empty corpus tables (database `cut-over-prod-steps-20261201.md` step 2, "The import needs
  empty corpus tables"), so it wrote every enricher.
- **Outcomes:** the change moves the code digest of all 28 registered migrations. The 17 shipped
  outcomes are on landed records, so a re-apply of any (a rebuild, a drill) re-measures it. 0085's
  closure holds both changed files, so its gate report is measured on a tree with d7b64fe17.
