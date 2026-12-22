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
