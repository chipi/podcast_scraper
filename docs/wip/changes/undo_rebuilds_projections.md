---
id: undo_rebuilds_projections
class: light
status: open
issue: none (batch 3, database's request, 2026-12-18)
touches:
  - src/podcast_scraper/upgrade/rows.py
---

# The receipts undo drops the projection builds and builds them again in its transaction

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, light class.

## 0. Why light

- **What it writes.** It changes one function, `upgrade/rows.py` `undo_migration`, and runs only
  when an undo runs.
  - It deletes every `projection_builds` row. The seven projection tables (`entity_item_counts`,
    `entity_type_counts`, `entity_weeks`, `cluster_reach`, `person_rankings`, `topic_relations`,
    `topic_speakers`) go with them: their build FK is `ON DELETE CASCADE` (`pg_constraint`
    `confdeltype` 'c' on `c_mv_b`).
  - It restores the receipts as before.
  - It calls `projections.build_in(conn)` in the same transaction, which builds and publishes a
    new build.
- **Why none of it changes what a listener or reader is shown.**
  - It writes no content file, no content key, and no row a receipt holds.
  - The projections are derived counts and rankings over the restored rows. The new build is the
    one `db build-projections` would make on that state. Without the change, the published build
    goes stale after any undo, because the undo bumps `corpus_revision` and `inputs_now` includes
    it.
  - Readers keep seeing the previous build until the commit (`projections.py`, module docstring:
    "a read during a rebuild sees the previous build").
- **What it fixes.** An apply that inserts a row a projection names cannot be undone after a
  projections build. On a copy of `c_mv_b` (2026-12-18), 0073's undo failed with
  `ForeignKeyViolation` on `entity_type_counts_entity_fkey`, entity 589444. 0073 inserted that
  entity, and projection build 11, made after the chain, counted it.
- **Apply is unchanged.** An undo with no projection build in place builds none.
- **Not when the run's own receipts are projection rows.** 0070 fills the published build's
  `entity_type_counts` with receipts. Its undo must give back that build as it was, without the
  type rows, so an undo whose receipts touch a projection table drops nothing.
  - The set of projection tables is read from the schema: every table with a foreign key to
    `projection_builds` (`_PROJECTION_TABLES`).
  - The first version dropped and rebuilt for 0070 too. The changed-file gate's
    `test_m0070_entity_type_counts.py::test_undo_removes_what_the_apply_inserted` failed on it;
    with the exclusion it passes.
- **The boundary** (database, 2026-12-18). Identity and cluster builds also reference `entities`
  and are not dropped or rebuilt. The receipts undo ends at the lock's §4 step 2, the first
  identity build, and the rollback after that is the backup restore (run sheet §1).
- **Tests, written first and red:** `tests/integration/upgrade/test_rows_undo_projections.py`.
  - A test migration mints an entity and names it on an item.
  - A projections build counts it.
  - The undo must restore, leave exactly one build, published, newer than the old one, with
    inputs equal to `inputs_now`.
  - A dry-run undo changes nothing.
  - With no build before, none is built after.
  - Red before the code: `2 failed, 1 passed` on `ForeignKeyViolation` from
    `entity_item_counts_entity_fkey`.
- **Green after the code:** `test_rows_undo_projections.py` and `test_m0070_entity_type_counts.py`
  give `17 passed`.
- **On a copy of `c_mv_b`** (2026-12-18, `~/.cache/ptg/m/reg/undo_proj.py`, Public's session's
  scratch; the final code of this change, with the 0070 exclusion; Common 3426fc35; the machine at
  load 15-45 from CI runners, so the times are high; long-job `undo-proj`, EXIT=0):
  - Undo 0077, 0076, 0075 and 0074: each `ok`, all receipts restored. Each dropped the builds in
    place and built one: 10 and 11, then 12, 13, 14, 15. They took 56.4, 68.7, 56.9 and 54.0 s;
    one projections build alone took 47.8 s.
  - Before 0073's undo, the published build 15 named entity 589444 in 1 `entity_type_counts`
    row. That is the 2026-12-18 failure's state.
  - 0073's undo: `ok`, 203,281 of 203,281 restored, build 15 dropped and 16 built, 176.1 s.
    Entity 589444 is gone, one build stands, published, and its inputs equal `inputs_now`.
  - 0073 applied again (`ok`, 203,281 receipts, 206.0 s), projections built (build 17, 47.8 s),
    0073 undone again: `ok`, 203,281 restored, builds 16 and 17 dropped and 18 built, 129.0 s.
    One build stands, published, current.
  - **Not shown:** that build 17 named the entity the second apply minted. The script looked for
    it among receipts with a null `before`, but 0073's entity receipt has a `before`, because the
    apply inserts the row and then sets its `canonical_id`. The FK case is shown by the first
    undo, whose build 15 named 589444.
  - An earlier run of the same script, on the first version of the code, gave the same outcome
    for the first undo (149.0 s).
- **The digests move.** `rows.py` is in every rows migration's import closure, so this change
  moves every `code_digest`:
  - 0068's shipped outcome is stale ("measured on code digest 077555c8db8a, the tree's is
    554a2ef4e8b0", `test_change_gate.py`);
  - 0074: `f464497a` to `ee30ea24`;
  - 0076: `05dfeeed` to `0ebd55fe`;
  - 0081: to `1b2d9e93`.

  So it is held with the other held commits, and every gate and outcome of batch 3 is regenerated
  after it lands.
- **Roles.** The undo runs as `migrator`, which owns the corpus schema and every table in it
  (chipi/infra `infra/postgres/roles.sql:5`, `:93`, `:97`). Deleting and writing the projection
  tables needs no new grant.
