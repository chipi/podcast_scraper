---
id: 0081_bridge_ids_on_their_rows
class: full
status: landed
issue: none (database's request, 2026-12-15; batch 3 lock, step 10's checks)
touches:
  - src/podcast_scraper/upgrade/migrations/m0081_bridge_ids_on_their_rows.py
---

# 0081: a bridge identity whose id names no row takes the alias that is its row

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Class: full. The change writes bridge sidecars, which the README lists as content. Its
population is two items that are not served (below), so no gating number is expected to move.
The gate report decides the class at step 7.

## 1. Intake

- Infra's restore drill, run 49633010863. It ran `db check-corpus` on prod's 2026-12-15 dump, in
  prod's image sha-9c5d66e. `json_entity_ids` failed on 2 rows: two bridge sidecars name a topic id
  with no `entities` row. Its other failure, `news_publisher_ids` on 3,249, was the drill's
  registry: the example registry, with no `PODCAST_PUBLISHERS_FILE` set.
- The same check on c_mv_b (2026-12-15, Public). c_mv_b is prod's 2026-12-11 dump with batch 3's
  0068 and 0070 to 0077 applied (`corpus.corpus_migrations`, applied 2026-12-12), not 0078 to
  0080. The registry was prod's 12-11 copy,
  `~/.local/share/closelistening/0071-measure/publishers.prod-20261211.yaml`, sha256
  `4173d9aa…aef2`.
  - Prod's image sha-9c5d66e: `json_entity_ids: 2`, `natural_id_refs: 363`,
    `CHECK-CORPUS: FAIL`.
  - batch-3/public 3037bb5de: the same.
  - The 363 are 0074's orphan quote embeddings, which §4 step 1's index sweeps (run-sheet §4,
    0074 record §10). They are the chain's, not prod's, and not this change's.
- The two bridges' history on c_mv_b (`corpus.migration_receipts`): the only receipts on either
  are Common 0066's (prod applied it on 2026-12-08). 0066 rewrote both bodies, but not the two ids:
  the entries' `id` is the same before and after. For item 2565 it rewrote the alias,
  `topic:tesrifat-merasimi` → `topic:merasimi-tesrifat`. No batch 3 change wrote either body.
- The check: `src/podcast_scraper/db/corpus_checks.py`, `json_entity_ids` (plan row 22, seam
  review M7). It reads every string shaped like an entity id in `item_sidecars.body`. For a bridge
  it leaves out `identities[*].aliases` and `fuzzy_merges` by design, since they name ids the bridge
  folded into an identity. It reads `identities[*].id`.
- The precedent: Common `m0066_topic_ids_one_per_label` rewrote bridge bodies through its alias map
  (`_rekey_bridge`, ids that were rows and became aliases). It rewrites every string, keeps the
  identities in id order, drops the moved id from `aliases`, and drops a fuzzy merge whose two ids
  become one. Its map holds ids that were rows, and neither of these two ids ever was, so it left
  them (it did rewrite both bodies, above).
- The builder: Common `stages/builders/bridge_builder.py`. A fuzzy merge (`_fuzzy_reconcile`,
  :163-198) keeps the GI node's id as the identity's `id`, adds the KG node's id to its `aliases`,
  and records `{gi_id, kg_id, gi_name, kg_name, similarity}` in `fuzzy_merges`. The identities are
  written sorted by `str(id)` (:266).
- The mint: Public `graph_id_utils.topic_node_id` at batch-3/public 3037bb5de gives
  "teşrifat merasimi" → `topic:merasimi-tesrifat` and "kürt sorunu" → `topic:kurt-sorunu`.
- Batch 3's other changes (0068, 0070 to 0080, Common's 0074 and 0076): no record names a bridge
  sidecar write. 0072 and 0073 write `speaker_diagnostics`; 0080 writes `turns`. So none fixes or
  moves these two.
- The readers of `identities[].id` (audited 2026-12-15, §3): none changes its output today.

## 2. Outcome and baseline

The change's own outcome: `json_entity_ids`' failures, from `db check-corpus --only
json_entity_ids`.

| Snapshot | Command | Result |
| --- | --- | --- |
| c_mv_b (prod 2026-12-11, 0068 and 0070 to 0077 applied), prod's image sha-9c5d66e | `python -m podcast_scraper.cli db check-corpus` | `FAIL json_entity_ids: 2` |
| c_mv_b, batch-3/public 3037bb5de | the same, `PYTHONPATH=src` | `FAIL json_entity_ids: 2` |
| prod 2026-12-15 dump (infra's drill) | the same, prod's image | `json_entity_ids` failed on 2 rows |

The two, read on c_mv_b (`item_sidecars` kind `bridge`; `orphan_ids5.sql`, `orphan_ids7.sql` and
`orphan_ids8.sql` in `0081_bridge_ids_on_their_rows/` beside this record, each in a read-only
transaction):

| Item (served) | Entry `id` (no row) | `display_name` | `aliases` | The alias's row |
| --- | --- | --- | --- | --- |
| 2565 `…post-1515154927178009499` (0) | `topic:merasimi-rifat-te` | teşrifat merasimi | `["topic:merasimi-tesrifat"]` | entity 376366 `topic:merasimi-tesrifat`, label "teşrifat merasimi", its own canonical |
| 2559 `…post-7556576044575364143` (0) | `topic:k-rt-sorunu` | kürt sorunu | `["topic:kurt-sorunu"]` | entity 61572 `topic:kurt-sorunu`, label "kürt sorunu", its own canonical |

- Each entry in full: `{"id", "type": "topic", "aliases", "sources": {"gi": true, "kg": true},
  "display_name"}`. Each body's top-level keys: `emitted_at`, `episode_id`, `fuzzy_merges`,
  `identities`, `schema_version`.
- Each body holds one fuzzy merge, the pair itself:
  - 2559: `{"gi_id": "topic:k-rt-sorunu", "kg_id": "topic:kurt-sorunu", "gi_name": "kürt sorunu",
    "kg_name": "kürt sorunu", "similarity": 1.0}`;
  - 2565: `{"gi_id": "topic:merasimi-rifat-te", "kg_id": "topic:merasimi-tesrifat",
    "gi_name": "teşrifat merasimi", "kg_name": "teşrifat merasimi", "similarity": 1.0}`.
- Every place either old id appears in the rows: exactly 2 per body, `identities[k].id` and
  `fuzzy_merges[0].gi_id`. No sidecar of any other kind or item names either, nor any
  `item_nodes.props` of the two items, nor any `embeddings.object_id`.
- Each identities list has 25 entries, sorted by id (C collation); so are all 6,871 bridge bodies
  (0 unsorted). The entry sits at 1-based position 23 (item 2559) and 24 (item 2565).
- Infra's drill message named the second id `topic:k-rt-s`. On c_mv_b it is `topic:k-rt-sorunu`.
  Which is the 12-15 dump's is read at step 10 (§4, check (f)).
- Gating scoreboard numbers: the change targets none. Its population is served = 0, and the
  scoreboard reads the served corpus. They are measured before and after at step 7 by the gate.

## 3. Diagnosis by loss

One cause, the whole population: the bridge builder fuzzy-merged a GI topic node minted the old
way (the non-ASCII letter dropped: `k-rt`, `rifat-te`) with the KG node minted today's way, at
similarity 1.0. The builder keys the merged identity by the GI id (bridge_builder.py:163-198), so
`identities[].id` is the old mint and the alias is today's, which is the row. No GI row names the old
id now (§2), so the entry's `id` is the one place the check reads it. Nothing else in the corpus
fails the check (`json_entity_ids: 2`, both this cause; entries with no row, corpus-wide, by
prefix: `topic` 2, nothing else).

Who reads `identities[].id`, and whether the two change their output today (audited 2026-12-15;
lines marked "read" were read directly, the rest are from a sonnet reader's report with file:line
citations):

- Common `identity/db/corpus_identity.py:227-258` `bridge_rows` (the identity build's input):
  `.where(content_items.c.served > 0)` at :255 (read). Both items are served = 0, so the build
  never reads these bodies. Its consumers read the same filtered rows: `_inputs` at :316 and
  `merge_rule.py:79` and `:156` (the union-find over `identities[].id`). So the build's input
  digest (`bridge_docs`, over the rows read) does not include them.
- Public enrichers: `enrichment/enrichers/_loaders.py:57-63` `load_bridge` reads
  `rows_inputs.bridge_doc(item_id)` (:227, by item id) for a bundle with an item id (read). Those
  bundles come only from `rows_inputs.bundles_from_rows` (:51-77), which selects
  `_served(content_items, viewer)` at :69 (read). `_served` is `db/graph.py:182`:
  `served = 1` (read). So no enricher reads these two bodies.
- Public `server/cil_digest_topics.py:144` emits topic `(id, label)`, but only in file mode. In
  rows mode, `cil_digest_topics_for_rows` returns `intents.item_topic_pills` first (read: the
  `corpus_served_from_rows()` branch).
- Public `server/routes/corpus_library.py:927` counts identities by source and never reads `id`.
  Rows mode does not read the sidecar.
- Common `person_web.py:1044` gathers ids into a set used only to keep or drop person rows; a
  topic id never matches one.
- Common `cil_queries.py`, `transcript_chunk_lift.py` and `name_report.py` read bridge files
  (file mode), not rows.
- The bridge files on disk: Public `db/corpus_writer.py` `_kept_kinds` keeps the rows when a run
  writes no file, and `write_bridge` (:718) replaces the row from the file when a run writes one.
  So the files diverge from the rows by design, as they have since 0066. A later run that rewrites
  either item's bridge file writes whatever that build mints, into the row too.
- The Studio viewer's bridge data: checked at step 7 (which API it reads, and whether that reads
  served = 0 items); until then not covered.

## 4. Prediction

Dated: 2026-12-15T22:18Z (restated after step 5; the first prediction, 2026-12-15T22:08Z,
predicted 2 receipts and no `content_items` row, and is superseded)

The rule:

- **Who:** every `item_sidecars` row of kind `bridge`; in it, every `identities[]` entry whose `id`
  names no `entities.natural_id`.
- **Taken** when all of these hold:
  1. the `id` starts `topic:`;
  2. exactly one of its `aliases` names an `entities` row, and that alias starts `topic:`;
  3. that row's `normalized_label` equals Public's `db.corpus_entities.normalized_label` of the
     entry's `display_name`;
  4. that row is its own canonical (`canonical_id = entity_id`);
  5. no other entry of the same body has that alias as its `id` or in its `aliases`;
  6. no other entry of the same body is taken onto the same alias.
- **Refused** otherwise. An entry with no row that is not taken, a `person:` or `org:` one included,
  is a refusal. `apply_rows` raises before writing anything and names every such entry: item id,
  entry id and the failed condition. A scenario test covers each condition.
- **The rewrite of a taken entry:**
  - its `id` becomes the alias;
  - its `aliases` become the others in their stored order, then the old id appended;
  - every other key of the entry stays as it is.
- **The rest of the body:**
  - `identities` is re-sorted by `str(id)`, as the builder writes it (bridge_builder.py:266) and
    0066 keeps it;
  - `fuzzy_merges` stays as it is. Its `gi_id` keeps the old id: it records the GI node id the
    builder merged, which is true of that build. Rewriting it would give `gi_id = kg_id`, a merge
    0066 drops as empty. So the old id is kept in two places, `aliases` and `gi_id`, and nowhere
    else. `json_entity_ids` leaves `fuzzy_merges` out by design, so the check passes.
  - Why this differs from 0066's `_rekey_bridge`, which rewrites every string and drops an empty
    merge:
    - 0066 re-keyed ids that were rows and became alias rows, so the old id still resolves
      through `entities`;
    - here the old id never was a row, so the merge record and the alias are the only places it
      is kept;
    - rewriting `gi_id` would empty that record.
  - Database ruled to keep `gi_id`, 2026-12-15 (after step 5).
  - Every other key stays as it is.
- **Stamp:** the migration stamps each item whose bridge it rewrites, as `stamp_item` would
  (`db/corpus_writer.py:500`: every writer of what an item serves stamps it, and readers key
  per-item caches on `updated_at`). The stamp is a receipted `content_items` update.
  (Corrected by Revision 1 below: through `ctx.rows`, not by calling `stamp_item`.)
- **Receipt:** the sidecar's whole old row; and the item's old `updated_at`.
- **Undo:** from the receipts. Before restoring, it checks that each current body equals the
  receipt's after-image and refuses if one differs.
- **Verify** (`verify_rows`): it shares no code with `apply_rows`' selection.
  - It recomputes the expected rewrite from the receipts' before-images with its own reading of
    the rule, and checks that the stored body equals it.
  - It checks against constants: items `{2559, 2565}` and the two `(old id, new id)` pairs below.
    A clone or prod whose population differs fails verify, as 0080 does with its list.
  - Each rewritten body differs from its before-image only at the taken entry's `id` and
    `aliases`, and the old id appears in exactly the two places above.
  - `json_entity_ids` passes.
  - Receipts equal the rewritten rows: 2 `item_sidecars` and 2 `content_items`.

The integers below are on c_mv_b (prod 2026-12-11 with 0068 and 0070 to 0077 applied). The
measurement at step 7 runs on a clone of it with 0078 to 0080 applied too, so 0081 sees what it
follows. None of 0078 to 0080 writes a bridge sidecar, so the integers hold there.

| Number | Before | After |
| --- | --- | --- |
| bridge sidecars rewritten | — | 2 (items 2559 and 2565) |
| `identities[]` entries rewritten | — | 2 |
| entries refused (no row, not taken) | — | 0 |
| collisions (condition 5 or 6) | — | 0 |
| receipts | 0 | 4: `item_sidecars` 2, `content_items` 2 |
| `json_entity_ids` failures | 2 | 0 |
| item 2565's entry `id` / `aliases` | `topic:merasimi-rifat-te` / `["topic:merasimi-tesrifat"]` | `topic:merasimi-tesrifat` / `["topic:merasimi-rifat-te"]` |
| item 2559's entry `id` / `aliases` | `topic:k-rt-sorunu` / `["topic:kurt-sorunu"]` | `topic:kurt-sorunu` / `["topic:k-rt-sorunu"]` |
| the entry's 1-based position in `identities` (2559 / 2565) | 23 / 24 | 23 / 24 (re-sorted: `ideology-…` < `kurt-sorunu` < `methodology-…`; `history-…` < `merasimi-tesrifat` < `methodology-…`) |
| `fuzzy_merges` of the two bodies | as in §2 | unchanged |
| occurrences of either old id in the two bodies | 2 each (`id`, `gi_id`) | 2 each (`aliases`, `gi_id`) |
| the two items' `content_items` rows changed | — | 2, `updated_at` only |
| rows changed in any other table | — | 0 |
| `item_sidecars` rows of another kind, or of the other 6,869 bridges, changed | — | 0 |
| a second apply | — | writes 0 (not pending) |
| other `check-corpus` checks failing | `natural_id_refs: 363` (0074's orphans, swept by §4 step 1) | the same 363; no new failure |

- "Any other table" leaves out the migration framework's own: `corpus_migrations`,
  `migration_runs` and `migration_receipts`. It also leaves out `corpus_revision`, whose one row the
  framework advances after any apply with receipts (`upgrade/rows.py:1070`).
- Population reached: 2 sidecars of c_mv_b's 6,871 bridge sidecars, both on items with served = 0.
  Not reached: the other 6,869, every entry of which names a row.
  - Read on c_mv_b 2026-12-15 (`orphan_ids5.sql`): every `identities[]` entry whose `id` names no
    row, over all bridge sidecars. Two rows came back, the two above, each with exactly 1 alias
    that names a row.
  - Each alias row's `normalized_label` equals Public's `normalized_label` of the entry's
    `display_name`, and each row is its own canonical (`orphan_ids8.sql`).
  - No other entry of either body has the new id as its id or alias (`orphan_ids7.sql`).
- Must not move: every gating scoreboard number; the identity build's input digest and plan (it
  reads served > 0 only); every served surface; the counts of `entities`, `item_entities`,
  `insight_mentions` and `identity_*`.
- No trade-rule moves: no voice, name, role or insight changes.

Step-8 spot checks (each one can fail):

- (a) The two rewritten entries equal the table above, cell for cell, `fuzzy_merges` included.
- (b) The identity build's `bridge_docs` input digest on the clone is identical before and after.
- (c) A negative control on a clone: one entry's alias pointed at a row with another label, and
  another's at a row that is not its own canonical. Apply refuses, names both, and writes nothing
  (0 receipts, every body equal).
- (d) The full `check-corpus` result set equals the before set except `json_entity_ids` going
  2 to 0; `natural_id_refs` stays at 363.
- (e) `orphan_ids5.sql` re-run after the apply returns 0 rows: a count by SQL that shares nothing
  with the migration.
- (f) The apply–undo–apply drill on a clone:
  - an aggregate hash of every `item_sidecars` row and the two `content_items` rows, taken before;
  - after the apply, the hash of the other 6,869 bridge bodies and of every other sidecar kind
    is unchanged;
  - after the undo, the whole hash equals the before hash, and the migration reads pending;
  - a second apply gives the same after-state as the first.
- (g) At step 10, on the real 12-15 dump (or the lock's dump), `orphan_ids5.sql` runs before the
  apply. A different id (`topic:k-rt-s` against `topic:k-rt-sorunu`) or a third row stops the apply
  and reopens this section. A third row is refused by apply anyway (rule, "Refused"). A different
  id fails verify's constants.

### Revision 1, after step 8 (verify's constants; the stamp's wording)

Dated: 2026-12-15T23:09Z

The step-8 reader (database's launch, 2026-12-15T23:07Z) found two places where the text above
says what the code at 1a4881200 does not:

- **Verify's constants.** The text says verify checks constants. The code read them from the same
  list file apply reads (`m0081:241`), so a wrong list passed both.
  - The revision: verify reads a module constant, `EXPECTED`. It holds the two items' natural ids
    and their `(old id, new id)` pairs, written in the module, not read from the list file.
    - The items are named by natural id: an `item_id` is the dump's (2559 and 2565 on c_mv_b).
  - Apply still reads the list file and still refuses a selection that is not the list.
  - A test pins `EXPECTED` equal to the shipped list. Another fails verify when the list names
    more than the constants.
- **The stamp.** The "Stamp" line above says the migration calls `stamp_item`. It does not, and the
  revision keeps it that way. It writes the same update (`updated_at = now()`) through `ctx.rows`,
  as 0072, 0073 and 0080 stamp.
  - `stamp_item` (`db/corpus_writer.py:500-509`) runs its own UPDATE on the connection, with no
    receipt. Calling it would leave 2 receipts, not 4, and undo could not restore the two items'
    `updated_at`.
  - Database chose "calls stamp_item". This revision does not do that, for the reason above. The
    choice goes back to database with it.
  - The "Stamp" line above is superseded by this.
- **The required test** (step 8, database's choice 2): an apply that also rewrites
  `fuzzy_merges[*].gi_id` fails verify, and nothing lands.
  - Verify already refuses any change outside `identities` (`_off`: "a key other than identities
    changed"), so this test cannot be red against the code it tests. Its red is shown against a
    mutant of verify without that check (§6, Revision 1).
- **The earlier red** (§6): the ImportError was module-wide, so all 19 tests were red for one
  reason (no module), not each for its own.

Predicted for the revision (integers):

| Number | At 1a4881200 | After the revision |
| --- | --- | --- |
| rows apply writes on c_mv_b's state | 4 (`item_sidecars` 2, `content_items` 2) | 4, the same rows and bodies (apply's code unchanged) |
| tests in the 0081 file | 19 passed | 22 passed (3 added: constants vs list, rewritten `gi_id`, `EXPECTED` = shipped list) |
| the constants test before the code change | — | 1 failed: "DID NOT RAISE VerifyFailed" |
| verify on c_mv_81's applied run, re-read with the revised code | ok | ok: "2 bridge(s) as listed, each its before-image with one entry moved; 2 item(s) stamped; json_entity_ids passes" |
| verify with `EXPECTED` naming one of the two items, on the same run | (reads the list) | fails, naming the constants |

## 5. Acceptance

Step 5, 2026-12-15T22:13Z, by a fresh reader (sonnet) that database launched. Full text:
database's scratchpad, `review/0081_step5.md`. **VERDICT: ACCEPT WITH CONDITIONS.**

Its nine conditions, and where each is folded in:

1. **Other occurrences of the old ids:** §2 counts them, 2 per body (`id` and `fuzzy_merges[0].gi_id`).
   §4 keeps `gi_id` and says why, and verify asserts the old id is in exactly `aliases` and `gi_id`.
   - This is neither of the reviewer's two options (rewrite them, or assert 0). It goes back to
     database with this record.
2. **Collisions are refused:** §4 rule, conditions 5 and 6; 0 predicted on c_mv_b (`orphan_ids7.sql`).
3. **`topic:` only:** §4 rule, condition 1. A `person:` or `org:` entry with no row is refused.
4. **An entry not taken is a refusal:** apply raises, writes nothing and names each one, with a
   scenario test (§4, "Refused").
5. **Readers:** §3 cites `rows_inputs.py:69` and `_served` (graph.py:182), `bridge_doc` :227,
   `merge_rule.py:79` and `:156`, `corpus_identity.py:316`, and the files' divergence by design.
   The Studio viewer is checked at step 7.
6. **The new body exactly:** the order of `aliases`, the re-sort of `identities` by id, and
   positions 23 and 24 unchanged (§4 table); verify asserts it.
7. **Independent verify:** constants, a recomputation from the receipts, the exactly-2 diff, and
   receipts equal to the rewritten rows (§4, "Verify"). An undo precheck, and the
   apply–undo–apply drill with hashes (spot check (f)).
8. **`stamp_item`:** called; 2 `content_items` rows and 4 receipts predicted. The tables left out of
   "any other table" are defined. The re-dated prediction (22:18Z) carries the count change.
9. **Spot checks:** (a) to (g) in §4.

### Acceptance of Revision 1 (verify's constants)

Dated: 2026-12-15T23:15:16Z, fresh reader (sonnet), launched by database

ACCEPT WITH CONDITIONS, as a prediction and a decision. The reader's text is kept in database's
scratchpad (`review/0081_rev1_step5.md`).

- **Database's decision:** the stamp stays through `ctx.rows`, not `stamp_item`. The reader
  confirmed `stamp_item` (`corpus_writer.py:500-509`) writes with no receipt, and that 0072, 0073
  and 0080 stamp through the rows layer. So the receipts stay at 4 and undo restores
  `updated_at`. Item 8 above ("`stamp_item`: called") is superseded by this.
- **The conditions:**
  1. The code change moves `gate.json`'s `code_digest` (64de5eef…), and `plan_sha256` if the plan
     hash covers code. Both are regenerated after the code lands, and run-sheet §3.12a's step-10
     comparisons take the new values.
  2. When the code lands: a grep showing verify no longer reads the list file; the pin test
     (`EXPECTED` equals the shipped list) red first; the "22 passed" output.
  3. The `gi_id` mutant and its red output are recorded in §6.
  4. The red output of each of the three new tests is stated, or it is said plainly that one has
     none.

## 6. Build

Database's go to code: 2026-12-15, after step 5 (keep `gi_id`, 4 receipts accepted).

- **Tests first:** `tests/integration/upgrade/test_m0081_bridge_ids_on_their_rows.py`, written
  before the module. Red: `ImportError: cannot import name 'm0081_bridge_ids_on_their_rows'`.
  - The two prod-shaped bodies, with neighbours, `fuzzy_merges` and a clean third bridge.
    Asserts: the exact entries; `fuzzy_merges` unchanged; every other key, bridge and sidecar kind
    unchanged; exactly the two items stamped; receipts `{"item_sidecars": 2, "content_items": 2}`;
    `json_entity_ids` 2 before and 0 after.
  - An entry whose new id sorts elsewhere moves to its place in id order; other aliases keep their
    order and the old id comes last.
  - Eight refusals, each writing nothing and naming the item and the reason: label, not canonical,
    no alias row, two alias rows, a `person:` id, the new id as another entry's id, the new id in
    another entry's aliases, two entries onto one alias.
  - A selection that is not the list (missing, extra, another old id, as `topic:k-rt-s`) is refused.
  - The dry run writes nothing. A second apply is refused; undo restores bodies and stamps exactly;
    apply again gives the same after-state. Undo refuses when a rewritten body changed after the
    apply.
  - Verify's independence: with the apply's `rewritten` patched to drop the old id from the
    aliases, verify fails and nothing lands.
  - The shipped list is the record's two entries.
- **Code:** `src/podcast_scraper/upgrade/migrations/m0081_bridge_ids_on_their_rows.py` and the list
  `src/podcast_scraper/upgrade/lists/0081_bridge_ids_on_their_rows.json` (the two items' natural
  ids and id pairs, read on c_mv_b). Not registered: batch 3's migrations register in one PR at the
  lock (run sheet §2).
  - **Apply:** selects every bridge whose identities hold an id with no row. It refuses on any entry
    the rule does not take, then on a selection that is not the list, then writes each body and the
    item's stamp through `ctx.rows`.
  - **Verify:** reads this run's receipts. It checks they are exactly the listed items' bridges and
    stamps, and recomputes each expected body from the before-image and the list (its own code,
    not `rewritten`). It checks that the old id is left only once in the entry's aliases and in
    fuzzy merges' `gi_id`, and that `json_entity_ids` passes.
  - **Undo:** the framework's: it refuses, restoring nothing, when a row changed since the apply
    (`rows.py` `undo_migration`).
- **Gates:** `make gates-changed SINCE=origin/batch-3/public`: "GATES: PASS" (pytest "744 passed,
  75 skipped"; the 0081 file alone "19 passed").
- **What the red above shows** (step 8's reader): the `ImportError` was module-wide. All 19 tests
  were red for one reason (no module), not each for its own. Tests and module are in one commit
  (1a4881200), so the order is not shown by git, and the red output was not saved.

### Build of Revision 1

After Revision 1's acceptance (§5, 2026-12-15T23:15:16Z). Outputs beside the record, in
`0081_bridge_ids_on_their_rows/`: `red_rev1.out`, `mutant_gi_id.out`, `rev1_0081.out`.

- **Tests first**, three added to the 0081 file. The red of each, against the code at 1a4881200
  (`red_rev1.out`, "2 failed, 20 passed"):
  - verify checks its own constants, not the list apply read (the list names both items, the
    constants one): `Failed: DID NOT RAISE VerifyFailed`;
  - the pin test, `EXPECTED` equals the shipped list: `AttributeError: module
    '…m0081_bridge_ids_on_their_rows' has no attribute 'EXPECTED'`;
  - an apply that also rewrites `fuzzy_merges[*].gi_id` fails verify: **no red against the code**.
    Verify's `_off` already refused it ("a key other than identities changed"), so it passed at
    once. Its red is against a mutant of verify with that check made `False and …`
    (`mutant_gi_id.out`): `Failed: DID NOT RAISE VerifyFailed`, "1 failed". The module was copied
    back after the mutant run; `git diff --stat` on it was empty.
- **Code:**
  - `EXPECTED` in the module: the two natural ids and their `(old id, new id)` pairs;
  - `verify_rows` reads `self.expected` (default `EXPECTED`), not the list file;
  - apply is unchanged but for a comment at the stamp saying why it is not `stamp_item`.
  - The grep, over the module's `verify_rows` alone, for `list_file`, `parse_list`, `load_list`
    or `read_bytes`: no line (grep exit 1). Apply's lines 198-199 still read the list.
- **Tests:** the 0081 file, "22 passed" (`.venv/bin/python -m pytest -q
  tests/integration/upgrade/test_m0081_bridge_ids_on_their_rows.py`).
- **On c_mv_81** (`rev1_0081.out`, Public's code only, no Common):
  - verify on the applied run (run 44) with `EXPECTED`: ok, "2 bridge(s) as listed, each its
    before-image with one entry moved; 2 item(s) stamped; json_entity_ids passes";
  - with `EXPECTED` naming one item: fails, "receipts name [both], the constants [one]";
  - undo (run 45): 4 restored, 0 kept;
  - the gate, regenerated on the pending state: class full, `item_sidecars` 2 and
    `content_items` 2, verify ok. `plan_sha256` is unchanged (c1c4cc52…5506), and so are the
    per-item `inputs_sha256`. `code_digest` moves from 64de5eef… to c7d122ef…, the only change in
    `0081_bridge_ids_on_their_rows.gate.json`;
  - the reapply (run 47): 4 receipts, verify ok. The list's sha256 is unchanged (70a386a8…72f1).
- Every number above equals Revision 1's prediction (§4).

## 7. Measure

Measured 2026-12-15 on `c_mv_81`, a TEMPLATE copy of c_mv_b brought to schema head
(`corpus_0036`, `corpus_0037`) with 0078, 0079 and 0080 applied. Code: Public 1a4881200.

- **Beside this record** (`0081_bridge_ids_on_their_rows/`): `prep_0081.py`, `shim.py`, the
  output `measure_0081.out` and `measure_0081.json`, and the gate report
  `0081_bridge_ids_on_their_rows.gate.json`.
- **Not in the repo:** the measure script and its driver (`measure_0081.py`, `run_0081.sh`), in
  Public's session scratchpad, `~/.cache/ptg/m/0081/`.
  - The measure imports Common's identity module for the bridge digest, and the driver's paths
    name the checkout. ADR-170's guard refuses either in a public file, as with 0080's and
    0069's rehearsal scripts.
  - The measure reads the before-state, runs the gate, the negative control, the apply, the
    second apply, the undo and the reapply, in that order, printing each.

- **The chain before it:**
  - 0078: 331 receipts, verify ok.
  - 0079 (the rehearsal files, as its record measured): 19,816 receipts, verify ok.
  - 0080: 87,919 receipts, verify ok, "81 voice(s) in 58 item(s) as listed".
  - Each equals its record's figure.
- **Common:** both scripts load Common's extensions through its entry-point shim (`shim.py`, the
  method of 0080's clone re-measure): "extensions: ['mcp', 'intelligence', 'stages']".
  - 0080 refused without its `turns_document_from_rows` hook. That hook is on Common
    `origin/review/fixes` (d8bcc0e), not on `batch-3/common`, so the prep used `review/fixes`.
  - The 0081 measure used `batch-3/common` 117c662.
- **Four runs before the one reported:**
  - 0080 refused twice: first with no Common, then on `batch-3/common`.
  - The measure's first state read called `run_checks` on a connection that had begun a
    transaction (a script bug).
  - Postgres could not resize a shared memory segment for a parallel query: this worktree's test
    container has Docker's default 64 MB `/dev/shm`.
  - The reported run sets `max_parallel_workers_per_gather=0` for the measure's sessions
    (`PGOPTIONS`). That changes plans, not results.

Before and after, against §4:

| Number | Predicted | Measured |
| --- | --- | --- |
| bridge sidecars / entries rewritten | 2 / 2 | 2 / 2 (`counts`: bridges 2, entries 2, refused 0) |
| receipts | 4: `item_sidecars` 2, `content_items` 2 | 4: `{"item_sidecars": 2, "content_items": 2}` |
| `json_entity_ids` | 2 → 0 | 2 → 0 |
| other `check-corpus` checks | `natural_id_refs` 363, no new failure | all 34 checks run; the only change is `json_entity_ids` (2, 0); `natural_id_refs` 363 before and after |
| item 2559's entry | `topic:kurt-sorunu`, aliases `["topic:k-rt-sorunu"]`, position 23 | the same, position 23 |
| item 2565's entry | `topic:merasimi-tesrifat`, aliases `["topic:merasimi-rifat-te"]`, position 24 | the same, position 24 |
| `fuzzy_merges` of the two bodies | unchanged | equal before and after |
| other sidecars (every kind, the other bridges) | unchanged | md5 over all of them equal before and after (`sidecars_other`) |
| `content_items` rows of other items | unchanged | md5 of every other item's `updated_at` equal |
| `entities` | unchanged | md5 over every row equal |
| `entities`, `item_entities`, `insight_mentions`, `identity_*`, `entity_identifiers`, `item_nodes`, `embeddings` counts | unchanged | equal (141,708; 155,859; 1,747,650; builds 3, changes 47,047; 0; 153,962; 769,937) |
| identity build's bridge input digest (`bridge_docs_from_rows`) | unchanged | `d9206d1b…fd665` before and after |
| entries with no row (`orphan_ids5.sql`'s rule) | 0 after | 2 before, 0 after; the SQL file itself, run after: 0 rows |
| a second apply | writes 0 | refused: "0081_bridge_ids_on_their_rows is applied already" |

- **The gate** (`rows.gate_report`: the apply in a transaction that is rolled back):
  - class full: "2 row(s) of content_items written", "2 row(s) of item_sidecars written";
  - "no row scoreboard registered: gated on the plan only", so no gating number was measured,
    for this change or any other rows migration here;
  - plan 2 entries, `plan_sha256` c1c4cc52…5506, `code_digest` 64de5eef…d4b2, 15 migrations
    applied before;
  - the clone after the gate equals the clone before it (sidecars, items, status).
- **The negative control** (§4 (c)):
  - `topic:merasimi-tesrifat`'s label was set to "ceremonial protocol", and `topic:kurt-sorunu`'s
    canonical to another canonical topic.
  - Apply refused and named both: "…post-1515154927178009499: topic:merasimi-rifat-te: its alias
    row topic:merasimi-tesrifat's label 'ceremonial protocol' is not its display name's;
    …post-7556576044575364143: topic:k-rt-sorunu: its alias row topic:kurt-sorunu is not its own
    canonical".
  - Nothing was written: the sidecars, the two items, other items' stamps and the status were all
    equal. The two rows were then put back.
- **The undo** (§4 (f)):
  - `undo_migration`: status ok, 4 receipts restored;
  - afterwards these equal the before-state: every sidecar, the two items' rows (`updated_at`
    included), other items' stamps, `entities`, the orphan count and the bridge digest;
  - the migration reads `undone`, and the next apply runs.
- **Apply again:** 4 receipts. The two bodies and every sidecar equal the first apply's.
- **The apply's message:** "2 bridge entr(ies) in 2 item(s) put on their row, as listed in
  0081_bridge_ids_on_their_rows.json sha256 70a386a8…72f1". Verify: "2 bridge(s) as listed, each
  its before-image with one entry moved; 2 item(s) stamped; json_entity_ids passes".
  `corpus_revision` advanced.
- **The per-item plan for step 10:** the gate report's `plan` (2 entries, sha above). Prod's dry
  run is diffed against it.
- **Derived surfaces (census):** what reads the two rows 0081 writes.
  - The identity build reads served bridges only. Its digest was measured equal.
  - The enrichers read served items only (§3).
  - The Studio viewer reads a bridge through Public's artifacts route. In rows mode that is
    `server/rows_artifacts.artifact` (`:47-48`): "None when no served episode has one there", and
    the route answers 404. So the viewer cannot reach these two served = 0 bridges (read
    2026-12-15: Studio `giBridge.ts:42` fetches `….bridge.json` through `fetchArtifactJson`).
  - Search index, views, projections: no reader of bridge sidecars was found, so no refresh step.
  - The stamp moves the two items' `updated_at`, which per-item caches key on; both items are
    served = 0.
- **Not run here:**
  - the full `upgrade verify` over every migration the clone holds (`verify_all`): 0078 to 0081
    are not registered, so the registry's verify does not reach them;
  - per-voice excerpts: 0081 changes no voice.
- **Builder's verdict: GO.** The deciding number: `json_entity_ids` 2 → 0, with the full
  `check-corpus` set otherwise equal and 0 rows written outside the two bridges and their two
  stamps.

## 8. Verdict

Filled 2026-12-16 from the two readers' reports, kept verbatim beside this record (copied from
database's scratchpad, `review/`, which is not a durable home): `review_step8.txt` (sha256
1ac59f3d…) and `review_rev1_step5.txt` (sha256 f3831053…).

- **Step 8, the original build** (2026-12-15T23:07Z, fresh reader (sonnet), launched by database;
  read origin/batch-3/public b06bf0726, ran no SQL and no tests): **ACCEPT WITH CONDITIONS.**
  - Prediction against measure: every row of §7's table equals §4, cell for cell. The prediction
    (22:18Z) precedes the code (1a4881200, 22:33:30Z).
  - Of the nine step-5 conditions, seven met. C7 (verify's independence) partly: verify read the
    same list file as apply, so its "constants" were not constants. C8: the module wrote the stamp
    through `ctx.rows`, where §4 said `stamp_item`.
  - Red-first: weak. Tests and module were in one commit, and the red was module-wide.
  - Its conditions, and where each went:
    1. Fix the constants and the stamp wording, before step 9: Revision 1 (§4), its acceptance
       (§5) and its build (§6): `EXPECTED` in the module, verify reading it, the stamp through
       `ctx.rows` as database decided.
    2. Step 10: `orphan_ids5/7/8.sql` on the 12-15 dump before the apply, and the list sha, plan
       sha and per-item `inputs_sha256` compared with the gate: run-sheet §3.12a, not yet run.
    3. Step 10: items 2559 and 2565 still served = 0 on the dump, and after the apply
       `orphan_ids5` 0, `json_entity_ids` 0, the other checks equal and the other sidecars' md5
       equal: not yet run.
    4. At the lock: a Common pin that holds 0080's hook, and `verify_all` after 0078 to 0081 are
       registered: not yet run.
    5. Optional: a test that a rewritten `gi_id` fails verify: added in Revision 1, its red shown
       against a mutant (`mutant_gi_id.out`).
- **Revision 1** (2026-12-15T23:15:16Z, fresh reader (sonnet), launched by database; read
  07405d08a, ran git only): **ACCEPT WITH CONDITIONS**, as a prediction and a decision. Its four
  conditions are met in §6's "Build of Revision 1": `code_digest` regenerated (64de5eef… to
  c7d122ef…, `plan_sha256` unchanged); the grep showing verify reads no list file; the pin test
  red first; "22 passed"; the stamp decision recorded; each new test's red stated, the `gi_id`
  one against a mutant.
- **Database's closing check on 716e73736** (Revision 1's code): `black --check` OK, and `EXPECTED`
  is present in the module. Re-read 2026-12-16 by Public: the module is unchanged from 716e73736 to
  87607db4c (`git diff --stat` empty). Its 716e73736 text under the repo's config gives
  "1 file would be left unchanged". `EXPECTED: Listed` is defined at line 47, the class default at
  :193, and verify reads `self.expected` at :260.
- **`make ci-fast`, step 8's evidence before landing:** not run on the X3. Public's and database's
  sessions run only changed-file and named-file gates there. Each of its targets is mapped instead
  to the GitHub Actions run on 716e73736, "Python application" run 49673034303, success: 15 jobs
  success, 2 skipped (`test-e2e-fast`, `test-integration-fast`). 0081's module, list and test file,
  and all of `src/podcast_scraper/upgrade/` and `tests/integration/upgrade/`, are unchanged from
  716e73736 to 6de4306e8 (`git diff --quiet`).

  | ci-fast target | CI job on 716e73736 | Verdict |
  | --- | --- | --- |
  | `format-check`, `lint`, `lint-markdown`, `type`, `check-test-policy` | `lint` (the same make targets) | success |
  | `security-fast` (bandit) | `security-quality` (`make security`: bandit and audit) | success |
  | `complexity`, `deadcode`, `docstrings`, `spelling` | `security-quality` (`make quality` is these four) | success |
  | `quality-metrics-ci` (KG enforce) | `test-unit`, its step "KG quality metrics on CI fixtures" | success |
  | `test-fast`, unit tier (`tests/unit/`, not integration or e2e) | `test-unit` (all of `tests/unit/` and `tests/guardrails/`) | success |
  | `test-fast`, integration tier (`critical_path` or app and not ml_models) | `test-integration` (every `integration` test) | success |
  | `profile-drift-check` (an `integration`, `critical_path` test file) | `test-integration` | success |
  | `test-fast`, e2e tier (`critical_path`, not nightly, not ml_models, `E2E_TEST_MODE=fast`) | `test-e2e` (every e2e not nightly, in `multi_episode` mode) | success |
  | `docs` | `docs` (`make docs`) | success |
  | `build` | `build` (`make build`) | success |
  | `check-doc-structure` | none (no workflow runs it) | run on the X3 instead, below |
  | `llms-txt-check` | none on this branch (`docs.yml` runs it on `main` only) | run on the X3 instead, below |

  - The two with no CI job are read-only doc checks, not tests. Run by Public on 6de4306e8:
    `check-doc-structure` "Documentation structure OK (10 required READMEs, 580 markdown files
    linked correctly)", EXIT=0; `llms-txt-check` "llms.txt up to date", "doc indexes complete",
    EXIT=0. The logs are beside this record: `check_doc_structure.out`, `llms_txt_check.out`.
  - CI's e2e runs in `multi_episode` mode, not ci-fast's `fast`. It is a superset by marker; the
    `fast`-mode feed itself is not run.

**Batch 3's lock rehearsal on rhx (2026-12-19): step 8's conditions 2 and 3, before the apply.**
rhx is a restore of prod's 2026-12-18 dump, brought to corpus_0037, with 0068 and 0070-0080
applied in registry order. Read-only:

- `orphan_ids5.sql`: exactly 2 entries with no row, `topic:k-rt-sorunu` (2559) and
  `topic:merasimi-rifat-te` (2565), each with one alias that is its own row (`topic:kurt-sorunu`
  61572, `topic:merasimi-tesrifat` 376366, same label); 8,177 bridge sidecars in all (6,871 on
  c_mv_b). `orphan_ids7.sql` and `orphan_ids8.sql`: the same two entries and fuzzy merges as the
  record's, nothing else naming either old id.
- Items 2559 and 2565 are served = 0.
- The gate report, `0081_bridge_ids_on_their_rows.gate.json`, measured at `rehearsal/batch-3-lock`
  a55d7a82f (clean tree, the turns hook through Common's `entry_point_shims`), in a transaction
  rolled back on rhx: `plan_sha256` c1c4cc52, `inputs_sha256` 1572e461 and 699c1ae2, both
  `written_sha256`, `rows_changed_by_table` `item_sidecars` 2 and `content_items` 2, verify ok,
  all equal to the accepted gate. Only `code_digest` moved (23d5efcd, after #2791, the turn-prefix
  fix and the held commits), as run sheet §3.12a says it would.
- `db check-corpus` before: every check PASS but `json_entity_ids` 2 (the two entries) and
  `natural_id_refs` 363 (0074's orphan quote embeddings, which the index sweeps, run sheet §4);
  the md5 of the other 23,808 sidecars 03b449b0….

**The verdict line** (added 2026-12-19 for the outcome builder, which reads the last `Verdict:`
line; it restates the readers' ACCEPT WITH CONDITIONS above, it is not a new read):

Verdict: GO WITH CONDITIONS

- **C1** The constants and the stamp wording (met: Revision 1, §4-§6).
- **C2** Before the apply, the orphan SQLs, the list, plan and input hashes against the gate (met
  on rhx, above; at the lock again on the fresh dump).
- **C3** After the apply, `orphan_ids5` 0, `json_entity_ids` 0, the other checks and sidecars
  unchanged (on rhx: §11 after the apply).
- **C4** A Common holding 0080's hook pinned, and `verify_all` after 0078-0081 registered (the
  lock; the rehearsal's Common is fcd1131a).
- **C5** A test that a rewritten `gi_id` fails verify (met: Revision 1, `mutant_gi_id.out`).

**Outcome (2026-12-20, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0080 applied) from the lock at c7db6ca64 (clean tree), 00:02:51Z, rolled back:
class `full`, `rows_changed` 4, `plan_sha256` `c1c4cc52…5506` and verify, every key equal to
§7's report but the code, digest, time, clone and snapshot; `code_digest` `ac154a04…`. Before
it, `orphan_ids5.sql` on the copy: the same 2 entries and alias rows, 8,177 bridge sidecars.
`upgrade/outcomes/0081_bridge_ids_on_their_rows.json`, outcome
ee605a6107b2cf3c5185618453361327ecc2e20cc77834a33d94039353a0ecb0. It replaces outcome 6775e325,
which this step never named.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at be89fe218 (clean trees), 2026-12-20T16:12:27Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 4, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0081_bridge_ids_on_their_rows.json`, outcome 273dea5040856e8c034ffa303966005205ca3a46914c7302e1e1610449eb8d1a. It replaces outcome ee605a61.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 2a3a35e35 (clean trees), 2026-12-21T10:13:26Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 4, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0081_bridge_ids_on_their_rows.json`, outcome 77e2d88f6342c770ea9ede936740e55fc3b5dd0da54b15b9006bf1fcc0158b75. It replaces outcome 273dea50.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 9ccdb4ad1 (clean trees), 2026-12-21T15:48:40Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 4, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0081_bridge_ids_on_their_rows.json`, outcome 2252ac301b4c5e89d52c1d5d13eb2e57a708eefb9dcfa8b501afa9ba89a728ea. It replaces outcome 77e2d88f.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 10:13:36Z to 10:14:05Z, release b87eef2, migration run 54 ok, verify ok, 4 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 09:54:40Z
Outcome sha256: 2252ac301b4c5e89d52c1d5d13eb2e57a708eefb9dcfa8b501afa9ba89a728ea
Module sha256: 40ebc9216a4dbc5414231e51378c547d1a3f5ea8cde512a80fd3eade6fb6c242

## 11. After apply / deploy

**Batch 3's lock rehearsal on rhx (2026-12-19), step 8's condition 3.** The image
`rhx-lock-common:502cdbd-fcd1131`, outcome 6775e325: dry run, ledger run 70, ok, 4 receipts, 2
items; apply, run 71, ok, 4 receipts, verify ok. After it, read-only:

- `orphan_ids5.sql`: no entry with no row (its first query returns 0 rows); 8,177 bridge
  sidecars;
- `db check-corpus`: `json_entity_ids` PASS (FAIL 2 before); every other line equal to before,
  `natural_id_refs` 363 included (0074's orphans, for the index step);
- the md5 of the other 23,808 sidecars equals before (03b449b0…).
- Not run on rhx: the undo (the receipts' bodies are the old ones; tested on fixtures and on
  c_mv_81).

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

- The 12-15 dump's two ids: infra's message gives the second as `topic:k-rt-s`. Not read; that is
  spot check (g) at step 10.
- File-mode readers: whether either item's bridge file exists on a disk a file-mode reader walks.
  Prod serves from rows. The files keep the old ids by design (§3).
- The Studio viewer: read at step 7, rows mode only (§7, census). In file mode the route reads the
  file on disk, with no served filter; whether those files exist is the file-mode item above.
- Step 7 ran on Common `review/fixes` for 0080 (its hook is not on `batch-3/common` yet) and
  `batch-3/common` for 0081. The lock's chain runs on whatever Common the lock pins.
- No gating scoreboard number was measured: no row scoreboard is registered (the gate says so).
- `verify_all` (every applied migration's verify, after 0081) was not run: 0078 to 0081 are not
  registered.
- Common's `cil_parity.py:817-920` calls the bridge id helpers. It is a parity checker, and its
  source of bridges is not traced.
- The search index and the views: a grep of Public and Common found no reader of bridge
  sidecars there. The grep is not exhaustive.
- `make ci-fast` (step 8, before landing): not run as one target. Its targets are mapped to
  716e73736's CI run, and its two doc checks with no CI job were run on 6de4306e8 (§8). Not run
  anywhere: e2e in ci-fast's `fast` mode (CI runs `multi_episode`), and `cleanup-processes`, which
  checks nothing.
- The registry position: 0081, `to_version` 2.8.31, after 0080, in the batch 3 order (run-sheet §2).
  None of batch 3's changes writes a bridge sidecar, so nothing before it changes its population.
  0069's identity build after it does not read served = 0 bridges.
