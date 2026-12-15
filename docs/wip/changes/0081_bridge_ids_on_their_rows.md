---
id: 0081_bridge_ids_on_their_rows
class: full
status: open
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
  (ids that were rows and became aliases), into the same shape this change writes: the row's id in
  `id`, the folded id in `aliases`. Its map holds ids that were rows, and neither of these two ids
  ever was, so it left them (it did rewrite both bodies, above).
- The mint: Public `graph_id_utils.topic_node_id` at batch-3/public 3037bb5de gives
  "teşrifat merasimi" → `topic:merasimi-tesrifat` and "kürt sorunu" → `topic:kurt-sorunu`.
- Batch 3's other changes (0068, 0070 to 0080, Common's 0074 and 0076): no record names a bridge
  sidecar write. 0072 and 0073 write `speaker_diagnostics`; 0080 writes `turns`. So none fixes or
  moves these two.
- The readers of `identities[].id` (audited 2026-12-15, below): none changes its output today.

## 2. Outcome and baseline

The change's own outcome: `json_entity_ids`' failures, from `db check-corpus --only
json_entity_ids`.

| Snapshot | Command | Result |
| --- | --- | --- |
| c_mv_b (prod 2026-12-11, 0068 and 0070 to 0077 applied), prod's image sha-9c5d66e | `python -m podcast_scraper.cli db check-corpus` | `FAIL json_entity_ids: 2` |
| c_mv_b, batch-3/public 3037bb5de | the same, `PYTHONPATH=src` | `FAIL json_entity_ids: 2` |
| prod 2026-12-15 dump (infra's drill) | the same, prod's image | `json_entity_ids` failed on 2 rows |

The two, read on c_mv_b (`item_sidecars` kind `bridge`, `body -> 'identities'`):

| Item (served) | Entry `id` (no row) | `display_name` | `aliases` | The alias's row |
| --- | --- | --- | --- | --- |
| 2565 `…post-1515154927178009499` (0) | `topic:merasimi-rifat-te` | teşrifat merasimi | `["topic:merasimi-tesrifat"]` | `topic:merasimi-tesrifat`, label "teşrifat merasimi", its own canonical |
| 2559 `…post-7556576044575364143` (0) | `topic:k-rt-sorunu` | kürt sorunu | `["topic:kurt-sorunu"]` | `topic:kurt-sorunu`, label "kürt sorunu", its own canonical |

- Both items' `item_entities` link the alias's row. The entry's `id` is an older mint that dropped
  the non-ASCII letter (ş, ü).
- Infra's drill message named the second id `topic:k-rt-s`. On c_mv_b it is `topic:k-rt-sorunu`.
  Which is the 12-15 dump's is read at step 10.
- Gating scoreboard numbers: the change targets none. Its population is served = 0, and the
  scoreboard reads the served corpus. They are measured before and after at step 7 by the gate.

## 3. Diagnosis by loss

One cause, the whole population: a bridge written before the mint transliterated non-ASCII letters
kept the old mint in `identities[].id`, and the alias it carries is today's mint, which is the row.
Nothing else in the corpus fails the check (`json_entity_ids: 2`, both this cause).

Who reads `identities[].id`, and whether the two change their output today (audited 2026-12-15;
the identity build's filter was read directly, the rest are from a sonnet reader's report with
file:line citations):

- Common `identity/db/corpus_identity.py:227-258` `bridge_rows` (the identity build's input):
  `.where(content_items.c.served > 0)` at :255. Both items are served = 0, so the build never reads
  these bodies, and its input digest (`bridge_docs`, over the rows read) does not include them.
- Public `server/cil_digest_topics.py:144` emits topic `(id, label)`, but only in file mode. In
  rows mode, `cil_digest_topics_for_rows` returns `intents.item_topic_pills` first (read directly:
  the `corpus_served_from_rows()` branch).
- Public `server/routes/corpus_library.py:927` counts identities by source and never reads `id`.
  Rows mode does not read the sidecar.
- Common `person_web.py:1044` gathers ids into a set used only to keep or drop person rows; a
  topic id never matches one.
- Common `cil_queries.py`, `transcript_chunk_lift.py` and `name_report.py` read bridge files
  (file mode), not rows.
- Not determined: whether the two items' bridge files exist on any disk that a file-mode reader
  walks. Prod serves from rows.

## 4. Prediction

Dated: 2026-12-15T22:08Z

The rule, general:

- For every `item_sidecars` row of kind `bridge`, every `identities[]` entry whose `id` names no
  `entities.natural_id` is rewritten when all of these hold:
  - exactly one of its `aliases` names an `entities` row;
  - that row's `normalized_label` equals `normalized_label(display_name)`, with Public's
    `db.corpus_entities.normalized_label`;
  - that row is its own canonical.
- The rewrite: the entry's `id` becomes that alias, its `aliases` lose that alias and gain the old
  `id`, and every other key of the entry and of the body stays as it was.
- An entry the rule does not take is listed, not rewritten.
- The receipt holds the sidecar's whole old body. Undo restores it from the receipt.
- Verify is `json_entity_ids` itself, plus a body diff: each rewritten body differs from its
  receipt only in the rewritten entries' `id` and `aliases`.

On c_mv_b (prod 2026-12-11 with 0068 and 0070 to 0077 applied). The measurement at step 7 runs on
a clone of it with 0078 to 0080 applied too, so 0081 sees what it follows. None of 0078 to 0080
writes a bridge sidecar, so the integers below hold there.

| Number | Before | After |
| --- | --- | --- |
| bridge sidecars rewritten | — | 2 (items 2559 and 2565) |
| `identities[]` entries rewritten | — | 2 |
| entries with an id naming no row, listed and not rewritten | — | 0 |
| receipts | 0 | 2 |
| `json_entity_ids` failures | 2 | 0 |
| item 2565's entry `id` / `aliases` | `topic:merasimi-rifat-te` / `["topic:merasimi-tesrifat"]` | `topic:merasimi-tesrifat` / `["topic:merasimi-rifat-te"]` |
| item 2559's entry `id` / `aliases` | `topic:k-rt-sorunu` / `["topic:kurt-sorunu"]` | `topic:kurt-sorunu` / `["topic:k-rt-sorunu"]` |
| rows changed in any table but `item_sidecars` | — | 0 |
| `item_sidecars` rows changed of another kind | — | 0 |
| other `check-corpus` checks failing | `natural_id_refs: 363` (0074's orphans, swept by §4 step 1) | the same 363; no new failure |

- Population reached: 2 sidecars of c_mv_b's 6,871 bridge sidecars, both on items with served = 0.
  Not reached: the other 6,869, every entry of which names a row.
  - Read on c_mv_b 2026-12-15 (`~/.cache/ptg/m/orphan_ids5.sql`, read only): every `identities[]`
    entry whose `id` names no row, over all bridge sidecars. Two rows came back, the two above,
    each with exactly 1 alias that names a row.
  - Each alias row's `normalized_label` equals Public's `normalized_label` of the entry's
    `display_name` ("teşrifat merasimi", "kürt sorunu"), and each row is its own canonical.
- Must not move: every gating scoreboard number; the identity build's input digest and plan (it
  reads served > 0 only); every served surface; the counts of `entities`, `item_entities`,
  `insight_mentions` and `identity_*`.
- No trade-rule moves: no voice, name, role or insight changes.

## 5. Acceptance

_TODO: a fresh reader's step-5 verdict, launched by database._

## 6. Build

_TODO_

## 7. Measure

_TODO_

## 8. Verdict

_TODO_

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- The 12-15 dump's two ids: infra's message gives the second as `topic:k-rt-s`. Not read; that is
  step 10's plan diff.
- File-mode readers: whether either item's bridge file exists on a disk a file-mode reader walks.
  Prod serves from rows.
- The Studio viewer's bridge data source: not traced (the audit's reader did not determine it).
- The registry position: 0081, `to_version` 2.8.31, after 0080, in the batch 3 order (run-sheet §2).
  None of batch 3's changes writes a bridge sidecar, so nothing before it changes its population.
  0069's identity build after it does not read served = 0 bridges.
