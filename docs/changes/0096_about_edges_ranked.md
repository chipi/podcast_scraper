---
id: 0096_about_edges_ranked
class: full
status: open
issue: Common #222 (step 2, the stored rows)
touches:
  - src/podcast_scraper/upgrade/migrations/m0096_about_edges_ranked.py
  - tests/integration/upgrade/test_m0096_about_edges_ranked.py
  - src/podcast_scraper/upgrade/registry.py
  - tests/unit/upgrade/test_batch3_registry_order.py
  - docs/guides/CORPUS_UPGRADE.md
---

# 0096: each insight keeps its best 2 ABOUT edges at a cosine of 0.25 or more, scored

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

Bars: eval-data PLAN_0096 (registered 04768622, amended 490d95bc); §4's expected after revises it.

## 1. Intake

- **The ask:** Common #222 step 2. Topic alignment wrote one ABOUT edge for every insight-topic
  pair, with no confidence, which undid #664 (a topic or storyline page showed quotes about
  something else). Common's fix for new runs is `ingestion/b5-common` 72e9bf70: `rank_about_edges`
  (`stages/gi/about_edges.py:81`), each insight's best 2 topics at a cosine of 0.25 or more, the
  cosine as the edge's `confidence`, no edge for an insight whose best topic is under the floor.
  This migration applies the same rule to the stored rows.
- **Where it was found:** Common's commit message of 72e9bf70 ("Not covered: the existing rows").
- **Rows:** `corpus.insight_mentions` with `kind = 'ABOUT'` (`insight_id`, `entity_id`, `item_id`,
  `rank`, `confidence`).
- **Who reads them:** the graph and the topic and storyline pages (`db/graph.py`, which ranks a
  topic's insights through `insight_mentions_entity_rank_idx`), and `persons/top`, which ranks a
  person's topics by how many of their quoted insights are ABOUT each: a count of edges, not a
  sum of `confidence` (`db/projections.py:35-38`, `:452-458`).

## 2. Outcome and baseline

The outcome: every insight that has a stored vector, and whose ABOUT edges all point to topics with a stored
`kg_topic` vector, keeps at most its 2 best ABOUT edges at a cosine of 0.25 or more, each with its cosine as
`confidence`. An insight whose best topic is under the floor keeps none. Every other insight is left as it is.
Nothing else changes. Of the insight's edges that tie on cosine, the one with the lower `entity_id` comes first
here (the rows are read in that order and the sort is stable); Common's new runs break a tie by the KG's topic
order. The two differ only on exact ties.

Eval's baseline, read-only as `corpus_ro` (eval-data `projects/about-edges/`, `measure.py`, `a45b.sql`). It was read on
two databases: `rhx_clone_rebuild4` (schema 0039, before 0085-0095; eval-data db8d07ae) and `g95` (0085 and 0087-0095
applied, schema 0042; eval-data c1455950). `g95` is the state 0096 meets in prod's order.

| As stored | `rhx_clone_rebuild4` | `g95` |
| --- | ---: | ---: |
| `insights` rows | 177,079 | 177,077 |
| shown (`insight_shown`, ADMIN) | 173,818 | 173,816 |
| ABOUT rows in `insight_mentions` | 1,762,693 | 1,762,673 |
| with a `confidence` | 0 | 0 |
| ABOUT per insight, median / p90 / max (all insights) | 10 / 10 / 10 | 10 / 10 / 10 |
| insights with no ABOUT edge | 255 | 255 |
| insights with no stored `insight` vector, and with ABOUT edges | 3,154 | 3,154 |
| `kg_topic` vectors | 39,295 | 39,295 |
| `MENTIONS_*` rows | 39,389 | not read |

The 255 with no edge are on items with no KG topics. The 20 fewer ABOUT rows and 2 fewer insights on `g95` are 0085's
deletes (its gate: `insight_mentions` 20, `insights_deleted` 2).

The 50 registered topics (eval-data `projects/about-edges/topics.json`; drawn and registered at ac568130, listed in
`REGISTRATION.md`). Medians over the 50, read through Public 6963412a0's own rules (`_about_set`, the
`topic_relations` projection rule, `first_speakers`, the arc's ISO weeks):

| Surface | Before (both databases, equal on every topic) |
| --- | ---: |
| topic insights | 42 (2,348 in total) |
| shares_insight relations | 9 |
| perspectives (distinct canonical speakers) | 2; 30 of 50 topics have 2 or more |
| conversation arc, weeks | 1; 0 topics empty |
| topic consensus | not built on either clone (no `topic_consensus` build) |

On both databases, the recomputed shares_insight count equals the published build's stored rows on all 50 topics.
`a45b.sql` reproduces every "before" figure above on `rhx_clone_rebuild4`, with 0 mismatches, so prod's paste is
comparable one for one.

## 3. Diagnosis by loss

One cause: Common's topic alignment writes an ABOUT edge for every insight and every KG topic of its episode, with no
confidence (Common #222; `topic_alignment.py:65-75`, called from `passes.py:316-318` and `repair.py:367-369`).
`rank_about_edges` exists (`stages/gi/about_edges.py`, #664: best 2 at floor 0.25), but the rows path never calls it. So
an insight is "about" all ten of its episode's topics, and a topic's insights are its episodes' insights. Every surface
that reads ABOUT inherits that: a topic page's list, its related topics, its perspectives, persons' top topics and topic
consensus.

What the rule removes: every ABOUT edge outside an insight's best 2 by cosine, and every edge under 0.25. The rule and
its cutoffs are Fintel's measurement on the extension's dev corpus (#222 comment 8118341855: best 2 at 0.25 gives 1.81
edges per insight, 91 of 1,591 insights with none). The operator-read answers (#222 comment 8119071986) add:

- compare against label plus description, the stored `kg_topic` vectors;
- for an insight with no stored vector, compute one on CPU with the same model (answer 2(a)); and
- an insight under the floor gets no edge (answer 2(b), not (c) or (d): "the pairs read at 0.27 to 0.31 were off the
  subject").

**Where 0096 departs from the answers, for the record:** 0096 computes no embedding. It leaves the 3,154 insights with
no stored vector untouched, still holding their 31,288 all-to-all edges, where answer 2(a) asks for vectors computed on
CPU. It also leaves untouched the 65 insights with an edge to a topic that has no `kg_topic` vector (650 edges). 0096's
§4 names "a later step" for both. Until that step runs, those 3,219 insights keep today's 10 edges, and they're the
whole of the after's `max` 10.

The loss to read: the edges deleted, and the insights that end with none (5,796 under the floor, plus the 255 that had
none).

## 4. Prediction

Dated: 2026-12-27T17:54Z

Before any 0096 code ran. Eval's read is 0096's own rule (as its §4 fixes it, and as its tests pin it) applied to the
stored rows. That's `measure.py <out> 0096 <db>`: each insight's stored ABOUT edges, scored by Common's
`rank_about_edges` with the stored vectors handed in (no embedding computed), top 2 at 0.25, ties in stored order.
Read-only, on both databases (eval-data c1455950; outputs `result_0096_rebuild4.json` and `result_0096_g95.json`).

| The apply, predicted | `rhx_clone_rebuild4` | `g95` |
| --- | ---: | ---: |
| insights ranked (both vectors present) | 173,605 | 173,603 |
| `insight_mentions` rows deleted | 1,404,913 | 1,404,897 |
| `confidence` set (kept edges) | 325,842 | 325,838 |
| insights emptied (best topic under 0.25) | 5,796 | 5,796 |
| left as they are, `no_vector` (insights / edges) | 3,154 / 31,288 | 3,154 / 31,288 |
| left as they are, `topic_vector_missing` (insights / edges) | 65 / 650 | 65 / 650 |
| receipts (deletes plus confidence updates) | 1,730,755 | 1,730,735 |

| After, predicted | `rhx_clone_rebuild4` | `g95` |
| --- | ---: | ---: |
| ABOUT rows | 357,780 | 357,776 |
| with a `confidence` | 325,842 | 325,838 |
| per insight, median / p90 / max | 2 / 2 / 10 | 2 / 2 / 10 |
| insights with no ABOUT edge | 6,051 | 6,051 |

The max of 10 is the 3,219 insights left as they are. The 6,051 are 5,796 emptied plus 255 with none before.

**Against Eval's registered simulation:** the simulation (`result.json`, db8d07ae) computed vectors for the
insights with none, and so differs here. It predicts 331,887 edges, max 2 and 6,165 with none. 0096 predicts 357,780
(+25,893: the untouched 31,288 edges, minus the edges the simulation kept for them), max 10, and 6,051 with none. The 50
topics are unaffected. Their four counts are identical, topic by topic, under the simulation and under 0096's rule, on
both databases:

| 50 topics, median | Before | After (0096 rule; simulation equal) |
| --- | ---: | ---: |
| topic insights | 42 (2,348) | 7 (390) |
| shares_insight relations | 9 | 3.5 |
| perspectives | 2 (30 of 50 with 2+) | 1 (20 of 50 with 2+) |
| conversation arc, weeks | 1 (0 empty) | 1 (2 empty) |
| topic consensus | not built | 2 pairs on 1 topic, against 13 on 9 under stored edges (`consensus.json`, 56cddbac, rebuild4) |

**Must not move:** `MENTIONS_*` rows; every column of `insight_mentions` except `confidence` on kept rows; `insights`,
`evidence` and `insight_support`; every other table except the receipts.

**Second apply:** writes nothing. **Undo:** every deleted row and every old `confidence` (NULL) back, and `a45b.sql`
on the copy equal to its before output, byte for byte.

**Derived surfaces:** the projections build (`topic_relations`, `topic_speakers`, `person_rankings`), and the topic
consensus re-run as rung 4, separate from 0096. No stored search-index field derives from ABOUT (PLAN_0096's amendment,
490d95bc). Topic-scoped search results change at read time.

**Tolerances**, as registered in PLAN_0096 (04768622; the expected values there are the simulation's, revised here
for 0096's untouched insights):

- ABOUT rows: 357,776 on a copy of `g95`'s state, plus or minus 0.5%. The stored vectors are used as stored, so the
  margin is for ties only.
- `confidence` set on every kept, ranked edge (325,838), exactly. NULL on the 31,938 untouched edges.
- Per insight median / p90 / max: 2 / 2 / 10, exactly.
- Insights with none: 6,051, plus or minus 1%.
- The 50 topics' four counts: exactly the table above, topic by topic (`result_0096_g95.json`).
- Stored shares_insight after the projections build equals the recompute, on all 50 topics.

**Bars:** PLAN_0096's registration, eval-data `projects/about-edges/PLAN_0096.md` (04768622, amended 490d95bc).
This §4 revises its expected after for 0096's untouched insights; the bars and tolerances are otherwise as registered.

Not covered: whether each kept edge is right (a labelled sample of insight-topic pairs is its own step); prod's own
counts (A45(b), same 50 topics); the later step for the 3,219 untouched insights.

Dated: 2026-12-27T20:22Z (amendment, before any measured run). The module now refuses a stale vector (its text_hash against the current text) and so leaves untouched an edge whose topic vector was built from another node's text. Eval counted both on pub0096 (g95's copy) with Public 28bb3531e's own text_hash and kg_topic_embed_text (eval-data 9a428404, projects/about-edges/stale96.py): insight vectors stale 0, kg_topic vectors stale 0, kg_topic vectors with no node text 0, ABOUT edges to a non-canonical topic member 0; an independent SQL check of the insight hashes gives 0 mismatches. The kg_topic check was not recomputed independently in SQL. So the prediction above stands unchanged: 357,776 edges, 2/2/10, 6,051 with none, confidences 325,838, topic_vector_missing 65 insights / 650 edges.

## 5. Acceptance

**Independent reviewer (Ingestion, 2026-12-27): ACCEPT.**

First read: not accepted, 7 findings.

- 1: verify's per-edge dot against apply's stacked matmul. They disagree at float32 on 85,689 of 109,066 random
  384-d edges.
- 2: a pair's cosine depends on the stack size. They disagree on 16,869 of 20,000 edges.
- 3: stored vectors were used with no text_hash check.
- 4-7: record and line fixes.

Re-read: all 7 fixed.

- 1-2: one per-pair `cosine()`, used by `rank_about` and by `verify_rows`.
- 3: the insight hash is over `insights.text` stripped, as Common's index embeds it (index_rows_db.py:47-53). The
  topic hash is over `kg_topic_embed_text(item_nodes.props)`, as `_kg_vector_row` embeds it (search/indexer.py:204-215,
  :263).
- 4-7: in this record.

One new finding, A: §4's counts were measured without the currency rules. Closed by §4's dated amendment, made before
any measured run: stale vectors 0 and edges to non-canonical members 0 (Eval, eval-data 9a428404). §4 stands.

Judged sound:

- the rule matches Common's `rank_about_edges` (normalised float32, a floor of `>=`, a stable sort descending, top 2);
- the keys: an insight by natural_id; a kg_topic by the item's natural_id, `#`, then the topic's natural_id;
- the model is all-MiniLM-L6-v2 on both sides;
- `topic_vector_missing` leaves the whole insight as it is;
- the canonical-group case fails safe: a mismatch is counted untouched, and is never scored against another text.

The undo restores byte for byte on the test data; the clone has not checked it yet.

Mutants (Database's run; the reviewer checked each kill reason in the test file):

1. A stacked matmul: killed by the 384-d verify test and the stacked-vs-alone test.
2. The insight hash check removed: killed by the changed-text test.
3. The topic hash check removed: killed by the changed-node-text test.
4. `.strip()` removed: survived, then killed after the "spaced" fixture was added (its stored text has a trailing
   space, and its vector's hash is of the stripped text).
5. `>=` to `>`: survived, then killed by the at-the-floor test (sixteen 0.25s have a float32 norm of exactly 1).
6. `edges[0].ivec` to `edges[-1].ivec`: equivalent, since every edge row of an insight joins the same embedding row.

Not covered by this review: the clone's measured run and outcome file (§7); the undo on a clone; whether each kept
edge is the right topic (no labelled sample); prod's own counts; the later step for the untouched insights; the
difference between the stored topic text and Common's new runs' text (a separate Common change); and an independent
SQL check of the kg_topic stale count.

## 6. Build

- **Module:** `src/podcast_scraper/upgrade/migrations/m0096_about_edges_ranked.py`
  (`AboutEdgesRankedMigration`, to_version 2.8.46), registered after m0095. It reads the ABOUT
  edges 2000 insights at a time with both vectors and the texts they were made of, ranks each
  insight with `rank_about`, deletes the edges outside the result and sets the kept edges'
  `confidence` to the cosine, through `ctx.rows`, one receipt per edge changed.
  - **One cosine:** `cosine()`, the dot of the two normalised float32 vectors of one pair, scores
    in apply and in verify. A matmul over the insight's topics (the first draft) rounds by the
    number of topics stacked, so apply's value could differ from verify's per-edge recompute on
    384-d vectors, and a kept edge "already holding its cosine" was not reliably skipped. The
    ranking is Common's `rank_about_edges` (cosine, floor >= 0.25, stable descending sort, first
    2); the cosine differs from Common's matmul by float32 rounding only (the equality test
    compares at 1e-6).
  - **Current vectors only:** an insight vector counts only if `embeddings.text_hash` is
    `text_hash` (`db/embeddings.py:35`) of the insight's stripped `insights.text`; a `kg_topic`
    vector only if it is `text_hash` of `kg_topic_embed_text` (`search/indexer.py:204`) of the
    item node's `item_nodes.props`, the functions the index writes them with. A mismatch is
    `no_vector` (insight) or `topic_vector_missing` (topic), and the insight is left as it is.
  - A kept edge that already holds its cosine (as a REAL) is not written, so a rerun on
    conforming rows writes nothing. `verify_rows` fails on an insight with more than 2 scorable
    edges, an edge under the floor, or a confidence that is not its cosine.
- **Tests:** `tests/integration/upgrade/test_m0096_about_edges_ranked.py`, on the repo's test
  database: best 2 at the floor kept and scored; under-floor edges removed and the insight left
  with none; no vector untouched and counted; a topic without a vector untouched and counted;
  conforming rows not written; a second apply refused with nothing written; undo restores every
  edge and confidence; verify fails on a third edge, an under-floor edge and a wrong confidence;
  equality with Common's ranking; with encoder-like vectors (10 topics, 8 insights, 384-d
  float32, seed 96) verify passes and each stored confidence is the pair's own dot; a pair's
  cosine is the same alone or with 9 other topics; an insight whose text changed since its vector
  is untouched and counted `no_vector`; an edge to a topic whose node text changed leaves its
  insight untouched and counted `topic_vector_missing`; an insight whose stored text has a trailing
  space is matched by its stripped text's hash; a cosine of exactly 0.25 is kept. 16 tests, all
  passing: `16 passed` (`pytest -p shim ... tests/integration/upgrade/test_m0096_about_edges_ranked.py`,
  the module loaded from the draft by a test-only plugin until the record's step 5 passes).
- **Red, then green:** before the module existed the file failed collection (ImportError). After
  the independent review, the four new tests failed on the first draft (verify: `7 have an edge
  whose confidence is not its cosine`; the stacked-cosine test `0.5129239559173584 !=
  0.5129240155220032`; the two stale-text tests: edges rewritten instead of left) and pass on the
  fix.
- **Mutants** (`replay-proven-fix/scripts/mutate.py`, `--precheck py_compile`, the test file as the
  check, each restored by checksum):

  | # | Mutant | Result |
  | --- | --- | --- |
  | 1 | `rank_about` scores by one matmul over the stacked topics | killed: `test_verify_passes_and_confidence_is_the_per_pair_dot_on_encoder_like_vectors`, `test_a_pairs_cosine_does_not_depend_on_the_other_topics_stacked_with_it` |
  | 2 | the insight `text_hash` check removed | killed: `test_an_insight_whose_text_changed_since_its_vector_is_untouched_and_counted` |
  | 3 | the topic `text_hash` check removed | killed: `test_an_edge_to_a_topic_whose_node_text_changed_leaves_its_insight_untouched` |
  | 4 | `.strip()` removed from the insight text | survived the first 14 tests; `spaced` fixture and `test_an_insights_text_is_hashed_stripped_as_the_index_embeds_it` added; now killed by that test and `test_an_insight_without_a_vector_is_untouched_and_counted` |
  | 5 | `>= floor` changed to `> floor` | survived the first 14 tests; `test_a_cosine_exactly_at_the_floor_is_kept` added; now killed by it |
  | 6 | `edges[0].ivec` changed to `edges[-1].ivec` | survived: equivalent (every edge row of an insight joins the same `insights` row and so the same `embeddings` insight row, so `ivec` is the same on each) |

## 7. Measure

Dated: 2026-12-28T11:45Z

**The base.** `pub0096` is a copy of `g95` (0091 to 0094 applied, 0095 undone). 0095 comes before 0096 in the
registry, so it was applied for real first, as `migrator` (`PODCAST_DATABASE_MIGRATOR_URL`
`postgresql+psycopg://migrator@127.0.0.1:33400/pub0096`, no password in the URL; the password came from libpq's pgpass
by path): `upgrade run --database --to 2.8.45 --yes`, 10:38Z, exit 0, run 157: ok, 70 receipts, 47 items. Its outcome
hook accepted 0095's shipped outcome (measured on `g95`, the same applied set). The tree was d016fbfbb.

**The gate.** `scripts/measure/corpus_change_gate.py --migration 0096_about_edges_ranked --database-url
postgresql+psycopg://migrator@127.0.0.1:33400/pub0096 --snapshot prod-pg-20261218T203156Z-2661f7e219c6 --out
<scratch>/0096_clean.gate.json`, rolled back, from a clean tree at d016fbfbb (a detached worktree: the first run, from the
tree that held the other outcomes' changes, reported `dirty: true` and was discarded; it differed from this one only in
`code` and `measured_at`), finished 11:44Z: exit 0, `computed_class: full`, `rows_changed` 1,730,735 (all
`insight_mentions`), `gating_moves` {}, verify ok ("every scorable insight keeps its best 2 ABOUT edges at the floor,
scored"), `code_digest` `8046ce9ae95a…`. The report is `0096_about_edges_ranked.gate.json`.

**Measured against §4 (g95 column, and the 20:22Z amendment):**

| Count | Measured | Predicted | Difference |
| --- | ---: | ---: | ---: |
| insights ranked | 173,603 | 173,603 | 0 |
| `insight_mentions` rows deleted | 1,404,897 | 1,404,897 | 0 |
| `confidence` set (kept edges) | 325,838 | 325,838 | 0 |
| insights emptied | 5,796 | 5,796 | 0 |
| `no_vector` insights | 3,154 | 3,154 | 0 |
| `topic_vector_missing` insights | 65 | 65 | 0 |
| receipts (deletes plus confidence updates) | 1,730,735 | 1,730,735 | 0 |
| ABOUT rows after | 357,776 | 357,776 | 0 |
| insights with no ABOUT edge after | 6,051 | 6,051 | 0 |

ABOUT rows after is derived, not read after an apply: `pub0096` held 1,762,673 ABOUT rows (read-only, as `corpus_ro`),
less the 1,404,897 the gate deleted. Insights with none is 255 now (read-only, `not exists` over `insight_mentions`)
plus the 5,796 emptied. Not read after an apply: `topic_vector_missing` edges (650), the median / p90 / max per insight,
the 50 topics' four counts, and the null `confidence` count among scorable insights; the gate reports none of them.

**Outcome:** `build_outcome.py --migration 0096_about_edges_ranked` exited 1: "the record's last verdict is not GO".
§8 has no Verdict yet, so no outcome file exists and the real apply, the undo and the re-apply were not run (the outcome
hook refuses an apply of a migration with no shipped outcome; that refusal was not tried). Next: step 8's review.

### The clone drill

Dated: 2026-12-28T13:10Z (`date -u`). On `pub0096`, tree 3aa9ec9b6, the outcome above in place. Writes as `migrator`
(`PODCAST_DATABASE_MIGRATOR_URL` `postgresql+psycopg://migrator@127.0.0.1:33400/pub0096`, password from libpq's pgpass by
path), reads as `corpus_ro`.

- Apply: `python -m podcast_scraper.cli upgrade run --database --to 2.8.46 --yes`, 11:57Z to 12:21Z, exit 0,
  `[apply] run 160: ok, 1730735 receipt(s), 3948 item(s)`.
- Undo: `upgrade undo --migration 0096_about_edges_ranked --yes`, 12:23Z to 12:35Z, exit 0,
  `[undo] run 161: ok, 1730735 receipt(s), 3948 item(s)`.
- Re-apply: the same `upgrade run` as the apply, 12:37Z to 13:09Z, exit 0, `[apply] run 162: ok, 1730735 receipt(s), 3948 item(s)`.
- A further `upgrade run --database --to 2.8.46 --yes`, 13:09Z, exit 0: `Up to date - no pending migration on rows.`
  (it wrote nothing; no new run).

Post-apply reads, after run 160 (`a45b.sql` with `psql -A`, `digests.sql`, and a query of the counts below; eval-data
06091a60). After run 162 only the count query was read again, and gave the same figures:

| Read | Expected (§4) | Measured | |
| --- | ---: | ---: | --- |
| ABOUT rows | 357,776 | 357,776 | pass |
| with a `confidence` | 325,838 | 325,838 | pass |
| NULL `confidence` | 31,938 | 31,938 | pass |
| insights with no ABOUT edge | 6,051 | 6,051 | pass |
| per insight median / p90 / max | 2 / 2 / 10 | 2 / 2 / 10 | pass |
| NULL-confidence edges of insights with a stored vector (`topic_vector_missing`) | 650 | 650 | pass |
| NULL-confidence edges of insights with no stored vector (`no_vector`) | 31,288 | 31,288 | pass |
| `confidence` under 0.25 | 0 | 0 | pass |
| 50 topics, four counts, topic by topic (`result_0096_g95.json`) | equal | 0 of 50 differ | pass |
| 50 topics, medians: insights / shares_insight / perspectives / arc weeks | 7 / 3.5 / 1 / 1 | 7 / 3.5 / 1 / 1 | pass |
| 50 topics: insights in total; with 2 or more perspectives; arc empty | 390; 20; 2 | 390; 20; 2 | pass |
| `MENTIONS_*`, `insights`, `evidence`, `insight_support`, `embeddings` digests | equal to before | equal | pass |
| stored shares_insight equals the recompute after the projections build | equal | not measured | NOT MEASURED |

The projections build (`db build-projections`) runs as `pipeline_rw`, whose credential this drill was not given, so it
was not run; the published build's stored shares_insight rows are the before ones (0 of 50 equal the new recompute).
Not predicted by §4, measured: 3,076 insights hold 10 edges.

After the undo (run 161): ABOUT rows 1,762,673, none with a `confidence`, median / p90 / max 10 / 10 / 10, 255 with none;
`a45b.sql` output byte-equal to the output before the apply (`cmp`) and to eval-data's `a45b_pub0096_before.txt`;
`digests.sql` equal to before. `pub0096` is left with 0096 applied (run 162).

## 8. Verdict

Dated: 2026-12-28T11:53:54Z

**The builder's verdict (Database).** The gate on `pub0096` at d016fbfbb (§7: rolled back, clean tree,
`computed_class: full`, `gating_moves` {}, verify ok) measured every number §4 predicted, g95 column and
20:22Z amendment, with a difference of 0: insights ranked 173,603, `insight_mentions` rows deleted 1,404,897,
`confidence` set 325,838, insights emptied 5,796, `no_vector` 3,154, `topic_vector_missing` 65, receipts
1,730,735. ABOUT rows after (357,776) and insights with no ABOUT edge (6,051) are derived from pre-counts, not
read after an apply. The median / p90 / max, the NULL `confidence` count, the 650 edges and the 50 topics' four
counts were not read. They are read on the clone's real apply (C4), and the undo and a second apply (C5)
are run there too. This verdict is GO WITH CONDITIONS: nothing here is a miss against §4, and the unread rows
are conditions, not assumed passes.

Review budget: minutes 10, tokens 150000

A fresh sonnet agent launched by the public session ran the review below at 3aa9ec9b6 and ran nothing.

```text
STEP 8 REVIEW, 0096_about_edges_ranked
INPUTS READ: 0096_about_edges_ranked.md (all 358 lines); 0096_about_edges_ranked.gate.json (all keys; the plan array only its head); `CORPUS_CHANGE_HOWTO.md` Step 8 (lines 178-201) and the checklist and acceptance criteria (lines 264-343); `CORPUS_CHANGE_METHOD.md` 4a (line 188); 0093's two step-8 blocks (lines 860-990) as the model. For the module and its test, only the ls-files listing, git log --stat, a grep of the migration's counter and verify lines, and a count of 16 test functions. Not read: the migration body, the test bodies, the plan array, the registry and `CORPUS_UPGRADE.md` edits, eval-data (result_0096_g95.json, stale96.py), pub0096 itself, any ci-fast log.
1. The gate's counts equal §4's g95 column and the amendment: ranked 173,603, deleted 1,404,897, confidence set 325,838, emptied 5,796, no_vector 3,154, topic_vector_missing 65, rows_changed 1,730,735 (all insight_mentions). gating_moves is {}, verify.ok is true, kept equals confidence_set. Matches.
2. 0095 before 0096 on pub0096: the gate's applied_before ends with 0094 then 0095. Matches on the applied set. Run 157 is in the record text only.
3. Gate code dirty false at d016fbfbb, digest 8046ce9ae95a. The migration has no commit after 7010bd910, but the digest was not compared on the landing tree. This is the same C2 gap 0093 had.
4. The 650-edge topic_vector_missing count is not in the gate: §7 line 314 says it was not read after an apply. The edges are untouched by construction, since rows_changed is deletes plus confidence updates only. Not evidenced.
5. Rows after (357,776) and insights with no edge (6,051) are derived from a pre-count minus the gate's deletes, and the record says so. The post-apply read is not evidenced.
6. §4 tolerances with no evidence: per-insight median/p90/max 2/2/10, NULL confidence on 31,938 edges, the 50 topics' four counts, and stored shares_insight equal to the recompute after the projections build. §7 says none was read.
7. Standing checks (HOWTO 298-301) not run: the undo on the clone, a second apply writing nothing, and make ci-fast on the committed tree. Undo and second apply are tested only on the repo's test database.
8. §8 held only its placeholder: no builder verdict yet (HOWTO line 288 puts step 8 after it), and no Review budget line.
9. §5's mutants and red-then-green are stated; the test file was not re-read. 16 tests agrees with §6's 16 passed.
10. Not covered is thinner than covered: it omits the clone undo, the second apply, ci-fast, median/p90/max, the per-topic counts, the projections build and the rung-4 consensus re-run. Does not meet the at-least-as-detailed rule.
11. Fintel's 1.81 edges per insight, the 25,893 delta, the 255 no-edge insights and 0085's 20 edges are attributed to their sources and not measured here. The kg_topic stale check was not recomputed independently, as the amendment says.
REQUIRED BEFORE GO: none the method demands now beyond the builder's §8 verdict before the outcome is built. Conditions: C1 the builder's §8 verdict with a Review budget line, then build_outcome. C2 make ci-fast green on the landing tree, the 16 tests among the passes. C3 the gate's digest compared on the landing tree 3aa9ec9b6, or the gate re-run there. C4 the clone apply on pub0096 with the post-apply read, against §4 as written: rows after, insights with no edge, median/p90/max, NULL confidence 31,938, the 650 edges, the 50 topics' four counts. C5 the clone undo (receipts back, a45b.sql equal to its before output) and the second apply writing nothing, both recorded. C6 Not covered extended with item 10's list.
ON THE TWO OPEN ITEMS: 650-edge count: not required before GO; C4's post-apply read covers it. Per-topic counts: not required before GO, but required before step 9 and prod (§4 lines 169-170), read after a real apply and the projections build on the clone, so they are C4.
VERDICT: GO WITH CONDITIONS  Every gate number equals §4 and the amendment and the gate is clean at d016fbfbb, but the clone undo, second apply, ci-fast, digest on the landing tree and the post-apply tolerances are not evidenced, and §8 holds no builder verdict.
```

Verdict: GO WITH CONDITIONS, outcome dd275d33517e5a77ba98bb8ad9f9dfdea3e5d303587e06efbb2b82893d5935aa.

- **C1** this verdict: met.
- **C2** make ci-fast green on the landing tree, with the 16 tests among the passes: met. `make ci-fast` on f830e18b5, in two runs, not one run with exit 0. Run 1 (2027-01-01, the whole target): exit 2; every step through test-fast passed ("16263 passed, 87 skipped", then "2217 passed", "136 passed", "33 passed", no failure; the landing check among them), and it stopped at docs with mkdocstrings "Could not collect 'podcast_scraper.cli'". The cause was the run, not the tree: it was started without `PYTHONPATH`, in a worktree that is not the checkout the shared venv's editable install points at, so `sys.path` lacked its `src`. Run 2, the two steps not yet passed, with `PYTHONPATH` at that worktree's `src`, on the same clean tree: `make docs` exit 0 ("Documentation built in 9.08 seconds"), `make build` exit 0 ("Successfully built podcast_scraper-2.7.0.dev0…"). Only the failed target was re-run, on Database's ruling. The 16 tests (`tests/integration/upgrade/test_m0096_about_edges_ranked.py`, marked `integration` and `critical_path`) are in test-fast's integration batch: that batch's coverage of m0096 is 98.50%, and the file alone under the same marker gives "16 passed".
- **C3** the gate's code digest on the landing tree 3aa9ec9b6: met. `outcome_hook.migration_digest` of the migration at 3aa9ec9b6 is `8046ce9ae95a52809460c6d06c0f269812274881c9a164eb7fec5eca35fe3e37`, equal to the gate report's `code_digest`.
- **C4** the clone apply with the post-apply reads: met, but for stored shares_insight against the recompute after the projections build, not measured (no pipeline_rw credential). Run 160, 1,730,735 receipts; every post-apply read equals §4 as written (§7, "The clone drill").

Operator accepted: 2027-01-01 C4's stored shares_insight against its recompute, not measured on the clone

- **C5** the clone undo and second apply: met. Undo run 161, 1,730,735 receipts; ABOUT rows back to 1,762,673 and a45b.sql byte-equal to its before output; re-apply run 162, 1,730,735 receipts; the next apply says "Up to date - no pending migration on rows." (§7, "The clone drill").
- **C6** Not covered extended: met.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares, so the outcome above was stale (code digest `8046ce9ae95a…` against the tree's `bb575425815d…`). Route A, with the operator's go in Public's chat: `pub0096` was taken back to 0096's 28 `applied_before` by `upgrade undo --migration 0096_about_edges_ranked --yes` (10:43:13Z to 11:01:19Z, exit 0, `[undo] run 164: ok, 1730735 receipt(s), 3948 item(s)`; after it the 28 applied equal `applied_before`, `diff` empty). The gate on it at c66a28c3e (clean tree), rolled back, 11:02:51Z to 11:24:33Z: `computed_class: full`, `rows_changed` 1,730,735, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome ff03954402cfa31ce476ab9a2cc95b54794c712cbe35a633b88b42edc5a27e99. It replaces outcome dd275d33. Just after the undo (11:02Z) a session under a role `migrator` cannot see (pid 2088305) was on `pub0096`; it was gone when the gate ended, and whose it was is not known. The re-apply from d601ba1b5 (this outcome in place): `upgrade run --database --to 2.8.46 --yes`, 11:26:55Z to 11:51:54Z, exit 0, `[apply] run 166: ok, 1730735 receipt(s), 3948 item(s)`; after it `pub0096` has 29 applied and `insight_mentions` reads as before the undo (397,165 rows, 325,838 with a confidence, md5 887cfde7f86431d5c9756b567bf8cacd).

## 9. Operator review

2026-12-27: the operator decided that 0096 leaves the edges of insights with no vector as they are. Those insights are hidden by Common's index hook (index_rows_db.py:43, `_insight_ok`), so no surface reads their edges; computing vectors for them was considered and dropped. The expected after stays §4's (357,776 edges, at most 10 per insight). The rest of this section waits on the measured run.

## 10. Before apply / deploy

_TODO_ for Database: the prod steps, after the clone measurement. The undo restores the deleted
edges and the old confidences from the receipts.

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- The clone measurement and the outcome file (TODO above).
- Insights without a stored vector, and edges to topics without one: left as they are.
- Topic vectors are the item's `kg_topic` vectors (the KG node's text in that item). The stored
  vectors encode the label and the description joined by a space (`search/indexer.py:204-215`,
  `kg_topic_embed_text`); Common 72e9bf70 compares `f"{label}. {description}"`
  (`stages/gi/topic_alignment.py:48-51`, `_compared_text`). So a stored vector is not the vector
  Common's new runs would score against, and whether the two give the same ranking on the corpus is
  not measured here. Aligning them is a separate Common change, not part of 0096.
- A stored vector of another text than the one the index embeds now (`embeddings.text_hash` not the
  hash of the insight's stripped text, or of the item node's `kg_topic_embed_text`) counts as
  missing, as `no_vector` or `topic_vector_missing`; how many of the corpus's vectors that is, is
  not counted here (the measured run reports it). The topic text is read from the edge's own
  entity's `item_nodes` row; the index embeds the item's first node of a canonical group, which
  differs for an edge to a non-canonical member only.
- The search index and other derived surfaces (above).
- Added by the step-8 review (item 10), each with where it is read or why it is not:
  - the clone undo and the second apply: read in §7's clone drill (C5), on `pub0096` only;
  - `make ci-fast` on the landing tree: C2, not run by the builder here;
  - the per-insight median / p90 / max, the NULL `confidence` count and the 650 `topic_vector_missing` edges: read after the real apply in §7's clone drill (C4);
  - the 50 topics' four counts: read in §7's clone drill (C4). Stored shares_insight against the recompute after the projections build: not measured, the build needs `pipeline_rw`;
  - the topic consensus re-run (rung 4): separate from 0096, not run;
  - the review ran from files only and did not read the migration body, the test bodies, the plan array, eval-data or `pub0096`.
- **The confidence's precision** (Eval's step-8 review, 2027-01-01): 0096 writes the raw float32
  cosine as `confidence`, while Common's `rank_about_edges` (`stages/gi/about_edges.py:33,38` at
  cce7c108) writes `round(max(0, min(1, cos)), 4)`. The two differ by up to 5e-5 and keep the same
  order. One reader compares the value exactly: 0096's own `verify_rows`, which takes a
  confidence that is not the float32 cosine as wrong (`_same`, m0096 lines 130 and 210), so run
  after a GI build that writes the rounded value it would report those edges. No other reader was
  found comparing `confidence` exactly; not every reader was searched.
