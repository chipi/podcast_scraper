---
id: 0088_unnamed_voice_reasons_current
class: full
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/migrations/m0088_unnamed_voice_reasons_current.py
  - tests/unit/podcast_scraper/upgrade/test_m0088_unnamed_voice_reasons_current.py
  - tests/integration/upgrade/test_m0088_unnamed_voice_reasons_current.py
---

# 0088 — each stored voice reason is the one Common now writes

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Batch 4 A3 (D6,
item 82). Eval's bars: eval-data e503d71b, `projects/batch4/BARS_A3_A6_A7.md`, A3.

## 1. Intake

- Common de1ef4e1 (item 82): `_why_unresolved` (roster.py) now says first what
  unnamed a voice: `voice_type` commercial gives the ad-voice reason; `source` talk_floor gives the
  talk-floor reason; any other non-`raw` source gives `named, then removed by <source>`. Only a
  `raw` voice gets the self-introduction reasons, whose wording did not change.
- `build_speaker_diagnostics` gives every unnamed voice a reason and a named voice none (Common
  roster.py:8566-8567 at de1ef4e1, inside the unnamed branch, where `expected` is set too). A
  show-centric feed's unnamed host gets the show-centric reason, checked before `_why_unresolved`
  (:8569). The sidecar stores the flag as `summary.show_centric` (:8655), so the rule reads it
  per sidecar.
- Sidecars written before de1ef4e1 give commercial, talk-floor and other non-raw voices a raw
  voice's reason. Older writers also left `reason` and `expected` on voices that were named later,
  and wrote no reason for some unnamed voices.
- The plan's "531" is not reproduced: the clone's count of one old wording ("collided with a
  host/used name") is 512, so 531 was likely a count of that wording on prod. Not a target.
- Eval's first grouping (about 4,124) mixed named and unnamed entries and cut off a listing; its
  re-run agrees with §2 by group.
- Scope (operator, 2026-12-25): rewrite the stale reasons; remove `reason` and `expected` from
  named voices; add the ad-voice reason to the unnamed ad voices that carry none. The 156
  additions and the `expected` removals go beyond Eval's e503d71b bars. Eval re-registered bars 1
  and 2 for them (bar 2 compares equal as stored jsonb). Eval matched the §2 list per entry
  before the `expected` removal; it re-diffs the list with its `drops` field.
- Earlier work read (D9): the tracker (`gh issue list --search "speaker diagnostics reason"`, all
  states) has naming-quality issues and #2276 (a per-voice decision trace), none about the stored
  reason's wording. The docs name the sidecar only as an artefact
  (CORPUS_CHANGE_RECORDS.md:12, PIPELINE_AND_WORKFLOW.md:26). The sidecar's earlier records,
  0031, 0035 and 0072, never touch `reason`.

## 2. Outcome and baseline

The outcome: every stored speaker-diagnostics entry whose reason the writer derives from the entry
itself carries that reason, and no named entry carries one.

Baseline, read-only on `rhx_clone_rebuild4` (the 2026-12-18 dump), by `scratchpad list0088.py` and
`alone0088.py`, which write the rule out themselves (the code comes after this record), over all
3,960 speaker-diagnostics sidecars (19,238 entries):

| Action | Group | Entries |
| --- | --- | ---: |
| rewrite | commercial (ad-voice reason) | 3,717 |
| rewrite | talk floor | 113 |
| rewrite | other non-raw source | 13 |
| add | unnamed commercial, no reason | 156 |
| remove (`reason`, `expected`) | named, non-raw | 313 |
| remove (`reason`, `expected`) | named, raw | 52 |
| **changed** | | **4,364** |
| left | named, no reason | 7,503 |
| left | raw unnamed, reason wording unchanged | 6,721 |
| left | raw unnamed, no reason | 650 |
| left | show-centric reason | 0 |
| left | non-raw, reason already current | 0 |
| **left alone** | | **14,874** |

- 3,843 rewrites in 1,405 items; 156 additions in 141 items; 365 removals in 333 items; 1,683
  items in all.
- Served: every addition and removal, and 3,841 of the rewrites, sit in served items; 2 rewrites
  sit in unserved items.
- The per-entry list (4,364 lines, `{item: sha256(item_id)[:12], voice, action, new}`) is the one
  Eval matches per entry. It stays off git: it is kept beside the scratchpad run and handed to Eval.
- The clone at the time of this count had neither 0085 nor 0087 applied. The measure runs on a
  clone with both and re-reads this count there first (P8).

## 3. Diagnosis by loss

One cause: the sidecars predate de1ef4e1, or a later rung named a voice without clearing its
reason. Every entry that changes is in one of the three actions §2 counts, so nothing is ranked.

## 4. Prediction

Dated: 2026-12-25T21:29Z; the addition rows 2026-12-25T22:20Z.

On the measure clone, with §2's count re-read there unchanged:

- **P1.** Exactly 3,843 entries get the reason §1 gives them (3,717 / 113 / 13 by group), each equal
  per entry to the §2 list. The 13 are all `source` llm_third_person. No stored entry lacks
  `source` (0), so the `named, then removed by None` case cannot occur; the gate asserts it stays 0.
- **P2.** Exactly 156 unnamed ad voices with no reason gain the ad-voice reason, each equal per
  entry to the §2 list.
- **P3.** Exactly 365 named entries lose both `reason` and `expected` (313 non-raw, 52 raw), each
  equal per entry to the §2 list (`drops` `["reason", "expected"]` on all 365 lines). All 365 hold
  both keys ("named with reason and expected: 365"), and no named entry holds `expected` alone
  ("named with expected: 365"), so no named entry loses one key and keeps the other.
- **P4.** 1,683 sidecars change (1,682 in served items, 1 in an unserved item), one receipt each.
  The other 2,277 are equal as jsonb.
- **P5.** In each changed sidecar, every key is equal as jsonb except the changed entries' `reason`
  and, on the 365 named entries, `expected`. An unnamed entry's `expected` is equal. The entry
  order is unchanged. The 14,874 entries §2 leaves alone are equal
  as jsonb. Every addition is an ad voice (`extra0088.py` counter "add non-commercial": absent,
  so 0). Show-centric hosts: in a sidecar whose `summary.show_centric` is true, an unnamed host's
  rule reason is the show-centric one, whatever its type or source, as the writer orders it. The
  clone holds 0 show-centric sidecars ("show_centric sidecars: 0"). Because of that count, and
  only because of it, the 5 unnamed host entries that change (3 rewrites, all llm_third_person; 2
  additions, both ad voices) take the reason their type or source gives. A nonzero count on the
  measure clone blocks the apply under P9. A named entry loses any reason, the show-centric text
  included; the clone holds 0 entries, named or unnamed, with that text.
- **P6.** The sidecar's served reader is `intents.feed_speaker_diagnostics` (db/intents.py:2309),
  which returns the body. Its cache key, `feed_speaker_diagnostics_stamp` (db/intents.py:2323), is
  one md5 per feed over each served row's `item_id:updated_at`: its statement filters by `_served`
  (defined at db/graph.py:183, applied at db/intents.py:2300-2306) and reads no body. So the apply
  sets `updated_at = now()` on each of the 1,683 rows, and the stamp moves for exactly the 74 feeds
  holding a changed served row and no other feed. `extra0088.py` prints "feeds with a changed
  row: 74 with a changed served row: 74", so the unserved row's feed is among the 74. Undo
  restores the whole row, `updated_at` included (upgrade/rows.py:227), so the stamp and the body
  go back together.
  `src/podcast_scraper/search` and `server` derive nothing from the sidecar; the one server mention
  is the never-served file suffix (server/routes/corpus_text_file.py:36-40). The other writers of
  this sidecar are landed migrations: m0072 (write at :1056), m0073 (:298) and m0080 (:884-895,
  host fields only). None of them names `reason`, and none runs again. A reprocess rewrites the
  sidecar with Common's current writer, which writes what this rule writes, so it does not undo the
  fix.
- **P7.** The gate on the measure clone: `computed_class: full`; `rows_changed` 1,683;
  `rows_changed_by_table` `item_sidecars` 1,683 and every other table 0; `gating_moves` `{}`.
  **Must not move** (SQL assertions, before against after in the same transaction):
  - every other sidecar kind;
  - content_items, documents, segments, insights, the KG tables, search chunks and embeddings, and
    every other corpus table;
  - the 650 raw unnamed voices with no reason, the 6,721 raw unnamed voices whose reason stays,
    and the 7,503 named entries with neither key.
- **P8.** verify, in the apply's transaction, re-runs the §2 rule over all 3,960 sidecars and finds
  0 entries it would change. Undo from the receipts restores all 1,683 rows equal as jsonb,
  `updated_at` included; a second apply changes 0 sidecars. All three on the clone with 0085 and
  0087 applied.
- **P9.** If the count on the measure clone differs from §2, or from the integers in P1 to P7, in
  any group, the apply is blocked until §7 explains the difference.
- **P10. Spot checks for step 8** (each read before and after on the measure clone; each can fail):
  1. One rewritten ad-voice entry: the ad-voice text, and every other key equal.
  2. One added ad-voice entry: `reason` present with the ad-voice text, and every other key equal.
  3. One named entry from the removals: neither `reason` nor `expected`, every other key equal.
  4. One raw unnamed entry with a reason: equal as jsonb.
  5. The stamp of one feed with no changed row: equal before and after. The stamp of one feed
     among the 74: different after, and equal again after the undo.

A miss on any count by one fails the prediction.

Not reached:

- The 650 raw unnamed voices with no reason. Their reason depends on run-time evidence
  (self-introductions, detected guests) the entry does not store, so stored evidence cannot give
  it.

Amended 2026-12-25 (operator, Database's chat), before any code ran on a clone: the removal takes
`expected` with `reason` (P3, P5, P7, P10.3). Every count is unchanged.

Dated: 2026-12-25T22:38Z

## 5. Acceptance

Three fresh reviewers, none of them the builder, read §1-§4 before any code was written
(2026-12-25):

1. **REJECT**, six findings:
   - the cache stamp hashes `updated_at`, not the body;
   - the show-centric and raw groups had no counts;
   - the other writers of the sidecar were not named;
   - verify had no SQL assertion;
   - P8 (a changed count blocks the apply) was missing.

   All folded in, and the census of left-alone groups added.
2. **REJECT**, eight findings:
   - the stamp moves only for served rows (74 feeds);
   - the must-not-move list had no integers;
   - the source split of the 13 was missing;
   - the show-centric case on named entries was unstated;
   - a citation named the wrong commit;
   - two citations pointed at reads, not writes;
   - `expected` on named entries was unstated;
   - "byte-identical" for jsonb.

   All folded in. `expected` on named entries was first kept (Database's chat), then removed on
   the operator's later decision (see the scope change below).
3. **ACCEPT**, with three rows required before code: the step-8 spot checks (P10), the D9 line
   (§1), and an integer for unnamed hosts (P5). Adding the host row showed the writer reads
   `summary.show_centric`, so the rule takes it; every count was unchanged. The same reviewer
   re-read the additions and confirmed ACCEPT. Two minor wording points (the host count stated as
   conditional on 0 show-centric sidecars; one rewrapped line) are applied.

The scope grew twice in §1, both times on the operator's decision. First came the 156 additions:
Eval re-registered bar 1 and matched the §2 list per entry, 4,364 of 4,364 with 0 differences.
Then came `expected` on the 365 removals: Eval re-registered bar 2, and the list gained its `drops`
field. That second change came after the third reviewer's ACCEPT, so the same reviewer re-read the
record and the code before the commit. Verdict: **ACCEPT**. It checked `action_for` and
`current_reason` against the list script branch for branch and found them identical. Its one open
point, a test per path, is §6.

## 6. Build

- **Module:** `src/podcast_scraper/upgrade/migrations/m0088_unnamed_voice_reasons_current.py`
  (`UnnamedVoiceReasonsCurrentMigration`, to_version 2.8.38). It is registered after
  `UnquotedInsightsNotSurfaceableMigration()` in `upgrade/registry.py`, with its row in
  `tests/unit/upgrade/test_batch3_registry_order.py`. `docs/guides/CORPUS_UPGRADE.md` lists it,
  and 0087 too, which the guide lacked.
- **Tests, one per path** (written after the module; every mutant below fails them):
  - `tests/unit/podcast_scraper/upgrade/test_m0088_unnamed_voice_reasons_current.py`, 14 tests:
    - the rewrites: ad voice, talk floor, another non-raw source;
    - the add: an ad voice with no reason;
    - the removals: a named voice with both keys, and with `expected` only;
    - the left alone: a named voice with neither key, a raw voice with and without a reason, a
      reason already current;
    - show-centric: a host whatever its type, the show-centric text outside a show-centric feed,
      and the flag read from `summary`;
    - the body: changes only where the rule says, order kept, input not mutated, and an unchanged
      body returned as it is.
  - `tests/integration/upgrade/test_m0088_unnamed_voice_reasons_current.py`, 6 tests on the test
    database:
    - an apply that rewrites 2, adds 1 and removes 1, with verify ok;
    - nothing else moves (another item's sidecar, another sidecar kind, the summary);
    - `updated_at` moves on the changed row only;
    - a dry run writes nothing;
    - undo restores the rows exactly;
    - verify fails on a body the rule would still change.
  - Result: 22 passed, with the registry-order test.
- **Mutants:** 6 of 6 killed (`replay-proven-fix/scripts/mutate.py`, scratchpad
  `run14/mutants0088.sh`). Each broke one thing:
  - `expected` kept on named voices;
  - the show-centric check removed;
  - `updated_at` not set;
  - no additions;
  - the talk-floor branch lost;
  - verify always passing.
- **Gates:** `make gates-changed SINCE=a5c106490` passed black, isort, flake8, mypy, bandit,
  docstrings, test-policy, markdownlint, record-stamps, docs and codespell after the fixes. pytest
  gave "1 failed, 3832 passed": the landing test reports 0085 and 0087 stale, because the registry
  now imports m0088 and so moves their digest, and 0088 with no gate report. Both close at §7 and
  the re-gate.
- **Not yet run:** the whole suite, and the measure on a clone with 0085 and 0087 applied. No X3
  clone held both: rhx_clone_rebuild4 had applied up to 0084, and g87b up to 0085. §7 made one.

**`touches` narrowed, 2026-12-26 (operator, Database's chat).** `upgrade/registry.py`,
`tests/unit/upgrade/test_batch3_registry_order.py` and `docs/guides/CORPUS_UPGRADE.md` leave this
record's `touches`; 0088's registration is done, and m0089's registration needs them, so A7's
record lists them now. 0088's code, list, outcome and prediction are unchanged.

## 7. Measure

**The clone, g88** (operator, Database's chat): a copy of g87b made by Infra on the operator's go in
Infra's chat (`CREATE DATABASE g88 TEMPLATE g87b`; 6,546 MB; ledger 20 rows, the newest 0085). On
it, 0087 was applied for real from 2bfdc9782's tree:

- runs 105 (dry) and 106 (apply);
- 3,130 receipts in 734 items, verify ok;
- ledger 0087 applied 2026-12-25 23:21:44Z.

g87b is untouched for 0087's re-gates.

**P9, the baseline re-read on g88:**

- `list0088.py`, `alone0088.py` and `extra0088.py` give every §2 and P1 to P7 integer unchanged;
- the per-entry list is byte-identical to §2's (`cmp`: equal);
- "show_centric sidecars: 0".

The apply is not blocked.

**The gate** (`scratchpad run16/run_g88.py gate0088`, `corpus_change_gate.rows_gate`, rolled back;
report `0088_unnamed_voice_reasons_current.gate.json`, measured 2026-12-25T23:22:26Z, 11.1 s):

| Prediction | Predicted | Measured |
| --- | --- | --- |
| P1 rewrites | 3,843 | `reasons_rewritten` 3,843 |
| P2 additions | 156 | `reasons_added` 156 |
| P3 removals | 365 | `reasons_removed` 365 |
| P4 sidecars changed of read | 1,683 of 3,960 | 1,683 of 3,960 |
| P7 `computed_class` | full | full |
| P7 `rows_changed` | 1,683 | 1,683 |
| P7 `rows_changed_by_table` | `item_sidecars` 1,683, others 0 | `{"item_sidecars": 1683}` |
| P7 `gating_moves` | `{}` | `{}` |
| P8 verify in the transaction | ok | ok, "every stored voice reason is the one Common now writes" |

**Apply, spot checks and undo on g88** (`scratchpad run16/check0088.py`):

- **Method:** a digest of every corpus table, 83 tables (the ledger tables apart), each as a row
  count and the md5 of its rows' jsonb in order. Taken before the apply, after it, and after the
  undo.

| Check | Result |
| --- | --- |
| Apply (run 108) | ok, 1,683 receipts, the same counts as the gate, verify ok |
| Tables moved by the apply | `item_sidecars` only, so P7's must-not-move list holds |
| P10.1 rewritten ad voice | pass |
| P10.2 added ad voice | pass |
| P10.3 removed named voice (neither key, the rest equal) | pass |
| P10.4 raw unnamed voice with a reason | pass (equal) |
| P10.5 stamp of a feed with no changed row | equal before and after |
| P10.5 stamp of a feed among the 74 | different after, equal again after the undo |
| P8 second apply (run 109) | refused, "applied already": the framework refuses a re-run, so the 0-change re-apply is the in-transaction verify above |
| P8 undo (run 110) | ok, 1,683 receipts restored; `item_sidecars` equal to before |

**Per entry, an apply after the undo, and its undo, on g88** (`scratchpad run16/perentry0088.py`, code
2bfdc9782, runs 111 and 112). It was added after the step-8 review found that the first check
sampled what P1 to P7 state for every entry. It compares every sidecar before and after against
the §2 list (`0088.entries.g88.jsonl`, 4,364 lines):

| Prediction | Measured |
| --- | --- |
| P1 to P3, each entry equal to the list | rewrite 3,843, add 156, remove 365 "as listed"; 4,364 listed entries matched, 0 never seen, 0 not as listed |
| P1's `named, then removed by None` | 0 written. The gate itself has no such assertion, as P1 claimed; this check counts it. |
| P4 sidecars changed and equal | 1,683 changed, every one with `updated_at` moved; 2,277 equal, every one with `updated_at` kept |
| P5 every other key; the entry order; the left-alone entries | 8,086 unlisted entries in changed sidecars equal; 0 top-level key moves, 0 order moves; the 2,277 equal sidecars hold the rest of the 14,874 |
| P7 every other sidecar kind | 19,850 sidecars of other kinds equal, `updated_at` included |
| P6 the stamp moves for exactly the 74 feeds | of 80 feeds with the sidecar, 74 stamps moved, 6 did not |
| P8 undo | 1,683 receipts; 23,810 of 23,810 sidecars equal to before; 80 of 80 stamps equal to before |

The 13 `llm_third_person` rewrites and the 0 entries without `source` are baseline counts
(`extra0088.py`), confirmed on g88 before the apply. They are not measured again after it.

**After the undo, 8 projection tables differ from before.** They are `projection_builds`,
`cluster_reach`, `entity_item_counts`, `entity_type_counts`, `entity_weeks`, `person_rankings`,
`topic_relations` and `topic_speakers`.

- **Why:** the generic undo drops every projections build and builds one again
  (`upgrade/rows.py:819-832`). Run 110 dropped builds 24 and 25 and built 26. Run 112, the
  per-entry check's undo, then dropped 26 and built 27, which is the build g88 holds now. This is
  the pattern 0087's §7 recorded and the operator accepted on 2026-12-24.
- **Content,** compared after run 110 and before run 111: g88's build 26 against g87b's published
  build 25 (`scratchpad
  run16/projcmp.py`, `build_id` left out). Every table has the same row count. `cluster_reach` is
  equal, and the other 6 differ in content.
- **Cause, by evidence, not by a control build:**
  - the projection builder reads no sidecar (its tables, `db/projections.py:100-120`, are
    insights, entities, items and clusters, and `db/graph.py` names no `item_sidecars`);
  - `item_sidecars` is restored exactly;
  - build 25 was built on 2026-12-21, before 0085 was applied (12-24) and 0087 (12-25).

  So build 26 is the build of the data with 0085 and 0087 applied. The control below shows 0088
  moves no projection.
- **The control, measured afterwards** (Eval asked for it; `scratchpad run16/control0088.py`,
  output `run16/out/control0088.json`). On g88 as it stood (0085 and 0087 applied, 0088 undone),
  each build's 7 tables were compared by content with `build_id` left out:

  | Step | Builds | All 7 tables |
  | --- | --- | --- |
  | a fresh build on the same data | 27 against 28 | equal |
  | 0088 applied (run 113), then a build | 28 against 29 | equal |
  | 0088's undo (run 114), and its rebuild | 29 against 30 | equal |

  So the builder is deterministic on the same data, and 0088's apply and undo move no projection.
  The difference from g87b's build 25 is the data: 0085 and 0087 applied after 12-21.
- **Not measured:** `projection_builds` itself, its `stats` and timestamps, is compared only by the
  table digest (2 builds before, 1 after).

**A finding for the deploy, not about 0088:** 0085's and 0087's applies publish no projections
build (0087's §7 already lists this as not measured). The projections serve stale until a build
runs. The deploy (A30) needs a projections build after the migrations; the ladder allows it as a
derived-surface refresh. 0088's own apply moved no projection table (the digests after run 108).

**P8's second apply** is not measured as a run that changes 0 sidecars: the framework refuses a
re-run of an applied migration (run 109, "applied already"). Run 111 was an apply after an undo, not
a second apply. The in-transaction verify stands in for it. It applies the same rule, so it is not
independent evidence of idempotence.

## 8. Verdict

A fresh step-8 reviewer, not the builder and not a step-5 reviewer, read the gate report, §7 and the
check scripts' outputs against §4 (2026-12-26).

1. **First verdict: FAIL.** The four blocking findings were all places where §7 sampled what P1 to
   P7 state for every entry:
   - the per-entry equality;
   - the `None` case, which the gate does not assert;
   - the 74 feeds, read on 2;
   - the must-not-move groups.

   Each was then measured by the per-entry check in §7, not relabelled.
2. **Second verdict: PASS.** By bar:
   - P1 to P8 and P10 are met; P9 held (the baseline integers were unchanged on g88).
   - Open at the verdict: the control projections build and the builder's determinism (both
     measured afterwards, equal, §7), the `projection_builds` comparison, and P8's second apply as a
     run.
   - Minor: the list's key (item hash and voice) would merge two same-named voices in one item.
     All 4,364 matched with 0 problems, so it did not bite.

Eval (2026-12-26): bars 1, 2 and 4 PASS. Bar 3 PASS after the projection control (§7: equal in
all 7 tables at every build). Bar 5 is a deviation: its bar is red, then green, and the tests were
written after the module; 6 of 6 mutants killed stand in for it. Accepting it is the operator's
call.

Verdict: GO WITH CONDITIONS

- **C1** The gate re-runs on g88 at the commit that lands, and the outcome is built there
  (`scripts/measure/build_outcome.py`). Met at c3e497d72 (the Outcome below).
- **C2** The operator accepts bar 5's deviation, or the tests are rebuilt red first. Met: the operator accepted it in Database's chat, 2026-12-26.

**Before landing:** the gate report pins 2bfdc9782. Later commits on public/kg-entities-of-rows
move the code digest of 0088, 0085 and 0087 (the registry imports m0088). 0088's outcome is built at
the re-gate's commit (`scripts/measure/build_outcome.py`), after a fresh gate run on g88 at that
commit.

**Outcome (2026-12-26):** the gate on `g88` (a copy of g87b; 0085 and 0087 applied) at c3e497d72 (clean tree), rolled back, 11.9 s: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `applied_before` 21, `code_digest` `f80199306c85…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report pinned at 2bfdc9782, only `code`, `code_digest` and `measured_at` differ. `src/podcast_scraper/upgrade/outcomes/0088_unnamed_voice_reasons_current.json`, outcome f61d663fc4ab23037a175f8361247980f76440248a2f61646e6d9c336a0e73c1.

**Outcome (2026-12-26, after the docstrings):** four missing docstrings (7e7ccdd06; make docstrings was red at 1f4c7a71d) change modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at 7e7ccdd06 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `f9aac8d0bd52…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 27e84d865dc92536df9bc0f543124bfc70fd00ba981077960b510c171b21b0f3. It replaces outcome f61d663f.

**Outcome (2026-12-26, after A33):** A33's sync path for a written type (44f564ce3, db/corpus_writer.py) changes a module in the digest closure. The gate on `g88` (0085 and 0087 applied) at 44f564ce3 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `3bb069e54893…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 68553cc879da721d3602d1a90d8effdc54ba78f70f62008c314ebdf59c86f1cd. It replaces outcome 27e84d86.

**Outcome (2026-12-26, after A9 WP6b):** A9 WP6b (9d38764c6, 189e2da50: the written index and corpus_0041_written_kinds) changes modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at 189e2da50 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `45b78055bcc7…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 34f61d8f9123298a2382178cd344dda3299ea0176ae1b903bb8f551bc624f8cf. It replaces outcome 68553cc8.

**Outcome (2026-12-26, after A9 WP6c and A34):** A9 WP6c (03ccbfe58, the written search) and A34 (830a0807f, the sign-in link's app_state) change modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at 830a0807f (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `48da38758115…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome d0ff367856db4f1a9b2ccf2dcb98e803964777a68d21cdaa4ed3cc19249bbf9f. It replaces outcome 34f61d8f.

**Outcome (2026-12-26, after the warm timeout fix, PX-2.10 and item 73):** 40c9d1ce4 (the GI map reads two columns), 643738c2b (topic_perspective_takes in FETCHes) and 2fe5a175d (item 73, the board summarizer's reads in FETCHes) change modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at 2fe5a175d (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `0a2776a4c311…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 409216ab3dbb839ef00d09cfb68b7793a19d8f3a9f3bfeb76edd8cbbc2385fee. It replaces outcome d0ff3678.

**Outcome (2026-12-26, after PX-1.1's kg_nodes_from_rows):** e3b6bd116 (kg_nodes_from_rows, an item's KG nodes of some kinds, sharing kg_artifacts_from_rows' node statement) changes a module in the digest closure. The gate on `g88` (0085 and 0087 applied) at e3b6bd116 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `5fca8c9ec03d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome a0f0ec95cb0eedd30180dd684d4d99fee0c4baddd8aad532f1844337f9952365. It replaces outcome 409216ab.

**Outcome (2026-12-26, after row 1's cheaper KG index build):** 5ef057bb1 (the KG index build reads the news nodes and bylines alone, and caches its pure checks) changes modules in the digest closure; 62548e0ad adds its cache to the cache contract, test only. The gate on `g88` (0085 and 0087 applied) at 62548e0ad (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `c8280464248c…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 362d658947d15ee2d2e0179c4d3e84deb1c7f8d9e536ed4994aef71edddcc906. It replaces outcome a0f0ec95.

**Outcome (2026-12-26, after A6, the date_unverified flag):** c5e243886 (A6: an insight whose year its shown quotes contradict is served with date_unverified) changes modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at 2bf7c2db4 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `481de056a809…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 8e9320df4ea017cca1c52e82fae5349ab54e46126036a7b88b97c6cb4c9efc56. It replaces outcome 362d6589.

**Outcome (2026-12-26, at A7's landing, with A19 and A23's KG nodes fix):** A7 (54b724f90, 7be94419a: corpus_0042 and m0089), A19 (b05d6bc0e: new runs write no summary.short_summary) and A23's eb8b41acf (the news items' KG nodes read in FETCHes) change modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at eb8b41acf (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, only `item_sidecars`, `gating_moves` {}, `code_digest` `2068a7eb0602…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome 99bd7d2b696c678ac000abb945968091eebf12d5bada43ec13cf8d4e599b41e4. It replaces outcome 8e9320df.

**Outcome (2026-12-27, at batch 4's landing, with 0091-0095):** 4e4f38eee (`index --reindex-items`, search/two_tier_rows.py and search/cli_handlers.py) and 0091-0095's registrations change modules in the digest closure. The gate on `g88` (0085 and 0087 applied) at a58452017 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, `gating_moves` {}, `code_digest` `1c598573bb03…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ, and `clone` lost its password mask: the gate connects through Infra's pgpass file. Outcome 41dd331355caaa9e956eac585220bd53015d3649ebbebc5d322e84e5941e10de. It replaces outcome 99bd7d2b.

**Outcome (2026-12-27, after 0093's added-edge KG node fix):** 89de924fb (0093 writes an added edge's KG node before the edge; measured at 13c3839ba) changes a module in the digest closure that every migration shares. The gate on `g88` (0085 and 0087 applied) at 13c3839ba (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, `gating_moves` {}, `code_digest` `d47dc7f0cc0a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome fa6c3a342e2474866fcd1723a9d8bd2aee0e3c62f4aa61805a3ee44522d047cb. It replaces outcome 41dd3313.

**Outcome (2026-12-28, after e3517a232's perf_cache and server.news_access change):** e3517a232 changes `perf_cache` and `server.news_access`, modules in the digest closure that every migration shares. The gate on `g88` (0085 and 0087 applied) at e3517a232 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, `gating_moves` {}, `code_digest` `dba340b52c90…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome a267cbe79f8356198fbff45c55b63cf4531babbff15bb2556f294a2f613535f9. It replaces outcome fa6c3a34.

**Outcome (2026-12-28, after the 22 commits from e3517a232 to d016fbfbb):** those commits change modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `providers/guardrails/reroll.py`, `content_types.py`). The gate on `g88` (0085 and 0087 applied) at d016fbfbb (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, `gating_moves` {}, `code_digest` `8046ce9ae95a…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome e2979ea5d8c8f849b76ffa1fb9e0ad20db8f0cdec8cf605d44874bcad9b52ed2. It replaces outcome a267cbe7.

**Outcome (2027-01-01, after the 288 commits from d016fbfbb to c04764011):** those commits change 136 of the 627 modules in the digest closure that every migration shares (among them `db/intents.py`, `db/corpus_writer.py`, `db/schema.py`, `search/indexer.py`, `search/two_tier_rows.py`, `content_types.py`, `upgrade/registry.py`). The gate on `g88` (0085 and 0087 applied) at c04764011 (clean tree), rolled back: `computed_class: full`, `rows_changed` 1683, `gating_moves` {}, `code_digest` `bb575425815d…`, snapshot `prod-pg-20261218T203156Z-2661f7e219c6`. Against the report it replaces, only `code`, `code_digest` and `measured_at` differ. Outcome bb483152b1d5c2380b2b088849924682c4617f50de111ed926af31535f4bdeea. It replaces outcome e2979ea5.
