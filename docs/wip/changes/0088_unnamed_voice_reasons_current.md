---
id: 0088_unnamed_voice_reasons_current
class: full
status: open
issue: none
touches:
  - src/podcast_scraper/upgrade/migrations/m0088_unnamed_voice_reasons_current.py
  - src/podcast_scraper/upgrade/registry.py
  - tests/unit/upgrade/test_batch3_registry_order.py
  - docs/guides/CORPUS_UPGRADE.md
  - tests/unit/podcast_scraper/upgrade/test_m0088_unnamed_voice_reasons_current.py
  - tests/integration/upgrade/test_m0088_unnamed_voice_reasons_current.py
---

# 0088 — each stored voice reason is the one Common now writes

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Batch 4 A3 (D6,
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
  clone holds both: rhx_clone_rebuild4 has applied up to 0084, and g87b up to 0085.
