---
id: 0067_summary_from_stored_text
class: full           # content_items is not a content table, so the gate may measure it light
status: withdrawn
issue: none (the operator opens issues; batch 3 item 9, Workbench walk finding 3, 2026-12-10)
touches:
  - src/podcast_scraper/upgrade/migrations/m0067_summary_from_stored_text.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0067: one episode's summary, recovered from its own stored text

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. The operator's
decision, 2026-12-10 (relayed by the database session): the Moscow's Shadows summary row is fixed
from its stored text through the method, as a deterministic migration on rows. Running it on prod
is a separate go, after batch 3 deploys.

## Withdrawn

Withdrawn 2026-12-10. Decision: "0067 is withdrawn for prod as planned, and a new defect replaces
it" (the database session, 2026-12-10, on the operator's plan relayed earlier that day: "If it is
well-formed: 0067 isn't needed on prod ... mark the change `withdrawn` with this evidence"). Prod's
row turned out not well-formed either, but in another way, and 0067 does not fix it.

Evidence it never ran: 0067 was registered only on `batch-3/public` (749fb48e4), which has not
deployed; the prod reads in section 2 show item 886 without 0067's write (8 bullets and a title
are present, where 0067 writes 6 bullets and drops the title). Its only applies were on local
copies of the walk clone (`m0067_gate`, `m0067_gate2`, both dropped 2026-12-10).

Unregistered from `upgrade/registry.py`; the migration module, its test, its fixture and its
shipped outcome are removed with it. This record and its gate report stay as the history. The
cause fix it went with stays: a70d26377 (an object that opens with `"title"` but lost its bullets
key fails instead of storing raw JSON).

The defect on prod's row (cut lead bullets) is batch 3 item 9 finding 3, revised: a new record
once its cause and size are known.

## 1. Intake

- `docs/wip/WORKBENCH-WALK-BATCH3.md`, finding 3: "In Moscow's Shadows 274" (`Buzzsprout-20227990`)
  shows a JSON fragment as its summary and has no summary title; it is the only one of the walk
  clone's served episodes with that shape.
- a70d26377 (batch-3/public): the cause, fixed in code. The model returned
  `{"title": ..., "bullet", "bullet", ...` with no `"bullets": [` key, cut off mid-bullet.
  `parse_summary_output`'s strict-contract guard only knew the `"bullets"` / `"key_points"` /
  `"takeaways"` keys, so the text heuristics stored the whole raw object. The guard now refuses
  such output (`test_keyless_bullets_summary.py`), so new episodes fail instead. Stored rows are
  not changed by it.
- #1878 (`test_truncated_json_repair_1878.py`): the earlier truncated-summary policy. A repair
  that had to close an open string ships `degraded`. This change follows it: the cut-off seventh
  bullet is dropped, not completed.
- `server/corpus_catalog.episode_list_summary_preview` / `_card_lede`: the card's one summary line
  is `summary_title` or nothing.
- `search/indexer._episode_text_rows`: the search index makes one `summary_short` row and one row
  per bullet from `content_items.type_attrs`.
- `upgrade/rows.py`: no derived surface is registered in `IN_TRANSACTION_SURFACES` or
  `AFTER_COMMIT_SURFACES` in shipped code (only tests patch them), so the index rows are a
  separate, targeted step (section 7).
- No scoreboard row (S1 to A1) measures summaries.

## 2. Outcome and baseline

The outcome: a reader of this episode sees its summary as points, not as raw JSON; search matches
its points, not a JSON blob.

Baseline on the walk clone `podcast_b3_workbench` (a clone of the batch-3 rehearsal database, the
one the 2026-12-10 Workbench walk served; scratchpad `moscow_summary.py`, `summary_shapes.py`):

| number | baseline |
| --- | --- |
| served podcast episodes | 3,624 |
| with all four summary keys (title, bullets, text, short) | 3,622 |
| with bullets, text and short but no title | 1 (item 4734, this one) |
| with no summary keys | 1 |
| served items whose first bullet starts with `{` or `[` | 1 (item 4734) |
| served episodes whose `summary_text` starts with `{` | 1 (item 4734) |
| item 4734: bullets / their content | 1 / the whole raw object |
| item 4734: rows in the walk search index | 0 (the index was built 2026-11-29, before the item; see section 4, Search index) |

Prod baseline, 2026-12-10 (two read-only reads by the prod session as `corpus_ro`, each in
`BEGIN READ ONLY ... ROLLBACK`, on the operator's go in that session; scratchpad
`m0067_prod_read.sql`, `m0067_prod_read2.sql`). Prod's row is not the clone's row:

| number | walk clone (item 4734) | prod (item 886) |
| --- | --- | --- |
| `ingested_at` / `updated_at` | 2026-12-07 16:03:57 / 2026-12-08 01:06:41 | 2026-12-07 02:33:03+00 / 2026-12-08 15:13:26+00 |
| bullets | 1, the raw JSON object (sha256 `234d2d59…77e3`) | 8, no JSON (`looks_like_json` f on all 8) |
| first bullet equals the frozen sha | t | f |
| title | none | complete (121 characters) |
| `summary_text`, `summary_short` | 1,562 characters each, starting `{` | 41 characters each, equal, starting `A` |
| bullet lengths | not read (the one bullet is the raw object) | 12, 28, 3, 274, 219, 271, 232, 265 |

Prod's bullets 0-2 are fragments with no closing punctuation ("A fabricated", "The rapid spread of
the fake", "The"); bullets 3-7 are whole sentences. The two summaries differ in wording
throughout, so they are two summarisations of the episode, not one row at two times. I have not
established why the clone and prod hold different summaries, nor which was written first (the
clone's timestamps were read without a zone). 0067 on prod would refuse with
`text_differs`.

## 3. Diagnosis by loss

One cause, one row: the parser defect above, on one episode. The stored text, read in full
(scratchpad `moscow_summary.py`, `summary_text FULL`):

- `"title": "Stalin Miniseries and the Macron-Burnham "`: cut off mid-phrase.
- Six complete bullet strings, each a full sentence closed by its quote.
- A seventh, `"Ultimately, both the fake "`, cut off, then `]` and `}`.

What the stored evidence does not hold: a short-summary paragraph. On the other 3,622 episodes
`summary_short` is a separate paragraph the model wrote (`summary_shapes.py`: it equals neither
the bullets joined by spaces nor by newlines on any of them), and this episode's model output has
none.

## 4. Prediction

Dated: 2026-12-10T20:30

The migration reads item `Buzzsprout-20227990`'s stored `summary_bullets[0]` and acts only if its
sha256 equals the frozen `234d2d591dae2c96e5a2fad6994958bf169b23078b35c0c06bbdbfc3910b77e3`
(scratchpad `moscow_sha.py`; on the clone `summary_text` and `summary_short` hold the same text).

It is a frozen list of one entry (D13), not a parser rule. The deciding evidence is stored with it:

- the text's quoted strings, in order: 0 `title` (a key), 1 the title, 2 to 7 the six bullets, 8
  `"Ultimately, both the fake "`;
- string 8 is dropped because it ends mid-sentence, with no sentence end, right before `]` and `}`;
- strings 2 to 7 each end with a full stop.

On the clone `podcast_b3_workbench`:

**Rows changed:**

- `content_items`: **1** (item 4734); every other table: **0**.
- Receipts: **1**. Rows changed by table in the gate report: `{"content_items": 1}`.

**Item 4734's `type_attrs` after the change:**

- `summary_bullets`: the **6** complete strings, in stored order, stripped, each byte-equal to its
  JSON string decoded.
- `summary_title`: absent, as before (the stored title is cut off; a cut-off headline is not shown).
- `summary_text` and `summary_short`: **removed**. No such text exists in the stored evidence; the
  bullets are not joined into one, since no other row's text is its bullets joined.
- Every other key: byte-identical.

**The change's own numbers:**

- Served items whose first bullet starts with `{` or `[`: **1 to 0**.
- Served episodes whose `summary_text` starts with `{`: **1 to 0**.
- Episodes with all four summary keys: **3,622, unchanged**.
- With bullets only (no title, text or short): **0 to 1**.
- With bullets, text and short but no title: **1 to 0**.

**Search index (the targeted step in section 7):**

- **Corrected 2026-12-10, at step 5, before any code.** Section 2's row "item 4734: search rows from
  its summary: 2" was derived from `_episode_text_rows`, not measured. The walk index
  (`b3walk-corpus/search/lance_index`, built 2026-11-29) predates the item's 2026-12-07 run and holds
  **0** rows for it in `aux`, `insights` and `segments` (scratchpad `index_rows_count.py`, a match on
  the stored title text). So the clone cannot show a before-state for this item in the index.
- Predicted for a targeted index build of item 4734 alone, run once on the pre-change row and once
  on the changed row: **2 summary rows before** (`summary_short` and `bullet:0`, both the raw
  object) and **6 after** (`bullet:0` to `bullet:5`, no `summary_short`).
- Every other item's index rows: `aux` **440,002**, `insights` **161,053**, `segments` **124,916**:
  unchanged by the targeted build.

**Must not move:**

- Served podcast episodes: **3,624**, unchanged.
- With no summary keys: **1**, unchanged (the one episode outside this defect).
- The other 3,623 served episodes' `type_attrs`: byte-identical.
- Scoreboard S1, S1n, S1c, S2, S3, S10a, S10b, S12, A1: equal, over the clone's 3,624 served
  episodes. No scoreboard row measures summaries, so this row is the gate's before/after only.
- `upgrade verify` (all migrations on the clone): no new failure.
- The card summary line for item 4734: empty before and after (no title).

**Undo and re-apply:**

- `upgrade undo`: restores **1** row, refuses **0**, the row equal to its receipt's before-image.
- A second apply: writes **0** rows. The frozen sha no longer matches, so it reports the item
  already recovered, not refused.

**Refusals:**

- If the stored first bullet's sha differs from the frozen one (prod's row is not this text), the
  migration writes nothing and reports `refused: text_differs` with the item id.
- If the item is absent, it reports `refused: item_missing`.

**Population:** reached 1 (item 4734). Not reached: every other row, including the one episode
with no summary keys (a different case, not this defect).

### Revision 1: the registration comment re-wrapped

Dated: 2026-12-10T19:57

`make ci-fast` failed at `lint` on revision 0: `registry.py:123:101: E501 line too long (101 >
100 characters)`, the comment above `SummaryFromStoredTextMigration()`. I committed the
registration without running the gates on it. Revision 1 re-wraps that comment and changes its
"0064 to 0066 are Common's" to "0064 and 0066 are Common's", since 0065 is unused. No code line
changes.

Predicted against revision 0's measurement (step 7):

- `plan_sha256`: **`dc690c29…b4cf`, unchanged**. `rows_changed_by_table`: **`{"content_items": 1}`**.
  `gating_moves`: **`{}`**. Verify: ok, with the same message.
- Every number in step 7's table: **unchanged**, item 4734's row sha16 `4de63e72…` after apply.
- `code_digest`: unchanged, if it hashes the migration module only; if it covers `registry.py`, it
  changes. I do not know which; the re-measure shows it.
- `flake8` on `registry.py`: 1 error to **0**.
- Added from the revision-1 acceptance read: `code_digest` covers `registry.py`
  (`outcome_hook.py:215` takes each parent package's `__init__.py`, and `upgrade/__init__.py:26`
  imports `.registry`). So it **changes** from `79bc71d4…45ee6`, and `code.sha` moves, with
  `dirty: false`.

### Revision 2: withdrawn and unregistered

Dated: 2026-12-10T21:47

The change is withdrawn (section Withdrawn). The edit: `registry.py` loses the import and the
registration of `SummaryFromStoredTextMigration` and its comment, and `RETIRED_NUMBERS` gains
`"0067"` (the record and its gate report keep the id). Removed with it: the module, its test
file, its fixture `tests/fixtures/upgrade/m0067_stored_summary.txt` and its outcome
`upgrade/outcomes/0067_summary_from_stored_text.json`. a70d26377's parser fix stays.

| number | before | after |
| --- | --- | --- |
| registered migrations of this package with id 0067 | 1 | 0 |
| `get_migrations()` ids other than 0067, and their order | unchanged | unchanged |
| `sorted(RETIRED_NUMBERS)` | `['0032']` | `['0032', '0067']` |
| `validate([stub])`, a stub migration with id `0067_x` | passes | `RegistryError` ending "0067 is retired" |
| tracked files (`git ls-files`) matching `*m0067*` or `0067_summary*` under `src/` and `tests/` | 4 | 0 |
| lines under `src/` and `tests/` naming `SummaryFromStoredText` or `m0067` | 13 (the module 1, registry 2, the test 10) | 0 |
| the record's `status` | `open` (reopened for this edit) | `withdrawn`, set after the edit |
| `check_landing` over the registered ids, problems naming 0067 | 0 (registered, record open) | 0 (unregistered; a registered withdrawn id would be refused) |
| rows written by anything in this revision | 0 | 0 |

Not measured again: the gate report stays at 96dbe86dd; a withdrawn record is never landed.

## 5. Acceptance

2026-12-10, a fresh reviewer agent (sonnet, read-only, minutes 4), sections 1 to 4 and Not covered
at 34e300701. It ran `gh issue list` searches and found no issue on raw-JSON or keyless summaries
for step 1. Its rows, all added to section 4:

1. "No summary keys: 1, unchanged" (added under Must not move).
2. "Served podcast episodes: 3,624, unchanged" (added).
3. The scoreboard row's population: the clone's 3,624 served episodes; no row measures summaries,
   so it is the gate's before/after only (added).
4. An integer for the other episodes' index rows (added: `aux` 440,002, `insights` 161,053,
   `segments` 124,916).

Its spot checks for step 8:

1. Each of the 6 `summary_bullets` equals its JSON string decoded and stripped: the gate report's
   before/after `type_attrs` for item 4734, and the migration's test.
2. Only `summary_text` and `summary_short` removed, every other key byte-identical: the gate
   report's key-level diff for item 4734.
3. `refused: text_differs` for a different sha and `refused: item_missing` for a missing item: the
   migration's unit tests.
4. A second apply writes 0 rows and reports already recovered; `upgrade undo` restores 1 and refuses
   0: the gate's undo and re-apply rows.
5. Item 4734's index rows 2 to 6, no `summary_short`, `bullet:0` to `bullet:5`, every other item's
   rows equal: section 7's targeted build. The Not-covered line on the rows-mode fingerprint is
   settled there first.

The correction to section 2's index row (above, under Search index) was made by the builder after
this read, from a measurement this read prompted. The reviewer did not see it.

### Revision 1 acceptance

Dated: 2026-12-10T19:56

A fresh reviewer agent (sonnet, read only, minutes 4), revision 1 of section 4 with steps 5 to 7
and the gate report. Rows: none missing a number. One claim corrected, and the correction added to
section 4: `code_digest` covers `registry.py`, so it changes. Its spot checks for step 8:

1. The re-measured gate report differs from revision 0's only in `code.sha`, `code_digest` and
   `measured_at`: a diff of the two.
2. The `registry.py` diff touches comment lines only; `flake8 registry.py` 0 errors; the comment
   reads "0064 and 0066".
3. `get_migrations()` order unchanged, 0067 last.

### Revision 2 acceptance

Dated: 2026-12-10T21:48

A fresh reviewer agent (sonnet, read only, about 1.5 minutes over two reads). First read: REVISE,
the table lacked the status, `RETIRED_NUMBERS` and `check_landing` rows, and the `validate` row
was not checkable as written; all four were added. Second read: ACCEPT, with one caveat: the
`check_landing` "before" was stated, not measured. Measured before the edit:
`landing_check.py` gives "0 problem(s)". Its spot checks after the edit:

1. `git ls-files src tests | grep -E 'm0067|0067_summary'` and `git grep 'SummaryFromStoredText\|m0067' -- src tests` print nothing.
2. `get_migrations()`'s last ids and `sorted(RETIRED_NUMBERS)` is `['0032', '0067']`.
3. The record reads `status: withdrawn`, and `check_landing` returns no problem.

## 6. Build

c4a94e79f: `m0067_summary_from_stored_text.py`, a frozen list of one entry, and its six scenario
tests (`tests/integration/upgrade/test_m0067_summary_from_stored_text.py`, written first and red
on the missing module): recovered, dry run, undo then re-apply, `text_differs`, `item_missing`,
already recovered. The stored text is the fixture `tests/fixtures/upgrade/m0067_stored_summary.txt`,
byte-exact (sha256 `234d2d59…77e3`, the frozen one). `pytest` on the file: 6 passed. Two mutants
each fail them: keeping the cut-off seventh string (`POINTS = range(2, 9)`): 2 failed; dropping
the sha check: 1 failed. Registered in 43a08665c, landing with this step and step 8.

## 7. Measure

2026-12-10. **Where:** the walk clone (`podcast_b3_workbench`, read only as `b3walk`) dumped and
restored into `m0067_gate2` on this worktree's own test-db container. Its `corpus` schema was
brought from `corpus_0033_reimport_storage` to batch-3's head `corpus_0034_audience`, as prod's
will be when batch 3 deploys, before 0067 runs. A first copy at `corpus_0033` applied 0067, but
its undo failed: `column r.audience does not exist`. The code's `content_items` has the column;
that copy's table did not. So the measurement is on the schema the code expects. Scripts:
scratchpad `m0067_copy2.sh`, `m0067_step7.py`, `m0067_undo.py`.

**Gate** (`scripts/measure/corpus_change_gate.py --database-url …/m0067_gate2`, at 7d95596bc,
`dirty: false`, a rolled-back transaction): `computed_class: full`, `rows_changed_by_table:
{"content_items": 1}`, `gating_moves: {}`, verify ok ("content_items 4734: 6 bullets, no title,
text or short summary"), `plan_sha256 dc690c29…b4cf`. The gate took no scoreboard: "no row
scoreboard registered: gated on the plan only". Report: `0067_summary_from_stored_text.gate.json`.

**Apply, second apply, undo, re-apply** (`m0067_step7.py`, as written by the framework's
`run_migration` / `undo_migration`), against section 4:

| Number | Predicted | Before | After apply | After undo | After re-apply |
| --- | --- | --- | --- | --- | --- |
| served podcast episodes | 3,624 unchanged | 3,624 | 3,624 | 3,624 | 3,624 |
| all four summary keys | 3,622 unchanged | 3,622 | 3,622 | 3,622 | 3,622 |
| no summary keys | 1 unchanged | 1 | 1 | 1 | 1 |
| bullets only | 0 to 1 | 0 | 1 | 0 | 1 |
| bullets, text, short, no title | 1 to 0 | 1 | 0 | 1 | 0 |
| first bullet starts `{` or `[` | 1 to 0 | 1 | 0 | 1 | 0 |
| `summary_text` starts `{` | 1 to 0 | 1 | 0 | 1 | 0 |
| other items' `type_attrs` (md5 of all) | byte-identical | `35d2737b…` | same | same | same |
| receipts written by the run | 1 | - | 1 | restored 1, kept 0 | 1 |
| item 4734's search documents | summary rows 2 to 6 | 64 (`summary_short`, `bullet:0`) | 68 (`bullet:0` to `bullet:5`) | 64, equal | 68, equal |

- After undo, every number and item 4734's row (sha16 `3069b477…`) equal the before-state; after
  re-apply, every number and the row (`4de63e72…`) equal the first apply's. The undo on the clean
  tree's run gave the frozen sha back for the first bullet (`m0067_undo.py`: True).
- **Second apply: the prediction was wrong.** I predicted "writes 0 rows and reports already
  recovered". The runner refuses it before the migration runs: "0067_summary_from_stored_text is
  applied already". It writes 0 rows, but by refusal, not through the already-recovered path. That
  path (a row holding six bullets and no text keys) is reached only by the unit test, where the row
  was never broken.
- **Scoreboard: not measured.** Section 4's "S1 … A1 equal" was not measured: the gate registers
  no row scoreboard. What stands in for it is the md5 of every other item's `type_attrs`, unchanged.
- **Search index, settled:** the rows build's documents for item 4734 (`episode_docs_from_rows`)
  change from 64 to 68, and its fingerprint (`_episode_fingerprint`) from `ecd7648e…` to
  `a3e58a24…`. So an incremental rows build re-embeds this one episode and skips the rest, whose
  `type_attrs` did not change. Not done: a real LanceDB build. Section 4's "aux 440,002, insights
  161,053, segments 124,916 unchanged" is inferred from the unchanged `type_attrs`, not counted
  after a build.
- **Migrator role:** not exercised. The copy's runs used the test server's `podcast` superuser
  through `migrator_engine`, as the unit tests do.

**Builder's GO / NO-GO: GO.** Every predicted number matched. Two rows are recorded as wrong or
unmeasured: the second-apply mechanism, and the scoreboard. Neither changes a row of the corpus.

### 7, revision 1: measurement

The gate was re-run on `m0067_gate2` at f6875ee61, `dirty: false`, measured at
2026-12-10T19:58:17Z. Diffed against revision 0's report (at 7d95596bc), exactly three keys
differ, as predicted: `code.sha`, `code_digest` (`79bc71d4…45ee6` to `1dfce3ee…f62c`) and
`measured_at`. `plan_sha256 dc690c29…b4cf`, `rows_changed_by_table {"content_items": 1}`,
`gating_moves {}` and verify are equal. `flake8 registry.py`: 0 errors. `get_migrations()` ends
`0055…, 0063…, 0067…`. The apply, undo and re-apply numbers were not re-run: revision 1 changes
no code line. **Builder's GO**, unchanged.

Re-measured after the rebase onto ed2f610e0 (player's RFC-138 viewer threading), at 96dbe86dd,
`dirty: false`, 2026-12-10T21:05:15Z. Against revision 1's report the same three keys differ:
`code.sha`, `measured_at` and `code_digest` (`1dfce3ee…f62c` to `55a4c20a…3a7d`). ed2f610e0 changes
no file under `upgrade/`; the digest covers the modules the migration imports, which it does
change. `plan_sha256 dc690c29…b4cf`, the rows and verify are equal. The migration reads
`content_items` by SQL, not through a served-item reader, so RFC-138's required `viewer` does not
apply to it.

## 8. Verdict

Review budget: minutes 5, tokens 40000.

**Read** (2026-12-10, a fresh agent: reviewer, Sonnet; not the builder, not either step-5 reader;
inputs as file paths: the record and gate report at 96dbe86dd, the migration, its tests and
fixture, the after-state excerpt `m0067_after_excerpt.json`, the step-7 census output
`m0067_step7.out` and the ci-fast log on 96dbe86dd; it ran nothing that measures and queried no
database). The harness measured 35 s and 50,388 tokens: over the token budget by 10,388, under the
minutes. Its block, verbatim except that absolute paths are shortened to `scratchpad` and
repo-relative paths, and the gate's placeholder word quoted without its underscores (the
landing check reads it as an unfinished section):

```text
REVIEW 0067_summary_from_stored_text  2026-12-10  commit 96dbe86dd  reviewer sonnet-step8  minutes 5
INPUTS READ: docs/guides/CORPUS_CHANGE_METHOD.md (255-335); docs/wip/changes/0067_summary_from_stored_text.md; docs/wip/changes/0067_summary_from_stored_text.gate.json (plus `git diff` of the uncommitted copy); src/podcast_scraper/upgrade/migrations/m0067_summary_from_stored_text.py; tests/integration/upgrade/test_m0067_summary_from_stored_text.py (test names and raises only); tests/fixtures/upgrade/m0067_stored_summary.txt; `git show 0552ef703` (registry.py diff); scratchpad m0067_after_excerpt.json, m0067_step7.out, and m0067_cifast_96dbe86dd.log (grep of the tail and the failure at lines 9366-9380, 9997-10003).

PREDICTION vs GATE: 12 rows, 10 equal; differs:
- second apply: predicted "writes 0 rows, reports already recovered" / measured "the runner refuses: applied already", 0 rows written / cause in record (section 7: refused by the runner before the migration runs; the already-recovered path is reached only by the unit test) / accepted. The result "writes 0" holds, the mechanism was wrong, and the record declares it as a miss.
- scoreboard S1..A1 equal: predicted / not measured (gate has `scoreboard_before/after: {}`, "no row scoreboard registered") / cause in record (section 7 "Scoreboard: not measured"; the md5 of all other items' type_attrs `35d2737b…` unchanged stands in) / accepted. The method's "gated on the plan only" covers it, and section 4 itself says no scoreboard row measures summaries.
The ten equal rows: rows changed `{"content_items": 1}`; receipts 1; served episodes 3,624; four-key episodes 3,622; no-keys 1; bullets-only 0 to 1; no-title 1 to 0; `{`/`[` first bullet 1 to 0; `summary_text` starts `{` 1 to 0; other items md5 unchanged; undo restores 1, refuses 0 (kept 0); verify ok; plan_sha `dc690c29…b4cf`; gating_moves `{}`. Revision 1: `code_digest` changed as predicted; the working-tree gate.json diff shows exactly code.sha, code_digest and measured_at changing, as the record says.

REQUIRED ITEMS: segment per verdict 1/1 (the frozen list has one entry, with its sha256 and the string positions 2-7 kept and 8 dropped, in the module docstring and `POINTS`; `verdicts_sha256` is null, which fits a frozen list in code); refusals 2 listed (`text_differs`, `item_missing`, each with a test that uses `pytest.raises`); code clean 96dbe86dd (gate `dirty: false`; HEAD is 96dbe86dd; the gate.json and .md in the working tree are modified but uncommitted, and they hold the 96dbe86dd re-measure, so they must be committed with the verdict); undo recorded (restored 1, kept 0, every number and row sha16 `3069b477…` equal to before); second apply recorded (refused by the runner, mechanism miss declared); census vs gate rows_changed_by_table equal (step 7: receipts_by_table `{"content_items": 1}`, receipt_rows 1, against the gate's `{"content_items": 1}`); not-covered present (six items: prod, on-disk JSON, real LanceDB build, undo across a schema change, migrator grants, dropped title and bullet; the operator-accepted MISSED on the prod baseline is in section 2, and its acceptance is pending); ci-fast log attached (see OPEN CALLS).

AFTER-STATE READ: 1 changed item read (4734, the only one), 1 right, 0 wrong. Six whole bullets, each a full sentence ending in a full stop, in stored order. They match the fixture's strings 2-7 with no JSON punctuation, and the cut-off seventh ("Ultimately, both the fake ") and the cut-off title are dropped and not completed. `summary_text` and `summary_short` are null and `summary_title` stays null. Nothing is invented: no joined paragraph or completed title. `keys_changed` is exactly the three expected keys, with 10 unchanged. The rolled-back dry run left the copy unchanged. Spot checks 8 of 8 pass. Section 5's five: (1) bullets equal the decoded strings, pass; (2) only text and short removed, pass; (3) the refusal unit tests exist, pass (names and `raises` only, I did not run them); (4) second apply writes 0 and undo restores 1, refuses 0, pass; (5) index rows 2 to 6 with no `summary_short` and `bullet:0..5`, pass for the rows build (documents 64 to 68, fingerprint changed). Revision 1's three: (1) three-key diff, pass; (2) registry.py diff is two comment lines only ("0064 and 0066 are Common's"), pass; (3) `get_migrations()` order is stated in the record as ending 0055, 0063, 0067, and I took that from the record without opening the file, pass on the record's word.

OPEN CALLS:
- ci-fast evidence: acceptable as interim evidence. The one failure is `test_every_registered_migration_under_the_regime_is_allowed_to_land`, and its extra items are this record's step 8 "not done (still TODO)" and a missing "Verdict:" line. 13,471 passed, 1 failed, and lint, format and the other tests are green. A green ci-fast on the final committed tree is still required.
- Second-apply mechanism (runner refuses, not the already-recovered path): accept. Both paths write 0 rows, and the already-recovered path has its unit test.
- Scoreboard not measured: accept. No scoreboard row measures summaries, and the md5 of all other items' type_attrs is the stand-in.
- Real LanceDB build not done, and the index counts (aux 440,002 / insights 161,053 / segments 124,916) are inferred, not counted: accept for the clone, with the targeted index step to be verified at deploy (step 10/11).
- Migrator role not exercised: accept, and check at step 10 on prod.
- Undo across a later schema change not tried: accept. Prod's schema is brought to head before 0067 runs, as on the clone.
- The `MISSED:` prod baseline in section 2 needs the operator's explicit acceptance in the record.
- Dropping the title and the short summary instead of keeping the cut-off title: accept. It follows #1878 and shows nothing a listener could take for a whole headline. A listener sees points and no card line.
- The uncommitted gate.json and .md at 96dbe86dd: commit them with the verdict, then re-run the landing check and ci-fast on that tree.

DOUBTED NUMBER: none

VERDICT: GO  Every prediction row equals the gate except the two misses the record itself declares with causes, and item 4734's after-state is six whole points with no raw JSON and nothing invented.
```

Its open calls, answered:

1. ci-fast: re-run on the committed tree that holds this verdict and the shipped outcome (below).
2. The prod baseline `MISSED:` (section 2): the operator's acceptance is not in this record. It
   is asked for at step 9, not assumed here.
3. The real LanceDB build, the `migrator` grants and the undo across a schema change are carried
   to step 10 (prod plan) as checks, as Not covered says.
4. The record and gate report at 96dbe86dd are committed with this verdict.

Verdict: GO, outcome 519efe99ad0fcd38e3b9748bbfdc227babaaa4ba8e206c6e84d31b7f111c0681

ci-fast on the committed tree 62502a8ad (verdict, outcome and gate report in it), 2026-12-10
22:11 to 22:27: `EXIT=0`; test-fast 13,472 passed, 86 skipped, 0 failed; every other stage
passed. Log: scratchpad `m0067_cifast_62502a8ad.log`. The landing check on that tree: 0 problems.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Prod: not read. The prod row may differ from the clone's (another summary run since the
  snapshot); the frozen sha refuses a different text rather than guess.
- The on-disk metadata JSON of the episode (the pre-cut-over file corpus): not changed. After the
  cut-over the corpus is rows.
- The index: measured at step 7 that the rows-mode fingerprint changes for item 4734. Not done: a
  real LanceDB build, before or after.
- Undo across a later schema change: a receipt taken before a column is added, undone by code
  that expects it, was not tried. The first copy showed the reverse direction failing (code
  expecting a column the table lacks).
- The `migrator` role's grants: not exercised (superuser on the copy).
- The truncated title and seventh bullet: dropped, not recovered; recovering them needs an LLM
  call, which only the operator may raise.
