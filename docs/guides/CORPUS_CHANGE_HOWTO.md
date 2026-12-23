# Ship a change to what the corpus serves

Follow this procedure for any change that alters what a listener sees: naming, diarization, GI, KG,
the ad cut, a corpus migration, a reprocess batch, or a rule, threshold or profile change. At the
end the change has a change record, a measured outcome table, two independent reads and a prod plan
you can apply. Why each step exists is in
[the corpus change method](CORPUS_CHANGE_METHOD.md); every number named below is defined in
[the scoreboard](CORPUS_CHANGE_SCOREBOARD.md).

## Before you start

- Know the roles ([section 6 of the method](CORPUS_CHANGE_METHOD.md#6-roles)): you are the builder;
  the reviewers are two fresh agents, never you; the operator decides.
- A valid prod snapshot and a clone of it. Without one, nothing is judged and nothing ships
  (defect D12 in the method).
- The corpus scoreboard command, S7 and S8 measured by the gold-insights measure, and the migration
  outcome hook (step 0).
- A change record started from the [template](CORPUS_CHANGE_RECORD_TEMPLATE.md) as
  `docs/wip/changes/<id>.md`. [Corpus change records](CORPUS_CHANGE_RECORDS.md) says how. A hook refuses edits to content code until
  the record lists the path and has steps 1 to 5 done.
- `<id>` below is the migration's full id, for example `0031_named_voices_shown`. A migration is
  *on files* or *on rows*; each step says where they differ.

## Steps

Every step leaves a written artefact, attached to the change's issue. A step without its artefact
is not done. A skipped step is written `MISSED:`, and it counts only once the operator has accepted
it in the record.

### Step 0: Check that the gates exist

1. Check that the scoreboard command, S7 and S8 in the gate, the migration outcome hook and a valid
   snapshot (D12) exist. If one is missing, building it is the change.

   Result: all four exist, or the change is the one that builds the missing one.

- **Artefact:** none.
- **Who:** the builder; the reviewer checks.

### Step 1: Intake

1. Read every open and recent issue, doc, scoreboard and metric on the topic (`gh issue list` and a
   docs search).
2. Write the reading list on the issue, one line per item, stating what is already known and
   measured.

   Result: the reading list is on the issue.

- **Artefact:** the reading list.
- **Who:** the builder.

### Step 2: Outcome and baseline

1. Name the scoreboard numbers the change targets.
2. Take the baseline on a fresh prod snapshot clone, with its snapshot id. With no valid snapshot,
   stop and report.

   Result: a baseline table with the command, its output and the snapshot id.

- **Artefact:** the baseline table.
- **Who:** the builder.

### Step 3: Diagnosis by loss

1. Rank causes by outcome lost, with a committed script over stored decision records (decision
   traces, LLM verdicts, diagnostics).
2. Read samples of each top cause.

   Result: a ranked cause table with the script path and the read samples.

- **Artefact:** the ranked cause table.
- **Who:** the builder.

### Step 4: Prediction

1. For the chosen cause, write **integers on a named snapshot** for each gating number and each of
   the change's own outcome numbers. "~" is not a prediction, and "within prediction" can only be
   claimed against integers.
2. Write the population reached and not reached (counts), the trade-rule moves listed by identity,
   and what must not move.
3. Stamp the prediction with the UTC date-time read from the clock, never later than the commit that
   adds it:

   ```bash
   date -u +%Y-%m-%dT%H:%MZ
   ```

   Result: a dated prediction on the issue, before any code. When the population moves (D15),
   restate the prediction before the apply, never explain it after.

- **Artefact:** the dated prediction.
- **Who:** the builder.

### Step 5: Acceptance

1. Launch a fresh agent (never the builder) with the record and the tracker as file paths, a
   5-minute budget and a token budget. It reads under [the review checklist](#reference-what-the-review-checks).
2. It checks step 1's list against the tracker and reads sections 1 to 4 of the change record.
3. It returns at most 10 lines: rows the prediction lacks (an outcome number without an integer or
   population, a must-not-move row, a trade-rule move not by identity) and the spot checks it will
   read at step 8.
4. Add every row it names to the prediction. Never remove one. No acceptance list is written; the
   acceptance criteria are the prediction plus the standing checks.

   Result: the step-5 output is in the record, before a branch exists.

- **Artefact:** the step-5 output.
- **Who:** the reviewer.

### Step 6: Build

1. Write the scenario test first (real-shaped data, every path from principle 8 of the method).
2. Write the change. A list migration stores the deciding evidence per entry (D13).

   Result: tests that fail without the change and pass with it.

- **Artefact:** tests and code.
- **Who:** the builder.

### Step 7: Measure

Run on a snapshot clone. Do the sub-steps in this order.

1. Run the change gate. It copies the clone, takes the scoreboard, applies the migration to the copy,
   reads its `verify`, takes the scoreboard again and lists every changed file:

   ```bash
   python scripts/measure/corpus_change_gate.py --migration <id> \
       --clone <snapshot clone> --work <empty dir> \
       --out docs/wip/changes/<id>.gate.json --snapshot <snapshot id>
   ```

   For a migration on rows, pass `--database-url <restored copy of prod's dump>` instead of
   `--clone` and `--work`. The apply then runs in a transaction that is rolled back.

   Result: `<id>.gate.json` holds the class (FULL or LIGHT), the scoreboard before and after, the
   files changed (or `rows_changed_by_table`) and the per-episode plan.

2. Read the full `upgrade verify` result in the report. It covers every migration the clone has
   applied, not only the change's own `verify`. The report records it as `verify_all`, and as
   `verify_regressions` every check that passed on the clone and fails after the change. To run it
   by hand:

   ```bash
   python -m podcast_scraper.cli upgrade verify --corpus-dir <clone>
   ```

   Result: `verify_regressions` is 0.

3. Run the full-clone undo test. On files: restored N, refused 0, byte-identical to the snapshot,
   and `verify` reads the migration as pending again. On rows, undo from the receipts:

   ```bash
   python -m podcast_scraper.cli upgrade undo --migration <id> --dry-run
   ```

   Result: N rows restored, 0 refused, each restored row equal to its receipt's before-image, and
   the migration reads pending again. This page names no CLI command for the undo on files.

4. Keep the per-episode plan with every counter (and, where cheap, each input file's sha256), for
   the step-10 diff.
5. Write the derived-surface census (D17): every table, view and projection, or every sidecar
   suffix, that reads what the change touches, each ticked or stated as left stale.
6. Write the per-voice before/after excerpts for every changed voice, up to 10: the deciding
   segment with the old and new label, the role, and the names of the episode's other voices. The
   step-8 read then never opens the corpus.
7. Write the builder's own verdict, GO or NO-GO with the one number that decides it, before any
   review is launched.

   Result: the record holds the before/after table, the gate output, the undo result, the plan file,
   the census, the excerpts and the builder's verdict. Also run the whole-corpus replay, the gold
   gates and the counts per path.

- **Artefact:** the before/after table, gate output, undo result, plan file, census, excerpts and
  the builder's verdict.
- **Who:** the builder.

### Step 8: Verdict

1. Run `make ci-fast` on the committed tree and attach the log.
2. Launch a fresh agent (never the builder, never the step-5 agent, never resumed) with the inputs as
   file paths and a time and token budget. It reads under [the review checklist](#reference-what-the-review-checks). Hard stop at 10 minutes.
3. It reads the gate report against the dated prediction row by row, checks the required items are
   present, reads the after-state excerpts and the step-5 spot checks, answers the open judgment
   calls, and returns the [step-8 block](#step-8-output). It runs nothing that walks the corpus. A
   doubted number follows [the recalculation rule](#the-recalculation-rule).
4. A miss sends the work back to step 3, never a reworded pass.
5. On GO, for a regime migration, write the shipped outcome:

   ```bash
   python scripts/measure/build_outcome.py --migration <id>
   ```

   It refuses unless the gate report was measured on clean code and the record's last `Verdict:`
   line in step 8 is GO or GO WITH CONDITIONS. It prints the outcome's sha256, which the record's
   verdict line must name.

   Result: the step-8 block with a verdict of GO, NO-GO or INCOMPLETE.

- **Artefact:** the step-8 block and the ci-fast log.
- **Who:** the reviewer.

### Step 9: Operator review

1. Send the operator the report ([template](#report-template)): the outcome table first, the
   mechanics second, and a not-covered list as long as the covered list.

   Result: the operator decides.

- **Artefact:** the report.
- **Who:** the operator decides.

### Step 10: Before apply or deploy

1. Have prod produce its own per-item plan, read-only. On files: the dry run plus the plan listing.
   On rows: the migration's plan inside a transaction that is rolled back, run as `migrator`.

   ```bash
   python scripts/measure/plan_diff_ro.py --migration <id> --corpus <prod corpus> --out <file outside the corpus>
   python -m podcast_scraper.cli upgrade run --dry-run --corpus-dir <prod corpus>
   ```

   Result: a plan diff against the clone's. Every difference is listed with its cause, or the run
   stops (D15). For a regime migration the outcome hook enforces this at the apply: it exits 4 until
   an accept file lists each difference with its cause and the operator's approval (pass it as
   `upgrade run --accept-plan-diff <file>`).

2. For a deploy, run everything it carries (pipeline code plus migrations, in runner order) on one
   fresh snapshot clone, and check that the gating numbers pass under principle 5.
3. Write the run steps with every derived surface from the step-7 census. Write the job and its undo
   for exactly the migrations being run.

- **Artefact:** the plan diff, the deploy table and the run steps.
- **Who:** the operator decides.

### Step 11: After apply or deploy

1. Re-measure on prod and check the apply's counts against the restated prediction. Any other number
   stops the run before the derived-surface steps.
2. Run the reviewer's spot checks.
3. Read prod warnings for the affected window.
4. For a migration on rows whose after-commit surfaces failed (exit 6), run them again:

   ```bash
   python -m podcast_scraper.cli upgrade surfaces --migration <id>
   ```

   Result: the post-run table matches the prediction.

- **Artefact:** the post-run table.
- **Who:** the builder, on prod.

### Step 12: Retrospective

1. Turn any miss, surprise or correction into a method change
   ([changelog](CORPUS_CHANGE_METHOD_CHANGELOG.md)). A defect a review could only have found by
   recomputing becomes a test at step 6 of the next change, never a recomputation at step 8.

   Result: an entry in the method changelog.

- **Artefact:** the changelog entry.
- **Who:** the builder and the operator.

## Reference: what the review checks

This is the checklist for the step-5 and step-8 reviews, not a procedure. A review is a read of artefacts that already exist, by someone who did not make
them, ending in one verdict. It takes at most 5 minutes. It produces no new numbers. Why a review reads and does not
recalculate is in [the method](CORPUS_CHANGE_METHOD.md#why-a-review-reads-and-does-not-recalculate).
Light changes have no review.

### What a review is for

Tests and the gate decide whether the numbers are what the code produces. They cannot decide these
four things, and the review does:

1. whether the numbers are the ones that were promised: the gate report against the dated
   prediction, row by row, and whether each difference has a cause written in the record or a story;
2. whether the change did what the goal says on the served text: what a listener now sees for the
   changed voices, read in the after-state;
3. whether anything the method requires is missing from the record. An item is present or it is
   not; the reviewer does not fill it;
4. the judgment calls the record leaves open, each answered in one line.

### Two reviews per full change, and no others

| | Prediction read (step 5) | Verdict (step 8) |
| --- | --- | --- |
| When | after the prediction is dated, before any code | after step 7, after the builder's own GO or NO-GO is in the record |
| Who | a fresh agent; never the builder | a fresh agent; never the builder, never the step-5 agent, never resumed |
| Inputs (file paths, given at launch) | the record, sections 1 to 4; the tracker and docs for step 1 | the record; `<id>.gate.json`; the frozen list and the verdicts file; the per-voice before/after excerpts from step 7; the step-5 output; the ci-fast log |
| Checks | step 1's list against the tracker (D9); every gating number and each of the change's own numbers has an integer and a population (D4, D11); what must not move is listed; trade-rule moves are by identity; the spot checks it will read at step 8, each able to fail (D16) | (a) prediction vs gate, row by row, each difference with its cause accepted or not; (b) required items present: a deciding segment per verdict (D13), refusals listed, code clean at the sha that ships, undo and second-apply results, the derived-surface census against the gate's `files_changed_by_suffix`, or `rows_changed_by_table` for a migration on rows (D17), the not-covered list, the ci-fast log; (c) the after-state read: every changed voice up to 10, from the excerpts, plus the step-5 spot checks; (d) the open judgment calls |
| Budget | 5 minutes | 5 minutes; a hard stop at 10 returns INCOMPLETE with what was read |
| May run | nothing | nothing that walks the corpus. Opening a named file is reading; a script over `transcripts/` or `metadata/` is measuring |
| Output | at most 10 lines: rows to add to the prediction, the spot checks; or "complete". The builder adds them and never removes them | the block below |

### The acceptance criteria

The acceptance criteria are the prediction (its integers and populations, with the step-5 rows)
plus the method's standing checks (the gate report, `verify_regressions` = 0, the full-clone
undo, the second apply writing nothing, deciding evidence per entry, `make ci-fast` green on the
committed tree). They are not restated per change. A criterion is an integer on a named snapshot or
a yes/no on a named artefact, and it names which artefact answers it: a gate row, a test name, a
hook check, a record section. A criterion that says "the reviewer measures", "with its own code" or
"re-derives" is void.

### Step 8 output

The output has this shape, verbatim:

```text
REVIEW <id>  <date>  commit <sha>  reviewer <agent>  minutes <n>
INPUTS READ: <paths>
PREDICTION vs GATE: <n> rows, <k> equal; differs: <row: predicted / measured / cause in record / accepted or not>
REQUIRED ITEMS: segment per verdict <n/n>; refusals <n> listed; code clean <sha>; undo <recorded/missing>; second apply <recorded/missing>; census vs gate suffixes <equal/differs: ...>; not-covered <present/thin: ...>; ci-fast log <attached/missing>
AFTER-STATE READ: <n> changed voices read, <n> right, <n> wrong (<ids>); spot checks <n> of <n> pass
OPEN CALLS: <one line each>
DOUBTED NUMBER: <none | the number, the reason, test or one re-measure>
VERDICT: GO | NO-GO | INCOMPLETE  <one sentence: the deciding item>
```

### The review budget is enforced

Introduced in method version 1.0. For every review dated from 2026-11-04 the change gate
(`quality/change_gate.review_budget_problems`, in the landing check and over every record by
`test_every_record_in_the_repo_keeps_the_review_budget`) refuses a step 8 whose review block
reports no `minutes <n>`, whose review ran past 10 minutes and does not say `VERDICT: INCOMPLETE`,
or that has no `Review budget: minutes <n>, tokens <n>` line stating what the reviewer was launched
with. The minutes are the reviewer's own report: the gate checks the record's form, not the real
cost, which only the harness that ran the review can measure.

### The recalculation rule

A reviewer who doubts a number names it and the reason under DOUBTED
NUMBER. Then one of two things happens, never a third:

- the doubt would apply to any change: the builder writes the test (a gate row, a unit test, a hook
  check) and the gate runs again, as the method already requires;
- the doubt is particular to this change: one named number, re-measured once by the builder, with
  the command and its cost stated first and the operator's approval.

Never: the reviewer re-measures; "every number"; a re-measure without the operator's approval.

### Never, in a review

Each of these happened at 0037's step 8 on 2026-10-27:

- copying the corpus (9 GB), applying the migration, running `upgrade verify` on anything, running
  the scoreboard;
- "measure every criterion with your own code": a reviewer with its own code is a second builder;
- a launch without the inputs as file paths, a time budget and a token budget;
- a run that continues past its budget, or whose output is not flushed: it returns INCOMPLETE and
  what it read;
- "waiting is cheaper than restarting" without the measurement that says so;
- a review launched so that someone else owns the GO: the builder's GO or NO-GO is in the record
  first.

And at any time: rewording a NO-GO into a pass; adding criteria at step 8; treating an earlier
review as evidence; re-reading what the blind readers read instead of what the clone serves.

## Report template

A row with no measured value, or with "predicted: —", is rejected.

```text
OUTCOME (snapshot <release id>, clone)   before → after   predicted   pass?
OWN   the change's own outcome numbers (definition, population, script)  ...
S1n named but hidden                    ...
S1  hidden by our defect (trade-rule moves listed)  ...
S1c consistency (must be 0)             ...
S12 quotes off their text               ...
S7  gold: correct / wrong person / unnamed (insights)  ...
S6  gold regressions (or "no effect")   ...
S2  all hidden, by type (trade-rule moves listed)       ...
S3  principal unidentified              ...
S9  unattributed talk share             ...
S10a / S10b episodes with zero visible insights (attributed / panel)  ...
S11 non-person names on shown insights  ...
S4  named quotes share (cross-check)    ...
S5  episodes with no named voice (cross-check, prod /metrics only)  ...
S8  undecidable                         ...

POPULATION: reached N / not reached M; clone vs prod plan diff
COMMANDS: <each number's definition, join key, script path, command and output fragment>
UNDO: <full-clone undo result>
DERIVED SURFACES: <each from the census: done / when / left stale and why>
PATHS EXERCISED: <counts per path>
READ: <reviewer's sample: how many changed voices, the verdicts>
NOT COVERED / NOT VERIFIED: <at least as long as the above>
CORRECTIONS SENT: <any earlier number this changes, and to whom>
```

## Related

- [Corpus change method](CORPUS_CHANGE_METHOD.md): why the method exists, the defects it stops, the principles, the roles.
- [Corpus change scoreboard](CORPUS_CHANGE_SCOREBOARD.md): the definition and last value of every number.
- [Method changelog](CORPUS_CHANGE_METHOD_CHANGELOG.md): how the method changed.
