# Corpus change method: how every change to what the corpus serves is planned, judged and shipped

This page explains why the method exists, what it guards against and who does what. Read it to
understand the rules before you change anything the corpus serves. To do the work, follow
[Ship a change to what the corpus serves](CORPUS_CHANGE_HOWTO.md). To look up a number, use
[the scoreboard](CORPUS_CHANGE_SCOREBOARD.md). The method's own version history is in
[the method changelog](CORPUS_CHANGE_METHOD_CHANGELOG.md).

The sections keep their numbers (1 to 7) because source code and change records cite them: section 3
for the scoreboard, section 4 for the procedure and section 4a for what a review is.

## Terms

- **GI:** the grounded-insights artefact (`.gi.json`) of an episode: its insights, each tied to the
  quotes that support it. An installed extension produces it.
- **KG:** the knowledge-graph artefact of an episode: its entities and topics.
- **Gold set:** hand-labelled voices on real episodes, used as labelled truth. See
  [the scoreboard](CORPUS_CHANGE_SCOREBOARD.md#gold-numbers-labelled-truth).
- **Clone (snapshot clone):** a copy of a prod snapshot on which a change is applied and measured. Prod is never the test bed.
- **Regime migration:** a corpus migration from id 0031 on, the ones the method and the outcome hook govern.
- **Outcome hook:** the check in `upgrade/outcome_hook.py` that lets a regime migration apply on prod
  only as it was measured on its clone.
- **Handover:** the report that passes a measured change from the builder to the operator or to the
  deployment side.
- **S1, S7, A1 and the other ids:** scoreboard numbers. Each is defined in
  [the scoreboard](CORPUS_CHANGE_SCOREBOARD.md).

## Why this document exists

On 2026-10-17 migration 0031 passed every check it had and made the corpus worse. It named 48
voices and left all 1,085 of their insights hidden. With 0030 applied first, a clone of the
2026-10-16 prod snapshot went from 28,251 to 28,386 hidden insights; 0031's own effect was +138
insights hidden on unknown voices. It was pushed and handed to prod as good.

Over the 16 days before that, seven speaker migrations and the naming arc ran. The share of
insights hidden by our own naming defect went **up**: 12.4% on 2026-09-30, 13.9% on 2026-10-16.
The work did not move the outcome.

The cause is the method, not one bug. Two independent reviews on 2026-10-17 named the defects
below. This document is the method that replaces them. Every change to naming, attribution or
anything else the corpus serves follows it, and the method itself changes only through its
[changelog](CORPUS_CHANGE_METHOD_CHANGELOG.md) (section 7).

The ids "0030", "0031" and the other four-digit numbers are corpus migration ids. The id 0031 was
renumbered on 2026-10-18: the naming re-derivation that carried it became
`0032_naming_voices_rederived` (held under #2380, retired 2026-10-27 without running), and 0031 is
`0031_named_voices_shown`, the repair of what 0029 left hidden.

**Scope.** A change is anything that alters what a listener sees:

- pipeline code: naming, diarization, GI, KG, ad cut, transcription;
- corpus migrations;
- reprocess batches and backfills;
- rule, threshold or profile changes.

## 1. What was wrong, and the gate that now stops each one

A defect counts as removed only when something stops it **without anyone remembering to**. Each row
names that gate. A gate marked "not built as of" a date did not exist on that date, and step 0 of the
procedure requires it before any other change is judged.

| # | Defect | Evidence | The gate |
| --- | --- | --- | --- |
| D1 | **The builder writes the check, scoped to the builder's own list.** It passes by construction. | 0031's `verify` asks only "does each listed voice carry the listed name?" It cannot see an insight. The parity check compares names per voice. | The prediction is read by a fresh agent before a branch exists (step 5), which adds rows and never removes them; the acceptance criteria are the prediction plus the method's standing checks (see [what a review is](#4a-what-a-review-is)). At step 8 a fresh agent reads the gate report against the prediction and the after-state excerpts; recomputing a number is a test's job, never the review's (operator, 2026-10-27). |
| D2 | **Every check measures change (old vs new); none measures the outcome against a target.** An episode broken under both counts as "agree". | `NAMING-COVERAGE-PLAN-2026-10-10.md` (deleted 2026-10-19; `git show ea1af916f:docs/wip/NAMING-COVERAGE-PLAN-2026-10-10.md`), "Why this was missed". The guardrail (#2334 S8) was moved later and never became an acceptance criterion. | The committed scoreboard command (built; changelog 0.4). The naming gate prints S7/S8 by default (not built as of 2026-10-17; S7/S8 are measured by the gold-insights measure since 2026-10-19, changelog 0.6). |
| D3 | **Mechanics stand in for the outcome.** Undo byte-identity, order equivalence, quote integrity and CI green were reported as proof that the change works. | 0031 handover, 2026-10-17. | Report template (§5): outcome rows first, and a row without a measured value is rejected. Prod refuses a handover without the deploy table (§6; the rule must live in the deployment tooling's own instructions). |
| D4 | **Verdicts come before the measurement that decides them.** | Seven instances on 2026-10-17: "judged", "13× faster", "0031 ready", "expect refusals", "nobody tracks this", "the pipeline keeps producing it", unverified numbers in a review brief. | The step-4 prediction is a dated record on the issue. The template rejects a row with "predicted: —". Step 8 compares against the prediction, not against the builder's account. |
| D5 | **Lessons are memories, not gates.** | 10-10 lesson, 10-16 memory rule, 10-17 repeat. | Migration outcome hook (built 2026-10-18/19, `upgrade/outcome_hook.py`): a regime migration (0031 on) applies on prod only as it was measured on its clone. The shipped outcome is bound to the code digest and the step-8 verdict; prod's per-episode plan must equal the clone's or each difference is accepted with a cause; every episode's after-numbers are compared exactly; the receipt is written on every path past the apply. |
| D6 | **The gold sets and gate measure per-voice accuracy, not insights under the right person.** An 80% guest weighs the same as a 1% clip. A run that reads "0 better, 0 worse" is reported as a pass. | val_v1: 2,010 of 2,382 voices scored. Gates #2362–#2366 read `REGRESSIONS 0 / FIXES 0` on every set. | S7/S8 on the raw-voice join (not built in the naming gate as of 2026-10-17; measured by the gold-insights measure since 2026-10-19, changelog 0.6). A run that moves 0 voices prints "no effect", never "pass", next to the insight-weighted delta. |
| D7 | **Code paths are trusted without being exercised.** m0025's rewrite was only ever used to remove or rename. 0031 was the first to add names, and its gain path never cleared `voice_type` / `surfaceable`. | m0025's rewrite. | A table test on m0025's `_Episode` covering every transition (gained, lost, renamed) across every type (person, unknown, unidentified, commercial). It asserts segment, insight, quote and diagnostics fields together. Named in #2380's "done means". |
| D8 | **Causes are picked from vivid examples, not ranked by measured loss.** | "Corroboration drops the guest" was wrong (#2200 had measured otherwise on 10-01). The "193 episodes" pattern is looser than K8, and its cause is undiagnosed. | The step-3 artefact is produced by a committed script over stored decision records, not classified by hand. |
| D9 | **Existing work is not read first.** | #2200, `naming_coverage.json`, `/metrics` all existed; the first draft claimed none did. Recurred inside v0.1 of this document: "wrong-person attribution is in no issue", when it is K1 #2333, F4a, #2224, #2367 and #2352. | The step-1 reading list is a required section of the issue. The reviewer checks it against `gh issue list` and a docs search before writing acceptance. |
| D10 | **Corrections do not travel.** | "13× faster", "0 → 109 hidden", "worse" for rediarize_only, "re-measured" (it was the advisor's measurement, not a new one). | Every number sent to the operator, prod or an issue carries the script path and snapshot id that produced it. A corrected number goes to every recipient of the original, logged in the report's CORRECTIONS line. |
| D11 | **Partial scope is not stated.** | 0031 reaches 22 of the 835 held voices. | The step-4 prediction states the population reached and not reached, as counts. |
| D12 | **The snapshot does not carry what the scoreboard reads.** | On the 10-16 snapshot, the naming-coverage report (`--lang en`) gives 379 episodes with no named voice against prod's recorded 267: 122 episodes read "no segments" in the backup (prod: 1). There was no 10-17 snapshot (the backup failed). | A one-time check that the backup carries every file the scoreboard reads (not built as of 2026-10-17). Every table carries its snapshot id. Rule when no valid snapshot exists: nothing is judged and nothing ships; the gap is reported. |
| D13 | **"Read" is claimed with no record of what was read.** | "Every stretch read (736)" (0030) and "every one read against the voice's own words" (0031) have no per-item verdicts. The 0031 list holds a wrong-person pair (voice A named as B, and the reverse). Its stored "evidence" is the voice's first words, which were an ad read. | Every read claim attaches a verdicts file (item, verdict, the deciding line) to the issue. A list migration stores the **deciding** evidence per entry (a self-introduction, or the address that identifies the voice), and a test refuses an entry whose evidence holds neither. |
| D14 | **Identity joins by container, not by file.** | "73 of #2332's 91 episodes are in 0030's population" joined by run directory, which holds a whole feed. The per-file answer is 9. It went into the evaluation unchecked. | Every number sent states its join key. Episode identity is `episode_id` or the per-file path, never a directory. |
| D15 | **The clone's population is assumed to be prod's.** | 13 episodes in 0030's snapshot plan were already rewritten on prod (9 by #2332, 4 by #2370); the "~356 recut" estimate was a guess from code. | Before apply, prod produces the per-episode plan (every counter) and it is diffed against the clone's. Every episode in one and not the other is listed with its cause. The migration hook carries this diff. |
| D16 | **Checks that cannot fail.** | 0030's handover spot check "the cold open is in the ad-free text" was true before and after. Its "no <named guest> insights left" was false. | A spot check states what it reads in both states and must be able to fail. Spot checks are chosen by the reviewer. |
| D17 | **Derived surfaces listed from memory.** | 0030's handover omitted the enrichment sidecars (`insight_sentiment`, `insight_density`) and the transcript manifests, which are read at serve time or record counts. | A census of every derived surface built from what the change touches: on files, every sidecar suffix under `metadata/` and `transcripts/`; on rows, every table, view and projection that reads the changed tables, plus the search-index rows of the changed items. Also every reader of the fields the change touches. Each one is ticked or stated as left stale. It is part of the run steps. |
| D18 | **Commands in run steps are written from memory, not checked against the code.** | 0030's run steps said "`index-two-tier` without the drop flag". That CLI always rebuilds (`search/cli_handlers.py`, `drop_existing=True`). On prod (2026-10-17, 21:06–21:11 UTC) it replaced the aux table until prod restored it; title, summary, quote and KG search returned almost nothing for about 5 minutes. | Every write command in run steps cites the code line that shows what it does (rebuild or upsert, drop or keep), and is run on the snapshot clone first with its effect measured. The executor reads the call site of any prod write before running it. |

## 2. Principles

1. **Outcome first.** Every change names the outcome a listener sees that it exists to move, and
   reports that number before any other. (D2, D3)
2. **Predict before building.** The expected movement is written down as a number, with its
   population, before the work starts. A result that differs is investigated, not explained away.
   (D4, D11)
3. **The judge is not the builder.** The prediction is read by an independent agent before any code
   exists, and it may only add to it. The builder never removes or weakens a row. The judge at step 8
   is a second fresh agent that reads what the tests and the gate produced; it does not produce
   numbers. (D1)
4. **Absolute, corpus-wide, on prod data.** Every outcome is measured over the whole served corpus
   on a prod snapshot clone, before and after, with the snapshot id. A subset or a fixture is never
   the evidence. (D2, D12)
5. **Nothing gets worse, and the trade rule.**
   - S1n (named but hidden) and S7-wrong (wrong person) never rise.
   - S1, S2 and S3 may rise only by insights listed by identity in the prediction as one of:
     - leaving a wrong name: removing a wrong name from a real voice lands it in `unknown`;
     - moving into a correctly typed non-person class (an advert read typed `commercial`);
     - an accepted loss the operator approved.
   - Any other rise fails.
   - Removing a wrong name is an improvement, even though it hides an insight.
   - A deploy carries only passing changes. (Operator rule, 2026-10-17)
6. **Rank by loss.** Work starts on the cause that costs the most outcome, measured by a committed
   script from stored decision records. Examples illustrate a cause; they never select it. (D8)
7. **Read before building.** Every change starts with the existing issues, docs, scoreboards and
   metrics on its topic, listed on the issue. (D9)
8. **Every path exercised.** Each branch a change can take has a test on real-shaped data and a
   count on the clone. (D7)
9. **Gates, not lessons.** A lesson becomes a check in code, the runner, the gate or the handover,
   or it is not learned. (D5)
10. **Corrections travel**, with the script path and snapshot id. (D10)
11. **"Not verified" is a complete answer. "Done" without the deciding measurement is not.** (D4)

**The fix ladder** (the repository's `CLAUDE.md`): a read-time fix in the query or view, then a deterministic
migration over stored evidence, then targeted search-index updates, then deterministic re-runs
for the affected items. No relabel, rederive or LLM call is offered. This method judges every
rung.

## 3. The scoreboard

The scoreboard is the yardstick every change is measured against. Its goal is simple: a listener
sees each insight under the person who actually said it. Two things go wrong, and they need
different instruments:

- **Hidden:** a real person's insight is not shown, because we did not name their voice. The
  corpus can count this on its own.
- **Misattributed:** an insight is shown under the wrong person. A wrong name looks exactly like a
  right one, so only labelled truth can measure it (the gold sets), plus one label-free proxy (S11).

Why it is built this way:

- **One definition, one source, one command per number.** A number without its stored script is
  provisional, so a verdict never rests on a figure nobody can reproduce (D10).
- **Some numbers gate and some only cross-check.** S1n, S1c, S7-wrong, S6 and S12 gate. S1, S2 and
  S3 gate under the trade rule (principle 5). The rest are reported and investigated but cannot
  pass or fail a change on their own, because S4 and S5 improved under the defective 0031.
- **The rows are a floor, not the list.** A change also names its own outcome numbers, each with
  its definition, population and script. A naming-only scoreboard cannot judge a change whose
  purpose is not naming (the ad cut gates on its own rows A1 to A4).
- **Counts and shares, always.** Reprocessing and migrations move the denominator.
- **Gold sets measure what the corpus cannot, within limits.** They count voices before they count
  insights, they decay and they do not cover every feed. The limits are stated next to the numbers.

Every definition, every value measured so far and the gold-set limits are in
[the scoreboard reference](CORPUS_CHANGE_SCOREBOARD.md).

## 4. The procedure

The procedure is twelve steps plus a precondition (step 0), and every step leaves a written
artefact attached to the change's issue. A step without its artefact is not done. The point is that
the order cannot be skipped by someone in a hurry: intake, outcome and baseline, diagnosis by loss,
an integer prediction, a fresh reader's acceptance, build, measure on a snapshot clone, verdict,
operator review, a read-only plan from prod, the apply, and a retrospective that becomes a method
change. The step-by-step instructions are in
[Ship a change to what the corpus serves](CORPUS_CHANGE_HOWTO.md#steps).

### The change gate: the procedure is enforced, not remembered

On 2026-10-18 a change of exactly this kind (0031, the repair of 0029) was built straight from the
task: steps 1, 4 and 5 skipped, the method written the day before. So every step now leaves its
artefact in a **change record**, `docs/changes/<id>.md` ([how records work](CORPUS_CHANGE_RECORDS.md),
[template](CORPUS_CHANGE_RECORD_TEMPLATE.md)), and three checks refuse the change without it:

- **Before code:** a Claude Code hook refuses an edit to content code (`content_code` in
  `config/corpus_change_gate.json`: here, the migrations) until an open record lists the path and
  has steps 1 to 5 done, the prediction dated and in integers. A record already measured (it has
  a gate report) guards every path it lists against an edit made under another record: the edit
  waits until the measured record has a new prediction and acceptance, dated after the
  measurement. One path is judged by what the edit does: the migration registry (`registry` in
  the config). There, another record's edit passes a measured record only as an append. Every
  line of the registry is kept, the migration list gains entries after the existing ones, and
  the module gains only their imports (operator, 2026-12-30), so a measured migration keeps its
  entry and its place. Any other registry edit refuses, and so does a shell write, whose text the
  hook cannot see. A migration's version lives in its own module, which stays guarded as above.
  An installed extension that holds
  content code (naming, GI voice flags, the ad cut) keeps the same config and records in its own
  checkout; the hook finds the config above the edited file and judges it with this repo's gate.
- **Before a commit:** the git pre-commit hook runs the same check on the staged files; an
  extension's own pre-commit hook runs it with
  `scripts/hooks/corpus_change_gate_hook.py --staged --root <its checkout>`.
- **Before landing:** a unit test refuses a registered migration from 0031 on without its record,
  its gate report and steps 1 to 8 done.

**Full or light** is decided by what the change does. `scripts/measure/corpus_change_gate.py`
applies a migration on a clone and records what it changed
and every scoreboard number. A migration on files records every file it changed. A migration on
rows records the rows it changed by table (`rows_changed_by_table`) inside a transaction that it
rolls back. Any write to content (a content file or key; any row of a content table) or any move
of a gating number makes it full. The content tables are documents, segments, insights, evidence,
insight_support, insight_mentions, insight_attribution, entities, item_entities and
person_roles. Light changes (covers, artwork sizes, chunk times) keep a two-line record. A skipped
step is written `MISSED:`, and it counts only once the operator has accepted it in the record.

### 4a. What a review is

A review is a read of artefacts that already exist, by someone who did not make them, ending in one
verdict in a fixed block. A full change has two reviews: the prediction read at step 5 and the
verdict at step 8. Both are bounded to 5 minutes, produce no new numbers and never recalculate.
The method's reasons for that are in the next subsection; the checklist, the output block, the
budget and the recalculation rule are in
[what the review checks](CORPUS_CHANGE_HOWTO.md#reference-what-the-review-checks).

### Why a review reads and does not recalculate

A review is a read of artefacts that already exist, by someone who did not make them, ending in one
verdict. Tests and the gate decide whether the numbers are what the code produces. The review
decides what they cannot: whether the numbers are the ones that were promised, whether the change
did what the goal says on the served text, whether anything the method requires is missing, and the
judgment calls the record leaves open. What a review checks is in
[the how-to](CORPUS_CHANGE_HOWTO.md#reference-what-the-review-checks).

A review is not a second measurement. The gate (`scripts/measure/corpus_change_gate.py`: clone apply,
scoreboard before and after, the full `upgrade verify`, files changed, per-episode deltas), the outcome
hook (prod's plan against the clone's, after-numbers compared exactly), the landing test (a stale or
unbound outcome refused), the unit and mutation tests, `make ci-fast`, `make test-integration` and the
blind readers already recalculate everything that can be recalculated. A review that repeats any of them proves nothing they did not
prove and costs the operator an hour. A review that re-derives a number and finds it wrong has found
a missing test, not a reason to re-derive next time.

**The trade, stated.** A defect that only a re-derivation would catch (0036 round 1: the migration
matched the `{}` literal and not `{"identities": []}`) is caught by a scenario test per path and a
mutation run at step 6, or it reaches prod and is fixed forward (decision 3, 2026-10-27). The review
does not carry that weight any more; the tests do.

## 5. Report template

The operator sees the outcome table first and the mechanics second. The report therefore puts the
outcome rows first, and it rejects any row with no measured value or with "predicted: —". This is
the gate for defect D3: mechanics (undo, order equivalence, CI green) are reported after the
outcome, never in place of it. The template itself is in
[the how-to](CORPUS_CHANGE_HOWTO.md#report-template).

## 6. Roles

- **Operator:** sets goals, approves predictions that trade one number against another,
  and decides deploys.
- **Builder (the executing agent):** steps 1–4, 6, 7, 11, 12. Never writes or weakens the acceptance
  criteria.
- **Reviewers:** two fresh agents per full change, one at step 5 and one at step 8, never the builder,
  never resumed (operator decision, 2026-10-17). Each is launched with its inputs as
  file paths, a 5-minute budget and a token budget, and is bound by [what a review is](#4a-what-a-review-is): it reads, it runs nothing
  that walks the corpus, it produces no numbers, it returns INCOMPLETE on overrun, and it names a
  doubted number instead of re-measuring it. Earlier reviews are inputs, not evidence.
- **Deployment side:** refuses any handover without the outcome table, the plan diff and the commands.
  The deployment loads its instructions from the operator's deployment tooling (outside this
  repository), so the rule lives there. Until it is merged there, it is a reminder, not a gate.

## 7. Changing the method

The method is versioned. Every miss or correction gets an entry: what happened, which defect or
principle it touches, and what changes in the method. A change that only adds a reminder is not
accepted. It must change a check, a gate or a step. The entries are in
[the method changelog](CORPUS_CHANGE_METHOD_CHANGELOG.md).

## Operator decisions (2026-10-26 / 27)

From the 0034 / 0035 / 0036 release (records in `docs/changes/`):

1. **A mixed voice's majority is measured in seconds of talk**, not in segments: the person with
   most of the voice's talk, in seconds, decides whether its name stays (decided 4 voices of 0034).
2. **A clone measurement runs the full `upgrade verify`.** On 2026-10-27 0035 left 0030's ad cut
   stale on 2 episodes; each migration's own verify passed on the clone, and only prod's full
   verify saw it. The gate now records every applied migration's verify (step 7).
3. **A failure found after a prod apply is fixed forward**, never by restoring: 0030's own apply
   was re-run for the 2 episodes after 0036.

## Operator decisions (2026-10-17)

1. **The scoreboard as the yardstick:** yes.
2. **The reviewer:** yes. A fresh advisor per change, always spun out: the key rule.
3. **Gold sets:** yes, as below.
   - refresh the 51 stale cases as a new labels version, re-cut from the served run. A label
     carries over only where the voice's talk share and first/last seconds match; otherwise
     relabel;
   - draw a new validation set now, half sampled in proportion to hidden insights per feed and
     half uniform over served episodes. Label it; score it once per candidate, logging every
     scoring in the runbook. val_v1 becomes development-tier;
   - audit a sample of about 40 undecidable voices with a stronger model, to split "the text
     cannot tell" from "the labeller gave up". Report both; never relabel to flatter.
4. **Where the method lives:** here in `docs/guides/`, absorbing the acceptance rule of
   the naming gate. Referenced from the repo `AGENTS.md`, in the mkdocs nav, `docs-preflight` green before
   commit.
5. **Where the deployment's refusal rule is written:** the operator's deployment tooling (outside
   this repository, §6). Approved.
