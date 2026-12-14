# Corpus change method — how every change to what the corpus serves is planned, judged and shipped

Status: **DRAFT v1.1** (2026-11-29). Practice runs: the 0030/0031 evaluation and 0030's go. Built under it: `0031_named_voices_shown` (the 0029 repair, through revision B.6), the S7/S8 instrument and the migration outcome hook, each with its record in `docs/wip/changes/`.

> **Renumbered 2026-10-18.** "0031" in this document is the naming re-derivation, now
> `0032_naming_voices_rederived` (held under #2380, retired 2026-10-27 without running). The id 0031 now belongs to
> `0031_named_voices_shown`, the repair of what 0029 left hidden.

## Why this document exists

On 2026-10-17 migration 0031 passed every check it had and made the corpus worse. It named 48
voices and left all 1,085 of their insights hidden. With 0030 applied first, a clone of the
2026-10-16 prod snapshot went from 28,251 to 28,386 hidden insights; 0031's own effect was +138
insights hidden on unknown voices. It was pushed and handed to prod as good.

Over the 16 days before that, seven speaker migrations and the naming arc ran. The share of
insights hidden by our own naming defect went **up**: 12.4% on 2026-09-30, 13.9% on 2026-10-16.
The work was busy and thoroughly checked, and it did not move the outcome.

The cause is the method, not one bug. Two independent reviews (Fable 5 advisor, 2026-10-17) named
the defects below. This document is the method that replaces them. Every change to naming,
attribution or anything else the corpus serves follows it, and the method itself changes only
through its changelog (section 7).

**Scope.** A change is anything that alters what a listener sees:

- pipeline code: naming, diarization, GI, KG, ad cut, transcription;
- corpus migrations;
- reprocess batches and backfills;
- rule, threshold or profile changes.

## 1. What was wrong, and the gate that now stops each one

A defect counts as removed only when something stops it **without anyone remembering to**. Each row
names that gate. A gate marked *to build* does not exist yet, and strategy item 1 builds it before
any other change is judged.

| # | Defect | Evidence | The gate |
| --- | --- | --- | --- |
| D1 | **The builder writes the check, scoped to the builder's own list.** It passes by construction. | 0031's `verify` asks only "does each listed voice carry the listed name?" It cannot see an insight. The parity check compares names per voice. | The prediction is read by a fresh agent before a branch exists (step 5), which adds rows and never removes them; the acceptance criteria are the prediction plus the method's standing checks (§4a). At step 8 a fresh agent reads the gate report against the prediction and the after-state excerpts; recomputing a number is a test's job, never the review's (operator, 2026-10-27). |
| D2 | **Every check measures change (old vs new); none measures the outcome against a target.** An episode broken under both counts as "agree". | `NAMING-COVERAGE-PLAN-2026-10-10.md` (deleted 2026-10-19; `git show ea1af916f:docs/wip/NAMING-COVERAGE-PLAN-2026-10-10.md`), "Why this was missed". The guardrail (#2334 S8) was moved later and never became an acceptance criterion. | The committed scoreboard command (*to build*, strategy 1a). The naming gate prints S7/S8 by default (*to build*, 1b). |
| D3 | **Mechanics stand in for the outcome.** Undo byte-identity, order equivalence, quote integrity and CI green were reported as proof that the change works. | 0031 handover, 2026-10-17. | Report template (§5): outcome rows first, and a row without a measured value is rejected. Prod refuses a handover without the deploy table (§6; the rule must live in the deployment tooling's own instructions). |
| D4 | **Verdicts come before the measurement that decides them.** | Seven instances on 2026-10-17: "judged", "13× faster", "0031 ready", "expect refusals", "nobody tracks this", "the pipeline keeps producing it", unverified numbers in a review brief. | The step-4 prediction is a dated record on the issue. The template rejects a row with "predicted: —". Step 8 compares against the prediction, not against the builder's account. |
| D5 | **Lessons are memories, not gates.** | 10-10 lesson, 10-16 memory rule, 10-17 repeat. | Migration outcome hook (built 2026-10-18/19, `upgrade/outcome_hook.py`): a regime migration (0031 on) applies on prod only as it was measured on its clone. The shipped outcome is bound to the code digest and the step-8 verdict; prod's per-episode plan must equal the clone's or each difference is accepted with a cause; every episode's after-numbers are compared exactly; the receipt is written on every path past the apply. |
| D6 | **The gold sets and gate measure per-voice accuracy, not insights under the right person.** An 80% guest weighs the same as a 1% clip. A run that reads "0 better, 0 worse" is reported as a pass. | val_v1: 2,010 of 2,382 voices scored. Gates #2362–#2366 read `REGRESSIONS 0 / FIXES 0` on every set. | S7/S8 in the naming gate on the raw-voice join (*to build*, 1b). A run that moves 0 voices prints "no effect", never "pass", next to the insight-weighted delta. |
| D7 | **Code paths are trusted without being exercised.** m0025's rewrite was only ever used to remove or rename. 0031 was the first to add names, and its gain path never cleared `voice_type` / `surfaceable`. | m0025's rewrite. | A table test on m0025's `_Episode` covering every transition (gained, lost, renamed) across every type (person, unknown, unidentified, commercial). It asserts segment, insight, quote and diagnostics fields together. Named in #2380's "done means". |
| D8 | **Causes are picked from vivid examples, not ranked by measured loss.** | "Corroboration drops the guest" was wrong (#2200 had measured otherwise on 10-01). The "193 episodes" pattern is looser than K8, and its cause is undiagnosed. | The step-3 artefact is produced by a committed script over stored decision records, not classified by hand. |
| D9 | **Existing work is not read first.** | #2200, `naming_coverage.json`, `/metrics` all existed; I claimed none did. Recurred inside v0.1 of this document: "wrong-person attribution is in no issue", when it is K1 #2333, F4a, #2224, #2367 and #2352. | The step-1 reading list is a required section of the issue. The reviewer checks it against `gh issue list` and a docs search before writing acceptance. |
| D10 | **Corrections do not travel.** | "13× faster", "0 → 109 hidden", "worse" for rediarize_only, "I re-measured it" (it was the advisor's measurement). | Every number sent to the operator, prod or an issue carries the script path and snapshot id that produced it. A corrected number goes to every recipient of the original, logged in the report's CORRECTIONS line. |
| D11 | **Partial scope is not stated.** | 0031 reaches 22 of the 835 held voices. | The step-4 prediction states the population reached and not reached, as counts. |
| D12 | **The snapshot does not carry what the scoreboard reads.** | On the 10-16 snapshot, the naming-coverage report (`--lang en`) gives 379 episodes with no named voice against prod's recorded 267: 122 episodes read "no segments" in the backup (prod: 1). There was no 10-17 snapshot (backup failed, #2378). | A one-time check that the backup carries every file the scoreboard reads (*to build*). Every table carries its snapshot id. Rule when no valid snapshot exists: nothing is judged and nothing ships; the gap is reported. |
| D13 | **"Read" is claimed with no record of what was read.** | "Every stretch read (736)" (0030) and "every one read against the voice's own words" (0031) have no per-item verdicts. The 0031 list holds a wrong-person pair (Hard Fork: Kevin Roose's voice named Jill Lepore and the reverse). Its stored "evidence" is the voice's first words, which were an ad read. | Every read claim attaches a verdicts file (item, verdict, the deciding line) to the issue. A list migration stores the **deciding** evidence per entry (a self-introduction, or the address that identifies the voice), and a test refuses an entry whose evidence holds neither. |
| D14 | **Identity joins by container, not by file.** | "73 of #2332's 91 episodes are in 0030's population" joined by run directory, which holds a whole feed. The per-file answer is 9. It went into the evaluation unchecked. | Every number sent states its join key. Episode identity is `episode_id` or the per-file path, never a directory. |
| D15 | **The clone's population is assumed to be prod's.** | 13 episodes in 0030's snapshot plan were already rewritten on prod (9 by #2332, 4 by #2370); my "~356 recut" was a guess from code. | Before apply, prod produces the per-episode plan (every counter) and it is diffed against the clone's. Every episode in one and not the other is listed with its cause. The migration hook carries this diff. |
| D16 | **Checks that cannot fail.** | 0030's handover spot check "the cold open is in the ad-free text" was true before and after. Its "no Felix by Rogo insights left" was false. | A spot check states what it reads in both states and must be able to fail. Spot checks are chosen by the reviewer. |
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

**The fix ladder** (CLAUDE.md): a read-time fix in the query or view, then a deterministic
migration over stored evidence, then targeted search-index updates, then deterministic re-runs
for the affected items. No relabel, rederive or LLM call is offered. This method judges every
rung.

## 3. The scoreboard: what each number measures, and where prod is today

**The goal it serves.** A listener sees each insight, under the person who actually said it. Two
things go wrong, and they need different instruments:

- **Hidden:** a real person's insight is not shown, because we did not name their voice. The
  corpus can count this on its own.
- **Misattributed:** an insight is shown under the wrong person. A wrong name looks exactly like a
  right one, so only labelled truth can measure it (the gold sets), plus one label-free proxy (S11).

**Which numbers gate.**

- S1n, S1c, S7-wrong, S6 and S12 gate.
- S1, S2 and S3 gate under the trade rule (principle 5).
- The rest are cross-checks: they are reported and investigated, but cannot pass or fail a change
  on their own.

**These rows are a floor, not the list.** A change also names its **own** outcome numbers, each
with its definition, population and script. The ad cut, for example, gates on rows A1–A4 below. A
naming-only scoreboard cannot judge a change whose purpose is not naming (both reviews of 0030
found this).

Every row has one definition, one source, and one command. Every measured value carries its
snapshot id or timestamp.

**The committed command** is the corpus scoreboard; its definitions ship with the extension that provides it. It covers S1, S1n, S1c, S2, S3, S10a, S10b, S12 and
A1, and writes out every population gap, zeros included. A value in this section that it did not
produce is marked provisional. No number enters this section without its script stored.

### Corpus numbers (whole served corpus, prod data)

| # | Exact definition | Gates? | Source | Snapshot `snapshot-prod-20261016` | Prod live 2026-10-17 ~16:09 |
| --- | --- | --- | --- | --- | --- |
| S1 | Insight nodes with `surfaceable is False` **and** `speaker_voice_type == "unknown"`, over all Insight nodes; served episodes, all languages. "Hidden by our naming failure." | yes | GI files | 16,212 / 116,649 (13.9%) | not measured: no 10-17 snapshot (#2378) |
| S1n | **Named but hidden, must not rise:** Insight nodes whose `speaker` is a real name (not `SPEAKER_NN`, not empty), yet `surfaceable is False` with type `unknown` or `unidentified`. This is exactly how 0031 failed, and S1c cannot see it: the type still says unknown. | yes | GI files | 1,786 (before any 0031). After 0030+0031 on the clone: 2,871 (+1,085 = 0031's named voices) | not measured |
| S1c | Consistency count, must be 0: Insight nodes whose type says person (or no type) but `surfaceable is False`, plus nodes typed `unknown` whose `surfaceable` is not False. | yes (= 0) | GI files | 0 (also 0 after 0030, and after 0030+0031: blind to 0031's failure, hence S1n) | not measured |
| S2 | Insight nodes with `surfaceable is False`, over all Insight nodes, split by `speaker_voice_type`. | trade rule | GI files | 28,251 (24.2%): unknown 16,212, unidentified 11,959, commercial 80 | not measured |
| S3 | Of S2's `unidentified`: insights on a voice holding ≥30% of the episode's talk time (diagnostics `talk_time_s`; the denominator includes ad voices' talk). The diagnostics file is found by the transcript's file name under `transcripts/`, not by the stored absolute `/app/...` path (v0.1 used the stored path and wrongly reported 6,542 and "1,694 with no diagnostics"). **The voice must be found by the raw-voice join (S7's), not by the insight's `speaker`:** after a rename, `speaker` is a name and the lookup fails (0031's apparent −581 was this artefact). | trade rule | GI + `*.speakers.diagnostics.json` | **8,236** (committed command; on the 0030 and 0030+0031 clones too). The 7,710 written here before came from the insight-`speaker` join this row forbids; the difference is 526 named guests still typed `unidentified`, read 12 of 12 correct by the reviewer | not measured |
| S4 | Quote nodes whose `speaker_id` starts with `person:`, over all Quote nodes; English episodes only. | **no**: it improved under the defective 0031 (+2,051 named quotes on the clone) | `/metrics` `podcast_corpus_named_quotes` / `podcast_corpus_quotes` | 165,739 / 224,960 (73.7%) | 169,350 / 226,459 (74.8%) |
| S5 | English served episodes with GI where no segment carries a non-`SPEAKER_NN` label. | **no**: improved under the defective 0031 (−12 on the clone); **not reproducible from the backup** (D12) | same; `/metrics` `podcast_corpus_episodes_no_named_voice` | prod's record: 267. From the snapshot: 379 (122 without segments) | 199 |
| S9 | Unattributed talk share: the corpus mean of `unattributed_talk_share` and `unattributed_defect_share` from every speaker-diagnostics file (#1897). It is independent of how many insights the model happened to emit. | cross-check | diagnostics | not measured | not measured |
| S10a | Episodes with zero visible insights on the attributed surfaces: insights exist but `insights_from_gi(gi)` with the default arguments returns none. | cross-check | GI + `server/app_gi_view.py` | 189 (190 after 0030: Ben Horowitz, whose one visible insight was a Ramp read) | not measured |
| S10b | Episodes whose own insights panel is empty: `insights_from_gi(gi, unattributed_fallback=True)` returns none (#2198's definition). | cross-check | same | 2 (2 after 0030) | not measured |
| S12 | **Quote integrity:** Quote nodes whose `char_start:char_end` does not slice to their own text in the file their `transcript_ref` names, corpus-wide. What "Play from" and clips land on. | yes (must not rise) | GI + transcripts | 167 (24 after 0030: 143 off → ok, 0 ok → off). Also 244 quotes whose `transcript_ref` names a missing file. | not measured |
| S11 | Non-person names on shown insights: shown Insight nodes whose `speaker` fails the pipeline's person-name test (`is_person_name` / `plausible_person_names`), e.g. "Latin American Weekly", "Hey Josh". A label-free misattribution proxy. | cross-check | GI | not measured | not measured |

### Ad-cut numbers (the ad cut's own outcome; gating for any change to the cut)

| # | Exact definition | Gates? | Source | `snapshot-prod-20261016` | After 0030 (clone) |
| --- | --- | --- | --- | --- | --- |
| A1 | **Ad copy left:** hits of the committed sponsor markers (`quality.corpus_scoreboard.AD_MARKERS`, between word boundaries; bare "use code" and "sponsored by" excluded after a full read showed talk) in served ad-free text: hits and episodes, plus episodes with no ad-free text. An indicator. | yes (must not rise) | `.adfree.txt` | **569 hits, 343 episodes** (3 without ad-free text). The earlier 644 / 364 came from an unsaved list and cannot be reproduced | **357 hits, 274 episodes** |
| A2 | **Talk cut with an ad:** characters of a dropped ad-free segment outside the ad map's excised ranges (≥20 after the `Name:` marker), measured from old vs new ad-free segments. Pieces, characters, episodes, plus the unmeasurable segments. | trade rule (operator-accepted size) | ad-free segments + ad maps | — | marginal 188 pieces, 22,580 chars, 112 episodes (+58 unmeasurable segments, all read as ad/promo). Upper bound by set difference: 217 / 24,704 / 123 |
| A3 | **Ad-built output removed, by identity:** insights whose every grounding quote is cut ad text; entities whose name is only in cut text; quotes in cut text. | yes (each listed and read) | GI, KG | — | 54 insights (2 real: accepted), 175 entities (3 real: accepted), 98 quotes |
| A4 | **Promo restored:** restored ad-free text that carries a promo marker (the show's own plugs brought back). | cross-check | `.adfree.txt` | — | 56 pieces, 6,543 chars of 130,071 restored |

**Per language.** S1–S3 and S9–S11 are reported in total and per language. S4/S5 are English-only
by default (`DEFAULT_LANGUAGE = "en"`); a per-language row is to be added.

**Counts and shares, always.** Reprocessing and migrations move the denominator: Insight nodes went
116,649 → 116,595 after 0030.

**History.** S4/S5 have a time series in VictoriaMetrics. S1–S3 and S9–S11 have none until they are
added to the snapshot and the `/metrics` gauges (strategy item 5).

### Gold numbers (labelled truth)

The gold sets are hand-labelled voices on real prod episodes. Each label gives role, name (only if
the episode's own text supports it), the evidence quote and a confidence. A case is usable only
while its labelled run is still the served run, because a reprocessed episode can renumber its
voices. Each gold set is pinned to a snapshot release id, so S7 is reproducible.

| # | Exact definition | Gates? | Source | `snapshot-prod-20261016+0030` (`lost/clone30`) |
| --- | --- | --- | --- | --- |
| S6 | Labelled voices whose published name or role became worse, old code vs new (the gate's severity classes). A run that moves 0 voices is reported as "no effect", never "pass". | yes (= 0) | the naming gate | guard; no baseline |
| S7 | **Insight-weighted correctness.** Join: insight → its first grounded quote (the GI file's SUPPORTED_BY order) → `char_start` → the segment containing it in the transcript the quote cites (ref resolved by path, `/app/output/` = the corpus root) → that segment's **raw** `speaker` id (the pipeline's own `_segment_char_spans` path). Among insights on scored, nameable labelled voices: correct (stored name is the labelled person) / **wrong person** / unnamed, each shown / hidden; correct split by matcher tier (fold-exact / token-subset / fuzzy or title; strict S7 = fold-exact). Insights with no grounded quote, or a quote that cannot be placed, are counted apart; conservation by insight id is asserted. | correct and wrong: yes | the gold-insights measure | dev_v1 correct 2,452 / wrong 380 / unnamed 1,313; val_v1 11,612 / 2,157 / 4,225; val_v2 3,706 / 439 / 1,109 (labels_v1, 700 served cases; re-derived independently by the step-5 reviewer, equal: its row-by-row diff, 30,236 rows, 0 differences, S7 record step 8) |
| S8 | **Undecidable:** insights on voices labelled `confidence: low` or `role: unknown`. Reported as its own number; never relabelled to flatter a rule. | no | same | dev 77, val_v1 930, val_v2 650 (v0.1's 77 / 1,068 / 694 came from the label join) |

**Known limits of the matcher.** The gate's `same_person` accepts token subsets, so a stored bare
first name ("Josh") matches the label "Josh Elman", and "Sam" matches any Sam. Some wrong-person
cases therefore count as correct. Every S7 report says so, until the matcher is tightened for S7.

### What the gold sets can and cannot measure (measured 2026-10-17)

**They can:**

- Cover 700 served episodes (92 dev_v1, 461 val_v1, 147 val_v2) of 2,685, and about 30,000
  insights.
- Bound the hidden insights in those episodes. The v0.1 prototype put 81% of val_v1's hidden
  insights on scorable voices. That figure comes from the inflated join and is to be re-derived.
- Measure misattribution, which no corpus number can. Those cases are already tracked as the
  gate's `wrong_name` class, K1 swaps (#2333), F4a, #2224, #2367 and #2352 Open 1. What is new is
  weighting them by insights.

**They cannot, as used today:**

- **They count voices, not insights.** Fixed by S7.
- **They have a speakerless gap.** 348 / 1,159 / 160 insights (dev / val_v1 / val_v2) have no
  `speaker` and fell out of the v0.1 denominators unreported.
- **They decay.** 51 of 751 labelled cases (dev 9, val_v1 39, val_v2 3) are no longer the served
  run. #2332 keeps reprocessing, so coverage shrinks.
- **val_v1 is no longer held out.** It was read while tuning (the naming known-issue caveats) and
  used to choose between variants. It is now a development-tier set. val_v2 has been scored once
  on K8.
- **Their feeds are not matched to the loss.** The top-loss feeds are Rest Is History, EconTalk,
  Rest Is Politics, Conversations with Tyler, ChinaTalk, The Daily, MLST and a16z. The match is not
  measured.
- **The undecidable bucket is unexamined.** It is not known how much of it is "the text cannot
  tell" and how much is "the labeller gave up".

S1–S3, S1c, S9–S11 and S7–S8 are to be one committed command over a snapshot, built from the
existing modules and kept with this document.

## 4. The procedure

Every step leaves a written artefact, attached to the change's issue. A step without its artefact
is not done.

| Step | What happens | Artefact | Who |
| --- | --- | --- | --- |
| **0. Gates exist** | Precondition for judging any change: the scoreboard command, S7/S8 in the gate, the migration outcome hook, and a valid snapshot (D12). If one is missing, building it is the change. | — | builder, reviewer checks |
| **1. Intake** | Read every open and recent issue, doc, scoreboard and metric on the topic. State what is already known and measured. | Reading list on the issue, one line each. | builder |
| **2. Outcome and baseline** | Name the scoreboard numbers the change targets. Take the baseline on a fresh prod snapshot, with its snapshot id. No valid snapshot: stop and report. | Baseline table with command, output and snapshot id. | builder |
| **3. Diagnosis by loss** | Rank causes by outcome lost, with a committed script over stored decision records (decision traces, LLM verdicts, diagnostics). Read samples of each top cause. | Ranked cause table, script path, read samples. | builder |
| **4. Prediction** | For the chosen cause: **integers on a named snapshot** for each gating number and each of the change's own outcome numbers; the population reached and not reached (counts); trade-rule moves listed by identity; what must not move. "~" is not a prediction. "Within prediction" can only be claimed against integers. When the population moves (D15), the prediction is restated before apply, never explained after. | Dated prediction on the issue, before any code; the `Dated:` stamp is the UTC date-time read from the clock (`date -u +%Y-%m-%dT%H:%MZ`), never later than the commit that adds it. | builder |
| **5. Acceptance** | **Prediction read, 5 minutes** (§4a): a fresh agent checks step 1's list against the tracker and reads sections 1–4; it returns at most 10 lines: rows the prediction lacks (an outcome number without an integer or population, a must-not-move row, a trade-rule move not by identity) and the spot checks it will read at step 8. The builder adds them, never removes them. No acceptance list is written; the acceptance criteria are the prediction plus the standing checks. | The step-5 output in the record, before a branch exists. | reviewer |
| **6. Build** | Scenario test first (real-shaped data, every path from principle 8), then the change. A list migration stores the deciding evidence per entry (D13). | Tests and code. | builder |
| **7. Measure** | On a snapshot clone: the scoreboard and the change's own numbers before and after; a whole-corpus replay; gold gates; counts per path; **a full-clone undo test**. On files: restored N, refused 0, byte-identical to the snapshot, verify reads pending again. On rows: `upgrade undo` from the receipts restores N rows, refuses 0, each restored row equal to its receipt's before-image, and the migration reads pending again; **the per-episode plan** with every counter (and, where cheap, each input file's sha256), for the step-10 diff; **the derived-surface census** (D17); **the full `upgrade verify`** over every migration the clone has applied, not only the change's own `verify` (`corpus_change_gate.py` records it as `verify_all`, and as `verify_regressions` every check that passed on the clone and fails after the change); **per-voice before/after excerpts** for every changed voice up to 10 (the deciding segment with the old and new label, the role, the names of the episode's other voices), so the step-8 read never opens the corpus; **the builder's own verdict**, GO or NO-GO with the one number that decides it, written before any review is launched. | Before/after table, gate output, undo result, plan file, census, excerpts, the builder's verdict. | builder |
| **8. Verdict** | **Verdict read, 5 minutes, hard stop at 10** (§4a). A fresh agent, launched with the inputs as file paths and a time and token budget, reads the gate report against the dated prediction row by row, checks the required items are present, reads the after-state excerpts and the step-5 spot checks, answers the open judgment calls, and returns the §4a block. It runs nothing that walks the corpus. A doubted number follows the recalculation rule. A miss sends the work back to step 3, never a reworded pass. Before landing, `make ci-fast` passes on the committed tree, log attached. | The §4a block: GO, NO-GO or INCOMPLETE; the ci-fast log. | reviewer |
| **9. Operator review** | The operator sees the table first, the mechanics second, and a not-covered list as long as the covered list. | Report (§5). | operator decides |
| **10. Before apply / deploy** | **Prod produces its own per-item plan, read-only. On files: the dry run plus the plan listing. On rows: the migration's plan inside a transaction that is rolled back, run as `migrator`.** It is diffed against the clone's. Every difference is listed with its cause, or the run stops (D15); for a regime migration the outcome hook enforces this at the apply (exit 4 until an accept file lists each difference with its cause and the operator's go). For a deploy: everything it carries (pipeline code plus migrations, in runner order) runs on one fresh snapshot clone, and the gating numbers pass under principle 5. The run steps include every derived surface from the step-7 census. The job and its undo are written for exactly the migrations being run. | Plan diff; deploy table; run steps. | operator decides |
| **11. After apply / deploy** | Re-measure on prod; check the apply's counts against the restated prediction (any other number stops before the derived-surface steps); run the reviewer's spot checks; read prod warnings for the affected window. | Post-run table. | builder, prod |
| **12. Retrospective** | Any miss, surprise or correction becomes a method change (§7). A defect a review could only have found by recomputing becomes a test at step 6 of the next change, never a recomputation at step 8. | Changelog entry. | builder, operator |

### The change gate: the procedure is enforced, not remembered

On 2026-10-18 a change of exactly this kind (0031, the repair of 0029) was built straight from the
task: steps 1, 4 and 5 skipped, the method written the day before. So every step now leaves its
artefact in a **change record**, `docs/wip/changes/<id>.md` ([README](../wip/changes/README.md),
[template](../wip/changes/TEMPLATE.md)), and three checks refuse the change without it:

- **Before code:** a Claude Code hook refuses an edit to content code (`content_code` in
  `config/corpus_change_gate.json`: here, the migrations) until an open record lists the path and
  has steps 1 to 5 done, the prediction dated and in integers. An installed extension that holds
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
verdict. It takes at most 5 minutes. It produces no new numbers.

**What a review is for.** Tests and the gate decide whether the numbers are what the code produces.
They cannot decide these four things, and the review does:

1. whether the numbers are the ones that were promised: the gate report against the dated
   prediction, row by row, and whether each difference has a cause written in the record or a story;
2. whether the change did what the goal says on the served text: what a listener now sees for the
   changed voices, read in the after-state;
3. whether anything the method requires is missing from the record. An item is present or it is
   not; the reviewer does not fill it;
4. the judgment calls the record leaves open, each answered in one line.

**What a review is not.** It is not a second measurement. The gate
(`scripts/measure/corpus_change_gate.py`: clone apply, scoreboard before and after, the full
`upgrade verify`, files changed, per-episode deltas), the outcome hook (prod's plan against the
clone's, after-numbers compared exactly), the landing test (a stale or unbound outcome refused), the
unit and mutation tests, `make ci-fast`, `make test-integration` and the blind readers already
recalculate everything that can be recalculated. A review that repeats any of them proves nothing
they did not prove and costs the operator an hour. A review that re-derives a number and finds it
wrong has found a missing test, not a reason to re-derive next time. Light changes have no review.

**The trade, stated.** A defect that only a re-derivation would catch (0036 round 1: the migration
matched the `{}` literal and not `{"identities": []}`) is caught by a scenario test per path and a
mutation run at step 6, or it reaches prod and is fixed forward (decision 3, 2026-10-27). The review
does not carry that weight any more; the tests do.

**Two reviews per full change, and no others.**

| | Prediction read (step 5) | Verdict (step 8) |
| --- | --- | --- |
| When | after the prediction is dated, before any code | after step 7, after the builder's own GO or NO-GO is in the record |
| Who | a fresh agent; never the builder | a fresh agent; never the builder, never the step-5 agent, never resumed |
| Inputs (file paths, given at launch) | the record, sections 1–4; the tracker and docs for step 1 | the record; `<id>.gate.json`; the frozen list and the verdicts file; the per-voice before/after excerpts from step 7; the step-5 output; the ci-fast log |
| Checks | step 1's list against the tracker (D9); every gating number and each of the change's own numbers has an integer and a population (D4, D11); what must not move is listed; trade-rule moves are by identity; the spot checks it will read at step 8, each able to fail (D16) | (a) prediction vs gate, row by row, each difference with its cause accepted or not; (b) required items present: a deciding segment per verdict (D13), refusals listed, code clean at the sha that ships, undo and second-apply results, the derived-surface census against the gate's `files_changed_by_suffix`, or `rows_changed_by_table` for a migration on rows (D17), the not-covered list, the ci-fast log; (c) the after-state read: every changed voice up to 10, from the excerpts, plus the step-5 spot checks; (d) the open judgment calls |
| Budget | 5 minutes | 5 minutes; a hard stop at 10 returns INCOMPLETE with what was read |
| May run | nothing | nothing that walks the corpus. Opening a named file is reading; a script over `transcripts/` or `metadata/` is measuring |
| Output | at most 10 lines: rows to add to the prediction, the spot checks; or "complete". The builder adds them and never removes them | the block below |

**The acceptance criteria are the prediction** (its integers and populations, with the step-5 rows)
**plus the method's standing checks** (the gate report, `verify_regressions` = 0, the full-clone
undo, the second apply writing nothing, deciding evidence per entry, `make ci-fast` green on the
committed tree). They are not restated per change. A criterion is an integer on a named snapshot or
a yes/no on a named artefact, and it names which artefact answers it: a gate row, a test name, a
hook check, a record section. A criterion that says "the reviewer measures", "with its own code" or
"re-derives" is void.

**Step-8 output, verbatim shape:**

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

**The budget is enforced (v1.0).** For every review dated from 2026-11-04 the change gate
(`quality/change_gate.review_budget_problems`, in the landing check and over every record by
`test_every_record_in_the_repo_keeps_the_review_budget`) refuses a step 8 whose review block
reports no `minutes <n>`, whose review ran past 10 minutes and does not say `VERDICT: INCOMPLETE`,
or that has no `Review budget: minutes <n>, tokens <n>` line stating what the reviewer was launched
with. The minutes are the reviewer's own report: the gate checks the record's form, not the real
cost, which only the harness that ran the review can measure.

**The recalculation rule.** A reviewer who doubts a number names it and the reason under DOUBTED
NUMBER. Then one of two things happens, never a third:

- the doubt would apply to any change: the builder writes the test (a gate row, a unit test, a hook
  check) and the gate runs again, as the method already requires;
- the doubt is particular to this change: one named number, re-measured once by the builder, with
  the command and its cost stated first and the operator's go.

Never: the reviewer re-measures; "every number"; a re-measure without the operator's go.

**Never, in a review.** Each of these happened at 0037's step 8 on 2026-10-27:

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

## 5. Report template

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

## 6. Roles

- **Operator (Marko):** sets goals, approves predictions that trade one number against another,
  and decides deploys.
- **Builder (executing agent):** steps 1–4, 6, 7, 11, 12. Never writes or weakens the acceptance
  criteria.
- **Reviewers:** two fresh agents per full change, one at step 5 and one at step 8, never the builder,
  never resumed (operator decision, 2026-10-17: "the key thing"). Each is launched with its inputs as
  file paths, a 5-minute budget and a token budget, and is bound by §4a: it reads, it runs nothing
  that walks the corpus, it produces no numbers, it returns INCOMPLETE on overrun, and it names a
  doubted number instead of re-measuring it. Earlier reviews are inputs, not evidence.
- **Deployment side:** refuses any handover without the outcome table, the plan diff and the commands.
  The deployment loads its instructions from the operator's deployment tooling (outside this
  repository), so the rule lives there. Until it is merged there, it is a reminder, not a gate.

## 7. Changing the method

The method is versioned. Every miss or correction gets an entry: what happened, which defect or
principle it touches, and what changes in the method. A change that only adds a reminder is not
accepted. It must change a check, a gate or a step.

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-17 | First draft, from the m0031 failure and the first Fable 5 review. |
| 0.2 | 2026-10-17 | Second review. v0.1's own defects: S7 baselines from a double-counting join (D6, D10); "wrong-person attribution is in no issue" (D9, recurred); the 193-episode pattern presented as K8 (D8, recurred); S4/S5 shown as able to gate, though both improved under the defective 0031; "nothing gets worse" forbade correct fixes (trade rule added); snapshot gap D12 added; a gate column per defect; reviewer re-derives the numbers; step 0 added; S1 redefined with a consistency count; S9–S11 added. |
| 0.3 | 2026-10-17 | First two practice runs (0030/0031 evaluation, 0030 go). Changes:<br>- S1n added and made gating, because S1c was blind to 0031's failure;<br>- the trade rule now covers S1, since wrong-name removals land in `unknown`;<br>- S12 quote integrity, S10a/S10b, and ad-cut rows A1–A4 added;<br>- the scoreboard is a floor: a change names its own outcome numbers;<br>- D13–D17 added (read verdicts, per-file joins, prod plan diff, falsifiable spot checks, derived-surface census);<br>- integer predictions, restated when the population moves;<br>- a full-clone undo test and a per-episode plan in step 7;<br>- the reviewer uses its own code;<br>- the prod rule's location named. |
| 0.4 | 2026-10-17 | Third practice run: the scoreboard instrument, reviewed by a fresh advisor (FIT WITH CHANGES, all applied). Changes:<br>- S3 corrected 7,710 → 8,236: the earlier value used the join its own row forbids, and the prediction copied it;<br>- A1 re-baselined under the committed, word-bounded list (the earlier list was never saved);<br>- every §3 value must come from a stored script, and is provisional unless the committed command produced it;<br>- at step 8 the reviewer mutates the definitions against their tests (the mutation run found four unguarded paths, now tested);<br>- reading every hit of a marker, not a sample, decides its precision. |
| 0.5 | 2026-10-18 | The change gate. 0031 (the 0029 repair) was built with steps 1, 4 and 5 skipped although the method existed, so the procedure is now enforced by a hook, the pre-commit hook and a CI test over change records, and full or light is measured, not declared (§4, the change gate). |
| 0.6 | 2026-10-19 | First changes built under the method: 0031 to B.6, S7/S8, the outcome hook. Changes:<br>- the outcome hook is built (D5): a regime migration applies on prod only as measured on its clone, its outcome bound to code and verdict, prod's plan diffed against the clone's at the apply (step 10), each episode's after-numbers compared exactly;<br>- the CI landing test refuses a stale outcome (code changed after it was measured) and an outcome not bound by sha to the record's step 8;<br>- a commit that only rebuilds an outcome or edits a change record runs the Python CI (it ran none, so 5a6068338 published no images and its landing test never ran);<br>- step 8 requires `make ci-fast` green on the committed tree: two defects passed both reviewers' own test runs and were caught only by repo-wide rules (a plain `rglob`, missing docstrings);<br>- S7/S8 measured on the gold sets with a committed instrument (the gold-insights measure), pinned to the corpus state it ran on;<br>- the operator's ranking rule: a wrong name is worse than a hidden insight. |
| 0.7 | 2026-10-19 | After 0031's apply, the landing test refused it as stale on every edit inside its 667-module import closure, including other sessions' server fixes. A landed record (`status: landed`, set by hand at step 12 after the apply; steps 10 and 11 filled) is no longer compared with today's code on main; at any later apply the outcome hook refuses unmeasured code, or with an empty plan refuses any write (operator: "A"; record `stale_check_landed_migrations`). |
| 0.8 | 2026-10-27 | A review reads, it does not recalculate, and takes at most 5 minutes (operator, after a step-8 "review" for 0037 re-ran the full `upgrade verify` twice and every scoreboard on its own clone for over an hour). Recomputing is the tests' job; a suspicious number is named and only it is re-measured, with the operator's go. |
| 0.9 | 2026-10-27 | §4a defines the review (operator, after the 0037 step-8 "review" re-ran the full upgrade verify twice and every scoreboard on its own 9 GB clone for over an hour, with no budget). Written by a fresh advisor (Fable 5) at the operator's request. Two reads per change, 5 minutes each, no numbers produced; the acceptance list is gone (0034 had five, each restating the prediction; 0037's ordered the reviewer to re-derive everything): the acceptance criteria are the prediction plus the standing checks; the builder's own verdict precedes any review; a recompute-found defect becomes a test (0036 round 1), the tests carry that weight. |
| 1.0 | 2026-11-04 | §4a's budget is enforced, not only stated (operator, on the builder's recommendation): the first read under v0.9 used 128,701 tokens against a 40k budget, and nothing checked it. The change gate refuses a step 8 dated from 2026-11-04 whose review reports no `minutes`, ran past 10 minutes without `VERDICT: INCOMPLETE`, or does not state its launch budget (`Review budget: minutes <n>, tokens <n>`). Reviews before that date stand as read. The minutes and tokens are self-reported, so this enforces the record's form, not the real cost. |
| 1.1 | 2026-11-29 | Rows after the cut-over (operator approved 2026-11-29). |
| 1.2 | 2026-12-09 | After the cut-over, every public `src` change turned the landing test red: 0055's and 0063's outcomes went stale over their 565-module import closure, and their records were still `open`. A landed record's step 10 now states the apply in lines the gate reads: `Applied on prod:`, `Operator go:`, `Outcome sha256:` (must be the shipped outcome's) and `Module sha256:` (the migration's own file, which must still hash to it; `Accept sha256:` when the run used one). The import closure may change after the apply; the migration's own file may not, as a changed migration is a new change (operator: "Applied record ends check", 2026-12-09). |
| 1.3 | 2026-12-10 | A record can be closed without landing. `status: withdrawn` is a change that will never run: the gate treats it as closed, so it no longer guards its `touches` against another record, and the landing check refuses a registered migration whose record is withdrawn. Until then only `landed` released a record, so 0057 (never applied on prod, and out of the cut-over by the operator's 2026-12-02 "we will NOT redo the chain gates for 0057-0062 and 0064 under any situation") kept refusing every edit to `diarization/roster.py`, which batch 3's naming fixes (Common #162, #163) need. A withdrawn record states the decision that withdrew it, with its date, and the evidence it never ran (operator's go, 2026-12-10, relayed by database and confirmed by the operator in the public session). |
| 1.4 | 2026-12-14 | Stamps and shell writes are checked, not trusted (database's ruling in batch 3's review round). Batch 3's records carried `Dated:` stamps written from no clock, hours after the commit that added them, and a future stamp passes the revision rule whatever came first. The commit hook now refuses an added `Dated:` stamp without a zone or later than now, and `--range` checks each commit's added stamps against its author time (`make gates-changed` runs it when a record changed). The PreToolUse hook missed a guarded file named through a shell variable (`black "$P/src/..."`), after `cd` into another checkout, or not ending in `.py`. It now substitutes the variables a command sets, follows its `cd`, matches any file under `src/`, and refuses a write through a variable the command does not set in front of a guarded path. A script that writes a file itself is still caught only at the commit, so content code is changed with Edit only. |

## Operator decisions (2026-10-26 / 27)

From the 0034 / 0035 / 0036 release (records in `docs/wip/changes/`):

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
