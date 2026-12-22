# Corpus change scoreboard

Every number the corpus change method measures: its exact definition, whether it gates a change, its
source, and its last measured value on prod data. Use it to find a number a change record cites or to
see what the gold sets can and cannot measure. Why the scoreboard exists is in
[section 3 of the method](CORPUS_CHANGE_METHOD.md#3-the-scoreboard); how a change uses it is in
[Ship a change to what the corpus serves](CORPUS_CHANGE_HOWTO.md).

**The goal it serves.** A listener sees each insight, under the person who actually said it. Two
things go wrong, and they need different instruments:

- **Hidden:** a real person's insight is not shown, because we did not name their voice. The
  corpus can count this on its own.
- **Misattributed:** an insight is shown under the wrong person. A wrong name looks exactly like a
  right one, so only labelled truth can measure it (the gold sets), plus one label-free proxy (S11).

## Which numbers gate

- S1n, S1c, S7-wrong, S6 and S12 gate.
- S1, S2 and S3 gate under the trade rule ([principle 5](CORPUS_CHANGE_METHOD.md#2-principles)).
- The rest are cross-checks: they are reported and investigated, but cannot pass or fail a change
  on their own.

**These rows are a floor, not the list.** A change also names its **own** outcome numbers, each
with its definition, population and script. The ad cut, for example, gates on rows A1–A4 below. A
naming-only scoreboard cannot judge a change whose purpose is not naming (both reviews of 0030
found this).

Every row has one definition, one source, and one command. Every measured value carries its
snapshot id or timestamp.

**The committed command** is the corpus scoreboard; its definitions ship with the extension that provides it. It covers S1, S1n, S1c, S2, S3, S10a, S10b, S12 and
A1, and writes out every population gap, zeros included. S9 and S11 are not in it. S6, S7 and S8 come from the gold-insights measure (method changelog 0.6). A value on this page that it did not
produce is marked provisional. No number enters this page without its script stored.

## Corpus numbers (whole served corpus, prod data)

| # | Exact definition | Gates? | Source | Snapshot 2026-10-16 | Prod live 2026-10-17 ~16:09 |
| --- | --- | --- | --- | --- | --- |
| S1 | Insight nodes with `surfaceable is False` **and** `speaker_voice_type == "unknown"`, over all Insight nodes; served episodes, all languages. "Hidden by our naming failure." | yes | GI files | 16,212 / 116,649 (13.9%) | not measured: no valid snapshot of 2026-10-17 (the backup failed) |
| S1n | **Named but hidden, must not rise:** Insight nodes whose `speaker` is a real name (not `SPEAKER_NN`, not empty), yet `surfaceable is False` with type `unknown` or `unidentified`. This is exactly how 0031 failed, and S1c cannot see it: the type still says unknown. | yes | GI files | 1,786 (before any 0031). After 0030+0031 on the clone: 2,871 (+1,085 = 0031's named voices) | not measured |
| S1c | Consistency count, must be 0: Insight nodes whose type says person (or no type) but `surfaceable is False`, plus nodes typed `unknown` whose `surfaceable` is not False. | yes (= 0) | GI files | 0 (also 0 after 0030, and after 0030+0031: blind to 0031's failure, hence S1n) | not measured |
| S2 | Insight nodes with `surfaceable is False`, over all Insight nodes, split by `speaker_voice_type`. | trade rule | GI files | 28,251 (24.2%): unknown 16,212, unidentified 11,959, commercial 80 | not measured |
| S3 | Of S2's `unidentified`: insights on a voice holding ≥30% of the episode's talk time (diagnostics `talk_time_s`; the denominator includes ad voices' talk). The diagnostics file is found by the transcript's file name under `transcripts/`, not by the stored absolute `/app/...` path (v0.1 used the stored path and wrongly reported 6,542 and "1,694 with no diagnostics"). **The voice must be found by the raw-voice join (S7's), not by the insight's `speaker`:** after a rename, `speaker` is a name and the lookup fails (0031's apparent −581 was this artefact). | trade rule | GI + `*.speakers.diagnostics.json` | **8,236** (committed command; on the 0030 and 0030+0031 clones too). The 7,710 written here before came from the insight-`speaker` join this row forbids; the difference is 526 named guests still typed `unidentified`, read 12 of 12 correct by the reviewer | not measured |
| S4 | Quote nodes whose `speaker_id` starts with `person:`, over all Quote nodes; English episodes only. | **no**: it improved under the defective 0031 (+2,051 named quotes on the clone) | `/metrics` `podcast_corpus_named_quotes` / `podcast_corpus_quotes` | 165,739 / 224,960 (73.7%) | 169,350 / 226,459 (74.8%) |
| S5 | English served episodes with GI where no segment carries a non-`SPEAKER_NN` label. | **no**: improved under the defective 0031 (−12 on the clone); **not reproducible from the backup** (D12) | same; `/metrics` `podcast_corpus_episodes_no_named_voice` | prod's record: 267. From the snapshot: 379 (122 without segments) | 199 |
| S9 | Unattributed talk share: the corpus mean of `unattributed_talk_share` and `unattributed_defect_share` from every speaker-diagnostics file (#1897). It is independent of how many insights the model happened to emit. | cross-check | diagnostics | not measured | not measured |
| S10a | Episodes with zero visible insights on the attributed surfaces: insights exist but `insights_from_gi(gi)` with the default arguments returns none. | cross-check | GI + `server/app_gi_view.py` | 189 (190 after 0030: one guest, whose one visible insight was a sponsor read) | not measured |
| S10b | Episodes whose own insights panel is empty: `insights_from_gi(gi, unattributed_fallback=True)` returns none (#2198's definition). | cross-check | same | 2 (2 after 0030) | not measured |
| S12 | **Quote integrity:** Quote nodes whose `char_start:char_end` does not slice to their own text in the file their `transcript_ref` names, corpus-wide. What "Play from" and clips land on. | yes (must not rise) | GI + transcripts | 167 (24 after 0030: 143 off → ok, 0 ok → off). Also 244 quotes whose `transcript_ref` names a missing file. | not measured |
| S11 | Non-person names on shown insights: shown Insight nodes whose `speaker` fails the pipeline's person-name test (`is_person_name` / `plausible_person_names`), for example a show title or a greeting such as "Hey <name>". A label-free misattribution proxy. | cross-check | GI | not measured | not measured |

## Ad-cut numbers (the ad cut's own outcome; gating for any change to the cut)

| # | Exact definition | Gates? | Source | Snapshot 2026-10-16 | After 0030 (clone) |
| --- | --- | --- | --- | --- | --- |
| A1 | **Ad copy left:** hits of the committed sponsor markers (a list defined in the scoreboard extension, not in a public module; the extension seam is `CorpusScoreboard` in `src/podcast_scraper/extensions.py`; matched between word boundaries; bare "use code" and "sponsored by" excluded after a full read showed talk) in served ad-free text: hits and episodes, plus episodes with no ad-free text. An indicator. | yes (must not rise) | `.adfree.txt` | **569 hits, 343 episodes** (3 without ad-free text). The earlier 644 / 364 came from an unsaved list and cannot be reproduced | **357 hits, 274 episodes** |
| A2 | **Talk cut with an ad:** characters of a dropped ad-free segment outside the ad map's excised ranges (≥20 after the `Name:` marker), measured from old vs new ad-free segments. Pieces, characters, episodes, plus the unmeasurable segments. | trade rule (operator-accepted size) | ad-free segments + ad maps | — | marginal 188 pieces, 22,580 chars, 112 episodes (+58 unmeasurable segments, all read as ad/promo). Upper bound by set difference: 217 / 24,704 / 123 |
| A3 | **Ad-built output removed, by identity:** insights whose every grounding quote is cut ad text; entities whose name is only in cut text; quotes in cut text. | yes (each listed and read) | GI, KG | — | 54 insights (2 real: accepted), 175 entities (3 real: accepted), 98 quotes |
| A4 | **Promo restored:** restored ad-free text that carries a promo marker (the show's own plugs brought back). | cross-check | `.adfree.txt` | — | 56 pieces, 6,543 chars of 130,071 restored |

**Per language.** S1–S3 and S9–S11 are reported in total and per language. S4/S5 are English-only
by default (`DEFAULT_LANGUAGE = "en"`); there is no per-language row for them as of 2026-10-17.

**Counts and shares, always.** Reprocessing and migrations move the denominator: Insight nodes went
116,649 → 116,595 after 0030.

**History.** S4/S5 have a time series in VictoriaMetrics. S1–S3 and S9–S11 have none as of 2026-10-17: they are
not yet in the snapshot or the `/metrics` gauges.

## Gold numbers (labelled truth)

The gold sets are hand-labelled voices on real prod episodes. Each label gives role, name (only if
the episode's own text supports it), the evidence quote and a confidence. A case is usable only
while its labelled run is still the served run, because a reprocessed episode can renumber its
voices. Each gold set is pinned to a snapshot release id, so S7 is reproducible.

| # | Exact definition | Gates? | Source | Snapshot 2026-10-16 with migration 0030 applied on a clone |
| --- | --- | --- | --- | --- |
| S6 | Labelled voices whose published name or role became worse, old code vs new (the gate's severity classes). A run that moves 0 voices is reported as "no effect", never "pass". | yes (= 0) | the naming gate | guard; no baseline |
| S7 | **Insight-weighted correctness.** Join: insight → its first grounded quote (the GI file's SUPPORTED_BY order) → `char_start` → the segment containing it in the transcript the quote cites (ref resolved by path, `/app/output/` = the corpus root) → that segment's **raw** `speaker` id (the pipeline's own `_segment_char_spans` path). Among insights on scored, nameable labelled voices: correct (stored name is the labelled person) / **wrong person** / unnamed, each shown / hidden; correct split by matcher tier (fold-exact / token-subset / fuzzy or title; strict S7 = fold-exact). Insights with no grounded quote, or a quote that cannot be placed, are counted apart; conservation by insight id is asserted. | correct and wrong: yes | the gold-insights measure | dev_v1 correct 2,452 / wrong 380 / unnamed 1,313; val_v1 11,612 / 2,157 / 4,225; val_v2 3,706 / 439 / 1,109 (labels_v1, 700 served cases; re-derived independently by the step-5 reviewer, equal: its row-by-row diff, 30,236 rows, 0 differences, S7 record step 8) |
| S8 | **Undecidable:** insights on voices labelled `confidence: low` or `role: unknown`. Reported as its own number; never relabelled to flatter a rule. | no | same | dev 77, val_v1 930, val_v2 650 (v0.1's 77 / 1,068 / 694 came from the label join) |

**Known limits of the matcher.** The gate's `same_person` accepts token subsets, so a stored bare
first name ("Josh") matches the label "Josh Smith", and "Sam" matches any Sam. Some wrong-person
cases therefore count as correct. Every S7 report says so, until the matcher is tightened for S7.

## What the gold sets can and cannot measure

**They can** (measured 2026-10-17):

- Cover 700 served episodes (92 dev_v1, 461 val_v1, 147 val_v2) of 2,685, and about 30,000
  insights.
- Bound the hidden insights in those episodes. The v0.1 prototype put 81% of val_v1's hidden
  insights on scorable voices. That figure comes from the inflated join and has not been re-derived as of 2026-10-17.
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
- **Their feeds are not matched to the loss.** The feeds that lose the most insights to the naming
  defect (measured 2026-10-17) are not the same set as the gold sets' feeds. The overlap is not
  measured.
- **The undecidable bucket is unexamined.** It is not known how much of it is "the text cannot
  tell" and how much is "the labeller gave up".

## Related

- [Corpus change method](CORPUS_CHANGE_METHOD.md): why the scoreboard exists, the defects it guards against, the principles.
- [Ship a change to what the corpus serves](CORPUS_CHANGE_HOWTO.md): the procedure and the report template that use these numbers.
