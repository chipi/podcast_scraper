# Onboard a new language

This guide is for the person who adds a non-English language to the pipeline. You enable the language,
measure speech recognition ([ASR](GLOSSARY.md#asr)), speaker naming and translation on a small reference
set, and change shared English code only after a replay shows what moves. At the end the language is enabled
with evidence for each stage, and every change to shared code has a read replay.

The design behind the steps is in [Multilingual ingest: arc notes](../architecture/MULTILINGUAL_ARC.md)
and [PRD-047](../prd/PRD-047-multilingual-ingest.md). The reasons for each gate and the measurement
findings are in [How language onboarding is measured](LANGUAGE_ONBOARDING_MEASUREMENT.md). Most onboarding
defects are measurement traps, not language bugs: a result read from one sample, a scorer that breaks
accented letters, a replay that changes nothing because nothing can trigger it. The steps below are ordered
to avoid those traps.

## What runs where

This repository without an extension does not translate a transcript, name speakers or cut ads. The
translation stage needs an installed [extension](GLOSSARY.md#extension) that supplies the `screenplay` and
`speaker_turns` stage hooks (see [ADR-176](../adr/ADR-176-extension-seams-for-the-split.md) and
[ADR-168](../adr/ADR-168-installed-extensions.md)). Without those hooks the stage records the episode as
`skipped` with the reason `not_a_diarized_screenplay`, and only the title and description are translated.
Steps 5 to 8 therefore assume the extension is installed. Steps 1 to 4 and the ASR checks in step 5 run in
this repository without an extension.

This repository does not ship the measuring tools (reference-set builders, the [WER](GLOSSARY.md#wer)
scorer, the naming scorer, the translation judge). Each step says what the tool must compute, so you can
use your own.

## Prerequisites

- A GPU host or service for ASR and translation. Keep runs to one or two episodes until a result needs
  more.
- A translator endpoint: `translate_api_base` and `translate_model` set
  (`translation/factory.py: is_translation_configured`). Without them an enabled language is recorded as
  `translator_not_configured`.
- For each candidate show, a human transcript. Machine transcripts measure your ASR against someone
  else's ASR.

## Quick reference

| Step | What you do | Gate |
| --- | --- | --- |
| 1 | Enable the language and set each feed's language | `make corpus-language-audit` resolves at least one episode from `rss` |
| 2 | Pick reference shows | 2 episodes per show, human transcripts, at least one show with speaker labels |
| 3 | Probe the language's naming vocabulary on real feeds | every changed verdict read before a row is wired |
| 4 | Run the pipeline as production does | every feed exits 0 |
| 5 | Measure ASR | gate A clean, gate B within the bar |
| 6 | Measure naming | `wrong` is 0 in every repeated run |
| 7 | Measure translation | `units_failed` is 0; units judged; low units read |
| 8 | Replay any change to shared English code | the no-op replay changes 0; every changed case read |

The artifact and field each step records its decision in are listed in
[Reference: where each decision is recorded](#reference-where-each-decision-is-recorded).

## Work in tiers, gated per language

Do ASR first, then translation, then naming, then production. Each layer reads the one below it:
translation translates the ASR text, and naming reads the source transcript's self-introductions. Working
them at once makes a moved number ambiguous. Give each tier its own gate per language, because one
language can pass while another is stuck. Set each gate against what the English pipeline reaches on the
same measure, not against perfection.

A tier does not close until the per-language lists it uses are checked for the new language. A
hand-written list cannot be shown optimal. You can show it covered, sourced and measured
([why](LANGUAGE_ONBOARDING_MEASUREMENT.md#why-the-per-language-lists-are-checked)):

1. Covered: the language has entries, or the list says it has none on purpose.
2. Sourced: each entry was seen on real data, or kept by a probe whose changed cases were all read.
   Never translate an entry from the English row.
3. Measured: adding or removing entries is scored against the references like any other switch.

| Tier | Lists to check |
| --- | --- |
| ASR | `transcription/invented_lines.py` (`INVENTED_LINES`), `transcription/gap_recovery.py` (`_FILLERS`), `transcription/punctuation.py` (`WINDOW_PROMPTS`), the extension's ad-signature stopwords, and the scorer's spoken-form and bracketed-note rules |
| Naming | the extension's per-language naming vocabulary (host cues, role words, introduction cues) |
| After production | the GI filters and `search/query_language.py` (they shape insights and search, not the transcript) |

Apply the three checks to each ASR list like this:

| List | What to check | How to decide |
| --- | --- | --- |
| `INVENTED_LINES` | an entry for each subtitle credit or sign-off Whisper invents in this language | count hits across your reference episodes; add only lines seen on your runs or standard subtitle credits |
| `_FILLERS` | hesitations only (for example "uh" forms) | leave discourse words out on purpose: they are words, and adding them to the silent-gap floor changed nothing when measured |
| `WINDOW_PROMPTS` | a neutral, punctuated sentence in the language | a language with no prompt gets no punctuation retry and no window repair (`window_prompt` returns `None`), so add the prompt before you read punctuation results |
| ad-signature words | function words unique to the language | the rule is that a word listed for one language must not be listed for another |
| spoken forms (scorer) | contractions and variant spellings that Whisper and the publisher write differently | add an entry only after you saw it as a substitution in the references; remove entries never seen |
| bracketed notes (scorer) | notes the publisher adds that are not speech | drop them from the reference before scoring |

## 1. Enable the language and set each feed's language

1. Set `enabled: true` for the language in `config/languages.yaml`, and copy the same change to
   `src/podcast_scraper/data/languages.yaml`. The two files are the same document, and
   `tests/unit/podcast_scraper/test_packaged_data_files_present.py` fails when they differ.
   Expected result: the test passes.
2. If a feed's own `<language>` tag is wrong, set `language:` on that feed's entry in the feeds spec. The
   override has the highest precedence (`rss/feeds_spec.py`, field `language_override`), so an English show
   tagged with another language stops being skipped on every run.
3. For a non-English feed whose publisher transcript you do not want to trust, set
   `use_publisher_transcripts: false` on its feed entry. Publisher transcripts are scored with the same
   WER scorer before you decide which to keep (step 5).
4. Run `make corpus-language-audit CORPUS_DIR=<corpus parent path>`. The report names each item's language
   and where the answer came from. The command exits non-zero when no episode resolved from `rss`,
   because then the audit measured the run configuration and not the corpus.

`enabled` gates ingest and nothing else. Setting it to `false` stops new episodes and leaves existing ones
served. To remove a language's episodes from search, run
`make withdraw-language CORPUS_DIR=<corpus> LANGUAGE=<code>` (a dry run) and add `APPLY=1` to apply it.
A reindex undoes the withdrawal.

## 2. Pick reference shows

- **Human transcripts only.** Keep a machine transcript as a comparison, not as the reference.
- **At least one show whose transcript labels speakers.** Without labels you cannot score naming. A show
  whose transcript is one unlabelled script can only be scored for ASR.
- **Two episodes per show.** One episode turns one recording into a show-level conclusion. Use three when
  you set a gate (step 5).
- **Check what the transcript is.** A broadcast script can contain lines that were written but never
  spoken in the podcast audio, such as a reporter's sign-off. They appear as long deletions that no ASR
  change can recover. Check a long deletion against the diarization before you call it lost speech.
- **Mix genres.** Narrative journalism with tape, read news and studio interviews behave differently.
  Interview-style human references are often only available in auto-generated form.

## 3. Learn the language's vocabulary on real feeds first

The extension keeps per-language rows for naming (host cues, role words, introduction cues). A row
translated from English regresses real names; measure it before you wire it.

1. Fetch real feeds for the language, for example the top chart feeds of a market where it is spoken
   (about 100 per language), and cache them locally.
2. Probe the change before you wire it. Print every verdict that changes when the language is added, and
   read every changed case.
3. Read English plus the feed's row. Feeds in one language often carry English metadata, so a row that
   reads only its own language loses names. A list that refuses a name may only widen.
4. A language with no row reads nothing. It never falls back to English silently, and `None` means
   English.
5. Every reader must receive the language. This repository guards the transcription language with
   `scripts/check/lint_language_readers.py` and
   `tests/unit/podcast_scraper/test_language_threading.py`. The extension's name readers need the same
   kind of source-scan test; add a new reader to it. Before you write "none left", re-run a sweep that
   finds every lookup of a per-language table inside a function that has the language in scope.
6. English behaviour is pinned by tests. A change that touches it needs step 8.

## 4. Run the pipeline as production does

Use your batch driver with these properties:

- Run an export of a named commit, never the working tree, so a feed started after an edit cannot run
  different code. Record the commit in the run's `run.json`.
- Serve the publisher's own feed with metadata intact (guids, enclosures and transcript links rewritten).
  A synthetic feed scores naming against less evidence than production has.
- Use these variants: `full` (the production chain), `asr_bare` (no gap recovery, no punctuation repair,
  no translation), `relabel` (naming only, on a copy of an earlier run), `translate` (translation memory
  kept) and `translate_fresh` (memory discarded). Add a serial variant of `translate_fresh` (one unit at
  a time) so you can compare concurrency.
- A `translate*` variant re-translates every episode of the copied feed. Narrowing the episode list does
  not narrow a copy.
- Before you spend a GPU run on a phenomenon, check which episode carries it. Running a test on the wrong
  episode wastes the run.

The pipeline stages that re-run parts of an episode are `pipeline_stage` values
(`cli.py`, `--pipeline-stage`): `relabel_only` re-resolves names, `rediarize_only` re-diarizes,
`rederive_only` re-runs the LLM stages, `translate_only` re-translates from the on-disk source transcript
(naming re-runs on the source first), and `repunctuate_only` repairs unpunctuated windows. Add
`--fresh-translation` to `translate_only` to discard the translation memory after a model change. The
memory is deliberately not keyed by model, so without the flag a re-translation reuses every cached unit.

Expected result: every feed exits 0.

## 5. Measure ASR

The ASR repair steps (invented lines, stretched words, silent gaps, digital silence, punctuation) run in
`transcription/` and record their outcome in `<ep>.asr.json`. What each one does is in
[What the ASR repair steps do](LANGUAGE_ONBOARDING_MEASUREMENT.md#what-the-asr-repair-steps-do).
A failed transcription must not count as `ok`: after a run with a failing episode, check that the run
summary and the episode ledger report it as failed.

### Score the episodes

Score each episode with a WER scorer that uses a Unicode-aware normalisation. An ASCII normalisation
breaks every accented word. Read these:

- **Adjusted WER.** Split numbers, spoken contractions, long insertions and long deletions out of the
  figure. Raw WER on shows with ads is inflated by words the reference does not contain.
- **Spoken contractions.** Whisper writes what was said and the publisher writes the standard form
  ("gonna" and "going to" in English). Both are correct. A substitution whose two sides match after a
  contraction table is removed from the adjusted figure. Add the new language's contractions to that
  table before you read gate B.
- **Bracketed notes.** Publisher notes such as "[music]", "[laughs]", "(laughter)" or an inline speaker
  change are not speech. Drop them from the reference before scoring.
- **Each step's effect.** Compare `asr_bare` against `full` per episode to see gap recovery, punctuation
  repair and stretched-word recovery separately. Whisper's sampling fallback makes two decodes differ
  slightly, so a small delta is noise.
- **Every long deletion.** It is lost speech, an edited transcript, or a script line that is not in the
  audio. A deletion can also be text the publisher kept and the audio cut: check the timeline for
  segments that run on without a gap before you call it lost.

### Tag the main voices

Score the whole episode and, separately, its main voices, and set the gate on the main voices
([why](LANGUAGE_ONBOARDING_MEASUREMENT.md#why-asr-is-scored-on-main-voices)). Once per reference episode,
tag each speaker label of the reference `main`, `tape` or `unsure` by reading the reference.

- A main voice is a presenter, narrator, reader or guest in conversation with the host.
- Voices cut into the narration (interview tape, field recordings, voice messages, archive clips, songs)
  are `tape`.
- A tag file can list label prefixes that cover a family of labels.
- Turns tagged `unsure` count on neither side of the score.
- A reference with no speaker labels is `unseparated`: its main-voice figure is the whole episode, and the
  report says so.
- A label the tags do not cover is reported, never counted silently.

### Gate A: nothing left that is ours to fix

Check each episode, independent of English.

| Check | Pass |
| --- | --- |
| language heard equals language asked | 100% |
| long deletions (5 or more reference words in a row) | each read and explained: not spoken (dates, sign-offs, stage directions), music, a foreign-language original under a voice-over, or field tape |
| untranscribed diarized speech after recovery | 0, or each explained |
| stretched words still over speech | 0, or each read |
| each recovery step (gap, stretched word, punctuation) | no episode's main voices worse on adjusted WER (`asr_bare` against `full`). Recovering real speech inside tape the publisher did not transcribe raises the whole-episode figure and is not a fault |
| invented lines left in the text | 0 |

Read each remaining item; do not count them. How to read one is in
[Reading a residue](LANGUAGE_ONBOARDING_MEASUREMENT.md#reading-a-residue).

### Gate B: good enough against English

Set the bar per language and per kind of show:

```text
gate = English main-voice WER on the same kind of show x the language's ratio
```

The ratio is the language's Whisper [FLEURS](GLOSSARY.md#fleurs) WER over English's, floored at 1.0. The
rates are the `wer` field in `config/languages.yaml` (English 4.2; Spanish 3.0, Italian 4.0, Portuguese
4.3, German 4.5, French 8.3). FLEURS is read speech, so use only the ratio, never the absolute rate. The
reasons are in
[Why gate B is a ratio to English](LANGUAGE_ONBOARDING_MEASUREMENT.md#why-gate-b-is-a-ratio-to-english).

1. Measure English on each kind of show you gate the language on: studio interview, read news, narrative
   journalism with tape.
2. Record each show's nature: words per minute of speech, diarized speech over duration, the number of
   voices and the main voices' share.
3. Compute each show's median main-voice adjusted WER over its three episodes. The show passes when that
   median is at most `(English median + English range) x ratio` for its kind of show. The range is the
   spread between English's three episodes of that kind.
4. Read a margin against the noise. A margin inside the rounding of the stored WER (4 decimals) means the
   show is on its bar, not over or under it. A margin smaller than the spread of three episodes is inside
   the noise.
5. For a language that fails gate B only on plain misheard words (gate A clean), run one model comparison.
   If that does not close the gap, record the gap and move the language on to translation.

Evidence needed per language: at least 2 shows with 3 episodes each, one of them interview or news, each
with a human reference and its tags. If episodes ran on different builds, say so next to the result, and
re-run them on one build before you read a close margin.

## 6. Measure naming

1. Run `relabel` at the fix commit against the run it copied. Score it with a scorer that reports, as
   fractions of the reference's speaking time, `correct`, `misspelled`, `wrong` and `unnamed`.
2. Repeat every relabel at least 5 times. A single run is not a result
   ([why](LANGUAGE_ONBOARDING_MEASUREMENT.md#why-naming-is-repeated)).
3. Expected result: `wrong` is 0 in every run. A wrong name is worse than an unnamed voice.
4. For a non-zero `wrong`, read `<ep>.speakers.diagnostics.json`: `decision_trace.inputs.llm_resolution`
   holds the raw answer and every verdict, and `decision_trace.voices.<SPEAKER>` shows which rung named
   the voice.
5. Before you add a naming rule, count its cases on a copy of your corpus and read them. The same
   diagnostics exist on production episodes. Drop a rule that fires on only a few episodes, whether those
   cases were wrong or right.

## 7. Measure translation

1. **Outcome.** Every unit is translated (`units_failed: 0` in `<ep>.translation.json`), and a refusal is
   retried (`attempts`). The English render is swapped into `<base>.txt` only when every unit succeeded
   (`translation/artifacts.py: translation_swap_happened`).
2. **Texts beyond the transcript.** For every non-English episode the stage also translates the title and
   description (`title_en`, `description_en`), and once per feed the show's name, description and category
   into `feeds/<feed>/show.translation.json`. Check that each text's outcome in the log line and in
   `stages.translation.metrics.metadata_texts` is not `failed` (the other values are `translated`,
   `reused`, `no_source` and `lost_link`).
3. **Quality.** Run an LLM judge from a different model family than the translator, per unit:
   adequacy 1 to 5 (meaning kept), fluency 1 to 5 and typed errors, with means weighted by source words.
   Budget about 45 to 50 thousand tokens per episode. Before you read a mean:
   - Check for unparsed and cut replies. Size the judge's output limit with room for its reasoning.
   - Read the low units (adequacy 3 or below), not only the mean. The errors' types say whether the fix
     is the model, the prompt or how turns were cut into units.
   - Treat the judge as noisy: compare settings over repeated judgements or the same windows.
   - Remember that the judge reads the ASR text as the source: it measures translation, not hearing.

   The reasons and figures are in
   [The judge needs its own checks](LANGUAGE_ONBOARDING_MEASUREMENT.md#the-judge-needs-its-own-checks).
4. **A setting that changes wording** (concurrency, model, prompt): compare it against two runs of the
   unchanged setting first. If two identical serial runs differ by N units, a difference of N under the new
   setting is not caused by it
   ([example](LANGUAGE_ONBOARDING_MEASUREMENT.md#a-setting-that-changes-wording-is-compared-against-itself-first)).
5. **Anchor the judge on a human translation** before you read its numbers as good or bad. Judge a
   publisher's own translation, if one exists, with the same judge and windows. Its scores are the
   ceiling.
6. **Read the main voices**, as for ASR: count a unit when most of its words align to the reference's
   main-voice turns, so ads and archive clips are out.
7. **Sort the low units by cause before you build a fix.** Errors are systematic and only a change of
   input moves them
   ([findings](LANGUAGE_ONBOARDING_MEASUREMENT.md#low-units-are-systematic)). The causes to look for, with
   their switches:
   - Short fragments, slang and backchannels with no surrounding context: `translation_context_sentences`.
   - Unpunctuated ASR text that makes one "sentence" of hundreds of words:
     `translation_max_sentence_words`, which cuts one at ASR segment ends.
   - The show's own title used as a common noun: `translation_protect_names`.
   - Idioms and slang the model does not know, and ASR errors the model invents around: not fixable in
     code.
8. **Measure each switch alone against unchanged runs at the same code.** Repeat a run before you believe
   a single gain. The switches are `translation_context_sentences`, `translation_protect_names`,
   `translation_max_unit_words`, `translation_max_sentence_words` and `translation_max_concurrency`
   (`config.py`). The shipped profiles `prod_dgx_full` and `dev_dgx_full` set only concurrency. What
   each switch did on the measured shows is in
   [Each switch is measured alone](LANGUAGE_ONBOARDING_MEASUREMENT.md#each-switch-is-measured-alone).
9. **Compare a switch that changes how turns are cut into units only on identical grading units.** The
   judge grades per unit, so such a switch changes the judge's ruler too. Regroup the baseline's English
   into the new run's units (sentences are the alignment atom, so every sentence id exists in both runs)
   and judge that
   ([why](LANGUAGE_ONBOARDING_MEASUREMENT.md#a-switch-that-changes-the-units-changes-the-ruler)).
10. **Read the retries.** Open every unit that needed a retry in `<ep>.translation.json`
    (`units[].attempts`, `units[].refusals`) and check that it passed.

## 8. Anything that changes English output

Ad patterns and name rules are shared with the English corpus. Before you ship a change that can touch
English episodes:

1. Replay it on a copy of the production corpus, old code against new, with no LLM. Replay the roster
   (roster, hosts, resolution). For ad cutting, build the ad-free artifacts with each version and diff
   the excised text. The ad cut runs on every enabled cut language, so replay a change to the English
   patterns on the other cut languages too.
2. Run a no-op replay first (old against old). Expected result: it changes 0. If it changes anything, the
   replay itself is noisy.
3. Count how often the rule's input occurs in the corpus before you call a change safe. A zero is a result
   about the inputs, not about the rule
   ([why](LANGUAGE_ONBOARDING_MEASUREMENT.md#why-a-replay-starts-with-a-no-op)).
4. Read every changed case. A generic cue that looks safe can cut a show's own intro; only reading the
   replay shows it.

## Verification

A language is measured when, for each reference show:

- the baseline run exits 0;
- adjusted WER and its long deletions are read, and gates A and B are recorded;
- five relabels show `wrong` 0;
- every episode is translated and judged with no unparsed units, and its low units are read;
- every change to shared English code has a read replay.

## Troubleshooting

- **The judge answers HTTP 400 "temperature is deprecated".** The judge model refuses the temperature
  parameter. Remove it from the judge's request.
- **The judge's SDK is missing in the venv you run it from.** Use the project venv that has it, or ask the
  owner of the environment before installing into a shared one.
- **A relabel shows a name that was correct yesterday.** Run it five more times before you look for a code
  cause (step 6).
- **The episode is `skipped` with `not_a_diarized_screenplay`.** The extension's `screenplay` hook is not
  installed, or the transcript is not a diarized screenplay. Only the title and description were
  translated.
- **The language is enabled and episodes record `translator_not_configured`.** Set `translate_api_base`
  and `translate_model`.
- **A feed publishes its own transcript (`<podcast:transcript>`).** The pipeline can use it instead of
  your ASR. Score it with the same WER scorer before you decide which to keep. A publisher transcript that
  is HTML or JSON, has no speaker turns, or is unpunctuated is refused and the episode is transcribed.

## Not covered

- The reference-set builders, scorers and judge are not in this repository; you supply them.
- Speaker naming, diarization, ad cutting and the transcript translation need the installed extension.
- The FLEURS rates in step 5 are published read-speech figures from `config/languages.yaml`. They set the
  ratio for gate B and are not podcast WER. Measure your own.

## Reference: where each decision is recorded

Each step writes its decision to an artifact next to the episode.

| Decision | File | Field |
| --- | --- | --- |
| ASR model, coverage, language, gap and stretched-word recovery, punctuation, invented lines, digital-silence trim | `<ep>.asr.json` | `speech_recovery`, `silent_gap_recovery`, `stretched_word_recovery`, `stretched_words`, `punctuation`, `invented_lines_removed`, `digital_silence_trimmed` |
| per-stage counts and flags | `<ep>.manifest.json` | `stages.asr.metrics`, `stages.translation.metrics` (including `metadata_texts`), `quality_flags` |
| every translation unit, its attempts and why any was refused | `<ep>.translation.json` | `units[].attempts`, `units[].refusals`, `units[].model`, `prompt` |
| the English title and description of an episode | `<ep>.translation.json` | `title_en`, `description_en`, `title_source_sha256`, `description_source_sha256`, `skip_reason` |
| the English name, description and category of the show | `feeds/<feed>/show.translation.json` | `title_en`, `description_en`, `category_en`, `category_how` |
| ad cuts and the text cut (written by the extension) | `<ep>.adfree.admap.json` | `excised_ranges`, `excised_texts` |
| every naming decision and the LLM's raw answer (written by the extension) | `<ep>.speakers.diagnostics.json` | `decision_trace` |
