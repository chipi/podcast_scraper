# Onboard a new language

This guide is for the person who adds a non-English language to the pipeline. You enable the language,
measure speech recognition (ASR), speaker naming and translation on a small reference set, and change
shared English code only after a replay shows what moves. At the end the language is enabled with
evidence for each stage, and every change to shared code has a read replay.

The design behind the steps is in [Multilingual ingest: arc notes](../architecture/MULTILINGUAL_ARC.md)
and [PRD-047](../prd/PRD-047-multilingual-ingest.md). Most defects found while onboarding the first
languages were measurement traps, not language bugs: a result read from one sample, a scorer that broke
accented letters, a replay that changed nothing because nothing could trigger it. The steps below are
ordered to avoid those traps.

## What runs where

Public alone does not translate a transcript, name speakers or cut ads. The translation stage needs an
installed extension that supplies the `screenplay` and `speaker_turns` stage hooks (see
[ADR-176](../adr/ADR-176-extension-seams-for-the-split.md) and
[ADR-168](../adr/ADR-168-installed-extensions.md)). Without those hooks the stage records the episode as
`skipped` with the reason `not_a_diarized_screenplay`, and only the title and description are translated.
Steps 5 to 8 therefore assume the extension is installed. Steps 1 to 4 and the ASR checks in step 5 run on
Public.

This repository does not ship the measuring tools (reference-set builders, the WER scorer, the naming
scorer, the translation judge). Each step says what the tool must compute, so you can use your own.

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

## Work in tiers, gated per language

Do ASR first, then translation, then naming, then production. Each layer reads the one below it:
translation translates the ASR text, and naming reads the source transcript's self-introductions. Working
them at once makes a moved number ambiguous. Give each tier its own gate per language, because one
language can pass while another is stuck. Set each gate against what the English pipeline reaches on the
same measure, not against perfection.

A tier does not close until the per-language lists it uses are checked for the new language. A
hand-written list cannot be shown optimal. You can show it covered, sourced and measured:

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

## Where each decision is recorded

| Decision | File | Field |
| --- | --- | --- |
| ASR model, coverage, language, gap and stretched-word recovery, punctuation, invented lines, digital-silence trim | `<ep>.asr.json` | `speech_recovery`, `silent_gap_recovery`, `stretched_word_recovery`, `stretched_words`, `punctuation`, `invented_lines_removed`, `digital_silence_trimmed` |
| per-stage counts and flags | `<ep>.manifest.json` | `stages.asr.metrics`, `stages.translation.metrics` (including `metadata_texts`), `quality_flags` |
| every translation unit, its attempts and why any was refused | `<ep>.translation.json` | `units[].attempts`, `units[].refusals`, `units[].model`, `prompt` |
| the English title and description of an episode | `<ep>.translation.json` | `title_en`, `description_en`, `title_source_sha256`, `description_source_sha256`, `skip_reason` |
| the English name, description and category of the show | `feeds/<feed>/show.translation.json` | `title_en`, `description_en`, `category_en`, `category_how` |
| ad cuts and the text cut (written by the extension) | `<ep>.adfree.admap.json` | `excised_ranges`, `excised_texts` |
| every naming decision and the LLM's raw answer (written by the extension) | `<ep>.speakers.diagnostics.json` | `decision_trace` |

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

The extension keeps per-language rows for naming (host cues, role words, introduction cues). A row you
translated from English is a guess, and a row activated without measurement regressed real names in the
first languages.

1. Fetch real feeds for the language, for example the top chart feeds of a market where it is spoken
   (about 100 per language), and cache them locally.
2. Probe the change before you wire it. Print every verdict that changes when the language is added, and
   read every changed case.
3. Read English plus the feed's row. Feeds in one language often carry English metadata, so a row that
   reads only its own language loses names. A list that refuses a name may only widen.
4. A language with no row reads nothing. It never falls back to English silently, and `None` means
   English.
5. Every reader must receive the language. A claim that "every call passes the language" was false for 11
   calls once. Public guards the transcription language with `scripts/check/lint_language_readers.py` and
   `tests/unit/podcast_scraper/test_language_threading.py`. The extension's name readers need the same
   kind of source-scan test; add a new reader to it. Before you write "none left", re-run a sweep that
   finds every lookup of a per-language table inside a function that has the language in scope.
6. English behaviour is pinned by tests. A change that touches it needs step 8.

## 4. Run the pipeline as production does

Use your batch driver with these properties:

- Run an export of a named commit, never the working tree. A feed started after an edit once ran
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

## 5. Measure ASR

Score each episode with a WER scorer that uses a Unicode-aware normalisation. An ASCII normalisation
breaks every accented word.

### What to read

- **Adjusted WER.** Split numbers, spoken contractions, long insertions and long deletions out of the
  figure. Raw WER on shows with ads is inflated by words the reference does not contain.
- **Spoken contractions.** Whisper writes what was said and the publisher writes the standard form
  ("gonna" and "going to" in English). Both are correct. A substitution whose two sides match after a
  contraction table is removed from the adjusted figure. Add the new language's contractions to that
  table before you read gate B.
- **Bracketed notes.** Publisher notes such as "[music]", "[laughs]", "(laughter)" or an inline speaker
  change are not speech. Drop them from the reference before scoring. Every reference set had some.
- **Each step's effect.** Compare `asr_bare` against `full` per episode to see gap recovery, punctuation
  repair and stretched-word recovery separately. Whisper's sampling fallback makes two decodes differ
  slightly, so a small delta is noise.
- **Every long deletion.** It is lost speech, an edited transcript, or a script line that is not in the
  audio. A deletion can also be text the publisher kept and the audio cut: check the timeline for
  segments that run on without a gap before you call it lost.

### The ASR repair steps

All are in `transcription/` and record their outcome in `<ep>.asr.json`.

- **Invented lines** (`invented_lines.py`): subtitle credits and sign-offs Whisper writes over silence are
  removed from the text (`invented_lines_removed`). A rule based on text and timing alone cannot separate
  every invented outro from real repeated speech; checked on a large corpus, "a segment repeating the one
  before it, faster than 8 words per second" matched real repeated short replies as well as invented
  lines. The signal that generalises is the audio: an invented line sits where diarization hears no voice.
- **Stretched words** (`stretched_words`): one word timed seconds long over diarized speech can hide a
  sentence. The span is re-transcribed alone and aligned against the episode's own words around it. The
  word is replaced by the clip's words that the episode does not already have, when at least
  `STRETCHED_MIN_EXTRA_WORDS` (3) are not fillers (`stretched_word_recovery`). A first version that
  required the clip to hear the stretched word itself declined every real case, because a stretched word
  is often a word Whisper invented over speech it skipped.
- **Silent gaps** (`silent_gap_recovery`, setting `transcription_recover_silent_gaps`, an extension
  setting that defaults to on): the diarizer misses a voice over a music bed, so a gap with no speaker turn
  was never retried. Every such transcript gap is re-transcribed, and its text is kept only when it holds
  `SILENT_GAP_MIN_WORDS` (3) words that are not fillers. A recovered segment faster than
  `RECOVERY_MAX_WORDS_PER_S` (8 words per second) is rejected as `too_fast`. A gap the diarized retry
  partly covered is retried only for its uncovered part.
- **Foreign-language tape** inside a recovered gap is decoded in the episode's declared language, as the
  whole episode is. A wrong declared language is caught by the language check (`asr_language_mismatch`),
  not by guessing per clip. Whisper then sometimes renders foreign speech in the episode's language
  instead of transcribing it. That is the model's behaviour; it is kept and recorded.
- **Digital silence** (`digital_silence.py`): true zeros at either end of the audio make Whisper repeat an
  invented line over the whole file. A peak at or below `DIGITAL_SILENCE_DB` (-70 dB) held for
  `MIN_SILENCE_S` (10 s) at an end is cut before ASR, keeping `MARGIN_S` (1 s) of margin, and the result is
  shifted back to episode time. A threshold of -90 dB found nothing because MP3 coding noise inside true
  zeros peaks above it.
- **Punctuation** (`punctuation.py`, `WINDOW_PROMPTS`, [ADR-161](../adr/ADR-161-repair-punctuation-per-window.md)):
  a 10-minute window that lost its punctuation is re-transcribed with the language's neutral prompt. A
  language with no entry in `WINDOW_PROMPTS` gets no repair. A repair is judged on the text it would
  splice in, not on the clip's reported ratio.
- **A failed transcription must not count as `ok`.** After a run with a failing episode, check that the
  run summary and the episode ledger report it as failed.

To probe a span by hand, cut the episode audio at the transcript's times (preprocessing keeps the
timeline) and compare the clip's words with the episode's words around the span, not with the stretched
word: the episode text there is often what Whisper misheard.

### ASR gates: what is measured, on which voices, against what

**Two metric sets per episode.** Score the whole episode and, separately, its main voices. Set the gate on
the main voices. Nobody expects archive clips, songs, film audio, field tape or ads to transcribe well, and
on a first reference set the other voices carried a third to nine tenths of an episode's errors while being
a minority of its speech.

**What a main voice is.** Presenters, narrators, readers and guests in conversation with the host. Voices
cut into the narration (interview tape, field recordings, voice messages, archive clips, songs) are
"tape". Four ways to find main voices were tried and three failed:

| Tried | Why it failed |
| --- | --- |
| a share of diarized speech (for example every voice at 10% or more) | no threshold works across shows: one show has several reporters at 9 to 24% each, another one narrator at 70% and nothing above 6% |
| the roster's host and guest roles | naming is a layer above ASR and is still wrong off English; it would tie the ASR gate to it |
| turn length | field voices have 60 s turns and reporters 6 s ones |
| the publisher's own labels for clips | works only where the publisher writes clips into the transcript, and publishers label them inconsistently |

**What works: hand tags, once per reference episode.** Tag each speaker label of a reference `main`,
`tape` or `unsure` by reading the reference. A tag file can also list label prefixes that cover a family
of labels. Turns tagged `unsure` count on neither side of the score. A reference with no speaker labels
is `unseparated`: its main-voice figure is the whole episode, and the report says so. A label the tags do
not cover is reported, never counted silently. Reference sets are small, so tagging is minutes per episode
and the result is exact.

**Gate A: nothing left that is ours to fix** (per episode, independent of English).

| Check | Pass |
| --- | --- |
| language heard equals language asked | 100% |
| long deletions (5 or more reference words in a row) | each read and explained: not spoken (dates, sign-offs, stage directions), music, a foreign-language original under a voice-over, or field tape |
| untranscribed diarized speech after recovery | 0, or each explained |
| stretched words still over speech | 0, or each read |
| each recovery step (gap, stretched word, punctuation) | no episode's main voices worse on adjusted WER (`asr_bare` against `full`). Recovering real speech inside tape the publisher did not transcribe raises the whole-episode figure and is not a fault |
| invented lines left in the text | 0 |

**Gate B: good enough against English, per language and per kind of show.**

```text
gate = English main-voice WER on the same kind of show x the language's ratio
```

The ratio is the language's Whisper FLEURS word error rate over English's, floored at 1.0 so no language
is asked to beat English on podcasts. The rates are the `wer` field in `config/languages.yaml` (English
4.2; Spanish 3.0, Italian 4.0, Portuguese 4.3, German 4.5, French 8.3). FLEURS is read speech, so use only
the ratio, never the absolute rate.

- **Match the genre, or the result misleads.** One language spans a wide range of adjusted WER across
  shows (0.015 to 0.109 on a first set). Measure English on each kind of show you gate a language on:
  studio interview, read news, narrative journalism with tape. A language whose only show is slowly read
  news can look better than the paper predicts.
- **Measure the show's nature.** Record words per minute of speech, diarized speech over duration, the
  number of voices and the main voices' share, so you can read a gate against the show and not only the
  language.
- **Invent no tolerance.** A round multiplier is not a measurement. Re-decoding the same audio is
  reproducible to the fourth decimal, so the margin has to come from the spread between episodes of the
  same show and genre. A show passes when the median of its three episodes' main-voice adjusted WER is at
  most `(English median + English range) x ratio` for its kind of show, where the range is the spread
  between English's three episodes of that kind.
- **Read the margin against the noise.** A margin inside the rounding of the stored WER (4 decimals) means
  the show is on its bar, not over or under it. A margin smaller than the spread of three episodes is
  inside the noise: one more episode can move a median by more than that.
- **A language failing gate B only on plain misheard words** (gate A clean) gets one model comparison. If
  that does not close the gap, record the gap and move the language on to translation.
- **Evidence needed per language:** at least 2 shows with 3 episodes each, one of them interview or news,
  each with a human reference and its tags.

**Reading a residue (how gate A is closed).** Read each item; do not count them.

- Compare short main-voice errors (spans under 5 words) with English's. Once tape is excluded, nothing
  should be language-specific. Typical causes are regional speech written as the standard form, brand
  names, and fillers the publisher edited out.
- A stenographic record or an edited transcript differs from the audio by design: it drops fillers,
  normalises euphony, and replaces spoken formulas with the record's wording. A reference like this can
  push a show over its bar without any ASR fault. Keep it in gate B and report it over, with the reason.
- A scorer that matches digits against spoken number words ("54.3%" against "per cent") can add errors
  to every language at once. Changing how the scorer reads "%" is a change to the ruler for every
  language and baseline, not a fix for one show.
- An untranscribed stretch left after recovery is a jingle, a song, an old record, field tape, or the
  start of an interview clip. Settle an unclear one with one clip call.

**Repeat the run on one code version.** If episodes ran on different builds, say so next to the result,
and re-run them on one build before you read a close margin.

## 6. Measure naming

1. Run `relabel` at the fix commit against the run it copied. Score it with a scorer that reports, as
   fractions of the reference's speaking time, `correct`, `misspelled`, `wrong` and `unnamed`.
2. **Repeat every relabel at least 5 times.** The naming LLM call runs at temperature 0 and still answers
   differently between identical requests. On one episode the same code gave correct 0.97, unnamed 0.53
   and wrong 0.50 across 17 runs. A single run is not a result.
3. `wrong` must be 0 in every run. A wrong name is worse than an unnamed voice.
4. For a non-zero `wrong`, read `<ep>.speakers.diagnostics.json`: `decision_trace.inputs.llm_resolution`
   holds the raw answer and every verdict, and `decision_trace.voices.<SPEAKER>` shows which rung named
   the voice.
5. The same diagnostics exist on production episodes. Before you add a naming rule, count its cases on a
   copy of the production corpus and read them. A rule decided on 2 cases, both wrong, was dropped; a
   candidate rule that fired on 7 episodes, all correct, was dropped too.

## 7. Measure translation

1. **Outcome.** Every unit is translated (`units_failed: 0` in `<ep>.translation.json`), and a refusal is
   retried (`attempts`). One refused unit used to withhold a whole episode's English. The English render
   is swapped into `<base>.txt` only when every unit succeeded
   (`translation/artifacts.py: translation_swap_happened`).
2. **Texts beyond the transcript.** For every non-English episode the stage also translates the title and
   description (`title_en`, `description_en`), and once per feed the show's name, description and category
   into `feeds/<feed>/show.translation.json`. Check that each text's outcome in the log line and in
   `stages.translation.metrics.metadata_texts` is not `failed` (the other values are `translated`,
   `reused`, `no_source` and `lost_link`).
3. **Quality.** Run an LLM judge from a different model family than the translator, per unit:
   adequacy 1 to 5 (meaning kept), fluency 1 to 5 and typed errors, with means weighted by source words.
   Budget about 45 to 50 thousand tokens per episode.
   - Check unparsed and cut replies before you read a mean. A reply that does not parse loses its whole
     window. A judge whose reasoning counts against its output limit can run out mid-JSON: size the limit
     with room for it. A partial score misleads (4.26 with 37 units missing against 4.10 complete).
   - Read the low units (adequacy 3 or below), not only the mean. The errors' types say whether the fix
     is the model, the prompt or how turns were cut into units.
   - The judge reads the ASR text as the source: it measures translation, not hearing.
   - The judge varies too. Judging the same translations twice gave adequacy 3.58 and 3.44. A difference
     that size between two runs is the judge. Compare settings over repeated judgements or the same
     windows.
4. **A setting that changes wording** (concurrency, model, prompt): compare it against two runs of the
   unchanged setting first. If two identical serial runs already differ by N units, a difference of N
   under concurrency is not caused by concurrency. Measured for `translation_max_concurrency` on one
   episode with 85 units: two serial runs shared 68 identical units, serial against 4 in flight shared
   65 to 66, judged adequacy was inside the judge's noise, and 4 in flight was about 3.5 times faster.
5. **Anchor the judge on a human translation** before you read its numbers as good or bad. Judge a
   publisher's own translation, if one exists, with the same judge and windows. A careful human
   translation scored adequacy 4.60 to 4.71 and 0 to 2% low units, the ceiling, while the pipeline on the
   same episodes scored 3.45 to 4.12 and 18 to 28%.
6. **Read the main voices**, as for ASR: count a unit when most of its words align to the reference's
   main-voice turns, so ads and archive clips are out.
7. **Sort the low units by cause before you build a fix.** The model's output is nearly the same from run
   to run (31 of 51 low units were low in all four baseline runs), so errors are systematic and only a
   change of input moves them. Typical causes:
   - Unit length is not a cause after all. Long units were judged low more often only because the judge
     grades a unit as a whole, so a long unit collects more errors per grade.
   - Short fragments, slang and backchannels have the highest error rate because they have no
     surrounding context. The switch is `translation_context_sentences`.
   - Unpunctuated ASR text makes one "sentence" of hundreds of words. `translation_max_sentence_words`
     cuts one at ASR segment ends. It was not measured.
   - The show's own title used as a common noun. The switch is `translation_protect_names`.
   - Not fixable in code: idioms and slang the model does not know, and ASR errors the model invents
     around.
8. **Measure each switch alone against unchanged runs at the same code.** Repeat a run before you believe
   a single gain. The switches are `translation_context_sentences`, `translation_protect_names`,
   `translation_max_unit_words`, `translation_max_sentence_words` and `translation_max_concurrency`
   (`config.py`). On the measured shows, context helped conversational shows with short turns and not
   scripted news or documentary, and title protection fixed only its own case. Protecting every
   capitalised name in the metadata was a net loss: places with an English name came back untranslated
   and a placeholder lost the grammar around it. The shipped profiles keep the first four off and set
   only concurrency.
9. **A switch that changes how turns are cut into units changes the judge's ruler too.** The judge grades
   per unit, and the same English graded in smaller units scores higher. Compare such a switch only on
   identical grading units: regroup the baseline's English into the new run's units (sentences are the
   alignment atom, so every sentence id exists in both runs) and judge that. Measured: a 100-word unit cap
   looked like the largest gain on its own units and was about 0.2 below the baseline on the same ruler.
10. **Read the retries.** In a re-run of 24 episodes, 6 units needed a retry and all passed: 3 refused as
    commentary and passed on the numbered retry, and 3 returned fewer lines than sentences and passed on
    the third attempt.

## 8. Anything that changes English output

Ad patterns and name rules are shared with the English corpus. Before you ship a change that can touch
English episodes:

1. Replay it on a copy of the production corpus, old code against new, with no LLM. Replay the roster
   (roster, hosts, resolution). For ad cutting, build the ad-free artifacts with each version and diff
   the excised text. The ad cut runs on every enabled cut language, so replay a change to the English
   patterns on the other cut languages too.
2. **Run a no-op replay first** (old against old). It must change 0, or the replay itself is noisy.
3. **A zero is a result about the inputs.** Count how often the rule's input occurs in the corpus before
   you call a change safe. Three held-back English changes changed 0 of 2,454 episodes because the corpus
   held only 2 accented one-word self-introductions in 3,236 transcripts.
4. **Read every changed case.** A generic cue that looks safe can cut a show's own intro; only reading the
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
- The WER figures here are from the first onboarded languages and are given to show the method. Measure
  your own.
