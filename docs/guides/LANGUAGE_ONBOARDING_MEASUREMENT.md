# How language onboarding is measured

This page explains why the [language onboarding runbook](LANGUAGE_ONBOARDING_RUNBOOK.md) measures speech
recognition ([ASR](GLOSSARY.md#asr)), speaker naming and translation the way it does: which voices a gate
reads, why the bar is a ratio to English, what each ASR repair step does, and what the translation
measurements showed. Read it when you want to know why a gate is set where it is, or before you change one.
The steps themselves, with their gates and expected results, are in the runbook.

Read the figures on this page as examples of scale, not as targets. Measure your own.

## Why ASR is scored on main voices

The runbook scores each episode twice: the whole episode, and its main voices. The gate is set on the main
voices. Nobody expects archive clips, songs, film audio, field tape or ads to transcribe well. On a
reference set the other voices can carry most of an episode's errors while being a minority of its speech.
A whole-episode gate then measures the show's tape, not the pipeline.

A main voice is a presenter, narrator, reader or guest in conversation with the host. A voice cut into the
narration (interview tape, field recordings, voice messages, archive clips, songs) is "tape". Four ways to
find main voices were tried when the gate was built (2026-10-10), and three failed:

| Tried | Result |
| --- | --- |
| A share of diarized speech (for example every voice at 10% or more) | Failed. No threshold works across shows: one show has several reporters at 9 to 24% each, another has one narrator at 70% and nothing above 6%. |
| The roster's host and guest roles | Failed. Naming is a layer above ASR and is still wrong off English, so it would tie the ASR gate to it. |
| Turn length | Failed. Field voices have 60 s turns and reporters 6 s ones. |
| The publisher's own labels for clips | Works only where the publisher writes clips into the transcript, and publishers label them inconsistently. |

What works is a hand tag, once per reference episode. Reference sets are small, so tagging takes minutes
per episode and the result is exact. A turn tagged `unsure` counts on neither side of the score. A reference
with no speaker labels is `unseparated`: the main-voice figure is then the whole episode, and the report
says so. A label the tags do not cover is reported and never counted silently.

## What the ASR repair steps do

All of them are in `transcription/` and record their outcome in `<ep>.asr.json`. Gate A reads their
effects, so you need to know what each one does.

- **Invented lines** (`invented_lines.py`). Whisper writes subtitle credits and sign-offs over silence. The
  step removes them from the text (`invented_lines_removed`). A rule based on text and timing alone cannot
  separate every invented outro from real repeated speech: "a segment repeating the one before it, faster
  than 8 words per second" matched real repeated short replies as well as invented lines. The signal that
  generalises is the audio: an invented line sits where diarization hears no voice.
- **Stretched words** (`stretched_words`). One word timed seconds long over diarized speech can hide a
  sentence. The step re-transcribes the span alone and aligns it against the episode's own words around it.
  It replaces the word with the clip's words that the episode does not already have, when at least
  `STRETCHED_MIN_EXTRA_WORDS` (3) of them are not fillers (`stretched_word_recovery`). The step does not
  require the clip to hear the stretched word itself: a stretched word is often a word Whisper invented
  over speech it skipped, so that requirement declines every real case.
- **Silent gaps** (`silent_gap_recovery`, setting `transcription_recover_silent_gaps`, an extension setting
  that defaults to on). The diarizer misses a voice over a music bed, so a gap with no speaker turn was
  never retried. The step re-transcribes every such transcript gap and keeps its text only when it holds
  `SILENT_GAP_MIN_WORDS` (3) words that are not fillers. A recovered segment faster than
  `RECOVERY_MAX_WORDS_PER_S` (8 words per second) is rejected as `too_fast`. A gap the diarized retry partly
  covered is retried only for its uncovered part.
- **Foreign-language tape** inside a recovered gap is decoded in the episode's declared language, as the
  whole episode is. A wrong declared language is caught by the language check
  (`asr_language_mismatch`), not by guessing per clip. Whisper then sometimes renders foreign speech in the
  episode's language instead of transcribing it. That is the model's behaviour; the pipeline keeps it and
  records it.
- **Digital silence** (`digital_silence.py`). True zeros at either end of the audio make Whisper repeat an
  invented line over the whole file. A peak at or below `DIGITAL_SILENCE_DB` (-70 dB) held for
  `MIN_SILENCE_S` (10 s) at an end is cut before ASR, keeping `MARGIN_S` (1 s) of margin, and the result is
  shifted back to episode time. A threshold of -90 dB found nothing, because MP3 coding noise inside true
  zeros peaks above it.
- **Punctuation** (`punctuation.py`, `WINDOW_PROMPTS`,
  [ADR-161](../adr/ADR-161-repair-punctuation-per-window.md)). A 10-minute window that lost its
  punctuation is re-transcribed with the language's neutral prompt. A language with no entry in
  `WINDOW_PROMPTS` gets no repair. A repair is judged on the text it would splice in, not on the clip's
  reported ratio.

To probe a span by hand, cut the episode audio at the transcript's times (preprocessing keeps the
timeline). Compare the clip's words with the episode's words around the span, not with the stretched word:
the episode text there is often what Whisper misheard.

## Why gate B is a ratio to English

Gate B asks whether a language is good enough against English, per kind of show. The bar is the English
main-voice WER on the same kind of show, times the language's ratio.

The ratio is the language's Whisper [FLEURS](GLOSSARY.md#fleurs) word error rate ([WER](GLOSSARY.md#wer))
over English's, floored at 1.0 so no language is asked to beat English on podcasts. The rates are the `wer`
field in `config/languages.yaml`: English 4.2, Spanish 3.0, Italian 4.0, Portuguese 4.3, German 4.5 and
French 8.3 (the file's comment names the source: Whisper large-v2 on FLEURS, from Table 13 of the Whisper paper,
which has no large-v3 figures).
FLEURS is read speech, so only the ratio carries over, never the absolute rate.

Four design choices follow:

- **The genre is matched, or the result misleads.** Adjusted WER spans a wide range across the shows of one
  language. English is therefore measured on each kind of show a language is gated on: studio interview,
  read news, narrative journalism with tape. A language whose only show is slowly read news can look better
  than the paper predicts.
- **The show's nature is recorded.** Words per minute of speech, diarized speech over duration, the number
  of voices and the main voices' share let you read a gate against the show and not only against the
  language.
- **No tolerance is invented.** A round multiplier is not a measurement. Re-decoding the same audio is
  reproducible to the fourth decimal, so a margin has to come from the spread between episodes of one show
  and genre. That spread is the English range in the pass rule: a show passes when the median of its three
  episodes' main-voice adjusted WER is at most `(English median + English range) x ratio`.
- **The margin is read against the noise.** The stored WER has 4 decimals. A margin inside that rounding
  means the show is on its bar. A margin smaller than the spread of three episodes is inside the noise: one
  more episode can move a median by more than that.

A language that fails gate B only on plain misheard words (gate A clean) gets one model comparison. If that
does not close the gap, the gap is recorded and the language moves on to translation.

Each language needs at least 2 shows with 3 episodes each, one of them interview or news, each with a human
reference and its tags. One episode turns one recording into a show-level conclusion.

If episodes ran on different builds, a close margin means nothing. State it next to the result, and re-run
the episodes on one build before you read it.

## Reading a residue

Gate A closes when each remaining item is read, not counted.

- Short main-voice errors (spans under 5 words) are compared with English's. Once tape is excluded, nothing
  should be language-specific. Typical causes are regional speech written as the standard form, brand
  names, and fillers the publisher edited out.
- A stenographic record or an edited transcript differs from the audio by design: it drops fillers,
  normalises euphony and replaces spoken formulas with the record's wording. A reference like this can push
  a show over its bar without any ASR fault. It stays in gate B and is reported over, with the reason.
- A scorer that matches digits against spoken number words ("54.3%" against "per cent") can add errors to
  every language at once. Changing how the scorer reads "%" changes the ruler for every language and
  baseline. It is not a fix for one show.
- An untranscribed stretch left after recovery is a jingle, a song, an old record, field tape, or the start
  of an interview clip. One clip call settles an unclear one.

## Why naming is repeated

The naming LLM call runs at temperature 0 and still answers differently between identical requests. The
`correct`, `unnamed` and `wrong` fractions of one episode differ from run to run of the same code. A single
run is therefore not a result, and the runbook repeats
every relabel at least 5 times and requires `wrong` to be 0 in every run. A wrong name is worse than an
unnamed voice.

Before you add a naming rule, count its cases on a copy of your corpus and read them. A rule that fires on
only a few episodes is dropped, whether those cases were wrong or right.

## What the translation measurements showed

Translation is judged by an LLM from a different model family than the translator, per unit: adequacy 1 to
5 (meaning kept), fluency 1 to 5 and typed errors, with means weighted by source words. The findings below
explain why the runbook's translation step reads the numbers the way it does. Their figures were measured
on the reference episodes from 2026-10-09 to 2026-10-13; a finding with a day of its own gives it.

### The judge needs its own checks

- **A partial score misleads.** A reply that does not parse loses its whole window, and a judge whose
  reasoning counts against its output limit can run out mid-JSON. One run scored 4.26 with 37 units missing
  against 4.10 complete. Unparsed and cut replies are checked before a mean is read.
- **The judge varies too.** Judging the same translations twice gave adequacy 3.58 and 3.44. A difference
  of that size between two runs is the judge. Settings are compared over repeated judgements or the same
  windows.
- **The judge reads the ASR text as the source.** It measures translation, not hearing.
- **The judge needs an anchor.** A careful human translation judged with the same judge and windows scored
  adequacy 4.60 to 4.71 and 0 to 2% low units: the ceiling. The pipeline on the same episodes scored 3.45 to
  4.12 and 18 to 28%. Without that anchor a mean of 4.0 cannot be called good or bad.

### A setting that changes wording is compared against itself first

Two identical runs of an unchanged setting already differ. If two identical serial runs differ by N units,
a difference of N under concurrency is not caused by concurrency. On one episode with 85 units (2026-10-10), two serial
runs shared 68 identical units, serial against 4 in flight shared 65 to 66, judged adequacy was inside the
judge's noise, and 4 in flight was about 3.5 times faster. The shipped profiles
`config/profiles/prod_dgx_full.yaml` and `config/profiles/dev_dgx_full.yaml` set
`translation_max_concurrency: 4` and no other translation switch.

### Low units are systematic

The model's output is nearly the same from run to run: 31 of 51 low units were low in all four baseline
runs on one show (2026-10-10). Errors are systematic, and only a change of input moves them. Sorting low units by cause before
building a fix found:

- Unit length is not a cause. Long units were judged low more often only because the judge grades a unit as
  a whole, so a long unit collects more errors per grade.
- Short fragments, slang and backchannels have the highest error rate because they have no surrounding
  context. The switch is `translation_context_sentences`.
- Unpunctuated ASR text makes one "sentence" of hundreds of words. `translation_max_sentence_words` cuts
  one at ASR segment ends. Its effect was not measured.
- The show's own title used as a common noun. The switch is `translation_protect_names`.
- Idioms and slang the model does not know, and ASR errors the model invents around, are not fixable in
  code.

### Each switch is measured alone

On the measured shows, context helped conversational shows with short turns and not scripted news or
documentary, and title protection fixed only its own case. Protecting every capitalised name in the metadata
was a net loss: places with an English name came back untranslated and a placeholder lost the grammar around
it. A single gain is repeated before it is believed.

### A switch that changes the units changes the ruler

The judge grades per unit, and the same English graded in smaller units scores higher. A switch that
changes how turns are cut into units therefore changes the judge's ruler too. The runbook compares such a
switch only on identical grading units: it regroups the baseline's English into the new run's units
(sentences are the alignment atom, so every sentence id exists in both runs) and judges that. On one
comparison, a 100-word unit cap looked like the largest gain on its own units and was about 0.2 below the
baseline on the same ruler.

### Retries are read

In the re-run of 2026-10-12 (24 episodes), 6 units needed a retry and all passed: 3 were refused as commentary and passed
on the numbered retry, and 3 returned fewer lines than sentences and passed on the third attempt. The runbook
reads the retries because the English render is swapped in only when every unit succeeded.

## Why a replay starts with a no-op

Ad patterns and name rules are shared with the English corpus, so a change for one language can move
English output. The runbook replays the change on a copy of your corpus, old code against new, with no LLM.

- **The no-op replay (old against old) runs first.** If it changes anything, the replay itself is noisy and
  its other results mean nothing.
- **A zero is a result about the inputs, not about the rule.** A change can show no effect only because the
  corpus holds almost no case that triggers it. For example, a change to accented one-word
  self-introductions changes no episode when the corpus holds almost none. Count how
  often the rule's input occurs before you call a change safe.
- **Every changed case is read.** A generic cue that looks safe can cut a show's own intro, and only reading
  the replay shows it.

## Why the per-language lists are checked

A hand-written per-language list cannot be shown optimal. It can be shown covered, sourced and measured, and
the runbook asks for those three. Three findings shaped the rules:

- A row translated from English regresses real names. Measure it before you wire it, and read English plus
  the feed's own row, because feeds in one language often carry English metadata.
- A claim that every call passes the language is only as good as the last sweep. Re-run a sweep that finds
  every lookup of a per-language table before you write "none left". The repository guards the
  transcription language with `scripts/check/lint_language_readers.py` and
  `tests/unit/podcast_scraper/test_language_threading.py`.
- Only hesitations belong in the silent-gap floor (`_FILLERS`). Discourse words are real words, and adding
  them changed nothing when measured.

## Related

- [Onboard a new language](LANGUAGE_ONBOARDING_RUNBOOK.md): the steps, gates and expected results.
- [Multilingual ingest: arc notes](../architecture/MULTILINGUAL_ARC.md): the design of the multilingual
  pipeline.
- [PRD-047](../prd/PRD-047-multilingual-ingest.md): the product requirements.
