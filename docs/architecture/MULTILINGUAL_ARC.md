# Multilingual ingest: arc notes (v1)

This page is the design record of the multilingual arc: how the pipeline ingests a non-English show,
keeps what was said as the canonical record, and derives an English layer that every intelligence stage
reads. It is for contributors who change language handling, the translation stage, or any stage that
reads a transcript. At the end you know the current behaviour, the phases, what is built, the code facts
the design rests on, the model and speech-recognition evidence, and the design decisions.

[PRD-047](../prd/PRD-047-multilingual-ingest.md) says what the product needs, and
[RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) owns the translation design.

- **Arc**: multilingual ingest (source-language capture, English-normalized intelligence)
- **Scope**: v1 only, a working pipeline and product end to end. Everything deferred lives in
  [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md), with the reason it was deferred. Nothing was dropped.
- **Status**: v1 is shipped. The file layout in §1 is the shipped one.
- **Documents**: [PRD-047](../prd/PRD-047-multilingual-ingest.md) ·
  [RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) ·
  [the language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md)

## Current behaviour

Read this section first. The later sections give the design behind it. A decision that a later one
replaced is marked "Superseded" in the [design decisions](#7-design-decisions) table.

- **What is translated.** The transcript, with each source turn's voice fields (`speaker`,
  `speaker_role`, `voice_type`) carried onto the English segments
  (`translation/artifacts.py`). The title and description of every non-English episode
  (`title_en`, `description_en` in `<base>.translation.json`, each with a hash of its source so an
  unchanged text is not translated again). The show's name, description and category, once per feed, into
  `feeds/<feed>/show.translation.json` (`translation/show_texts.py`).
- **What stays as spoken.** Inside the transcript the show's name stays as spoken unless
  `translation_protect_names` is on (default `false`).
- **Stage order.** [ASR](../guides/GLOSSARY.md#asr), diarization, naming, translation, summary, GI, KG
  (`workflow/processing_manifest.py: CANONICAL_STAGE_ORDER`). Naming runs on the source transcript, before
  translation. `translate_only` re-runs naming on the source first (`cli.py`, `--pipeline-stage`).
- **This repository alone does not translate a transcript.** The stage needs an installed extension that
  supplies the `screenplay` and `speaker_turns` stage hooks (`workflow/translation_stage.py`,
  `translation/artifacts.py`). Without them the stage records the episode as `skipped` with the reason
  `not_a_diarized_screenplay`, and only the title and description are translated.
- **Deadline.** Translation time does not count toward the metadata-generation deadline: the stage runs
  under `excluded_from_deadline()` (`utils/timeout.py`).
- **Which languages ingest.** `enabled` in `config/languages.yaml` is the only gate. The registry lists
  every roadmap language; `en`, `es`, `it`, `pt`, `de` and `fr` are enabled. A feed whose language does
  not resolve (no `<language>` tag and no per-feed override) is not downloaded or processed
  (`workflow/episode_processor.py: _unsupported_language_skip_reason`).
- **Local Whisper on an outage.** The profiles for the
  [self-hosted GPU server](../guides/GLOSSARY.md#self-hosted-gpu-server-dgx) (the DGX profiles) set
  `resilience_failure_strategy: hold`, so the chain in `transcription_fallback_providers` is never
  traversed on an outage, and the local `whisper` provider refuses a non-English request
  (`providers/ml/ml_provider.py: _guard_supported_languages`).
- **Layout.** English is the file with no language suffix. The source body is `<base>.<lang>.*`.

> **What this repository ships of the arc.** The arc spans stages that no longer live in this
> repository ([ADR-170](../adr/ADR-170-private-repo-split-platform-common-apps.md),
> [ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)). Shipped here: language resolution and
> `config/languages.yaml`, the corpus language audit, the translation stage and its artifacts
> (`translation/`, `workflow/translation_stage.py`, the `gemma_translate` provider under
> `providers/vllm/translate_provider.py`), the `<base>.<lang>.*` layout, language-aware retrieval
> (`search/query_language.py`, the `segments_nonen` tier), language withdrawal
> (`language_withdrawal.py`) and the unsupported-language guard (`languages_guard.py`).
> **Not in this repository:** speaker detection, diarization and naming, ad detection and the ad-free
> transcript builders, the turns builder, and grounded insights (GI). An installed extension provides
> them through `Extension.pipeline_hooks` ([ADR-168](../adr/ADR-168-installed-extensions.md)). Sections
> below that describe those stages, and the listener-app surfaces named in §5.3, describe a downstream
> build.

---

## 1. The arc in one page

The corpus was English-only by configuration, not by architecture. The bet is that you can ingest a
non-English show, keep **what was actually said** as the canonical record, and derive an English layer
that every existing intelligence stage reads without a per-language fork.

English is the canonical transcript and carries no language suffix. When translation runs, it swaps the
English text into `ep1.txt` and the source-language body moves to `<base>.<lang>.*` (for example
`ep1.es.txt`). The code that names these files is `translation/artifacts.py` (D-44).

```text
audio (any enabled language)
  │
  ├─ transcribe + diarize IN SOURCE LANGUAGE ──────► ep1.txt            ← source text until translated
  │   └─ speaker naming (on the source)              ep1.segments.json
  │                                                  ep1.turns.json     ← the turns artifact
  │
  ├─ TRANSLATE every turn-bounded unit ────────────► ep1.translation.json  ← the traceability map
  │   (after naming, before summary: D-19)           ep1.txt            ← now the English, canonical
  │                                                  ep1.segments.json  ← English; doubles as subtitles,
  │                                                                        each segment keeps the source
  │                                                                        turn's voice fields
  │                                                  ep1.es.txt, ep1.es.segments.json  ← the source, moved
  │
  ├─ translate the episode title and description ──► title_en, description_en in ep1.translation.json
  │  and, once per feed, the show's texts ─────────► feeds/<feed>/show.translation.json
  │
  ├─ ad-detect + excise ON THE ENGLISH ────────────► ep1.adfree.txt     ← THE ANALYSIS TRANSCRIPT
  │
  ├─ summary → GI → KG, all reading that file ─────► single-path, English
  │
  └─ full standing on every surface, same as English; provenance recorded, invisible to the user
```

Three properties make it work:

1. **English is canonical, the source is kept.** A translation is an interpretation; the record of what
   was said stays on disk as `<base>.<lang>.*`. Every English span maps back to source text, source
   speaker and source audio time.
2. **Analysis reads one transcript.** Every transcript reader resolves through one function that takes a
   purpose, `analysis` or `timeline` (`workflow/transcript_resolution.py`, D-35), so no stage decides for
   itself what "the transcript" means. The first plan assumed this was already true; it was not, and
   making it true was part of the work (see [§9.1](#91-corrections-to-what-the-first-plan-assumed-about-the-code)).
3. **v1 believes the translation.** A translated episode has the same standing as an English one on
   every surface, with no gating (D-37). The listener app labels a translated quote "Translated from
   <language>" (D-36). Provenance is recorded on every claim so v2 can verify, label and, if it turns
   out to be needed, gate. The bet is explicit: pick a good model, and treat quality as v2's subject
   rather than something v1 hedges around.

## 2. Document map

| Document | Owns | Does **not** own |
| --- | --- | --- |
| [PRD-047](../prd/PRD-047-multilingual-ingest.md) | Why, for whom, what "done" means, phase gates, language policy, the Workbench and listener surfaces | Any implementation shape |
| [RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) | Language resolution, source capture, the translation stage, the artifact set, the stage order, retrieval, model selection | Trust, gating |
| [ADR-157](../adr/ADR-157-translation-model-and-serving.md) | The translation model, its pinned revision, how it is served, the `/v1/completions` contract | The arc's shape |
| This document | v1 arc shape, what is built, verified code facts, evidence, design decisions, design changes | Requirements or design detail |
| [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md) | Everything deferred out of v1, with the reasoning | Anything v1 ships |
| [Language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md) | How to enable and measure a new language | Design rationale |

## 3. Phase ladder

Phase numbering means one thing across all the documents. The demand and model validation step is
**Gate V**, not a phase, because it produces evidence rather than software.

| Phase | What | Gate to start | Visible outcome |
| --- | --- | --- | --- |
| **−1: Instruments** | One transcript resolver with two intents (no behaviour change), and the artifact allow-list test | none; both are pure-English fixes with standalone value | A golden of which transcript each reader resolves, and a test that says what changed. Everything after is measured by these |
| **0: English as a declared language** | Language becomes a real, parsed, resolved, validated property of the corpus | none; it is a correctness fix | An audit over real data showing the corpus's actual language distribution; language on the API; no code path that substitutes a language it was not given |
| **1: Turns artifact** | `turns.json` built and written for the source variant. Nothing reads it yet; the backfill and all three consumers are v2 | none | The unit translation needs |
| **Gate V: Validate** | Demand check; model selection and its sanity check | Phase 0, because the check cannot measure non-English transcription until it exists | A go/no-go with evidence, and one pinned translation model |
| **2: Translation (RFC-124)** | Reader routing, the stage-order change, translation, the English render, ad-free-on-English, same-language retrieval | Gate V passed | One non-English feed processed end to end, findable in its own language, behaving like any English episode |
| **3: Surfaces** | The transcript and subtitle reading path and the language lifecycle. The badge and the language filter are v2 | Phase 2 | A listener can read the original or the English against the original audio |

**Why Phase 0 is a real phase.** Before it, a feed's declared language was never read, every episode was
stamped with the run configuration, and a non-English episode would have been transcribed by a chain that
could fall back to `base`. Phase 0 makes language an *asserted, checked* fact, which is exactly the
plumbing translation needs. It is testable on an existing corpus with no new models and no GPU.

## 3.1 Outcomes for phase −1 and phase 0, and how they are proven

Neither phase ships a feature. Both convert a question that takes an **argument** into one that takes a
**command**. Judge the gate on that outcome, not on "the changes merged". The outcome layer below sits
above the per-change acceptance criteria, with the proof for each. An outcome nobody can demonstrate is a
hope.

---

### Phase −1: seeing what a change breaks

**Outcome.** Any change to transcript resolution, or to an English artifact, is **named** (reader,
episode, field) by a command, before it reaches review.

**How you would know it failed.** The instruments never fire. An instrument that has only ever been green
is indistinguishable from no instrument. So the phase's real gate is **fault injection**, committed as a
test rather than performed once by hand:

| Injected regression | The instrument must name |
| --- | --- |
| a reader switched from `ANALYSIS` to `TIMELINE` | that reader's row, on the episodes that have both variants |
| the ad-free fallback deleted | every row on a corpus that predates the ad-free artifacts |
| `load_transcript` resolving its sidecar independently of its body | the both-sidecars test, by name |
| the GI loader fix reverted | the GI loader row, on exactly the ad-excised episodes |
| an unexpected key added to episode metadata | that key, in the allow-list violation |
| `pipeline_composition_version` moved | the hash, and which stage set moved it |

**Evidence this pays.** Writing the injection tests found a blind spot in the golden itself. The GI and KG
row recorded only `(ref, is_adfree)`, and when nothing resolves, the loader reports the *canonical*
relpath with `is_adfree=False`, byte-identical to a successful raw load. So deleting the ad-free fallback
moved five other readers' rows and left that one green. The row now also records whether text and
segments were actually loaded. A positive golden can be green, reviewed and blind; only injection says so.

**Proof procedure.** For each row above, apply the regression, run the instrument, confirm the named
output, and revert. The procedure is committed as negative tests (`monkeypatch` the regression in, assert
the probe output diverges from the committed golden).

---

### Phase 0: English is a stated fact

**Outcome.** Language is something the system **parsed, resolved and checked**, per episode, and an
episode in a language the pipeline cannot handle is **refused loudly** rather than mistranscribed quietly.

**Phase 0 is measured on English content.** It ships no non-English capability. Success is two things at
once, and the first is the stricter:

1. **The English corpus is unchanged**, outside a declared and reviewed allow-list. If everything else
   lands and English artifacts moved, the phase failed.
2. **The five silent hazards (§5.2) are closed.** Each converted from "fails quietly" to either "refuses
   loudly" or "cannot happen".

| Before | After | Proven by |
| --- | --- | --- |
| "the corpus is English", asserted | an audit naming every item's language **and its resolution source** | the corpus language audit's report |
| about ten sites can substitute `"en"` | one: the resolver's lowest-precedence default | the language-reader lint (`scripts/check/lint_language_readers.py`), run in CI, with a reviewed whitelist |
| a `de`-tagged feed is transcribed as English | refused, with the reason in the log and an incident record | the unsupported-language skip, observed on a real episode |
| a tier that cannot do the language sits in the chain | the DGX profiles hold on an outage and the local provider refuses non-`en` | `tests/unit/podcast_scraper/test_no_transcription_failover.py` |
| English artifacts drift unnoticed | an allow-list diff over a restored corpus | the allow-list test, run before and after the phase |

**How you would know it failed.** The audit comes back 100% `en` with every row resolving to
`profile_default`. That signature means the check measured the **configuration** instead of the corpus.
So the audit must run after the feed languages are backfilled, and it **asserts** that at least one row
resolved from `rss`, failing if none did (`make corpus-language-audit`).

**Fixtures are not evidence here.** Run the allow-list comparison and the audit against a restored real
corpus, not only the fixture corpora: a fixture measurement once caused a correct constant to be
reverted. Observe the end-to-end skip on one or two episodes.

---

### What neither phase claims

- **No non-English audio is transcribed.** Phase 0 makes an unsupported language *skip*; it does not make
  a supported one work.
- **No translation quality is established.** That is Gate V, and it is evidence rather than software.
- **Nothing changes for a user.** No badge, no filter, no language control. Those are v2 or Phase 3.
- **The real value is unmeasurable directly.** These phases reduce the cost of being wrong in Phase 2.
  The proxy is how many unknowns became measured facts: five hazards, one corpus language distribution,
  and one inventory of fifteen transcript readers.

## 4. What is built {#4-slice-plan}

Everything listed below is shipped. What is still open is measurement, not code; [Not yet
measured](#not-yet-measured) names it.

### Phase −1: instruments

- **One transcript resolver with two intents** (`workflow/transcript_resolution.py`, D-35).
  `analysis` tries `<base>.adfree.txt`, then `<base>.txt`. `timeline` tries `<base>.txt`, then
  `<base>.adfree.txt`. One precedence for both would desync the player from the audio, the drift
  `segments_view.py` exists to prevent. A committed golden records which file each reader resolves on
  the fixture corpus.
- **The English-artifact allow-list test** serializes the metadata and manifest shapes before and
  after a change and asserts `added_keys ⊆ ALLOWLIST`. It also asserts that
  `pipeline_composition_version` does not move for a reason other than a stage entering the graph. The
  hash covers the stages present (`processing_manifest.py`), and reprocess queries key on it.

### Phase 0: English as a declared language

No new models, no GPU, no visible chrome (D-11).

- **The feed's declared language is parsed and persisted** (`rss/parser.py`): `feed.language_raw`,
  `feed.language`, `feed.language_source`, and an episode-level `language` and `language_source`.
- **A one-off migration backfilled the language onto existing corpora**, per show, not per episode
  (`upgrade/migrations/m0021_backfill_feed_language.py`). The language is a property of the feed, so
  one fetch covers every episode under it.
- **Normalization is deliberately trivial** (`normalize_language_tag`, D-21): lowercase, primary
  subtag, `language_raw` kept as given. `resolve_episode_language` and the `config/languages.yaml`
  registry (D-29) resolve the language. The profile default goes through the same normalizer, which
  fixed `language: en-US` yielding `en-us`, a value that failed the `is_english` check.
- **A per-feed override** (`language:` on a feed entry, stored as `language_override`) corrects an odd
  tag at onboarding. `merge_feed_entry_into_config` makes the per-feed `Config` the run's `cfg`, so the
  override reaches every reader with no threading (D-9).
- **The corpus language audit** (`corpus_language_audit.py`, `make corpus-language-audit`) is read-only.
  It walks every feed and episode, resolves a language, and reports the distribution and every item
  that does not resolve to `en`, each with its resolution source.
- **Language is on the app API**: an additive episode-level `language` on the episode list and detail
  responses, and the podcast item's `language` serves the normalized feed tag instead of the run
  configuration.
- **One language reader.** The transcription call site passes the episode's resolved language
  (`languages.transcription_language`), the GPU-server provider stops reporting `"en"` for an
  auto-detected transcript, and `ml_provider` no longer falls back to `"en"`. The lint rule in §3.1
  enforces it, because the cloud providers and `ner.py` legitimately read `cfg.language`.
- **The local Whisper tier cannot rescue an outage** (D-22). The DGX Whisper is one multilingual model;
  you pass the language code. The local tier defaults to `base.en`, so as a fallback it would convert an
  outage into a plausible transcript of the wrong words. Two layers: the DGX profiles set
  `resilience_failure_strategy: hold`
  ([ADR-122](../adr/ADR-122-self-hosted-model-resilience-policy.md)), and the local provider refuses
  non-`en`. The chain in `transcription_fallback_providers` stays populated because a validator
  requires a non-DGX escape hatch. The local provider stays: it is the primary transcriber in the
  local, dev and air-gapped profiles.
- **An unsupported language is refused, visibly** (D-23). A feed whose language does not resolve, or
  resolves to a language that is not `enabled`, is not downloaded or processed. The reason is logged
  and recorded as a transcription incident (`UnsupportedLanguage`), and the episode status vocabulary
  does not change. The skip and the ability to see it are one change: a blind skip would add a silent
  failure to the phase whose purpose is removing them. It depends on the per-feed override and the
  audit, or a mis-tagged English feed would stop ingesting with no remedy.

### Phase 1: turns artifact

Translation units are sentence groups inside a turn, so the artifact has to exist. Its three consumers
are v2 ([turns consumers](MULTILINGUAL_ARC_V2.md#6-turns-consumers)).

- **The turns builder is supplied by an installed extension** (`stage_hooks.py`: `variant_turns`). Turns
  are the screenplay lines by construction, backchannels are flagged and not merged, and a builder
  failure raises instead of returning a plausible structure. The failure guarded against is a quote
  attributed to the wrong speaker with every stage reporting success.
- **One `turns.json` per variant, each anchored to its own text**
  (`workflow/episode_processor.py: _produce_transcript_sidecars`). The ad-free variant drops whole turns
  and renumbers from `t0000`, so a join across variants by `turn_id` would point at the wrong turn.
  The source variant's turns are written even when `save_adfree_transcript` is off; the two are gated
  independently. A non-screenplay transcript gets no artifact and says why (`not_a_diarized_screenplay`).
  The manifest gains `stages.turns` without moving `pipeline_composition_version` (D-39).

### Gate V: validation

- **Translation model availability and licences** were checked (§6.1).
- **A model was picked so the build could proceed**: `google/translategemma-12b-it`, recorded in
  [ADR-157](../adr/ADR-157-translation-model-and-serving.md) as a best bet, not a settled choice. It
  translated the Spanish test fixture correctly: speaker labels survived verbatim, and the English
  render carried two ad-pattern hits against zero on the Spanish source. Two design changes followed:
  the provider uses `/v1/completions` (the chat route is unusable), and titles needed a decision
  (the model renamed the show), made in D-42.
- **The non-English fixture run observed the transcript hazards** against an English control
  (§5.2). Two of the three predictions were wrong, in the same direction: ad excision no-ops on
  Spanish (0 patterns against 6), the sniff gate over-counts (98 entities against 65), and naming
  finds both real names but ships four phantom people past `_looks_like_person`. English NLP on
  non-English text is confidently wrong, not blind, which is why the guard below exists.
- **ASR on real non-English audio is still to be measured**, one run per language
  ([#2187](https://github.com/chipi/podcast_scraper/issues/2187), V.6b). Until that run, the
  non-English detector vocabulary is a starting vocabulary, not a measured one. The method and gates
  for a language's ASR check are in the [language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md).
- **The language decision is not a gate.** Which language to enable next follows the tier roadmap (D-29)
  and the cost measurement below.

### Phase 2: translation

There is no feature flag. `enabled` in `config/languages.yaml` is the gate (D-41). Deciding when a
translated episode becomes visible is deciding when you add the feed to your feed list (D-16).

- **A stage slot, in one seam.** `CANONICAL_STAGE_ORDER` gains `translation` between naming and
  summary. `workflow/translation_stage.py` decides and records at one seam inside
  `generate_episode_metadata`, which every transcript-producing path converges on. Outcomes:
  `skipped`, `pending`, `translated`, `failed`. A non-English episode that needs translating records
  `pending`: an unpaid debt, not a failure and not a success. Every episode in every language records
  the block (D-39), an English one with `ran=False`. The stage runs under `excluded_from_deadline()`,
  which pauses the deadline while the block runs, because a credit applied afterwards is too late for
  a translation longer than the deadline.
- **A translation provider with the same shape as `summarization`.** A `TranslationProvider` Protocol
  (`translation/base.py`), a factory (`translation/factory.py`), and `GemmaTranslateProvider`
  (`providers/vllm/translate_provider.py`) extending `OpenAICompatibleProvider`, so retries, the
  temperature and context self-healing and the per-request timeout bound are inherited. It has its own
  config namespace (`translate_*`) and telemetry identity (`gemma_translate`), so cost is attributed to
  the translator and not to `vllm`. The prompt lives in the prompt store
  (`prompts/shared/translation/translategemma_v1.j2`), and its SHA256 rides into every result's
  metadata. The prompt is the whole interface to the model, because vLLM strips TranslateGemma's
  structured content keys and the chat route returns HTTP 400. Each episode records its unit count and
  tokens, because cost alone is a measured zero on a local GPU. `MODEL_INPUT_TOKEN_LIMIT = 2048` is the
  budget unit packing works against.
- **Units, the ledger and the English render.** Turn-bounded unit packing (`translation/units.py`),
  per-episode batching and the completeness gate of RFC-124 §5.3. `<base>.translation.json` is the unit
  map. The English screenplay and segments are rendered through the existing formatter, one
  pseudo-segment per unit carrying `unit_id` and the source turn's voice fields. Failed-unit semantics
  and `pending` are in the ledger.
- **Ad-free base on English, and span-to-unit resolution.** The ad-free base is built on the English
  text with the existing machinery. `resolve_units_for_span` resolves through the English ad-free
  segments and `unit_id`, not the ad map, which cannot invert the ad-free transform (§9.1). It uses
  **overlap**, not containment, so a span that touches a label prefix or inter-turn whitespace still
  resolves. The English artifact set is written atomically, and a provenance mismatch is refused,
  including `excerpt != text[char_start:char_end]`, which catches a re-translation that a file hash
  alone would not.
- **Speaker labels bypass the translator, and naming stays before translation.** Labels are carried onto
  the English line verbatim and never enter a unit payload (D-24). Naming runs on the source
  transcript before translation (D-8, D-34).
- **Language-aware reprocess and invalidation.** `_produce_transcript_sidecars` has five call sites,
  including the transcript-cache hit; on a non-English episode each would write the identity ad-free
  artifact this design says never exists, so it is language-aware. Every path that changes the source
  explicitly invalidates the translated artifacts (`translation.json` and the cached prompt prefix),
  and there is a per-episode reprocess command. A repair that only re-derives from stored artifacts
  must not re-translate: that is the cheap repair path.
- **The segments API.** Additive `language`, `machine_translated` and `translation_model` on
  `SegmentsResponse`, and `translation_status` on episode detail (`server/schemas.py`). English is the
  default (D-38), and `?lang=` selects the source language as an explicit alternative.
- **Same-language retrieval through a keyword-only table.** `segments_nonen` has the English segment
  schema **minus `embedding`, plus `language`**, so a non-English chunk cannot reach a semantic result
  as a property of the storage, not of every query path remembering a filter. `LANCE_SCHEMA_VERSION`
  does not move, because a table was added rather than a column. `has_tier` makes its absence read as
  "no non-English content". One router serves both write paths, and `replace_segments` clears the tier
  on an English-only rebuild. The keyword leg reads the tier; the dense leg's tier list omits it by
  default. A filter naming a column the tier lacks skips the read rather than retrying unfiltered,
  which would leak rows past the filter. Language is the indexed text's, not the episode's: a
  translated episode's chunks are the English render and keep their vectors.
  **Not implemented, deliberately:** the dense-leg switch (D-14). There is no query corpus to measure
  against, and the asymmetry decides it: wrongly dropping the dense leg on an English query regresses
  the whole English corpus, while wrongly keeping it on a non-English one is dilution the keyword leg
  already covers. `search/query_language.py` records the signal so a measurement becomes possible,
  and `drop_dense_leg` is pinned `False`.
- **Cost and capacity**, measured on the deployed translation service on 2026-09-30. Latency over 174
  requests at concurrency 1: p50 5.6 s, p95 13.0 s per unit. Throughput 4.1 tokens per second at
  concurrency 1 against 5.0 at concurrency 4, so request parallelism buys almost nothing; the shared
  GPU is the constraint. **Unit size dominates:** 580 words took 141 s, 1,740 words timed out, and 4,060
  words silently returned its first sentence. About 133 sentences per real 47-turn episode puts a
  serial translation near 8 minutes at p50 and near 29 minutes at p95. Storage is about 104 KiB per
  episode, 4.9 times the source text. Measured with the translator sharing a GPU with another model
  server, so these are contention figures, not capacity.
- **Translation provenance on every claim.** The `translation` block (`translated`, `source_language`,
  `unit_ids`, `en_sha256`) is written into node `properties` through `resolve_units_for_span`, by every
  writer of `gi.json`: the artifact builder, `add_spoken_by_edges(replace=True)` and the GI repair.
- **English-only NLP cannot run on non-English text** (`languages_guard.py`). A guard at the naming and
  sniff-gate entry points refuses, or skips with a reason, when the text's resolved language is not
  `en`. It is defence in depth, and the failure it catches is silent: a skipped translation, a stage
  run out of order, or a reprocess with the wrong setting would feed Spanish to English NER, and the
  measured result (§5.2) is four phantom people, each minted as a person node with a `SPOKEN_BY` edge.
  A missing name is visible; a phantom person is not.
- **The first real translation, translation only**, ran against the translation service: 47 units, 0
  failed, 0 retries, every unit sentence-aligned; 3.4 minutes wall against the 8-minute prediction; the
  served-model check was on and passed; storage 4.4 times the source text against the predicted 4.9.
  Ad detection on the English render found 5 patterns against 0 on the Spanish source. The title
  decision held on first contact: the English title came back as the English original's title apart
  from a trailing period the model adds (`english_title` strips it). The three findings no test had
  caught are in §9.4.
- **The Phase 2 end-to-end run**, on the fixture feeds for five languages: 10 episodes, 430 units, 0
  failures, with the swap performed on disk, ad excision running on the translated English, and GI,
  KG and summary on the English body. The source-language chunk layer is covered by the integration
  suite and an end-to-end test that an episode is findable by searching in English and in its own
  language.

### Phase 3: surfaces

- **The transcript language control.** The transcript defaults to English, because the rest of the app
  is English. A small control in the transcripts panel switches to the original (D-25). It serves the
  **full-timeline** English text, not the ad-free analysis base, or it would desync from the audio
  wherever an ad was cut. The badge component is built for this control; its use as metadata
  decoration stays v2 (D-26).
- **Language lifecycle and rollback.** `enabled` gates **ingest and nothing else** (D-43). Withdrawal
  is `language_withdrawal.py` (`make withdraw-language`): it removes the language's search-index rows
  only, leaves the corpus untouched, and is undone by an ordinary reindex. Direct links and library
  entries keep playing.

### Not yet measured

- **The cross-model translation benchmark** has no recorded result in this repository, so the model
  pick in ADR-157 stays a best bet. It also needs the throughput re-measured on an idle GPU. The
  figures above are contention figures (see Cost and capacity above). It feeds the real cost-per-episode figure and the
  decision of how many languages to enable at once.
- **The keyword recall number** for non-English search. The integration suite covers findability; the
  recall figure is still owed.
- **Catalan** needs the gated TranslateGemma model card opened, or MiLMMT-46 chosen (§6.1).

## 5. Code facts this arc rests on

### 5.1 Findings that hold

| Finding | Evidence | Consequence |
| --- | --- | --- |
| **There is no stance-extraction stage, and deliberately none.** Stances are GI insights; Positions are read-time queries. | the CIL queries' `position_arc`; `enrichment/profile_sets.py`; the retirement of `stance_timeline`. A repo-wide word search for `stance` finds only comments. | A future gate would be a **read-path filter**, which is why v2 can add one retroactively over the existing corpus without re-extraction. |
| **`vector_embedding_model` is genuinely wired to the search index.** | `search/indexer.py` → `build_two_tier_index`; the query side reads the model recorded in the index (`hybrid_search.py`). | A future encoder swap is coherent. v1 changes no embedding model (D-14). |
| **`GiArtifact` forbids extra top-level keys**; `EvidenceSpan`, `SupportingQuote` and `SegmentsResponse` are plain models. | the GI contracts; `server/schemas.py`. | Additive data lives in node `properties`; API fields are safe to add. |
| **The ad-free identity hazard is real.** | the ad-region and ad-free transcript builders; `load_processing_transcript` sets `is_adfree=True` on file existence alone. | Translation precedes ad detection (D-3). With no segments `build_adfree_artifacts` returns `None`, so the identity artifact only appears for episodes with a segments sidecar. |
| **`adfree_transcript_relpath` composes `ep1.txt` → `ep1.adfree.txt`** unchanged for the English file. | `workflow/transcript_resolution.py` | No new path helper is needed. |
| **The diarization formatter's passthrough tuple can carry `unit_id`** through to both sidecars. | the formatter, `episode_processor.py` and the ad-free transcript builder dump segment dicts unchanged. | The span-to-unit chain (§9.1) is implementable. |
| **The per-feed override reaches the whole run.** | `rss/feeds_spec.py: merge_feed_entry_into_config` does `cfg.model_copy(update=...)`. | An override needs no threading. See §9.1 for the multi-feed singleton hazard. |

### 5.2 The silent hazards for non-English audio

Five. Each fails quietly rather than erroring. Hazards 4 and 5 were measured on a Spanish fixture
transcript; hazard 4 was confirmed and hazard 5 was falsified and rewritten below. Hazards 1, 2 and 3
are in the transcription tier. They are closed in code (the single language reader and the
outage-hold policy) and were verified by inspection; observation came with the onboarding of the first
languages.

**The first claim about speaker naming was wrong, and the truth is worse.** The claim was that
non-English naming *fails*: voices stay `SPEAKER_NN`, no `SPOKEN_BY` edge, zero position-bearing
insights. Measured through `detect_hosts_from_transcript_intro` with a real spaCy pipeline, against
corpus-shaped transcripts in both languages:

| | candidates | real people found | precision | noise surviving the filters |
| --- | --- | --- | --- | --- |
| English (control) | 3 | **2/2** | 67% | **none** |
| Spanish | 11 | **2/2** | **18%** | **4** |

**Recall is perfect in both.** A proper noun does not change across Latin-script languages, which is also
why D-24 skips transliteration. The names are found.

**Precision collapses, and the downstream filters make it worse rather than better.** The GI speaker check
`_looks_like_person` requires at least two tokens, which is exactly what Spanish function-word phrases
satisfy. On English it cleans perfectly. On Spanish four noise phrases survive it, such as a two-word
phrase of function words ("de la"). So the failure mode is not an absent name; it is a **phantom
person**. A noise phrase would be minted as a person node, carry a `SPOKEN_BY` edge and attach position
claims. That is harder to detect than silence, because every stage reports success.

The same measurement corrected two other predictions in the same direction: **English NLP on non-English
text is confidently wrong, not blind.** Hazard 5 (the sniff gate) over-counts 98 against 65 rather than
reading about 0, and naming over-produces 11 against 3. A threshold or filter tuned on English behaviour
is fed inflated noise in both cases.

The measurement had been read as an argument for running naming on the English text after translation, to
stop phantom people from existing at all. That design (D-34) was later reversed; the guard in
`languages_guard.py` is what keeps English-only naming from receiving non-English text.

1. **A tier that cannot transcribe the language is in the chain.** The local `whisper` tier's chain runs
   down to `tiny` for non-English and the local default is `base.en`. The DGX profiles hold on an outage
   and the provider is guarded against non-`en` (D-22).
2. **No per-episode language path existed.** Providers read run-global config when the argument is absent;
   the call site passed exactly that global; `sniff_gate.py` threaded it four more times. The single
   language reader (§4) replaced this.
3. **The GPU-server provider misreported the language.** The request omits `language` when it is `None`,
   so the server auto-detects and returns the detected value, which the client discarded and overwrote
   with `"en"`. A provenance lie, not a forced English transcription. The single language reader fixed
   it.
4. **Ad excision silently no-ops on non-English text.** Measured on the Spanish fixture, paired against an
   English control through the same functions:

   | | patterns firing | cut ranges | chars cut | identity copy |
   | --- | --- | --- | --- | --- |
   | English (control) | 6 | 3 | 999 (12.5%) | No |
   | **Spanish** | **0** | 0 | 0 | **Yes** |

   The mechanism is specific: every domain pattern needs an English verb before the URL (`visit`,
   `go to`, `check out`, `learn more at`) or ` slash ` after it. There is no bare-domain pattern, so a
   sponsor's `domain.com/podcast` appears verbatim in the Spanish text and nothing fires. The ad-free
   base is an identity copy marked `is_adfree: True` with all three sponsor reads intact. The design
   answer is to run the cut on the English render, built by `write_analysis_base` in
   `workflow/translation_stage.py`. The extension's ad cut has since gained a German row that runs on
   every text, but the design is unchanged.
5. **The sniff gate's entity count becomes meaningless on non-English, not zero.** An earlier claim said
   "on non-English that count is about 0". Measured, Spanish scores **higher** than English:

   | | entities counted | distinct |
   | --- | --- | --- |
   | English (control) | 65 | 10 |
   | **Spanish** | **98** | **54** |

   So the gate would keep the cheap transcript *more* readily, not less. English NER on Spanish
   hallucinates entities out of ordinary capitalised words and sentence fragments, against English's 10
   real ones, and it counted the diarization label `SPEAKER_01` as an entity. The gate is not blind, it is
   **confidently wrong**, and a threshold tuned on real English counts is compared against inflated noise.
   The sniff pass is off unless `dgx_whisper_sniff_model` is set (the default is empty).

### 5.3 Surfaces the arc touches

| Surface | Component | Used for |
| --- | --- | --- |
| Listener app episode list and toolbar | a single-select filter, a show selector and sort | v2 filter |
| Episode and show items in the listener app | episode and show rows, tiles and cards, the show page | v2 badge |
| Workbench shows library | the library views and filter bar | the language field, v2 badge and filter |
| Claim serialization | the app's insight and quote types, the GI contracts' `InsightSummary` and `SupportingQuote`, `hybrid_search._to_search_result`, `server/og/build.py`, snapshot exports | v2 labelling; every one dropped node properties, and snapshots are copies a read-time change cannot reach |
| Position surfaces | the CIL query helpers (nine entry points), `search/relational_queries.py: positions_of`, `enrichment/enrichers/topic_consensus.py` | v2 only; nothing in v1 filters these |

## 6. Model and ASR evidence

The model licences and language lists below were checked in September 2026. Third-party model cards and
terms change, so re-check them before you rely on them.

### 6.1 Translation model shortlist

| Model | HF id | Licence | `el` | `sr` | Verdict |
| --- | --- | --- | --- | --- | --- |
| TranslateGemma 27B / 12B / 4B | `google/translategemma-{27b,12b,4b}-it` | `gemma`: commercial use, no territorial carve-out | ? | ? | **Eligible.** 55 languages claimed; the list is nowhere public and **the model card is gated**, so a login settles it, or pick MiLMMT-46 which lists Catalan |
| MiLMMT-46-12B v1.0 | `xiaomi-research/MiLMMT-46-12B-v1.0` | `gemma` | ✅ | ❌ | Eligible; Serbian absent from its 46. Sizes 1B/4B/12B, no 27B |
| LMT-60-8B | `NiuTrans/LMT-60-8B` | **apache-2.0** | ✅ | ❌ | Eligible; Serbian absent from its 60. Self-described Chinese-English-centric |
| Qwen3-30B-A3B | already served | apache-2.0 | ? | **?** | Baseline and verification model; tier-1 coverage not separately checked |
| ~~Hunyuan-MT / HY-MT~~ | Tencent | Territory **excludes the EU**, UK, South Korea | n/a | n/a | **Excluded**, confirmed |
| ~~NLLB-200~~ | `facebook/nllb-200-3.3B` | **cc-by-nc-4.0** | ✅ | ✅ | **Excluded: non-commercial.** The only shortlisted model covering Serbian |

TranslateGemma's report confirms it was optimised with "an ensemble of reward models, including
MetricX-QE and AutoMQM". That is an argument for quality estimation later, and a caution that QE from the
same lineage would partly mark its own homework.

#### The deployed model: `google/translategemma-12b-it`

How it is served, the pinned revision and the memory sizing are in
[ADR-157](../adr/ADR-157-translation-model-and-serving.md) and
[ADR-155](../adr/ADR-155-pin-every-model-checkpoint.md). Four facts from deploying it matter to the
design.

**The model id is one word.** The real id is `google/translategemma-12b-it`, with no hyphen after
"translate"; `translate-gemma-…` returns 404. The repository is `gated: manual`, so the token's owner must
accept the terms. Before that, the Hugging Face API returns 200 on metadata and **403 on the files**, which
presents as a boot hang rather than an auth error.

**The memory fraction is of total, and covers weights plus KV cache.** vLLM's
`--gpu-memory-utilization` is a ceiling a stack may claim, not what it occupies. That is what lets the
translator share a GPU with another model server, and it is only knowable by measuring. A fraction that
leaves about 1 GiB for cache is an impossible configuration, and vLLM refuses it with
`No available memory for the cache blocks`.

**The served window is 4096 tokens, not 8192.** ADR-157 first recorded `max-model-len` 8192 and was
re-sized to 4096. The provider reads the served `max_model_len` from the endpoint
(`GemmaTranslateProvider.served_context_tokens`) and counts tokens through the server's tokenizer, rather
than trusting a document, because a request sized for the documented window was refused by the server.

**It translates well.** Spanish to English on the test fixture kept speaker labels verbatim, and the
English render carried two ad-pattern hits against zero on the Spanish source. Three consequences for
the design:

1. **Speaker labels survive verbatim.** Carrying the label onto the English line, never through the
   translator, is compatible with how the model behaves.
2. **The English render is ad-detectable.** Ad detection after translation is demonstrated end to end, not
   predicted (§5.2 hazard 4).
3. **It translates the show's title.** A show named in Spanish came back with an English name. Whether
   titles go through the translator had to be decided deliberately, because drifting into it would
   rename shows (D-42).

**API contract: the chat route is unusable.** `/v1/chat/completions` rejects even the exact structured
content the model's own `chat_template.jinja` documents
(`content=[{type, source_lang_code, target_lang_code, text}]`): vLLM transforms the content list before
the template sees it, and the template's `content | length != 1` guard then fires. The provider therefore
uses `/v1/completions` with the prompt rendered by the caller from
`prompts/shared/translation/translategemma_v1.j2`. The prompt is transcribed from the model's template and
must not be paraphrased: an omitted sentence ("Produce only the target-language translation, without any
additional explanations or commentary") made the model return commentary instead of a translation. The
language-name map the template uses lives in `chat_template.jinja` in the model snapshot; the client needs
the same mapping.

**What the provider refuses.** `reject_translation_output` refuses an output that is empty, carries model
commentary, offers numbered options instead of a translation, or is shorter than 25% of the input's
characters (`_MIN_OUTPUT_RATIO`). A refused unit is retried once. A unit over `MODEL_INPUT_TOKEN_LIMIT`
is never sent, because an oversized unit came back as a translation of its first sentence with
`finish_reason: stop`.

**Throughput.** 4.3 tokens per second (74 completion tokens in 17.1 s). Measured with the translator
sharing a GPU with another model server, so this is a contention figure, not capacity. At about
200 units per episode, translation is a material wall-time cost.

**Licence, re-confirmed against the accepted terms.** §4.3: *"Google claims no rights in Outputs you
generate using Gemma."* §1.5: *"For clarity, Outputs are not deemed Model Derivatives."* So §3.1's
distribution obligations (the `Notice` file, passing the agreement on, propagating §3.2) bind
redistribution of **weights**, which the pipeline never does, not publication of translated text. One
clause to keep in view: §1.2 counts "making Gemma or its functionality available as a hosted service via
API" as Distribution, which would matter only if the translator itself were exposed to users.

### 6.2 ASR evidence — Whisper FLEURS WER

**Source**: Whisper paper, Appendix D.2.4, **Table 13 "WER (%) on Fleurs"**, the **`large-v2`** row. Every
value below was verified against the table.
[FLEURS](../guides/GLOSSARY.md#fleurs) is a multilingual read-speech benchmark, and
[WER](../guides/GLOSSARY.md#wer) is word error rate, so lower is better.

**Caveats:** these are not large-v3 or turbo numbers (`large-v3` appears nowhere in the paper) and the
GPU-server model is `large-v3-turbo`, so treat this as a **conservative prior**. FLEURS is read speech and
real podcasts are worse. Bigger is not monotonically better: Serbian regressed from `large` 29.2 to
`large-v2` 33.9. Clusters A and B are complete; C is complete to 40%.

**Under 5%**: Spanish 3.0 · Italian 4.0 · English 4.2 · Portuguese 4.3 · German 4.5

**5–10%**: Japanese 5.3 · Polish 5.4 · Russian 5.6 · Dutch 6.7 · Indonesian 7.1 · Catalan 7.3 ·
**French 8.3** · Turkish 8.4 · Swedish 8.5 · Ukrainian 8.6 · Malay 8.7 · Norwegian 9.5 · Finnish 9.7

**Over 10%**: Vietnamese 10.3 · Thai 11.5 · Slovak 11.7 · **Greek 12.5** · Czech 13.3 ·
**Croatian 13.4** · Danish 13.8 · Tagalog 13.8 · Korean 14.3 · Romanian 14.4 · Bulgarian 14.6 ·
Chinese 14.7 · Galician 15.4 · Bosnian 15.7 · Arabic 16.0 · Macedonian 16.5 · Hungarian 17.0 ·
Tamil 17.5 · Hindi 21.5 · Estonian 21.9 · Urdu 22.6 · Latvian 23.1 · Slovenian 23.1 ·
Azerbaijani 23.4 · Hebrew 27.1 · Lithuanian 28.1 · Persian 32.9 · Welsh 33.0 · **Serbian 33.9** ·
Afrikaans 36.7 · Kannada 37.0 · Kazakh 37.7 · Icelandic 38.2 · Marathi 38.3 · Maori 38.5 ·
Swahili 39.3, then Armenian 44.6 and the remaining low-resource languages. Javanese is `nan`.

### 6.3 The language roadmap (D-29)

Three tiers, market-ordered. The registry was seeded with all of them listed and only `en` enabled.
`config/languages.yaml` now enables `en`, `es`, `it`, `pt`, `de` and `fr`.

**Tier 1, the focus.** Dutch 6.7 · German 4.5 · Italian 4.0 · Spanish 3.0 · Catalan 7.3 · French 8.3 ·
Portuguese 4.3 · Swedish 8.5 · Norwegian 9.5

Every one is under 10%, five under 5%, and English itself is 4.2, so Spanish, Italian, Portuguese and
German transcribe *better* than English does on this benchmark. There is no marginal language in the set.
**All of tier 1 is Latin script**, which is why no transliteration or aliasing is built (D-24), why the
person-name guard works unmodified, and why word-based unit packing is fine.

**Tier 2, Eastern Europe.** Russian 5.6 · Serbian 33.9 · Bulgarian 14.6 · Romanian 14.4

**Tier 3, Asia and the Middle East.** Korean 14.3 · Japanese 5.3 · Chinese 14.7 · Arabic 16.0 (MSA;
dialects worse)

**The tiers are not difficulty-ordered.** Russian (5.6) and Japanese (5.3) are technically easier than
Norwegian (9.5) and would be tier-1 grade if wanted sooner. Serbian (33.9) is the hardest language in all
three tiers by more than double the next one. Tiers 2 and 3 also introduce **non-Latin scripts**, which is
the trigger for the deferred transliteration and aliasing work (v2 doc §5). Tier 3 additionally breaks two
v1 assumptions: word-count unit packing is meaningless for Japanese, Korean and Chinese, and the
two-token person-name guard fails on a single-token CJK name. Both must be addressed before a tier-3
language is enabled.

**Two different language choices, and only one of them is technical.**

- **The exercise language is Spanish**, for building and debugging the pipeline **locally on fixtures**
  before any real feed is touched. It was chosen for convenience, not merit: the fixture generator
  (`tests/fixtures/scripts/transcripts_to_mp3.py`) drives macOS `say`, which ships Spanish voices; the WER
  is the lowest in tier 1; and every candidate model covers it. This is a test harness, not a product
  decision.
- **The first production language is a product decision, made on content value.** A low error rate makes
  a language *easy to process*, not *worth having in the corpus*. The question is whether there are shows
  that add source divergence, and that is judged by listening, not by a benchmark. Tier 1 sets the
  technical floor; which member goes first does not follow from the numbers.

**Fixtures come first, and that is a sequencing commitment.** Work the whole pipeline out locally against
generated non-English fixtures (transcription, naming, turns, translation, ad removal on English, summary,
GI) and only then point it at a real feed. Every silent hazard in §5.2 is then observed on content you
control before a single production episode is at stake.

**Model coverage across tier 1 is uniform except Catalan.** MiLMMT-46-12B lists it, LMT-60-8B does not,
and TranslateGemma's list is behind a gated card. If Catalan is genuinely in the initial set, that narrows
the choice (D-27).

## 7. Design decisions

A row that begins "Superseded" records a decision that a later one replaced, with the reason. Rows
marked "see below" are explained in full after the table.

| # | Decision | Why |
| --- | --- | --- |
| D-1 | Translate once, to English; analyze English | Every downstream layer stays single-path |
| D-2 | Source is canonical, English is derived. **Superseded** for file naming: D-44 made the English text the file with no language suffix and kept the source as `<base>.<lang>.*`, because every generic reader opens the canonical file and English is what the app shows | The record of what was said is kept |
| D-3 | **Translation precedes ad detection**; the ad-free base is built on English | The ad patterns are English, so detecting on the source gives an identity ad-free base that feeds sponsor reads to GI. It also collapses two translation passes into one |
| D-4 | Analysis reads English through **one** resolver, and routing every reader to it is part of the work | The first plan said the resolver already existed; that was only its docstring (§9.1) |
| D-5 | **Superseded:** a read-time Positions gate in v1. D-37 replaced it, because a gate whose only possible v1 behaviour is to hide every translated claim forever spends GPU time on data nobody can see | The gate belongs with the verifier that can release it, so both are v2. The nine-surface list and the two-predicate design are kept in the v2 notes |
| D-6 | **Quality estimation is out of v1** | Calibrating needs a translated corpus, which exists only once v1 runs. v2 doc §4 |
| D-7 | Defer, don't substitute, when the translation model is unavailable | A model swap invalidates the evidence the language was enabled on |
| D-8 | Speaker labels bypass the translator, and **naming stays before translation** | The label half is D-24. The order half stands after D-34 was built and reversed: naming runs on the source transcript before translation |
| D-9 | The language override is a feeds-spec key | It needs a model field **and** an allow-list entry, and it reaches the whole run through `model_copy` |
| D-10 | **Phase 0 ships before Gate V**, on its own | A correctness fix on the existing corpus, and the model benchmark depends on it |
| D-11 | The badge and the filter are **v2**, shipping together | A language chip was deleted while the corpus was monolingual; that reasoning ends when a second language arrives. v1 delivers the data, not the chrome |
| D-12 | The language filter is its own control, not an option inside the played/downloaded filter | The dimensions are orthogonal |
| D-13 | **Superseded:** demoting Serbian. D-29 replaced it by placing Serbian in tier 2, because the demotion rested on a Cyrillic-referenced `large-v2` number and two language lists, and skipped three checks costing about a day (§6.3) | A demotion should rest on measurement |
| D-14 | **Same-language retrieval only, through a separate keyword-only table.** No embedding model changes | A vector-less row cannot surface in a semantic result, which a row tag plus a filter cannot guarantee, and a zero vector would outrank most real results. The existing table stays untouched, which avoids the stale-index outage a column addition forces. Cross-lingual semantics is v2 |
| D-15 | **Superseded:** an analysis of the blast radius of an embedding-model change. D-14 made it moot because v1 changes no embedding model | The findings are kept in v2 doc §7 |
| D-16 | **Superseded:** a flag that gates the pipeline, with visibility controlled per episode. Visibility is now controlled by when you add the feed to your feed list | Many modules walk the corpus independently and the indexer walks metadata directly, so a catalog filter would not stop search, MCP or the digest. A separate corpus root was rejected: one corpus, no split |
| D-17 | **Superseded:** labelling and gating in Phase 2. D-36 and D-37 replaced it | See D-36 and D-37 |
| D-18 | Decisions graduate to **ADRs** as they are implemented | The engineering process puts decisions in ADRs. ADR-157 is the first |
| D-19 | **Translation runs after transcription, diarization and naming, before summary**, in **one** seam inside `generate_episode_metadata` | Summary output feeds GI topic labels and KG topics, so translating later gives English insights on source-language topics and fragments cross-episode identity. One seam covers ASR, cache hits, direct downloads, publisher transcripts and every reprocess cascade |
| D-20 | **An LLM judge replaces a native-speaker reviewer**, validated by fault injection | A native-speaker reviewer would gate the phases with no owner and no protocol. The protocol and its three trust rules are in v2 doc §9; they apply to the model pick |
| D-21 | **The normalizer is trivial, and odd input is an onboarding task** | Lowercase, primary subtag, keep `language_raw`. Feeds are onboarded a couple of episodes at a time, so a person inspects every one; a defensive branch for input that process never passes is machinery for nothing. The per-feed override is where a wrong tag gets corrected |
| D-22 | **The local Whisper tier cannot rescue a DGX outage.** The DGX profiles hold (`resilience_failure_strategy: hold`), and the local provider refuses non-`en` | The DGX Whisper is one multilingual model; you pass the language code. The local tier defaults to `base.en`. The first plan removed `whisper` from the profiles' chains; the shipped design keeps the chain populated, because a validator requires a non-DGX escape hatch, and makes it inert with `hold` |
| D-23 | **No change to the episode status `Literal`** | `status="skipped"` plus a reason for an unsupported language, `status="failed"` plus a reason for a transcription failure. `translation_pending` is a translation-stage outcome in the ledger, not an episode status |
| D-24 | **No transliteration and no alias minting. Speaker labels are carried verbatim** | Every tier-1 language is Latin script and a person's name is usually the identical string across them. Labels bypass the translation model, which would rename the same person inconsistently between units. Revisit when a non-Latin-script tier is enabled (v2 doc §5) |
| D-25 | **The transcript defaults to English, with a control to switch to the original** | The rest of the app is English. The control is in the transcripts panel and ships in v1. It serves the full-timeline English, not the ad-free analysis base |
| D-26 | **`LanguageBadge` is built in v1 as the transcript control; badges as metadata decoration stay v2** | A badge on every show in a monolingual corpus is noise; a control where there is a real language choice is functional |
| D-27 | **One translation model, chosen for breadth and for running reliably; the comparison is v2** | v1 needs a model good enough across tier 1, not the proven best of five on six axes. Serbian is not a selection criterion. Catalan is the only tier-1 language where candidates differ |
| D-28 | **Gemma's terms impose nothing on outputs** | The terms say Google claims no rights in Outputs. Pass-on applies only to redistributing the model or a derivative, which the pipeline does not do. Licence is not a differentiator: pick on quality and whether it runs. GDPR is not a multilingual question either: the corpus already holds attributed statements by named people, and it needs its own legal review |
| D-29 | **Language roadmap in three tiers**, seeded into the registry with only `en` enabled (`en`, `es`, `it`, `pt`, `de` and `fr` are enabled now) | §6.3 gives the tiers and the WER behind them. All of tier 1 is Latin script, which is why D-24 holds |
| D-30 | **Keyword recall through the English tokenizer is accepted, measured on the pilot** | The search index applies English stemming, stop-words and accent folding to every language. For tier 1 that costs some recall while accent folding helps. A per-language index table is worth building only if a heavily inflected tier-2 language is enabled |
| D-31 | **Translation runs as its own OpenAI-compatible service, and the first pick is TranslateGemma-12B** | A dedicated vLLM server, separate from the Whisper and diarization services, reusable as translation infrastructure. The size is a quality-per-throughput choice: on WMT24++ the 12B scores MetricX 3.60 and Comet22 83.5 against the 27B's 3.09 and 84.4, while the 4B to 12B step is 1.72 and 3.4. The 12B also beats base Gemma-3-27B (4.04). A 27B, or an FP8 27B, stays open |
| D-32 | **Units are the translation context; sentences are the alignment atom** | See below |
| D-33 | **Units carry a content key, and translations are remembered** | See below |
| D-34 | **Superseded:** speaker naming on the English render after translation. Naming runs on the source transcript before translation (D-8) | See below |
| D-35 | **The transcript resolver carries a `purpose`, not one precedence** | `analysis` wants the ad-free text; `timeline` (the player, the viewer transcript route, the segments view) wants the full-timeline text. One precedence would desync the player from the audio |
| D-36 | **Translated quotes are labelled "Translated from <language>" in the listener app** | See below |
| D-37 | **A translated episode has full standing on every surface, exactly as an English one** | The pipeline believes the translation. No gating, no per-surface split, no fail-closed behaviour. Quality is what v2 is about, and hiding output is not a substitute for it |
| D-38 | **English is the default transcript language on every surface, including the player** | When a translation exists, both resolver purposes read English, because the English text is the canonical file (D-44). A Spanish episode plays Spanish audio with English text, the same single-path promise as D-1. The source stays at `<base>.<lang>.*`, and `?lang=` exposes it |
| D-39 | **One pipeline for every language** | See below |
| D-40 | **No stage overwrites another stage's output: the pre-naming render is kept as `<base>.anon.txt`** | See below |
| D-41 | **There is no `multilingual_ingest` flag; `enabled` in `config/languages.yaml` is the gate** | See below |
| D-42 | **The show's name, description and category are translated once per feed; the episode title and description are translated for every non-English episode** | See below |
| D-43 | **`enabled` gates ingest and nothing else; withdrawing a published language is a separate command** | See below |
| D-44 | **English is the file with no language suffix, swapped in all or nothing; the source moves to `<base>.<lang>.*`** | See below |

### 7.1 Decisions that need more than a row

**D-32: units and sentences.** A block of about 120 words cannot also be a subtitle cue or an
ad-excision atom. The ad-free builder drops any segment overlapping an excised range, so unit-sized
segments would discard up to about 45 s of real speech per ad boundary, and a 120-word cue is a
paragraph. The unit has numbered sentences in and numbered output of equal length, with a retry and a
fallback. This is the one thing v1 cannot cheaply reverse: changing granularity later re-translates the
corpus.

**D-33: the translation memory.** A memory is keyed by `(source_language, src_text)`: a content-hash key
beside the ordinal `unit_id`. `model@revision` is deliberately not in the key. Keying on the model would
mean that changing the `translate_model` string invalidates the whole memory, so the next relabel of any
translated show would silently re-translate everything. The goal that no text is attributed to a model
that did not produce it is met by recording the model and prompt hash **per unit**: a mixed artifact
reports both, and `build_provenance_block` lists both on a claim that spans them. Re-translating after
an upgrade is an explicit operation: `pipeline_stage=translate_only --fresh-translation`. With the memory
a relabel or re-render costs zero GPU; without it every naming repair on a translated show pays for a
full re-translation.

**D-34: naming after translation, and why it was reversed.** The naming cue matchers and NER are
English, and the one language-agnostic layer is closed-list, so a non-English feed's voices would stay
`SPEAKER_01`: no `SPOKEN_BY` edge and zero position-bearing insights. The design diarized anonymously,
translated, ran the English matchers on the English text and re-rendered both transcripts, cheap only
because of D-33. Moving naming later does not merge turns (coalescing is by equal adjacent labels, so
only prefix lengths and offsets change, never unit text). It was reversed because naming anonymous
non-English voices from the English render is unsolved, and a translated episode that came from ASR
stayed `SPEAKER_NN`. The title point survives: the roster reads the episode's English title, so the
title is translated (D-42).

**D-36: the translated-from label.** The first design showed no marker, so the listener saw one simple
thing with no doubt attached, and a listener could not tell a translated quote from a native-English one.
That matters most for quotes, which can be passed on as somebody's words. The listener app now labels a
translated quote "Translated from <language>" in its briefs, recap quote, moments and topic takes
(`translated_from` on the quote, insight and moment types). Captures store the language they were made
with and keep the label in saved items, share cards, the episode-notes document and the note-app export.
Search and MCP still carry no marker; the page a result opens carries it. Provenance is written on every
claim, so the label needs no reprocessing.

**D-39: one pipeline for every language.** ASR, diarization, naming, translation, summary, GI and KG run
for every episode whatever its language. There is no per-language stage set: a stage that finds nothing
to do on an episode **records** that it found nothing, so `pipeline_composition_version` describes the
code, never the content. The multilingual work is therefore about the hard-coded English assumptions
inside individual stages, which §5.2 measured. An earlier version gave an English episode no translation
block so its composition hash would not move; that made two episodes off the same commit hash
differently because one was Spanish, and it was reversed. One exception stands: `turns` is deliberately
absent from `CANONICAL_STAGE_ORDER`, so adding that stage did not move the hash. The reason is stated at
the exclusion in `processing_manifest.py`: `turns.json` is a structural view of an artifact, not a step
in the graph, and the reasoning expires when something reads it. The exception is identical for every
language, and `test_a_stage_outside_the_canonical_order_cannot_move_the_hash` pins it.

**D-40: the pre-naming render.** The pre-naming render is the only human-readable view of what the
pipeline saw before it decided who was speaking, the first thing anyone debugging a naming failure
wants. It is reconstructible from the `speaker` field of `.segments.json` (the frozen voice id, which
naming never touches), so keeping it is cheapness and clarity, not recoverability. The extension writes
it once, at diarization time (`stage_hooks.AnonTranscript`), and never rewrites it; without an extension
none is written. `.txt` keeps its meaning, the canonical named source transcript. Separately, the
`en_sha256` of the provenance block hashes the label-free translation units in `translation.json`, not
the named English render, or re-running naming would invalidate the provenance on every claim for a
reason unrelated to the translation. Translation units are label-free by construction (D-24).

**D-41: no `multilingual_ingest` flag.** Multilingual ingest is a core capability, and what is gated is
which languages are materially supported, per language, so quality can be driven one language at a time.
`decide_translation` is reached only for an episode that is non-English and past the unsupported-language
gate, which means its language is `enabled: true`. Of the four combinations of (enabled, flag), two never
consult the flag and one is the working case. The fourth, enabled with the flag off, is an approved
non-English episode with a transcript and no intelligence layer, because the completeness gate then
blocks summary, GI and KG. That is exactly what a failed translation produces, so the flag's only
unique contribution was a way to reproduce a failure state deliberately. Its one real effect was a
defect: with a default of `false` and no committed profile setting it, Phase 2 could not run from any
profile that wired the translator endpoint. What remains beside `enabled` is a deployment fact:
`is_translation_configured` asks whether a translator endpoint exists, and a language enabled with no
translator is a misconfiguration, recorded as `translator_not_configured`.

**D-42: titles and show texts.** The first decision was that the episode title is translated and the
show name is not. The model turned a Spanish show name into an English one, and a show's name is its
identity: renaming changes what the feed is on every surface, in search and in a listener's saved
library. The decision now is that the app is English and a show's identity is its feed id, not its name,
so a non-English show is served under an English name, description and category with the source kept
beside each. They are translated once per feed per run, before the episodes, into
`feeds/<feed>/show.translation.json` (one writer, so concurrent episodes cannot give a show two
names). Each carries the hash of its source, and a text that failed is sent again on the next run. A
category maps to Apple's category list when it can. The transcript body keeps the show's name as spoken
unless `translation_protect_names` is on. Episode titles and descriptions go into
`<base>.translation.json` as `title_en` and `description_en`. They are best effort and not part of the
completeness gate (a failed title cannot make a complete episode read as `failed`), and fall back to
the source text on failure. An English description is used only when every link, address and handle of
the source survived (`translation/english.py`). When the transcript cannot be translated (no diarized
screenplay, no transcript), the title and description are still translated and the ledger status is
`skipped` with a `skip_reason`.

**D-43: `enabled` gates ingest only.** Disabling a language that already has episodes stops new ones
arriving and leaves the existing ones fully served. A one-line YAML edit must not silently change what
listeners can see: `enabled: false` has no confirmation step and no log line, so a typo's blast radius
would be a content outage discovered later. Filtering reads by language would break D-39 by putting a
language branch into search, the rails, recommendations and the API. Rollback is a deliberate
maintenance action with a blast radius, so it gets a command with a dry run and a stated reversal.
Withdrawal lives in `language_withdrawal.py`: it removes the language's episode rows from the search
index only, leaves the corpus untouched, and is undone by an ordinary reindex, so there is no
`withdrawn` flag for the rest of the system to learn. It refuses `en` and refuses a tag the registry
never declared, because reporting "nothing to withdraw" for a typo would be its worst outcome. Stated
limit: episodes stop appearing in search, the rails and recommendations, but a saved link or library
entry still resolves and plays. Making a language completely unreachable is a corpus deletion, which is
irreversible and out of scope.

**D-44: the English file has no suffix.** Every generic reader opens the canonical file with no status
check, and English is the default for the player (D-38), so a partial English render would be consumed
as if it were whole. The English render is swapped into `<base>.txt` and `<base>.segments.json`
atomically, and only when **every** unit succeeded; the threshold is zero failed units, not a
percentage, because one dropped unit can be the pivot an episode turns on. The source body moves to
`<base>.<lang>.txt` and `<base>.<lang>.segments.json`. The swap having happened is the completeness
signal (`translation_swap_happened`). A failed unit leaves the canonical file as the source, and the
ledger records which units failed, the resume state a repair reads. The resolver then needs no English
head. This replaced a first layout that wrote the render beside the source as `<base>.en.txt`.

## 8. Open questions

**None.** The last one, whether the Positions gate should be fail-closed everywhere or split by surface,
dissolved when the gate left v1 entirely (D-5, D-37).

Two questions dissolved rather than being answered: the non-diarized-episode category does not exist
(diarization is a mandatory core stage with a strict validator), and there is no local-transcription-tier
question once that tier cannot rescue an outage.

## 9. Design changes since the first plan

What changed after the first design, and why. Decisions go in §7, code facts in §5, and anything
deferred in [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md).

### 9.1 Corrections to what the first plan assumed about the code

The recurring mistake was asserting completeness or behaviour from a partial search: verifying a reader
and assuming its writer, or listing what turned up and calling the list complete.

- **`load_processing_transcript` was not the single resolver all NLP consumers use.** That was a
  docstring, not a fact. It had two callers and nine or more independent resolvers, so "consumers change
  nothing" (D-4) was false. Routing every reader through one resolver became part of the work.
- **The RSS `<language>` tag was never parsed.** `feed.language` was the run configuration written back
  out, so `_feed_language` read config and the app's podcast `language` served `"en"` by construction. A
  badge would have shown configuration, the audit would have been a tautology, and `en-US` to `en`
  had no input. An episode-level language field existed (`TranscriptInfo.language`), but it also came
  from config.
- **Model selection happens once at provider init.** In a multi-feed batch the ML singleton is held
  across feeds, so feed 1's model persists and feed 2's language is silently ignored.
- **The ad map cannot invert the ad-free transform.** The error does not come from "one label per
  excised range": it appears even when a range removes a whole line cleanly, because newly adjacent
  same-speaker turns coalesce and their labels vanish. The fix resolves through segments and `unit_id`,
  using overlap rather than containment.
- **"Naming cannot move after translation" was wrong, and then the move was reversed.** Labels are baked
  into the `.txt` at write time, but that is a reason to keep the anonymous render and re-render after
  naming (D-40), not a reason naming cannot move. The move itself (D-34) was then built and reversed:
  naming runs on the source transcript before translation, because naming anonymous non-English voices
  from the English render is unsolved.
- **The embedding-model containment was right by accident.** `gi_embedding_model` is read by nothing in
  GI; GI, the bridge, CIL identity, KG topic clustering, `hybrid_search` and `query_router` all hardcode
  MiniLM, and `insight_clusters.json` would not follow a config change. This is moot while no embedding
  model changes and load-bearing whenever a swap happens (v2 doc §7).
- **Translation verification's code mechanics were misdescribed in three places.** `surfaceable` is set
  by `_apply_voice_flags`, not `_apply_route_and_tag`. `position_arc`'s predicate is a SPOKEN_BY-supported
  quote intersected with `ABOUT` and `insight_type == "claim"`; it never reads `surfaceable` or
  `speaker_id`, and that type filter is a default a caller can drop. There are no KG evidence spans at all.
- **The list of Positions surfaces was incomplete twice.** It is nine, one of which is write-time. The
  enumeration belongs to v2's gate.
- **Smaller corrections.** The `ner.py` gate selects the default NER model and is not a gate on NER, and
  the cloud providers never substitute `"en"`, so there was nothing to remove there. Language lists in
  §6.1 were overstated where a cell was unknown: "Greek is covered by every eligible model" and "Serbian
  by none" both rested on a `?`.

### 9.2 How the scope changed

- **v1 was trimmed against one test:** v1 is a working pipeline and product end to end; v2 is translation
  quality and fine edges. That moved quality estimation, source verification and the review worklist,
  the badge and the language filter, all three turns consumers, and cross-lingual semantic retrieval to
  [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md). The native-speaker reviewer was replaced by an LLM judge
  validated by fault injection (D-20), which removed the arc's only human dependency.
- **The trust apparatus left v1** (D-36, D-37): the pipeline believes the translation. A v1 read-time
  gate would only ever have hidden every translated claim, because nothing in v1 could verify and
  therefore nothing could release. That meant paying for translation and extraction to produce data
  nobody could see (D-5, D-17). The cost: without the translated-from label a listener cannot tell a
  translated quote from a native-English one, which is why the listener app now carries the label
  (D-36).
- **The plan's shape changed in three places.** (1) Speaker naming on non-English was unassessed and
  decides whether the product works at all (§5.2). (2) The unit of about 120 words was the wrong atom
  for subtitle cues and ad excision, so sentences became the alignment atom (D-32), the one thing v1
  cannot cheaply reverse. (3) One resolver, as first written, would desync the player, so it carries a
  `purpose` (D-35). The translation memory (D-33) makes relabels free. The plan gained Phase −1 for the
  resolver refactor and the allow-list test.
- **Two facts in the plan were wrong.** A claim that a 27B model would not share a GPU with the summary
  model was wrong, and the served model is FP4 rather than bf16. The ad-excision gap was split out as
  its own defect rather than arc scope.

### 9.3 What the translator does wrong while reporting success

Measured against TranslateGemma on the self-hosted GPU server (174 requests over 47 turn-bounded units
of a Spanish fixture transcript plus 11 deliberate outliers; two passes at concurrency 1 and one at 4,
2026-09-29). The resilience design had been aimed at failures that announce themselves. Those are almost
absent: 1 of 58 units hard-failed (a 1,740-word unit, timeout, deterministic). What threatens the corpus
is output that comes back `finish_reason: stop`, non-empty, and wrong:

- **A 4,060-word unit translated its first sentence and stopped.** 4,800 prompt tokens in, 32 completion
  tokens out, `stop`, identical across three passes. 99.3% of the content was gone and reported as
  success. A `finish_reason == "length"` guard does not catch this.
- **The model breaks character and emits translator commentary.** A 22-word unit returned a list of
  translation options, 366 tokens, on three passes. That text would land in the English render as though
  somebody had spoken it. 1 of 47 real units (2.1%).
- **Content-free units elicit a chat reply.** Punctuation-only units and a filler such as "Mmm." returned
  a reply addressed to the user instead of a translation.
- **No echoes, no HTTP 400s, no truncation at `max_tokens`** in 174 requests.
- **Temperature 0 is not deterministic:** 5 of 57 units (8.8%) differed between identical requests,
  slightly but really. `en_sha256` cannot be a reproducibility check, and a retry of an identical
  request can succeed.

**Consequence for the resilience design.** The two-class split stands, but the emphasis inverts. The work
is output validation (`reject_translation_output`: commentary, option lists, a length floor), a size cap at
unit packing taken from a token budget (the longest real turn was 41 words, so turn boundaries alone do
not bound it), and the completeness gate of RFC-124 §5.3 so a flagged unit cannot reach summary, GI and
KG. Latency: p50 5.6 s, p95 13.7 s, p99 92 s per unit at concurrency 1; 4.8 tokens per second at
concurrency 1 against 5.2 at concurrency 4. Measured with the translator sharing a GPU with another
model server, so these are contention figures, not capacity.

### 9.4 The first real translation end to end, and three findings no test had

47 units against the translation service, translation only. Everything the design predicted held. What
the run found:

1. **Naming silently skipped, and the episode was left with anonymous labels.** `run_translation_stage`
   took a `feed_language` argument and the naming stage did not, so naming could only see the feed's tag
   through `cfg.feed_declared_language`. The run passed the tag to translation only, and got
   `translated, source_language=es (rss), english_ready=True` beside `not_deferred, voices=0`: a complete
   English set with no guest, no `SPOKEN_BY` edge and no position-bearing insights, silent because
   `not_deferred` is a legitimate state. Both stages now resolve through `resolve_config_language` from the
   same inputs, and a test asserts they agree on every shape. One question answered through two channels
   had bitten the arc before: `transcription_language` against the metadata writer.
2. **The model translates the show name inside the transcript body.** A show with a Spanish name came back
   with an English name twice in the body. Title translation governs the title field, but the name spoken
   inside an episode goes through the translator like any other words, and GI and KG read the body, so an
   Organization or Topic node could be created for a name nobody uses. The shipped answer is a
   do-not-translate list seeded from the feed title, `translation_protect_names`, which is off by default
   because protecting more than the show title was a net loss when measured (see the onboarding guide).
3. **Terminology drifts across units, because each unit is translated independently.** The same Spanish
   noun phrase came back as two different English phrases in one episode. This is inherent to
   turn-bounded units with no cross-unit context (RFC-124 §5.1 chose the unit as the translation
   *context* to bound cost), and it is a quality effect rather than a defect. It can make an entity
   resolve to two Topic nodes, so it belongs in v2's quality work. `translation_context_sentences` adds
   neighbouring sentences as context and is off by default.

### 9.5 Changes after v1

- **The deadline credit exists.** An early version described a credit that was never implemented, so a
  long translation counted toward "METADATA GENERATION OVERRAN". The stage now runs under
  `excluded_from_deadline()` (`utils/timeout.py`), which pauses the deadline while the block runs, for
  the episode stage and the show-texts step.
- **Naming order.** The reversal of D-34 means naming runs before translation (D-8).
- **Translation covers metadata.** The title and description of every non-English episode, and the show's
  name, description and category (D-42). The stage's run summary records each text's outcome as
  `metadata_texts`.
- **The English render keeps each source turn's voice fields** (`speaker`, `speaker_role`, `voice_type`),
  so every reader of the English segments sees a typed voice (`translation/artifacts.py`).
- **Ad cut languages.** The extension's ad cut now also runs a German row on every text. The English-render
  approach of §5.2 hazard 4 is unchanged.
- **Registry.** `es`, `it`, `pt`, `de` and `fr` are enabled in `config/languages.yaml`.
- **Open measurements:** the cross-model translation benchmark, the keyword recall number, and the
  detector vocabularies for non-English text, which run only on source text and so are readiness
  measurements, not live-path ones.
