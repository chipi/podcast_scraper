# Multilingual ingest: arc notes (v1)

This page is the design record of the multilingual arc: how the pipeline ingests a non-English show,
keeps what was said as the canonical record, and derives an English layer that every intelligence stage
reads. It is for contributors who change language handling, the translation stage, or any stage that
reads a transcript. At the end you know the current behaviour, the phase and slice plan, the code facts
the design rests on, and the decisions with the ones that were later superseded marked in place.

[PRD-047](../prd/PRD-047-multilingual-ingest.md) says what the product needs, and
[RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) owns the translation design.

- **Arc**: multilingual ingest (source-language capture, English-normalized intelligence)
- **Scope**: v1 only, a working pipeline and product end to end. Everything deferred lives in
  [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md), with its slices and the reason it was deferred.
  Nothing was dropped.
- **Status**: v1 is shipped. This page is the design record; the file layout in §1 is the shipped one.
- **Documents**: [PRD-047](../prd/PRD-047-multilingual-ingest.md) ·
  [RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) ·
  [the language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md)

## Current behaviour

Read this section first. The sections below keep the design history, including decisions that were later
amended or superseded; each such decision is marked where it appears.

- **What is translated.** The transcript, with each source turn's voice fields (`speaker`,
  `speaker_role`, `voice_type`) carried onto the English segments
  (`translation/artifacts.py`). The title and description of every non-English episode
  (`title_en`, `description_en` in `<base>.translation.json`, each with a hash of its source so an
  unchanged text is not translated again). The show's name, description and category, once per feed, into
  `feeds/<feed>/show.translation.json` (`translation/show_texts.py`).
- **What stays as spoken.** Inside the transcript the show's name stays as spoken unless
  `translation_protect_names` is on (default `false`).
- **Stage order.** ASR, diarization, naming, translation, summary, GI, KG
  (`workflow/processing_manifest.py: CANONICAL_STAGE_ORDER`). Naming runs on the source transcript, before
  translation. `translate_only` re-runs naming on the source first (`cli.py`, `--pipeline-stage`).
- **Public alone does not translate a transcript.** The stage needs an installed extension that supplies
  the `screenplay` and `speaker_turns` stage hooks (`workflow/translation_stage.py`,
  `translation/artifacts.py`). Without them the stage records the episode as `skipped` with the reason
  `not_a_diarized_screenplay`, and only the title and description are translated.
- **Deadline.** Translation time does not count toward the metadata-generation deadline: the stage runs
  under `excluded_from_deadline()` (`utils/timeout.py`).
- **Which languages ingest.** `enabled` in `config/languages.yaml` is the only gate. The registry lists
  every roadmap language; `en`, `es`, `it`, `pt`, `de` and `fr` are enabled.
- **Local Whisper on an outage.** The DGX profiles set `resilience_failure_strategy: hold`, so the
  chain in `transcription_fallback_providers` is never traversed on an outage, and the local `whisper`
  provider refuses a non-English request (`providers/ml/ml_provider.py: _guard_supported_languages`).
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
> transcript builders, and grounded insights (GI). An installed extension provides them through
> `Extension.pipeline_hooks` ([ADR-168](../adr/ADR-168-installed-extensions.md)). Sections below that
> describe those stages, and the listener-app surfaces named in §5.3, describe a downstream build.
> Counts, issue numbers and `file:line` citations in the design sections are a record of when they were
> written, not a live index.

---

## 1. The arc in one page

The corpus was English-only by configuration, not by architecture. The bet is that you can ingest a
non-English show, keep **what was actually said** as the canonical record, and derive an English layer
that every existing intelligence stage reads without a per-language fork.

> **Shipped layout (differs from the sketch in the original design).** English is the canonical
> transcript and carries no language suffix. When translation runs, it swaps the English text into
> `ep1.txt` and the source-language body moves to `<base>.<lang>.*` (for example `ep1.es.txt`). The code
> that names these files is `translation/artifacts.py` (D-44). The `.en.` names in the older design text
> on this page are historical.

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
   itself what "the transcript" means. The design could not assume this: it was false when the arc was
   planned (§5.4 C-1), and making it true was part of the work.
3. **v1 believes the translation.** A translated episode has the same standing as an English one on
   every surface, with no gating (D-37). The first design showed no marker at all; D-36 records the
   later amendment, a "Translated from <language>" label on quotes in the listener app. Provenance is
   recorded on every claim so v2 can verify, label and, if it turns out to be needed, gate. The bet is
   explicit: pick a good model, and treat quality as v2's subject rather than something v1 hedges around.

## 2. Document map

| Document | Owns | Does **not** own |
| --- | --- | --- |
| [PRD-047](../prd/PRD-047-multilingual-ingest.md) | Why, for whom, what "done" means, phase gates, language policy, operator and listener surfaces | Any implementation shape |
| [RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) | Language resolution, source capture, the translation stage, the artifact set, the stage order, retrieval, model selection | Trust, gating |
| [ADR-157](../adr/ADR-157-translation-model-and-serving.md) | The translation model, its pinned revision, how it is served, the `/v1/completions` contract | The arc's shape |
| This document | v1 arc shape, slice plan, verified code facts, decisions, notes on later changes | Requirements or design detail |
| [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md) | Everything deferred out of v1, with slices and reasoning | Anything v1 ships |
| [Language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md) | How to enable and measure a new language | Design rationale |

## 3. Phase ladder

Phase numbering means one thing across all the documents. The demand and model validation step is
**Gate V**, not a phase, because it produces evidence rather than software.

| Phase | What | Gate to start | Visible outcome |
| --- | --- | --- | --- |
| **−1 — Instruments** | One transcript resolver with two intents (no behaviour change), and the artifact allow-list test | none; both are pure-English fixes with standalone value | A golden of which transcript each reader resolves, and a test that says what changed. Everything after is measured by these |
| **0 — English as a declared language** | Language becomes a real, parsed, resolved, validated property of the corpus | none; it is a correctness fix | An audit over real data showing the corpus's actual language distribution; language on the API; no code path that substitutes a language it was not given |
| **1 — Turns artifact** | `turns.json` built and written for the source variant. Nothing reads it yet; the backfill and all three consumers are v2 | none | The unit translation needs |
| **Gate V — Validate** | Demand check; model selection and its sanity check | Phase 0, because the check cannot measure non-English transcription until it exists | A go/no-go with evidence, and one pinned translation model |
| **2 — Translation (RFC-124)** | Reader routing, the stage-order change, translation, the English render, ad-free-on-English, same-language retrieval | Gate V passed | One non-English feed processed end to end, findable in its own language, behaving like any English episode |
| **3 — Surfaces** | The transcript and subtitle reading path and the language lifecycle. The badge and the language filter are v2 | Phase 2 | A listener can read the original or the English against the original audio |

**Why Phase 0 is a real phase.** Before it, a feed's declared language was never read, every episode was
stamped with the run configuration, and a non-English episode would have been transcribed by a chain that
could fall back to `base`. Phase 0 makes language an *asserted, checked* fact, which is exactly the
plumbing translation needs. It is testable on an existing corpus with no new models and no GPU.

## 3.1 Outcomes for Phase −1 and Phase 0, and how they are proven

Neither phase ships a feature. Both convert a question that takes an **argument** into one that takes a
**command**. Judge the gate on that outcome, not on "the slices merged". The per-slice acceptance criteria
in §4 are *outputs*; this section is the *outcome* layer above them, with the proof for each. An outcome
nobody can demonstrate is a hope.

---

### Phase −1: "we can see what we broke"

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
output, and revert. Commit the procedure as negative tests (`monkeypatch` the regression in, assert the
probe output diverges from the committed golden).

---

### Phase 0: "English is a fact, not an assumption"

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
| "the corpus is English", asserted | an audit naming every item's language **and its resolution source** | S0.4's report |
| about ten sites can substitute `"en"` | one: the resolver's lowest-precedence default | S0.6's lint, running in CI, with a reviewed whitelist |
| a `de`-tagged feed is transcribed as English | skipped, with a reason in logs, metrics and the manifest | S0.8, observed on a real episode |
| a tier that cannot do the language sits in the chain | the DGX profiles hold on an outage and the local provider refuses non-`en` | S0.7, plus the dev-twin test |
| English artifacts drift unnoticed | an allow-list diff over a restored production corpus | S0.10, run before and after the phase |

**How you would know it failed.** The audit comes back 100% `en` with every row resolving to
`profile_default`. That signature means the check measured the **configuration** instead of the corpus.
So S0.4 must run after S0.1b, and the audit **asserts** that at least one row resolved from `rss`,
failing if none did (`make corpus-language-audit`).

**Fixtures are not evidence here.** Run the allow-list comparison and the audit against a restored
production corpus, not only the fixture corpora: a fixture measurement once caused a correct constant to
be reverted. Size the end-to-end skip observation (S0.8) to one or two episodes.

---

### What neither phase claims

Silence on gaps reads as a claim, so:

- **No non-English audio is transcribed.** Phase 0 makes an unsupported language *skip*; it does not make
  a supported one work.
- **No translation quality is established.** That is Gate V, and it is evidence rather than software.
- **Nothing changes for a user.** No badge, no filter, no language control. Those are v2 or Phase 3.
- **The real value is unmeasurable directly.** These phases reduce the cost of being wrong in Phase 2.
  The proxy is how many unknowns became measured facts: five hazards, one corpus language distribution,
  and one inventory of fifteen transcript readers.

## 4. Slice plan

Each slice is sized to be **one GitHub issue**: one goal, its own tests, its own acceptance criteria, and
shippable without leaving the tree half-built. The epic is
[#2169](https://github.com/chipi/podcast_scraper/issues/2169).

*Depends on* is a hard ordering constraint. *Size*: **S** = one sitting; **M** = a day or so, multiple
files, real test surface; **L** = multi-day, new subsystem or a migration. *Status* is the state at the
time v1 shipped; **closed** means shipped.

**Every slice is closed except two measurements.** V.3b (the cross-model translation benchmark) has no
recorded result in this repository, and the model pick in ADR-157 stays a best bet until it does. V.6b
(ASR on non-English audio) was carried out as part of onboarding the first languages; see the
[language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md).

---

### Phase −1: the two slices that go before everything

Both are pure-English work with standalone value, and both are instruments the rest of the plan is
measured by. Neither depends on anything in this arc.

| # | Issue title | Goal | Depends on | Size | Status |
| --- | --- | --- | --- | --- | --- |
| **S2.1a** [#2170](https://github.com/chipi/podcast_scraper/issues/2170) | One transcript resolver with two intents, no behaviour change | `load_processing_transcript` had two callers while nine other readers resolved independently (§5.4 C-1). Route them all through one function that takes a **`purpose`**: `analysis` (the ad-free text GI's offsets live in) or `timeline` (the full text the player syncs to audio). Collapsing both into one precedence would desync the player, the drift `segments_view.py` exists to prevent (D-35). Ships with **zero behaviour change** and a committed golden recording which file each reader resolves on the fixture corpus. Also fixes `gi/load.py`'s raw-transcript read, a real (CLI-only) coordinate-space bug. | none | L | closed |
| **S0.10** [#2171](https://github.com/chipi/podcast_scraper/issues/2171) | The English-artifact allow-list test | The instrument Phase 0's acceptance is judged by: serialize the metadata and manifest shapes before and after, and assert `added_keys ⊆ ALLOWLIST`. Must also assert that **`pipeline_composition_version` does not move** for a reason other than a stage entering the graph; the hash covers the stages *present* (`processing_manifest.py`), and that hash is what "reprocess below version X" queries key on. | none | M | closed |

---

### Phase 0: English as a declared language

Every slice below is closed. The `Size` column is the original estimate, kept because the sequencing was
argued from it. Phase 0 ships as one release: no new models, no GPU, no user-visible chrome (D-11). At the
end, "this episode is in English" is something the system parses and checks rather than assumes, and the
same machinery carries any other language.

| # | Issue title | Goal | Depends on | Size |
| --- | --- | --- | --- | --- |
| **S0.1a** [#2172](https://github.com/chipi/podcast_scraper/issues/2172) | Parse and persist the feed's declared language | Extract the channel `<language>` (a `channel.find("language")` in the pattern `rss/parser.py` already uses for title, author and description) and carry it on `RssFeed` and `FeedMetadata`. Persist `feed.language_raw`, `feed.language`, `feed.language_source`, plus an **episode-level** `language` and `language_source`. Add the field to `RssFeed` as a defaulted field, never positional; it is constructed at about 53 test sites. There are two `FeedMetadata` types (a persisted pydantic one and a positional NamedTuple), and the slice names which. | none | M |
| **S0.1b** [#2173](https://github.com/chipi/podcast_scraper/issues/2173) | Backfill language onto the existing corpus | A one-off migration, **per show, not per episode**: walk the shows in the corpus, fetch each feed, read its `<language>`, normalize it, and write it onto the show and every episode under it. The language is a property of the feed, so one fetch backfills all of its episodes. It runs as a migration so it is versioned and re-runnable. A feed whose URL is missing from the metadata block is reported and skipped, not guessed, and a `--dry-run` prints the distribution before writing. Reported per show, so the output doubles as S0.4's first data. | S0.1a | M |
| **S0.2** [#2174](https://github.com/chipi/podcast_scraper/issues/2174) | Language normalization, resolution, and the per-feed override | `normalize_language_tag` is **deliberately trivial**: lowercase, take the primary subtag, keep `language_raw` as given. No `und`/`zxx`/`mul` policy, no three-letter mapping, no script parsing (D-21). Plus `resolve_episode_language(...)` and the `config/languages.yaml` registry (D-29). The profile default goes through the same normalizer, which fixes a live bug: `language: en-US` yielded `en-us`, which failed the `is_english` check. Includes the **per-feed override** (`language:` on a feed entry, stored as `language_override`), which is what corrects an odd tag at onboarding. `merge_feed_entry_into_config` makes the per-feed `Config` the run's `cfg`, so the override reaches every reader with no threading. | S0.1a | M |
| **S0.4** [#2175](https://github.com/chipi/podcast_scraper/issues/2175) | Corpus language audit over real data | A read-only check (`corpus_language_audit.py`, `make corpus-language-audit`): walk every feed and episode, resolve a language, report the distribution and every item not resolving to `en`, each with its resolution source. S0.6 depends on the report being clean. It runs after S0.1b, or it can only re-read the run config and reports a guaranteed 100% `en`. | S0.1b, S0.2 | S |
| **S0.5** [#2176](https://github.com/chipi/podcast_scraper/issues/2176) | Expose language on the app API | Episode-level `language` (additive) on the episode list and detail responses; the podcast item's `language` serves the normalized feed tag instead of the run config; the corpus feed item gains the field too. Contract tests for present, absent and legacy values. | S0.1a, S0.2 | S |
| **S0.6** [#2177](https://github.com/chipi/podcast_scraper/issues/2177) | One language reader: thread it, delete the substitutions | The transcription call site passes the episode's resolved language (`languages.transcription_language`, the one reader); the DGX provider stops **reporting** `"en"` for an auto-detected transcript; `ml_provider`'s `self.cfg.language or "en"` is gone. Acceptance is a lint rule with an explicit whitelist (`scripts/check/lint_language_readers.py`), because the cloud providers and `ner.py` legitimately read `cfg.language`, and the lint is wired into CI. It depends on S0.4's clean report: after this slice a feed whose RSS says `de` is transcribed as German. | S0.2, S0.4 | M |
| **S0.7** [#2178](https://github.com/chipi/podcast_scraper/issues/2178) | The local Whisper tier cannot rescue an outage | The DGX Whisper is one multilingual model; you pass the language code. The local tier defaults to `base.en`, so as a fallback it would convert an outage into a plausible transcript of the wrong words. Two layers: the DGX profiles set `resilience_failure_strategy: hold` ([ADR-122](../adr/ADR-122-self-hosted-model-resilience-policy.md)), so the chain in `transcription_fallback_providers` is never traversed (it stays populated because a validator requires a non-DGX escape hatch), and the local provider refuses non-`en`. The provider stays; it is the primary transcriber in the local, dev and air-gapped profiles. This replaces per-episode model selection entirely (D-22). Pinned by `tests/unit/podcast_scraper/test_no_transcription_failover.py`. | S0.6 | S |
| **S0.8** [#2179](https://github.com/chipi/podcast_scraper/issues/2179) | Unsupported-language skip, and its visibility | `skipped_unsupported_language` for a language that is not `enabled`, expressed with the **existing** status vocabulary (`status="skipped"` plus a reason, no `Literal` change: D-23), together with the manifest `language` block, log and metric surfacing, and a runbook entry. The skip and the ability to see it are one change: shipping the skip blind would add a silent failure to the phase whose purpose is removing them. It must land after the override and the audit, or a mis-tagged English feed stops ingesting with no remedy. | S0.2, S0.4 | M |

**Phase 0 acceptance** (a release checklist, not an issue): the audit reports the corpus's real language
distribution with every item's resolution source named; language is on the API; no stage can receive a
null language and substitute one; a DGX outage holds instead of falling to the local Whisper tier, which
refuses non-English; the new failure modes are visible; and English artifacts are unchanged outside the
declared allow-list.

---

### Phase 1: Turns artifact

v1 needs the artifact to exist, because translation units are sentence groups inside a turn. Its three
consumers are **v2** ([V2-D](MULTILINGUAL_ARC_V2.md#6-turns-consumers)).

| # | Issue title | Goal | Depends on | Size | Status |
| --- | --- | --- | --- | --- | --- |
| **S1.1** [#2226](https://github.com/chipi/podcast_scraper/issues/2226) | `build_turns`: turns and sentences from a segments sidecar | The turns builder. Turns are the screenplay lines by construction, backchannels are flagged not merged, sentences carry `segment_exact` or `segment_interpolated`, and `TurnInvariantError` raises rather than returning a plausible structure. The failure guarded against is a quote attributed to the wrong speaker with every stage reporting success. The tests drive the real formatter, not hand-written offsets. Nothing reads it. | none | M | closed |
| **S1.2** [#2227](https://github.com/chipi/podcast_scraper/issues/2227) | Write `turns.json` in the pipeline | The turns-artifact writer, and `episode_processor._produce_transcript_sidecars` (which replaces `_maybe_produce_adfree` at all five write sites). One artifact per **variant**, each anchored to its own text: the ad-free variant drops whole turns and renumbers from `t0000`, so a cross-variant join by `turn_id` would point at the wrong turn. Turns are written even when `save_adfree_transcript` is off; the two are gated independently on purpose. A non-screenplay transcript gets no artifact and says why (`not_a_diarized_screenplay`). The manifest gains `stages.turns` without moving `pipeline_composition_version`. An invariant failure is counted and logged, not fatal. Backfill stays in v2. | S1.1 | M | closed |

---

### Gate V: Validate (evidence, not software)

| # | Issue title | Goal | Depends on | Size | Status |
| --- | --- | --- | --- | --- | --- |
| **V.1** | Verify translation model availability and licences | Done; see §6.1. | none | S | closed |
| **V.5** | Choose the pilot language by measurement | Closed by D-29: the language roadmap is decided and the pilot is Spanish or Italian. The one residual check is confirming the chosen model covers tier 1, trivially true for everything except **Catalan**, which needs the gated TranslateGemma card opened or MiLMMT-46 chosen. Folded into V.3. | none | S | closed |
| **V.3** | Preliminary model pick, to unblock the build | Done in [ADR-157](../adr/ADR-157-translation-model-and-serving.md), as a **best bet and not a settled choice.** `google/translategemma-12b-it` is deployed co-resident with the summary model and translates the V.6a fixture correctly: speaker labels survive verbatim, and the English render carries two `_AD_PATTERNS` hits against zero on the Spanish source. Two plan changes followed: S2.3 must use `/v1/completions` (the chat route is unusable), and S2.4 must decide about titles (the model renamed the show), decided in D-42. One model was picked so the arc could be built; nothing has compared it against an alternative, so a bake-off may replace it. The real selection is V.3b. | S0.10, V.6 | S | closed as preliminary |
| **V.3b** [#2251](https://github.com/chipi/podcast_scraper/issues/2251) | Quality benchmark across models on a quiet GPU host | **Open.** Two things are owed and the first poisons the second. Throughput was measured at 4.3 tokens per second against a box at about 96% load, which is contention rather than capacity, so every cost estimate built on it rests on a contaminated number. Re-measure on an idle host, then run the cross-model benchmark, quality as well as speed, that decides whether `translategemma-12b-it` stays. It also feeds the real cost-per-episode figure S2.10 wants, and how many languages to enable at once. It is not a gate on anything shipped. | V.3 | S | open |
| **V.4** | Gate V decision record | Done in ADR-157: the model and pinned revision, the co-resident serving decision and why it departs from the single-owner rule, the `/v1/completions` contract, the memory sizing, the evidence, and the Gemma licence position. The language decision is **not** in it: which language to enable next is made from the tier roadmap (D-29) and the cost measurement (S2.10), not from a gate. | V.3 | S | closed |
| **V.6a** [#2186](https://github.com/chipi/podcast_scraper/issues/2186) | Non-English fixtures: observe the hazards | Done, transcripts only. All three transcript-observable hazards were measured against an English control, and **two of the three predictions were wrong**, both in the same direction (§5.2). Ad excision no-ops on Spanish (0 patterns against 6). The sniff gate over-counts (98 against 65). Naming finds both real names but ships four phantom people past `_looks_like_person`. English NLP on non-English text is confidently wrong, not blind, which is why S2.14 exists. | none | S | closed |
| **V.6b** [#2187](https://github.com/chipi/podcast_scraper/issues/2187) | ASR on non-English audio, one run per language | Written when no non-English audio had ever been through ASR: every fixture run read pre-existing VTT, so the transcription tier was unexercised. §5.2's hazards 1 to 3 were closed in code and verified by inspection, but closed by construction is not closed by observation. The onboarding of the first languages ran ASR on real audio; its method and gates are in the [language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md). | V.6a | S | closed |

---

### Phase 2: Translation (RFC-124)

**There is no feature flag. `enabled` in `config/languages.yaml` is the gate** (D-41).
`multilingual_ingest` existed and was removed: multilingual ingest is a core capability, and what is
gated is which languages are materially supported, per language, so quality can be driven one language at
a time. The flag could only be consulted for an episode the `enabled` gate had already approved, and its
one distinct state (an approved non-English episode deliberately left untranslated) is a transcript with
no intelligence layer, which is exactly what a *failed* translation produces.

What remains beside `enabled` is a deployment question, not a policy one: `is_translation_configured`
asks whether a translator endpoint exists. A language enabled with no translator deployed is a
misconfiguration, recorded as `translator_not_configured`.

**Deciding when a translated episode becomes visible is deciding when to add the feed to the production
feed list** (D-16 withdrawn). The labelling and gating slices must be in before that feed is added.

| # | Issue title | Goal | Depends on | Size | Status |
| --- | --- | --- | --- | --- | --- |
| **S2.1b** [#2229](https://github.com/chipi/podcast_scraper/issues/2229) | Add the English branch to the resolver | The first version prepended English candidates (`.en.adfree.txt` before `.adfree.txt`). A pure prepend, so the resolver needs no flag check. D-44 later made English the canonical file with no suffix, so the resolver has **no English head** now: `analysis` reads `<base>.adfree.txt` then `<base>.txt`, and `timeline` reads `<base>.txt` then `<base>.adfree.txt` (`workflow/transcript_resolution.py: text_relpath_candidates`). `analysis` does not fall back from ad-free to the plain text, which would put ad text into the space GI's offsets index. Canonicalization strips the whole suffix stack. The player's default language, which this slice surfaced, is D-38: English. | S2.1a | S | closed |
| **S2.2** [#2230](https://github.com/chipi/podcast_scraper/issues/2230) | Give translation a stage slot, in one seam | `CANONICAL_STAGE_ORDER` gains `translation` between naming and summary; `workflow/translation_stage.py` decides and records at one seam inside `generate_episode_metadata`, which every transcript-producing path converges on. Outcome vocabulary: `skipped`, `pending`, `translated`, `failed`. A non-English episode that needs translating records `pending`: an unpaid debt, not a failure and not a success. **Every episode in every language records the block** (D-39), an English one with `ran=False`, so the composition hash moves once for the whole corpus and is identical across languages. The first version withheld the block for English episodes to hold the hash still; that made the hash a function of the episode's language rather than of the code, and was reversed. **Deadline credit:** the stage runs under `excluded_from_deadline()`, so translation's wall time does not count toward "METADATA GENERATION OVERRAN" or `summarization_deadline_overruns`. The first plan described a credit that was never built; the current one pauses the deadline while the block runs, because a credit applied afterwards is too late for a translation longer than the deadline. | S2.1 | M | closed |
| **S2.3** [#2231](https://github.com/chipi/podcast_scraper/issues/2231) | Translation units and the translation provider | `translation` is a first-class operation with the same shape as `summarization`: a `TranslationProvider` Protocol (`translation/base.py`), a factory (`translation/factory.py`), and `GemmaTranslateProvider` under `providers/vllm/translate_provider.py` extending `OpenAICompatibleProvider`, so retries, the temperature and context self-healing and the per-request timeout bound are inherited. It has its own config namespace (`translate_*`) and telemetry identity (`gemma_translate`), so cost is attributed to the translator and not to `vllm`. **The prompt lives in the prompt store** (`prompts/shared/translation/translategemma_v1.j2`) with a SHA256 that rides into every result's metadata. It is the whole interface to the model, since vLLM strips TranslateGemma's structured content keys and the chat route returns HTTP 400. Observability: `record_llm_translation_call` on run metrics plus an `EpisodeCostProbe` hook carrying per-episode units and tokens (cost alone is a measured zero on a local GPU). `MODEL_INPUT_TOKEN_LIMIT = 2048` is exposed for packing to budget against. Turn-bounded unit packing (`translation/units.py`), per-episode batching and the RFC-124 §5.3 completeness gate are in. | S1.2, V.4 | M | closed |
| **S2.4** [#2232](https://github.com/chipi/podcast_scraper/issues/2232) | `translation.json` and the English render | The unit map; the English screenplay and segments rendered through the existing formatter, one pseudo-segment per unit **carrying `unit_id`**, and carrying the source turn's voice fields; `translation_pending` and failed-unit semantics; a stub-translator integration test. Plus the **title decision**: the deployed model translated a show's name (§6.1), so whether show and episode titles go through the translator had to be chosen deliberately. See D-42, amended. | S2.3 | M | closed |
| **S2.5** [#2233](https://github.com/chipi/podcast_scraper/issues/2233) | Ad-free base on English, and span→unit resolution | Build the ad-free base on the English text with the existing machinery. `resolve_units_for_span` resolves through the English ad-free segments and `unit_id`, **not** the ad-map, which cannot invert the ad-free transform (§5.4 C-5). It uses **overlap**, not containment, so a span touching a label prefix or inter-turn whitespace still resolves. The English artifact set is written atomically, and a provenance mismatch is refused, including `excerpt != text[char_start:char_end]`, which catches a re-translation that a file hash alone would not. | S2.4 | L | closed |
| **S2.6** [#2234](https://github.com/chipi/podcast_scraper/issues/2234) | Speaker labels bypass the translator; naming stays before translation | The label half is done: labels are carried onto the English line verbatim and never enter a unit payload (D-24), pinned at the packer and the render. The **order half** (D-34, naming after translation, with `.anon.txt` as the pre-naming render) was built and then **reversed**, and is not the current behaviour: naming runs before translation, on the source transcript. The reason: naming non-English (anonymous) voices from the English render is unsolved, and an ASR'd translated episode would stay `SPEAKER_NN`. D-8's order half stands again. See [the comment on the issue](https://github.com/chipi/podcast_scraper/issues/2234#issuecomment-5953694100). | S2.4 | M | label half closed; order half reversed |
| **S2.7** [#2235](https://github.com/chipi/podcast_scraper/issues/2235) | Language-aware reprocess and invalidation | `_produce_transcript_sidecars` has five call sites including the transcript-cache hit; on a non-English episode each would write the identity ad-free artifact this design says never exists. Make it language-aware (it also writes `turns.json`, so the same five sites decide the source variant's turns). Give every path that changes the source an explicit invalidation of the translated artifacts, `translation.json` and the cached prompt prefix, and add the per-episode reprocess command. `rederive_only` must **not** re-translate: that is the cheap repair path. | S2.5 | M | closed |
| **S2.8** [#2236](https://github.com/chipi/podcast_scraper/issues/2236) | Segments API `?lang=` and translation status | Additive `language`, `machine_translated` and `translation_model` on `SegmentsResponse`, and `translation_status` on episode detail (`server/schemas.py`). **The default is settled (D-38): English.** `?lang=` selects the source language as an explicit alternative. These are what the transcript control (S3.1) reads. The user-visible "Translated from X" label is v2 (D-36), so this slice is API surface only. | S2.4 | S | closed |
| **S2.9** [#2237](https://github.com/chipi/podcast_scraper/issues/2237) | Same-language retrieval: a keyword-only table for non-English | `segments_nonen` is a table whose schema is the English segment schema **minus `embedding`, plus `language`**, so a non-English chunk cannot reach a semantic result as a property of the storage, not of every query path remembering a filter. `LANCE_SCHEMA_VERSION` does not move, because a table was added rather than a column. `has_tier` makes its absence read as "no non-English content". One router serves both write paths, and `replace_segments` clears the tier on an English-only rebuild. The keyword leg reads the tier; the dense leg's tier list omits it by default. A filter naming a column the tier lacks skips the read rather than retrying unfiltered, which would leak rows past the filter. **Language is the indexed text's, not the episode's:** a translated episode's chunks are the English render and keep their vectors. **Not implemented, deliberately:** the dense-leg switch D-14 asked for. There is no query corpus to measure against, and the asymmetry decides it: wrongly dropping the dense leg on an English query is a regression for the whole English corpus, while wrongly keeping it on a non-English one is dilution the keyword leg already covers. `search/query_language.py` records the signal so a measurement becomes possible, and `drop_dense_leg` is pinned `False`. Insight-to-segment linking needs no language filter, because it is built per episode. | S2.5 | L | closed |
| **S2.10** [#2238](https://github.com/chipi/podcast_scraper/issues/2238) | Cost and capacity measurement | Done on the real service, 2026-09-30. Latency over 174 requests at concurrency 1: p50 5.6 s, p95 13.0 s per unit. Throughput 4.1 tokens per second at concurrency 1 against 5.0 at concurrency 4, so request parallelism buys almost nothing; the co-resident GPU is the constraint. **Unit size dominates everything:** 580 words took 141 s, 1,740 words timed out, and 4,060 words silently returned its first sentence. About 133 sentences per real 47-turn episode puts a serial translation near 8 minutes at p50 and near 29 minutes at p95. Storage is about 104 KiB per episode, 4.9 times the source text. Cost is a measured zero on a local GPU, which is why the manifest records per-episode units and tokens. The throughput figures were taken on a box at about 96% load; see V.3b. | S2.3 | S | closed |
| **S2.11** [#2239](https://github.com/chipi/podcast_scraper/issues/2239) | Translation provenance on every claim | The `translation` block (`translated`, `source_language`, `unit_ids`, `en_sha256`) written into node `properties` via `resolve_units_for_span`, by every writer of `gi.json`: the artifact builder, `add_spoken_by_edges(replace=True)` and the GI repair. | S2.5 | M | closed |
| **S2.14** [#2240](https://github.com/chipi/podcast_scraper/issues/2240) | English-only NLP cannot run on non-English text | A guard at the naming and sniff-gate entry points: refuse, or skip with a reason, when the text's resolved language is not `en`. **Defence in depth, and the failure it catches is silent.** If translation ran correctly nothing non-English reaches these stages. But a skipped translation, a stage run out of order, or a reprocess with the wrong setting would feed Spanish to English NER, and the measured result (§5.2) is not an absence but four phantom people, each minted as a person node with a `SPOKEN_BY` edge. A missing name is visible; a phantom person is not. | S2.4 | S | closed |
| **V.7** | First real translation, translation only | Done on the live translation service. 47 units, 0 failed, 0 retries, every unit sentence-aligned; 3.4 minutes wall against S2.10's 8-minute prediction; the served-model check was on and passed; storage 4.4 times the source text against the predicted 4.9. Ad detection on the English render found 5 patterns against 0 on the Spanish source. The title decision held on first contact: the English title came back as the English original's title apart from a trailing period the model adds (`english_title` strips it). Three findings no test had caught are in §9. | S2.11 | S | closed |
| **S2.13** [#2241](https://github.com/chipi/podcast_scraper/issues/2241) | Phase 2 gate | Every slice is done (S2.1a to S2.11 and S2.14; S2.12 was deleted, see §8). The gate needed: (1) naming order: D-34 was built and then reversed, so naming after translation is not the shipped design; (2) one real end-to-end run, done on the fixture feeds for five languages: 10 episodes, 430 units, 0 failures, with the swap performed on disk, ad excision running on the translated English, and GI, KG and summary on the English body; (3) network access to the translation service; (4) an index rebuild to measure keyword recall: the source-language chunk layer is covered by the integration suite and an end-to-end test that an episode is findable by searching in English and in its own language, and the recall *number* is still owed; (5) the title decision (D-42); (6) the full suite on a frozen tree. | S2.1b to S2.11 | M | closed (this is the ship) |

---

### Phase 3: Surfaces

| # | Issue title | Goal | Depends on | Size | Status |
| --- | --- | --- | --- | --- | --- |
| **S3.1** [#2243](https://github.com/chipi/podcast_scraper/issues/2243) | Transcript language control | The transcript defaults to English, because the rest of the app (summary, insights, everything) is English, and a source-language transcript by default would be the inconsistent choice. A small control in the transcripts panel switches to the original (D-25). Two things to get right: it serves the **full-timeline** English text, not the ad-free analysis base, or it desyncs from the audio wherever an ad was cut; and it needs a small language affordance in the panel, the badge *component*, whose use as metadata decoration stays v2 (D-26). `?lang=` comes with S2.8. | S2.8 | M | closed |
| **S3.2** [#2244](https://github.com/chipi/podcast_scraper/issues/2244) | Language lifecycle and rollback | `enabled` gates **ingest and nothing else** (D-43): disabling a language that already has published episodes stops new ones and leaves the existing ones fully served. A YAML edit must not silently change what listeners see; filtering reads by language would break D-39; and rollback is an operator action, so it gets a command with a dry run rather than a config state. Withdrawal is `language_withdrawal.py` (`make withdraw-language`): it removes the language's **search-index rows only**, leaves the corpus untouched, and is undone by an ordinary reindex. Direct links and library entries keep playing, which is the honest limit. | S2.13 | S | closed |

---

### Critical path

```text
{S2.1a, S0.10} ═══ PHASE −1: the instruments ═══╗
                                                ▼
S0.1a → S0.1b → S0.4 ──┐
S0.1a → S0.2 ──────────┼→ S0.6 → S0.7 → S0.8 ═══ PHASE 0 SHIPS ═══╗
S0.1a → S0.5 ──────────┘                                          ║
                                                                  ▼
S1.1 → S1.2 ═══ PHASE 1 ═══╗       V.6 → V.3 ── V.4 ═══ GATE V ═══╗
                           ║                                      ║
                           ▼                                         ▼
  S2.1b → S2.2 → S2.3 → S2.4 → S2.5 → {S2.6, S2.7, S2.8, S2.9, S2.10,
                                       S2.11} → S2.13 ═══ PHASE 2 ═══╗
                                                                           ▼
                                                                  {S3.1, S3.2}
```

Phase 0 is close to serial through `S0.1a → S0.2 → S0.6`. V.6, the non-English fixture run end to end
locally, is the cheapest thing in the plan that can invalidate a design assumption, so it should happen
first rather than when Gate V formally starts.

## 5. Code facts this arc rests on

### 5.1 Findings that survived review

| Finding | Evidence | Consequence |
| --- | --- | --- |
| **There is no stance-extraction stage, and deliberately none.** Stances are GI insights; Positions are read-time queries. | the CIL queries' `position_arc`; `enrichment/profile_sets.py`; the retirement of `stance_timeline`. A repo-wide word search for `stance` finds only comments. | A future gate would be a **read-path filter**, which is why v2 can add one retroactively over the existing corpus without re-extraction. |
| **`vector_embedding_model` is genuinely wired to the search index.** | `search/indexer.py` → `build_two_tier_index`; the query side reads the model recorded in the index (`hybrid_search.py`). | A future encoder swap is coherent. v1 changes no embedding model (D-14). |
| **`GiArtifact` forbids extra top-level keys**; `EvidenceSpan`, `SupportingQuote` and `SegmentsResponse` are plain models. | the GI contracts; `server/schemas.py`. | Additive data lives in node `properties`; API fields are safe to add. |
| **The ad-free identity hazard is real.** | the ad-region and ad-free transcript builders; `load_processing_transcript` sets `is_adfree=True` on file existence alone. | Translation precedes ad detection (D-3). With no segments `build_adfree_artifacts` returns `None`, so the identity artifact only appears for episodes with a segments sidecar. |
| **`adfree_transcript_relpath` composes `ep1.txt` → `ep1.adfree.txt`** unchanged for the English file. | `workflow/transcript_resolution.py` | No new path helper is needed. |
| **The diarization formatter's passthrough tuple can carry `unit_id`** through to both sidecars. | the formatter, `episode_processor.py` and the ad-free transcript builder dump segment dicts unchanged. | The span→unit chain (C-5's fix) is implementable. |
| **The per-feed override reaches the whole run.** | `rss/feeds_spec.py: merge_feed_entry_into_config` does `cfg.model_copy(update=...)`. | An override needs no threading. See C-4 for the multi-feed singleton hazard. |

### 5.2 The silent hazards for non-English audio

Five. Each fails quietly rather than erroring. Hazards 4 and 5 were measured on the Spanish fixture
(V.6a); 4 was confirmed and 5 was falsified and rewritten below. Hazards 1, 2 and 3 are in the
transcription tier. They are closed by construction in S0.6 and S0.7 and were verified by inspection;
observation came with the onboarding of the first languages.

**The speaker-naming claim was wrong, and the truth is worse.** §5.4 said non-English naming *fails*:
voices stay `SPEAKER_NN`, no `SPOKEN_BY` edge, zero position-bearing insights. Measured through
`detect_hosts_from_transcript_intro` with a real spaCy pipeline, against corpus-shaped transcripts in both
languages:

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
stop phantom people from existing at all. That design (D-34) was later reversed; S2.14's guard is what
keeps English-only naming from receiving non-English text.

1. **A tier that cannot transcribe the language is in the chain.** The local `whisper` tier's chain runs
   down to `tiny` for non-English and the local default is `base.en`. The DGX profiles hold on an outage
   and the provider is guarded against non-`en`. → **S0.7**
2. **No per-episode language path exists.** Providers read run-global config when the argument is absent;
   the call site passes exactly that global; `sniff_gate.py` threads it four more times. → **S0.6**
3. **The GPU-host provider misreports the language.** The request omits `language` when it is `None`, so
   the server auto-detects and returns the detected value, which the client discarded and overwrote with
   `"en"`. A provenance lie, not a forced English transcription. → **S0.6**
4. **Ad excision silently no-ops on non-English text.** Measured on the Spanish fixture, paired against an
   English control through the same functions:

   | | patterns firing | cut ranges | chars cut | identity copy |
   | --- | --- | --- | --- | --- |
   | English (control) | 6 | 3 | 999 (12.5%) | No |
   | **Spanish** | **0** | 0 | 0 | **Yes** |

   The mechanism is specific: `PREROLL_THRESHOLD = 3`, and every domain pattern needs an English verb
   before the URL (`visit`, `go to`, `check out`, `learn more at`) or ` slash ` after it. There is no
   bare-domain pattern, so a sponsor's `domain.com/podcast` appears verbatim in the Spanish text and
   nothing fires. The ad-free base is an identity copy marked `is_adfree: True` with all three sponsor
   reads intact. → **S2.5**. The extension's ad cut has since gained a German row that runs on every text,
   but the design is unchanged: the cut runs on the English render, built by `write_analysis_base` in
   `workflow/translation_stage.py`.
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
   The sniff pass is off unless `dgx_whisper_sniff_model` is set (the default is empty). → **S0.6**

### 5.3 Surfaces the arc touches

| Surface | Component | Used for |
| --- | --- | --- |
| Listener app episode list and toolbar | a single-select filter, a show selector and sort | v2 filter |
| Episode and show items in the listener app | episode and show rows, tiles and cards, the show page | v2 badge |
| Operator shows library | the library views and filter bar | S0.5 field, v2 badge and filter |
| Claim serialization | the app's insight and quote types, the GI contracts' `InsightSummary` and `SupportingQuote`, `hybrid_search._to_search_result`, `server/og/build.py`, snapshot exports | v2 labelling; every one dropped node properties, and snapshots are copies a read-time change cannot reach |
| Position surfaces | the CIL query helpers (nine entry points), `search/relational_queries.py: positions_of`, `enrichment/enrichers/topic_consensus.py` | v2 only; nothing in v1 filters these |

### 5.4 Claims that were wrong, and the pattern behind them

Two rounds of review found false claims, and the second found errors introduced by the *first* round's
corrections. **The recurring mistake is asserting completeness or behaviour from a partial search:
verifying a reader and assuming its writer, or enumerating what turned up and calling the list
complete.** Recorded so the next pass recognises it.

- **C-1: "`load_processing_transcript` is the single resolver all NLP consumers use" was a docstring, not a
  fact.** It had two callers and nine or more independent resolvers (S2.1). D-4's "consumers change
  nothing" was false. A follow-on correction was itself wrong: the GI loader reading the raw `.txt` is
  reached only from `gi inspect` and `gi show-insight`, so it is a CLI bug, not a live pipeline path.
- **C-2: the RSS `<language>` tag was never parsed.** `feed.language` was the run config written back out,
  so `_feed_language` read config and the app's podcast `language` served `"en"` by construction. The
  badge would have shown config, the audit would have been a tautology, and `en-US → en` had no input.
  "No episode-level language field at all" was overstated: `TranscriptInfo.language` existed, also from
  config.
- **C-3: the DGX hazard was misdescribed** (§5.2 hazard 3).
- **C-4: model selection happens once at provider init.** In a multi-feed batch the ML singleton is held
  across feeds, so feed 1's model persists and feed 2's language is silently ignored.
- **C-5: the ad-map cannot invert the ad-free transform.** Measured twice. The mechanism is *not* "one
  label per excised range": the error appears even when a range removes a whole line cleanly, because
  newly adjacent same-speaker turns coalesce and their labels vanish. The fix resolves through segments
  and `unit_id`, using **overlap** rather than containment.
- **C-6: "naming cannot move after translation" was withdrawn, and then the move was reversed.** The
  evidence was real: labels are baked into the `.txt` at write time. The conclusion was wrong, because
  that is a reason to keep the anonymous render and re-render after naming (D-40), not a reason naming
  cannot move. The move itself (naming on the English render, D-34) was then built and **reversed**: naming
  runs on the source transcript before translation, because naming anonymous non-English voices from the
  English render is unsolved. What survives is the title point: the roster reads the episode's English
  title, so the title is translated (D-42).
- **C-7: D-15's containment was right by accident.** `gi_embedding_model` is read by nothing in GI; GI, the
  bridge, CIL identity, KG topic clustering, `hybrid_search` and `query_router` all hardcode MiniLM, and
  `insight_clusters.json` would not follow a config change. Moot for v1, load-bearing whenever a swap
  happens (v2 doc §7).
- **C-8: translation verification's code mechanics were wrong in three places.** `surfaceable` is set by
  `_apply_voice_flags`, not `_apply_route_and_tag`; `position_arc`'s predicate is SPOKEN_BY-supported
  quote ∩ `ABOUT` ∩ `insight_type == "claim"` and never reads `surfaceable` or `speaker_id`, and that type
  filter is a *default* a caller can drop; there are **no KG evidence spans** at all.
- **C-9: the Positions surface list was wrong twice**, at two entries and then at five. It is nine, one of
  which is write-time. The enumeration belongs to v2's gate rather than to v1.
- **C-10: Appendix A was incomplete.** Every number matched the source, but French (8.3), Arabic,
  Azerbaijani and Maori were dropped and then "everything unlisted is above 40%" was asserted.
- **C-11: two overstatements in opposite directions from one `?`.** "Greek is covered by every eligible MT
  model" and "Serbian by none".
- **C-12: smaller ones.** The `ner.py` gate selects the *default* NER model and is not a gate on NER; the
  cloud providers never substitute `"en"`, so there was nothing to remove there; there were 15 bakeoff
  profiles, not 14; "the index build runs in Docker" was cited to a document that never said it; and a
  rule that the player forbids hard-coded user-facing strings was asserted and could not be found.

## 6. Model and ASR evidence (verified 2026-09-28)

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
`--gpu-memory-utilization` is a ceiling a stack may claim, not what it occupies. That is what makes
co-residency with the summary model possible, and it is only knowable by measuring. A fraction that leaves
about 1 GiB for cache is an impossible configuration, and vLLM refuses it with
`No available memory for the cache blocks`.

**The served window is 4096 tokens, not 8192.** ADR-157 first recorded `max-model-len` 8192 and was
re-sized to 4096. The provider reads the served `max_model_len` from the endpoint
(`GemmaTranslateProvider.served_context_tokens`) and counts tokens through the server's tokenizer, rather
than trusting a document, because a request sized for the documented window was refused by the server.

**It translates well.** Spanish to English on the V.6a fixture kept speaker labels verbatim, and the
English render carried two `_AD_PATTERNS` hits against zero on the Spanish source. Three consequences for
the plan:

1. **Speaker labels survive verbatim.** S2.6's design (carry the label onto the English line, never through
   the translator) is compatible with how the model behaves.
2. **The English render is ad-detectable.** Ad detection after translation is demonstrated end to end, not
   predicted (§5.2 hazard 4).
3. **It translates the show's title.** A show named in Spanish came back with an English name. S2.4 had to
   decide deliberately whether titles go through the translator, because drifting into it would rename
   shows (D-42).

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

**Throughput.** 4.3 tokens per second (74 completion tokens in 17.1 s), measured while the box was at
about 96% GPU load, so this is contention, not capacity. At about 200 units per episode translation is a
material wall-time cost. See V.3b.

**Licence, re-confirmed against the accepted terms.** §4.3: *"Google claims no rights in Outputs you
generate using Gemma."* §1.5: *"For clarity, Outputs are not deemed Model Derivatives."* So §3.1's
distribution obligations (the `Notice` file, passing the agreement on, propagating §3.2) bind
redistribution of **weights**, which the pipeline never does, not publication of translated text. One
clause to keep in view: §1.2 counts "making Gemma or its functionality available as a hosted service via
API" as Distribution, which would matter only if the translator itself were exposed to users.

### 6.2 ASR evidence — Whisper FLEURS WER

**Source**: Whisper paper, Appendix D.2.4, **Table 13 "WER (%) on Fleurs"**, the **`large-v2`** row. Every
value below was verified against the table.

**Caveats:** these are not large-v3 or turbo numbers (`large-v3` appears nowhere in the paper) and the
GPU-host model is `large-v3-turbo`, so treat this as a **conservative prior**. FLEURS is read speech and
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

## 7. Decisions taken

Decisions that were later amended or superseded are marked in the Decision column, and the later state is
stated in the same row. The date is when the decision was taken.

| # | Decision | Rationale | Date |
| --- | --- | --- | --- |
| D-1 | Translate once, to English; analyze English | Every downstream layer stays single-path | 2026-09-28 |
| D-2 | Source is canonical, English is derived. **Superseded by D-44 for file naming:** the English text is the file with no language suffix, the source is kept as `<base>.<lang>.*` | The record is what was said | 2026-09-28 |
| D-3 | **Translation precedes ad detection**; the ad-free base is built on English | `_AD_PATTERNS` is English, so the alternative is an identity ad-free base feeding sponsor reads to GI. It also collapses two translation passes into one | 2026-09-28 |
| D-4 | **Revised.** Analysis reads English through **one** resolver, and routing every reader to it is *part of the work* | The original claimed the resolver already existed as such; that was its docstring (C-1). Slices S2.1, S2.2 | revised 2026-09-28 |
| D-5 | **Withdrawn.** There is no Positions gate in v1 | Superseded by D-37. A gate whose only possible v1 behaviour is "hide every translated claim forever" is not caution, it is spending GPU to produce data nobody can see. The gate belongs with the verifier that can release it, so both are v2. The nine-surface enumeration and the two-predicate design are kept in the v2 notes | withdrawn 2026-09-28 |
| D-6 | **QE is out of v1** | Calibration needs a translated corpus that does not exist until v1 runs. (The human-bottleneck half of the original rationale dissolved with D-20.) v2 doc §4 | 2026-09-28 |
| D-7 | Defer, don't substitute, on translation-model availability | A model swap invalidates the evidence the language was enabled on | 2026-09-28 |
| D-8 | Speaker labels bypass the translator, and **naming stays before translation** | The label half stands (D-24). The order half was withdrawn in favour of D-34, and D-34 was then reversed, so the order half stands again and is the shipped order: naming runs on the source transcript before translation. Moving naming later turned out not to merge turns (coalescing is by equal *adjacent* labels, so only prefix lengths and offsets change, never unit text; see D-33), but naming anonymous non-English voices from the English render is unsolved | revised 2026-09-28; order half withdrawn then reinstated |
| D-9 | The language override is a feeds-spec key | Needs a model field **and** an allowlist entry, and it reaches the whole run via `model_copy` | revised 2026-09-28 |
| D-10 | **Phase 0 ships before Gate V**, on its own | A correctness fix on the existing corpus, and the bake-off depends on it | 2026-09-28 |
| D-11 | **Revised.** The badge and the filter are **v2**, shipping together | A language chip was deliberately deleted earlier because the corpus was monolingual; that reasoning expires exactly when a second language arrives. v1 delivers the data, not the chrome | revised 2026-09-28 |
| D-12 | The language filter is its own control, not an option inside the played/downloaded filter | The dimensions are orthogonal | 2026-09-28 |
| D-13 | **Withdrawn.** Serbian is not demoted; superseded by the D-29 roadmap, where it sits in tier 2 | Demoting on a Cyrillic-referenced large-v2 number plus two language lists skipped three checks costing about a day (§6.3) | withdrawn 2026-09-28 |
| D-14 | **Same-language retrieval only, via a separate keyword-only table.** Non-English chunks live in their own table with no vector column; no embedding model changes | A vector-less row **cannot** surface in a semantic result, which a row tag plus a filter cannot guarantee, and a zero vector would actively outrank most real results. It also leaves the existing table untouched, avoiding the stale-index outage a column addition forces. Cross-lingual semantics is v2 | revised 2026-09-28 |
| D-15 | **Withdrawn.** No embedding-model change in v1, so its blast radius is moot | Superseded by D-14; findings kept in v2 doc §7 | withdrawn 2026-09-28 |
| D-16 | **Withdrawn.** The flag gates the pipeline; visibility is controlled by **when the feed is added to the production feed list** | There is no per-episode serving gate: about 32 modules walk the corpus independently and the indexer walks metadata directly, so a catalog filter would not stop search, CIL, MCP or digest. A separate corpus root was considered and rejected: one corpus, no split. Which feed is in the production feed list is config, not code | withdrawn 2026-09-28 |
| D-17 | **Withdrawn.** Nothing about labelling or gating ships in Phase 2 | Superseded by D-36 and D-37 | withdrawn 2026-09-28 |
| D-18 | Decisions here graduate to **ADRs** as they are implemented | The engineering process puts decisions in ADRs; this many living only in an arc note is process drift. V.4 is the first | 2026-09-28 |
| D-19 | **Translation runs after transcription, diarization and naming, before summary**, in **one** seam inside `generate_episode_metadata` | Summary output feeds GI topic labels and KG topics, so translating later gives English insights on Greek topics and fragments cross-episode identity. One seam covers ASR, cache hits, direct downloads, publisher transcripts and every reprocess cascade; "after transcription" names a seam that does not exist for publisher-transcript episodes | refined 2026-09-28 |
| D-20 | **A native-speaker reviewer is replaced by an LLM judge**, validated by fault injection | The reviewer was never identified, had no protocol, and gated Phases 2 to 4. The protocol and its three trust rules are in v2 doc §9; they apply to V.3 | 2026-09-28 |
| D-21 | **The normalizer is trivial, and odd input is an onboarding task** | Lowercase, primary subtag, keep `language_raw`. No `und`/`zxx`/`mul` policy, no three-letter mapping, no script parsing. Feeds are onboarded manually a couple of episodes at a time, so a human inspects every one; a defensive code branch for input that process never passes is machinery for nothing. The registry skips anything not `enabled`, and the per-feed override (S0.2) is where a wrong tag gets corrected | 2026-09-28 |
| D-22 | **The local Whisper tier cannot rescue a DGX outage.** The DGX profiles hold (`resilience_failure_strategy: hold`) instead of falling over, and the local provider refuses non-`en` | The DGX Whisper is one multilingual model; you pass the code. The local tier defaults to `base.en` and cannot usefully transcribe anything else. Without it prod has **no language-driven model selection at all**, which deletes the per-episode model-resolution work outright. The first plan was to remove `whisper` from the profiles' chains; the shipped design keeps the chain populated (a validator requires a non-DGX escape hatch) and makes it inert with `hold`. The provider stays for the profiles where it is primary | 2026-09-28; implemented as `hold` |
| D-23 | **No change to the episode status `Literal`** | `status="skipped"` plus a reason for an unsupported language, `status="failed"` plus a reason for a transcription failure. A `skip_reason` pattern already exists. `translation_pending` is a translation-stage outcome in the ledger, not an episode status | 2026-09-28 |
| D-24 | **No transliteration and no alias minting. Speaker labels are carried verbatim** | Every tier-1 language is Latin script and a person's name is usually the identical string across them, so there is nothing to convert. Labels still bypass the translation model, which would rename the same person inconsistently between units. Revisit only when a non-Latin-script tier is enabled (v2 doc §5) | 2026-09-28 |
| D-25 | **The transcript defaults to English, with a control to switch to the original** | The rest of the app (summary, insights, search) is English, so a source-language transcript by default is the inconsistent choice. The control is in the transcripts panel and ships in **v1**. It must serve the full-timeline English, not the ad-free analysis base, or it desyncs from the audio where ads were cut | 2026-09-28 |
| D-26 | **`LanguageBadge` is built in v1 as the transcript control; badges as metadata decoration stay v2** | Splitting the component from its placement keeps the earlier reasoning intact: a badge on every show in a monolingual corpus was noise, but a control where there is an actual language choice to make is functional | 2026-09-28 |
| D-27 | **One translation model, chosen for breadth and for running reliably; the comparison is v2** | v1 needs a model that is good enough across the tier-1 languages, not the proven best of five on six axes. Serbian is explicitly **not** a selection criterion. Catalan is the only tier-1 language where candidates differ (MiLMMT-46-12B covers it, LMT-60-8B does not), so if Catalan is in the initial set that narrows the choice | 2026-09-28 |
| D-28 | **Gemma's terms impose nothing on outputs** | §3.3 of the terms: *"Google claims no rights in Outputs you generate."* No attribution, no notice, no pass-on for generated text; pass-on applies only to redistributing the model or a derivative, which the pipeline does not do. So licence is **not** a differentiator between the candidates: pick on quality and whether it runs. GDPR is not a multilingual question either: the corpus already holds attributed statements by named people, translation adds no new category, and it needs its own legal review rather than a line in a design doc | 2026-09-28 |
| D-29 | **Language roadmap in three tiers**, seeded into the registry with only `en` enabled (`en`, `es`, `it`, `pt`, `de` and `fr` are enabled now) | **Tier 1** (the focus): Dutch, German, Italian, Spanish, Catalan, French, Portuguese, Swedish, Norwegian: every one under 10% FLEURS WER, five under 5%, and **all Latin script**, which is why D-24 holds. **Tier 2**: Russian, Serbian, Bulgarian, Romanian. **Tier 3**: Korean, Japanese, Chinese, Arabic. The tiers are market-ordered, not difficulty-ordered | 2026-09-28 |
| D-30 | **Keyword recall through the English tokenizer is accepted, measured on the pilot** | The search index applies English stemming, stop-words and accent folding to every language. For tier 1 that costs some recall (verb forms do not collapse the way English ones do) while accent folding helps. No pre-set threshold: look at how search behaves on the pilot feed. A per-language index table is only worth building if a heavily inflected tier-2 language is enabled | 2026-09-28 |
| D-31 | **Translation runs as its own service, and the first pick is TranslateGemma-12B** | A dedicated vLLM beside the existing Whisper and diarization services, intended as reusable translation infrastructure. The size choice is not a memory constraint; it is a quality-per-throughput choice. On WMT24++ the 12B scores MetricX 3.60 and Comet22 83.5 against the 27B's 3.09 and 84.4, so the step up is 0.51 and 0.9 while the 4B→12B step is 1.72 and 3.4: steep diminishing returns. The 12B also beats base Gemma-3-27B (4.04), so the fine-tune is worth more than the size. The 12B is faster on a per-unit workload of about 400 units per episode. Upgrade paths stay open: a 27B, or an FP8 27B | 2026-09-28 |
| D-32 | **Units are the translation context; sentences are the alignment atom** | A block of about 120 words cannot also be a subtitle cue or an ad-excision atom. The ad-free builder drops any segment overlapping an excised range, so unit-sized segments would discard up to about 45 s of real speech per ad boundary, and a 120-word cue is a paragraph. Numbered sentences in, numbered output of equal length, retry then fall back. **This is the one thing v1 cannot cheaply reverse**: changing granularity later re-translates the corpus | 2026-09-28 |
| D-33 | **Units carry a content key, and translations are remembered** | A translation memory keyed by `(source_language, src_text)`: a content-hash key beside the ordinal `unit_id`. **`model@revision` is deliberately not in the key** (revised 2026-09-30). Keying on the model means a change to the `translate_model` string invalidates the whole memory, so the next relabel of any translated show silently triggers a full re-translation. The goal that no text is attributed to a model that did not produce it is met instead by recording the model and prompt hash **per unit**: a mixed artifact reports both, and `build_provenance_block` lists both on a claim that spans them. Re-translating after an upgrade is an explicit operation: `pipeline_stage=translate_only --fresh-translation`. With the memory, a relabel or re-render costs zero GPU; without it every naming repair on a translated show pays for a full re-translation | 2026-09-28 |
| D-34 | **Superseded.** Speaker naming used to run on the English render after translation. Naming now runs on the source transcript before translation (see D-8) | The original reasoning: the naming cue matchers and NER are English and the one language-agnostic layer is closed-list, so a non-English feed's voices stay `SPEAKER_01`, which means no `SPOKEN_BY` edge and **zero position-bearing insights**. The design diarized anonymously, translated, ran the English matchers on the English text and re-rendered both transcripts, cheap only because of D-33. It was built and then reversed because naming anonymous non-English voices from the English render is unsolved, and an ASR'd translated episode stayed `SPEAKER_NN`. `workflow/naming_stage.py` is not in the tree | 2026-09-28; superseded |
| D-35 | **The transcript resolver carries a `purpose`, not one precedence** | `analysis` wants the ad-free text; `timeline` (the player, the viewer transcript route, the segments view) wants the **full-timeline** text. Collapsing both into a single precedence would desync the player from the audio, the drift `segments_view.py` exists to prevent. One resolver, two intents, and a written table of which reader has which | 2026-09-28 |
| D-36 | **No user-visible "translated from X" marker in v1** (**amended:** the listener app now labels translated quotes) | The listener should see one simple thing with no doubt attached. The chip is useful and it is v2 work alongside verification and quality. The honest consequence: **in v1 a listener could not tell a translated quote from a native-English one.** It matters most for quotes, since those can be passed on as somebody's words. Provenance is written on every claim (S2.11), so v2 adds the label without reprocessing. The amendment: the listener app labels a translated quote "Translated from <language>" in its briefs, recap quote, moments and topic takes (`translated_from` on the quote, insight and moment types); captures store the language they were made with and keep the label in saved items, share cards, the episode-notes document and the note-app export. Search and MCP still carry no marker; the page a result opens carries it | 2026-09-28; amended |
| D-37 | **A translated episode has full standing on every surface, exactly as an English one** | The pipeline believes the translation. No gating anywhere, no per-surface split, no fail-closed behaviour. Quality is what v2 is *about* (scores, verification, the label), and hiding output is not a substitute for it. The bet is explicit and mitigated by choosing a good model and by the Gate V check, not by withholding | 2026-09-28 |
| D-38 | **English is the default transcript language on every surface, including the player** | When a translation exists, both resolver purposes read English: the English text is the canonical file (D-44). So a Spanish episode plays Spanish audio with English text by default, which is the same single-path promise as D-1 carried through to what the listener sees. It follows D-37: serving the source language by default would be a per-surface split in everything but name. The consequence: with no marker (D-36 as first written) the default view of a translated episode was English text the listener could not tell was translated. The source language is never destroyed: it stays at `<base>.<lang>.*`, and `?lang=` exposes it as a choice rather than needing a reprocess | 2026-09-29 |
| D-39 | **One pipeline for every language. Stages are fixed; each stage evolves internally to handle more languages** | ASR → diarization → naming → translation → summary → GI → KG runs for every episode whatever its language. There is no per-language stage set: a stage that finds nothing to do on a given episode **records** that it found nothing, so `pipeline_composition_version` describes the code, never the content. The multilingual work is therefore about the hard-coded English assumptions inside individual stages, which §5.2 measured. **Corrects a defect shipped and reverted:** an English episode was given no translation block so its composition hash would not move, making two episodes off the same commit hash differently because one was Spanish. **One acknowledged exception:** `turns` is deliberately absent from `CANONICAL_STAGE_ORDER`, so adding that stage did not move the hash; the reason is stated at the exclusion in `processing_manifest.py` (`turns.json` is a structural view of an artifact, not a step in the graph). That reasoning expires when something reads it. The exception is a property of the code and identical for every language. `test_a_stage_outside_the_canonical_order_cannot_move_the_hash` pins it | 2026-09-29 |
| D-40 | **No stage overwrites another stage's output: the pre-naming render is kept as `<base>.anon.txt`** (**amended:** the extension writes it at diarization time; the part about re-rendering after translation no longer applies) | The pre-naming render is the only human-readable view of what the pipeline saw before it decided who was speaking, the first thing anyone debugging a naming failure wants. It is reconstructible from `.segments.json`'s `speaker` field (the frozen voice id, which naming never touches), so this is cheapness and clarity rather than recoverability. Written once at diarization time (`stage_hooks.AnonTranscript`), never rewritten; without an extension none is written. **`.txt` keeps its meaning**, the canonical named source transcript. **Separately:** S2.11's `en_sha256` must hash the **label-free** translation units in `translation.json`, not the named English render, or re-running naming would invalidate the provenance on every claim for a reason unrelated to the translation. Translation units are label-free by construction (D-24) | 2026-09-29 |
| D-41 | **There is no `multilingual_ingest` flag. Multilingual ingest is a core capability; `enabled` in `config/languages.yaml` is the gate** | The flag was added in S2.2 and removed. It was redundant with the gate that exists, in a way that could only produce incoherent states. `decide_translation` is reached only for an episode that is non-English and past the S0.8 gate, which means its language is `enabled: true`. Of the four combinations of (enabled, flag), two never consult the flag at all and one is the working case. The fourth, enabled with the flag off, is an approved non-English episode with a transcript and no intelligence layer, because §5.3's completeness gate then blocks summary, GI and KG. That is exactly what a failed translation produces, so the flag's only unique contribution was a way to reproduce a failure state deliberately. **Its one real effect was a defect:** defaulting to `false` with no committed profile setting it, Phase 2 could not run from any profile while both DGX profiles wired the translator endpoint. What survives beside `enabled` is `is_translation_configured`, a deployment fact: a language enabled with no translator deployed is a misconfiguration, recorded as `translator_not_configured` | 2026-09-30 |
| D-42 | **Amended: the show's name, description and category are now translated, once per feed. The episode title and description are translated for every non-English episode.** | The original decision was "the episode title is translated; the show name is not". The model turned a Spanish show name into an English one, and a show's name is its identity: renaming changes what the feed *is* on every surface, in search and in a listener's saved library. That was the reason to leave it alone. The amendment: the app is English, and a show's identity is its feed id, not its name, so a non-English show is served under an English name, description and category with the source kept beside each. They are translated once per feed per run, before the episodes, into `feeds/<feed>/show.translation.json` (one writer, so concurrent episodes cannot give a show two names); each carries the hash of its source, and a text that failed is sent again on the next run. A category maps to Apple's category list when it can. The **transcript body** keeps the show's name as spoken unless `translation_protect_names` is on. Episode titles and descriptions go into `<base>.translation.json` as `title_en` and `description_en`, are **best effort and not part of the §5.3 completeness gate** (a failed title cannot make a complete episode read as `failed`), and fall back to the source text on failure. An English description is used only when every link, address and handle of the source survived (`translation/english.py`). When the transcript cannot be translated (no diarized screenplay, no transcript), the title and description are still translated and the ledger status is `skipped` with a `skip_reason` | 2026-09-30; amended |
| D-43 | **`enabled` gates ingest and nothing else. Withdrawing a published language is a separate command, not a config state** | Disabling a language that already has episodes stops new ones arriving and leaves the existing ones fully served. A one-line YAML edit must not silently change what listeners can see: `enabled: false` has no confirmation step and no log line, so a typo's blast radius would be a content outage discovered later. Filtering reads by language would break D-39 by putting a language branch into search, the rails, recommendations and the API. Rollback is an operator action with a blast radius, so it deserves a command with a dry run and a stated reversal. Withdrawal therefore lives in `language_withdrawal.py`: it removes the language's episode rows from the **search index** only, leaves the corpus untouched, and is undone by an ordinary reindex, so there is no `withdrawn` flag for the rest of the system to learn. It refuses `en` and refuses a tag the registry never declared, because reporting "nothing to withdraw" for a typo would be its worst outcome. **Stated limit:** episodes stop appearing in search, the rails and recommendations, but a saved link or library entry still resolves and plays. Making a language completely unreachable is a corpus deletion, which is irreversible and out of scope | 2026-10-01 |
| D-44 | **English is the file with no language suffix, swapped in all or nothing; the source moves to `<base>.<lang>.*`** | Every generic reader opens the canonical file with no status check, and English is the default for the player (D-38). So a partial English render would be consumed as if it were whole. The English render is swapped into `<base>.txt` and `<base>.segments.json` atomically, and only when **every** unit succeeded; the threshold is zero failed units, not a percentage, because one dropped unit can be the pivot an episode turns on. The source body moves to `<base>.<lang>.txt` and `<base>.<lang>.segments.json`. The swap having happened is the completeness signal (`translation_swap_happened`). A failed unit leaves the canonical file as the source and the ledger records which units failed, the resume state a repair reads. The resolver then needs no English head (§4, S2.1b). This replaced the first layout, which wrote the render beside the source as `<base>.en.txt` | before v1 merged |

## 8. Open decisions

**None.** The last one, whether the Positions gate should be fail-closed everywhere or split by surface,
dissolved when the gate left v1 entirely (D-5 withdrawn, D-37). Everything else was closed in the
2026-09-28 decision pass; see D-21 … D-37 and the withdrawn items D-13, D-15, D-16, D-17.

Two questions dissolved rather than being answered: the non-diarized-episode category does not exist
(diarization is a mandatory core stage with a strict validator), and there is no local-transcription-tier
question once that tier cannot rescue an outage.

Record new open questions here as they appear; do not let a settled decision drift back into this list.

## 9. Notes on later changes

Dated notes on what was found or changed after the first design. Decisions go in §7 with a D-number,
facts about the code in §5, claims found false in §5.4, and anything deferred in
MULTILINGUAL_ARC_V2.md, never deleted.

### How the plan took its shape

The plan was reshaped by several reviews before it was built.

- **v1 was trimmed against one test:** v1 is a working pipeline and product end to end; v2 is translation
  quality and fine edges. That moved quality estimation, source verification and the operator worklist,
  the badge and the language filter, all three turns consumers, and cross-lingual semantic retrieval to
  [MULTILINGUAL_ARC_V2](MULTILINGUAL_ARC_V2.md). The native-speaker reviewer was replaced by an LLM judge
  validated by fault injection (D-20), removing the arc's only human dependency.
- **The trust apparatus left v1 entirely** (D-36, D-37): the pipeline believes the translation. A v1
  read-time gate would only ever have hidden every translated claim, because nothing in v1 could verify
  and therefore nothing could release. That meant paying for translation and extraction to produce data
  nobody could see. D-5 and D-17 were withdrawn and S2.12 was deleted. The honest cost: in v1 a listener
  cannot tell a translated quote from a native-English one.
- **An architecture review changed the plan's shape** and found three things cheap now and a corpus
  re-translation later. (1) Speaker naming on non-English was unassessed and decides whether the product
  works at all (§5.2). (2) The unit of about 120 words was the wrong atom for subtitle cues and ad
  excision, so sentences became the alignment atom (D-32), the one thing v1 cannot cheaply reverse.
  (3) "One resolver" as first written would desync the player, so it carries a `purpose` (D-35). The
  translation memory (D-33) is what makes relabels free and stops every naming repair paying for a
  re-translation. The plan gained a Phase −1 for the resolver refactor and the allow-list test.
- **A quality check on the plan's own facts:** a claim that a 27B model would not co-reside was wrong, and
  the served model is FP4 rather than bf16. The ad-excision gap was split out as its own defect rather
  than arc scope.

### What the translator does wrong while reporting success

Measured against TranslateGemma on a GPU host (174 requests over 47 turn-bounded units of a Spanish
fixture transcript plus 11 deliberate outliers; two passes at concurrency 1 and one at 4, 2026-09-29).
The resilience design had been aimed at failures that announce themselves. Those are almost absent: 1 of
58 units hard-failed (a 1,740-word unit, timeout, deterministic). What threatens the corpus is output that
comes back `finish_reason: stop`, non-empty, and wrong:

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
  slightly but really. S2.11's `en_sha256` cannot be a reproducibility check, and a retry of an identical
  request can succeed.

**Consequence for the resilience design.** The two-class split stands, but the emphasis inverts. The work
is output validation (`reject_translation_output`: commentary, option lists, a length floor), a size cap at
unit packing taken from a token budget (the longest real turn was 41 words, so turn boundaries alone do
not bound it), and the RFC-124 §5.3 completeness gate so a flagged unit cannot reach summary, GI and KG.
Latency: p50 5.6 s, p95 13.7 s, p99 92 s per unit at concurrency 1; 4.8 tokens per second at concurrency
1 against 5.2 at concurrency 4.

### The first real translation end to end, and three findings no test had

47 units against the live translation service, translation only. Everything the design predicted held
(see V.7). What the run found:

1. **Naming silently skipped, and the episode was left with anonymous labels.** `run_translation_stage`
   took a `feed_language` argument and the naming stage did not, so naming could only see the feed's tag
   through `cfg.feed_declared_language`. The run passed the tag to translation only, and got
   `translated, source_language=es (rss), english_ready=True` beside `not_deferred, voices=0`: a complete
   English set with no guest, no `SPOKEN_BY` edge and no position-bearing insights, silent because
   `not_deferred` is a legitimate state. Both stages now resolve through `resolve_config_language` from the
   same inputs, and a test asserts they agree on every shape. This was the second time one question
   answered through two channels bit the arc; the first was `transcription_language` against the metadata
   writer.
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

### Changes after v1

- **The deadline credit exists.** An early note recorded that the credit described under S2.2 was never
  implemented, and that a long translation counted toward "METADATA GENERATION OVERRAN". The stage now
  runs under `excluded_from_deadline()` (`utils/timeout.py`), which pauses the deadline while the block
  runs, for the episode stage and the show-texts step.
- **Naming order.** The reversal of D-34 is recorded in S2.6, D-8 and D-34: naming runs before
  translation.
- **Translation covers metadata.** The title and description of every non-English episode, and the show's
  name, description and category (D-42). The stage's run summary records each text's outcome as
  `metadata_texts`.
- **The English render keeps each source turn's voice fields** (`speaker`, `speaker_role`, `voice_type`),
  so every reader of the English segments sees a typed voice (`translation/artifacts.py`).
- **Ad cut languages.** The extension's ad cut now also runs a German row on every text. The English-render
  approach of §5.2 hazard 4 is unchanged.
- **Registry.** `es`, `it`, `pt`, `de` and `fr` are enabled in `config/languages.yaml`.
- **Open measurements:** the cross-model translation benchmark (V.3b), the keyword recall number (the
  index-rebuild check in S2.13), and the detector vocabularies for non-English text, which run only on source text and so are
  readiness measurements, not live-path ones.

<!-- Append new entries above this line. Decisions go in §7 with a D-number; facts about the code go in
     §5; claims found false go in §5.4; anything deferred goes in MULTILINGUAL_ARC_V2.md, never deleted. -->
