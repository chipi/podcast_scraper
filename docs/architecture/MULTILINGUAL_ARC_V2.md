# Multilingual ingest: v2 arc notes (continuation)

This page is the plan for the multilingual work that v1 deliberately left out: translation quality, the
trust machinery that lets translated claims count, the surfaces that make language visible, and the
retrieval work that needs a different embedding model. It is for contributors deciding what to build after
[MULTILINGUAL_ARC](MULTILINGUAL_ARC.md), which scopes **v1: a working pipeline and product, end to end.**
At the end you know what each deferred item is, why it left v1, and which parts are already built.

- **Status**: planned. Built so far: the "Translated from <language>" label on translated quotes (the
  listener-app part of the label item), the language badge on show and episode items, a per-language
  naming vocabulary in the extension, and a language check on the transcript (partly). Everything else
  here is not built.
- **Relationship to v1**: strictly downstream. Every item here was in v1's plan and was moved out, with
  the reason recorded. Nothing was dropped.
- **Notation**: "v1 D-37" means decision D-37 in the
  [v1 design decisions](MULTILINGUAL_ARC.md#7-design-decisions); "v1 doc" means the v1 page.

---

## 1. Why this document exists

v1 is a working pipeline and product end to end; v2 is translation quality and fine edges. Apply this as a
test to every item: **does the pipeline work end to end without it, and is it about quality rather than
function?** Everything that failed that test moved here.

This is a separate document, not a "deferred" table, because a table of deferred items gets skimmed and
then goes stale. This page keeps each item with its reasoning, so the work starts from a plan.

Each theme below needs its own PRD or RFC before it is built. Where a design already exists in an RFC,
this document points at it instead of copying it, so there is one source of truth per design.

## 2. What is in v2, and why it left v1

| Theme | Items | Why it is not v1 |
| --- | --- | --- |
| [Claim verification](#3-claim-verification) | source-grounded verification, the review worklist, the read-time Positions gate, labelling translated content | v1 ships translated claims **present** on every surface (v1 D-37): a translated episode has full standing, exactly as an English one, because a gate with no verifier able to release it just hides output permanently. v1 believes the translation. What v2 adds is the machinery to *check* that belief (verification) and the gate that can then act on it, not permission for translated claims to appear |
| [Quality estimation](#4-quality-estimation-and-calibrated-bands) | per-unit quality estimation | Needs a translated corpus to calibrate against, which does not exist until v1 has run |
| [Language visibility](#5-language-visibility-badge-and-filter) | the badge, the filter | A badge and a filter over a single-language corpus are dead controls. A language chip was deleted for exactly that reason |
| [Turns consumers](#6-turns-consumers) | speaker attribution by turn, turn-bounded chunking, sentence-granularity cues | Independent English-corpus improvements. v1 needs `turns.json` to *exist*, not to be consumed |
| [Cross-lingual retrieval](#7-cross-lingual-semantic-retrieval) | multilingual embeddings | Needs a multilingual embedding model, which re-embeds the whole corpus and risks English search quality |
| [Word-level anchors](#8-word-level-anchors) | forced alignment | Per-language aligner checkpoints; the artifact is already forward-compatible |
| [Also deferred](#10-also-deferred) | the model comparison; transliteration and identity aliasing; the language-ID check; the tier-3 prerequisites | Each is quality work or waits on a trigger described there |

## 3. Claim verification

**What v1 does instead.** v1 writes the translation provenance block on every claim (`translated`,
`source_language`, `unit_ids`, `en_sha256`) and then **believes the translation**. A translated episode has
the same standing as an English one on every surface, with no gate (v1 D-37). The provenance is recorded
so that everything in this section can be added later without reprocessing: verification writes an outcome
onto claims that already carry their unit references, the gate reads that outcome, and the label reads the
same block.

**Why the gate belongs here and not in v1.** A gate is only meaningful if something can release
what it holds. In v1 nothing verifies, so a gate's only possible behaviour would be "hide every translated
claim, permanently": paying for translation and GI to produce data nobody can see. The gate needs the
verifier first, so the verifier is built before the gate.

| Item | What it does |
| --- | --- |
| **Source-grounded entailment verification** | Take an English claim, pull the source-language sentences it was extracted from plus one turn of context each side, and ask a model whether that source supports the claim: `supports`, `contradicts` or `insufficient`, constrained to JSON, with the record written to the node. Includes the cross-model re-translation fallback on `insufficient`, and that fallback triggering the invalidation path v1 builds. Batched per episode |
| **Review worklist** | A JSONL export plus a minimal Workbench view of contradicted and unverified claims: source and translation side by side, audio timestamps, and verify, reject and re-translate actions with the reviewer recorded. It is empty until verification produces flags, which is why it moves with verification |
| **The read-time Positions gate** | Withhold a translated claim from position-bearing surfaces until it is `verified`. It needs verification first (v1 D-5, D-37). Two predicates, not one: an **edge** predicate for what gets verified (SPOKEN_BY-supported ∩ `ABOUT` ∩ `insight_type == "claim"`; that type filter is a caller-overridable default) and a **property** predicate for what renders. A test must show the first is a superset of the second, or translated non-claim insights would be excluded permanently rather than pending. It applies to **nine** surfaces: `position_arc`, `topic_conversation_arc` (via `topic_timeline`), `topic_timeline_merged`, `person_profile`'s insights-by-topic, `topic_perspective_leaders`, `topic_perspectives` (which feeds the listener app *and* OG share images), `app_gi_view`'s episode stance display, `search/relational_queries.positions_of` and neighbours (which read `CorpusGraph`, not `gi.json`), and `enrichment/enrichers/topic_consensus.py` (write-time, but it loads `gi.json` itself, so the same property predicate applies at its run time). Whether the gate is fail-closed everywhere or split between surfaces that *assert* a position and those that merely *describe* is a product judgement to make then |
| **Label translated content wherever it renders** | The "Translated from <Language>" marker (v1 D-36). It is not one chip: the marker has to survive every boundary that drops node properties: the app's insight and quote types, the MCP `InsightSummary` and `SupportingQuote` contracts, `hybrid_search._to_search_result` (Lance rows carry no `translated` column, so a translated quote is served as verbatim speech in search, digest and trending), `server/og/build.py` share cards, and **snapshots**, since favourites and captures are copies that a read-time change can never reach. It matters most for **quotes**, which can be passed on as somebody's words. **Built:** the listener app's quotes, insights, moments and topic takes carry `translated_from` and the player shows the label; captures store it, and share cards, episode notes and the note-app export print it. **Not built:** search rows and MCP contracts, and the digest email template, which does not yet render the `quote_translated_from` its payload carries |

**Sequencing.** Verification is the single highest-value item in v2, because it is what turns a Greek
episode from "readable" into "counts towards the corpus's primary signal". If v2 is built in pieces, it
goes first.

## 4. Quality estimation and calibrated bands

**Why it is not v1.** The original reasoning had two parts and one has since dissolved:

- **Still true**: calibrating a band means fitting thresholds against labelled units, and there is no
  translated corpus to sample until v1 has run. Quality estimation cannot precede the thing it grades.
- **No longer true**: the calibration labels needed a native speaker. With the LLM-as-judge approach (§9)
  they do not. So quality estimation waits on sequencing alone.

| Item | What it does |
| --- | --- |
| **Per-unit quality estimation with per-language calibrated bands** | Score every `(src_text, en_text)` pair with a reference-free quality-estimation model; map scores to green, amber and red per (language, translation model revision, estimation model revision); propagate the **minimum** band over the units a claim cites; use `band = red` as a verification trigger for the non-position claims v1 leaves unchecked; show a confidence marker for amber and red only. Requires licence verification for the estimation checkpoint: MetricX-24 and the Unbabel COMETKiwi and xCOMET family are the candidates and several carry non-commercial terms |

**A caution.** TranslateGemma's own technical report states it was optimised with "an
ensemble of reward models, including MetricX-QE and AutoMQM". If the translation model and the
estimation model come from the same lineage, the estimate is partly marking its own homework. Pick an
estimation model from a different family, or treat agreement between them as weak evidence.

## 5. Language visibility: badge and filter

**Requirements**: PRD-047 FR7. FR7.1 (the API field) is v1; FR7.2 to FR7.5 are here.

**Why it is not v1.** A language chip on the show page existed and was removed
because every show in the corpus was English, so it was a constant that cost a line wrap in a narrow
column. That reasoning is correct while the corpus is monolingual and stops applying the moment it is not.
Reinstating the badge in v1 would re-add what was deleted, to display a value that, until v1's parsing work
landed, was the run configuration rather than the feed's own tag. So the badge and the filter ship
together, when there is a second language to distinguish.

**The component itself is built in v1**, because the transcript language control needs it (v1 D-25, D-26).
What is deferred is *placement as metadata decoration* on episode rows, tiles, cards, show rows and the
shows library. The badge item is a rendering item, not a component item.

| Item | What it does |
| --- | --- |
| **`LanguageBadge` across both apps** | A compact squared chip with the uppercase code on episode and show items and the Workbench shows library. Includes translated UI strings, a language display-name source so the aria-label reads "Greek" not "EL", a contrast check, end-to-end specs in both apps, and a UX spec. It omits the badge rather than guessing when the language is unknown. **Built:** the badge is on show and episode items in both apps, contrast is checked by an accessibility audit on the page and by a worst-case plate check over artwork (which the audit cannot judge). It is not placed on the Workbench show detail header. It was built ahead of the filter because it only needs a second language to exist; the filter waits for the toolbar refactor |
| **Filter shows and episodes by language** | A language control in the listener episode toolbar (single-select today), on show browse, and in the Workbench library filter bar, reusing the type filter. Its **own** control, not an option inside the played or downloaded filter, so "Greek and unplayed" stays expressible. It renders only when the corpus holds more than one language |

## 6. Turns consumers

**Why it is not v1.** v1 needs `turns.json` to exist, because translation units are defined as sentence
groups inside a turn. It does not need anything to *read* turns. All three consumers are independent
English-corpus improvements with standalone value, so **any of them can be pulled forward** if English
quality becomes the priority, without touching the multilingual work.

| Item | What it does |
| --- | --- |
| **GI speaker attribution by turn lookup** | Replace regex-over-transcript-text with a char-span binary search into turns; keep regex as the fallback when `turns.json` is absent. Gated on replaying a recorded set of several thousand quotes and reporting the full transition matrix: zero name-to-different-name transitions are required to flip the default |
| **Turn-bounded search chunking** | Chunk within turn boundaries so a window cannot span a host's question and a guest's answer; `SegmentDocument` and the LanceDB segment schema gain `speaker_ids` and `turn_ids`; retrieval eval reporting recall@k and speaker precision. It carries a schema bump and therefore a reindex, so **coordinate with any other schema change** so one rebuild covers both |
| **Player sentence-granularity cues** | Optional `?granularity=sentence` on the segments contract, serving sentence cues from `turns.json` so subtitles and tap-a-quote use complete sentences instead of raw 5 to 15 s Whisper fragments. The default stays raw segments |

## 7. Cross-lingual semantic retrieval

**Analysis**: RFC-124 §6.2 explains what v1 does and why it stops there.

**What v1 delivers.** Both layers are indexed, the source-language transcript and the English analysis
transcript, each chunk tagged with its language. A Greek query reaches the Greek chunks lexically; an
English query reaches the English chunks. Both land on the same episode. A Greek episode **does**
participate in semantic search, through its English translation layer.

**The one hole v1 leaves**: a Greek query that needs *meaning* rather than words. Searching Greek for
"inflation" finds passages containing that word, not a passage discussing rising prices without it. Greek
keyword recall is also somewhat weakened by the index's English tokenizer (stemming, stop-words, accent
folding).

**Why closing it is v2.** It requires a multilingual embedding model, and that means: re-embedding all
existing English episodes; a vector-dimensionality change, which is a stored-schema change, so the index
goes stale and search answers "no index" until a full rebuild completes; and a real risk that **English
retrieval gets worse**, because a multilingual model of a given size is typically weaker on English-only
tasks than an English specialist. For a corpus that is overwhelmingly English, that is a large global
downside for a small local upside. The existing evidence (an eval of 25 queries on a synthetic fixture with
no CI gate) is not enough to decide. The swap also ripples into the insight-cluster artifacts, topic
clustering, `search/query_router` and `search/quality_metrics.py`'s hardcoded `_ZERO_VECTOR_DIM = 384`.

| Item | What it does |
| --- | --- |
| **Multilingual embeddings and cross-lingual search** | Swap `vector_embedding_model` for a multilingual encoder; re-enable non-English chunks on the dense stage; bring along the artifacts and constants built on the hardcoded MiniLM default; dimensionality migration with a reader-support bump; full reindex with build-then-flip cutover and a rollback snapshot. **Gated on an eval set built from `search/query_log.py`**, so an English regression is detectable |

**When this becomes valuable.** The trigger is the application being internationalized, so that people can
search in any language. If a full reindex is being run for another reason at that point, fold this into it
rather than scheduling a second outage.

## 8. Word-level anchors

| Item | What it does |
| --- | --- |
| **Forced alignment for word-level timing** | Sentences gain `words: [{char_start, char_end, start_ms, end_ms}]` and `timing` becomes `word_aligned`. Needs per-language wav2vec2 aligner checkpoints, pinned per [ADR-155](../adr/ADR-155-pin-every-model-checkpoint.md). `turns.json` is already forward-compatible: additive fields only, no schema break |

## 9. The LLM-as-judge substitution (applies to both v1 and v2)

This is the mechanism several v2 items depend on. It replaces a dependency that had no owner.

**What it replaces.** v1's quality gate originally required a **native-speaker reviewer** per candidate
language to judge whether translations preserved meaning. v1 needs an evaluator that does not depend on a
native speaker, and an LLM judge replaces one: a strong public model, used for evaluation and calibration.

**Protocol, wherever a judge is used.** Per unit the judge receives the source text, the English text, and
one turn of source context each side, and returns structured JSON: `meaning_preserving` ∈ {yes, minor, no},
`error_type` ∈ {negation, hedge, name, omission, register, other}, and a one-line rationale. Use
temperature 0. Record the model id, version and prompt version on every judgement, and commit the
judgements as an eval artifact so a gate decision stays auditable.

**Three rules that make it trustworthy:**

1. **Different family from the translator.** TranslateGemma was trained with MetricX-QE and AutoMQM as
   reward models, so a same-lineage judge may share its blind spots.
2. **Blind and shuffled.** The judge never sees which candidate produced which translation.
3. **Validated by fault injection, not by assertion.** LLM judges are biased toward fluency, and the failure
   mode that matters here *is* fluent, because a dropped "not" produces perfectly natural English. Before a
   judge's verdicts count for anything, inject the faults you fear into known-good translations (delete a
   negation, flip a hedge to a certainty, drop a clause, swap a name, invert a stance) and measure the
   per-fault-type detection rate. That number is the judge's own gate, it needs no human, and it targets
   the real risk far better than asking someone whether 60 sentences read well.

For gate-critical calls, run two judges from different families and treat **disagreement** as a flag
rather than averaging it: a cheap substitute for inter-rater reliability.

**What this does not solve.** The ASR quality check requires hearing the audio; a text judge cannot do it.
Options are an audio-capable model, or cross-ASR agreement (transcribe with two models, treat divergence as
a proxy) plus the FLEURS prior. Cross-ASR agreement is fully automatable and weaker than a native ear on
real podcast audio; do not imply parity.

**Trade-off.** A native speaker catches sarcasm, register, dialect and culturally loaded meaning a judge
may miss. The judge gives a large signal of *measurable* quality in place of a small signal of *assumed*
quality that was never actually obtainable.

**Scope boundary.** Use the public judge for **evaluation and calibration**: bounded episodes, auditable,
content exposure limited to a handful of episodes. Keep any **runtime** per-claim verification on the
[self-hosted GPU server](../guides/GLOSSARY.md#self-hosted-gpu-server-dgx), where it is private and
pinnable, rather than sending every claim from every translated episode to a public API. The
[language onboarding guide](../guides/LANGUAGE_ONBOARDING_RUNBOOK.md) shows the judge in use on
translated units.

## 10. Also deferred

| Item | Why it is not v1 |
| --- | --- |
| **The model comparison** | v1 picks one model for breadth across tier 1 and checks that it runs and produces sane output. The five-candidate × six-measurement comparison with calibrated thresholds is exactly "make translations better", and v1 D-7 means a model swap invalidates the earlier evidence anyway, so v2 re-measures from scratch regardless (v1 D-27) |
| **Transliteration and identity aliasing** | Not built at all in v1, because every tier-1 language is Latin script and a person's name is usually the identical string across them. The trigger is enabling a **non-Latin-script** language: tier 2 (Cyrillic) or tier 3 (CJK, Arabic). Then: canonical-name lookup, deterministic transliteration, and source-script forms written as aliases so one person does not become two (v1 D-24, D-29) |
| **Language-ID sanity check** | Partly built. A wrong feed tag is caught by the corpus audit and corrected with the per-feed override. A transcript that does not read as its show's declared language is refused (`languages_guard.transcript_language_contradiction`, [ADR-158](../adr/ADR-158-transcript-must-read-as-its-declared-language.md)), and `transcription/language_identification.py` names the actual language from three clips that must agree |
| **Tier-3 prerequisites** | Two v1 assumptions break for Japanese, Korean and Chinese and must be fixed before any of them is enabled: translation units are packed by **word count**, which is meaningless without spaces; and the speaker-name guard requires at least two tokens, so a single-token CJK name would silently un-attribute every quote in its turn |

## 11. Measurements

The items in §3 to §10 left v1 because v1 is defined as a working pipeline end to end and these are
quality or fine-edge work. The LLM-as-judge substitution (§9) removed the arc's only human dependency,
and several items rest on it. v1's tier 1 is entirely Latin script, which is why the aliasing work has
no v1 consumer. The two measurements below are the instruments the v2 work starts from.

### The parallel-translation grid and four measurements

Measured on 2026-10-03 with `google/translategemma-12b-it` at temperature 0 on the self-hosted GPU
server. Ten non-English fixtures were rewritten as translations of two authored English originals and
run through the pipeline: 10 episodes, 430 units, **0 failures**. The same model and prompt produced
the five committed first-episode captures, so all fifteen are directly comparable. The wall time was 28
minutes for the ten, including summary, GI and KG; translation is about 2.5 to 3 minutes of each
episode. No ASR ran (`transcribe_missing: false`; the `.vtt` twin is the source).

**What the grid is.** For each of three conversations, one feed holds the authored English **original** and
five feeds hold it translated into Spanish, Italian, French, German and Portuguese. The pipeline then
translates each back to English. Every machine-English render therefore has a known-correct reference
beside it, and the five renders of one conversation are mutually comparable. Unit packing came out at 43
units for all ten episodes, so comparison is one to one at unit level, not just document level.

1. **Round-trip variance is driven by idiom, not by language.** One conversation's title is descriptive
   and four of five languages converge on it. The other contains an idiom, and the five diverge sharply: one
   adds content absent from the source, one reframes, one is near-exact, one **mistranslates** a word, and
   one renders the idiom literally. German is simultaneously the worst on one episode and the best on the
   other, which is the caution against ranking a model or a language on one episode.
2. **A mistranslation is only visible because the original exists.** The wrong German title reads as
   plausible; it is wrong because the conversation is about a different subject, which the original says.
   This is the argument for the parallel-original design over back-translation scoring alone.
3. **Translation variance moves GI counts by about 20% on identical source content.** The same
   conversation, GI stage and model gave 36 to 44 insights, with only the English render differing.
   Downstream counts are not a stable measure of an episode unless the translation is held fixed.
4. **Ad excision on the English render diverges twofold for German and Portuguese on one episode.** On the
   conversation with one native ad the share of the English body removed was 8.3 to 8.8% in all five
   languages. On the conversation with four disclosed reads it was 11.0 to 11.3% for Spanish, Italian and
   French and 22.7 to 23.1% for German and Portuguese, about 730 extra characters, a turn or two of real
   conversation. The mechanism is not the obvious one: excision runs on the English body with English
   patterns, so this is the translation's word choice changing what the English ad patterns match, not a
   gap in German or Portuguese ad vocabulary. Which spans are cut is unverified; the text diff is the first
   thing to look at.

**Determinism**, as far as one observation goes: one episode's title came out identical across two
independent runs at temperature 0. That is one episode and one field, so it is not a determinism claim.

**What this does not measure.** Nothing here scores translation quality: there is no judge, no
reference-based metric and no human rating. These are artifacts of a working pipeline, useful as the
instrument the cross-model benchmark (v1 [Not yet measured](MULTILINGUAL_ARC.md#not-yet-measured))
points at. The five first-episode captures and the ten new ones share a model and prompt, so the grid is
internally consistent; a model change invalidates all fifteen together.

### The naming vocabulary is per-language, and what that did not fix

The conversion moved the naming word lists into per-language maps in the extension's naming vocabulary:
host detection, the roster, speaker resolution and the GI speaker check each read a per-language row, and
a fail-closed intersection advertises which languages have one. English is unchanged.

Not every English-only collection moved. A re-check against the extension's code on 2026-12-25 found
English word lists and patterns still outside the vocabulary in host detection, the roster and speaker
resolution. Some read the transcript, which is in the analysis language. At least one reads feed text,
which is not translated: the imperatives a show note opens a sentence with ("subscribe", "follow"), which
keep such a word out of a presenter's name in English show notes only. Measured when the conversion was made, 18 of 23 converted host-detection
patterns rebuild byte-identically, and
the five that differ do so only by wrapping a single literal or turning a positional group into a named
one, proven equivalent on 5,296 matches over 592 KB of fixture and test text.

**Three defects to guard against in a conversion.** Each stays live without failing a test, and each is a
different shape of the same mistake: a copy that looks complete but is not.

1. A cue pattern with eight English alternatives, extracted as a row of six, loses the progressive ("I'm
   speaking with X") and the inverted ("with us today is X") forms. These are whole introduction shapes,
   not variants.
2. A non-person-author marker list with 45 English markers, extracted as a row of 36, loses nine markers,
   including institution words whose comments record the measurement that put them there.
3. A German row that gains "von" by translation breaks host detection. "von" is German's genitive, and also
   its by-agent marker, the word every German host statement puts directly in front of the host. A guard
   built to stop an organisation name from reading as a person then removes the host of every German
   feed: four languages name their host and German names nobody.

Two further copy errors show up in an A/B comparison and not by reasoning: a generational-suffix list
that is confused with a credentials list, and an introduction-affiliation list that loses its two-letter tokens,
which exist so a short real surname is not read as a function word. The rows keep the live sets for both.

**The payoff, as recall.** `hosts_from_feed_statement` on a description that states its host in the first
sentence returned the empty set for every non-English row before the change, and returns the host for all
five languages now, with English unchanged. For precision, the publish gate refuses each language's own
role words and only its own: a role word plus a first name was publishable before and is refused under its
own language now, while a real full name survives in all six.

**One deliberate widening, which is not a no-op.** Three sites used to hold three different hand-written
copies of the self-introduction cue, although a comment claimed they matched the same vocabulary
(imported, so they could not drift). All four sites now read one `SELF_INTRO_WORDS` set, which adds "my
name's" everywhere and `i['’]?m`. This widens English recall on three paths and is unmeasured.

**What this does not do, which is the larger half.**

- The source language reaches the roster, speaker resolution and the resolution prompt, and a language that
  resolved but has no row reads nothing rather than English. The GI speaker check takes a language but is
  deliberately still called without it, because it reads the English body after the swap (v1 D-44).
- The publish gate is asked in the feed's language everywhere in the pipeline: it checks English union the
  language's row (a reject filter, so a union can only refuse more), and a source scan in the feed-language
  test enforces that every call site passes the language. Two one-shot cleanups are exempt by name.
- The name-shape character classes were widened from ASCII, and that is **not measured**. A wider class
  admits every character the old one did, but that does not make the output a superset: a wider class can
  move where a match starts or ends and so change what is captured. English naming can therefore move in
  either direction.
- **The five non-English rows are authored, not measured.** The English rows are gold-gated against a
  development set; nothing gates the others, and there is no non-English corpus to gate them against.
  These maps are the starting point for vocabulary that measurement discovers, not a substitute for it.
