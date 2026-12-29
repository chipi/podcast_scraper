"""Configuration constants for podcast_scraper.

This module contains all configuration constants that were previously defined
in config.py. Extracted to reduce config.py size and improve maintainability.

Constants are defined here; config.py re-exports them for backward compatibility.
"""

import math
import os
from typing import Optional

# General defaults
DEFAULT_LOG_LEVEL = "INFO"

# LLM JSON summaries: soft minimum in prompt; the count is a guide by length, not a limit
# (summarization/bullet_rule.py).
DEFAULT_SUMMARY_BULLET_MIN = 3
# How many summary bullets GI/KG may consume by default (ceilings; lower to save grounding cost).
DEFAULT_SUMMARY_BULLETS_DOWNSTREAM_MAX = 20
# Hard ceiling on Config.gi_max_insights, and the only bound a provider may impose on the
# insight count it is asked for. Providers previously clamped to a literal 10, which silently
# overrode the validated config value: every profile requested 12 and every provider rendered
# "Extract 10 key takeaways" into the prompt, so no run could ever exceed 10 insights.
# Raised 50 -> 200 so the DURATION-SCALED ceiling (duration_scaled_max_insights) can give a 4h
# episode room instead of truncating real insights at 50 (a corpus-baked cutoff). Interim; the
# full route-and-tag redesign is #1191.
GI_MAX_INSIGHTS_CEILING = 200
# Duration-scaled insight ceiling (interim, #1191): scale the configured gi_max_insights by episode
# length — 1x up to 1h, then +0.5x per 30-min unit, to 4x at 4h, hard-capped at
# GI_MAX_INSIGHTS_CEILING. A flat cap truncated long episodes; a high flat cap invited padding on
# short ones (a cap acts as a target). Multiplicative (not additive) so a small EXPLICIT cap is
# respected — gi_max_insights=3 stays ~3, it is not lifted to a floor.
GI_MAX_INSIGHT_UNITS = 8  # cap scaling at 4h (8 x 30-min units); beyond 4h stays at the ceiling
GI_CHARS_PER_HOUR = 55_000  # transcript-length -> duration proxy (~155 wpm; measured on prod-v3)
# Token budget per requested insight, floored so short requests still get room to answer.
#
# 150 -> 50, measured on prod 2026-08-31 across 7 GI calls on two episodes
# (prod_dgx_full / Qwen3-30B-A3B). An insight costs 12.8-20.6 output tokens; 150 provisioned
# 7-11x that. The oversize was not free: it is the rope a runaway generation hangs itself
# with. The model does not respect the count instruction (#1891) — it returned up to 1175
# insights for a ceiling of 100 — so a call either finishes small or runs flat into the cap.
# Observed bimodal: well-behaved calls used 1105-2814 tokens; runaway calls used the FULL
# budget every time, and were ~80% of all GI output tokens.
#
# 50 is chosen as the smallest value above every well-behaved call observed (2814 / 60
# insights = 47 per insight). It leaves good calls untouched and cuts a runaway ~3x.
#
# Truncating a runaway is SAFE here and is why a tight budget is the right lever: the caller
# keeps only the first ``max_insights`` anyway, and ``insight_salvage.salvage_truncated_lines``
# recovers the intact leading lines (455 and 543 insights recovered from truncated responses
# on 2026-08-31). We are cutting output we were already discarding.
#
# NOTE this constant is GLOBAL — it applies to the cloud path too, where the per-insight cost
# has not been measured. Revisit if a cloud model writes materially longer insights.
GI_INSIGHT_TOKENS_EACH = 50
GI_INSIGHT_TOKENS_FLOOR = 1024
# There is deliberately NO global context-window constant here (#2050).
#
# There used to be: LLM_NARROWEST_CONTEXT_TOKENS = 32_768, "sized to the narrowest model in the
# fleet". It made one deployment's serving flag into corpus policy for every provider — a Gemini
# Flash profile with a ~1M window was clipped to a budget derived from a DGX container's
# --max-model-len, and the episode ceiling for the whole pipeline came from the same place.
#
# A context window is a property of the MODEL AS DEPLOYED, so it is declared on the StageOption —
# already a provider/model/endpoint triple, i.e. a deployment — discovered from the server where
# the backend advertises it, and corrected by any 400 that names a real limit. Nothing is bounded
# unless one of those three said so. If none of them did, we do not know the window and must not
# invent one: send the prompt, let the server say, learn from the 400 (see
# _learn_context_limit_from_error / _context_clamp_token_budget, which retry on every overflow).
#
# Do not reintroduce a default here. A default is indistinguishable from knowledge at the call
# site, and that is the entire bug.
CHARS_PER_TOKEN_ESTIMATE = 4
#: Tokens held back for the instructions around the transcript in Ollama's summary clip, which
#: builds its prompt after the clip and so cannot count it. Every other stage reserves
#: ``ExtensibleProvider.prompt_tokens``, the prompt counted (#195): this fixed figure was below the
#: real overhead (the bundled-quote shell measures up to 2,476 tokens with prod's tokenizer).
GI_QUOTE_INSTRUCTION_TOKEN_RESERVE = 1_024
#: Tokens the scrape gate holds back for instructions. The gate runs before any provider exists, so
#: it has no prompt to count.
SCRAPE_GATE_INSTRUCTION_TOKENS = 1_024
# Reply budget for quote extraction. Was 512 in every provider, which tops out near 8-10 quotes —
# and a reply that overruns does not degrade gracefully: the JSON is cut mid-string, fails to
# parse, and the call yields ZERO quotes. Do not cap the top of the funnel; the QA and NLI gates
# below are what trim. 2048 leaves room for a densely-evidenced insight without inviting padding
# (the prompt forbids that), and unused budget costs nothing.
GI_QUOTE_RESPONSE_TOKENS = 2048
#: Chars-per-token used to SIZE a budget, as opposed to :data:`CHARS_PER_TOKEN_ESTIMATE` (4),
#: which describes clean English.
#:
#: A CEILING, FROM PRODUCTION, 2026-09-13. The staged quote path clips the transcript to
#: ``(32768 - 2048 - 1024) * 4 * 0.9`` = 106,905 chars, and vLLM rejected that prompt 508 times in
#: 30 days with an identical, deterministic count:
#:
#:     "you requested 2048 output tokens and your prompt contains at least 30721 input tokens,
#:      for a total of at least 32769 tokens"   (32,768 limit — over by ONE)
#:
#:     106,905 chars / 30,721 tokens = 3.48 chars/token
#:
#: 3.48 is a ceiling, not a measured rate: 30,721 is vLLM's own bound (limit - max_tokens + 1), not
#: a count, so the prompt held AT LEAST that many tokens and the real rate is at most 3.48.
#:
#: MEASURED, as evidence only (2026-12-25): prod's tokenizer (Qwen3-30B-A3B-Instruct-2507, offline,
#: no model call) over 1,117 transcript bodies of more than 80,000 chars on the rebuild clone gave a
#: minimum of 3.731 chars/token and a median of 4.36.
#:
#: The ratio below stays at 3.5, with the 0.9 margin, because it serves providers whose tokenizers
#: were not measured: it costs a little transcript on a tokenizer that does better, and a tokenizer
#: that does worse costs the stage. 3.5 with the 0.9 margin fits with real headroom (93,542 chars
#: -> ~26,881 tokens + 2,048 reply = 28,929 of 32,768), where 4.0 overflows by exactly one token,
#: 508 times.
#:
#: DO NOT RE-DERIVE THIS FROM ``tests/fixtures/transcripts/v2/*``. Those carry prod's FORMAT
#: (speaker labels, ``[00:00]`` timestamps) but far simpler vocabulary, and the DGX tokenizer
#: reports **4.44** chars/token for them — a figure that "proves" the 106,905 budget fits when
#: production proves it does not. Real shows carry proper nouns, names and domain jargon, which
#: tokenise far worse. This exact mistake was made during #2050: the fixture measurement was used
#: to revert 3.5 to 4.0, which would have shipped the overflow it was meant to fix.
#:
#: The authoritative source is the server's own tokenizer. The rejection text states a bound on the
#: prompt, not its count. Everything else is an estimate.
CHARS_PER_TOKEN_BUDGET_RATIO = 3.5

#: Headroom on top of the pessimistic ratio. Over-estimating costs a little transcript;
#: under-estimating costs the entire stage for that episode.
CONTEXT_BUDGET_SAFETY_MARGIN = 0.9


def scrape_gate_budget_chars(
    context_tokens: Optional[int],
    *,
    response_tokens: int,
    instruction_tokens: int = SCRAPE_GATE_INSTRUCTION_TOKENS,
    safety: float = CONTEXT_BUDGET_SAFETY_MARGIN,
) -> Optional[int]:
    """Chars of transcript that fit *context_tokens* once the reply and instructions are reserved.

    The character budget, at the pessimistic rate, for the one caller with no provider to ask: the
    episode gate at scrape time (``workflow/stages/scraping.py``). Every LLM stage clips through
    the provider base's ``clip_transcript_to_budget`` (#195), which counts where it can and
    otherwise estimates at this same rate, with the prompt it sends counted as the reserve.

    Before #2050 each site carried its own literal: 120,000 chars for insight extraction, 120,000
    again for KG, 50,000 for bundled quotes, 106,905 for staged quotes, 25,000 for the megabundle,
    and nothing at all for ``summarize()``. None of them could see the window they were supposed to
    fit. Fixing one moved the overflow to the next; that is why #1893 reopened four times.

    ONE bound is deliberately NOT derived from here: ``_SPEAKER_DESCRIPTION_MAX_CHARS`` (8,000).
    That call sends no transcript, only an episode description, and the bound exists to stop a
    publisher's show-notes dump (137,398 chars on one show) rather than to fit a window —
    8,000 chars is ~2,300 tokens and fits every window in the fleet. Deriving it would make it grow
    with the window for no reason. See #2011.

    Takes the window as an ARGUMENT rather than reading a module constant, because the window is a
    property of the model as deployed: the same code serves Gemini Flash at ~1M and the DGX vLLM at
    32,768. A global constant sized to the narrowest model made one deployment's serving flag into
    corpus policy for every provider.

    ``context_tokens`` of 0 or None means **the window is not known** — no StageOption declared
    one, the server did not advertise one, and no 400 has taught us one. Returns ``None`` for that,
    meaning "do not bound". It does NOT substitute a default: a default is indistinguishable from
    knowledge at the call site, which is precisely how a 32,768 serving flag became the clip for a
    1M-token model. An unbounded prompt that overflows gets a 400 whose message names the real
    limit, and the retry path clamps and re-sends — so not knowing is self-correcting, while
    guessing is not.

    Returns 0 when the window IS known but its reserves alone exhaust it; the caller must refuse
    rather than send a prompt that cannot fit.
    """
    if not context_tokens or context_tokens <= 0:
        return None
    usable = context_tokens - response_tokens - instruction_tokens
    if usable <= 0:
        return 0
    return max(0, int(usable * CHARS_PER_TOKEN_BUDGET_RATIO * safety))


# Chars of speech per minute, at ~150 wpm. Turns a transcript budget into an episode duration —
# computed by whoever knows the budget, which is never this module (#2050).
CHARS_PER_MINUTE_OF_SPEECH = 840

# Value gate replies with one small integer per insight, as JSON. Cheap, but budget it from
# the insight count rather than a literal — that literal is how the last three ceilings bit us.
GI_VALUE_GATE_TOKENS_EACH = 24
# Insight generation ran at a hardcoded 0.3 in every provider, ignoring the configured
# temperature entirely. The pipeline was therefore never reproducible: the same config on
# the same 3 episodes produced 28.0 vs 18.3 insights/episode and 1.51 vs 6.00
# quotes/insight, with grounding landing either side of the 80% floor (79.8% vs 94.5%). Evals
# be able to pin this to 0.
GI_INSIGHT_TEMPERATURE_DEFAULT = 0.3

# The registry's researched ceiling (provider_chunked_gated_v3). Kept equal to the registry by
# test_the_config_default_is_not_a_trap: a caller with no profile must not run a different
# pipeline than the one we measured.
# How many value-gate-dropped insights a run records for audit (#1895 F2). gi.json stores only
# the SURVIVORS, so without this the pre-gate set is unrecoverable and no rater comparison is
# possible on a finished episode. Bounded because a runaway extraction (the model ignores the
# count — #1891) could otherwise put thousands of strings in the metrics payload; the cap is
# logged when it bites, since a silently truncated audit trail is as misleading as none.
GI_VALUE_GATE_DROP_AUDIT_MAX = 2000

GI_DEFAULT_MAX_INSIGHTS = 50


def duration_scaled_max_insights(transcript_chars: int, base: int) -> int:
    """Duration-scaled insight ceiling (interim measure, #1191).

    Scales the configured ``base`` (``gi_max_insights``, default 50) by audio length: 1x up to 1h,
    then +0.5x per 30-min unit, to 4x at ``GI_MAX_INSIGHT_UNITS`` (4h), hard-capped at
    ``GI_MAX_INSIGHTS_CEILING`` (200). With the default 50: ~<=1h stays 50 (no invitation to pad),
    2h ~100, 3h ~150, 4h+ ~200 (room, not truncation). Multiplicative, so a small EXPLICIT cap is
    respected (base=3 stays ~3, never lifted). The value gate — not this ceiling — removes filler.
    The full route-and-tag redesign that removes the cutoff entirely is #1191.
    """
    minutes = (max(0, int(transcript_chars)) / GI_CHARS_PER_HOUR) * 60.0
    units = max(1, min(GI_MAX_INSIGHT_UNITS, math.ceil(minutes / 30.0))) if minutes > 0 else 1
    multiplier = max(2, units) / 2.0  # >=1x; +0.5x per 30-min unit past the first hour
    return min(GI_MAX_INSIGHTS_CEILING, round(int(base) * multiplier))


DEFAULT_NUM_SPEAKERS = 2
DEFAULT_SCREENPLAY_GAP_SECONDS = 1.25
DEFAULT_TIMEOUT_SECONDS = 20
# Timeout defaults for ML operations (Issue #379)
DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS = 1800  # 30 minutes
DEFAULT_SUMMARIZATION_TIMEOUT_SECONDS = 1200  # 20 minutes (room for provider 503 storms — see #697)
# BUG 4: the deepgram-sdk httpx client defaults to a 60s timeout for the WHOLE request (connect +
# write/upload + read) unless overridden at construction. A ~40-60MB episode upload on a throttled
# connection blew through that default ("write operation timed out", 4 retries exhausted) — 300s
# is generous headroom for the largest episodes without masking a genuinely dead connection.
DEEPGRAM_SDK_TIMEOUT_SECONDS = 300
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/119.0 Safari/537.36"
)
DEFAULT_WORKERS = max(1, min(8, os.cpu_count() or 4))
DEFAULT_LANGUAGE = "en"

# Cache directory defaults
DEFAULT_PREPROCESSING_CACHE_DIR = ".cache/preprocessing"
# #947 durable raw-audio cache for reprocessing (re-diarization without re-fetching
# from the feed). Default external to the corpus so backups stay lean; opt into an
# in-corpus location with ``audio_cache_in_corpus`` for self-contained snapshots.
DEFAULT_AUDIO_CACHE_DIR = ".cache/audio"

# Validation ranges (for summary word chunking)
# These are used in Config validators and field descriptions
RECOMMENDED_WORD_CHUNK_SIZE_MIN = 800
RECOMMENDED_WORD_CHUNK_SIZE_MAX = 1200
RECOMMENDED_WORD_OVERLAP_MIN = 100
RECOMMENDED_WORD_OVERLAP_MAX = 200

# Default file extensions
DEFAULT_MEDIA_EXTENSION = ".bin"
DEFAULT_TRANSCRIPT_EXTENSION = ".txt"

# Speaker detection defaults
# DEFAULT_NER_MODEL is now set via _get_default_ner_model() in config.py
# to support dev/prod distinction (TEST_DEFAULT_NER_MODEL vs PROD_DEFAULT_NER_MODEL)
DEFAULT_MAX_DETECTED_NAMES = 4
MIN_NUM_SPEAKERS = 1
MIN_TIMEOUT_SECONDS = 1

# Legacy placeholder filtered from host/guest lists (Issue #428); single source of truth
LEGACY_PLACEHOLDER_GUEST = "Guest"

# Summary model identifiers (full Hugging Face model IDs)
# These are used in alias dictionary and throughout the codebase
SUMMARY_MODEL_BART_LARGE_CNN = "facebook/bart-large-cnn"
SUMMARY_MODEL_BART_BASE = "facebook/bart-base"
SUMMARY_MODEL_DISTILBART_CNN = "sshleifer/distilbart-cnn-12-6"
SUMMARY_MODEL_PEGASUS_LARGE = "google/pegasus-large"
SUMMARY_MODEL_PEGASUS_XSUM = "google/pegasus-xsum"
SUMMARY_MODEL_LED_LARGE_16384 = "allenai/led-large-16384"
SUMMARY_MODEL_LED_BASE_16384 = "allenai/led-base-16384"

# Test defaults (smaller, faster models for CI/local dev)
# These are used in tests for speed, while production uses quality models
# See docs/guides/TESTING_GUIDE.md for details
TEST_DEFAULT_WHISPER_MODEL = "tiny.en"  # Smallest, fastest English-only model
# Test defaults use aliases (not direct model IDs) since summarizer.py only accepts aliases
TEST_DEFAULT_SUMMARY_MODEL = "bart-small"  # Maps to facebook/bart-base (~500MB, fast)
# Was "long-fast" (allenai/led-base-16384) for its 16k context. That checkpoint ships ONLY
# pickle weights, at every revision — it is in PICKLE_ONLY_CHECKPOINTS for that reason — and
# transformers >= 4.56 refuses torch.load below torch 2.6 (CVE-2025-32434). torch has no
# x86_64 macOS wheel above 2.2.2, so on an Intel Mac this default made 38 e2e tests
# unrunnable: every one of them failed on "Loading REDUCE model: allenai/led-base-16384".
#
# Tiering LED to ci_artifact fixed `make preload-ml-models` and not this, because the e2e
# tests do not preload — they run the real pipeline and reach for the reduce model at
# runtime. A model excluded from one path and still named as a default in another is
# excluded from neither.
#
# bart-base is safetensors at its pin and is already the MAP default, so the test profile
# now loads one checkpoint instead of two. The cost is context: 1024 tokens against LED's
# 16384. That is a real reduction and it is acceptable HERE ONLY — these are e2e fixtures
# whose transcripts are short, and the assertions are that the pipeline produces a summary,
# never that the summary is good. Production defaults are untouched; so are the research
# modes in model_registry.py that name long-fast explicitly.
TEST_DEFAULT_SUMMARY_REDUCE_MODEL = "bart-small"  # Maps to facebook/bart-base (safetensors)
# spaCy NER model defaults (dev/prod distinction)
# Dev: Small, fast model for CI/local dev (~50MB, ~200ms/episode)
# Prod: Transformer-based, higher quality for production (~500MB, ~450ms/episode)
TEST_DEFAULT_NER_MODEL = "en_core_web_sm"  # Dev: Small, fast
PROD_DEFAULT_NER_MODEL = "en_core_web_trf"  # Prod: Transformer-based, higher quality

# Production defaults (quality models for production use)
# These are used in production deployments and nightly-only tests
# Aligned with ml_small_authority (BART-base → LED-base, proven on podcast content)
#
# Summarization mode IDs: these identifiers are also promoted into the code Model Registry as a
# `ModeConfiguration` (e.g. "ml_small_authority") so app defaults can be tied
# to proven baselines without runtime imports from `data/eval/`.
#
# Dev defaults are represented by a separate promoted mode ID (smaller models),
# aligned with baseline_ml_dev_authority_smoke_v1 (BART-base → LED-base).
#
# NOTE: ml_prod_authority_v1 (Pegasus-CNN → LED-base) is deprecated for podcast
# content — architectural mismatch (see model_registry.py deprecation_reason).
# It will be re-evaluated when news is added as a content type.
#
# Four-tier summarization strategy (ADR-071, updated with v2 eval data 2026-04-16):
#   Tier 1 — ML Dev:    ml_small_authority             (~14% ROUGE-L; fast, no GPU, no Ollama)
#   Tier 2 — ML Prod:   ml_bart_led_autoresearch_v1    (v2 held-out: 0.206 final / 19.4% ROUGE-L;
#                                                       weak but genuine zero-dependency floor)
#   Tier 3 — LLM Local: qwen3.5:9b bundled via Ollama  (v2 held-out: 0.509 para / 0.529 bullets;
#                                                       Ollama required; best local quality)
#   Tier 4 — LLM Cloud: gemini-2.5-flash-lite          (v2 held-out: 0.564 bullets / 0.479 para;
#                                                       1.5s/ep, ~$0.00047/ep; best balance of
#                                                       quality × latency × cost)
#
# PROD_DEFAULT points to Tier 2 (pure ML): guaranteed to work with no external daemons.
# For best local quality when Ollama is available, use OLLAMA_DEFAULT_SUMMARY_MODEL (Tier 3).
#
# Hybrid ML pipeline (ml_hybrid_bart_*) is retained and documented but NOT a default
# recommendation — v2 eval showed hybrid is only useful when the REDUCE model is weak
# (3B range). With capable REDUCE (9B+), standalone LLM beats hybrid. See hybrid provider docs.
DEV_DEFAULT_SUMMARY_MODE_ID = "ml_small_authority"
PROD_DEFAULT_SUMMARY_MODE_ID = "ml_bart_led_autoresearch_v1"
# Tier 3 default (requires Ollama). v2 champion: qwen3.5:9b in bundled mode delivers
# title + summary + bullets in a single call at 0.509 paragraph / 0.529 bullets
# (held-out). Previous default (llama3.2:3b direct) was 0.270 paragraph (contested) —
# the upgrade is substantial. Prefer bundled mode when llm_pipeline_mode supports it.
OLLAMA_DEFAULT_SUMMARY_MODEL = "qwen3.5:9b"

PROD_DEFAULT_WHISPER_MODEL = "base.en"  # Better quality than tiny.en, English-only
try:
    from podcast_scraper.providers.ml.model_registry import ModelRegistry

    _prod_mode = ModelRegistry.get_mode_configuration(PROD_DEFAULT_SUMMARY_MODE_ID)
    PROD_DEFAULT_SUMMARY_MODEL = _prod_mode.map_model
    PROD_DEFAULT_SUMMARY_REDUCE_MODEL = _prod_mode.reduce_model
except Exception:
    # Fallback for minimal environments where registry mode may not be available.
    PROD_DEFAULT_SUMMARY_MODEL = (
        "facebook/bart-base"  # Production baseline: BART-base for map phase
    )
    PROD_DEFAULT_SUMMARY_REDUCE_MODEL = (
        SUMMARY_MODEL_LED_BASE_16384  # Production baseline: LED-base for reduce phase
    )

# GIL evidence stack defaults
# Used when generate_gi is enabled; loaders resolve aliases via model_registry.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # minilm-l6
# Rows buffered per tier before a LanceDB merge_insert flush during index build
# (fewer/larger transactions → fewer fragments). See two_tier_indexer. 8192 since batch 5 row 48:
# on ing39 (3,958 items, 179 changed) it held 369 MiB less native memory at the finalize than 512,
# since each merge_insert costs native memory of its own; Lance's own default batch is 8192 rows.
DEFAULT_VECTOR_UPSERT_BATCH_SIZE = 8192
DEFAULT_EXTRACTIVE_QA_MODEL = "deepset/roberta-base-squad2"  # roberta-squad2
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"  # nli-deberta-base

# Model revision pinning (for reproducibility and security)
# All ML model revisions use 40-character commit SHAs (no "main" refs).
# To get the latest SHA for a model: HfApi().model_info("org/model-id", revision="main").sha
PEGASUS_CNN_DAILYMAIL_REVISION = (
    "40d588fdab0cc077b80d950b300bf66ad3c75b92"  # Pinned commit SHA for reproducibility
)
# LED model revisions (Issue #379)
# Pinned commit SHAs for reproducibility. To get latest SHA:
#   api = HfApi(); api.model_info("repo/id", revision="main").sha
LED_BASE_16384_REVISION = (
    "38335783885b338d93791936c54bb4be46bebed9"  # Pinned commit SHA for reproducibility
)
LED_LARGE_16384_REVISION = (
    "cd59d11c3528415b7dda4dfc95cc8f138aceda2e"  # allenai/led-large-16384 @ main
)

# FLAN-T5 revisions (hybrid REDUCE; Issue #352).
#
# RE-PINNED 2026-09-24. Both pointed at c5050bcd, a revision that predates the safetensors
# upload — so ``model.safetensors`` does not exist THERE even though it does on ``main``.
# ``transformers >= 4.56`` therefore fell back to ``torch.load`` and refused below torch 2.6
# (PYSEC-2025-41), and ``make preload-ml-models`` died on a model whose repo has shipped
# safetensors for years.
#
# The lesson is in the pin, not the repo: safetensors is a property of a REVISION. "This model
# has safetensors" is not a claim you can check on ``main`` and then pin away from.
FLAN_T5_BASE_REVISION = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"  # safetensors present
FLAN_T5_LARGE_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"  # safetensors present
# LongT5 revisions (MAP and REDUCE; Issue #353). Same as other ML models: pinned SHA.
LONG_T5_TGLOBAL_BASE_REVISION = (
    "aecb1376e5bd78db32ebc5c9deb257449b9e2b21"  # google/long-t5-tglobal-base @ main
)
LONG_T5_TGLOBAL_LARGE_REVISION = (
    "fb4ba84440d10e9b93fd626fb460683372329d4a"  # google/long-t5-tglobal-large @ main
)
# Evidence / enrichment stack revisions (2026-08-23). These landed AFTER the pin
# mechanism (#428) and floated on ``main`` until the RFC-118 verification sweep
# showed the cost: in the v5 parity recheck the PINNED FLAN-T5 matched its frozen
# baseline exactly while the unpinned models were where expectations wobbled, and
# a fresh machine's first download can silently differ from every existing cache.
ROBERTA_BASE_SQUAD2_REVISION = (
    "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"  # deepset/roberta-base-squad2 @ main (2024-09-24)
)
NLI_DEBERTA_V3_BASE_REVISION = (
    "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"  # cross-encoder/nli-deberta-v3-base @ main
)
NLI_DEBERTA_V3_SMALL_REVISION = (
    "fa2804872c3b4bd748f38c0185cc85775361e735"  # cross-encoder/nli-deberta-v3-small @ main
)
ALL_MINILM_L6_V2_REVISION = (
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # sentence-transformers/all-MiniLM-L6-v2 @ main
)


# Summarization checkpoint revisions (ADR-155, 2026-09-24). Pinned for the same reason the
# evidence stack was: an unpinned model is a moving remote archive, and six of these ship ONLY
# `pytorch_model.bin`, so loading them runs a pickle through ``torch.load``. No safetensors
# version of those WEIGHTS exists — the Hub's copies are themselves pickle, and
# ``led-base-16384-ms2`` is a fine-tune — so the pin is what bounds the risk rather than a
# format change. SHAs read from the Hub API on 2026-09-24.
BART_BASE_REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"  # facebook/bart-base (safetensors)
BART_LARGE_CNN_REVISION = (
    "37f520fa929c961707657b28798b30c003dd100b"  # facebook/bart-large-cnn (safetensors)
)
PEGASUS_LARGE_REVISION = "dec7796b22f29b7d1c476192313eae8ed57b6b77"  # google/pegasus-large (pickle)
PEGASUS_CNN_DAILYMAIL_REVISION = (
    "40d588fdab0cc077b80d950b300bf66ad3c75b92"  # google/pegasus-cnn_dailymail (pickle)
)
PEGASUS_XSUM_REVISION = "8d8ffc158a3bee9fbb03afacdfc347c823c5ec8b"  # google/pegasus-xsum (pickle)
LED_BASE_16384_REVISION = (
    "38335783885b338d93791936c54bb4be46bebed9"  # allenai/led-base-16384 (pickle)
)
LED_LARGE_16384_REVISION = (
    "cd59d11c3528415b7dda4dfc95cc8f138aceda2e"  # allenai/led-large-16384 (pickle)
)
DISTILBART_CNN_12_6_REVISION = (
    "a4f8f3ea906ed274767e9906dbaede7531d660ff"  # sshleifer/distilbart-cnn-12-6 (pickle)
)


def get_pinned_revision_for_model(model_id: str) -> str | None:
    """Return pinned revision for a known model ID, or None if not pinned.

    Consulted by every HuggingFace-hub load site: the summarization loaders
    (SummaryModel / TransformersReduceBackend), the GIL evidence backends
    (QA / NLI / embedding), the enrichment scorers and providers, and the
    preload script — one pin table, all loaders.
    """
    model_lower = model_id.lower()
    if "flan-t5-base" in model_lower or model_id == "google/flan-t5-base":
        return FLAN_T5_BASE_REVISION
    if "flan-t5-large" in model_lower or model_id == "google/flan-t5-large":
        return FLAN_T5_LARGE_REVISION
    if "long-t5-tglobal-base" in model_lower or "longt5-base" in model_lower:
        return LONG_T5_TGLOBAL_BASE_REVISION
    if "long-t5-tglobal-large" in model_lower or "longt5-large" in model_lower:
        return LONG_T5_TGLOBAL_LARGE_REVISION
    if "roberta-base-squad2" in model_lower:
        return ROBERTA_BASE_SQUAD2_REVISION
    if "nli-deberta-v3-base" in model_lower:
        return NLI_DEBERTA_V3_BASE_REVISION
    if "nli-deberta-v3-small" in model_lower:
        return NLI_DEBERTA_V3_SMALL_REVISION
    if "all-minilm-l6-v2" in model_lower:
        return ALL_MINILM_L6_V2_REVISION
    # Summarization checkpoints (ADR-155). bart-large-cnn is checked BEFORE bart-base because
    # "bart-base" is not a substring of it, but keeping the more specific id first is the habit
    # that stops the next entry from being shadowed.
    if "bart-large-cnn" in model_lower:
        return BART_LARGE_CNN_REVISION
    if "bart-base" in model_lower:
        return BART_BASE_REVISION
    if "pegasus-cnn_dailymail" in model_lower:
        return PEGASUS_CNN_DAILYMAIL_REVISION
    if "pegasus-xsum" in model_lower:
        return PEGASUS_XSUM_REVISION
    if "pegasus-large" in model_lower:
        return PEGASUS_LARGE_REVISION
    if "led-base-16384" in model_lower:
        return LED_BASE_16384_REVISION
    if "led-large-16384" in model_lower:
        return LED_LARGE_16384_REVISION
    if "distilbart-cnn-12-6" in model_lower:
        return DISTILBART_CNN_12_6_REVISION
    return None


def is_sha_revision(revision: str) -> bool:
    """Return True if revision looks like a Git commit SHA (40 hex chars).

    Used to detect unpinned revisions (e.g. 'main') for logging and optional
    fail-fast (Issue #428).

    Args:
        revision: Revision string from config or HuggingFace.

    Returns:
        True if revision is 40 lowercase hex characters, False otherwise.
    """
    if not revision or len(revision) != 40:
        return False
    return all(c in "0123456789abcdef" for c in revision.lower())


# OpenAI model defaults (Issue #191)
# Test defaults: cheapest models for dev/testing (minimize API costs)
# Production defaults: best quality/cost balance
#
# For current pricing, see: https://openai.com/pricing
DEFAULT_OPENAI_TRANSCRIPTION_MODEL = "whisper-1"
DEFAULT_OPENAI_SPEAKER_MODEL = "gpt-4o-mini"
TEST_DEFAULT_OPENAI_SUMMARY_MODEL = "gpt-4o-mini"  # Cheap, fast for dev/testing
# Hybrid/LLM transcript cleaning (separate from summarization); align with test summary tier
DEFAULT_OPENAI_CLEANING_MODEL = "gpt-4o-mini"
PROD_DEFAULT_OPENAI_SUMMARY_MODEL = "gpt-4o"  # Higher quality for production
# Cleaning: cheaper than prod gpt-4o summary; same family as speaker / test summary
# Test defaults: free tier models for dev/testing (gemini-2.0-flash)
# Production defaults: best quality models (gemini-1.5-pro with 2M context)
#
# For current pricing, see: https://ai.google.dev/pricing
DEFAULT_GEMINI_TRANSCRIPTION_MODEL = "gemini-2.5-flash-lite"
DEFAULT_GEMINI_SPEAKER_MODEL = "gemini-2.5-flash-lite"
DEFAULT_GEMINI_SUMMARY_MODEL = "gemini-2.5-flash-lite"

# Anthropic model defaults (Issue #106)
# Test defaults: cheaper models for dev/testing
# Production defaults: best quality models (claude-3-5-sonnet with 200K context)
#
# For current pricing, see: https://www.anthropic.com/pricing
# Note: Anthropic does NOT support native audio transcription (no audio API)
# Haiku: use Anthropic alias claude-haiku-4-5 (tracks Claude Haiku 4.5)
DEFAULT_ANTHROPIC_TRANSCRIPTION_MODEL = (
    "claude-3-5-sonnet-20241022"  # Placeholder (not used - no audio support)
)
TEST_DEFAULT_ANTHROPIC_SPEAKER_MODEL = "claude-haiku-4-5"  # Fast/cheap for dev/test
TEST_DEFAULT_ANTHROPIC_SUMMARY_MODEL = "claude-haiku-4-5"  # Fast/cheap for dev/test
PROD_DEFAULT_ANTHROPIC_SPEAKER_MODEL = "claude-3-5-sonnet-20241022"  # Best quality
PROD_DEFAULT_ANTHROPIC_SUMMARY_MODEL = "claude-3-5-sonnet-20241022"  # Best quality, 200K context

# Mistral model defaults (Issue #106)
# Test defaults: cheapest models for dev/testing (minimize API costs)
# Production defaults: best quality/cost balance
#
# For current pricing, see: https://docs.mistral.ai/pricing/
DEFAULT_MISTRAL_TRANSCRIPTION_MODEL = "voxtral-mini-latest"
TEST_DEFAULT_MISTRAL_SPEAKER_MODEL = "mistral-small-latest"  # Cheapest text
PROD_DEFAULT_MISTRAL_SPEAKER_MODEL = "mistral-large-latest"  # Best quality
TEST_DEFAULT_MISTRAL_SUMMARY_MODEL = "mistral-small-latest"  # Cheapest text
PROD_DEFAULT_MISTRAL_SUMMARY_MODEL = "mistral-large-latest"  # Best quality, 256k context


# DeepSeek model defaults (Issue #107)
# Test defaults: cheapest models for dev/testing (deepseek-chat - extremely cheap)
# Production defaults: same model (deepseek-chat - still extremely cheap, 95% cheaper than OpenAI)
#
# For current pricing, see: https://platform.deepseek.com/pricing
# Key advantage: 95% cheaper than OpenAI for text processing
# Note: DeepSeek does NOT support transcription (no audio API)
DEFAULT_DEEPSEEK_SPEAKER_MODEL = "deepseek-chat"
DEFAULT_DEEPSEEK_SUMMARY_MODEL = "deepseek-chat"

# Ollama model defaults (Issue #196)
# Test defaults: smaller, faster models for dev/testing (llama3.1:8b)
# Production defaults: good quality models (llama3.1:8b)
#
# Key advantage: Fully offline, zero cost, complete privacy
# Note: Ollama does NOT support transcription (no audio API)
# Models must be pulled before use: ollama pull llama3.1:8b
# Note: We use specific tags (e.g., :8b) instead of :latest to avoid
#       unexpected model size resolution (e.g., :latest might point to 70B)
DEFAULT_OLLAMA_SPEAKER_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_SUMMARY_MODEL = "llama3.1:8b"

# Grok (xAI) model defaults (Issue #1095)
# grok-4.3 = xAI's current general "latest" tier (alias grok-latest), pinned for reproducibility.
# It replaces grok-2 / grok-beta, which xAI has DEPRECATED and now 404s ("Model not found") — the
# old defaults left the whole xAI path broken. Chosen (2026-08-07) over the grok-4.5 flagship
# (~2.4x output cost + un-disableable reasoning tax) and grok-4.20-non-reasoning (dated snapshot):
# 4.3 is cost-aligned with the other native flash tiers, keeps reasoning out of the JSON, and is the
# current general model. Bump deliberately when xAI ships a newer general tier.
#
# For current models/pricing: https://console.x.ai or GET https://api.x.ai/v1/language-models
# Key advantage: real-time information access via X integration.
# Note: Grok does NOT support transcription (no audio API).
TEST_DEFAULT_GROK_SPEAKER_MODEL = "grok-4.3"
TEST_DEFAULT_GROK_SUMMARY_MODEL = "grok-4.3"
PROD_DEFAULT_GROK_SPEAKER_MODEL = "grok-4.3"
PROD_DEFAULT_GROK_SUMMARY_MODEL = "grok-4.3"

# Validation constants
VALID_WHISPER_MODELS = (
    "tiny",
    "base",
    "small",
    "medium",
    "large",
    "large-v2",
    "large-v3",
    "tiny.en",
    "base.en",
    "small.en",
    "medium.en",
    "large.en",
)

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
MAX_RUN_ID_LENGTH = 100
MAX_METADATA_SUBDIRECTORY_LENGTH = 255

# Whisper model fallback chains (for graceful degradation when models unavailable)
# These define the order of fallback models from largest to smallest
# English-only models (.en suffix) are preferred for English language
FALLBACK_WHISPER_MODELS_EN = ["tiny.en", "base.en", "small.en", "medium.en", "large.en"]
FALLBACK_WHISPER_MODELS_MULTILINGUAL = ["tiny", "base", "small", "medium", "large"]

# Models that should get .en suffix automatically for English
WHISPER_MODELS_WITH_EN_VARIANT = ("tiny", "base", "small", "medium")

# Summarization defaults
DEFAULT_SUMMARY_BATCH_SIZE = 1
# Maximum parallel workers for episode summarization (memory-bound)
# Lower values reduce memory usage but may slow down processing
# Production: Higher values for better throughput
# Tests/Dev: Lower values to reduce memory footprint
DEFAULT_SUMMARY_MAX_WORKERS_CPU = 4  # Production default for CPU
DEFAULT_SUMMARY_MAX_WORKERS_CPU_TEST = (
    1  # Test/dev default for CPU (reduces memory - sequential processing)
)
DEFAULT_SUMMARY_MAX_WORKERS_GPU = 2  # Production default for GPU
DEFAULT_SUMMARY_MAX_WORKERS_GPU_TEST = 1  # Test/dev default for GPU (reduces memory)
DEFAULT_SUMMARY_CHUNK_SIZE = (
    2048  # Default token chunk size (BART models support up to 1024, but larger chunks work safely)
)
DEFAULT_SUMMARY_WORD_CHUNK_SIZE = (
    900  # Per SUMMARY_REVIEW.md: 800-1200 words recommended for encoder-decoder models
)
DEFAULT_SUMMARY_WORD_OVERLAP = 150  # Per SUMMARY_REVIEW.md: 100-200 words recommended

# Allowed HuggingFace models (Issue #379)
# Security: This allowlist prevents config injection and supply chain attacks.
# Only models in this list can be loaded by the summarizer.
# To add a new model, update this list and ensure it's from a trusted source.
ALLOWED_HUGGINGFACE_MODELS = frozenset(
    [
        # Facebook models
        "facebook/bart-large-cnn",
        "facebook/bart-base",
        # Google models
        "google/pegasus-large",
        "google/pegasus-cnn_dailymail",
        "google/pegasus-xsum",
        "google/long-t5-tglobal-base",
        "google/long-t5-tglobal-large",
        "google/flan-t5-base",
        "google/flan-t5-large",
        # AllenAI models
        "allenai/led-large-16384",
        "allenai/led-base-16384",
        # SSHleifer models
        "sshleifer/distilbart-cnn-12-6",
    ]
)
