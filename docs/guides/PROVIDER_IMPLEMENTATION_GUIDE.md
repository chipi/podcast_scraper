# Provider Implementation Guide

This guide is for contributors who add or change a provider. It explains the provider protocols, the
steps to add a provider (OpenAI as the worked example), and how every model call is sized, checked
for a bad reply and retried. At the end you can add a provider that behaves like the existing ones
and name the settings and counters that tell you how a call ended.

## Overview

The podcast scraper uses a **protocol-based provider system** where each capability (transcription, speaker detection, summarization) has a protocol interface that all providers must implement.

This design allows:

- **Pluggable implementations**: Swap providers via configuration
- **Type safety**: Protocols ensure consistent interfaces
- **Easy testing**: Mock providers for testing
- **Extensibility**: Add new providers without modifying core code

## Architecture

### Provider Types

1. **TranscriptionProvider**: Converts audio to text
2. **SpeakerDetector**: Detects speaker names from episode metadata
3. **SummarizationProvider**: Generates episode summaries

### Unified Provider Pattern

The project follows a **Unified Provider** pattern: a single class implementation handles multiple protocols using shared libraries or API clients.

- **`MLProvider`**: Unified local implementation using Whisper, spaCy, and Transformers.
- **`OpenAICompatibleProvider`**: the shared transport for every provider that speaks the OpenAI chat API (`providers/openai/openai_provider.py`). It owns the context clamp, token counting and the summary retry described in [How a model call is sized, retried and salvaged](#how-a-model-call-is-sized-retried-and-salvaged). Its subclasses are `OpenAIProvider`, `DeepSeekProvider`, `GroqProvider`, `LiteLLMProvider`, `QwenProvider`, `VLLMProvider` and `GemmaTranslateProvider` (translation), which has its own sizing rules.
- **`OpenAIProvider`**: Unified API implementation using OpenAI's various endpoints.
- **`GeminiProvider`**: Google Gemini API (transcription + summarization).
- **`AnthropicProvider`**: Anthropic Claude API (summarization only).
- **`MistralProvider`**: Mistral API (transcription + summarization).
- **`GrokProvider`**: Grok/xAI API (summarization only).
- **`DeepSeekProvider`**: DeepSeek API (summarization only).
- **`OllamaProvider`**: Local self-hosted LLMs (speaker detection and summarization; Ollama has no audio API).

Anthropic, Gemini, Grok, Mistral and Ollama extend `ExtensibleProvider` directly and use their own SDK or HTTP client. They do not share the OpenAI-compatible transport. See the [Provider Deep Dives](PROVIDER_DEEP_DIVES.md) for each provider's capabilities.

**File Structure:**

```text
src/podcast_scraper/
├── providers/
│   ├── ml/
│   │   ├── ml_provider.py           # Unified Local ML implementation
│   │   ├── summllama_provider.py    # Single-pass local summarization
│   │   ├── whisper_utils.py         # Whisper transcription utilities
│   │   └── summarizer.py            # Transformers summarization
│   ├── openai/
│   │   └── openai_provider.py       # OpenAICompatibleProvider + OpenAIProvider
│   ├── deepseek/ groq/ litellm/ qwen/   # OpenAI-compatible siblings
│   ├── vllm/
│   │   ├── vllm_provider.py         # vLLM, with /tokenize counting
│   │   └── translate_provider.py    # Translation over a vLLM endpoint
│   ├── gemini/
│   │   └── gemini_provider.py       # Gemini API implementation
│   ├── anthropic/
│   │   └── anthropic_provider.py    # Anthropic API implementation
│   ├── mistral/
│   │   └── mistral_provider.py      # Mistral API implementation
│   ├── grok/
│   │   └── grok_provider.py         # Grok API implementation
│   ├── ollama/
│   │   └── ollama_provider.py       # Ollama local LLM implementation
│   ├── common/
│   │   └── token_budget.py          # Counted token budgets and the fallback estimate
│   └── guardrails/
│       └── chat.py                  # check_chat_response
├── transcription/
│   ├── base.py              # Protocol definition
│   └── factory.py           # Factory logic
└── summarization/
    ├── base.py              # Protocol definition
    └── factory.py           # Factory logic
```

### Local Hugging Face backends

Local ML providers do **not** call `transformers.pipeline()` directly. They
delegate load + generate through one of two shared backends:

- **`HFEvidenceBackend`** (`providers/ml/hf_evidence_backend.py`) — the base
  class for QA, NLI, and sentence-embedding backends
  (`QAEvidenceBackend`, `NLIEvidenceBackend`, `EmbeddingEvidenceBackend`).
  Owns device resolution (with per-subclass `mps_supported` flag), the
  standard `from_pretrained` kwargs (`local_files_only=True`,
  `low_cpu_mem_usage=False`, `trust_remote_code=False`), and a
  per-subclass process-wide instance cache with a threading lock. Reach for
  it whenever you want to add a new evidence-style extractor (a new QA head,
  a new entailment scorer, a new embedding model).

- **`HFSeq2SeqBackend`** (`providers/ml/hf_seq2seq_backend.py`) — one
  loader/generator for the BART / LED / Pegasus / LongT5 / FLAN-T5 family.
  `SummaryModel` (`providers/ml/summarizer.py`) delegates through it.
  Snapshot-first checkpoint discovery, family-class override
  (`family_class`), and a retry hook (`retry_wrapper`) are the extension
  points. Reach for it when adding a new seq2seq summarization or
  text-generation surface.

**How to add a new HF-backed capability:**

1. Subclass the right backend (`HFEvidenceBackend` for scoring/matching,
   `HFSeq2SeqBackend` for generation).
2. Override just the class attributes that differ (model kind, family
   class, mps flag, task-specific decoding defaults). The base classes
   handle download, cache, device coercion, and load ordering.
3. If your task needs custom generation kwargs, express them via
   `transformers.GenerationConfig` — never as arbitrary keyword args.
   That keeps behavior parity with pipeline-era defaults and makes
   determinism explicit.
4. Add unit tests with the model mocked (see
   [`testing-strategy-ml.md`](testing-strategy-ml.md)).

The old `transformers.pipeline("…")` call sites are **retired with transformers v5** and
must not come back — v5 removed several of the task strings entirely
(`"question-answering"`, `"summarization"` in the removed form, etc.).

## Step-by-Step Implementation

### Step 1: Understand the Protocol

First, examine the protocol interface in `{capability}/base.py`. For example, `TranscriptionProvider`:

```python
from typing import Protocol

class TranscriptionProvider(Protocol):
    def initialize(self) -> None:
        """Initialize provider (load models, connect to API, etc.)."""
        ...

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
    ) -> str:
        """Transcribe audio file to text."""
        ...
```

### Step 2: Implement the Provider Class

Create a new file for your provider. If your provider handles multiple capabilities, consider a unified structure like `openai/` or `ml/`.

**Reference Implementation**: `src/podcast_scraper/providers/openai/openai_provider.py`

If your endpoint speaks the OpenAI chat API, subclass `OpenAICompatibleProvider` and change only identity, authentication and defaults (`vllm/vllm_provider.py` is a worked example). You then inherit the context clamp, the summary retry and the KG sizing. The two token hooks have a fixed signature, and callers pass `model=` by keyword:

```python
def count_tokens(self, text: str, model: Optional[str] = None) -> Optional[int]: ...
def served_context_tokens(self, model: Optional[str] = None) -> Optional[int]: ...
```

An override that drops the `model` parameter raises `TypeError` the first time a KG or summary call sizes its prompt.

#### 1. Configuration Validation

Check required config fields in `__init__()`. API keys should be validated here.

#### 2. Thread Safety

Define `_requires_separate_instances` based on your implementation:

- `True`: For local ML models (HuggingFace/Whisper) that are not thread-safe.
- `False`: For API clients (OpenAI) that handle concurrent requests internally.

#### 3. Initialization Lifecycle

- **`__init__`**: Store configuration and initialize lightweight clients.
- **`initialize()`**: Load heavy resources (ML models) or perform network handshakes. This method must be idempotent.
- **Lazy Loading**: Call `initialize()` inside protocol methods if not already initialized.

#### 4. Error Handling

Use typed exceptions from `podcast_scraper.exceptions`:

- `ProviderConfigError`: For invalid configuration.
- `ProviderDependencyError`: For missing packages or models.
- `ProviderRuntimeError`: For API failures or inference errors.
- `ProviderNotInitializedError`: If a method is called before `initialize()`.

#### 5. Prompt Store (for LLMs)

Use the centralized `prompt_store` for LLM prompts:

```python
from ..prompts.store import render_prompt, get_prompt_metadata

# Render a versioned prompt
system_prompt = render_prompt("summarization/system_bullets_v1")
```

### Step 3: Register in Factory

Update the factory functions in `{capability}/factory.py` to include your new provider.

```python
def create_transcription_provider(cfg: config.Config) -> TranscriptionProvider:
    # ...
    if provider_type == "whisper":
        from ..providers.ml.ml_provider import MLProvider
        return MLProvider(cfg)
    elif provider_type == "openai":
        from ..providers.openai.openai_provider import OpenAIProvider
        return OpenAIProvider(cfg)
    # ...
```

---

## How a model call is sized, retried and salvaged

Every LLM call has three limits to respect: the prompt must fit the model's context window, the reply
must fit its output budget, and a reply that is cut or malformed must end in a defined outcome. This
section is the canonical description of that path for the pipeline's own calls (summary, speaker
resolution, knowledge graph (KG) extraction, translation). Other pages link here.

Calls that the installed extension adds (grounded-insight extraction, quote extraction, transcript
cleaning) use the same helpers and the same guardrail. Their sizing lives in the extension; their
failure handling is listed in [Per-stage failure handling](#per-stage-failure-handling).

### What applies to which provider

The providers fall into three groups. Each row of the table says which group a behaviour applies to.

| Behaviour | OpenAI-compatible (`openai`, `deepseek`, `groq`, `litellm`, `qwen`, `vllm`) | `anthropic`, `gemini`, `grok`, `mistral` | `ollama` |
| --------- | :---: | :---: | :---: |
| Summary transcript clipped to the window before the call | yes, when a window is known | no | yes, by a character estimate |
| Reply budget reduced so prompt plus reply fit the window (the context clamp) | yes | no | no |
| Window learned from a "maximum context length" error, then one resized retry | yes | no | no |
| Bullets summary retried once at twice its reply budget when cut | yes | no | no |
| Guardrail on the summary reply, with `finish_reason` | yes | yes | no (a cut is logged) |
| KG prompt clipped, reply sized by `kg_response_tokens`, cut reply salvaged | yes | yes | yes |
| KG reply that is not valid JSON asked for once more | yes | no | no |

`GemmaTranslateProvider` is not in the table. It shares the transport's retries and token hooks, but
it calls `/v1/completions` and sizes each unit itself (see
[Provider Deep Dives](PROVIDER_DEEP_DIVES.md#11-translation-over-vllm)).

### Input: clip the prompt to the window

The window a provider clips against comes from these sources (`served_context_tokens(model)` for the OpenAI-compatible group):

- **Declared:** `<provider>_max_context_tokens` in config. `0` means undeclared.
- **Vendor fallback** when undeclared: OpenAI 128,000, Qwen 131,072, Groq 131,072
  (`_PUBLISHED_CONTEXT_TOKENS` in `openai_provider.py`). `vllm` and `litellm` have no fallback.
  `deepseek` has no `deepseek_max_context_tokens` field and no fallback.
- **Discovered (`vllm` only):** a vLLM server advertises `max_model_len` on `GET /v1/models`. Behind a
  LiteLLM gateway the window is `model_info.max_input_tokens` on `GET /model/info`.
  `VLLMProvider.initialize()` replaces the declared window with the advertised one when
  `vllm_verify_served_model` is on (the default).
- **Learned:** a 400 that says "maximum context length is N tokens" teaches the limit for that model.

The served window is the smaller of the declared and the learned figure: a learned limit below the
declared one is the server correcting the declaration, and a larger one never widens it. When no
window is known, the transcript is sent whole and a 400 supplies the limit.

`anthropic`, `gemini`, `grok` and `mistral` use their vendor window (200,000, 2,000,000, 128,000 and
256,000 tokens) or `<provider>_max_context_tokens`; their summary and KG calls clip to it. `ollama` uses `ollama_max_context_tokens` or, when that is `0`, `ollama_num_ctx` (default
32768).

The clip counts instead of guessing (`providers/common/token_budget.py`):

1. If the backend can count tokens, the provider asks it. `VLLMProvider` and `GemmaTranslateProvider`
   call the server's `POST /tokenize`. The count is cached per model and text (at most 4,096 entries).
2. The text is cut to the budget and counted again, up to four rounds, until it fits.
3. If the backend cannot count, or `/tokenize` fails, the provider uses a pessimistic estimate of
   3.15 characters per token (3.5 times a 0.9 margin). After a failed `/tokenize` the vLLM provider
   skips the call for 60 seconds.
4. Every budget leaves `CONTEXT_MARGIN_TOKENS` = 96 tokens for the chat template, which no count sees.

The summary call reserves its reply budget plus the prompt's own overhead, counted without the
transcript, before it clips (`_fit_summary_prompts`, and `clip_summary_transcript` on the providers
without a tokenizer). The KG call does the same in `clip_kg_text` (`kg/llm_extract.py`). The
overhead is `prompt_tokens` of the prompt's parts: each is counted, or estimated where the backend
cannot count it, plus the margin. `clip_transcript_to_budget` has no default reserve. A clipped KG text ends with the marker `[Transcript truncated.]`. If the window
cannot hold the reply and the prompt at all, no KG call is made and a warning says so; if less than
1,024 tokens remain for the transcript, the call is made and the warning names `kg_max_topics`,
`kg_max_entities` and `max_context_tokens` as the settings to change.

### Reply: the context clamp

Before each call, `OpenAICompatibleProvider._chat_create` lowers the reply budget (`max_tokens` or
`max_completion_tokens`) when prompt plus reply would not fit the window.

- The prompt is counted where the backend can count it, and estimated otherwise.
- Against a **learned** limit the clamp always applies. Against the **declared** window it applies
  only when the pessimistic estimate cannot clear the window and every message was counted, so a call
  far below the window costs no `/tokenize` round trip and an estimate never cuts a budget that fits.
- A server's "your prompt contains at least N input tokens" is a lower bound, not the prompt size. The
  clamp uses the larger of N and the counted prompt.
- The clamp never goes below 256 tokens. If the prompt alone leaves less room, the provider logs an
  error and sends the request unchanged, so the failure is the server's own message. The input must
  shrink instead.
- A 400 that names the limit teaches it. If the clamp then lowers the budget, the call is sent once more.

### Reply: budgets per call and their retries

| Call | Reply budget | Retry |
| ---- | ------------ | ----- |
| Bullets summary (user prompt `openai/summarization/bullets_json_v1`, no custom prompt or use case) | The configured reduce budget, never below 1,536 tokens (`SUMMARY_BULLETS_REPLY_TOKENS`). | One retry at twice the budget when the reply is cut (`finish_reason="length"`). |
| Any other summary | `summary_reduce_params.max_new_tokens`, or 800 | none |
| KG extraction | `kg_response_tokens(max_topics, max_entities)` | One re-ask when the reply is not valid JSON (OpenAI-compatible group only). |
| Speaker resolution (`complete_text`, OpenAI-compatible group) | caller's `max_tokens` | One in-place re-roll when the JSON is invalid, then the guardrail raises ([ADR-148](../adr/ADR-148-structured-response-in-place-reroll-before-fallover.md)). |

The bullets-summary retry is skipped, with a warning, in two cases. The first is a run-on: the reply
budget already covers the whole source text, so more room would only lengthen the reply. The second is
no room: the window leaves no more reply space than the first call had. The cut call is real spend, so
it is recorded as a cost row flagged `triggered_guardrail` and its tokens are added to the stage's
totals. If the retry is cut as well, the guardrail raises.

The KG reply budget is `ceil((topics x 500 + entities x 660 + 64) / 4)` tokens, with topics held to 1-20
and entities to 1-50. At the `Config` defaults (`kg_max_topics` 20, `kg_max_entities` 15) that is 4,991
tokens. The two settings therefore size the reply as well as cap the node count.

---

## Response-shape guardrails (ADR-105 / ADR-100)

When you add a new chat-completion provider (cloud or self-hosted), wire the
response-shape guardrail at the call sites that return content the pipeline
uses as-is: `summarize`, and `complete_text` (speaker resolution, JSON). The
helper catches the failure modes the SDK can't (empty content /
thinking-prose markers / `finish_reason=length` / unparsable JSON when
expected).

```python
from .. import guardrails as _guardrails

# at the content-producing call site, after extracting content + finish_reason
content = response.choices[0].message.content          # provider-specific path
finish_reason = response.choices[0].finish_reason      # or stop_reason / candidates[0].finish_reason
_guardrails.check_chat_response(
    content,
    service="<your-service-name>",   # short string, no deployment details
    finish_reason=finish_reason,
    expect_json=False,                # True only for JSON-out call sites
)
```

`check_chat_response` (`providers/guardrails/chat.py`) raises `GuardrailViolation` and counts the
violation. It checks, in this order:

1. `finish_reason == "length"`: reason `finish_reason_length`. This check runs first, so a reply that
   has content but was cut at its budget is still rejected.
2. Empty content: `empty_content`.
3. A thinking marker in the first 200 characters of the reply: `thinking_prose_detected`.
4. With `expect_json=True`, content that is not JSON after stripping a markdown code fence:
   `json_parse_failed`.

Anthropic's `max_tokens` stop reason and Gemini's `MAX_TOKENS` are mapped to `"length"` at each SDK
boundary, so the helper stays provider-neutral.

The `service` kwarg is the Prometheus label
(`inference_guardrail_violations_total{service, reason}`) and the
`GuardrailViolation.service` attribute. Pick a fixed short string
(`"openai"` / `"anthropic"` / etc.) and **don't embed deployment details**
(no `"openai-via-azure"`, no `"gemini-prod"`). The OpenAI-compatible group uses the
subclass's `_TELEMETRY_PROVIDER` (`vllm`, `deepseek`, ...).

### Where the guardrail is called

| Call site | Providers | `finish_reason` passed |
| --------- | --------- | :---: |
| `summarize` | `openai` group, `anthropic`, `gemini`, `grok`, `mistral` | yes |
| `summarize` | `ollama` | no: a cut summary is logged as `[ollama] summarize response truncated (finish_reason=length)` and returned |
| `complete_text` (JSON) | `openai` group, `anthropic`, `grok`, `mistral` | no (`expect_json=True`) |
| `complete_text` | `ollama` | no (no JSON check either) |
| `complete_text` | `gemini` | no guardrail call |
| KG extraction | none: `parse_kg_reply` reads `finish_reason` itself | not applicable |

The installed extension calls the same helper from its insight, quote-extraction and cleaning
calls, with `finish_reason`.

### The wrap-into-ProviderRuntimeError trap (ADR-100 §A)

If your provider's call site has a broad `except Exception` that maps into
`ProviderRuntimeError` / `ProviderAuthError` for the operator-facing error
system, `GuardrailViolation` will be silently wrapped and the
`FallbackAwareSummarizationProvider` layer will never see the type. Always
add an explicit passthrough **before** the broad except:

```python
except _guardrails.GuardrailViolation:
    raise  # ADR-100: let FallbackAware see the raw type, don't wrap
except Exception as exc:
    # existing error-classification block
```

### Per-stage failure handling

A violation is not retried against the same endpoint: the call is counted as a failure and
`FallbackAwareSummarizationProvider` tries the next provider in `summary_fallback_providers`. The
exceptions are the retries and salvage below, each for a reply cut at its budget. See
[ADR-100 §3](../adr/ADR-100-response-shape-guardrails-for-cloud-llm-providers.md#3-failure-handling-per-stage-not-per-provider)
for the reasoning.

| Stage | A reply cut at its budget | Another bad reply |
| ----- | ------------------------- | ----------------- |
| Summary | Bullets summary on the OpenAI-compatible group: one retry at twice the budget, then the guardrail raises. Others: the guardrail raises (Ollama: logged, reply kept). | Guardrail raises; fallback provider runs. |
| Speaker resolution | The guardrail raises. | One re-roll (OpenAI-compatible group), then the guardrail raises. |
| KG | The complete topics and entities are kept (below). | `None`, a `kg_extraction_failed` show event, and the fallback chain when the provider has one. |
| Insights (extension) | The complete lines are kept (below). | Guardrail raises. |
| Cleaning (extension) | OpenAI-compatible group: one retry at temperature 0.4, then the chunk keeps its original text. Other providers: original text. | The chunk keeps its original text. |

Cleaning template:

```python
except _guardrails.GuardrailViolation:
    logger.warning(
        "<Service> cleaning output failed guardrail; returning original transcript text"
    )
    return text   # NOT raise — cleaning's contract permits the no-op fallback
```

### Salvage: keep what is complete

**Insight lists** (the extension's insight call, all six LLM providers). A cut insight reply is a list
with one insight per line, so truncation damages only the last line.
`salvage_truncated_lines` (`providers/insight_salvage.py`) drops that partial line and keeps the rest.
It acts only on a `finish_reason_length` violation with at least two lines; any other violation still
raises.

**KG replies** (every provider). `parse_kg_reply` (`kg/llm_extract.py`) parses the reply. If parsing
fails and `finish_reason` is `length`, `salvage_kg_reply` scans the JSON once, closes it after the last
complete topic or entity, and parses again. The partial last node is dropped. A complete but malformed
reply is not salvaged.

Counters and events show how often this fires:

| Name | Meaning |
| ---- | ------- |
| `gi_insight_salvage_events`, `gi_insight_salvage_lines_recovered` | Insight list cut, complete lines kept, and how many. |
| `gi_insight_salvage_failed_events` | Insight list cut with nothing recoverable: the episode loses its insights. |
| `gi_insight_salvage_loop_events` | Of the cut insight replies, those that were a decoding loop (one 12-word run repeated at least 50 times) rather than a list that ran long. |
| `gi_quote_extraction_truncated_events`, `gi_quote_extraction_loop_events` | Quote-extraction replies cut at the budget, and those that were a decoding loop. |
| `kg_salvaged_cut_total{provider}` (Prometheus) | KG replies cut at the budget whose complete nodes were kept. |
| `kg_reply_salvaged` (show event) | The same, per episode, with `kept_topics`, `kept_entities` and `dropped`. |
| `kg_extraction_failed` (show event) | No topics or entities came back; carries `provider` and `finish_reason`. |
| `cleaning_length_cut_retries_total{outcome}` (Prometheus) | Cleaning retries after a length cut. Outcomes: `retried_ok`, `retried_cut`, `fell_back`, `errored`. |
| `inference_guardrail_violations_total{service, reason}` (Prometheus) | Every guardrail violation. |

The `gi_*` counters are fields of the run's pipeline metrics (`workflow/metrics.py`) and appear in
`metrics.json`.

---

## Testing Your Provider

### E2E Server Mock Endpoints

For API providers, you must add mock endpoint handlers to the E2E test server (`tests/e2e/fixtures/e2e_http_server.py`). This allows tests to run without real API keys or internet access.

If the provider exposes a chat-completion-shaped endpoint, also extend the
mock server's `inject_violation` registry so guardrail E2E tests can target
it. The vocabulary is documented at the top of the `_injected_violations`
declaration in the mock server; follow the existing
`_emit_chat_violation` / `_emit_anthropic_violation` /
`_emit_gemini_violation` pattern.

### Testing Checklist

- [ ] **Unit Tests**: Test logic in isolation, mock all external dependencies.
- [ ] **Integration Tests**: Test provider with the real E2E server mock endpoints.
- [ ] **E2E Tests**: Test provider in the full pipeline context.
- [ ] **Guardrail E2E** (chat-shaped providers): inject empty / thinking-prose / finish-length response via the mock server, assert `GuardrailViolation` propagates out of the public method (not wrapped into `ProviderRuntimeError`). See `tests/e2e/test_cloud_guardrails_e2e.py` for the template.
- [ ] **Resilience E2E** (chat-shaped providers): inject permanent 5xx + transient 5xx via `set_error_behavior` / `set_transient_error`, assert behavior matches the per-stage contract. See `tests/e2e/test_cloud_resilience_e2e.py`.
- [ ] **Resource Management**: Verify `cleanup()` properly unloads models or closes connections.
- [ ] **Diarization providers only**: validate the new provider with a single-variable reprocess (only `diarization_provider` changed). See [Adding a diarization provider](#adding-a-diarization-provider).

## Adding a diarization provider

A diarization provider returns speaker clusters, and speaker labeling (the speaker roster) works on
those clusters. Labeling belongs to the installed extension ([ADR-168](../adr/ADR-168-installed-extensions.md)),
and it depends on how a model clusters: one model may merge a show's intro montage into the host's
cluster while another splits each host into several, and each shape breaks a different labeling
assumption. A new diarization model can therefore change speaker names even when the audio and every
other setting stay the same.

`diarization_provider` accepts `local`, `tailnet_dgx`, `gemini`, `deepgram` and `moss`
(`config.py`). Diarization providers can be chained with fallbacks
([RFC-106](../rfc/RFC-106-tiered-dgx-service-fallback.md)), so more than one cluster shape can occur
in one deployment.

To check a new diarizer, run a reprocess that changes only `diarization_provider` and diff the speaker
names against the previous diarizer's output. `config/profiles/reprocess_v22_community1.yaml` is the
template: its header describes it as the `cloud_balanced` routing with only the diarization backend
changed. Do not guess how the new model clusters; read the naming sidecar of each changed voice.

## Related Documentation

- [Protocol Extension Guide](./PROTOCOL_EXTENSION_GUIDE.md) - How to extend protocols
- [Provider Deep Dives](./PROVIDER_DEEP_DIVES.md) - Per-provider cards, including windows and context settings
- [ML Provider Reference](./ML_PROVIDER_REFERENCE.md) - Details on local ML models
- [Development Guide](./DEVELOPMENT_GUIDE.md) - Development workflow
