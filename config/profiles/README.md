# Pipeline profiles

This directory holds the ready-made pipeline profiles you pass to the main CLI with `--profile NAME`
or `--config config/profiles/NAME.yaml`, plus the audio-preprocessing presets they share. After
reading it you can pick a profile, run it, and tell which of the three kinds of YAML below you are
looking at.

Three kinds of YAML live here. Do not mix them.

## `config/profiles/*.yaml`: deployment profiles

Each profile describes **providers and research-backed defaults only**: no feeds, no output paths, no
per-run operational fields. Supply those through CLI flags or an operator config. The table lists
every profile file in this directory.

**Usage:**

```bash
python -m podcast_scraper.cli \
  --config config/profiles/cloud_balanced.yaml \
  --rss <feed_url> \
  --output-dir <output>
```

The merge rules (explicit keys, then the profile file, then the registry preset of the same name) are
in [Configuration: YAML preset](../../docs/api/CONFIGURATION.md).

### Cloud profiles

| Profile | Purpose | Provider shape |
| ------- | ------- | -------------- |
| [`cloud_balanced.yaml`](cloud_balanced.yaml) | The cloud profile with the best compound score (quality, cost, latency) | Deepgram transcription (speakers labelled in the same call, `diarize: false`), LiteLLM gateway for speaker detection and summary |
| [`cloud_balanced_deepseek_direct.yaml`](cloud_balanced_deepseek_direct.yaml) | `cloud_balanced` with the LLM stages sent straight to the DeepSeek API instead of through the gateway, so the pipeline still runs when the gateway is down | Deepgram transcription, DeepSeek for speaker detection and summary |
| [`cloud_quality.yaml`](cloud_quality.yaml) | Maximum cloud quality at about twice the cost | OpenAI Whisper API, Deepgram diarization, Gemini speaker detection, Anthropic summary, `mega_bundled` LLM mode |
| [`cloud_thin.yaml`](cloud_thin.yaml) | Minimal cloud stack for Compose: no local spaCy and no vector index | OpenAI Whisper API, Deepgram diarization, Gemini speaker detection and summary, `mega_bundled` LLM mode |
| [`cloud_openrouter.yaml`](cloud_openrouter.yaml) | Cloud profile whose LLM stages go through a LiteLLM gateway to OpenRouter | OpenAI transcription, LiteLLM gateway for speaker detection and summary |
| [`cloud_qwen.yaml`](cloud_qwen.yaml) | Cloud profile with the native Qwen provider talking directly to Alibaba's Qwen API (no gateway) | OpenAI transcription, `qwen` for speaker detection and summary |
| [`cloud_split_dgx_down.yaml`](cloud_split_dgx_down.yaml) | Best cloud option per stage for when the self-hosted GPU server is offline | Groq transcription, Deepgram diarization, DeepSeek for speaker detection and summary |
| [`homelab_balanced.yaml`](homelab_balanced.yaml) | `cloud_balanced` pointed at a second environment of the same LiteLLM gateway, which exposes one model alias and one key per environment | Same shape as `cloud_balanced`, with the environment's own summary alias |
| [`dev_cloud_balanced.yaml`](dev_cloud_balanced.yaml) | Development twin of `cloud_balanced`: the same routing, with the raw-audio archive kept locally instead of in remote storage | Same as `cloud_balanced`, `audio_storage_backend: local` |

### Self-hosted GPU server profiles

These use a GPU server you run (the `tailnet_dgx*` providers, `dgx_tailnet_host`).

| Profile | Purpose | Provider shape |
| ------- | ------- | -------------- |
| [`prod_dgx_full.yaml`](prod_dgx_full.yaml) | Full pipeline on the self-hosted server, with the LLM reached through the LiteLLM gateway | `tailnet_dgx_whisper` transcription, `tailnet_dgx` diarization (pyannote community-1), vLLM speaker detection, summary, GI and quote grounding, GI value gate, translation model on its own endpoint, remote audio archive with local eviction, circuit breaker, `resilience_failure_strategy: hold` |
| [`dev_dgx_full.yaml`](dev_dgx_full.yaml) | Development twin of `prod_dgx_full`: the same routing, with the audio archive kept locally | Same as `prod_dgx_full`, `audio_storage_backend: local` |
| [`cloud_with_dgx_primary.yaml`](cloud_with_dgx_primary.yaml) | Self-hosted Whisper and pyannote first, with cloud fallback | `tailnet_dgx_whisper` transcription, `tailnet_dgx` diarization, LiteLLM gateway for speaker detection and summary. Fallback chains: transcription to local Whisper then Deepgram, diarization to local pyannote then Deepgram, summary to DeepSeek |
| [`preprod_local_whisper.yaml`](preprod_local_whisper.yaml) | Pre-production variant of `cloud_with_dgx_primary` with one change: transcription runs on local Whisper `small.en` | Local Whisper, Gemini speaker detection and summary, `mega_bundled` LLM mode |
| [`local_dgx_balanced.yaml`](local_dgx_balanced.yaml) | Local Whisper and spaCy with Ollama on the GPU server, and cloud degradation as the fallback | Whisper `small.en`, spaCy, Ollama `qwen3.5:35b` in `bundled` mode, `tailnet_dgx` diarization |
| [`local_dgx_full.yaml`](local_dgx_full.yaml) | Pure self-hosted measurement profile with no cloud fallback, for comparison runs | Whisper `small.en`, spaCy, Ollama `qwen3.5:35b` in `bundled` mode, `tailnet_dgx` diarization |
| [`eval_default.yaml`](eval_default.yaml) | Baseline for internal model comparisons | `tailnet_dgx_whisper` transcription, `tailnet_dgx` diarization, vLLM speaker detection and summary |
| [`experiment_dgx_only.yaml`](experiment_dgx_only.yaml) | The whole pipeline on your own hardware, with no cloud API at any stage | `tailnet_dgx_whisper`, `tailnet_dgx` diarization, Ollama `qwen3.5:35b` |
| [`experiment_dgx_moss.yaml`](experiment_dgx_moss.yaml) | Same as `experiment_dgx_only` except that the MOSS joint model replaces both Whisper and pyannote, so a comparison isolates the audio stage | `moss` transcription and diarization, Ollama `qwen3.5:35b` |

### Local and offline profiles

| Profile | Purpose | Provider shape |
| ------- | ------- | -------------- |
| [`local.yaml`](local.yaml) | Fully local and privacy-first, no API cost | Whisper `small.en`, spaCy, Ollama `hermes3:8b` in `bundled` mode |
| [`airgapped.yaml`](airgapped.yaml) | No network and no Ollama daemon | Whisper `medium.en`, spaCy, SummLlama3.2-3B |
| [`airgapped_thin.yaml`](airgapped_thin.yaml) | Minimal airgapped profile with lower memory and start-up cost | Whisper `tiny.en`, spaCy, `bart-small` |
| [`dev.yaml`](dev.yaml) | Fastest and cheapest, friendly to CI, no GI or KG | Whisper `tiny.en`, spaCy `sm`, `bart-small` (the `ml_small_authority` mode) |
| [`test_default.yaml`](test_default.yaml) | What the tests load when no profile is named; pins cheap models and lets field defaults pick the providers | `tiny.en`, `bart-small`, Ollama `llama3.1:8b` |

### Reprocessing profiles

These rebuild parts of an existing corpus. Run them with `--reprocess-existing-only`, usually into a separate output directory.

| Profile | Purpose | Provider shape |
| ------- | ------- | -------------- |
| [`reprocess_dgx_no_llm.yaml`](reprocess_dgx_no_llm.yaml) | Rebuild the deterministic layer (transcript, segments, ad-free transcript, speaker diagnostics) on the self-hosted server with no LLM spend | `tailnet_dgx_whisper`, `tailnet_dgx` diarization, spaCy, GI and KG off |
| [`reprocess_dgx_turbo.yaml`](reprocess_dgx_turbo.yaml) | `reprocess_dgx_no_llm` with a different DGX Whisper model (large-v3-turbo), so the ASR model is the only variable in a comparison | Same as `reprocess_dgx_no_llm` |
| [`reprocess_v22_community1.yaml`](reprocess_v22_community1.yaml) | `cloud_balanced` routing with diarization moved to the self-hosted pyannote community-1 server | OpenAI transcription, `tailnet_dgx` diarization, Gemini speaker detection and summary |
| [`reprocess_v23_turbo.yaml`](reprocess_v23_turbo.yaml) | `reprocess_v22_community1` with one change: transcription on the self-hosted Whisper turbo server | `tailnet_dgx_whisper`, `tailnet_dgx` diarization, Gemini speaker detection and summary |

### Fixture profiles

| Profile | Purpose | Provider shape |
| ------- | ------- | -------------- |
| [`fixture_validation.yaml`](fixture_validation.yaml) | Lean run that produces the pipeline-run tree the app-validation corpus builder reads summaries and durations from | No transcription (`transcribe_missing: false`), LiteLLM summary, GI and KG off |
| [`fixture_validation_dgx.yaml`](fixture_validation_dgx.yaml) | The same tree produced on the self-hosted server with real GI and KG | No transcription, vLLM, GI and KG on |

### Bake-off profiles

Each `bakeoff_*` profile holds the pipeline settings fixed and changes only the summary and speaker-detection model or route, so models compare on equal terms. They set no transcription provider; they are meant for the `relabel_only` and `rederive_only` reprocess stages over stored transcripts.

| Profile | Model or route |
| ------- | -------------- |
| [`bakeoff_anthropic_haiku.yaml`](bakeoff_anthropic_haiku.yaml) | Native Anthropic provider, `claude-haiku-4-5` |
| [`bakeoff_deepseek_native_flash.yaml`](bakeoff_deepseek_native_flash.yaml) | Native DeepSeek provider, `deepseek-v4-flash` |
| [`bakeoff_gemini_flash.yaml`](bakeoff_gemini_flash.yaml) | Native Gemini provider, `gemini-2.5-flash` |
| [`bakeoff_gemini_pro.yaml`](bakeoff_gemini_pro.yaml) | Native Gemini provider, `gemini-2.5-pro` |
| [`bakeoff_groq_qwen36.yaml`](bakeoff_groq_qwen36.yaml) | Native Groq provider, `qwen/qwen3.6-27b` |
| [`bakeoff_openai_gpt.yaml`](bakeoff_openai_gpt.yaml) | Native OpenAI provider, `gpt-4.1-mini` |
| [`bakeoff_qwen_native_dashscope.yaml`](bakeoff_qwen_native_dashscope.yaml) | Native Qwen provider on Alibaba's API, `qwen3.7-flash` |
| [`bakeoff_litellm_deepseek_flash.yaml`](bakeoff_litellm_deepseek_flash.yaml) | LiteLLM gateway, DeepSeek v4 flash |
| [`bakeoff_litellm_dspro.yaml`](bakeoff_litellm_dspro.yaml) | LiteLLM gateway, DeepSeek v4 pro |
| [`bakeoff_litellm_glm47flash.yaml`](bakeoff_litellm_glm47flash.yaml) | LiteLLM gateway, GLM 4.7 flash |
| [`bakeoff_litellm_glm52.yaml`](bakeoff_litellm_glm52.yaml) | LiteLLM gateway, GLM 5.2 |
| [`bakeoff_litellm_kimi.yaml`](bakeoff_litellm_kimi.yaml) | LiteLLM gateway, Kimi K2.6 |
| [`bakeoff_litellm_qwen36.yaml`](bakeoff_litellm_qwen36.yaml) | LiteLLM gateway, Qwen3.6 35B |
| [`bakeoff_litellm_qwen37.yaml`](bakeoff_litellm_qwen37.yaml) | LiteLLM gateway, Qwen3.7 flash |
| [`bakeoff_litellm_qwen37_finale.yaml`](bakeoff_litellm_qwen37_finale.yaml) | LiteLLM gateway, Qwen3.7 flash, with `gi_max_insights: 12` and `gi_insight_chunk_chars: 30000` (`bakeoff_litellm_qwen37` uses 8 and 20000) |

### Legacy

[`profile_freeze.example.yaml`](profile_freeze.example.yaml) is a stub from before version 2.6, superseded by the files in [`freeze/`](freeze/). It is kept so older links still resolve.

### Registry status: two first-class shapes

Profile YAMLs come in two flavours; both are valid.

1. **Preset-backed**: the YAML declares `profile: <name>` and matches a
   `ProfilePreset` in
   [`src/podcast_scraper/providers/ml/model_registry.py`](../../src/podcast_scraper/providers/ml/model_registry.py).
   Use this when every stage choice has a research-backed `StageOption` and the
   profile pins both PROVIDER and MODEL for every stage. Drift between the YAML
   and the preset is caught by
   [`test_profile_yaml_registry_drift.py`](../../tests/integration/providers/ml/test_profile_yaml_registry_drift.py).
2. **YAML-only**: the YAML carries no `profile:` field. The drift test
   skips it. Two legitimate reasons:
   - **Structural**: the profile only pins MODEL across vendors, not PROVIDER
     (for example `test_default` lets field defaults pick the provider per code path).
     The six-field `ProfilePreset` shape cannot represent that.
   - **Tactical**: the profile is a transient mirror or pre-promotion stub
     (for example `preprod_local_whisper` mirrors `cloud_with_dgx_primary` with one
     stage swap).

   YAML-only profiles must carry a `Registry status: YAML-only` comment
   explaining why; the drift test asserts this.

### Screenplay and diarization

Profiles that use **local Whisper** (`transcription_provider: whisper` or
`tailnet_dgx_whisper`) set **`screenplay: true`** and **`diarize: true`** by default. Cloud
transcription profiles set them per provider:

- `cloud_balanced` and the profiles built on it use Deepgram, which labels speakers in the same
  call: `diarize: false`, `screenplay: true`.
- `cloud_quality` and `cloud_thin` use OpenAI transcription with `diarize: true` and
  `diarization_provider: deepgram`.
- Gemini and Mistral transcription return no timestamped segments, so `screenplay` is switched off for
  them and an explicit `diarize: true` is a validation error.

The full rule per provider is in
[Configuration: screenplay, diarization and transcription providers](../../docs/api/CONFIGURATION.md#screenplay-diarization-and-transcription-providers).

Local neural diarization requires **`HF_TOKEN`** (or `hf_token` in config) and `pip install -e ".[ml]"`.
Disable it with `diarize: false` or the CLI flag **`--no-diarize`**. See the
[Audio Pipeline Guide](../../docs/guides/AUDIO_PIPELINE_GUIDE.md).

## `config/profiles/audio/*.yaml`: audio preprocessing presets

Named bundles of audio-preprocessing fields (bitrate, sample rate, silence
trim, target loudness). Deployment profiles reference them through the
`audio_preprocessing_profile` field, so one edit to a preset updates every
profile that uses it.

Most deployment profiles reference
[`audio/speech_optimal_v1.yaml`](audio/speech_optimal_v1.yaml) (the default
preset, tuned for Whisper); the bake-off, fixture and `test_default` profiles, `cloud_openrouter`, `cloud_qwen`, `cloud_split_dgx_down` and `local_dgx_full` do not set the field. See [`audio/README.md`](audio/README.md) for the full
workflow and merge-precedence rules.

**Orthogonal to `ml_preprocessing_profile`** (ML-only text cleaning such as
`cleaning_v4`). Audio preprocessing and text cleaning are different pipeline
stages; both are configurable from deployment profiles.

## `config/profiles/freeze/*.yaml`: performance capture profiles

Companion profiles for capturing per-provider timing and cost profiles under a
fixed end-to-end fixture; the `make profile-freeze` target was removed from this
repository. Each freeze
profile is **maximally oriented toward its provider** (filename = provider)
and is merged with [`freeze/_defaults.yaml`](freeze/_defaults.yaml) at
run time to supply operational fields.

Local-whisper freeze profiles also set **`screenplay: true`** and **`diarize: true`**.

See [`freeze/README.md`](freeze/README.md) for the workflow and matrix.

## Acceptance runner matrix (`config/acceptance/`)

Cross-link only: the acceptance runner merges
[`MAIN_ACCEPTANCE_CONFIG.yaml`](../acceptance/MAIN_ACCEPTANCE_CONFIG.yaml) with YAML under
[`fragments/`](../acceptance/fragments/). That layout is independent of
the freeze profiles; see [`acceptance/README.md`](../acceptance/README.md)
for stems, environment variables, and CI usage.
