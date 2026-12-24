# Pipeline and workflow guide

This guide describes how the podcast_scraper pipeline runs: entry points, flow, module roles, and behavioral quirks. For strategic architecture, ADRs, and planned evolution, see [Architecture](../architecture/ARCHITECTURE.md).

## High-level flow

Steps marked **(extension)** are not built into this repository. An installed extension
([Glossary](GLOSSARY.md#extension)) provides them through stage hooks
([ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)); each hook
answers a plain default without one. Speaker detection, diarization and naming, the ad-free
transcript and anonymous render, grounded-insight extraction, and the bridge and context digest are
the extension's. Everything else below runs from this repository alone.

1. **Entry**: `podcast_scraper.cli.main` parses CLI args (optionally merging JSON/YAML from `--config`, a named preset from `--profile`, and feed lists from `--feeds-spec` / `--rss-file` / argv) into a validated `Config` object and applies global logging preferences. Human-oriented overview: [CLI.md — Quick Start](../api/CLI.md#quick-start).
2. **Multi-feed outer loop**: When `Config.rss_urls` contains **two or more** feeds, `cli.main` and `service.run` iterate feeds sequentially: for each URL they derive a child `output_dir` under `<corpus_parent>/feeds/<stable_feed_id>/` and invoke the same inner pipeline with a single-feed sub-config. Failures are logged per feed; the overall process exit code reflects whether any feed failed.
3. **Run orchestration**: `workflow.orchestration.run_pipeline` coordinates the end-to-end job for **one** feed at a time: output setup, RSS acquisition, **episode selection** (`prepare_episodes_from_feed`: `episode_order`, optional `episode_since` / `episode_until`, `episode_offset`, `max_episodes`; see [CONFIGURATION.md — Episode selection](../api/CONFIGURATION.md#episode-selection)), episode materialization, transcript download, optional transcription, diarization and speaker naming, optional metadata generation, translation and summarization, and cleanup. When `Config.monitor` is true (`--monitor`), a child process samples the pipeline PID and renders a live RSS, CPU and stage view (or plain `.monitor.log` when stderr is not a TTY) while updating `.pipeline_status.json`. The parent may start a stdin listener for the optional py-spy profiler (press `f`) when `.[monitor]` is installed (see [Live Pipeline Monitor](LIVE_PIPELINE_MONITOR.md), RFC-065).
4. **Episode handling**: For each `Episode`, `workflow.episode_processor.process_episode_download` either saves an existing publisher transcript or enqueues the media for transcription. Three kinds of publisher transcript are refused, and the episode is transcribed from its audio instead: an HTML or JSON file (`rejected_unusable_format`), a transcript with no speaker turns (`rejected_no_speaker_turns`), and one with no punctuation (`rejected_unpunctuated`). See [Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md#publisher-transcripts-and-the-transcript-cache).
5. **Speaker detection (extension)** (RFC-010): When automatic speaker detection is enabled (`auto_speakers`), host and guest names are detected from the feed and episode metadata before the episode is processed, by NER (spaCy) or one of the LLM speaker-detection providers. The feed's `itunes:author` names are passed along as roster input. The pipeline logs a debug message when transcription parallelism is ignored because of a provider limitation (for example, Whisper always runs sequentially).
6. **Audio preprocessing** (RFC-040): When `preprocessing_enabled` is set, audio files are optimized before transcription. Preprocessing runs on the TranscriptionProcessor thread (`_preprocess_audio_if_needed` in `workflow.episode_processor`), just before the provider receives the audio.
   - The audio is converted to mono, resampled to the configured rate (default 16 kHz), loudness normalized, then encoded to MP3 (`libmp3lame`).
   - Silence removal is a separate switch, `preprocessing_silence_removal`, and is off by default: removing interior silence shifts every later timestamp earlier.
   - The default MP3 bitrate is auto: 64 kbps for local transcription (for example Whisper) and 48 kbps for `openai` and `gemini`, to reduce payload size.
   - If a cached or freshly encoded file is still over the shared post-preprocess cap for those providers, the pipeline may run more FFmpeg re-encodes at lower standard bitrates until the file is under a target size or the minimum bitrate.
   - The preprocessing cache key includes the MP3 bitrate, so different rungs do not collide.
7. **Transcription ([ASR](GLOSSARY.md#asr))**: When transcription of missing transcripts is enabled (`transcribe_missing`), the media is downloaded to a temp area and transcribed by the configured provider (`whisper`, `openai`, `gemini`, `mistral`, `deepgram`, `groq`, `tailnet_dgx_whisper`, `moss`; an optional fallback chain via `transcription_fallback_provider(s)`). `tailnet_dgx_whisper` runs on a [self-hosted GPU server](GLOSSARY.md#self-hosted-gpu-server-dgx) reached over a [tailnet](GLOSSARY.md#tailnet); `moss` is the [Moss](GLOSSARY.md#moss) provider. API providers may route oversized audio through `AudioChunker`, which splits the file. A transcript in the wrong language is refused. A finished transcript is cached by audio hash; the cache key also carries the speaker stage that follows ASR, so a transcript stored without that stage is never replayed to a run that has it. See [Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md).
8. **Diarization and speaker naming (extension)**: When `diarize=true` (default for `whisper` and `tailnet_dgx_whisper`; opt-in for the other eligible providers, not available for `gemini` or `mistral`), speaker turns are computed (`local` pyannote, `tailnet_dgx`, `gemini`, `deepgram` or `moss`) and the speakers are named. `deepgram` and `moss` return a native speaker roster. The result is formatted as a screenplay (`screenplay`) and saved as `<base>.txt` together with `.asr.json`, `.segments.json` and speaker diagnostics.
9. **Transcript sidecars (extension)**: Next to the transcript the pipeline writes an ad-free copy (`save_adfree_transcript`, default on; English episodes only. A translated episode gets its ad-free base from the translation stage), an anonymous render, and the speaker-turns artifact `.turns.json`. The per-episode processing manifest (`.manifest.json`) records the `asr`, `diarization` and `naming` blocks.
10. **Metadata generation** (PRD-004/RFC-011): When enabled (`generate_metadata`, default on), per-episode metadata documents are generated on the **ProcessingProcessor** thread, capturing feed-level and episode-level information, detected speaker names, and processing metadata in JSON/YAML format. `metadata.json` is written last, after the stages below. The stage's deadline starts at `summarization_timeout` and grows with the transcript's word count (`metadata_sec_per_1k_words`); the word count is read from the transcript under the run directory (`utils/timeout_config.py`, `workflow/stages/processing.py`).
11. **Translation** (RFC-124): When the transcript language differs from the target language and `translate_api_base` and `translate_model` are set, the translation stage produces the English transcript (provider `gemma_translate`). English is the canonical transcript; the source-language files move to `<base>.<lang>.*`.
    - Translating the transcript turn by turn needs the extension's screenplay and speaker-turn hooks; without them the stage skips the transcript.
    - The stage also translates the episode's title and description (`title_en`, `description_en` in `<base>.translation.json`, with a hash of each source so an unchanged text is not translated again).
    - Once per feed, it translates the show's title, description and category (`feeds/<feed>/show.translation.json`).
    - When only these texts were translated, the episode's ledger status is `skipped` with a `skip_reason`.
    - Each English segment keeps the source turn's `speaker`, `speaker_role` and `voice_type`.

    See [Multilingual Arc](../architecture/MULTILINGUAL_ARC.md).
12. **Summarization** (PRD-005/RFC-012): When enabled (`generate_summaries`, default off), episode transcripts are cleaned (`transcript_cleaning_strategy`) and summarized using the configured `summary_provider`. It accepts 13 values:
    - `transformers` (the default): local BART, PEGASUS and LED models via `MLProvider`.
    - `summllama`: a local SummLlama model.
    - `openai`, `gemini`, `grok`, `mistral`, `deepseek`, `anthropic`, `ollama`, `vllm`, `litellm` (a [LiteLLM gateway](GLOSSARY.md#litellm-gateway)), `qwen` and `groq`: LLM providers that use prompt templates.

    The hybrid MAP-REDUCE summarizer was retired ([ADR-154](../adr/ADR-154-hybrid-map-reduce-retirement.md)) and `hybrid_ml` is refused. A summary reply is parsed as the model sent it. Afterwards a bullet that is page furniture as a whole (for example "Subscribe to our newsletter.") is dropped, and a reply whose bullets are all furniture fails (`parse_summary_reply` in `workflow/metadata_generation.py`). See [ML Provider Reference](ML_PROVIDER_REFERENCE.md) for ML architecture details and [Preprocessing Profiles Guide](PREPROCESSING_PROFILES_GUIDE.md) for the cleaning.
13. **Run tracking**: Run manifests capture system state at pipeline start. Per-episode stage timings track processing duration. Run summaries combine manifest and metrics. Episode index files list all processed episodes with status.
14. **Progress/UI**: All long-running operations report progress through the pluggable factory in `utils.progress`, defaulting to `rich` in the CLI.
15. **GIL extraction (extension)** (PRD-017): When enabled (`generate_gi`, default off), the Grounded Insight Layer extracts structured insights and verbatim quotes from transcripts, links them via grounding relationships, and writes a `gi.json` file per episode. This step runs after summarization and uses the same multi-provider architecture.
    - Quotes are located in the served ad-free transcript, so their offsets are positions in that text.
    - A reply cut at its output budget keeps its complete insights.
    - The run summary counts the cuts that were a decoding loop (`gi_insight_salvage_loop_events`, `gi_quote_extraction_loop_events`).

    See [Architecture](../architecture/ARCHITECTURE.md) for details.
16. **KG extraction** (RFC-055): When enabled (`generate_kg`, default off), Knowledge Graph extraction produces structured topic and entity graphs from the transcript, writing `*.kg.json` per episode. See [Knowledge Graph Guide](KNOWLEDGE_GRAPH_GUIDE.md) for details.
17. **Bridge and context digest (extension)**: When GI or KG ran, a `.bridge.json` joins their identifiers ([ADR-086](../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md)); a `.context.json` context digest is built last. Without the extension neither file is written.
18. **After the episodes (feed finalize)**: Each feed ends with these writes:
    - The run writes `index.json`, `show.json`, `metrics.json` and `run.json`.
    - With `vector_search`, it updates the search index.
    - When `enrichment.enabled`, it enqueues a corpus enrichment job (a queued job the API promotes, not a detached subprocess).

    A multi-feed batch adds these steps:
    - Each feed only derives its own episodes' edges.
    - The batch then writes `corpus_manifest.json` and `corpus_run_summary.json`, and enqueues enrichment once at the corpus root.
    - With `vector_search`, it indexes the corpus in a subprocess.

    The identity ledger is refreshed after the queued enrichment job. A single-feed run also refreshes it when `vector_search` is on and the edge pass rewrote files. A multi-feed batch that queued no enrichment refreshes it once at the end.

## Pipeline flow diagram

**The per-episode work is not linear.** The pipeline runs three concurrent
threads with queue handoffs so audio work (preprocessing / ASR / diarization)
overlaps with LLM work (metadata / summary / GI / KG). The linear flow below is
a per-episode logical order; below it is the concurrency swim-lane showing how
those steps distribute across threads at runtime.

### Per-episode logical order

```mermaid
flowchart TD
    Start([CLI Entry]) --> Parse[Parse CLI Args & Config Files]
    Parse --> Validate[Validate & Normalize Config]
    Validate --> Setup[Setup Output Directory]
    Setup --> FetchRSS[Fetch & Parse RSS Feed]
    FetchRSS --> ExtractEpisodes[Select items then extract episode metadata]
    ExtractEpisodes --> DetectSpeakers{Speaker Detection Enabled?}
    DetectSpeakers -->|Yes| ExtractHosts["Detect hosts and guests (extension)"]
    DetectSpeakers -->|No| ProcessEpisodes[Process Episodes]
    ExtractHosts --> ProcessEpisodes
    ProcessEpisodes --> CheckTranscript{Transcript Available?}
    CheckTranscript -->|Yes| DownloadTranscript[Download Publisher Transcript]
    DownloadTranscript -.->|HTML or JSON, no speaker turns, unpunctuated| QueueASR
    CheckTranscript -->|No| QueueASR[Queue for ASR]
    QueueASR --> DownloadMedia[Download Media File]
    DownloadMedia --> Preprocess{Preprocessing Enabled?}
    Preprocess -->|Yes| PreprocessAudio[Preprocess Audio: Mono, 16kHz, Normalize, MP3]
    Preprocess -->|No| Transcribe
    PreprocessAudio --> Transcribe[ASR Transcription]
    Transcribe --> Diarize{Diarization Enabled?}
    Diarize -->|Yes| DiarizeName["Diarize + Name Speakers (extension)"]
    Diarize -->|No| SaveTranscript
    DiarizeName --> FormatScreenplay[Format Screenplay]
    FormatScreenplay --> SaveTranscript[Save Transcript + Sidecars + Turns]
    DownloadTranscript --> SaveTranscript
    SaveTranscript --> GenerateMetadata{Metadata Generation?}
    GenerateMetadata -->|Yes| CreateMetadata[Start metadata entry]
    GenerateMetadata -->|No| Cleanup
    CreateMetadata --> TranslateCheck{Translation Needed?}
    TranslateCheck -->|Yes| Translate[Translate to English]
    TranslateCheck -->|No| GenerateSummary
    Translate --> GenerateSummary{Summarization Enabled?}
    GenerateSummary -->|Yes| Summarize[Clean + Summarize]
    GenerateSummary -->|No| GILCheck
    Summarize --> GILCheck{GIL Extraction?}
    GILCheck -->|Yes| ExtractGIL["Extract Insights + Quotes (extension)"]
    GILCheck -->|No| KGCheck
    ExtractGIL --> GroundInsights[Ground Insights with Quotes]
    GroundInsights --> WriteGI[Write gi.json]
    WriteGI --> KGCheck{KG Extraction?}
    KGCheck -->|Yes| ExtractKG[Extract Topic Graph]
    KGCheck -->|No| Bridge
    ExtractKG --> WriteKG[Write kg.json]
    WriteKG --> Bridge["Bridge + Context Digest (extension), then metadata.json"]
    Bridge --> Cleanup[Cleanup Temp Files]
    Cleanup --> End([Complete])

    style Start fill:#e1f5ff
    style End fill:#d4edda
    style ProcessEpisodes fill:#fff3cd
    style Transcribe fill:#f8d7da
    style GenerateMetadata fill:#d1ecf1
    style ExtractGIL fill:#e8daef
    style ExtractKG fill:#d5f5e3
```

### Concurrency by thread

```mermaid
flowchart LR
    subgraph M[Main thread]
        direction TB
        M1["Speaker detection (extension) + download"] --> M2[Publisher transcript or queue media]
    end
    subgraph T[TranscriptionProcessor thread]
        direction TB
        T1[Preprocess audio] --> T2["ASR, then diarization + naming (extension)"]
        T2 --> T3[Screenplay, transcript + sidecars]
    end
    subgraph P[ProcessingProcessor thread]
        direction TB
        P1[Metadata generation] --> P2[Translation]
        P2 --> P3[Cleaning + summary]
        P3 --> P4["GI extraction + grounding (extension)"]
        P4 --> P5[KG extraction]
        P5 --> P6["Bridge + context digest (extension), then metadata.json"]
    end

    M2 -.transcription_jobs queue.-> T1
    T3 -.processing_jobs queue.-> P1
```

- **Main thread** (`process_episodes`, sequential or a `workers` pool) drives
  speaker detection and downloads. Backpressure via
  ``cfg.transcription_queue_size`` on the transcription queue.
- **TranscriptionProcessor thread** (started when `transcribe_missing` is on
  and it is not a dry run) consumes the transcription queue at
  ``cfg.transcription_parallelism`` (default **1**; API providers can safely
  bump). Audio preprocessing, ASR, diarization and naming run here.
- **ProcessingProcessor thread** (started when `generate_metadata` is on)
  consumes the processing queue at ``cfg.processing_parallelism`` (default
  **2**). This is where all LLM-side work lands per episode.
- **Queue handoff** — the moment a transcript is saved to disk, the
  transcription thread queues a `ProcessingJob` (`stages/transcription.py`
  ProcessingJob enqueue). The processing thread picks it up while the next
  audio episode is still being transcribed.

## Parallelism observability

Every run reports six numbers in the run summary JSON (the file `metrics.py`
writes at end-of-run) that let you see whether the overlap actually happened.
`.pipeline_status.json` is a separate per-stage progress tracker and does
NOT carry these fields; a live-monitor view of overlap would need its own
sampling loop against the accumulating interval lists.

Every run also emits a single `INFO`-level one-liner right before the
detailed metrics dump (`log_parallelism_summary`), formatted as:

```text
Parallelism: overlap=0.72 busy=0.85 queue_idle=1.2s inline=42 safety_net=0 handoff_p95=0.34s
```

`n/a` in the overlap / busy / handoff fields means the corresponding thread
did not engage on this run (dry-run, disabled, or purely fresh cache). Grep
for `Parallelism:` in the run log to eyeball trends across runs.

| Metric | Meaning |
| ------ | ------- |
| `processing_overlap_ratio` | Of the TranscriptionProcessor's active window, the fraction the ProcessingProcessor was ALSO active. Range `[0, 1]`. `None` when transcription didn't run. |
| `processing_thread_busy_ratio` | Of the pipeline's wall time, the fraction the ProcessingProcessor was active. `None` when processing didn't run. |
| `processing_thread_queue_idle_seconds` | Cumulative time the ProcessingProcessor was blocked on an empty queue. High = upstream stall; bump `transcription_parallelism`. |
| `inline_processed_episodes_count` | Episodes summarized by the inline ProcessingProcessor. Expected to equal the total on a healthy run. |
| `safety_net_processed_episodes_count` | Episodes summarized by the tail `parallel_episode_summarization` fallback. Should be `0` on a healthy run — non-zero triggers a warning in the logs (inline path silently skipped these). |
| `handoff_latency_seconds_per_episode` | Per-episode delta from transcript-saved to processing-job-picked-up. Small p95 = healthy handoff. |

**Reading them (rule of thumb):**

- Overlap high + busy_ratio high → pipeline is balanced. Bumping either knob
  gives you diminishing returns.
- Overlap low + busy_ratio low + queue_idle high → audio-bound. Processing
  thread waits on transcription. Bump `transcription_parallelism` (for API
  providers) or invest in a faster transcription provider.
- Overlap low + busy_ratio high + queue_idle low → LLM-bound. Processing
  thread keeps up until audio slows down. Bump `processing_parallelism` if
  the LLM path can accept more concurrency (rate-limits permitting).
- `safety_net_processed_episodes_count > 0` → investigate the inline path
  before tuning knobs. A parallelism bump won't help if episodes are silently
  falling through.

Implementation lives in `workflow/metrics.py` (`_merge_intervals`,
`_intervals_intersection_total`, `finalize_parallelism_snapshot`).

## Module roles in the pipeline

- **`cli.py`**: Parse/validate CLI arguments, integrate config files, set up progress reporting, trigger `run_pipeline`. Optimized for interactive command-line use.
- **`service.py`**: Service API for programmatic/daemon use. Provides `service.run()` and `service.run_from_config_file()` functions that return structured `ServiceResult` objects. Works exclusively with configuration files (no CLI arguments), optimized for non-interactive use (supervisor, systemd, etc.). Entry point: `python -m podcast_scraper.service --config config.yaml`.
- **`config.py`**: Immutable Pydantic model representing all runtime options; JSON/YAML loader with strict validation and normalization helpers. Includes language configuration, NER settings, and speaker detection flags (RFC-010).
- **workflow.orchestration**: Pipeline coordinator that orchestrates directory prep, RSS parsing, download concurrency, Whisper lifecycle, speaker detection coordination, and cleanup. Emits `.pipeline_status.json` stage updates when `monitor` is enabled.
- **`monitor/`** (RFC-065): `start_monitor_subprocess()` (`multiprocessing` `spawn`), `.pipeline_status.json` helpers, a cross-process `psutil` sampler, `rich.Live` on stderr or `.monitor.log`, `memray_util` and `py_spy_listener`. See [Live Pipeline Monitor](LIVE_PIPELINE_MONITOR.md).
- **workflow.stages.scraping**: RSS fetch/parse (`fetch_and_parse_feed`) and **episode selection** (`prepare_episodes_from_feed`) before `Episode` construction — order, optional publish-date window, offset, and cap ([CONFIGURATION.md — Episode selection](../api/CONFIGURATION.md#episode-selection)). **Guide:** [RSS and feed ingestion](RSS_GUIDE.md).
- **rss.parser**: Safe RSS/XML parsing using `defusedxml` ([ADR-002](../adr/ADR-002-security-first-xml-processing.md)), discovery of transcript/enclosure URLs, publication-date helpers for filtering, and creation of `Episode` models from selected items.
- **rss.downloader** / **rss.http_policy**: HTTP session pooling with retry-enabled adapters (configurable via `Config`; `configure_downloader()` and `configure_http_policy()` at pipeline start for retries and optional per-host pacing, a circuit breaker and RSS conditional GET), streaming downloads, and shared progress hooks. **Guide:** [RSS and feed ingestion](RSS_GUIDE.md).

- **workflow.episode_processor**: Episode-level decision logic, transcript storage, Whisper job management, delay handling, and file naming rules. Integrates detected speaker names into Whisper screenplay formatting.
- **utils.filesystem**: Filename sanitization, output directory derivation based on feed hash ([ADR-003](../adr/ADR-003-deterministic-feed-storage.md)), run suffix logic, and helper utilities for Whisper output paths.
- **Provider System** (RFC-013, RFC-029): Protocol-based provider architecture for transcription, speaker detection, and summarization ([ADR-020](../adr/ADR-020-protocol-based-provider-discovery.md)). Each capability has a protocol interface (`TranscriptionProvider`, `SpeakerDetector`, `SummarizationProvider`) and factory functions that create provider instances based on configuration. Providers implement `initialize()`, protocol methods (e.g., `transcribe()`, `summarize()`), and `cleanup()`. See [Provider Implementation Guide](PROVIDER_IMPLEMENTATION_GUIDE.md) for details.
- **Unified Providers** (RFC-029): `summary_provider` accepts 13 values (`config.py`): 1 local transformer provider, 1 local SummLlama provider and 11 LLM providers. Each is one provider class that implements several protocols ([ADR-024](../adr/ADR-024-unified-provider-pattern.md)). The table lists which other provider settings accept the same value (`transcription_provider`, `speaker_detector_provider`); the speaker detection itself is the extension's:

  | `summary_provider` | Provider class | Also a `transcription_provider` | Also a `speaker_detector_provider` | Notes |
  | --- | --- | --- | --- | --- |
  | `transformers` | `MLProvider` | as `whisper` | as `spacy` | Local, no API cost |
  | `summllama` | `SummLlamaProvider` | no | no | Local, single pass, no map-reduce |
  | `openai` | `OpenAIProvider` | yes | yes | Cloud, prompt-managed |
  | `gemini` | `GeminiProvider` | yes | yes | Cloud |
  | `anthropic` | `AnthropicProvider` | no | yes | Cloud |
  | `mistral` | `MistralProvider` | yes | yes | Cloud |
  | `deepseek` | `DeepSeekProvider` | no | yes | Cloud, OpenAI-compatible |
  | `grok` | `GrokProvider` | no | yes | Cloud |
  | `ollama` | `OllamaProvider` | no | yes | Local LLM |
  | `vllm` | `VLLMProvider` | no | yes | Self-hosted, OpenAI-compatible |
  | `litellm` | `LiteLLMProvider` | no | yes | Gateway, OpenAI-compatible |
  | `qwen` | `QwenProvider` | no | yes | OpenAI-compatible |
  | `groq` | `GroqProvider` | yes | yes | Cloud, OpenAI-compatible |

  - **Factories**: Factory functions in `transcription/factory.py` and `summarization/factory.py`, and the speaker-detection stage's factory, create the appropriate unified provider based on configuration.
  - **Capabilities**: `providers/capabilities.py` defines `ProviderCapabilities` — a dataclass describing what each provider supports (JSON mode, tool calls, streaming, etc.). Used by factories and orchestration to select appropriate providers.
  - **Prompt Management** (RFC-017): `prompts/store.py` implements versioned Jinja2 prompt templates organized by `<provider>/<task>/<version>.j2`. `openai`, `gemini`, `anthropic`, `mistral`, `deepseek`, `grok` and `ollama` each have their own summarization templates under `prompts/<provider>/summarization/`; `prompts/shared/` holds the templates several providers use (summarization, KG graph extraction, translation). LLM providers load prompts via `PromptStore.render()` ensuring consistent, version-tracked prompt engineering.
- **providers/ml/whisper_utils.py**: Lazy loading of the third-party `openai-whisper` library, transcription invocation with language-aware model selection (preferring `.en` variants for English), and screenplay formatting helpers that use detected speaker names. Accessed via `MLProvider` (unified provider pattern).
- **providers/ml/summarizer.py** (PRD-005/RFC-012): Episode summarization using local transformer models (BART, PEGASUS, LED) to generate concise summaries from transcripts. Splits a long transcript into chunks, summarizes each chunk (map) and combines the results (reduce). Accessed via `MLProvider` (unified provider pattern). See [ML Provider Reference](ML_PROVIDER_REFERENCE.md) for details.
- **Speaker detection, diarization and naming, the ad-free transcript, the Grounded Insight Layer, and the bridge** (RFC-010, PRD-017) are an installed extension's stages, reached through `stage_hooks` ([ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)); this repository's pipeline runs without them.
- **kg/** (RFC-055): Knowledge Graph extraction — structured topic graphs from transcripts and summaries. Key modules: `pipeline.py` (orchestration), `schema.py` (validation), `llm_extract.py` (LLM-based extraction), `cli_handlers.py` (CLI subcommands), `io.py` (serialization), `corpus.py` (cross-episode operations), `contracts.py` (KG contract enforcement), `quality_metrics.py` (quality scoring).
- **utils.progress**: Minimal global progress publishing API so callers can swap in alternative UIs.
- **models/** (package): Simple dataclasses (`RssFeed`, `Episode`, `TranscriptionJob` in `entities.py`) shared across modules.
- **workflow.metadata_generation** (PRD-004/RFC-011): Per-episode metadata document generation, capturing feed-level and episode-level information, detected speaker names, transcript sources, processing metadata, and optional summaries in structured JSON/YAML format. Opt-in feature for backwards compatibility.

## Module dependencies diagram

```mermaid
graph TB
    subgraph "Public API"
        CLI[cli.py]
        Config[config.py]
        Service[service.py]
        Workflow[workflow/orchestration.py]
    end

    subgraph "Core Processing"
        RSSParser[rss/parser.py]
        EpisodeProc[workflow/episode_processor.py]
        Downloader[rss/downloader.py]
        AudioPreproc[preprocessing/]
    end

    subgraph "Support Modules"
        Filesystem[utils/filesystem.py]
        Models[models/]
        Progress[utils/progress.py]
        Schemas[schemas/summary_schema.py]
    end

    subgraph "Prompt Management"
        PromptStore[prompts/store.py]
        PromptTemplates[prompts/provider/task/v1.j2]
    end

    subgraph "Provider System"
        TranscriptionFactory[transcription/factory.py]
        SpeakerFactory[speaker detector factory]
        SummaryFactory[summarization/factory.py]
        Capabilities[providers/capabilities.py]
    end

    subgraph "Local ML Provider"
        MLProvider[providers/ml/ml_provider.py]
        Whisper[providers/ml/whisper_utils.py]
        Summarizer[providers/ml/summarizer.py]
        NER[providers/ml/ner_extraction.py]
    end

    subgraph "LLM Providers"
        OpenAIProvider[providers/openai/]
        GeminiProvider[providers/gemini/]
        AnthropicProvider[providers/anthropic/]
        MistralProvider[providers/mistral/]
        DeepSeekProvider[providers/deepseek/]
        GrokProvider[providers/grok/]
        OllamaProvider[providers/ollama/]
    end

    subgraph "Knowledge Extraction"
        GI[GI pipeline]
        GISchema[GI schema]
        GIGrounding[GI grounding]
        KG[kg/pipeline.py]
        KGSchema[kg/schema.py]
        KGExtract[kg/llm_extract.py]
    end

    subgraph "Optional Features"
        Metadata[workflow/metadata_generation.py]
        Evaluation[evaluation/]
        Cleaning[cleaning/]
    end

    CLI --> Config
    CLI --> Workflow
    Service --> Config
    Service --> Workflow
    Workflow --> RSSParser
    Workflow --> EpisodeProc
    Workflow --> Downloader
    Workflow --> TranscriptionFactory
    Workflow --> SpeakerFactory
    Workflow --> SummaryFactory
    Workflow --> AudioPreproc
    TranscriptionFactory --> MLProvider
    TranscriptionFactory --> OpenAIProvider
    TranscriptionFactory --> GeminiProvider
    SpeakerFactory --> MLProvider
    SpeakerFactory --> OpenAIProvider
    SpeakerFactory --> GeminiProvider
    SpeakerFactory --> AnthropicProvider
    SpeakerFactory --> MistralProvider
    SpeakerFactory --> DeepSeekProvider
    SpeakerFactory --> GrokProvider
    SpeakerFactory --> OllamaProvider
    SummaryFactory --> MLProvider
    SummaryFactory --> OpenAIProvider
    SummaryFactory --> GeminiProvider
    SummaryFactory --> AnthropicProvider
    SummaryFactory --> MistralProvider
    SummaryFactory --> DeepSeekProvider
    SummaryFactory --> GrokProvider
    SummaryFactory --> OllamaProvider
    MLProvider --> Whisper
    MLProvider --> Summarizer
    MLProvider --> NER
    OpenAIProvider --> PromptStore
    GeminiProvider --> PromptStore
    AnthropicProvider --> PromptStore
    MistralProvider --> PromptStore
    DeepSeekProvider --> PromptStore
    GrokProvider --> PromptStore
    OllamaProvider --> PromptStore
    PromptStore --> PromptTemplates
    Workflow --> Metadata
    Workflow --> GI
    Workflow --> KG
    Workflow --> Filesystem
    GI --> GISchema
    GI --> GIGrounding
    GI --> SummaryFactory
    KG --> KGSchema
    KG --> KGExtract
    KGExtract --> SummaryFactory
    EpisodeProc --> Downloader
    EpisodeProc --> Filesystem
    RSSParser --> Models
    Summarizer --> Models
    TranscriptionFactory --> Capabilities
    SpeakerFactory --> Capabilities
    SummaryFactory --> Capabilities
```

**Generated diagrams:**

- [Module dependency graph (pydeps)](../architecture/diagrams/dependency-graph.svg) — Regenerate with `make visualize` (requires Graphviz).
- [Workflow call graph (pyan3)](../architecture/diagrams/workflow-call-graph.svg) — Function-level calls from `workflow/orchestration.py`. Regenerate with `make call-graph`.
- [Orchestration flowchart](../architecture/diagrams/orchestration-flow.svg), [Service API flowchart](../architecture/diagrams/service-flow.svg) — Regenerate with `make flowcharts` (code2flow).

## Pipeline and workflow behavior

- **Typed, immutable configuration**: `Config` is a frozen Pydantic model, ensuring every module receives canonicalized values (e.g., normalized URLs, integer coercions, validated Whisper models). This centralizes validation and guards downstream logic.
- **Resilient HTTP interactions**: A per-thread `requests.Session` with exponential backoff retry (`LoggingRetry`) handles transient network issues while logging retries for observability. Retry counts and backoff factors are configurable via `Config` fields (`http_retry_total`, `http_backoff_factor`, `rss_retry_total`, `rss_backoff_factor`) with resilient defaults (8 retries / 1.0 s backoff for media; 10 retries / 2.0 s backoff for RSS). An additional application-level episode retry (`episode_retry_max`, default 1) re-runs the full episode download on transient network errors after urllib3 retries are exhausted. Optional per-host pacing, circuit breaker, and RSS conditional GET (the "fair HTTP" fields) are in the same section, with [recommended presets](../api/CONFIGURATION.md#recommended-presets-download-resilience). See [CONFIGURATION.md -- Download Resilience](../api/CONFIGURATION.md#download-resilience) (canonical). Model loading operations use `retry_with_exponential_backoff` for transient errors (network failures, timeouts).
- **Concurrent transcript pulls**: Transcript downloads are parallelized via `ThreadPoolExecutor`, guarded with locks when mutating shared counters/job queues. **Whisper remains sequential** to avoid GPU/CPU thrashing and to keep the UX predictable.
- **One recorder for transcript writes**: Every stage that writes or replaces a transcript file (`<base>.txt`, `.cleaned.txt`, `.adfree.txt`, a `<base>.<lang>.txt`, `.segments.json`, `.admap.json`) goes through `workflow/transcript_writes.py`, which records the path. The corpus sync replaces a stored transcript only from a file the run wrote, and a unit test fails on any other write of a transcript path under `src/podcast_scraper`.
- **Deterministic filesystem layout**: Output folders follow `output/rss_<host>_<hash>` conventions. Optional `run_id` and Whisper suffixes create run-scoped subdirectories while `sanitize_filename` protects against filesystem hazards.
- **Dry-run and resumability**: `--dry-run` walks the entire plan without touching disk, while `--skip-existing` short-circuits work per episode, making repeated runs idempotent.
- **Pluggable progress/UI**: A narrow `ProgressFactory` abstraction lets embedding applications replace the default `rich` progress without touching business logic.
- **Optional Whisper dependency**: Whisper is imported lazily and guarded so environments without GPU support or `openai-whisper` can still run transcript-only workloads.
- **Optional summarization dependency** (PRD-005/RFC-012): Summarization requires `torch` and `transformers` dependencies and is imported lazily. When dependencies are unavailable, summarization is gracefully skipped. Models are automatically selected based on available hardware ([MPS](GLOSSARY.md#mps) for Apple Silicon, CUDA for NVIDIA GPUs, CPU fallback). See [ML Provider Reference](ML_PROVIDER_REFERENCE.md) for details.
- **Language-aware processing** (RFC-010): A single `language` configuration drives both Whisper model selection (preferring English-only `.en` variants) and NER model selection (e.g., `en_core_web_sm`), ensuring consistent language handling across the pipeline.
- **Automatic speaker detection (extension)** (RFC-010): Named Entity Recognition extracts speaker names from episode metadata transparently. Manual speaker names (`--speaker-names`) are **only** used as fallback when automatic detection fails, not as override. spaCy is a required dependency for speaker detection.
- **Host/guest distinction (extension)**: Host detection prioritizes RSS author tags (channel-level only) as the most reliable source, falling back to NER extraction from feed metadata when author tags are unavailable. Guests are always detected from episode-specific metadata using NER, ensuring accurate speaker labeling in Whisper screenplay output.
- **When the feed author is an organization**: If the RSS channel author is an organization name (for example a broadcaster's name), the pipeline correctly does not treat it as a host. In that case, host detection uses, in order: NER on feed title/description, episode-level authors (e.g. `itunes:author` per episode), and if set, the `known_hosts` config option. For network podcasts, set `known_hosts` in config to supply host names explicitly when auto-detection finds none.
- **Provider-based architecture** (RFC-013): All capabilities (transcription, speaker detection, summarization) use a protocol-based provider system. Providers are created via factory functions based on configuration, allowing pluggable implementations. Providers implement consistent interfaces (`initialize()`, protocol methods, `cleanup()`). See [Provider Implementation Guide](PROVIDER_IMPLEMENTATION_GUIDE.md) for complete implementation details.
- **Local-first summarization** (PRD-005/RFC-012): Summarization defaults to local transformer models for privacy and cost-effectiveness. API-based providers (OpenAI) are supported via the provider system. Long transcripts are handled via chunking strategies, and memory optimization is applied for GPU backends (CUDA/MPS). Models are automatically cached and reused across runs, with cache management utilities available via CLI and programmatic APIs. Model loading prefers safetensors format for security and performance. Pinned model revisions ensure reproducibility.
- **Reproducibility**: Deterministic runs via seed control (`torch`, `numpy`, `transformers`). Run manifests capture complete system state. Per-episode stage timings enable performance analysis. Run summaries combine manifest and metrics for complete run records.
- **Operational hardening**: Three-layer retry with configurable parameters and resilient defaults (see [CONFIGURATION.md -- Download Resilience](../api/CONFIGURATION.md#download-resilience)). Timeout enforcement for transcription and summarization. Failure handling flags (`--fail-fast`, `--max-failures`) for pipeline control. Structured JSON logging for log aggregation. Path validation and model allowlist validation for security. End-of-run `failure_summary` in `run.json` aggregates failed episodes by error type for triage.

## Run tracking files

The pipeline writes several tracking files in each run directory (`output_dir/run_<suffix>/`):

| File | Purpose |
| ---- | ------- |
| `run.json` | Top-level run summary combining run manifest and pipeline metrics. Includes `index_file` and `run_manifest_file` so consumers can locate the episode index and run manifest. When episodes fail, includes a `failure_summary` section with `total_failed`, `by_error_type` (counts), and `failed_episode_ids`. |
| `index.json` | Episode index listing every episode in the run with `status` (`ok` / `failed` / `skipped`), paths (transcript, metadata), and on failure: `error_type`, `error_message`, `error_stage`. Use for scripting or debugging partial runs. |
| `run_manifest.json` | System state at pipeline start: git SHA, config hash, Python version, OS, GPU info, model versions, seed (reproducibility). |
| `metrics.json` | Pipeline metrics: episode statuses, stage timings, performance data. |

Run summaries and metrics use `schema_version: "1.0.0"`. `index.json` uses `1.0.0` by default; runs with `append` write `schema_version: "1.1.0"` and may include optional `pipeline_append: true`. Older `1.0.0` index files remain valid; append resume prefers on-disk metadata + `episode_id` over index rows alone (index may be stale after a crash). For exit codes and partial failures, see [Troubleshooting - Exit codes and partial failures](TROUBLESHOOTING.md#exit-codes-and-partial-failures).

With `feeds:` or `rss_urls:` (or `--feeds-spec`) and `append: true`, each feed still has its own `feeds/<stable_feed_id>/run_append_*/` tree. Run the same command twice (fixtures or real RSS) to confirm the second pass skips complete episodes without creating duplicate `run_*` directories. Example: `--feeds-spec path/to/your-two-feed.yaml` with `append: true` set in the config file.

---

## Multi-feed outcomes and exit codes

A multi-feed run (two or more feeds) isolates each feed: when one feed's `run_pipeline` raises, the
other feeds still run. After the batch the run writes the corpus manifest and
`corpus_run_summary.json` (`overall_ok` is true only when every feed succeeded) and, with
`vector_search`, builds the corpus search index; if that build fails, the summary is rewritten with
`overall_ok: false` and `corpus_index: "failed"`. Within a feed, an episode failure is logged and
counted and the loop continues unless `--fail-fast` or `--max-failures` stops it.

Each failed feed is classified (`classify_multi_feed_feed_exception` in
`workflow/corpus_operations.py`) and the kind is recorded as `failure_kind` in the manifest row:

| Kind | Raised by | Example |
| ---- | --------- | ------- |
| `soft` | Expected operational trouble where other feeds can still succeed | The RSS feed cannot be fetched or parsed; a `UnicodeDecodeError` from a subprocess; a provider's audio payload-size limit |
| `hard` | Everything else | A bug, an unexpected error, invalid state |

The exit code follows from the kinds and from `multi_feed_strict` (`--multi-feed-strict` on the
CLI; default off):

| Outcome | Default (`multi_feed_strict: false`) | Strict (`multi_feed_strict: true`) |
| ------- | ------------------------------------ | ---------------------------------- |
| Every feed succeeded | exit `0` | exit `0` |
| Only soft failures | exit `0`; `ServiceResult.soft_failures` lists them and a warning is logged | exit `1` |
| Any hard failure | exit `1` | exit `1` |
| Every feed succeeded but the corpus index build failed | exit `1` | exit `1` |

A failed batch-end refresh also exits `1`. So does a failed corpus index build, in either mode: it
runs in a subprocess so a native crash cannot take the run down, and the rest of the batch
finalize (manifest, summary, hooks) still runs, but the run then logs an ERROR naming the step
and exits `1`. A single-feed run with `vector_search` fails the same way: the CLI exits `1` and
`service.run()` returns `success=False` with `corpus index failed`. The corpus stays rebuildable
with `python -m podcast_scraper.search.reindex <corpus_dir>`. The final log line for a failing batch names each failed
feed, its kind and the start of its error. For per-episode failures, which do not change the exit
code of a single-feed run, see
[Troubleshooting - Exit codes and partial failures](TROUBLESHOOTING.md#exit-codes-and-partial-failures).
