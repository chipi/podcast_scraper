# CLI Interface

The command-line interface provides an interactive way to use `podcast_scraper`.

## Overview

The CLI is designed for:

- Interactive command-line use
- Quick one-off transcript downloads
- Testing and experimentation
- Integration with shell scripts

For non-interactive use (daemons, services), see the [Service API](SERVICE.md) instead.

<a id="quick-start"></a>

## Quick Start

```bash
# Basic usage
python -m podcast_scraper.cli https://example.com/feed.xml

# With options
python -m podcast_scraper.cli https://example.com/feed.xml \
  --max-episodes 50 \
  --transcribe-missing \
  --workers 8

# With config file
python -m podcast_scraper.cli --config config.yaml
```

<a id="typical-run-profile-operator-config--feed-list"></a>

### Typical run: profile + config file + feed list

After install, the usual pattern is preset defaults (`--profile`), your config file
(`--config`), and where feeds live (`--feeds-spec`, `--rss-file`, or a URL on argv). You do
not need to merge profile YAML into the config file by hand.

```bash
python -m podcast_scraper.cli \
  --profile cloud_balanced \
  --config path/to/config.yaml \
  --feeds-spec config/examples/feeds.spec.example.yaml
```

`path/to/config.yaml` is your own config file (start from `config/examples/config.example.yaml`).

| Flag | Role |
| --- | --- |
| `--profile NAME` | A preset under `config/profiles/<NAME>.yaml`, merged first as defaults. `airgapped_thin` uses local models only; `local` uses Whisper and Ollama; `cloud_balanced` needs `DEEPGRAM_API_KEY` and a LiteLLM gateway at `LITELLM_API_BASE`. |
| `--config PATH` | Your config file (`output_dir`, `max_episodes`, `workers`, switches). Its keys override the profile. |
| Feeds, one of | `--feeds-spec PATH`: a file whose root holds a `feeds` array (URL strings or `{ url: … }` objects), the same shape as a corpus's `feeds.spec.yaml`. `--rss-file PATH`: one RSS URL per line. A URL argument, or repeatable `--rss URL`. |

The CLI refuses `--feeds-spec` together with `--rss-file` or with URL arguments.

Merge order for `Config`: the registry preset and packaged `config/profiles/<profile>.yaml` first
(the profile file wins over the preset), then the config file and CLI flags override. The `--profile` flag is injected into the payload even when
`--config` points at a file that omits `profile:` (same effect as `profile: <name>` in YAML).

The [installation guide](../guides/INSTALLATION_GUIDE.md#typical-run-profile-operator-config--feed-list) walks through it step by step. See [Configuration — Multi-feed compose](CONFIGURATION.md#multi-feed-compose).

## API Reference

::: podcast_scraper.cli
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - main
        - version_option
      show_source: false

<a id="common-options"></a>

## Common Options

### Basic Options

- `RSS_URL` - RSS feed URL (omit when the feed list is supplied another way: `--feeds-spec`,
  `--rss-file`, `--rss`, or `rss` / `feeds` / `rss_urls` inside the `--config` YAML)
- `--output-dir PATH` - Output directory
- `--max-episodes N` - Maximum episodes to process after other episode-selection steps
- `--episode-order {newest,oldest}` - Feed item order before date filter and offset (`newest` = XML document order, default; `oldest` = reversed).
- `--episode-offset N` - Skip this many items after order and optional date filter (non-negative integer, default `0`).
- `--since YYYY-MM-DD` - Keep items whose `pubDate` maps to a calendar date on or after this day (inclusive).
- `--until YYYY-MM-DD` - Keep items whose `pubDate` maps to a calendar date on or before this day (inclusive).
- `--workers N` - Number of concurrent download workers
- `--episode-selection {position,unprocessed}` - How `--max-episodes` counts. `position` (default) applies the limit to feed positions, so episodes already on disk use it up. `unprocessed` first drops already-ingested episodes by GUID, so the limit counts episodes of real work.
- `--prefer-type TYPE` - Preferred transcript types or extensions; repeatable
- `--user-agent STRING` / `--timeout SECONDS` / `--delay-ms MS` - User-Agent header, request timeout in seconds, and a delay in milliseconds between requests

Selection order: `--episode-order` → optional `--since` / `--until` → `--episode-offset` → `--max-episodes`. Items without a parseable `pubDate` are **kept** when date filters are set; the run logs a warning with a count. See [CONFIGURATION.md — Episode selection](CONFIGURATION.md#episode-selection).

<a id="rss-and-multi-feed"></a>

### RSS and multi-feed

- `--rss URL` — Repeatable. Each occurrence adds another feed URL (merged with config `feeds` / `rss_urls` and optional `--rss-file`). Mutually exclusive with `--feeds-spec`. One feed named this way runs exactly like the positional `RSS_URL`.
- `--rss-file PATH` — Text file with one RSS URL per line (comments and blank lines allowed); URLs are merged with other sources. Mutually exclusive with `--feeds-spec`. A file with one URL runs as a single feed, like the positional `RSS_URL`.
- `--feeds-spec PATH` — Structured feeds document (YAML or JSON): root object with a `feeds` array of URL strings or objects with `url` plus optional per-feed overrides (the keys are listed in [Feeds spec entries](CONFIGURATION.md#feeds-spec-entries); [RFC-077](../rfc/RFC-077-viewer-feeds-and-serve-pipeline-jobs.md)). Mutually exclusive with `--rss-file` and with explicit RSS URL arguments (positional or `--rss`). When set, `--output-dir` is required if the spec lists **two or more** feeds. Before it ingests anything, the run copies each entry's `audience` (`public` or `review`) onto the source rows in the pipeline database, when one is configured; a source the run inserts takes its entry's audience (see [Feeds spec entries](CONFIGURATION.md#feeds-spec-entries)).
- **Multi-feed** — When **two or more** distinct feed URLs are in effect, `--output-dir` is **required** (corpus parent). Outputs are written under `<output_dir>/feeds/<stable_feed_id>/` per feed. Single-feed runs do not add the `feeds/` segment.
- `--multi-feed-strict` / `--no-multi-feed-strict` — Multi-feed only. **Default:** lenient (exit **0** if every failed feed is a **soft** failure: RSS fetch/parse `ValueError`, FFmpeg stderr UTF-8 decode, Whisper 413 / payload size). `--multi-feed-strict` turns on **strict** mode for CI: exit **1** on any feed failure even when soft-classified. Hard failures (for example `RuntimeError`, invalid per-feed path) always exit **1**, and so does a failed batch-end refresh or a failed corpus index build, in either mode. Same behavior is on `Config` as `multi_feed_strict` for `service.run()`.

Config file equivalent: YAML `feeds:` or `rss_urls:` list (entries may be URL strings or mappings with `url` plus optional per-feed overrides), or use `--rss-file` / `--feeds-spec` (see [CONFIGURATION.md — RSS and multi-feed](CONFIGURATION.md#rss-and-multi-feed-corpus) and [Multi-feed compose](CONFIGURATION.md#multi-feed-compose)). Typical multi-feed setup: `--feeds-spec` pointing at a feeds document (start from `config/examples/feeds.spec.example.yaml` / `.json`) plus a config file with `output_dir` and either `profile:` *or* the CLI flag `--profile <name>` (equivalent merge — see [Quick Start — Typical run](#typical-run-profile-operator-config--feed-list)). You may still pass any URL-per-line list with `--rss-file`. For append / resume, set `append: true` in your config file (or pass `--append`) per [CONFIGURATION.md — Append / resume](CONFIGURATION.md#append-resume).

### Provider Selection (v2.4.0+)

- `--transcription-provider PROVIDER` - Provider for transcription (`whisper`, `openai`, `gemini`, `mistral`, `deepgram`, `groq`, `tailnet_dgx_whisper`; config YAML also accepts `moss`). `dgx` in a name means a [self-hosted GPU server](../guides/GLOSSARY.md#self-hosted-gpu-server-dgx) you run, and `tailnet` means you reach it over a [tailnet](../guides/GLOSSARY.md#tailnet). `moss` is the [Moss](../guides/GLOSSARY.md#moss) provider.
- `--speaker-detector-provider PROVIDER` - Provider for speaker detection (`spacy`, `openai`, `gemini`, `anthropic`, `mistral`, `deepseek`, `grok`, `ollama`; config YAML also accepts `vllm`, `litellm`, `qwen` and `groq`). Speaker detection and naming are a pipeline stage that an installed extension provides; this repository registers no stage for it (`builtin_stage_hooks.py`), so without one no speakers are recorded.
- `--summary-provider PROVIDER` - Provider for summarization (`transformers`, `openai`, `gemini`, `anthropic`, `mistral`, `deepseek`, `grok`, `ollama`; more values, such as `summllama`, `vllm`, `litellm`, `qwen` and `groq`, are accepted in config YAML)
- `--litellm-api-base URL` - [LiteLLM gateway](../guides/GLOSSARY.md#litellm-gateway) base URL; overrides the profile's `litellm_api_base` for this run
- `--dgx-tailnet-host HOST` / `--dgx-whisper-port PORT` - Host and port of the self-hosted Whisper server for `tailnet_dgx_whisper`; override the profile's `dgx_tailnet_host` and `dgx_whisper_port` (default port `8000`)
- `--cost-soft-cap-usd-per-run USD` - Spend ceiling for this whole invocation, across every feed; overrides the profile's `cost_soft_cap_usd_per_run`

The fields of the `vllm`, `litellm` and translation providers are config-only; see [CONFIGURATION.md](CONFIGURATION.md#vllm-and-litellm-gateway-providers).

### Transcription Options

- `--transcribe-missing` - Use Whisper for episodes without transcripts (now default)
- `--no-transcribe-missing` - Disable automatic transcription
- `--whisper-model MODEL` - Whisper model to use (tiny, base, small, medium, large)
- `--whisper-device DEVICE` - Device for Whisper (cuda/mps/cpu/auto, default: auto-detect)
- `--mps-exclusive` - Serialize GPU work on [MPS](../guides/GLOSSARY.md#mps) to prevent memory contention (default: enabled)
- `--no-mps-exclusive` - Allow concurrent GPU operations on MPS (for systems with sufficient GPU memory)
- `--transcription-device DEVICE` - Device for the transcription stage (`cuda`, `mps`, `cpu`, `auto`); overrides `--whisper-device`, so transcription and summarization can run on different devices
- `--screenplay` - Request screenplay-style transcript layout. It stays on for `whisper`, `tailnet_dgx_whisper`, `openai`, `groq`, `deepgram` and `moss`, and is coerced off at validation (one INFO line) for `gemini` and `mistral`. Set `PODCAST_SCRAPER_SCREENPLAY_STRICT=1` to error instead of coerce. Rules: [CONFIGURATION.md](CONFIGURATION.md#screenplay-diarization-and-transcription-providers).
- `--screenplay-gap SECONDS` - Silence gap that starts a new speaker turn when no diarization is available
- `--diarize` / `--no-diarize` - Enable or disable neural speaker diarization. Default: on for `whisper` and `tailnet_dgx_whisper`; off for `openai`, `groq`, `deepgram` and `moss`, where `--diarize` opts in. For `gemini` and `mistral`, `--diarize` is a validation error unless `PODCAST_SCRAPER_DIARIZE_LAX=1` is set. See [Audio Pipeline Guide](../guides/AUDIO_PIPELINE_GUIDE.md).
- `--hf-token TOKEN` - HuggingFace token for pyannote models (or `HF_TOKEN` env var)
- `--diarization-num-speakers N` - Known speaker count (default: auto-detect)
- `--diarization-min-speakers N` - Minimum speakers for auto-detect (default: 2)
- `--diarization-max-speakers N` - Maximum speakers for auto-detect (default: 20)
- `--diarization-device DEVICE` - Diarization device: auto, cpu, cuda, mps
- `--diarization-model MODEL` - HuggingFace pyannote pipeline id
- `--deepgram-api-key KEY` - Deepgram API key (or `DEEPGRAM_API_KEY` env var)
- `--deepgram-model MODEL` - Deepgram model (default: `nova-3`)
- `--deepgram-api-base URL` - Override Deepgram API base URL for self-hosted/on-prem or E2E testing (or `DEEPGRAM_API_BASE` env var)
- `--num-speakers N` - Number of speakers (default: 2)
- `--speaker-names NAMES` - Comma-separated speaker names
- `--language CODE` - Language for transcription and named-entity recognition (default: `en`)
- `--ner-model MODEL` - spaCy model for named-entity recognition (default: derived from the language)
- `--auto-speakers` / `--no-auto-speakers` - Detect speaker names automatically (default: on)
- `--cache-detected-hosts` / `--no-cache-detected-hosts` - Reuse hosts detected in earlier episodes of the feed (default: on)

The `--diarize` and `--diarization-*` flags (and `--hf-token`) are accepted and validated by this repository, but the diarization stage is provided by an installed extension (this repository registers no built-in stages: `src/podcast_scraper/builtin_stage_hooks.py`). Without one, the pipeline transcribes and does not diarize.

### Audio Preprocessing Options

- `--enable-preprocessing` - Enable audio preprocessing before transcription. The `Config` default (`preprocessing_enabled`) is already `true`; set `preprocessing_enabled: false` in the config file to turn it off.
- `--preprocessing-cache-dir DIR` - Custom cache directory for preprocessed audio (default: `.cache/preprocessing`)
- `--preprocessing-sample-rate RATE` - Target sample rate in Hz before MP3 encode (default: 16000; use rates FFmpeg accepts for `-ar`, e.g. 8000, 16000, 22050, 44100, 48000)
- `--preprocessing-silence-removal` - Drop interior silence (off by default: it shortens the audio the transcriber sees, so transcript timestamps drift from the original audio; see [Configuration — Audio Preprocessing](CONFIGURATION.md#audio-preprocessing-configuration-rfc-040))
- `--preprocessing-silence-threshold THRESHOLD` - Silence detection threshold (default: `-50dB`; used only with `--preprocessing-silence-removal`)
- `--preprocessing-silence-duration DURATION` - Minimum silence duration to remove in seconds (default: `2.0`; used only with `--preprocessing-silence-removal`)
- `--preprocessing-target-loudness LOUDNESS` - Target loudness in LUFS for normalization (default: `-16`)
- `--preprocessing-mp3-bitrate-kbps KBPS` - MP3 encode bitrate, 24-128 (default: automatic)

**Note**: Preprocessing requires `ffmpeg` to be installed. If `ffmpeg` is not available, preprocessing is automatically disabled with a warning.

### Reprocessing an existing corpus

To rebuild a corpus's artifacts (cleaning, KG, enrichment, and, with an installed extension,
diarization and GI) from
existing episodes, use the **profile-driven pipeline** — never a bespoke script. See
the **[Corpus reprocessing runbook](../guides/CORPUS_REPROCESSING.md)** for the full
procedure, modes, and gotchas. The relevant flags:

- `--reprocess-existing-only` — scope to the corpus's on-disk GUIDs (do **not** scrape the live feed).
- `--reprocess-source {whisper_transcription,direct_download}` — force-reprocess only the episodes whose stored `transcript_source` matches (overrides `--skip-existing`).
- `--reprocess-episode-ids PATH` — force-reprocess the episodes named in a file (one episode id or GUID per line; blank lines and `#` comments ignored), even under `--skip-existing`.
- `--pipeline-stage {full,audio_only,download_only,rederive_only,relabel_only,rediarize_only,retranscript_only,translate_only,repunctuate_only}` — the reprocess modes reuse what is on disk and do not re-transcribe the whole episode; the [stage table](CONFIGURATION.md#pipeline-stage-and-transcript-cache) lists what each re-runs, and [Corpus Reprocessing](../guides/CORPUS_REPROCESSING.md) has the procedure. `enrich_only` is a deprecated alias for `rederive_only`.
- `--fresh-translation` — with `--pipeline-stage translate_only`, discard the stored translation memory so every unit is translated again. Use it after the translation model changes. Without it a re-run sends only the missing units.
- `--no-transcript-cache` — ignore the transcript cache and transcribe again even on a cache hit ([how the cache is keyed](CONFIGURATION.md#pipeline-stage-and-transcript-cache)).
- `--no-transcribe-missing` — never transcribe episodes lacking a transcript.

### Transcript cleaning

- `--transcript-cleaning-strategy {pattern,llm,hybrid}` - How transcripts are cleaned before summarization (`pattern` = regex/rules; `llm` = LLM-only; `hybrid` = pattern then conditional LLM when using LLM-oriented cleaners; default `hybrid`). Applies to **LLM summarization providers**. The LLM cleaners are an installed extension's; without one, every strategy cleans with patterns (see [Configuration — Transcript Cleaning](CONFIGURATION.md#transcript-cleaning-configuration)).

See [RFC-042 — Layered transcript cleaning](../rfc/RFC-042-hybrid-summarization-pipeline.md#layered-transcript-cleaning), [CONFIGURATION.md](CONFIGURATION.md#transcript-cleaning-configuration), [CONFIGURATION.md — LLM cleaning length guard](CONFIGURATION.md#llm-cleaning-length-guard), and [Preprocessing Profiles Guide](../guides/PREPROCESSING_PROFILES_GUIDE.md).

### OpenAI Provider Options

- `--openai-api-key KEY` - OpenAI API key (can also use `OPENAI_API_KEY` env var)
- `--openai-api-base URL` - Custom OpenAI API base URL (for E2E testing or custom endpoints)
- `--openai-transcription-model MODEL` - OpenAI model for transcription (default: `whisper-1`)
- `--openai-speaker-model MODEL` - OpenAI model for speaker detection (default: `gpt-4o-mini`)
- `--openai-summary-model MODEL` - OpenAI model for summarization (default: `gpt-4o`)
- `--openai-insight-model MODEL` - OpenAI model for grounded-insight generation (default: same as summary model). The GI stage is provided by an installed extension.
- `--openai-temperature TEMP` - Temperature for OpenAI generation (0.0-2.0, default: 0.3)
- `--openai-max-tokens N` - Maximum tokens for OpenAI responses (default: model-specific)
- `--openai-cleaning-model MODEL` - OpenAI model for transcript cleaning (default: `gpt-4o-mini`, cheaper than summary model)
- `--openai-cleaning-temperature TEMP` - Temperature for OpenAI cleaning (0.0-2.0, default: 0.2, lower = more deterministic)

### Gemini Provider Options

- `--gemini-api-key KEY` - Gemini API key (can also use `GEMINI_API_KEY` env var)
- `--gemini-api-base URL` - Custom Gemini API base URL (for E2E testing or custom endpoints)
- `--gemini-transcription-model MODEL` - Gemini model for transcription (default: `gemini-2.5-flash-lite`)
- `--gemini-speaker-model MODEL` - Gemini model for speaker detection (default: `gemini-2.5-flash-lite`)
- `--gemini-summary-model MODEL` - Gemini model for summarization (default: `gemini-2.5-flash-lite`)
- `--gemini-temperature TEMP` - Temperature for Gemini generation (0.0-2.0, default: 0.3)
- `--gemini-max-tokens N` - Max tokens for Gemini generation (default: model default)
- `--gemini-cleaning-model MODEL` - Gemini model for transcript cleaning (default: `gemini-2.5-flash-lite`)
- `--gemini-cleaning-temperature TEMP` - Temperature for Gemini cleaning (0.0-2.0, default: 0.4, lower = more deterministic)

### Anthropic Provider Options

- `--anthropic-api-key KEY` - Anthropic API key (can also use `ANTHROPIC_API_KEY` env var)
- `--anthropic-api-base URL` - Custom Anthropic API base URL (for E2E testing or custom endpoints)
- `--anthropic-speaker-model MODEL` - Anthropic model for speaker detection (default: `claude-3-5-sonnet-20241022`)
- `--anthropic-summary-model MODEL` - Anthropic model for summarization (default: `claude-3-5-sonnet-20241022`)
- `--anthropic-temperature TEMP` - Temperature for Anthropic generation (0.0-1.0, default: 0.3)
- `--anthropic-max-tokens N` - Max tokens for Anthropic generation (default: model default)
- `--anthropic-cleaning-model MODEL` - Anthropic model for transcript cleaning (default: `claude-haiku-4-5`, cheaper than summary model)
- `--anthropic-cleaning-temperature TEMP` - Temperature for Anthropic cleaning (0.0-1.0, default: 0.4, lower = more deterministic)

### Mistral Provider Options

- `--mistral-api-key KEY` - Mistral API key (can also use `MISTRAL_API_KEY` env var)
- `--mistral-api-base URL` - Custom Mistral API base URL (for E2E testing or custom endpoints)
- `--mistral-transcription-model MODEL` - Mistral model for transcription (default: `voxtral-mini-latest`)
- `--mistral-speaker-model MODEL` - Mistral model for speaker detection (default: `mistral-large-latest`)
- `--mistral-summary-model MODEL` - Mistral model for summarization (default: `mistral-large-latest`)
- `--mistral-temperature TEMP` - Temperature for Mistral generation (0.0-1.0, default: 0.3)
- `--mistral-max-tokens N` - Max tokens for Mistral generation (default: model default)
- `--mistral-cleaning-model MODEL` - Mistral model for transcript cleaning (default: `mistral-small`, cheaper than summary model)
- `--mistral-cleaning-temperature TEMP` - Temperature for Mistral cleaning (0.0-1.0, default: 0.2, lower = more deterministic)

### DeepSeek Provider Options

- `--deepseek-api-key KEY` - DeepSeek API key (can also use `DEEPSEEK_API_KEY` env var)
- `--deepseek-api-base URL` - Custom DeepSeek API base URL (for E2E testing or custom endpoints)
- `--deepseek-speaker-model MODEL` - DeepSeek model for speaker detection (default: `deepseek-chat`)
- `--deepseek-summary-model MODEL` - DeepSeek model for summarization (default: `deepseek-chat`)
- `--deepseek-temperature TEMP` - Temperature for DeepSeek generation (0.0-2.0, default: 0.3)
- `--deepseek-max-tokens N` - Max tokens for DeepSeek generation (default: model default)
- `--deepseek-cleaning-model MODEL` - DeepSeek model for transcript cleaning (default: `deepseek-chat`, cheaper than summary model)
- `--deepseek-cleaning-temperature TEMP` - Temperature for DeepSeek cleaning (0.0-2.0, default: 0.2, lower = more deterministic)

### Grok Provider Options

- `--grok-api-key KEY` - Grok API key (can also use `GROK_API_KEY` env var)
- `--grok-api-base URL` - Custom Grok API base URL (for E2E testing or custom endpoints)
- `--grok-speaker-model MODEL` - Grok model for speaker detection (default: `grok-4.3`)
- `--grok-summary-model MODEL` - Grok model for summarization (default: `grok-4.3`)
- `--grok-temperature TEMP` - Temperature for Grok generation (0.0-2.0, default: 0.3)
- `--grok-max-tokens N` - Max tokens for Grok generation (default: model default)
- `--grok-cleaning-model MODEL` - Grok model for transcript cleaning (default: `grok-4.3`)
- `--grok-cleaning-temperature TEMP` - Temperature for Grok cleaning (0.0-2.0, default: 0.2, lower = more deterministic)

### Ollama Provider Options

- `--ollama-api-base URL` - Custom Ollama API base URL (for E2E testing or custom endpoints, default: `http://localhost:11434/v1`)
- `--ollama-speaker-model MODEL` - Ollama model for speaker detection (default: `llama3.1:8b`)
- `--ollama-summary-model MODEL` - Ollama model for summarization (default: `llama3.1:8b`)
- `--ollama-temperature TEMP` - Temperature for Ollama generation (0.0-2.0, default: 0.3)
- `--ollama-max-tokens N` - Max tokens for Ollama generation (default: model default)
- `--ollama-timeout SECONDS` - Timeout in seconds for Ollama API calls (default: 120, local inference can be slow)
- `--ollama-cleaning-model MODEL` - Ollama model for transcript cleaning (default: `llama3.1:8b`)
- `--ollama-cleaning-temperature TEMP` - Temperature for Ollama cleaning (0.0-2.0, default: 0.2, lower = more deterministic)

### Metadata & Summarization

- `--generate-metadata` / `--no-generate-metadata` - Generate metadata documents (default: on)
- `--metadata-format FORMAT` - Format (json or yaml, default json)
- `--metadata-subdirectory DIR` - Store metadata files in a subdirectory (default: next to the transcripts)
- `--download-podcast-artwork` / `--no-download-podcast-artwork` - With metadata generation, download feed and episode cover art into `.podcast_scraper/corpus-art/` (default: on)
- `--generate-summaries` - Generate episode summaries
- `--summary-model MODEL` - Summary model to use (MAP-phase, `transformers` provider)
- `--summary-reduce-model MODEL` - Summary reduce model to use (REDUCE-phase, `transformers` provider)
- `--summary-mode-id ID` - Summarization mode id from the model registry (for example `ml_prod_authority_v1`); with `--summary-mode-precedence {mode,config}` choosing whether the mode or the config wins
- `--summary-chunk-size TOKENS` - Chunk size for long transcripts (default: the model's maximum length)
- `--summary-device DEVICE` / `--summarization-device DEVICE` - Device for summarization (`cuda`, `mps`, `cpu`, `auto`); `--summarization-device` is the stage-level setting and wins over `--summary-device`
- `--save-cleaned-transcript` / `--no-save-cleaned-transcript` - Persist `.cleaned` transcript alongside source (default: save)
- `--save-adfree-transcript` / `--no-save-adfree-transcript` - Produce the ad-free processing base `*.adfree.txt` + `*.adfree.segments.json` (exact char offsets) + `*.adfree.admap.json`; search/enrichment/viewer prefer it for stable offsets, raw `.txt` stays canonical (default: save). The files are written only when ads were excised, and ad cleaning is a stage an installed extension provides; without one nothing is excised and no `.adfree.*` files appear.

### Knowledge graph, grounded insights and vector search

Defaults and meanings are in [CONFIGURATION.md](CONFIGURATION.md#knowledge-graph-kg). Each of these flags overrides the matching config key.

- `--generate-kg` - Write a `*.kg.json` per episode. Needs metadata generation.
- `--kg-extraction-source {metadata_only,provider}` - `provider` runs an LLM over the cleaned transcript (default); `metadata_only` uses the episode and detected hosts and guests, with no LLM call.
- `--kg-extraction-provider PROVIDER` - Backend for the KG LLM call (`transformers`, `openai`, `gemini`, `grok`, `mistral`, `deepseek`, `anthropic`, `ollama`); default: the summary provider.
- `--kg-extraction-model MODEL` - Model for the KG LLM call (default: the summary model).
- `--kg-max-topics N` / `--kg-max-entities N` - Caps on topic and entity nodes (config defaults `20` and `15`).
- `--no-kg-merge-pipeline-entities` - Do not merge detected hosts and guests into the graph after provider extraction.
- `--generate-gi` - Write a `*.gi.json` per episode; takes effect only when an installed extension provides the GI stage.
- `--gi-max-insights N` - Ceiling on insights per episode (config default `50`).
- `--quote-extraction-provider PROVIDER` / `--entailment-provider PROVIDER` - Backends for grounding quotes and checking entailment (same choices as `--kg-extraction-provider`; config YAML accepts more).
- `--backfill-transcript-segments` - With `--generate-gi`, transcribe again when a Whisper transcript `.txt` exists but its `.segments.json` is missing, so quotes get audio timing.
- `--vector-search` / `--no-vector-search` - Build the corpus vector index after the run finalizes.
- `--vector-index-path DIR` - Directory of the LanceDB index (a relative path resolves under the output directory).
- `--vector-embedding-model MODEL` - Embedding model id or registry alias for corpus vectors.
- `--vector-index-types TYPES` - Comma-separated document types to index: `insight`, `quote`, `summary`, `transcript`, `kg_topic`, `kg_entity` (default: all).

### Caches and media

- `--audio-cache-dir DIR` / `--audio-cache-in-corpus` / `--no-audio-cache` - Where the raw-audio cache lives (default `.cache/audio`, outside the corpus), keep it inside the corpus, or turn it off.
- `--no-persist-episode-media` - Do not copy episode audio into the corpus `media/` directory.
- `--corpus-media-link-mode {copy,hardlink,symlink}` - How persisted audio is placed; `hardlink` and `symlink` fall back to a copy when linking is not possible.
- `--reuse-media` - Reuse media files already downloaded instead of downloading again.
- `--no-transcript-cache` - See [Reprocessing an existing corpus](#reprocessing-an-existing-corpus).

### Cache Management (v2.4.0+)

- `cache --status` - View cache status for all ML models
- `cache --clean [TYPE]` - Clean ML caches (types: `whisper`, `transformers`, `spacy`, `all`)
- `--cache-info` / `--prune-cache` / `--cache-dir DIR` - Main-command flags for the Hugging Face model cache: show it and exit, remove all cached transformer models, or point at another cache directory.

### Control Options

- `--dry-run` - Preview without writing files (includes LLM cost projection when API providers are configured)
- `--skip-existing` / `--no-skip-existing` - Skip episodes already present in the corpus, keyed on stable `episode_id` / GUID (not position, which shifts when the feed grows). Unlike `--append`, does not require pre-validated metadata completeness. `--no-skip-existing` turns off a `skip_existing: true` set in `--config`.
- `--append` - Resume into a **stable** `run_append_*` directory and skip episodes whose on-disk metadata already matches the RSS `episode_id` and required artifacts. Incompatible with `--clean-output`. Both `--append` and `--skip-existing` use GUID-keyed resolution; append additionally validates metadata completeness before download.
- `--clean-output` - Remove output directory before processing
- `--fail-fast` - Stop on first episode failure
- `--max-failures N` - Stop after N episode failures
- `--http-retry-total N` - Max urllib3 retries per media/transcript HTTP request (0-20)
- `--http-backoff-factor F` - Exponential backoff factor for those retries (0.0-10.0)
- `--rss-retry-total N` - Max urllib3 retries per RSS feed fetch (0-20)
- `--rss-backoff-factor F` - Backoff factor for RSS retries (0.0-10.0)
- `--episode-retry-max N` - Application-level retries per episode after urllib3 exhaustion (0-10; `0` disables)
- `--episode-retry-delay-sec SEC` - Initial seconds between episode-level retries (0.0-120.0)
- `--host-request-interval-ms MS` - Minimum milliseconds between requests to the same host (0-600000; `0` = off)
- `--host-max-concurrent N` - Max concurrent downloads per host (0-64; `0` = unlimited)
- `--circuit-breaker` / `--no-circuit-breaker` - Enable or disable HTTP circuit breaker (mutually exclusive)
- `--circuit-breaker-failure-threshold N` - Failures in rolling window before open (1-100)
- `--circuit-breaker-window-seconds SEC` - Rolling window (1-86400)
- `--circuit-breaker-cooldown-seconds SEC` - Cooldown while open (1-86400)
- `--circuit-breaker-scope {feed,host}` - Breaker key: RSS URL vs request host
- `--rss-conditional-get` / `--no-rss-conditional-get` - Enable or disable RSS conditional GET (mutually exclusive)
- `--rss-cache-dir DIR` - Directory for RSS conditional validators/body cache
- `--seed N` - Random seed for reproducible torch, numpy and transformers behaviour
- `--run-id ID` - Run identifier; `auto` uses a timestamp
- `--trigger {nightly,manual,reprocess,backfill,unknown}` - What started this run, recorded on the run events (environment variable `PODCAST_RUN_TRIGGER`)
- `--profile-overrides-feed-pins` - Let this run's `--profile` win over a per-feed `profile` in the feeds spec
- `--single-feed-uses-corpus-layout` / `--no-single-feed-uses-corpus-layout` - Write a single-feed run under `<output-dir>/feeds/<slug>/run_<id>/`, like a multi-feed run (default: off, `<output-dir>/run_<id>/`)

Defaults, semantics, recommended presets, and full config/CLI parity:
[CONFIGURATION.md — Download resilience](CONFIGURATION.md#download-resilience) (**canonical** — do not rely on example YAML under `config/examples/` as a second source of truth).

### Logging Options

- `--json-logs` - Output structured JSON logs for monitoring/alerting
- `--log-level LEVEL` - Logging level, for example `DEBUG` or `INFO`
- `--log-file PATH` - Also write logs to this file
- `--metrics-output PATH` - Where to write the metrics JSON (default: `<effective output dir>/metrics.json`; an empty string disables the export)

### Live pipeline monitor (RFC-065)

- `--monitor` — After the output directory is known, spawn a child process that reads `<output_dir>/.pipeline_status.json`, samples RSS and CPU% for the main pipeline PID (psutil), and renders a `rich.Live` panel on stderr (or appends plain lines to `.monitor.log` when stderr is not a TTY) until the pipeline exits. Core deps only. With `pip install -e ".[monitor]"`: press `f` in the parent TTY to write `debug/flamegraph_*.svg` (py-spy).
- `--memray` / `--memray-output PATH` — Re-exec the CLI under memray for heap captures (optional `.[monitor]`; see [Live Pipeline Monitor](../guides/LIVE_PIPELINE_MONITOR.md)).

**Guide:** [Live Pipeline Monitor](../guides/LIVE_PIPELINE_MONITOR.md) · **RFC:** [RFC-065](../rfc/RFC-065-live-pipeline-monitor.md)

## Cost Projection in Dry-Run Mode

When using `--dry-run` with OpenAI providers configured, the pipeline displays a cost projection before execution. This helps you estimate API costs before running expensive operations.

The cost projection includes:

- **Transcription costs** - Based on estimated audio duration (from RSS feed metadata or 30-minute fallback)
- **Speaker detection costs** - Based on estimated token usage (transcript length + prompt overhead)
- **Summarization costs** - Based on estimated token usage (transcript length + prompt overhead)

**Example output:**

```text
Dry run complete. transcripts_planned=5
  - Direct downloads planned: 3
  - Whisper transcriptions planned: 2
  - Output directory: /path/to/output

Cost Projection (Dry Run):
==============================
Transcription (whisper-1):
  - Episodes: 5
  - Estimated audio: 150.0 minutes
  - Estimated cost: $0.9000

Speaker Detection (gpt-4o-mini):
  - Episodes: 5
  - Estimated tokens: ~29,750 input + ~250 output
  - Estimated cost: $0.0045

Summarization (gpt-4o):
  - Episodes: 5
  - Estimated tokens: ~29,950 input + ~750 output
  - Estimated cost: $0.1625

Total Estimated Cost: $1.0670

Note: Estimates are approximate and based on average episode duration. Actual costs may vary based on actual audio length and transcript complexity.
```

**Note:** Cost projection appears when billable LLM providers are configured (OpenAI, Gemini, Mistral, etc.). Estimates use episode durations from RSS feed metadata when available, or a conservative 30-minute average per episode as a fallback.

The rates come from the pricing YAML (`pricing_assumptions_file` / `PRICING_ASSUMPTIONS_FILE`, default `config/pricing_assumptions.yaml`); see [LLM cost estimate assumptions](CONFIGURATION.md#llm-cost-estimate-assumptions-optional-yaml) in the configuration guide.

## Configuration Files

The CLI supports JSON and YAML configuration files:

```bash
python -m podcast_scraper.cli --config config.json
```

- `--config PATH` — Config file (YAML or JSON): corpus paths, episode limits, provider flags, etc. Keys
  in this file override packaged profile defaults when `--profile` or `profile:` is in
  effect; see the opening section of [CONFIGURATION.md](CONFIGURATION.md) (YAML preset
  (`profile:`)).
- `--profile NAME` — Shorthand for “use `config/profiles/<NAME>.yaml` as the default bundle.”
  May be combined with `--config`: the profile merges first, then the config file and
  explicit CLI flags win. Equivalent to putting `profile: <NAME>` in the config file except
  you keep the preset name on the command line.

Feed URLs can live in the config file (`rss`, `feeds`, `rss_urls`) or outside it via
`--feeds-spec` / `--rss-file` / argv (see [RSS and multi-feed](#rss-and-multi-feed)).

## Diagnostic Commands

**Subcommands:** The first argument can be `doctor`, `cache`, or `pricing-assumptions` (e.g. `python -m podcast_scraper.cli doctor`); the other subcommands are listed in [Additional subcommands](#additional-subcommands-catalog-only). Startup checks (Python 3.12+, ffmpeg) run only for the main pipeline; they are skipped for these subcommands so you can run doctor even when ffmpeg is missing.

**Extension subcommands:** A word that no built-in subcommand claims is looked up among the subcommands of installed extensions ([ADR-168](../adr/ADR-168-installed-extensions.md)). Without a provider, for example `gi`, `mcp` or `identity-ledger`, the CLI exits 2 with `no command named '<word>'; an installed extension may provide it`.

### `pricing-assumptions` Command

Reports whether the pricing YAML resolves, prints `schema_version` and **metadata** (`last_reviewed`, `pricing_effective_date`, `stale_review_after_days`, `source_urls`). Use this after editing rates or on a schedule to see if assumptions need a human refresh.

```bash
python -m podcast_scraper.cli pricing-assumptions
python -m podcast_scraper.cli pricing-assumptions --file config/pricing_assumptions.yaml
make check-pricing-assumptions
```

#### Staleness in the report

The command loads `metadata` from the YAML and evaluates **staleness** only when both of the following are set and valid:

- `last_reviewed` — ISO date (`YYYY-MM-DD`)
- `stale_review_after_days` — positive integer

**Rule:** let `age_days` be the number of whole calendar days from `last_reviewed` to **today** (local date of the machine running the CLI). If `age_days > stale_review_after_days`, the file is **stale**. The command then appends a **Staleness:** section with a short explanation (verify vendor sites and update the YAML).

If either field is missing, unparsable, or `stale_review_after_days` is zero or negative, **no staleness line is printed** (the tool does not guess).

#### `--strict` exit code

With `--strict`, the command still prints the full report, but exits with code **1** when the stale condition above is true. Exit code **0** means either not stale, or staleness could not be computed (same cases as “no staleness line”). Use this in CI or release scripts so an expired review date fails the step until someone bumps `last_reviewed` after verifying prices.

```bash
python -m podcast_scraper.cli pricing-assumptions --strict
make check-pricing-assumptions ARGS='--strict'
```

Full field semantics and lookup behavior: [Configuration: LLM cost estimate assumptions](CONFIGURATION.md#llm-cost-estimate-assumptions-optional-yaml).

### `doctor` Command

The `doctor` command validates your environment and dependencies:

```bash
python -m podcast_scraper.cli doctor
```

**Checks performed:**

- Python version (must be 3.12+)
- `ffmpeg` availability (required for Whisper transcription)
- Write permissions
- Model cache directory is writable
- ML dependencies (PyTorch, Transformers, Whisper, spaCy) import and report their versions
- `--check-models` (optional, slow): load the default Whisper and summarizer models once
- `--check-network` (optional): network connectivity

**Example output** (abridged; the real output uses check-mark glyphs instead of `[ok]`):

```text
============================================================
podcast_scraper Doctor - Diagnostic Checks
============================================================

[ok] Checking Python version...
  [ok] Python 3.12.16

[ok] Checking ffmpeg...
  [ok] ffmpeg found: /usr/bin/ffmpeg

[ok] Checking write permissions...
  [ok] Write permissions OK

[ok] Checking model cache directory...
  [ok] Model cache directory writable: ~/.cache/whisper

[ok] Checking ML dependencies...
  [ok] PyTorch: 2.15.0+cu132
  [ok] Transformers: 5.13.1
  [ok] Whisper: 20250625
  [ok] spaCy: 3.8.18

============================================================
[ok] All checks passed!
```

**Exit codes:**

- `0` - All checks passed
- `1` - Some checks failed

## Output layout

A run writes under `--output-dir` (default `./output/`):

- `transcripts/`: transcript files. A feed's `.vtt` or `.srt` is normalised to `.txt` plus
  `*.segments.json` with cue timings. With `save_adfree_transcript` on (the default), the
  pipeline also writes the ad-free processing base (`*.adfree.txt`, `*.adfree.segments.json`,
  `*.adfree.admap.json`); the raw `.txt` stays the untouched source.
- `metadata/`: JSON or YAML metadata per episode, plus `<episode>.kg.json` when `generate_kg` is
  on.
- `search/`: the LanceDB index under `search/lance_index/`, when `vector_search` is on.
- `run.json`, `index.json`, `metrics.json`: run tracking.

A multi-feed corpus adds `feeds/<stable_id>/` per feed, with `corpus_manifest.json` and
`corpus_run_summary.json` at the corpus root
([Multi-feed corpus artifacts](CORPUS_MULTI_FEED_ARTIFACTS.md)).

## Exit Codes

The CLI uses standard exit codes for automation and scripting:

- **0**: Success (pipeline completed successfully, even if some episodes failed)
- **1**: Failure (run-level error: invalid config, missing dependencies, fatal errors)

**Exit Code Policy:**

- Exit code 0 is returned when the pipeline completes, even if individual episodes fail.
- Exit code 1 is returned for run-level failures (invalid configuration, missing dependencies, fatal errors) and, on a multi-feed run, for a failed feed that is not soft-classified, for any failed feed under `--multi-feed-strict`, for a failed batch-end refresh (see [RSS and multi-feed](#rss-and-multi-feed)), and for a failed corpus index build (the rest of the batch finishes first).
- Episode-level failures are tracked in metrics and in `index.json` (per-episode `status`, `error_type`, `error_message`, `error_stage`). They do **not** change the exit code: the run still exits 0 when it finishes. Use `--fail-fast` or `--max-failures` to stop processing earlier; those flags do not make the exit code 1.

**Examples:**

```bash
# Success: pipeline completed, 5 episodes processed, 2 failed
python -m podcast_scraper.cli --rss https://example.com/feed.xml
echo $?  # 0

# Failure: invalid RSS URL
python -m podcast_scraper.cli --rss invalid-url
echo $?  # 1

# Failure: missing ffmpeg
python -m podcast_scraper.cli --rss https://example.com/feed.xml
echo $?  # 1 (dependency check failed)
```

## Examples

### Download Transcripts

```bash
# Download all available transcripts
python -m podcast_scraper.cli https://example.com/feed.xml

# Limit to 10 episodes
python -m podcast_scraper.cli https://example.com/feed.xml --max-episodes 10

# Oldest-first batching (e.g. back-catalog): process 50 oldest items in the feed
python -m podcast_scraper.cli https://example.com/feed.xml \
  --episode-order oldest \
  --max-episodes 50

# Publish-date window (calendar days; timezone-aware pubDate uses UTC date)
python -m podcast_scraper.cli https://example.com/feed.xml \
  --since 2024-01-01 \
  --until 2024-12-31
```

### Advanced Usage

```bash
# Transcribe missing episodes with specific model
python -m podcast_scraper.cli https://example.com/feed.xml \
  --whisper-model small.en

# With screenplay formatting and metadata
python -m podcast_scraper.cli https://example.com/feed.xml \
  --screenplay \
  --num-speakers 2 \
  --speaker-names "Host,Guest" \
  --generate-metadata
```

### Multi-Provider Examples

```bash
# Use OpenAI for everything
python -m podcast_scraper.cli https://example.com/feed.xml \
  --transcription-provider openai \
  --speaker-detector-provider openai \
  --summary-provider openai

# Use Gemini for everything
python -m podcast_scraper.cli https://example.com/feed.xml \
  --transcription-provider gemini \
  --speaker-detector-provider gemini \
  --summary-provider gemini

# Mix and match providers
python -m podcast_scraper.cli https://example.com/feed.xml \
  --transcription-provider whisper \
  --speaker-detector-provider gemini \
  --summary-provider openai
```

## Grounded insights (`gi`) subcommands

The `gi` subcommands are added by an installed extension; with it present, `python -m podcast_scraper.cli gi --help` lists them. With `generate_kg` too, see the [KG shallow v1 record](../guides/KNOWLEDGE_GRAPH_GUIDE.md#recorded-product-decisions-v1-kg).

## Semantic corpus search (`search`, `index`)

Meaning-based retrieval over the indexed KG topics and entities, summary bullets and transcript
chunks (RFC-090; insight and quote rows exist only where an installed extension writes them). See
[Semantic Search Guide](../guides/SEMANTIC_SEARCH_GUIDE.md). Enable indexing with
`vector_search: true` in config or run `index` manually. `search` takes `--type
{insight,quote,summary,transcript,kg_topic,kg_entity}`, `--feed`, `--since`, `--speaker`,
`--grounded-only`, `--top-k`, `--format {json,pretty}`, `--index-path`, `--embedding-model` and
`--no-dedupe-kg-surfaces` (keep separate `kg_entity` and `kg_topic` rows when their embedded text
matches; by default they merge).

`index` takes `--rebuild` (delete the index and rebuild it), `--with-clusters` (re-derive
`search/topic_clusters.json` after the index), `--stats` (print index statistics as JSON and
exit), `--reindex-items FILE` (a file of item natural ids, one per line: forget their index
fingerprints, then run the incremental index, so exactly those items are re-indexed from their
rows with no new embedding; it refuses a name that is no item, and it does not combine with
`--rebuild` or `--stats`), `--index-path` (default `<output-dir>/search`), `--embedding-model`,
`--embedding-provider {sentence_transformers,ollama}` (override `vector_embedding_provider` for
this run), `--embedding-endpoint` (the base URL of a remote embedding provider, such as an Ollama
server) and `--vector-index-types` (comma-separated document types to embed; default all).
`index` has no `--log-level` flag.

```bash
python -m podcast_scraper.cli search "supply chain disruptions" --output-dir ./output
python -m podcast_scraper.cli search "quantum computing" --output-dir ./output --type kg_topic --format json
python -m podcast_scraper.cli index --output-dir ./output
python -m podcast_scraper.cli index --output-dir ./output --rebuild
python -m podcast_scraper.cli index --output-dir ./output --stats
```

## Topic clusters (`topic-clusters`)

The `topic-clusters` subcommand is added by an installed extension; with it present, `python -m podcast_scraper.cli topic-clusters --help` lists its flags, and `make topic-clusters` runs it for a corpus.

## Insight clusters (`insight-clusters`)

The `insight-clusters` subcommand is added by an installed extension; with it present, `python -m podcast_scraper.cli insight-clusters --help` lists its flags.

## Corpus status (`corpus-status`)

Offline summary for a **corpus parent** (multi-feed: directory containing `feeds/`): whether
`corpus_manifest.json` is present, and whether `<corpus_parent>/search` holds a LanceDB
index plus embedding model id from `index_meta.json` (RFC-063 §7).

With a corpus database configured for the pipeline (`PODCAST_DATABASE_PIPELINE_RW_URL`), `sources` lists each source: its title, natural id, feed
URL and `feeds/` directory (from its newest item), its newest run, that run's status, and its
failed episodes with a sample error. They are read from the database tables `ingestion_runs` (one
row per feed run) and `run_item_outcomes` (the outcome of each episode in a run). Without a database, `feeds_subdirs` lists the `feeds/` directories with their
`metadata/` file counts and `index.json` failures, read at `feeds/<feed>/`; today's runs write both
inside each run's directory, so those counts are 0.

```bash
python -m podcast_scraper.cli corpus-status --output-dir ./corpus_parent
python -m podcast_scraper.cli corpus-status --output-dir ./corpus_parent --format json
```

## Parked episodes (`parked-episodes`)

An episode whose transcription fails in `transcription_park_after_failures` multi-feed batches
(default 2; 0 turns parking off) is **parked**: later batches skip it before download until it is
released by hand. A failure counts only in a batch where some other
episode transcribed, so an endpoint outage parks nothing; a successful transcription clears the
count. State is the `parked_items` database rows when the corpus database is configured for the
pipeline (one row per episode, for the whole corpus), and `parked_episodes.json` beside
`corpus_incidents.jsonl` in the corpus parent without one. The file is still written either way.

Each park writes an error log line starting `EPISODE_PARKED`, a GlitchTip event
("Episode parked after N transcription failures: <episode_id>") and an `EpisodeParked` policy
incident; each skip of a parked episode writes a warning line and another `EpisodeParked` incident.

```bash
python -m podcast_scraper.cli parked-episodes --output-dir ./corpus_parent
python -m podcast_scraper.cli parked-episodes --output-dir ./corpus_parent --format json
python -m podcast_scraper.cli parked-episodes --output-dir ./corpus_parent --release <episode_id> [...]
python -m podcast_scraper.cli parked-episodes --output-dir ./corpus_parent --release-all
python -m podcast_scraper.cli parked-episodes --output-dir ./corpus_parent --park <episode_id> --reason "hangs the transcription endpoint"
```

`--release` refuses (exit 1, nothing changed) when any id given is not parked. `--park` parks an
episode by hand at once (its listing shows `ParkedByHand` and the reason); it needs `--reason`.

**PRD-019 quality metrics** over a run directory's `.kg.json` (the GI metrics run with the GI
stage, an installed extension):

```bash
make kg-quality-metrics DIR=./output ARGS='--enforce --json'
make quality-metrics-ci
```

## Knowledge Graph (`kg`) subcommands

Inspect and export **Knowledge Graph** artifacts (`*.kg.json`) after a run with `generate_kg`
enabled. The matching `gi` subcommands for grounded insights come from an installed extension.

```bash
# Validate all kg.json under a directory (strict schema)
python -m podcast_scraper.cli kg validate ./output/metadata --strict

# Inspect one episode (by file or by episode id under output dir)
python -m podcast_scraper.cli kg inspect --episode-path ./output/metadata/1_ep.kg.json
python -m podcast_scraper.cli kg inspect --output-dir ./output --episode-id 'sha256:...'
python -m podcast_scraper.cli kg inspect --output-dir ./mycorpus --episode-id 'sha256:...' --feed-id 'rss_example.com_abc123'

# Export corpus: NDJSON (one artifact per line) or single merged JSON bundle
python -m podcast_scraper.cli kg export --output-dir ./output --format ndjson --out kg.ndjson
python -m podcast_scraper.cli kg export --output-dir ./output --format merged --out kg-bundle.json

# Aggregate entities across episodes; topic pairs that co-occur in the same episode
python -m podcast_scraper.cli kg entities --output-dir ./output --min-episodes 2 --format json
python -m podcast_scraper.cli kg topics --output-dir ./output --min-support 2 --format json
```

Details: [Knowledge Graph Guide](../guides/KNOWLEDGE_GRAPH_GUIDE.md). **Shallow v1 scope** (extraction + ML, no `kg query` IR, Postgres deferral): [Recorded product decisions (v1, KG shallow)](../guides/KNOWLEDGE_GRAPH_GUIDE.md#recorded-product-decisions-v1-kg).

## Additional subcommands (catalog only)

These top-level subcommands wired in `cli.py` weren't in the main
sections above. Run `python -m podcast_scraper.cli <command> --help`
for the full flag list; below is the one-line intent per command.

| Command | Purpose | Notes |
| --- | --- | --- |
| `serve` | Run the Workbench HTTP API (FastAPI, uvicorn). | Requires `[dev]` extra. `--output-dir` (the corpus root) is required. Flags: `--host`, `--port`, `--reload`, `--workers N`, `--no-static`, `--enable-feeds-api`, `--enable-operator-config-api`, `--enable-jobs-api`, `--config-file PATH`. Local: `make serve`. See the [Server Guide](../guides/SERVER_GUIDE.md). |
| `enrich` | Run the RFC-088 enrichment-layer pass over a corpus. | Flags include `--only`, `--skip`, `--corpus-only`, `--force`, `--dry-run` (each staleness decision a run would take, printed per enricher; runs nothing, writes nothing), `--re-enable ID`, `--re-enable-reason "…"`, `--config` (enrichment YAML), `--profile`, `--enrichers`, `--no-enrichers`, `--opt-in`, `--with-ml`, `--with-web`, `--no-identity-ledger`. Exits 4 when the identity ledger refresh or the projections build after the run fails; see [Enrichment Layer API — CLI](ENRICHMENT_LAYER_API.md#cli). |
| `upgrade` | Corpus content migrations, on files or on rows. | Sub-subcommands: `status` (pending migrations), `list` (all migrations and their state), `verify` (post-migration checks; `--only`), `run` (apply; `--to`, `--dry-run`, `--yes`, `--snapshot-dir`, `--no-snapshot`, `--accept-plan-diff`; `--database` applies the first pending migration on rows as `migrator`, with `--search-index`, `--feed-snapshot` and `--reply-snapshot` for the migrations that read them), `rerun` (re-apply an applied migration for named episodes only), `undo` (undo a migration on rows from its receipts, all or nothing), `surfaces` (run a migration on rows' after-commit surfaces again, after an exit 6), `feed-snapshot` and `reply-snapshot` (copy the evidence some migrations read). See [Corpus upgrade framework](../guides/CORPUS_UPGRADE.md). |
| `db` | The database: app state and the corpus (Postgres, [ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md)). | Sub-subcommands: `upgrade` (bring `shared`, `corpus` and a plane's schema to head; `--sql` prints the SQL only), `status` (current vs head revision; exits 2 when behind), `check` (exits 0 when the `corpus` schema is at head; read-only), `import` (import file stores and verify), `import-corpus` (import a file corpus: `--root`, `--dry-run`, `--feeds-spec`, `--unlisted`), `import-assets`, `seed-enrichment-inputs`, `build-projections`, `check-corpus` (`--only`, `--list`). `--plane {player,operator}`. See [Database architecture](../architecture/DATABASE.md). |
| `cache` | Manage ML model caches (Whisper, Transformers, spaCy). | `--status`, `--clean [all\|whisper\|transformers\|spacy]`, `--delete-model NAME`, `--yes` to skip confirm. Distinct from the `--cache-info` / `--prune-cache` main-command flags above. |
| `archive` | Cold-storage audio archive. | Sub-subcommands: `pull` (download archived episode audio to a local directory; an episode is read from the latest run of its guid, and one whose runs cannot be ordered is counted as refused and makes `pull` exit 1), `backfill` (fetch missing audio from publishers into the archive; `--force` overwrites nothing: an episode whose key cold already holds is reported `already_present`, with no write and no provenance row, and one WARNING per run says `--force` does not overwrite and that `archive replace` is the overwrite path), `sweep` (reclaim local audio the archive holds), `replace` (lists the cold objects whose size differs from a local audio file; `--apply` overwrites only those whose local file is the one the episode's latest run names, through a temporary key, a size check and a sha256 check, and appends a receipt of the old size and modtime, the new size and sha256 and the backup key; the old object is kept at a backup key until the new one is verified at the key, and restored from it on any failure to `.podcast_scraper/audio-archive-replacements.jsonl` and a `replace_latest_run_local` row to the provenance file; the latest run is the one whose directory name holds the greatest timestamp, and a guid whose runs cannot be ordered is refused; a local file from an older run is never written to cold; the plan checks cold against the latest run's file instead: when that file is on disk and its size and sha256 equal cold's, the older file is a stale copy (`stale_local`), when they differ the row is refused, and when the latest run's file is not on disk it is reported (cold cannot be checked); only these older-run rows are hashed; `--remove-stale` deletes each `stale_local` file after re-checking, right before the delete, that cold is unchanged, that the latest run's file still matches cold's size and sha256 and that the stale file is the planned size, appends a receipt (path, size and sha256 removed, the latest run's path, cold's sha256, UTC time) to `.podcast_scraper/audio-archive-stale-removals.jsonl`, never removes the latest run's file, and exits 1 if a removal is refused or fails; without `--apply` and `--remove-stale` nothing is written, and the listing says what `--remove-stale` would remove and how many bytes it frees). |
| `corpus-cost` | Cost projection over an already-run corpus root. | Positional: `corpus_path` (parent of `feeds/`). Reads existing artifacts; no LLM calls. `--update-manifest`, `--json`. |
| `refresh-feed-metadata` | Re-fetch feeds' RSS and refresh the derivable feed fields (description, image, category) in existing metadata files; fills missing licence records. | `--corpus-dir` (required), `--feed-id`. Does not re-transcribe or re-enrich. |
| `knowledge` | Reference knowledge: public catalogues loaded as datasets ([guide](../guides/PUBLIC_KNOWLEDGE_SOURCES.md)). | Sub-subcommands: `known` (the datasets this build can read), `list` (those loaded, with release and what is shown), `refresh` (fetch every source that is kept up to date, load what is new, then store which entities are one), `load <name>` (`--file`, `--allow-loss`, `--allow-older`), `held <name>` (what refuses a load), `show <name> yes\|conditional\|no\|to_verify --by <who>` (`--basis`), `undo <name>`, `assess <name>`, `joins` (`--evidence`), `same rebuild\|join\|apart\|withdraw\|decisions` (`--by`, `--reason`), `expect` (`--file`), `describe <module>` (`--count`, `--inventory`), `ontology show\|fill\|load <file>\|remove <module>\|reset <module>` (`--by`; the ontology the database holds), `sources show\|fill\|load <file>\|enable <name>\|disable <name>\|remove <name>\|reset <name>` (`--by`; the list of sources the database holds), `mappings show [<name>]\|fill\|load <file>\|reset <name>` (`--by`; how each source's words are read in the ontology's terms), `reference show [<name>]\|fill\|load <name> <file>\|reset <name>` (`--by`; the lists of countries, outlines and expected answers), `settings show\|set <name> <value>\|reset <name>` (`--by`; values a person may change). `list`, `joins`, `held`, `assess`, `expect`, `describe`, `ontology show`, `sources show`, `mappings show`, `reference show`, `settings show` and `same decisions` only read, as `corpus_ro`; the others write as `pipeline_rw` and hold the corpus lease, shared. Settings: `PODCAST_KNOWLEDGE_SOURCES`, `PODCAST_KNOWLEDGE_SHOW`. |
| `index-two-tier` | Build the two-tier LanceDB search index (RFC-090) from the corpus database rows, writing each served item's `search_chunks` rows in the same walk (needs `PODCAST_DATABASE_PIPELINE_RW_URL`, else `NoCorpusDatabase`; import a file corpus first with `db import-corpus`). Always a full reindex. Exits 2 before writing anything when the corpus has GI rows and no installed package provides the `index_rows_from_rows` stage hook (`MissingInsightRowsHook`): install the GI extension as a package, so its entry point registers the hook. | `--output-dir`, `--lance-path`, `--config` (the pipeline's config file: its `vector_*` model, chunk sizes and upsert batch, which `index_corpus` builds with), `--embedding-model`, `--limit-episodes`, `--allow-download`, `--upsert-batch-size`. |
| `verify-gil-chunk-offsets` | Compare grounded-insight Quote char ranges to indexed transcript chunk metadata per episode (offset-alignment gate before search lift). | `--index-path`, `--min-overlap-rate`, `--strict`, `--max-samples`. Meaningful only for a corpus whose GI artifacts an installed extension wrote. |

`mcp` and the grounded-insight, identity-ledger and clustering subcommands (`gi`, `identity-ledger`, `topic-clusters`, `insight-clusters`) are not in this table: this repository does not provide them (see above).

## See Also

- [Core API](CORE.md) - Programmatic usage
- [Service API](SERVICE.md) - Non-interactive daemon usage
- [Configuration](CONFIGURATION.md) - All configuration options
- [Home](../index.md) - Complete documentation
