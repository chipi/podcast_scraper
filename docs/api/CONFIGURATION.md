# Configuration API

The `Config` class is the central configuration model for podcast_scraper, built on Pydantic for validation and type safety.

## Overview

All runtime options flow through the `Config` model.

**Settings an installed extension declares** ([ADR-182](../adr/ADR-182-extension-owned-configuration.md)) use the same flat keys in YAML, profiles and `Config(...)`, but they are the extension's: it validates and documents them, and code reads them as `cfg.extension("<name>").<key>`. This page documents this repository's fields only. A key that neither this repository nor an installed extension declares is refused at load time.

**Keys for stages this repository does not provide.** This repository registers no built-in pipeline stages (`src/podcast_scraper/builtin_stage_hooks.py`): speakers and diarization, grounded insights (GI), the identity ledger, the advanced KG passes, ad cleaning and audio sync are provided by an installed extension. Some of their keys are still fields of this repository's `Config` (for example `generate_gi`, `gi_require_grounding`, `diarize`, `diarization_*`, `save_adfree_transcript`), so they validate and appear in profiles, but they take effect only when an extension that provides the stage is installed. Without one, `generate_gi: true` writes no `*.gi.json` and `diarize: true` diarizes nothing. The tables below mark these keys.

**Canonical vs examples:** This **CONFIGURATION.md** document (plus [CLI.md](CLI.md) for command-line flag names) is the **authoritative** reference for fields, defaults, validation, environment-variable mapping, and operational patterns such as download resilience. Files under `config/examples/` are **non-canonical** illustrations for local copy-paste; if anything disagrees with this document, **this document wins**.

**YAML preset (`profile:`):** At load time, an optional root key **`profile: <name>`** resolves three layers, highest first (`Config._resolve_profile` in `config.py`): (1) the keys you set explicitly (CLI flags, other keys in the same file, `Config(...)` arguments); (2) the profile file `config/profiles/<name>.yaml`; (3) the registry preset of the same name in `providers/ml/model_registry.py` (research-backed defaults, applied only to fields `Config` has). The profile file is looked up in the current directory's `config/profiles/` first, then in the repository's. Either the file or the preset may be missing; if both are, the name is logged and ignored. When no `profile:` is given, the `PODCAST_SCRAPER_PROFILE` environment variable names the profile. The profiles shipped in the repository are listed in [Pipeline profiles](https://github.com/chipi/podcast_scraper/blob/main/config/profiles/README.md). The viewer **`/api/operator-config`** **`available_profiles`** field lists preset **names** from the **union** of those directories (see [RFC-077](../rfc/RFC-077-viewer-feeds-and-serve-pipeline-jobs.md) and [PRD-030](../prd/PRD-030-viewer-feed-sources-and-pipeline-jobs.md)). Use **`profile:`** plus thin overrides in the config file; keep feed URLs in corpus **`feeds.spec.yaml`** (Feeds API / CLI **`--feeds-spec`**), not in the config file (**PUT** rejects root feed keys).

```python
from podcast_scraper import Config

cfg = Config(
    rss="https://example.com/feed.xml",
    output_dir="./transcripts",
    max_episodes=50,
    transcribe_missing=True,  # Default: True (automatically transcribe missing transcripts)
    whisper_model="base.en",
    workers=8
)
```

## Helper Functions

::: podcast_scraper.config.load_config_file
    options:
      show_root_heading: true

## Environment Variables

Many configuration options can be set via environment variables for flexible deployment. Environment variables can be set:

1. **System environment variables** (highest priority among env vars)
2. **`.env` file** (loaded automatically from project root or current directory, lower priority than system env)

Environment variables are automatically loaded when the `podcast_scraper.config` module is imported using `python-dotenv`.

### Priority Order

**General Rule** (for each configuration field):

1. **Config file field** (highest priority) - if the field is set in the config file and not `null`/empty, it takes precedence
2. **Environment variable** - only used if the config file field is `null`, not set, or empty
3. **Default value** - used if neither config file nor environment variable is set

**Important**: You can define the same field in both the config file and as an environment variable. The config file value will be used if it's set (even if an environment variable is also set). This allows you to:

- Use config files for project-specific defaults (committed to repo)
- Use environment variables for deployment-specific overrides (secrets, per-environment settings)
- Override config file values by removing them from the config file (set to `null` or omit the field)

**Exception**: `LOG_LEVEL` environment variable takes precedence over config file (allows easy runtime log level control without modifying config files).

**Example**:

```yaml
# config.yaml
workers: 8
```

```bash
# .env
WORKERS=4
```

**Result**: `workers = 8` (config file wins)

```yaml
# config.yaml
# workers: (not set or null)
```

```bash
# .env
WORKERS=4
```

**Result**: `workers = 4` (env var used because config file is not set)

### Twelve-factor app alignment (config)

The [Twelve-Factor App](https://12factor.net/) is a useful reference for **how we split config between files and the environment**, especially as you run the pipeline in more places (CI, Docker, schedulers, multiple feeds).

- **Factor III — Config:** [Store config in the environment](https://12factor.net/config). In this repo that means **process environment variables** and (for local dev) an optional **`.env`** file loaded by `python-dotenv`: API keys, `WORKERS`, `TIMEOUT`, `OUTPUT_DIR`, optional **`PODCAST_SCRAPER_*`** download-resilience overrides, and the rest of the variables listed below. **Committed YAML/JSON** is still the right place for **shared, non-secret defaults** and reproducible presets. **Secrets and per-deploy overrides** should live in the environment (or your platform’s secret store, injected as env). The **`LOG_LEVEL`** exception above matches common twelve-factor practice: operators can change verbosity without editing a file.

- **Other factors (at a glance):** Treat the running CLI or `service.run` process as **stateless** where possible (VI); send **logs** to stdout/stderr and let the platform aggregate them (XI); keep **dev/prod config shape** similar so the same keys and env names work everywhere (X). Docker and CI docs build on the same ideas.

### Supported Environment Variables

#### RSS feed cache (optional)

**`PODCAST_SCRAPER_RSS_CACHE_DIR`**

- **Description**: If set to a writable directory, the **scraping stage** reads cached RSS XML from disk when present and writes the feed body after a successful HTTP fetch and parse. Reduces repeated downloads for the same feed URL.
- **Default**: Unset (no feed XML disk cache in that layer).
- **Example**: `export PODCAST_SCRAPER_RSS_CACHE_DIR=/var/tmp/podcast_rss_cache`
- **Note**: Does not cache episode media; use `reuse_media` in config for that.
- **Also used for RSS conditional GET**: When `rss_conditional_get` is enabled and `rss_cache_dir` is not set in config, the same env var supplies the base path for ETag / Last-Modified validators and cached RSS bodies (see [Download Resilience](#download-resilience)). You can point both layers at one directory or set `rss_cache_dir` in YAML to split them.

#### Download resilience environment variables (`PODCAST_SCRAPER_*`, optional)

When a key is **omitted** from the config file and not passed programmatically, these environment variables populate the corresponding `Config` fields (same precedence as `WORKERS` / `TIMEOUT`: config file still wins if the field is set).

| Environment variable | Config field | Notes |
| -------------------- | ------------ | ----- |
| `PODCAST_SCRAPER_HTTP_RETRY_TOTAL` | `http_retry_total` | Integer 0--20 |
| `PODCAST_SCRAPER_HTTP_BACKOFF_FACTOR` | `http_backoff_factor` | Float 0--10 |
| `PODCAST_SCRAPER_RSS_RETRY_TOTAL` | `rss_retry_total` | Integer 0--20 |
| `PODCAST_SCRAPER_RSS_BACKOFF_FACTOR` | `rss_backoff_factor` | Float 0--10 |
| `PODCAST_SCRAPER_EPISODE_RETRY_MAX` | `episode_retry_max` | Integer 0--10 |
| `PODCAST_SCRAPER_EPISODE_RETRY_DELAY_SEC` | `episode_retry_delay_sec` | Float 0--120 |
| `PODCAST_SCRAPER_HOST_REQUEST_INTERVAL_MS` | `host_request_interval_ms` | Integer 0--600000 |
| `PODCAST_SCRAPER_HOST_MAX_CONCURRENT` | `host_max_concurrent` | Integer 0--64 |
| `PODCAST_SCRAPER_CIRCUIT_BREAKER_ENABLED` | `circuit_breaker_enabled` | `1` / `true` / `yes` / `on` or `0` / `false` / `no` / `off` |
| `PODCAST_SCRAPER_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `circuit_breaker_failure_threshold` | Integer 1--100 |
| `PODCAST_SCRAPER_CIRCUIT_BREAKER_WINDOW_SECONDS` | `circuit_breaker_window_seconds` | Integer 1--86400 |
| `PODCAST_SCRAPER_CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `circuit_breaker_cooldown_seconds` | Integer 1--86400 |
| `PODCAST_SCRAPER_CIRCUIT_BREAKER_SCOPE` | `circuit_breaker_scope` | `feed` or `host` (case-insensitive) |
| `PODCAST_SCRAPER_RSS_CONDITIONAL_GET` | `rss_conditional_get` | Boolean strings as above |
| `PODCAST_SCRAPER_RSS_CACHE_DIR` | `rss_cache_dir` | Path string (also see RSS feed cache section above) |

**Process-level override (not a `Config` field):** `PODCAST_SCRAPER_RSS_SKIP_CONDITIONAL` — if set to `1`, `true`, `yes`, or `on`, the pipeline disables RSS conditional GET for that process even when config enables it. Use for one-shot debugging when you suspect a bad **304 Not Modified** or stale validators; remove the variable for normal runs.

**Embedders:** After changing retry settings in-process, call `podcast_scraper.rss.downloader.reset_http_sessions()` so new `requests` sessions pick up adapters (see threading note below).

#### Download Resilience

**Canonical source:** Defaults, semantics, field tables, recommended presets, inline YAML snippets, and CLI parity for RSS/media retries and fair HTTP **are defined only in this subsection** (anchor `#download-resilience`). If any other file or example disagrees, **this document wins**. [CLI.md — Control Options](CLI.md#control-options) lists the matching CLI flags.

The pipeline ships with resilient defaults for downloading thousands of episodes across feeds without manual intervention. Retry parameters and optional **fair HTTP** knobs are configurable via config file fields or CLI flags. For **per-feed** overrides in multi-feed, the same field names may appear on each `feeds[]` entry in a feeds spec (merge order: `profile:` → global `Config` → feed entry — [RFC-077](../rfc/RFC-077-viewer-feeds-and-serve-pipeline-jobs.md)); `config/examples/feeds.spec.example.*` is a **non-canonical** shape illustration only. Defaults are active even if you set nothing.

**Note:** [ADR-028](../adr/ADR-028-unified-retry-policy-with-metrics.md) covers **LLM/API provider** retries and call metrics (`retry_with_metrics`, etc.), not RSS/media **HTTP** retries. Download-layer retries are the `http_*`, `rss_*`, and `episode_*` fields in this section; fair-HTTP fields are optional (`host_*`, `circuit_breaker_*`, `rss_conditional_get`, `rss_cache_dir`). `metrics.json` records `http_retry_events` (deprecated alias: `http_urllib3_retry_events`), episode-level retry counters, and fair-HTTP policy counters (run layout in [PIPELINE_AND_WORKFLOW -- Run tracking](../guides/PIPELINE_AND_WORKFLOW.md#run-tracking-files)).

**HTTP-level retry (urllib3 adapters)**

| Field | Type | Default | Range | Description |
| ----- | ---- | ------- | ----- | ----------- |
| `http_retry_total` | int | `8` | 0--20 | Max urllib3 retries for media/transcript downloads. RSS feeds use `rss_retry_total`. |
| `http_backoff_factor` | float | `1.0` | 0.0--10.0 | Exponential backoff factor. Delay = factor x 2^(attempt-1) (1 s, 2 s, 4 s, 8 s ...). |
| `rss_retry_total` | int | `5` | 0--20 | Max urllib3 retries for RSS feed fetches (caps total wait at ~31 s). |
| `rss_backoff_factor` | float | `1.0` | 0.0--10.0 | Exponential backoff factor for RSS retries. Delay = factor × 2^(attempt-1). |

**Application-level episode retry**

After all urllib3 retries are exhausted for a single HTTP request, the pipeline can retry the entire episode processing flow (download + save) on transient network errors (connection resets, timeouts, HTTP 429/5xx).

| Field | Type | Default | Range | Description |
| ----- | ---- | ------- | ----- | ----------- |
| `episode_retry_max` | int | `1` | 0--10 | Application-level retries per episode. Set to `0` to disable. Only retries on transient network errors. |
| `episode_retry_delay_sec` | float | `10.0` | 0.0--120.0 | Initial delay in seconds between episode-level retries. Uses exponential backoff. |

**Fair HTTP usage (optional)**

These fields default to off or conservative values. They apply at pipeline start via `configure_http_policy` (alongside `configure_downloader`). urllib3 still honors `Retry-After` on retried responses; the app also records `Retry-After` into a per-host wait used before new requests when policy is enabled.

| Field | Type | Default | Range | Description |
| ----- | ---- | ------- | ----- | ----------- |
| `host_request_interval_ms` | int | `0` | 0--600000 | Minimum milliseconds between requests to the same host (`0` = off). |
| `host_max_concurrent` | int | `0` | 0--64 | Max concurrent in-flight downloads per host (`0` = unlimited). |
| `circuit_breaker_enabled` | bool | `false` | — | Enable rolling-window circuit breaker for HTTP. |
| `circuit_breaker_failure_threshold` | int | `5` | 1--100 | Failures in the window before opening the circuit (401, 403, 429, 5xx, connection errors). |
| `circuit_breaker_window_seconds` | int | `60` | 1--86400 | Rolling window for failure counts. |
| `circuit_breaker_cooldown_seconds` | int | `120` | 1--86400 | Cooldown while open before a probe request. |
| `circuit_breaker_scope` | string | `feed` | `feed` or `host` | `feed`: key is the RSS URL; `host`: key is the request host. |
| `rss_conditional_get` | bool | `false` | — | Send `If-None-Match` / `If-Modified-Since` on RSS GET; handle `304` using cached body. |
| `rss_cache_dir` | string | (see below) | — | Directory for validators and cached RSS body. Default: `PODCAST_SCRAPER_RSS_CACHE_DIR` if set, else `~/.cache/podcast_scraper/rss`. |

**`delay_ms` vs per-host pacing:** `delay_ms` adds a sleep **between episodes** in the workflow (coarse, feed-level politeness). `host_request_interval_ms` spaces requests **per host** around each gated HTTP call. They are independent; use both only if you intend layered pacing.

**Troubleshooting (RSS conditional GET):** If the feed looks stale but HTTP keeps returning **304**, clear the conditional cache directory for that feed (hashed filenames under `rss_cache_dir`) or run once with `PODCAST_SCRAPER_RSS_SKIP_CONDITIONAL=1`. If the cache directory is not creatable or not writable, the run continues with **full RSS GETs** (no validators) and logs a warning.

**Failure summary in run.json**

When episodes fail, `run.json` includes a `failure_summary` section aggregating failures by error type, with counts and the list of failed episode IDs. This makes it easy to triage partial failures after large batch runs.

**Threading, sessions, and metrics**

- **`configure_downloader`** and **`configure_http_policy`** run once at the start of each CLI / `run_pipeline` / `service.run` invocation. They update the retry policy and optional per-host throttling / circuit breaker / RSS conditional cache for **new** work on each thread. Sessions that already exist on a worker thread **keep** their previous adapter until that thread builds a fresh session (documented in `configure_downloader` in code). Typical pipeline use configures before workers download, so workers pick up the intended policy.
- **`http_retry_events` in `metrics.json`** (deprecated alias: `http_urllib3_retry_events`) is a **process-wide** counter, reset at the start of each run when the downloader is configured. Do **not** run two **`run_pipeline()`** calls **at the same time** in one process if you need that field to belong to a single logical run; use **separate processes** instead. Episode-level retry counters on the same `Metrics` instance are scoped to one pipeline run but would still be misleading if two pipelines shared one collector (not how `run_pipeline` is used).

**Example (resilient defaults, no config needed)**

```yaml
rss: https://feeds.example.com/podcast.xml
output_dir: ./my_corpus
max_episodes: 500
```

The defaults above give each HTTP request up to 8 retries with exponential backoff, plus one full episode-level retry on transient errors. For most feeds this is sufficient.

**Example (aggressive retry for very flaky networks)**

```yaml
rss: https://feeds.example.com/podcast.xml
output_dir: ./my_corpus
http_retry_total: 12
http_backoff_factor: 2.0
rss_retry_total: 15
rss_backoff_factor: 3.0
episode_retry_max: 3
episode_retry_delay_sec: 30.0
```

**Example (minimal retry for fast CI runs)**

```yaml
rss: https://feeds.example.com/podcast.xml
output_dir: ./my_corpus
http_retry_total: 1
http_backoff_factor: 0.0
rss_retry_total: 1
rss_backoff_factor: 0.0
episode_retry_max: 0
```

##### Recommended presets (download resilience)

Use one of these patterns unless you have a specific reason to tune further:

| Preset | When to use | Where to start |
| ------ | ----------- | -------------- |
| **Shipped defaults** | Normal batch runs; most feeds and home networks | Omit all `http_*`, `rss_*`, `episode_*`, and fair-HTTP fields. No config file changes required. |
| **Polite HTTP** | High `workers`, many episodes from one CDN, or multi-feed corpora where the same host sees RSS + media traffic | Add keys such as `host_request_interval_ms: 200`, `host_max_concurrent: 4`, `rss_conditional_get: true` to your config file (optional: `rss_cache_dir`, circuit breaker fields — see the fair-HTTP table above). |
| **Fast fail** | CI, smoke tests, or debugging where you want errors quickly | Use the **Example (minimal retry for fast CI runs)** YAML block earlier in this section (same knobs via CLI flags if you prefer). |

Full field reference and semantics for retries and fair HTTP are in the tables earlier in this section. Example snippets (including aggressive retry for flaky networks) stay in this document; copy them into your own config file or set the equivalent CLI flags.

##### CLI vs configuration parity (download resilience)

Every download-resilience field can be set in YAML/JSON config. CLI flags override merged config when you pass them (see [CLI.md — Control Options](CLI.md#control-options)). Field-to-flag mapping:

| Config field | CLI flag |
| ------------ | -------- |
| `http_retry_total` | `--http-retry-total` |
| `http_backoff_factor` | `--http-backoff-factor` |
| `rss_retry_total` | `--rss-retry-total` |
| `rss_backoff_factor` | `--rss-backoff-factor` |
| `episode_retry_max` | `--episode-retry-max` |
| `episode_retry_delay_sec` | `--episode-retry-delay-sec` |
| `host_request_interval_ms` | `--host-request-interval-ms` |
| `host_max_concurrent` | `--host-max-concurrent` |
| `circuit_breaker_enabled` | `--circuit-breaker` / `--no-circuit-breaker` |
| `circuit_breaker_failure_threshold` | `--circuit-breaker-failure-threshold` |
| `circuit_breaker_window_seconds` | `--circuit-breaker-window-seconds` |
| `circuit_breaker_cooldown_seconds` | `--circuit-breaker-cooldown-seconds` |
| `circuit_breaker_scope` | `--circuit-breaker-scope` |
| `rss_conditional_get` | `--rss-conditional-get` / `--no-rss-conditional-get` |
| `rss_cache_dir` | `--rss-cache-dir` |

**Booleans from the CLI:** `--circuit-breaker` / `--rss-conditional-get` enable; `--no-circuit-breaker` / `--no-rss-conditional-get` disable. Each pair is mutually exclusive on one command line. You can still force **off** via YAML (`circuit_breaker_enabled: false`, etc.) without passing CLI flags.

**Programmatic**

```python
from podcast_scraper import Config

cfg = Config(
    rss_url="https://feeds.example.com/podcast.xml",
    output_dir="./my_corpus",
    http_retry_total=12,
    episode_retry_max=2,
    episode_retry_delay_sec=15.0,
)
```

#### LLM cost estimate assumptions (optional YAML)

Pipeline **estimated USD spend** (end-of-run LLM summary, per-call estimates, and `--dry-run` projections) is computed from the rates in a **YAML file**. The file is the only source of rates: the providers carry no price constants. Edit the YAML to refresh vendor prices **without reinstalling** the package.

| Mechanism | Description |
| --------- | ----------- |
| **Config field** | `pricing_assumptions_file` (string, default `config/pricing_assumptions.yaml`, `config.py` `pricing_assumptions_file`) — path to the YAML. An empty string disables cost tracking: no rate is found, so every estimate is unknown. |
| **Environment** | `PRICING_ASSUMPTIONS_FILE` — same as the field; follows normal [priority](#priority-order) (config file beats env when set). |
| **Default file** | Repository file `config/pricing_assumptions.yaml`, loaded by default. |
| **Path resolution** | Relative paths are tried against the **current working directory**, then against **ancestor directories** up to the filesystem root, so `config/pricing_assumptions.yaml` usually resolves from the repo root even if the process CWD is a subfolder. |

**YAML shape (summary)**:

- `schema_version` — integer for future migrations.
- `metadata` — human workflow only (see **Staleness** below).
- `providers.<provider>.transcription` — per-model or `default` entries with `cost_per_minute` and/or `cost_per_second` (Gemini-style audio).
- `providers.<provider>.text` — rates for **both** speaker detection and summarization: `input_cost_per_1m_tokens`, `output_cost_per_1m_tokens` (optional: `cache_hit_input_cost_per_1m_tokens` for DeepSeek). Model keys match by **exact id** or **longest substring** (e.g. `gpt-4o-mini` wins over `gpt-4o`).

**Lookup rule**: Each rate is read from the YAML by provider, capability and model. A model with no matching row has no rate: its cost is unknown, and the run logs a one-off warning (`workflow/helpers.py` `_get_provider_pricing`). The repository's profile-pricing coverage check fails a change that points a profile at a model with no row.

##### Staleness: when estimates may be out of date

Staleness is **advisory**: it does **not** change runtime math. It exists so teams remember to re-check vendor pages.

| YAML key | Role |
| -------- | ---- |
| `metadata.last_reviewed` | **ISO date** (`YYYY-MM-DD`) of the last time someone compared this file to vendor pricing pages. |
| `metadata.stale_review_after_days` | Positive integer. If **calendar age** of `last_reviewed` exceeds this many **whole days**, the file is considered stale. |
| `metadata.pricing_effective_date` | Optional note of which price sheet / period the numbers reflect (documentation only). |
| `metadata.source_urls` | Map of provider → official pricing URL (open in browser when refreshing). |

**Stale condition** (all must hold):

1. `metadata` is a mapping.
2. `last_reviewed` parses as a date.
3. `stale_review_after_days` is an integer **greater than zero**.
4. `(today_utc_date - last_reviewed).days > stale_review_after_days`

If `last_reviewed` or `stale_review_after_days` is missing or invalid, **no staleness message** is emitted (not treated as stale).

**Operational workflow**

1. Run [`pricing-assumptions` CLI](CLI.md#pricing-assumptions-command): `python -m podcast_scraper.cli pricing-assumptions` (or `make check-pricing-assumptions`).
2. If the report prints a **Staleness** section, open each URL under `source_urls`, update numeric rates in the YAML, then set **`last_reviewed`** to today and optionally **`pricing_effective_date`**.
3. For automation, pass **`--strict`**: exit code **1** when the stale condition holds (e.g. CI or pre-release). Example: `make check-pricing-assumptions ARGS='--strict'`.

**Related**: [Cost projection / dry-run](CLI.md#cost-projection-in-dry-run-mode) uses the same pricing resolution when the YAML is enabled.

#### OpenAI API Configuration

**`OPENAI_API_KEY`**

- **Description**: OpenAI API key for OpenAI-based providers (transcription, speaker detection, summarization)
- **Required**: Yes, when using OpenAI providers (`transcription_provider=openai`, `speaker_detector_provider=openai`, or `summary_provider=openai`)
- **Example**: `export OPENAI_API_KEY=sk-your-actual-api-key-here`
- **Security**: Never commit `.env` files containing API keys. API keys are never logged or exposed in error messages.

#### OpenAI Model Configuration

OpenAI providers support configurable model selection for dev/test vs production environments.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `openai_api_key` | `--openai-api-key` | `None` (from env var) | OpenAI API key (or set `OPENAI_API_KEY` env var) |
| `openai_transcription_model` | `--openai-transcription-model` | `whisper-1` | OpenAI model for transcription |
| `openai_speaker_model` | `--openai-speaker-model` | `gpt-4o-mini` | OpenAI model for speaker detection |
| `openai_summary_model` | `--openai-summary-model` | `gpt-4o` | OpenAI model for summarization |
| `openai_insight_model` | `--openai-insight-model` | `None` (uses `openai_summary_model`) | OpenAI model for grounded-insight generation (the GI stage is an installed extension's) |
| `openai_temperature` | `--openai-temperature` | `0.3` | Temperature for generation (0.0-2.0) |
| `openai_max_tokens` | `--openai-max-tokens` | `None` | Max tokens for generation (None = model default) |

**Board summaries:** `board_summary_system_prompt` (default `summarization/board_system_v1`), `board_summary_user_prompt` (`summarization/board_user_v1`), `board_summary_document_prompt` (`summarization/board_document_v1`, for BART/LED) and `board_summary_max_tokens` (400) configure the `board-summarizer` sidecar's use of the profile's summary provider. The templates resolve under `prompts/<provider>/summarization/` with the same `shared/` fallback.

**Storyline summaries:** `storyline_summary_system_prompt` (default `summarization/storyline_system_v1`), `storyline_summary_user_prompt` (`summarization/storyline_user_v1`) and `storyline_summary_document_prompt` (`summarization/storyline_document_v1`, for BART/LED) do the same for storylines.

**Summary bullets (all API `summary_provider` values):** Default user templates expect JSON bullet output. Global `summary_prompt_params` supplies `bullet_min` (soft minimum), `max_words_per_bullet`, and optional `bullet_max` (hard cap). Config points at logical names under `prompts/<provider>/summarization/`; if that file is missing, the loader uses `prompts/shared/summarization/` with the **same filename** (see [RFC-017 — Shared summarization templates vs per-provider overrides](../rfc/RFC-017-prompt-management.md) and `src/podcast_scraper/prompts/shared/README.md` in the repository). Parsed JSON with a **title** (or episode title fallback) and **bullets** is stored as **`schema_status: valid`** even when `key_quotes` / `named_entities` are omitted (bullet-only contract).

**Note on Transcription Limits**: The OpenAI Whisper API has a **25 MB file size limit**. The system proactively checks file sizes via HTTP HEAD requests before downloading or attempting transcription with the OpenAI provider. Episodes exceeding this limit will be skipped to avoid API errors and unnecessary bandwidth usage.

`Config()` with no overrides uses the production model in every row of the model tables. The cheaper `TEST_DEFAULT_*` constants in `config_constants.py` are not applied automatically: select them by setting the field.

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Transcription | `whisper-1` | `whisper-1` | Only OpenAI option |
| Speaker Detection | `gpt-4o-mini` | `gpt-4o` | Mini is fast/cheap; 4o is more accurate |
| Summarization | `gpt-4o-mini` | `gpt-4o` | Mini is fast/cheap; 4o produces better summaries |

#### Gemini API Configuration

**`GEMINI_API_KEY`**

- **Description**: Google AI (Gemini) API key for Gemini-based providers (transcription, speaker detection, summarization)
- **Required**: Yes, when using Gemini providers (`transcription_provider=gemini`, `speaker_detector_provider=gemini`, or `summary_provider=gemini`)
- **Example**: `export GEMINI_API_KEY=your-actual-api-key-here`
- **Security**: Never commit `.env` files containing API keys. API keys are never logged or exposed in error messages.
- **Getting an API Key**: Visit [Google AI Studio](https://makersuite.google.com/app/apikey) to generate a Gemini API key.

#### Mistral API Configuration

**`MISTRAL_API_KEY`**

- **Description**: Mistral AI API key for Mistral-based providers (transcription, speaker detection, summarization)
- **Required**: Yes, when using Mistral providers (`transcription_provider=mistral`, `speaker_detector_provider=mistral`, or `summary_provider=mistral`)
- **Example**: `export MISTRAL_API_KEY=your-actual-api-key-here`
- **Security**: Never commit `.env` files containing API keys. API keys are never logged or exposed in error messages.
- **Getting an API Key**: Visit [Mistral AI Platform](https://console.mistral.ai/) to generate a Mistral API key.
- **Note**: Mistral is a full-stack provider (all three capabilities) with EU data residency support.

#### Anthropic API Configuration

**`ANTHROPIC_API_KEY`**

- **Description**: Anthropic API key for Anthropic-based providers (speaker detection, summarization)
- **Required**: Yes, when using Anthropic providers (`speaker_detector_provider=anthropic` or `summary_provider=anthropic`)
- **Example**: `export ANTHROPIC_API_KEY=your-actual-api-key-here`
- **Security**: Never commit `.env` files containing API keys. API keys are never logged or exposed in error messages.
- **Getting an API Key**: Visit [Anthropic Console](https://console.anthropic.com/) to generate an Anthropic API key.
- **Note**: Anthropic does NOT support native audio transcription. Use `whisper` (local) or `openai` for transcription.

#### Anthropic Model Configuration

Anthropic providers support configurable model selection for dev/test vs production environments.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `anthropic_speaker_model` | `--anthropic-speaker-model` | `claude-3-5-sonnet-20241022` (`claude-haiku-4-5` is the `TEST_DEFAULT_*` constant) | Anthropic model for speaker detection |
| `anthropic_summary_model` | `--anthropic-summary-model` | `claude-3-5-sonnet-20241022` (`claude-haiku-4-5` is the `TEST_DEFAULT_*` constant) | Anthropic model for summarization |
| `anthropic_temperature` | `--anthropic-temperature` | `0.3` | Temperature for generation (0.0-1.0) |
| `anthropic_max_tokens` | `--anthropic-max-tokens` | `None` | Max tokens for generation (None = model default) |

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Speaker Detection | `claude-haiku-4-5` | `claude-3-5-sonnet-20241022` | Haiku is fast/cheap; Sonnet is more accurate |
| Summarization | `claude-haiku-4-5` | `claude-3-5-sonnet-20241022` | Haiku is fast/cheap; Sonnet produces better summaries |

**Note on Transcription**: Anthropic does NOT support native audio transcription. If you set `transcription_provider=anthropic`, you will get a clear error message suggesting alternatives (`whisper` or `openai`).

#### Screenplay, diarization and transcription providers

**Provider names:** `dgx` in a provider name means a [self-hosted GPU server](../guides/GLOSSARY.md#self-hosted-gpu-server-dgx) you run, and `tailnet` means you reach it over a [tailnet](../guides/GLOSSARY.md#tailnet) (a private network). `moss` is the [Moss](../guides/GLOSSARY.md#moss) transcription provider.

**Screenplay vs transcription provider:** **`screenplay: true`** (or **`--screenplay`**) formats the transcript with speaker labels. A `mode='before'` validator in `config.py` decides per `transcription_provider` whether it stays on:

| `transcription_provider` | `screenplay: true` |
| --- | --- |
| `whisper`, `tailnet_dgx_whisper`, `openai`, `groq` | Kept. These return timestamped segments, so a diarization pass can label them. |
| `deepgram`, `moss` | Kept, even with `diarize: false`. The transcription response carries the speaker labels. |
| `gemini`, `mistral` | Coerced to `false` with one INFO line per process. These return plain text with no segments. |

`PODCAST_SCRAPER_SCREENPLAY_STRICT=1` (or `true` / `yes`) turns the coercion into a **validation error**. `workflow.orchestration.run_pipeline` clears the one-time log gate in `finally`, so a later `Config(...)` or another pipeline run can log again. The `whisper-1` model of the OpenAI provider writes plain dialogue text in the main transcript file even when segment metadata exists separately.

**Neural diarization:** See [Speaker diarization](#speaker-diarization) below. **`diarize`** defaults to **`true`** for `whisper` and `tailnet_dgx_whisper`, and to **`false`** for `openai`, `groq`, `deepgram` and `moss` (these accept it as an explicit opt-in). For `gemini` and `mistral`, an unset `diarize` becomes `false`, and an explicit `diarize: true` is a **validation error**; set `PODCAST_SCRAPER_DIARIZE_LAX=1` to coerce it to `false` instead. When diarization succeeds, screenplay uses voice-based speaker IDs instead of gap-based rotation.

**Deepgram transcription:** Set **`transcription_provider: deepgram`**, **`deepgram_api_key`** (or **`DEEPGRAM_API_KEY`**), optional **`deepgram_model`** (default **`nova-3`**) and optional **`deepgram_api_base`** (or **`DEEPGRAM_API_BASE`**, **`--deepgram-api-base`**) to point at a self-hosted/on-prem deployment or a test mock server (default uses the hosted endpoint). Requires **`pip install -e ".[llm]"`**. Deepgram returns utterance-level speaker labels in the API response — separate from local pyannote diarization. With `diarize: true` and no `diarization_provider`, the provider defaults to `deepgram`. See [Audio Pipeline Guide](../guides/AUDIO_PIPELINE_GUIDE.md).

#### Transcript artifacts

| Key | CLI | Default | Effect |
| --- | --- | --- | --- |
| `save_adfree_transcript` | `--save-adfree-transcript` / `--no-save-adfree-transcript` | `true` | Produce the **ad-free processing base** next to the raw `.txt`: `*.adfree.txt` (ads excised), `*.adfree.segments.json` (segments carrying exact `char_start`/`char_end`), and `*.adfree.admap.json` (excised ranges). GI, KG, search-chunking, enrich-edges, and the viewer reader **prefer** this base so quote `char_start` lives in one saved coordinate space and offsets do not drift. The raw `.txt` is left untouched as the canonical source. Disable only to save disk if not using GI/KG/search. Ad cleaning is an installed extension's stage: the `*.adfree.*` files are written only when ads were excised, so without that extension none appear. |
| `save_cleaned_transcript` | `--save-cleaned-transcript` / `--no-save-cleaned-transcript` | `true` | Save the **summarization-cleaned** transcript (`*.cleaned.txt`): timestamps/filler/sponsor reads removed. Separate concern from the ad-free base — it is the summarizer's input, not the GI offset base. |

### Speaker diarization

Neural speaker diarization runs as an **additive second pass** after local Whisper transcription
(`whisper` or `tailnet_dgx_whisper`). Requires **`pip install -e ".[ml]"`** and a HuggingFace token.
The diarization stage is provided by an installed extension: these fields are `Config` fields of this repository and are validated here, but without that extension nothing is diarized.

| Field | CLI flag | Default | Description |
| ----- | -------- | ------- | ----------- |
| `diarize` | `--diarize` / `--no-diarize` | `true` for `whisper` and `tailnet_dgx_whisper`, else `false` | Enable the diarization pass. Rules per transcription provider: [Screenplay, diarization and transcription providers](#screenplay-diarization-and-transcription-providers) above. |
| `hf_token` | `--hf-token` | from `HF_TOKEN` env | HuggingFace token for gated pyannote models |
| `diarization_num_speakers` | `--diarization-num-speakers` | auto | Known speaker count (omit for auto-detect) |
| `diarization_min_speakers` | `--diarization-min-speakers` | `2` | Minimum speakers when auto-detecting |
| `diarization_max_speakers` | `--diarization-max-speakers` | `20` | Maximum speakers when auto-detecting |
| `diarization_device` | `--diarization-device` | `auto` | `cpu`, `cuda`, or `mps` |
| `diarization_model` | `--diarization-model` | `pyannote/speaker-diarization-community-1` | HuggingFace pipeline id (v4, gated: needs `HF_TOKEN`; 3.1 is the fallback) |
| `diarization_min_segment_ms` | _(config only)_ | `None` | Squelch: drop any speaker whose longest segment < this (ms); kills phantom micro-clusters, keeps real cameos. Per-feed overridable |

When diarization fails, the pipeline falls back to gap-based screenplay (`screenplay_gap_s`). Full
narrative: [Audio Pipeline Guide](../guides/AUDIO_PIPELINE_GUIDE.md).

#### Diarization backend and speaker naming keys

These keys choose the diarization backend and tune how voices get names. They are `Config` fields in `config.py`; the stages that use them come from an installed extension (see the note at the top of this page). The shipped `config/profiles/prod_dgx_full.yaml` sets most of them.

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `diarization_provider` | `local`, `tailnet_dgx`, `gemini`, `deepgram`, `moss` | `local` | Diarization backend. `local` runs pyannote in the pipeline process (needs the `[ml]` extra and `HF_TOKEN`). `tailnet_dgx` posts the audio to a pyannote service you host (host `dgx_tailnet_host`, port `dgx_diarize_port`). `deepgram` takes speaker turns from Deepgram's response. `moss` reads the joint transcribe-and-diarize model's single pass. `gemini` is kept as a last resort only. |
| `diarization_fallback_providers` | list of strings | `[]` | Backends tried in order after `diarization_provider` fails for an infrastructure reason. Empty means no fallback. |
| `dgx_tailnet_host` | string | `None` | Host name of the self-hosted GPU server, for the `tailnet_dgx*` providers. Profiles set it from the environment (`${DGX_TAILNET_HOST}`). |
| `dgx_diarize_port` | int | `8001` | Port of the self-hosted pyannote service (1--65535). |
| `dgx_diarize_model` | string | `pyannote/speaker-diarization-community-1` | Hugging Face id the self-hosted service loads. |
| `dgx_diarize_request_timeout_sec` | float | `180.0` | Base HTTP timeout for one diarization call; must be above `0`. The effective timeout grows with audio length. |
| `merge_split_voices` | bool | `false` | Before naming, merge two voices of one episode whose voice fingerprints are at least `merge_split_voices_threshold` similar into the one that talks more. Needs a diarizer that returns fingerprints. |
| `merge_split_voices_threshold` | float | `0.8` | Cosine similarity at which two voices count as one person (0.0--1.0). |
| `speaker_name_min_talk_share` | float | `0.0` | Talk floor: remove the name from any voice with a smaller share of the episode's talk. `0` is off (0.0--1.0). |
| `ladder_rescue_rules` | bool | `false` | Two extra naming rescues after the naming ladder: name a split host's unnamed half as the host, and give an unnamed voice a name the conversation introduces to it. |
| `transcript_naming` | `off`, `shadow`, `publish` | `off` | Have an LLM read the whole diarized transcript and name every voice. `shadow` writes its answer beside the ladder's in the speaker-diagnostics sidecar and publishes the ladder's. `publish` takes the LLM's names, and keeps the ladder's names when the call fails. In the [bundled](../guides/GLOSSARY.md#bundled-llm-calls) `llm_pipeline_mode` values the answer is recorded only, so `publish` publishes nothing more than `shadow`. |
| `voice_identity_rung` | `off`, `shadow`, `publish` | `off` | Last naming rung: a voice that sounds like a person the same feed's other episodes name takes that name. `shadow` and `publish` behave as for `transcript_naming`. |
| `speaker_detection_temperature` | float or `None` | `None` | Temperature for the metadata speaker-detection call (0.0--2.0). `None` uses `<provider>_temperature`. |
| `require_transcript_speakers` | bool | `false` | Refuse a publisher transcript file that separates no speaker turns, and transcribe the audio instead. A `text/plain` transcript is always refused, because it has no segments or timings. Needs `transcribe_missing: true`, or a refused episode ends with no transcript. |

Publisher transcripts are used by default (`use_publisher_transcripts: true`). Set it to `false`, per feed in the feeds spec or globally, to send every episode to the audio route ([ASR](../guides/GLOSSARY.md#asr) plus diarization) even when the feed offers a transcript.

**GI quote audio timing (GI is an installed extension's stage):** For **grounded insights** with non-zero quote **`timestamp_*_ms`**, prefer **`transcription_provider: whisper`** or **`openai`** (segment-capable paths). **`gemini`** and **`mistral`** return transcript text in our integration but **do not** currently populate timed **segments** for GI audio seek. Episode metadata records an expectation flag under **`processing.config_snapshot.ml_providers.transcription.gi_segment_timing_expected`**. Full matrix: [Development Guide — Transcript hash cache](../guides/DEVELOPMENT_GUIDE.md#transcript-hash-cache-json).

**GI quote `speaker_id` (GI is an installed extension's stage):** **`speaker_id`** on **Quote** nodes is set only when timed segments align with the GI transcript **and** segment rows include **`speaker`** or **`speaker_id`** (typical Whisper/OpenAI chunks often omit these). Same segment gate as **`timestamp_*_ms`**. When non-null, values are normally **`person:{slug}`**; legacy **`speaker:{slug}`** may appear until migration ([GI ontology — Person / Quote](../architecture/gi/ontology.md)). Canonical rules: [Development Guide — GI quote `speaker_id`](../guides/DEVELOPMENT_GUIDE.md#gi-quote-speaker-id).

#### Gemini Model Configuration

Gemini providers support configurable model selection for dev/test vs production environments.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `gemini_transcription_model` | `--gemini-transcription-model` | `gemini-2.5-flash-lite` | Gemini model for transcription |
| `gemini_speaker_model` | `--gemini-speaker-model` | `gemini-2.5-flash-lite` | Gemini model for speaker detection |
| `gemini_summary_model` | `--gemini-summary-model` | `gemini-2.5-flash-lite` | Gemini model for summarization |
| `gemini_temperature` | `--gemini-temperature` | `0.3` | Temperature for generation (0.0-2.0) |
| `gemini_max_tokens` | `--gemini-max-tokens` | `None` | Max tokens for generation (None = model default) |

**Note on Transcription Limits**: The Gemini API has file size limits that vary by model. The system proactively checks file sizes via HTTP HEAD requests before downloading or attempting transcription with the Gemini provider. Episodes exceeding limits will be skipped to avoid API errors and unnecessary bandwidth usage.

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Transcription | `gemini-2.5-flash-lite` | `gemini-2.5-flash-lite` | The shipped default for dev and prod alike; set a larger model for quality |
| Speaker Detection | `gemini-2.5-flash-lite` | `gemini-2.5-flash-lite` | Same |
| Summarization | `gemini-2.5-flash-lite` | `gemini-2.5-flash-lite` | Same |

**Example** (OpenAI config file):

```yaml
transcription_provider: openai
speaker_detector_provider: openai
summary_provider: openai
openai_transcription_model: whisper-1
openai_speaker_model: gpt-4o      # Production: higher quality
openai_summary_model: gpt-4o      # Production: better summaries
openai_temperature: 0.3           # Lower = more deterministic
```

**Example** (OpenAI CLI):

```bash
podcast-scraper --rss https://example.com/feed.xml \
  --transcription-provider openai \
  --speaker-detector-provider openai \
  --summary-provider openai \
  --openai-speaker-model gpt-4o \
  --openai-summary-model gpt-4o
```

**Example** (Gemini config file):

```yaml
transcription_provider: gemini
speaker_detector_provider: gemini
summary_provider: gemini
gemini_transcription_model: gemini-2.5-flash-lite   # Default; set a larger model for higher quality
gemini_speaker_model: gemini-2.5-flash-lite
gemini_summary_model: gemini-2.5-flash-lite
gemini_temperature: 0.3                        # Lower = more deterministic
gemini_max_tokens: null                        # Use model default
```

**Example** (Mistral config file):

```yaml
transcription_provider: mistral
speaker_detector_provider: mistral
summary_provider: mistral
mistral_transcription_model: voxtral-mini-latest      # Default: voxtral-mini-latest
mistral_speaker_model: mistral-large-latest           # Default
mistral_summary_model: mistral-large-latest           # Default
mistral_temperature: 0.3                              # Lower = more deterministic
mistral_max_tokens: null                              # Use model default
```

**Example** (Mistral CLI):

```bash
podcast-scraper --rss https://example.com/feed.xml \
  --transcription-provider mistral \
  --speaker-detector-provider mistral \
  --summary-provider mistral \
  --mistral-speaker-model mistral-large-latest \
  --mistral-summary-model mistral-large-latest
```

**Example** (Gemini CLI):

```bash
podcast-scraper --rss https://example.com/feed.xml \
  --transcription-provider gemini \
  --speaker-detector-provider gemini \
  --summary-provider gemini \
  --gemini-transcription-model gemini-2.5-flash-lite \
  --gemini-speaker-model gemini-2.5-flash-lite \
  --gemini-summary-model gemini-2.5-flash-lite \
  --gemini-temperature 0.3
```

#### Mistral Model Configuration

Mistral providers support configurable model selection for dev/test vs production environments.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `mistral_transcription_model` | `--mistral-transcription-model` | `voxtral-mini-latest` | Mistral Voxtral model for transcription |
| `mistral_speaker_model` | `--mistral-speaker-model` | `mistral-large-latest` (`mistral-small-latest` is the `TEST_DEFAULT_*` constant) | Mistral model for speaker detection |
| `mistral_summary_model` | `--mistral-summary-model` | `mistral-large-latest` (`mistral-small-latest` is the `TEST_DEFAULT_*` constant) | Mistral model for summarization |
| `mistral_temperature` | `--mistral-temperature` | `0.3` | Temperature for generation (0.0-1.0) |
| `mistral_max_tokens` | `--mistral-max-tokens` | `None` | Max tokens for generation (None = model default) |

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Transcription | `voxtral-mini-latest` | `voxtral-mini-latest` | Single model for all environments |
| Speaker Detection | `mistral-small-latest` | `mistral-large-latest` | Small is fast/cheap; Large is more accurate |
| Summarization | `mistral-small-latest` | `mistral-large-latest` | Small is fast/cheap; Large produces better summaries |

#### DeepSeek API Configuration

**`DEEPSEEK_API_KEY`**

- **Description**: DeepSeek API key for DeepSeek-based providers (speaker detection, summarization)
- **Required**: Yes, when using DeepSeek providers (`speaker_detector_provider=deepseek` or `summary_provider=deepseek`)
- **Example**: `export DEEPSEEK_API_KEY=your-actual-api-key-here`
- **Security**: Never commit `.env` files containing API keys. API keys are never logged or exposed in error messages.
- **Getting an API Key**: Visit [DeepSeek Platform](https://platform.deepseek.com/) to generate a DeepSeek API key.
- **Note**: DeepSeek does NOT support native audio transcription. Use `whisper` (local), `openai`, `gemini`, or `mistral` for transcription. DeepSeek is 95% cheaper than OpenAI for text processing.

#### DeepSeek Model Configuration

DeepSeek providers support configurable model selection.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `deepseek_speaker_model` | `--deepseek-speaker-model` | `deepseek-chat` | DeepSeek model for speaker detection |
| `deepseek_summary_model` | `--deepseek-summary-model` | `deepseek-chat` | DeepSeek model for summarization |
| `deepseek_temperature` | `--deepseek-temperature` | `0.3` | Temperature for generation (0.0-2.0) |
| `deepseek_max_tokens` | `--deepseek-max-tokens` | `None` | Max tokens for generation (None = model default) |

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Speaker Detection | `deepseek-chat` | `deepseek-chat` | Same model for all environments (extremely cheap) |
| Summarization | `deepseek-chat` | `deepseek-chat` | Same model for all environments (extremely cheap) |

**Example** (DeepSeek config file):

```yaml
speaker_detector_provider: deepseek
summary_provider: deepseek
deepseek_speaker_model: deepseek-chat
deepseek_summary_model: deepseek-chat
deepseek_temperature: 0.3
```

**Example** (DeepSeek CLI):

```bash
podcast-scraper --rss https://example.com/feed.xml \
  --speaker-detector-provider deepseek \
  --summary-provider deepseek \
  --deepseek-speaker-model deepseek-chat \
  --deepseek-summary-model deepseek-chat \
  --deepseek-temperature 0.3
```

#### Grok API Configuration

**`GROK_API_KEY`**

- **Description**: Grok API key for Grok-based providers (speaker detection, summarization)
- **Required**: Yes, when using Grok providers (`speaker_detector_provider=grok` or `summary_provider=grok`)
- **Example**: `export GROK_API_KEY=your-actual-api-key-here`
- **Security**: Never commit `.env` files containing API keys. API keys are never logged or exposed in error messages.
- **Getting an API Key**: Visit [xAI Platform](https://console.x.ai/) to generate a Grok API key.
- **Note**: Grok does NOT support native audio transcription. Use `whisper` (local), `openai`, `gemini`, or `mistral` for transcription. Grok provides real-time information access.

#### Grok Model Configuration

Grok providers support configurable model selection.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `grok_speaker_model` | `--grok-speaker-model` | `grok-4.3` | Grok model for speaker detection |
| `grok_summary_model` | `--grok-summary-model` | `grok-4.3` | Grok model for summarization |
| `grok_temperature` | `--grok-temperature` | `0.3` | Temperature for generation (0.0-2.0) |
| `grok_max_tokens` | `--grok-max-tokens` | `None` | Max tokens for generation (None = model default) |

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Speaker Detection | `grok-4.3` | `grok-4.3` | Same model for all environments (`grok-2` is retired by xAI) |
| Summarization | `grok-4.3` | `grok-4.3` | Same model for all environments |

**Example** (Grok config file):

```yaml
speaker_detector_provider: grok
summary_provider: grok
grok_speaker_model: grok-4.3
grok_summary_model: grok-4.3
grok_temperature: 0.3
```

**Example** (Grok CLI):

```bash
podcast-scraper --rss https://example.com/feed.xml \
  --speaker-detector-provider grok \
  --summary-provider grok \
  --grok-speaker-model grok-4.3 \
  --grok-summary-model grok-4.3 \
  --grok-temperature 0.3
```

#### Ollama API Configuration

**`OLLAMA_API_BASE`**

- **Description**: Ollama API base URL (for local Ollama server or remote instance)
- **Required**: No (defaults to `http://localhost:11434/v1` if not specified)
- **Example**: `export OLLAMA_API_BASE=http://localhost:11434/v1`
- **Note**: Ollama is a local, self-hosted solution. No API key is required. The server must be running locally or accessible at the specified URL.

#### Ollama Model Configuration

Ollama providers support configurable model selection for dev/test vs production environments.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `ollama_speaker_model` | `--ollama-speaker-model` | `llama3.1:8b` | Ollama model for speaker detection |
| `ollama_summary_model` | `--ollama-summary-model` | `llama3.1:8b` | Ollama model for summarization |
| `ollama_temperature` | `--ollama-temperature` | `0.3` | Temperature for generation (0.0-2.0) |
| `ollama_max_tokens` | `--ollama-max-tokens` | `None` | Max tokens for generation (None = model default) |
| `ollama_timeout` | `--ollama-timeout` | `120` | Timeout in seconds for API calls (local inference can be slow) |

**Important Notes**:

- **No Transcription Support**: Ollama does NOT support transcription (no audio API). Use `whisper` (local) or `openai` for transcription.
- **Zero Cost**: Ollama is completely free - all processing happens on your local hardware with no per-token pricing.
- **Prerequisites**: Ollama must be installed and running locally. Models must be pulled before use (e.g., `ollama pull llama3.3`).
- **Privacy**: All data stays on your local machine - perfect for sensitive content or air-gapped environments.

**Recommended Models by Environment**:

| Purpose | Test/Dev | Production | Notes |
| --------- | ---------- | ------------ | ------- |
| Speaker Detection | `llama3.1:8b` | `llama3.3:latest` | 8b is the shipped default (a pinned tag, so it never resolves to a larger model); 3.3 is higher quality |
| Summarization | `llama3.1:8b` | `llama3.3:latest` | Same |

**Example** (Ollama config file):

```yaml
speaker_detector_provider: ollama
summary_provider: ollama
ollama_api_base: http://localhost:11434/v1  # Default, can be omitted
ollama_speaker_model: llama3.3:latest       # Production: higher quality
ollama_summary_model: llama3.3:latest       # Production: better summaries
ollama_temperature: 0.3                      # Lower = more deterministic
ollama_timeout: 300                          # 5 minutes for slow inference
```

**Example** (Ollama CLI):

```bash
podcast-scraper --rss https://example.com/feed.xml \
  --speaker-detector-provider ollama \
  --summary-provider ollama \
  --ollama-speaker-model llama3.3:latest \
  --ollama-summary-model llama3.3:latest \
  --ollama-temperature 0.3 \
  --ollama-timeout 300
```

#### Summary provider values

`summary_provider` accepts `transformers` (the default, local), `summllama`, `openai`, `gemini`, `grok`, `mistral`, `deepseek`, `anthropic`, `ollama`, `vllm`, `litellm`, `qwen` and `groq`; any other value, including the retired `hybrid_ml`, is refused at validation. The `--summary-provider` flag lists the first eight of these (see [CLI.md](CLI.md#provider-selection-v240)). `quote_extraction_provider` and `entailment_provider` accept the same set minus `summllama`.

#### vLLM and LiteLLM gateway providers

`vllm` and `litellm` (a [LiteLLM gateway](../guides/GLOSSARY.md#litellm-gateway)) are OpenAI-compatible providers. Both send chat requests with the same wire protocol as `openai` but read their own `vllm_*` or `litellm_*` fields and report cost and telemetry under their own name. Use `vllm` for a model server you run yourself, and `litellm` for a LiteLLM gateway that routes aliases to cloud models. Neither has CLI flags for its fields, except `--litellm-api-base`.

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `vllm_api_base` | string | `None` | Base URL of the vLLM server, for example `http://<host>:8003/v1`. Profiles set it explicitly; no environment variable fills it, so a stale variable cannot reroute a run. |
| `vllm_api_key` | string | `None` | Bearer token. Usually unset: a vLLM server started without auth accepts any bearer, and the provider sends a dummy one. |
| `vllm_api_key_env` | string | `VLLM_API_KEY` | Environment variable the provider reads the bearer from when `vllm_api_key` is unset. |
| `vllm_summary_model` | string | `""` | Hugging Face model id as served, used for summaries. Sent as written and checked against the server at start-up (see `vllm_verify_served_model`). |
| `vllm_speaker_model` | string | `""` | Model id for speaker detection. |
| `vllm_cleaning_model` | string | `""` | Model id for LLM cleaning. Empty means `vllm_summary_model`. |
| `vllm_insight_model` | string | `None` | Model id for insight generation. `None` means `vllm_summary_model`. |
| `vllm_temperature` | float | `0.3` | Generation temperature (0.0--2.0). |
| `vllm_cleaning_temperature` | float | `0.2` | Cleaning temperature (0.0--2.0). |
| `vllm_max_tokens` | int | `None` | Reply token cap; `None` uses the server default. |
| `vllm_presence_penalty` | float | `None` | OpenAI `presence_penalty` on every vLLM chat call. `None` leaves the field out of the request, which differs from sending `0.0`. |
| `vllm_extra_body` | mapping | `None` | Extra fields merged into every chat request, for example `{chat_template_kwargs: {enable_thinking: false}}` for Qwen3 models. |
| `vllm_max_context_tokens` | int | `0` | Context window this deployment serves, in tokens. `0` means undeclared: the provider reads it from `GET /v1/models` and falls back to the OpenAI default. Every transcript budget derives from it. |
| `vllm_verify_served_model` | bool | `true` | At start-up, fail the run unless `GET /v1/models` lists the configured model. An unreachable server only logs a warning. Set `false` offline. |
| `litellm_api_base` | string | `None` | Base URL of the gateway, for example `http://<gateway-host>:4001/v1`. The `--litellm-api-base` flag overrides it. |
| `litellm_api_key` | string | `None` | Virtual key for the gateway. |
| `litellm_api_key_env` | string | `LITELLM_API_KEY` | Environment variable the key is read from when `litellm_api_key` is unset. |
| `litellm_summary_model` | string | `""` | Gateway **alias** for summaries, not a vendor model id: the gateway decides the route. Checked against `GET /v1/models` at start-up. |
| `litellm_speaker_model` | string | `""` | Alias for speaker detection. |
| `litellm_cleaning_model` | string | `""` | Alias for cleaning. Empty means `litellm_summary_model`. |
| `litellm_insight_model` | string | `None` | Alias for insight generation. `None` means `litellm_summary_model`. |
| `litellm_temperature` | float | `0.3` | Generation temperature (0.0--2.0). |
| `litellm_extra_body` | mapping | `None` | Extra fields merged into every chat request, for example `{reasoning: {enabled: false}}` for reasoning models that otherwise return only reasoning text. |
| `litellm_max_tokens` | int | `None` | Reply token cap; `None` uses the gateway default. |
| `litellm_max_context_tokens` | int | `0` | Context window of the model behind the alias. `0` means undeclared and the provider falls back to the vendor window. |
| `litellm_verify_served_model` | bool | `true` | Same start-up check as `vllm_verify_served_model`, for the alias. |
| `llm_served_context_tokens` | int | `0` | Provider-independent copy of the served context window. The episode gate needs the window before any provider exists. `0` means undeclared, and the gate then skips no episode. |

Both providers also have `*_speaker_system_prompt`, `*_speaker_user_prompt` and `*_summary_seed` fields with the same meaning as the other providers. The `<provider>_max_context_tokens` fields exist for the providers marked in the field-suffix matrix at the end of this page, plus `litellm`, `qwen`, `groq` and `vllm`; a value of `0` means the provider uses its published vendor window. When a server rejects a prompt and names its real limit, the provider keeps the smaller of the declared and the learned window.

#### Translation

Translation turns a non-English episode into English: the transcript turns, the episode's title and description, and the show's name, description and category. It runs in the pipeline's translation stage (`workflow/translation_stage.py`) through the `gemma_translate` provider (`providers/vllm/translate_provider.py`), which talks to a vLLM server that serves a translation model. All keys are `Config` fields, set in a profile or config file; there are no CLI flags for them except `--pipeline-stage translate_only` and `--fresh-translation` ([CLI.md](CLI.md)).

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `translate_provider` | string | `gemma_translate` | Which translation provider to build. `gemma_translate` is the only one. |
| `translate_api_base` | string | `None` | Base URL of the translation vLLM server, for example `http://<host>:8005/v1`. No environment variable fills it. |
| `translate_api_key` | string | `None` | Bearer token for that server. Usually unset. |
| `translate_api_key_env` | string | `TRANSLATE_API_KEY` | Environment variable the token is read from when `translate_api_key` is unset. |
| `translate_model` | string | `None` | Model id as served, for example `google/translategemma-12b-it`. Pin the real Hugging Face id so the served model can be checked. |
| `translate_verify_served_model` | bool | `true` | At start-up, fail the run unless `GET /v1/models` lists `translate_model`, so a wrong model cannot produce a corpus attributed to a model that never ran. An unreachable server only warns. |
| `translation_max_concurrency` | int | `1` | How many translation units are in flight at once (1--32). The ledger is written in unit order either way. Wording can differ between runs with different concurrency, because the translator is not exactly repeatable. |
| `translation_context_sentences` | int | `0` | How many of the previous turn's last sentences go ahead of each unit as context (0--3). `0` translates each turn alone. |
| `translation_max_unit_words` | int | `0` | Cap on a unit's source words; a longer turn is packed into several units split between sentences. `0` is off. Words are split on whitespace, so the cap does not bind for unspaced scripts. |
| `translation_max_sentence_words` | int | `0` | Cut a sentence longer than this at the ASR segment ends inside it, for translation units only. `0` is off. |
| `translation_protect_names` | bool | `false` | Replace the show's own title with a placeholder before translating and restore it after; a unit whose placeholder does not come back intact is translated again without protection. |
| `translation_discard_memory` | bool | `false` | With `pipeline_stage: translate_only` (`--fresh-translation`), delete the translation memory `<base>.translation.json` so every unit is sent again. The default retry keeps the memory and sends only missing units. Ignored for other stages. |

The memory is keyed by the text of each unit, not by the model. A new translation model therefore takes effect only through an explicit `--fresh-translation`.

#### Pipeline stage and transcript cache

**`pipeline_stage`** (CLI `--pipeline-stage`, default `full`) chooses how much of the pipeline a run performs. Every mode except `full`, `audio_only` and `download_only` reuses what is already on disk and does not transcribe the whole episode again.

| Value | What the run does |
| ----- | ----------------- |
| `full` | Everything: download, transcription, diarization, naming, cleaning, translation, summary, GI, KG. |
| `audio_only` | Transcribe and keep the media; no metadata, summary, GI or KG. |
| `download_only` | Download and cache the raw audio, then stop. |
| `rederive_only` | Re-run the LLM stages (cleaning, GI, KG) on the stored transcript and diarization. `enrich_only` is a deprecated alias that is normalised to this value with a warning. |
| `relabel_only` | Resolve speaker names again on the stored diarization; rewrites the screenplay and cascades to GI and KG. |
| `rediarize_only` | Download the audio and diarize it again, aligning the new voices to the stored transcript text; resolves names again and cascades. |
| `retranscript_only` | Fetch the publisher's own transcript again and re-parse it, then relabel. Needs no audio. |
| `translate_only` | Translate again from the stored source transcript, then cascade to GI and KG. Keeps the translation memory unless `translation_discard_memory` is set. |
| `repunctuate_only` | Transcribe again only the windows flagged as unpunctuated, splice in the ones that pass the repair checks, and cascade. Needs `transcription_provider: tailnet_dgx_whisper` and an audio archive. |

**Transcript cache.** A transcription result is cached by the hash of the audio, so a rerun does not transcribe the same audio again.

| Field | CLI | Default | Description |
| ----- | --- | ------- | ----------- |
| `transcript_cache_enabled` | `--no-transcript-cache` turns it off | `true` | Look transcripts up in the cache before transcribing. |
| `transcript_cache_dir` | N/A | `None` (`.cache/transcripts`) | Directory of the cache. |

The cache key combines the audio hash with a fingerprint of the transcription provider, the model, the audio preprocessing and the speaker stage that runs after transcription: `dz=<diarization_provider>` when diarization runs, `dz=off` when it does not. A cached transcript is therefore reused only by a run that would give the episode the same speakers. An entry written without the speaker fingerprint is a miss and is regenerated once. Use `--no-transcript-cache` when you repair episodes whose cached transcript came from audio that was not preprocessed, because the key cannot tell that transcript from a good one.

#### Strict corpus writes

`PODCAST_CORPUS_WRITE_STRICT` (environment variable; `1`, `true` or `yes`) changes what a failed write into the corpus database does. Unset, a failed sync is logged and counted and the run goes on. Set, the failure is raised instead: the item's sync fails, and so does the projections build that follows a batch (`db/projections.py` `after_batch`). Set it wherever a missing row would otherwise go unnoticed. The variable is read in `db/corpus_writer.py` (`ENV_STRICT`).

#### Logging Configuration

**`LOG_LEVEL`**

- **Description**: Default logging level for the application
- **Required**: No (defaults to "INFO" if not specified)
- **Valid Values**: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`
- **Priority**: Takes precedence over config file `log_level` field (unlike other variables)
- **Behavior notes**:
  - At **`DEBUG`**, the CLI also logs the full resolved configuration (field-by-field detail).
  - At **`INFO`** and above, HTTP client libraries (`httpx`, `httpcore`) are capped at **WARNING** so routine requests do not flood the log.
  - End-of-run artifacts (metrics, run index, run summary) log per-file paths at **DEBUG**; a single **INFO** line lists all successfully written artifact paths.

#### Performance Configuration

**`WORKERS`**

- **Description**: Number of parallel download workers
- **Required**: No (defaults to CPU count bounded between 1 and 8)
- **Priority**: Config file → Environment variable → Default
- **Use Cases**: Docker containers (`WORKERS=2`), High-performance servers (`WORKERS=8`), CI/CD (`WORKERS=1`)

**`TRANSCRIPTION_PARALLELISM`**

- **Description**: Number of episodes to transcribe in parallel (episode-level parallelism)
- **Required**: No (defaults to 1 for sequential processing)
- **Priority**: Config file → Environment variable → Default
- **Note**:
  - **Local Whisper**: Now respects configured parallelism for experimentation. Values > 1 are **EXPERIMENTAL** and not production-ready. May cause memory/GPU contention. Use with caution.
  - **OpenAI provider**: Uses configured parallelism for parallel API calls.
- **Use Cases**:
  - OpenAI provider (`TRANSCRIPTION_PARALLELISM=3` for parallel API calls)
  - Whisper experimentation (`TRANSCRIPTION_PARALLELISM=2` for testing parallel transcription - experimental)
  - Rate limit tuning
- **Logging**: When using Whisper with parallelism > 1, logs will show a warning indicating experimental status.

**`PROCESSING_PARALLELISM`**

- **Description**: Number of episodes to process (metadata/summarization) in parallel
- **Required**: No (defaults to 2)
- **Priority**: Config file → Environment variable → Default
- **Use Cases**: Memory-constrained environments (`PROCESSING_PARALLELISM=1`), High-memory servers (`PROCESSING_PARALLELISM=4`)

**`SUMMARY_BATCH_SIZE`**

- **Description**: Number of episodes to summarize in parallel (episode-level parallelism)
- **Required**: No (defaults to 1)
- **Priority**: Config file → Environment variable → Default
- **Use Cases**: Memory-bound for local providers, Rate-limited for API providers (OpenAI)

**`SUMMARY_CHUNK_PARALLELISM`**

- **Description**: Number of chunks to process in parallel within a single episode (CPU-bound, local providers only)
- **Required**: No (defaults to 1)
- **Priority**: Config file → Environment variable → Default
- **Note**: API providers handle parallelism internally via rate limiting
- **Use Cases**: Multi-core CPUs (`SUMMARY_CHUNK_PARALLELISM=2`), Single-core or memory-limited (`SUMMARY_CHUNK_PARALLELISM=1`)

**`TIMEOUT`**

- **Description**: Request timeout in seconds for HTTP requests
- **Required**: No (defaults to 20 seconds)
- **Minimum Value**: 1 second
- **Priority**: Config file → Environment variable → Default
- **Use Cases**: Slow networks (`TIMEOUT=60`), CI/CD (`TIMEOUT=30`), Fast networks (`TIMEOUT=10`)

**`SUMMARY_DEVICE`**

- **Description**: Device for summarization model execution (CPU, CUDA, [MPS](../guides/GLOSSARY.md#mps) (Apple Metal), or None for auto-detection)
- **Required**: No (defaults to None for auto-detection)
- **Valid Values**: `cpu`, `cuda`, `mps`, or empty string (for None/auto-detect)
- **Priority**: Config file → Environment variable → Default
- **Use Cases**: Docker containers (`SUMMARY_DEVICE=cpu`), CI/CD (`SUMMARY_DEVICE=cpu`), NVIDIA GPU (`SUMMARY_DEVICE=cuda` or auto-detect), Apple Silicon (`SUMMARY_DEVICE=mps` or auto-detect)

**`WHISPER_DEVICE`**

- **Description**: Device for Whisper transcription (CPU, CUDA, MPS, or None for auto-detection)
- **Required**: No (defaults to None for auto-detection)
- **Valid Values**: `cpu`, `cuda`, `mps`, or empty string (for None/auto-detect)
- **Priority**: Config file → Environment variable → Default
- **Use Cases**: Docker containers (`WHISPER_DEVICE=cpu`), CI/CD (`WHISPER_DEVICE=cpu`), NVIDIA GPU (`WHISPER_DEVICE=cuda` or auto-detect), Apple Silicon (`WHISPER_DEVICE=mps` or auto-detect)

**`transcription_device`** (config field and `--transcription-device`, no environment variable)

- **Description**: Device for transcription stage (overrides provider-specific device like `WHISPER_DEVICE`)
- **Required**: No (defaults to None for auto-detection)
- **Valid Values**: `cpu`, `cuda`, `mps`, `auto`, or unset
- **Use Cases**:
  - CPU/GPU mix to regain overlap: `transcription_device: cpu` with `summarization_device: mps` allows concurrent processing
  - Force CPU for transcription: `transcription_device: cpu` (useful when GPU memory is limited)
- **Behavior**: Stage-level device config takes precedence over provider-specific device config. Allows independent device selection per stage.

**`summarization_device`** (config field and `--summarization-device`, no environment variable)

- **Description**: Device for summarization stage (overrides provider-specific device like `SUMMARY_DEVICE`)
- **Required**: No (defaults to None for auto-detection)
- **Valid Values**: `cpu`, `cuda`, `mps`, `auto`, or unset
- **Use Cases**:
  - CPU/GPU mix to regain overlap: `summarization_device: mps` with `transcription_device: cpu` allows concurrent processing
  - Force CPU for summarization: `summarization_device: cpu` (useful when GPU memory is limited)
- **Behavior**: Stage-level device config takes precedence over provider-specific device config. Allows independent device selection per stage.

**`MPS_EXCLUSIVE`**

- **Description**: Serialize GPU work on MPS to prevent memory contention between Whisper transcription and summarization
- **Required**: No (defaults to `true` for safer behavior)
- **Valid Values**: `1`, `true`, `yes`, `on` (enable) or `0`, `false`, `no`, `off` (disable)
- **Priority**: Config file → Environment variable → Default
- **Use Cases**:
  - Apple Silicon with limited GPU memory: `MPS_EXCLUSIVE=1` (default) prevents both models from competing for GPU memory
  - Systems with sufficient GPU memory: `MPS_EXCLUSIVE=0` allows concurrent GPU operations for better throughput
- **Behavior**: When enabled and both transcription and summarization stages use MPS (checked via stage-level device config), transcription completes before summarization starts. I/O operations (downloads, parsing) remain parallel. With CPU/GPU mix (e.g., `transcription_device: cpu`, `summarization_device: mps`), serialization is not needed and overlap is regained.
- **Related**: See [Segfault Mitigation Guide](../guides/SEGFAULT_MITIGATION.md) for MPS stability issues

#### Audio Preprocessing Configuration (RFC-040)

Audio preprocessing optimizes audio files before transcription, reducing file size and improving transcription quality. This is especially useful for API-based transcription providers with file size limits (e.g., OpenAI 25 MB limit).

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `preprocessing_enabled` | `--enable-preprocessing` | `true` | Enable audio preprocessing before transcription. The CLI flag only turns it on; set `preprocessing_enabled: false` in the config file to turn it off. |
| `preprocessing_cache_dir` | `--preprocessing-cache-dir` | `.cache/preprocessing` | Custom cache directory for preprocessed audio |
| `preprocessing_sample_rate` | `--preprocessing-sample-rate` | `16000` | Target sample rate in Hz before MP3 encode (default `16000`; use values FFmpeg accepts for `-ar`, e.g. 8000, 16000, 22050, 44100, 48000) |
| `preprocessing_silence_removal` | `--preprocessing-silence-removal` | `false` | Drop interior silence. **Off by default — it breaks the transcript↔audio timeline** (see below). |
| `preprocessing_silence_threshold` | `--preprocessing-silence-threshold` | `-50dB` | Silence detection threshold for VAD. Only used when `preprocessing_silence_removal` is on. |
| `preprocessing_silence_duration` | `--preprocessing-silence-duration` | `2.0` | Minimum silence duration to remove in seconds. Only used when `preprocessing_silence_removal` is on. |
| `preprocessing_target_loudness` | `--preprocessing-target-loudness` | `-16` | Target loudness in LUFS for normalization |
| `preprocessing_mp3_bitrate_kbps` | `--preprocessing-mp3-bitrate-kbps` | `null` (auto) | MP3 encode bitrate in kbps (`24`–`128`). **Auto** (unset): `64` for local transcription (for example `whisper`), `48` for `openai` / `gemini`. Other cloud STT providers (for example `mistral`, `deepgram`) use the same **auto** rule as Whisper unless you set this field explicitly. **Explicit `24`** is the minimum rung: there are **no further** phase-2 re-encode steps below it; if the file is still too large after re-encode, **`AudioChunker`** splits the file for API transcription (see [Audio Pipeline Guide](../guides/AUDIO_PIPELINE_GUIDE.md)). When the first pass is still over the API budget, `openai` / `gemini` runs extra FFmpeg re-encodes at lower standard rungs until under a target size or that floor. |

**Preprocessing Pipeline**:

1. Converts audio to mono
2. Resamples to configured sample rate (default: 16 kHz)
3. Normalizes loudness to configured target (default: -16 LUFS)
4. Encodes to **MP3** with **`libmp3lame`** at a configurable constant bitrate (default **auto**: `64` kbps for local transcribe, `48` kbps for `openai` / `gemini`; see `preprocessing_mp3_bitrate_kbps`). [ADR-039](../adr/ADR-039-speech-optimized-codec-opus.md) discusses historical Opus exploration; the shipped preprocessor uses **MP3** for broad API compatibility.
5. _(Opt-in, off by default)_ Removes silence using Voice Activity Detection (VAD) — see the timeline warning below.

**The preprocessor is timeline-preserving**

Transcript timestamps are stored against the **original** audio — the player seeks it and the
knowledge graph cites it — but the transcriber only ever sees the **preprocessed** file. Mono,
resampling, loudness normalization and MP3 encoding all keep the duration intact, so the two
timelines agree.

Silence removal does not. Cutting interior pauses shortens the audio the transcriber sees, so every
timestamp after a removed pause lands **early**, and the error accumulates through the episode. Prod
measurements: a 25-minute episode lost 32 s of pauses and drifted **-20 s**; a 1 h 54 m episode lost
401 s and drifted **-162 s**. It is therefore **off by default** and gated behind
`preprocessing_silence_removal`. Only enable it where transcript timestamps are unused.

**Benefits**:

- **File Size Reduction**: Typically 10-25× smaller (50 MB → 2-5 MB)
- **API Compatibility**: Helps keep uploads under the shared **25 MB** post-preprocess ceiling used for **OpenAI** and **Gemini** transcription (constant name in code: `OPENAI_MAX_FILE_SIZE_BYTES`)
- **Cost Savings**: Reduces API costs by processing less audio (30-60% reduction)
- **Performance**: Faster transcription for both local and API providers
- **Caching**: Preprocessed audio is cached to avoid reprocessing

**Requirements**:

- `ffmpeg` must be installed and available in PATH
- If `ffmpeg` is not available, preprocessing is automatically disabled with a warning
- **Malformed FFmpeg output:** `ffmpeg` / `ffprobe` subprocess pipes are decoded as **UTF-8 with replacement**, so malformed multibyte stderr/stdout cannot raise `UnicodeDecodeError` and abort a run. When preprocessing fails and the pipeline **falls back to the original media**, an episode-scoped **`corpus_incidents.jsonl`** row may be written (`stage=preprocessing`, `category=policy`) if **`incident_log_path`** is set (the same file as the incident log under [RSS and multi-feed corpus](#rss-and-multi-feed-corpus)).

**Example** (config file):

```yaml
preprocessing_enabled: true
preprocessing_sample_rate: 16000
preprocessing_silence_removal: false  # keep the transcript↔audio timeline intact
preprocessing_target_loudness: -16
```

**Example** (CLI):

```bash
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --enable-preprocessing \
  --preprocessing-sample-rate 16000
```

#### Transcript Cleaning Configuration

Transcript cleaning removes unwanted content (sponsor blocks, ads, timestamps) from transcripts before summarization. This improves summary quality by ensuring models focus on the core content.

**Cleaning Strategies**:

| Strategy | Description | Use Case |
| -------- | ----------- | -------- |
| `pattern` | Pattern-based cleaning using regex rules | Fast, deterministic, no API costs |
| `llm` | LLM-based semantic cleaning using language models | Highest quality, removes semantic noise |
| `hybrid` | Pattern-based first, then conditional LLM cleaning (the `Config` default) | Best balance of quality and cost |

**What runs in this repository.** The cleaner is chosen through the `transcript_cleaner` stage hook (`src/podcast_scraper/stage_hooks.py`). This repository registers none, and without a registered cleaner the hook returns the pattern-based cleaner **for every strategy**: `llm` and `hybrid` clean with patterns only. The LLM cleaners (`LLMBasedCleaner`, see the length guard below) are an installed extension's, so the `*_cleaning_model` and `*_cleaning_temperature` fields below take effect only with that extension.

**Default Behavior**:

- `transcript_cleaning_strategy` defaults to `hybrid` for every summarization provider; with the extension's cleaners it applies pattern cleaning first and then conditional LLM cleaning, without them it is pattern cleaning.

**Configuration Fields**:

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `transcript_cleaning_strategy` | `--transcript-cleaning-strategy` | `hybrid` | Cleaning strategy: `pattern`, `llm`, or `hybrid` (applies to LLM summarization providers). |
| `llm_pipeline_mode` | N/A | `staged` | How the LLM calls are grouped. `staged`: separate clean, summarize, GI and KG calls. `bundled`: one structured completion for clean + summary + bullets when the provider implements `summarize_bundled` (OpenAI, Anthropic, Gemini), with automatic fallback to staged on failure. `mega_bundled`: one call for summary, bullets, insights, topics and entities; falls back to `staged` on a parse failure. `extraction_bundled`: two calls, the summary alone plus one bundled call for insights, topics and entities. Config file only. |
| `llm_bundled_max_output_tokens` | N/A | `16384` | Max completion tokens for bundled clean+summary+bullets (large default because JSON includes full `cleaned_text`). Config file only. |
| `openai_cleaning_model` | `--openai-cleaning-model` | `gpt-4o-mini` | OpenAI model for cleaning (cheaper than summary model) |
| `openai_cleaning_temperature` | `--openai-cleaning-temperature` | `0.2` | Temperature for OpenAI cleaning (lower = more deterministic) |
| `gemini_cleaning_model` | `--gemini-cleaning-model` | `gemini-2.5-flash-lite` | Gemini model for cleaning (cheaper than summary model) |
| `gemini_cleaning_temperature` | `--gemini-cleaning-temperature` | `0.4` | Temperature for Gemini cleaning (lower = more deterministic) |
| `anthropic_cleaning_model` | `--anthropic-cleaning-model` | `claude-haiku-4-5` | Anthropic model for cleaning (cheaper than summary model) |
| `anthropic_cleaning_temperature` | `--anthropic-cleaning-temperature` | `0.4` | Temperature for Anthropic cleaning (lower = more deterministic) |
| `mistral_cleaning_model` | `--mistral-cleaning-model` | `mistral-small` | Mistral model for cleaning (cheaper than summary model) |
| `mistral_cleaning_temperature` | `--mistral-cleaning-temperature` | `0.2` | Temperature for Mistral cleaning (lower = more deterministic) |
| `deepseek_cleaning_model` | `--deepseek-cleaning-model` | `deepseek-chat` | DeepSeek model for cleaning (cheaper than summary model) |
| `deepseek_cleaning_temperature` | `--deepseek-cleaning-temperature` | `0.2` | Temperature for DeepSeek cleaning (lower = more deterministic) |
| `grok_cleaning_model` | `--grok-cleaning-model` | `grok-4.3` | Grok model for cleaning |
| `grok_cleaning_temperature` | `--grok-cleaning-temperature` | `0.2` | Temperature for Grok cleaning (lower = more deterministic) |
| `ollama_cleaning_model` | `--ollama-cleaning-model` | `llama3.1:8b` | Ollama model for cleaning (smaller/faster than summary model) |
| `ollama_cleaning_temperature` | `--ollama-cleaning-temperature` | `0.2` | Temperature for Ollama cleaning (lower = more deterministic) |

**Provider-Specific Cleaning Models**:

Each LLM provider can use a different model for cleaning (typically cheaper/faster than summarization):

- **OpenAI**: `openai_cleaning_model` (defaults to `gpt-4o-mini`, `DEFAULT_OPENAI_CLEANING_MODEL` in `config_constants.py`)
- **Gemini**: `gemini_cleaning_model` (defaults to `gemini-2.5-flash-lite`)
- **Anthropic**: `anthropic_cleaning_model` (defaults to `claude-haiku-4-5`)
- **Mistral**: `mistral_cleaning_model` (defaults to `mistral-small`)
- **DeepSeek**: `deepseek_cleaning_model` (defaults to `deepseek-chat`)
- **Grok**: `grok_cleaning_model` (defaults to `grok-4.3`)
- **Ollama**: `ollama_cleaning_model` (defaults to `llama3.1:8b`)

**Example** (config file with hybrid cleaning):

```yaml
summary_provider: openai
transcript_cleaning_strategy: hybrid  # Pattern + conditional LLM
openai_cleaning_model: gpt-4o-mini    # Cheaper model for cleaning
openai_cleaning_temperature: 0.2      # Lower temp for deterministic cleaning
```

**Example** (CLI with OpenAI):

```bash
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --summary-provider openai \
  --transcript-cleaning-strategy hybrid \
  --openai-cleaning-model gpt-4o-mini \
  --openai-cleaning-temperature 0.2
```

**Example** (CLI with Gemini):

```bash
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --summary-provider gemini \
  --transcript-cleaning-strategy hybrid \
  --gemini-cleaning-model gemini-2.5-flash-lite \
  --gemini-cleaning-temperature 0.2
```

**Example** (CLI with Anthropic):

```bash
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --summary-provider anthropic \
  --transcript-cleaning-strategy hybrid \
  --anthropic-cleaning-model claude-haiku-4-5 \
  --anthropic-cleaning-temperature 0.2
```

**Example** (pattern-only for ML provider):

```yaml
summary_provider: transformers
transcript_cleaning_strategy: pattern  # Pattern-based only (ML doesn't support LLM cleaning)
```

<a id="llm-cleaning-length-guard"></a>

**LLM cleaning length guard:** When `transcript_cleaning_strategy` is `llm` or the LLM stage of `hybrid`, `LLMBasedCleaner` (provided by an installed extension) compares the LLM output to the **pattern-cleaned** transcript (not the raw file). If the pattern-cleaned string is at least **2000** characters and the stripped LLM output length divided by that length is **strictly below 0.20** (20%), the pipeline **discards the LLM output** and keeps the pattern-cleaned text. A **warning** is logged (`LLM cleaning shortened transcript excessively (output/input length ratio=…)`). At **debug** log level, the same decision also logs input length, output length, ratio, and threshold.

This guard targets model **collapse** (a short unrelated paragraph instead of a full cleaned transcript). It is a **hard cliff**: for example, ratio **0.179** is rejected and **0.20** is accepted, so dense shows that legitimately remove most boilerplate can still fall slightly below 20% and trigger fallback. Mitigations without code changes: use **`pattern`** only for those feeds, or try a different **`{provider}_cleaning_model`** / temperature. There are **no** YAML knobs for the 2000 / 0.20 constants in the current release.

**Note**: LLM-based cleaning runs when the selected `cleaning_processor` uses LLM calls (`llm` or `hybrid` strategy with an LLM provider). **`transformers`** summarization uses pattern-oriented cleaning in typical setups.

**Note**: Preprocessing happens at the pipeline level before any transcription provider receives the audio. All providers (Whisper, OpenAI, future providers) benefit from optimized audio.

#### Knowledge Graph (KG)

| Field | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `generate_kg` | `--generate-kg` | `false` | Write per-episode `*.kg.json` during metadata generation. Requires `generate_metadata=true`. Separate from GIL. See [Knowledge Graph Guide](../guides/KNOWLEDGE_GRAPH_GUIDE.md). |
| `kg_extraction_source` | `--kg-extraction-source` | `provider` | `provider` (LLM `extract_kg_graph` on the cleaned transcript; see `kg_extraction_provider`; default uses `summary_provider`; ML backends no-op) or `metadata_only` (episode plus pipeline hosts/guests only, no LLM call, no summary topics). The older `stub` and `summary_bullets` values are gone (`summary_bullets` was removed). |
| `kg_extraction_provider` | `--kg-extraction-provider` | (none) | Which summarization backend runs KG LLM calls (`extract_kg_graph`). Unset means same as `summary_provider`. Ignored for `kg_extraction_source: metadata_only`. See [KG guide § KG LLM provider vs summary](../guides/KNOWLEDGE_GRAPH_GUIDE.md#kg-llm-provider-vs-summary-provider). |
| `kg_max_topics` | `--kg-max-topics` | `20` | Max topic nodes from provider extraction (1--20; `20` is the hard cap). Also sizes the reply budget of the KG call (`kg_response_tokens` in `kg/llm_extract.py`), so lowering it frees room for the transcript. |
| `kg_max_entities` | `--kg-max-entities` | `15` | Max entity nodes from provider extraction (1--50). Also sizes the KG reply budget, like `kg_max_topics`. |
| `kg_extraction_use_ner_prepass` | N/A | `true` | Run spaCy NER on the cleaned transcript before the LLM call and seed the prompt with PERSON and ORG candidates. The LLM still decides the final entity list. Needs `ner_model` and `speaker_detector_provider: spacy`; set `false` where spaCy is not installed, so the choice is explicit. |
| `kg_extraction_model` | `--kg-extraction-model` | (none) | Optional model override for KG LLM calls; else summary model. |
| `kg_merge_pipeline_entities` | `--no-kg-merge-pipeline-entities` | `true` | Merge hosts/guests after provider extraction (dedup vs existing entities by **entity_kind + name**); disable with flag. |

**Shallow v1 decisions (KG):** Extraction vs ML, entity roll-up limits, CLI surface (no `kg query` IR), and Postgres deferral are summarized in [KNOWLEDGE_GRAPH_GUIDE § Recorded product decisions (v1, KG shallow)](../guides/KNOWLEDGE_GRAPH_GUIDE.md#recorded-product-decisions-v1-kg).

#### Grounded Insights (GIL)

GI is a stage an installed extension provides. These fields are `Config` fields of this repository (they validate, merge with profiles and reach the extension), but this repository without an extension writes no `*.gi.json`: with `generate_gi: true` and no extension, the episode-insights hook answers nothing. The key `gi_insight_source` and the `--gi-insight-source` flag are not fields of this repository's `Config`; an installed extension declares such keys itself ([ADR-182](../adr/ADR-182-extension-owned-configuration.md)).

| Field | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `generate_gi` | `--generate-gi` | `false` | Write per-episode `*.gi.json` during metadata generation. Requires `generate_metadata=true`. |
| `backfill_transcript_segments` | `--backfill-transcript-segments` | `false` | With `generate_gi`: when `skip_existing` would skip Whisper output because only a `.txt` exists under `transcripts/`, re-transcribe if sibling `.segments.json` is missing (GI quote **`timestamp_*_ms`**; **`speaker_id`** only when segments later include speaker labels). Also requires the sidecar for `append` completeness when both flags are on. Does not change every transcript write path (e.g. direct RSS transcript saves use separate skip rules; see [Development Guide](../guides/DEVELOPMENT_GUIDE.md#transcript-hash-cache-json)). |
| `gi_max_insights` | `--gi-max-insights` | `50` | Max insights (range `1`–`200`; hard cap not a target). |
| `gi_require_grounding` | (config) | `true` | When true, run QA/[NLI](../guides/GLOSSARY.md#nli) (or provider evidence) to attach quotes; when false, insights without evidence stack. |
| `gi_fail_on_missing_grounding` | (config) | `false` | When true with `gi_require_grounding`, raise `GILGroundingUnsatisfiedError` if an episode ends with zero grounded quotes (strict CI). |
| `gi_evidence_extract_retries` | (config) | `1` | Provider `extract_quotes` only: extra attempts when the first returns no candidates (hint appended to insight text). NLI still uses the original insight. Range `0`–`5`. |
| `gi_qa_score_min` | (config) | `0.3` | Minimum extractive QA confidence to keep a quote candidate (local QA or `extract_quotes` `qa_score`). Range `0`–`1`. |
| `gi_nli_entailment_min` | (config) | `0.5` | Minimum NLI entailment probability to attach a `SUPPORTED_BY` quote. Range `0`–`1`. |
| `gi_qa_window_chars` | (config) | `1800` | Local GIL QA: when &gt; `0` and transcript is longer, scan overlapping windows of this size (characters) and take the best QA span. `0` = one QA call on the full transcript. |
| `gi_qa_window_overlap_chars` | (config) | `300` | Overlap between QA windows; must be **&lt;** `gi_qa_window_chars` when windowing is enabled. |
| `gi_qa_model` | (config) | (see `config_constants`) | HuggingFace / registry id for extractive QA (`transformers` evidence). |
| `gi_nli_model` | (config) | (see `config_constants`) | CrossEncoder NLI model id for local entailment. |
| `gi_embedding_model` | (config) | (see `config_constants`) | Sentence-transformers embedding model used when GIL evidence stack preloads embeddings. |
| `gi_value_gate_enabled` | (config) | `true` | After extraction, drop insights that carry no real knowledge. A broken gate keeps every insight (fail-open). |
| `gi_value_gate_min_tier` | (config) | `2` | Lowest insight tier the gate keeps (0--3): `3` keeps core insights only, `2` core plus useful, `1` also minor points, `0` turns filtering off. |
| `gi_value_gate_provider` | (config) | `None` | Provider that grades insights for the gate. `None` lets the extraction provider grade its own output; pin one provider to filter every run with the same strictness. |
| `gi_value_gate_model` | (config) | `None` | Model the grading provider uses. Pin it: without it the judge uses the provider's default model, and a retired default makes every grading call fail, so the gate lets everything through. |
| `gi_insight_chunk_chars` | (config) | `30000` | Extract insights in passes of about this many characters (0--200000); `0` turns chunking off. Transcripts under 40,000 characters are never chunked. |
| `gi_insight_dedupe_threshold` | (config) | `0.75` | Cosine similarity above which an insight from a later chunk counts as restating one already kept (0.0--1.0). |
| `gi_insight_temperature` | (config) | `None` | Sampling temperature for insight extraction only (0.0--2.0). `None` uses the provider's general temperature. |
| `gi_insight_prompt_version` | (config) | `v2` | Which insight-extraction prompt to render. |
| `gil_evidence_quote_mode` | (config) | `bundled` | `bundled`: one quote-extraction call across insights when the provider supports it, falling back to `staged` for that episode on a failure. `staged`: one call per insight. |
| `gil_evidence_nli_mode` | (config) | `bundled` | `bundled`: entailment pairs scored in chunked calls, with a per-pair fallback for pairs the call does not score. `staged`: one call per (insight, quote) pair. |
| `gil_evidence_quote_bundle_chunk` | (config) | `8` | Insights per bundled quote-extraction call (1--100). |

**Config file and the CLI:** For `python -m podcast_scraper.cli --config <file.yaml>`, validated YAML is merged into argparse defaults, then `cli._build_config()` rebuilds `Config`. GIL tuning keys (thresholds, `gi_qa_model`, `gi_nli_model`, `gi_embedding_model`, `extractive_qa_device`, `nli_device`, window sizes, retries, `gi_require_grounding`, etc.) must be **copied in `_build_config`**; otherwise file values are dropped and model defaults apply. If you add new `Config` fields for GIL, extend that forward list in `cli.py`.

`gi.json` **model_version** is not a separate config field.

Local entailment (`entailment_provider: transformers`) requires **`sentence-transformers`** (install **`pip install -e ".[ml]"`**). The pipeline validates this at startup when `generate_gi` and `gi_require_grounding` are true.

#### Grounded Insights (GIL) evidence providers

When `generate_gi` is true and `gi_require_grounding` is true, GIL uses a configurable evidence stack for quote extraction (QA) and entailment (NLI). Same backends as `summary_provider`.

| Field | CLI Flag | Default | Description |
| ------- | ---------- | --------- | ------------- |
| `quote_extraction_provider` | `--quote-extraction-provider` | `transformers` | Provider for GIL quote extraction (QA). Options in config: transformers, openai, gemini, grok, mistral, deepseek, anthropic, ollama, vllm, litellm, qwen, groq. The CLI flag accepts the first eight (through `ollama`). |
| `entailment_provider` | `--entailment-provider` | `transformers` | Provider for GIL entailment (NLI). Same options as quote_extraction_provider. |
| `gil_evidence_match_summary_provider` | N/A | `true` | When `generate_gi` is true: if `summary_provider` is an API LLM and both evidence fields are still default `transformers`, align them to `summary_provider` so grounding matches the summary backend. Set `false` to keep local QA + NLI with API summaries. |

**GIL evidence × provider (parity):** All backends in the `quote_extraction_provider` / `entailment_provider` enums implement `extract_quotes` and `score_entailment`. ML backends use local QA + NLI; LLM backends use chat-style calls.

When `summary_provider` is an API but either evidence field remains `transformers` (after your overrides), the CLI emits a **WARNING** at config log time about **`.[ml]`** / **sentence-transformers** so mixed setups are visible.

If either is set to an LLM (e.g. openai, anthropic), the corresponding API key must be set.

#### Live pipeline monitor (RFC-065)

| Field | CLI Flag | Default | Description |
| ----- | -------- | ------- | ----------- |
| `monitor` | `--monitor` | `false` | Spawn a subprocess that shows live **RSS**, **CPU%**, and pipeline **stage** (reads/writes **`.pipeline_status.json`** under the effective output directory). Uses **psutil** + **rich** (core deps). See [Live Pipeline Monitor Guide](../guides/LIVE_PIPELINE_MONITOR.md) and [RFC-065](../rfc/RFC-065-live-pipeline-monitor.md). |
| _(environment)_ | — | — | **`PODCAST_SCRAPER_MONITOR_FILE_LOG`**: when set to a truthy value (`1`, `true`, `yes`), the monitor subprocess **always** appends ticks to **`.monitor.log`** instead of using **`rich.Live`** on stderr, even when stderr is a TTY. The profile-freezing script (provided by an installed extension) sets this for the measured run when the monitor is enabled, so `.monitor.log` can be archived next to frozen profiles. |
| `memray` | `--memray` | `false` | Re-exec the CLI or service under **memray** for heap profiling (optional extra **`.[monitor]`**). Sets **`PODCAST_SCRAPER_MEMRAY_ACTIVE=1`** in the child to avoid re-exec loops. |
| `memray_output` | `--memray-output` | _(derived)_ | Memray capture **`.bin`** path. Default: **`<output_dir>/debug/memray_<timestamp>.bin`**, or **`./debug/...`** when `output_dir` is unset (service: cwd-based default). |

#### Logging & Operational Configuration

**`json_logs`**

- **Description**: Output structured JSON logs for monitoring/alerting systems (ELK, Splunk, CloudWatch)
- **CLI Flag**: `--json-logs`
- **Default**: `false`
- **Type**: `bool`
- **Use Cases**: Production logging with log aggregation, Monitoring and alerting systems, Structured log analysis

- **Example**:

  ```yaml
  json_logs: true
  ```

  ```bash
  python3 -m podcast_scraper.cli https://example.com/feed.xml --json-logs
  ```

**`fail_fast`**

- **Description**: Stop pipeline on first episode failure
- **CLI Flag**: `--fail-fast`
- **Default**: `false`
- **Type**: `bool`
- **Use Cases**: Development/debugging, CI/CD pipelines where early failure is preferred, Testing failure scenarios

- **Example**:

  ```yaml
  fail_fast: true
  ```

  ```bash
  python3 -m podcast_scraper.cli https://example.com/feed.xml --fail-fast
  ```

**`max_failures`**

- **Description**: Stop pipeline after N episode failures. `None` means no limit.
- **CLI Flag**: `--max-failures N`
- **Default**: `None` (no limit)
- **Type**: `Optional[int]`
- **Use Cases**: Production runs with failure tolerance, Batch processing with quality gates, Preventing cascading failures

- **Example**:

  ```yaml
  max_failures: 5
  ```

  ```bash
  python3 -m podcast_scraper.cli https://example.com/feed.xml --max-failures 5
  ```

**`transcription_timeout`**

- **Description**: Timeout in seconds for transcription operations. `None` means no timeout.
- **CLI Flag**: Not available (config file only)
- **Default**: `1800` (30 minutes)
- **Type**: `Optional[int]`
- **Use Cases**: Preventing hung transcription operations, Production reliability, Long-running episode handling

- **Example**:

  ```yaml
  transcription_timeout: 3600  # 1 hour
  ```

**`summarization_timeout`**

- **Description**: Timeout in seconds for summarization operations. `None` means no timeout. Sized to outlast typical provider 503 spikes.
- **CLI Flag**: Not available (config file only)
- **Default**: `1200` (20 minutes)
- **Type**: `Optional[int]`
- **Use Cases**: Preventing hung summarization operations, Production reliability, Long transcript handling

- **Example**:

  ```yaml
  summarization_timeout: 1800  # 30 minutes
  ```

**`transcription_queue_size`**

- **Description**: Maximum size of the transcription job queue. When the queue is full, downloads will block until space is available (backpressure). Prevents unbounded memory growth when downloads outpace transcription processing.
- **CLI Flag**: Not available (config file only)
- **Default**: `50`
- **Type**: `int` (minimum: 1)
- **Use Cases**:
  - Preventing memory issues when downloads complete faster than transcription
  - Controlling memory usage for large batch processing
  - Providing backpressure to balance download and transcription stages
- **Technical Details**:
  - Uses Python's `queue.Queue` with `maxsize` parameter
  - When queue is full, `transcription_jobs.put()` blocks until space is available
  - Transcription stage uses `queue.get()` with timeout for efficient polling
  - Queue is thread-safe and replaces the previous list-based approach

- **Example**:

  ```yaml
  transcription_queue_size: 50  # Default: allow up to 50 jobs in queue
  ```

  ```yaml
  transcription_queue_size: 10  # Smaller queue for memory-constrained environments
  ```

  ```yaml
  transcription_queue_size: 100  # Larger queue for high-throughput scenarios
  ```

**`summary_2nd_pass_distill`**

- **Description**: Enable optional 2nd-pass distillation with faithfulness prompt. When enabled, applies an additional distillation pass with a prompt that guides the model to be faithful to the source and reduce hallucinations. Only effective with OpenAI provider (BART/LED models don't use prompts effectively).
- **CLI Flag**: `--summary-2nd-pass-distill`
- **Default**: `false`
- **Type**: `bool`
- **Use Cases**:
  - Hallucination-prone summaries that need additional faithfulness checking
  - Production environments where summary quality is critical
  - Episodes with complex entity relationships that may cause model confusion
- **Note**: This is an optional enhancement that adds processing time. Use when the regular distill phase and the faithfulness checks indicate potential hallucinations.

- **Example**:

  ```yaml
  summary_2nd_pass_distill: true
  ```

  ```bash
  python3 -m podcast_scraper.cli https://example.com/feed.xml --summary-2nd-pass-distill
  ```

#### ML Library Configuration (Advanced)

**`HF_HUB_DISABLE_PROGRESS_BARS`**

- **Description**: Disable Hugging Face Hub progress bars to suppress misleading "Downloading" messages when loading models from cache
- **Required**: No (defaults to "1" - disabled, set programmatically)
- **Valid Values**: `"1"` (disabled) or `"0"` (enabled)
- **Priority**: System environment → `.env` file → Programmatic default
- **Use Cases**: Cleaner output when models are cached, Suppress progress bars in production logs
- **Note**: This is set automatically by the application, but can be overridden in `.env` file or system environment

**`OMP_NUM_THREADS`**

- **Description**: Number of OpenMP threads used by PyTorch for CPU operations
- **Required**: No (not set by default - uses all available CPU cores)
- **Valid Values**: Positive integer (e.g., `"1"`, `"4"`, `"8"`)
- **Priority**: System environment → `.env` file → Not set (full CPU utilization)
- **Use Cases**: Docker containers with limited resources, Memory-constrained environments, Performance tuning
- **Note**: Only set this if you want to limit CPU usage. By default, all CPU cores are used for best performance.

**`MKL_NUM_THREADS`**

- **Description**: Number of Intel MKL threads used by PyTorch (if MKL is available)
- **Required**: No (not set by default - uses all available CPU cores)
- **Valid Values**: Positive integer (e.g., `"1"`, `"4"`, `"8"`)
- **Priority**: System environment → `.env` file → Not set (full CPU utilization)
- **Use Cases**: Docker containers with limited resources, Memory-constrained environments, Performance tuning
- **Note**: Only set this if you want to limit CPU usage. By default, all CPU cores are used for best performance.

**`TORCH_NUM_THREADS`**

- **Description**: Number of CPU threads used by PyTorch
- **Required**: No (not set by default - uses all available CPU cores)
- **Valid Values**: Positive integer (e.g., `"1"`, `"4"`, `"8"`)
- **Priority**: System environment → `.env` file → Not set (full CPU utilization)
- **Use Cases**: Docker containers with limited resources, Memory-constrained environments, Performance tuning
- **Note**: Only set this if you want to limit CPU usage. By default, all CPU cores are used for best performance.

#### Database (app state)

App state lives in Postgres ([ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md)).
These variables are read once per process. `podcast_scraper db --help` lists the commands
(`upgrade`, `status`, `import`).

- **`PODCAST_DATABASE_URL`**: read-write database URL. Required wherever app state is used.
- **`PODCAST_DATABASE_RO_URL`**: optional read-only URL; defaults to `PODCAST_DATABASE_URL`.
- **`PODCAST_DB_PLANE`**: `player` (default) or `operator`, the schema this process serves.
- **`CL_RELEASE`**: the infra release id of the deploy. Served as `release` on `GET /api/version`
  and written to `schema_history.release` by `db upgrade`. When unset, `db upgrade` records
  `PODCAST_RELEASE` instead and says so in `release_source`.
- **`PODCAST_RELEASE`**: the public image ref the container runs (`sha-<7>`). Served as
  `image_release`. Also the Sentry/trace `service.version`.
- **`PODCAST_VERSION_FILE`**: where the image's build record is read from (default
  `/app/VERSION.json`, written at build from `--build-arg GIT_SHA` and `BUILD_TIME`). Without
  the file, `git_sha` falls back to `PODCAST_GIT_SHA`, then null.
- **`PODCAST_TEST_DATABASE_URL`**: tests only. `make test-db-up` starts a local `postgres:18` and
  prints the URL to export; each pytest process creates its own database on that server.

`make serve-api` (and `make serve`) runs the API through
`scripts/tools/dev_db.py`, which needs no docker. It starts a dev PostgreSQL for the checkout,
migrates both planes, loads the dev fixtures once, and stops the server when the API stops. With
`PODCAST_DATABASE_URL` set it uses that database as is: migrated, no fixtures, never started or
stopped. The test database is no longer picked up implicitly; export its URL as
`PODCAST_DATABASE_URL` to serve against it.

- **`PODCAST_DEV_DB`**: `embedded` (default) runs PostgreSQL 18.6 from the `[dev]` extra's
  `embedded-postgres` wheel; `native` runs your own, with `initdb` and `pg_ctl` on `PATH`. Both
  listen on a Unix socket only, never on a TCP port.
- **`PODCAST_DEV_DB_BIN`**: with `native`, the directory holding `initdb` and `pg_ctl`.
- **`PODCAST_DEV_DB_DIR`**: where the data lives (default `.devdata/postgres`, ignored by git);
  `embedded` and `native` keep separate clusters there. Delete it to start over.
- **`PODCAST_DEV_DB_FIXTURES`**: the app-state files imported (`db import --from-files`, player
  plane) the first time a data dir is used. Default: the viewer validation corpus's `.app` (10
  users, the dev seed roster among them, preferences, 1,255 graph events); `0` loads none.

`db upgrade` appends one row per revision it applied to `<plane>.schema_history` (`revision`,
`applied_at`, `release`, `release_source`, `duration_ms`), in the upgrade's transaction. A run that
applies nothing writes nothing, and `db upgrade --sql` prints the table's DDL but no rows.
`db status --plane P` prints the current and head revision and the last five history rows; it
exits 2 when the plane is behind. `GET /api/version` reports the same facts over HTTP
(`database.schema_at_head`; revisions for an admin), and with `PODCAST_METRICS_ENABLED` the
`/metrics` endpoint carries `podcast_build_info{component,version,git_sha,release}` and
`podcast_db_schema_info{plane,revision,at_head}`. The revision both serve is the `database` health
probe's last read (every 10 s, a plain SELECT of `alembic_version`), so a scrape reads nothing.
The same endpoint carries the health contract's `health_component_up{system,component}` (1 up,
0.5 degraded, 0 down; absent while unknown) and `health_capability_ready{system,capability}`,
from the probes `GET /api/health/ready` serves.

### Usage Examples

#### macOS / Linux

**Set for current session**:

```bash
export OPENAI_API_KEY=sk-your-key-here
python3 -m podcast_scraper https://example.com/feed.xml
```

**Inline execution**:

```bash
OPENAI_API_KEY=sk-your-key-here python3 -m podcast_scraper https://example.com/feed.xml
```

**Using .env file**:

```bash
# Create .env file in project root
echo "OPENAI_API_KEY=sk-your-key-here" > .env
python3 -m podcast_scraper https://example.com/feed.xml
```

## Docker

**Using environment variable**:

```bash
docker run -e OPENAI_API_KEY=sk-your-key-here podcast-scraper https://example.com/feed.xml
```

**Using .env file**:

```bash
# Create .env file at the repo root (gitignored)
echo "OPENAI_API_KEY=sk-your-key-here" > .env

# `make stack-test-up` sources .env so OPENAI_API_KEY / GEMINI_API_KEY
# / etc. propagate through Compose into the API container and any
# pipeline containers the API spawns. Compose also reads .env directly
# for `${VAR:-}` substitution in compose/docker-compose.stack.yml.
```

## .env File Setup

### Creating .env File

1. **Copy example template** (if available):

   ```bash
   cp config/examples/.env.example .env
   ```

2. **Create `.env` file** in project root:

   ```bash
   # .env
   OPENAI_API_KEY=sk-your-actual-api-key-here
   ```

3. **Verify `.env` is in `.gitignore`**:

   ```bash
   # .gitignore should contain:
   .env
   .env.local
   .env.*.local
   ```

### .env File Location

The `.env` file is automatically loaded from:

1. **Project root** (where `config.py` is located): `{project_root}/.env`
2. **Current working directory**: `{cwd}/.env`

The first existing file is used. Project root takes precedence.

#### .env File Format

```bash
# .env file format
# Comments start with #
# Empty lines are ignored
# No spaces around = sign

# OpenAI API Configuration
OPENAI_API_KEY=sk-your-actual-api-key-here

# Optional: Add other variables here
# LOG_LEVEL=DEBUG  # Valid: DEBUG, INFO, WARNING, ERROR, CRITICAL

# Performance Configuration (optional)
# WORKERS=4
# TRANSCRIPTION_PARALLELISM=3
# PROCESSING_PARALLELISM=4
# SUMMARY_BATCH_SIZE=3
# SUMMARY_CHUNK_PARALLELISM=2
# TIMEOUT=60

# Device Configuration
# SUMMARY_DEVICE=cpu
# WHISPER_DEVICE=mps  # For Apple Silicon GPU acceleration
# MPS_EXCLUSIVE=1  # Serialize GPU work to prevent memory contention (default: true)

# ML Library Configuration (Advanced)
# HF_HUB_DISABLE_PROGRESS_BARS=1  # Disable progress bars (default: 1)
# OMP_NUM_THREADS=4  # Limit OpenMP threads
# MKL_NUM_THREADS=4  # Limit MKL threads
# TORCH_NUM_THREADS=4  # Limit PyTorch threads
```

## Best Practices

- **Add `.env` to `.gitignore`** (never commit secrets)
- **Use `config/examples/.env.example` as template** (without real values)
- **Use environment variables in production** (more secure than files)
- **Rotate API keys regularly**
- **Use separate keys for development/production**

## DON'T

- **Never commit `.env` files** with real API keys
- **Never hardcode API keys** in source code
- **Never log API keys** (they're automatically excluded from logs)
- **Never share API keys** in public repositories or chat

### Troubleshooting

#### Environment Variable Not Found

**Problem**: `OPENAI_API_KEY` not found when using OpenAI providers.

**Solutions**:

1. **Check variable name**: Must be exactly `OPENAI_API_KEY` (case-sensitive)
2. **Check `.env` file location**: Should be in project root or current directory
3. **Check `.env` file format**: No spaces around `=`, no quotes needed
4. **Reload shell**: Restart terminal/IDE after setting environment variables
5. **Verify loading**: Check that `python-dotenv` is installed (`pip install python-dotenv`)

**Debug**:

```python
import os
api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    print("API key is set (length: {})".format(len(api_key)))  # Don't print the actual key
else:
    print("API key is not set")
```

## RSS and multi-feed corpus

**Conceptual overview** (fetch, parse, selection, multi-feed layout): [RSS and feed ingestion guide](../guides/RSS_GUIDE.md).

You can target **one** feed with `rss` (string) or **multiple** feeds with **`feeds`** or **`rss_urls`** (YAML list of URL strings). Both list keys normalize to the same internal field (`rss_urls`).

**Soft failures and exit semantics:** **`multi_feed_strict`** defaults to **`false`** (lenient). On multi-feed runs, when it is **false**, **`service.run()`** / the CLI report **`success=True`** (and leave **`error`** empty) **only if** every feed that failed was classified as a **soft** failure (RSS fetch/parse `ValueError`, `UnicodeDecodeError` from FFmpeg capture, Whisper **413** / content size messages). Aggregated soft-failure text is then on **`ServiceResult.soft_failures`**. **`corpus_run_summary.json`** still sets **`overall_ok`** to false when any feed failed. Set **`multi_feed_strict: true`** (or CLI **`--multi-feed-strict`**) for **strict** CI: any feed failure yields **`success=False`** / non-zero exit even when failures are soft-classified. Independent of `multi_feed_strict`, the CLI exits `1` when a batch-end hook reports failure (the refresh that follows a finalized multi-feed batch) and when the corpus index build fails; the corpus run summary is written first.

**Incident log:** Optional config field **`incident_log_path`** points at **`corpus_incidents.jsonl`** (append-only JSONL: scope, category, message, feed URL, optional episode id/index). When unset, **`run_pipeline`** defaults to **`<effective_output_dir>/corpus_incidents.jsonl`**. Multi-feed **`service.run`** and the CLI set the default to **`<corpus_parent>/corpus_incidents.jsonl`** so every feed appends to one corpus-level file unless you override **`incident_log_path`** in YAML. Episode-level rows include predictable skips (oversize / payload limit after preprocessing), **preprocessing fallback** after ffmpeg failure, and hard transcription errors.

**Parked episodes:** **`transcription_park_after_failures`** (default **2**, **0** turns it off)
parks an episode after that many counted transcription failures; later batches skip it before
download until it is released with **`parked-episodes --release`**. A failure counts once per
multi-feed batch and only when another episode in that batch transcribed, so an endpoint outage
parks nothing. State is the **`parked_items`** rows when the process has a corpus database URL
for the pipeline (**`PODCAST_DATABASE_PIPELINE_RW_URL`**), else
**`parked_episodes.json`** beside **`corpus_incidents.jsonl`**. See
[CLI: parked episodes](CLI.md#parked-episodes-parked-episodes).

**Deprecated key (file and dict validation only):** In YAML/JSON (and in dicts passed to **`Config.model_validate`**), **`multi_feed_soft_fail_exit_zero`** is still accepted and mapped to **`multi_feed_strict = not`** that boolean. Do not set both **`multi_feed_strict`** and the deprecated key. There is **no** environment variable for this flag; use YAML, JSON, or **`Config(multi_feed_strict=...)`**. **`Config(multi_feed_soft_fail_exit_zero=...)`** is **not** supported as a keyword argument because the legacy name is not a field on the model (**`extra=forbid`**).

**Rules:**

- **Two or more feeds** require an explicit **`output_dir`** (corpus parent). The CLI and service run **one full pipeline per feed**; each feed’s artifacts live under:

  ```text
  <output_dir>/feeds/rss_<host>_<hash>/
  ```

  (stable per-feed workspace name derived from the feed URL.)

- **Single feed** keeps the existing behavior: `output_dir` can default from env; the pipeline root is typically `output_dir` itself (no `feeds/` segment for the lone feed).

**Unified discovery and batch metadata:** With **`vector_search: true`**, per-feed runs skip automatic indexing and a **single** vector index is built under **`<output_dir>/search`** after the batch. Semantic **`index`**, **`search`** (and the extension's **`gi explore --topic`**, where installed) and the viewer should use the **same corpus parent** path. The batch also writes **`corpus_manifest.json`**, **`corpus_run_summary.json`**, and a structured log line; inspect with **`corpus-status`**. Advanced: **`skip_auto_vector_index`** (default `false`) suppresses finalize-time indexing when you need to call **`index_corpus`** yourself. The index is built from the corpus database rows only: without **`PODCAST_DATABASE_PIPELINE_RW_URL`** (the URL of the database role the pipeline writes with) the build raises `NoCorpusDatabase` and the pipeline fails rather than skipping the index.

**Hybrid retrieval config (RFC-090).** The hybrid search backend is configured **separately** in **`config/search.yaml`** (not the pipeline `Config` above): **`router.mode`** (`rules` | `ml`). When a two-tier LanceDB index exists at **`<corpus>/search/lance_index`**, `GET /api/search` and `python -m podcast_scraper.cli search` route through hybrid (BM25 + dense + RRF, compounds); when no usable index is present they report `no_index` (FAISS was retired, [ADR-099](../adr/ADR-099-lancedb-first-single-index-search.md); there is no fallback). Build the index with **`make index-two-tier`** (from the corpus database rows; needs **`PODCAST_DATABASE_PIPELINE_RW_URL`**); derive relational edges with **`make enrich-relational-edges`**, a target of the extension's Makefile. See [Semantic Search Guide — Hybrid retrieval](../guides/SEMANTIC_SEARCH_GUIDE.md#hybrid-retrieval-rfc-090).

**Interim search maintenance checkpoints:** During long runs, orchestration can trigger best-effort interim
indexing/topic clustering before finalize. Optional fields:

- **`interim_index_checkpoint_every_episodes`**: successful-episode cadence for interim vector indexing.
- **`interim_topic_cluster_checkpoint_every_episodes`**: successful-episode cadence for interim topic
  clustering.

Semantics for both fields:

- **unset**: use orchestration defaults (index `25`, topic clusters `100`)
- **positive integer**: enable interim checkpoints at that cadence
- **`0`**: disable interim checkpointing for that stage

Guidance:

- Dev/debug: index `1-10`, topic clusters `25-100`
- Prod/slow runs: index `25-100`, topic clusters `100-500`
- Very low values increase overhead; keep finalize enabled for authoritative end-of-run refresh.

**KG inspect by episode:** **`kg inspect`** (and the extension's **`gi inspect`**) accepts **`--output-dir`** as the corpus parent; if the same **`episode_id`** exists in multiple feeds, pass **`--feed-id`** (same value as metadata **`feed.feed_id`**).

**YAML examples:**

```yaml
# Single feed (unchanged)
rss: https://feeds.example.com/podcast.xml
output_dir: ./my_corpus
```

```yaml
# Multi-feed corpus (two feeds)
feeds:
  - https://example.com/show-a/feed.xml
  - https://example.com/show-b/feed.xml
output_dir: ./my_corpus  # required when len(feeds) >= 2
```

**Programmatic:**

```python
from podcast_scraper import Config

cfg = Config(
    rss_urls=[
        "https://example.com/show-a/feed.xml",
        "https://example.com/show-b/feed.xml",
    ],
    output_dir="./my_corpus",
)
```

<a id="multi-feed-compose"></a>

### Multi-feed compose (`profile:` + config file + feeds)

There are **no** checked-in `config.example.multi-feed.*` files. A multi-feed CLI run combines:

1. **Config file** (`--config`): set **`output_dir`** when **two or more** feeds are active and add any corpus/runtime overrides. **Profile preset** — either put **`profile:`** in this YAML _or_ pass **`--profile <name>`** on the CLI (same merge order; the CLI flag is injected into `Config` even when the config file omits **`profile:`**). You may start from `config/examples/config.example.yaml` / `config.example.json`, add **`profile:`** (or use **`--profile`**), and drop inline **`rss`** when using **`--feeds-spec`**.
2. **Feed list**: either **`--feeds-spec`** pointing at `{ feeds: [...] }` (illustration: `config/examples/feeds.spec.example.yaml` / `.json`) or **`feeds:`** / **`rss_urls:`** in the same config file.

**CLI shape** (config file + structured feeds; profile on the command line):

```bash
python -m podcast_scraper.cli \
  --profile cloud_balanced \
  --config path/to/config.yaml \
  --feeds-spec config/examples/feeds.spec.example.yaml
```

**CLI shape** (profile inside the config file instead of **`--profile`**):

```bash
python -m podcast_scraper.cli \
  --config path/to/config.yaml \
  --feeds-spec config/examples/feeds.spec.example.yaml
```

End-user copy of the first pattern: [Installation guide — A typical run](../guides/INSTALLATION_GUIDE.md#typical-run-profile-operator-config--feed-list); full CLI notes: [CLI.md — Quick Start](CLI.md#quick-start).

**Stacks** (previously illustrated by separate multi-feed example files — all derivable from profiles + this document + [RFC-044](../rfc/RFC-044-model-registry.md)):

| Goal | Set `profile:` | Typical extra keys (besides `output_dir`, `max_episodes`, `append`) | Notes |
| ---- | ---------------- | -------------------------------------------------------------------- | ----- |
| Cloud: Deepgram transcription + LiteLLM gateway for speaker detection and summary + vector search | `cloud_balanced` | Often none beyond sizing / workers | `DEEPGRAM_API_KEY`, `LITELLM_API_KEY` and `litellm_api_base`, and other env keys as in the profile. The profile also sets GI keys that act only with an extension that provides GI. |
| Local Whisper + local Ollama | `local` | `ollama_speaker_model` (e.g. `qwen3.5:9b`), `ollama_temperature` | Ollama with the requested model pulled |
| Airgapped + RFC-044 ML dev authority | `airgapped` | `summary_mode_id: ml_small_authority`, `summary_mode_precedence: mode`, GI/KG overrides as needed | Local ML stack per RFC-044 |
| Airgapped + RFC-044 BART LED prod tier | `airgapped` | `summary_mode_id: ml_bart_led_autoresearch_v1`, `summary_mode_precedence: mode` | Same |

Packaged profiles are **non-canonical** bundles; field semantics remain **this document** and RFC-044.

See [RSS and feed ingestion guide](../guides/RSS_GUIDE.md), [CLI.md — RSS and multi-feed](CLI.md#rss-and-multi-feed), [SERVICE.md](SERVICE.md), [RFC-063 — Multi-feed corpus](../rfc/RFC-063-multi-feed-corpus-append-resume.md). **Non-normative** shape examples:

- `config/examples/feeds.spec.example.yaml` / `config/examples/feeds.spec.example.json` — structured corpus feeds (`{ "feeds": [...] }`); each entry is a URL string or an object with **`url`** plus optional per-feed keys (see [Feeds spec entries](#feeds-spec-entries)). Use **`--feeds-spec`** or viewer Feeds (writes **`feeds.spec.yaml`** under the corpus root). Normative API shape: [RFC-077](../rfc/RFC-077-viewer-feeds-and-serve-pipeline-jobs.md).
- `config/acceptance/MAIN_ACCEPTANCE_CONFIG.yaml` + `config/acceptance/fragments/` — fast acceptance matrix (materialized per row; see **`config/acceptance/README.md`**)
- Any RFC-077 feeds document you pass with **`--feeds-spec`** (see **`config/examples/feeds.spec.example.yaml`** for shape)

### Feeds spec entries

A feeds spec (`--feeds-spec`, or `feeds.spec.yaml` under the corpus root) is `{ feeds: [...] }`. Each entry is a URL string or an object with `url` (aliases `rss`, `rss_url`) plus the optional keys below. The allowlist is `RssFeedEntry` in `rss/feeds_spec.py`; an unknown key is refused. Overrides merge in this order: `profile:`, then the global `Config`, then the entry; the entry wins on a shared key.

| Group | Keys |
| ----- | ---- |
| Source identity (never merged into `Config`) | `audience`, `content_type`, `transport`, `news` |
| Fetch and retry | `user_agent`, `timeout`, `http_retry_total`, `http_backoff_factor`, `rss_retry_total`, `rss_backoff_factor`, `episode_retry_max`, `episode_retry_delay_sec`, `delay_ms`, `host_request_interval_ms`, `host_max_concurrent`, `circuit_breaker_*` (enabled, failure threshold, window, cooldown, scope), `rss_conditional_get`, `rss_cache_dir` |
| Episode selection | `max_episodes`, `episode_order`, `episode_offset`, `episode_since`, `episode_until` |
| Per-feed pipeline settings | `profile`, `language` (overrides the publisher's language tag), `known_hosts`, `show_centric`, `diarization_min_segment_ms`, `crosspromo_cue_patterns`, `use_publisher_transcripts` |

**`audience`.** Each entry states who sees the source's items: `public`, or `review` (administrators only). Rules, from `require_audience` in `rss/feeds_spec.py`:

- A write that goes through the API or the editors must state `audience` on every new entry, and may not remove it from an entry that already has one. A renamed URL counts as a new entry.
- A read does not require it. An entry without `audience` keeps its source row's audience, or becomes `review` when the source has no row yet. It never becomes `public`.
- An entry given outside a spec (`--rss`, `rss_urls`) has no audience, and its rows keep the column default, `review`.

A `--feeds-spec` run copies each entry's audience onto the source rows before it ingests anything (`db/audience.py` `sync_at_run_start`, called from `cli.py`). Without a pipeline database it only declares the entries. A failed sync is logged and the run continues. To stamp an existing spec once, run `python -m podcast_scraper.rss.audience_stamp --audience public SPEC` (a dry run) and add `--apply` to write; the previous file is kept beside the spec with the suffix `.before-audience`.

## Episode selection

Large feeds often list hundreds or thousands of `<item>` elements. Episode selection controls **which items become `Episode` objects** before download and transcription. All steps apply **per feed** (multi-feed runs use the same `Config` fields for each inner pipeline). Where this runs in the scraping stage: [RSS and feed ingestion guide](../guides/RSS_GUIDE.md#episode-selection-order-window-offset-cap).

### Processing order

1. **`episode_order`**: `newest` (default) keeps RSS document order; `oldest` reverses the item list so the tail of the feed is processed first.
2. **Date filter** (optional): If **`episode_since`** and/or **`episode_until`** are set, items are kept only when their parsed **`pubDate`** falls on an inclusive calendar-day range. Timezone-aware timestamps are converted to **UTC** before taking the calendar date. Items **without** a parseable `pubDate` are **still kept**; the pipeline logs one **warning** with how many items had no date.
3. **`episode_offset`**: Skip this many items from the start of the list produced by steps 1–2 (non-negative integer, default `0`).
4. **`max_episodes`**: Keep at most this many items (same semantics as before; `None` means no limit at this step).

CLI flags: **`--episode-order`**, **`--episode-offset`**, **`--since`**, **`--until`** (dates as `YYYY-MM-DD`). See [CLI.md — Basic Options](CLI.md#common-options).

### Config fields (YAML / JSON / `Config(...)`)

| Field | Type | Default | Purpose |
| ----- | ---- | ------- | ------- |
| `episode_order` | `newest` or `oldest` | `newest` | Item order before date filter and offset |
| `episode_offset` | integer | `0` | Skip N items after order and date filter |
| `episode_since` | date or `YYYY-MM-DD` string | omitted / `null` | Inclusive lower bound on publication date |
| `episode_until` | date or `YYYY-MM-DD` string | omitted / `null` | Inclusive upper bound on publication date |

Validation: when both date bounds are set, **`episode_since`** must be on or before **`episode_until`**. **`episode_offset`** must be non-negative.

### Staged back-catalog with append

Combine **`episode_order: oldest`**, **`max_episodes`**, and **`append: true`** ([Append / resume](#append-resume)) to ingest a long history in batches: each run only considers the configured slice, while append skips episodes that already have valid artifacts on disk.

### Python example

```python
from datetime import date

from podcast_scraper import Config

cfg = Config(
    rss_url="https://example.com/feed.xml",
    episode_order="oldest",
    episode_offset=0,
    max_episodes=100,
    episode_since=date(2022, 1, 1),
    episode_until=date(2022, 12, 31),
)
```

## Append / resume

Set **`append: true`** in YAML (or CLI **`--append`**) to reuse a **stable** `run_append_*` directory per feed and **skip** episodes that already have valid on-disk metadata (`episode_id` aligned with RSS) plus transcript and any enabled downstream artifacts (summary, GI, KG when those flags are on). When **`backfill_transcript_segments`** and **`generate_gi`** are both true, completeness also requires a **`*.segments.json`** file next to a **`*.txt`** transcript path in metadata. Mutually exclusive with **`clean_output`**. `index.json` uses schema **`1.1.0`** and may include **`pipeline_append: true`**. See [PIPELINE_AND_WORKFLOW.md — Run tracking files](../guides/PIPELINE_AND_WORKFLOW.md#run-tracking-files).

**YAML (single-feed or multi-feed):**

```yaml
rss: https://feeds.example.com/podcast.xml
output_dir: ./my_corpus
append: true
```

```yaml
feeds:
  - https://example.com/show-a/feed.xml
  - https://example.com/show-b/feed.xml
output_dir: ./my_corpus
append: true
```

**Append example (two feeds):** use **`--feeds-spec`** with a feeds document listing both feeds, set **`append: true`** in the config file, then re-run the same CLI (or **`make test-acceptance CONFIGS=…`**) to validate **`run_append_*`** resume per [RFC-063](../rfc/RFC-063-multi-feed-corpus-append-resume.md).

Re-run the **same** command twice to validate resume: the second run should skip complete episodes under each feed’s `run_append_*` tree.

If the process exits before **finalize** (e.g. crash), **`index.json`** may lag behind what is already on disk; append/resume still prefers **filesystem + metadata** (`episode_id` and artifact checks) over the run index alone.

## Configuration Files

### JSON Example

```json
{
  "rss": "https://example.com/feed.xml",
  "output_dir": "./transcripts",
  "max_episodes": 50,
  "episode_order": "newest",
  "episode_offset": 0,
  "episode_since": null,
  "episode_until": null,
  "transcribe_missing": true,
  "whisper_model": "base",
  "workers": 8,
  "transcription_parallelism": 1,
  "processing_parallelism": 2,
  "generate_metadata": true,
  "generate_summaries": true,
  "summary_batch_size": 1,
  "summary_chunk_parallelism": 1,
  "preload_models": true,
  "preprocessing_enabled": true,
  "preprocessing_sample_rate": 16000,
  "http_retry_total": 8,
  "http_backoff_factor": 1.0,
  "episode_retry_max": 1,
  "episode_retry_delay_sec": 10.0
}
```

### YAML Example

```yaml
max_episodes: 50
# episode_order: newest  # or oldest
# episode_offset: 0
# episode_since: "2024-01-01"
# episode_until: "2024-12-31"
transcribe_missing: true
whisper_model: base
workers: 8
transcription_parallelism: 1  # Number of episodes to transcribe in parallel
processing_parallelism: 2  # Number of episodes to process in parallel
generate_metadata: true
generate_summaries: true
summary_batch_size: 1  # Episode-level parallelism
summary_chunk_parallelism: 1  # Chunk-level parallelism
preprocessing_enabled: true  # Enable audio preprocessing
preprocessing_sample_rate: 16000  # Target sample rate
# Download resilience (defaults shown; omit to use these values)
# http_retry_total: 8
# http_backoff_factor: 1.0
# rss_retry_total: 5
# rss_backoff_factor: 1.0
# episode_retry_max: 1
# episode_retry_delay_sec: 10.0
# Fair HTTP (optional)
# host_request_interval_ms: 0
# host_max_concurrent: 0
# circuit_breaker_enabled: false
# rss_conditional_get: false
```

## Aliases and Normalization

The configuration system handles various aliases for backward compatibility:

- `rss_url` or `rss` (string) → `rss_url` (single-feed)
- **`feeds` or `rss_urls` (list)** → `rss_urls` (multi-feed)
- **`append`** → `append` (boolean; stable `run_append_*` workspace and skip-complete semantics)
- `output_dir` or `output_directory` → `output_dir`
- `screenplay_gap` or `screenplay_gap_s` → `screenplay_gap_s`

### Deprecated fields

The following field names are still accepted for backward compatibility but are deprecated. Use the replacement and expect removal in a future release. Config applies these mappings in `Config._handle_deprecated_fields` (config.py); removal is planned for a future major version.

| Deprecated | Replacement | Notes |
| ---------- | ----------- | ----- |
| `speaker_detector_type` | `speaker_detector_provider` | Value `ner` maps to `spacy`. Set via config or env; a one-time `DeprecationWarning` is emitted when the deprecated field is used. |

## Validation

The `Config` model performs validation on initialization:

```python
from podcast_scraper import Config
from pydantic import ValidationError

try:
    config = Config(rss_url="invalid-url")
except ValidationError as e:
    print(f"Validation failed: {e}")
```

## Additional shipped fields (catalog only)

`config.py` defines about 445 pydantic fields (`len(Config.model_fields)`). This doc walks the ones you
set most often; the section below catalogues the load-bearing
fields that weren't in the main tables above. Full source of truth
remains `src/podcast_scraper/config.py`.

### Cost guardrails

| Field | Default | Purpose |
| --- | --- | --- |
| `cost_soft_cap_usd_per_run` | `None` | Per-pipeline-run soft spend cap (USD). `None` = no cap. The CLI flag `--cost-soft-cap-usd-per-run` overrides the profile's value for one invocation (the whole run, across every feed). |
| `cost_soft_cap_action` | `"observe"` | What to do when the cap is exceeded: `abort` / `warn` / `observe`. |
| `cost_daily_alert_usd` | `10.0` | Emit a Sentry warning when a single run's estimated cost exceeds this USD threshold. |

### Run limits, circuit breakers and retries

Four independent guards protect a run from runaway spend and from a failing endpoint. All are `Config` fields in `config.py`.

**LLM call fuse.** It counts calls, not dollars, across every provider. Past the limit the fuse blows, raises and aborts the run. It exists because a failure breaker never trips on a loop of calls that all succeed.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `llm_max_calls_per_episode` | int | `1500` | Calls allowed while processing one episode (0--100000). `0` turns this scope off. |
| `llm_max_calls_per_run` | int | `40000` | Calls allowed across a whole run (0--1000000). `0` turns this scope off. |

**LLM circuit breaker and retries.** The breaker trips on overload-class errors (5xx, 429) and makes the next call wait instead of failing.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `llm_circuit_breaker_enabled` | bool | `true` | Per-provider wait-and-resume breaker for LLM calls. |
| `llm_circuit_breaker_failure_threshold` | int | `3` | Overload failures inside the window that trip the breaker (1--100). |
| `llm_circuit_breaker_window_seconds` | float | `30.0` | Rolling window the failures are counted in (1--3600). |
| `llm_circuit_breaker_cooldown_seconds` | float | `60.0` | How long the next call waits after a trip (1--3600). |
| `llm_retry_max_retries` | int | `3` | Retries after the first LLM call fails, for every provider (0--100). A value other than the default overrides the per-model retry profile. |
| `llm_retry_initial_delay_seconds` | float | `1.0` | First backoff delay (0--600). |
| `llm_retry_max_delay_seconds` | float | `30.0` | Cap on the exponential backoff (0--1800). |

**Self-hosted model resilience.** For the self-hosted model family (the Whisper and diarization servers on a [self-hosted GPU server](../guides/GLOSSARY.md#self-hosted-gpu-server-dgx), and Moss) the run context decides what happens when the chosen model fails.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `resilience_run_context` | `serve` or `reprocess` | `serve` | `serve` favours availability: fail fast and move to the next provider in the fallback chain. `reprocess` favours consistency: back off and retry the same model. Profile resolution derives it from the profile name (`reprocess_dgx_*` and `experiment_dgx_*` give `reprocess`, everything else `serve`); set it only to override that. |
| `resilience_failure_strategy` | `failover` or `hold` | `failover` | What to do when the chosen model fails, for both the self-hosted ASR family and the LLM class. `failover` moves down the configured fallback chain. `hold` retries the same model with backoff, trips only after `resilience_retries_before_trip` failures, then pauses and probes the endpoint, and halts the batch rather than switch models, so a corpus never mixes backends. Derived from the run context unless set. |
| `resilience_retries_before_trip` | int | `3` | `reprocess` only: backoff cycles before the breaker trips (1 or more). |
| `resilience_backoff_schedule_sec` | list of float | `[30.0, 60.0, 120.0]` | `reprocess` only: wait before each retry; the last entry repeats. |
| `resilience_on_open_max_wait_sec` | float | `900.0` | `reprocess` only: how long the batch pauses and probes a tripped breaker before it gives up (above 0). |
| `resilience_probe_interval_sec` | float | `30.0` | `reprocess` only: seconds between probes during that wait (above 0). |
| `transcription_fallback_providers` | list of strings | `[]` | Transcription failover ladder: providers tried in order after `transcription_provider` fails for an infrastructure reason. |
| `summary_fallback_providers` | list of strings | `[]` | Summary failover ladder, tried in order. |
| `degradation_policy` | mapping | `None` | What to keep when a stage fails. Keys: `save_transcript_on_summarization_failure`, `save_summary_on_entity_extraction_failure`, `fallback_provider_on_failure`, `continue_on_stage_failure`. `None` saves partial results and continues. |

**Processing bounds.**

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `processing_loop_budget_seconds` | float | `None` | Wall-clock ceiling, in seconds, for the whole processing loop of one feed. `None` uses the built-in 4 hours; `0` or a negative value removes the bound. |
| `processing_future_abandon_seconds` | float | `None` | Wall-clock ceiling for one episode, measured from when its processing starts. Past it the loop stops waiting and counts the episode failed; the worker thread keeps running. `None` uses the built-in 1 hour; `0` or a negative value removes the bound. |

**Transcription quality gates.** These re-transcribe an episode on another model when a transcript covers too little of the audio.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `transcription_coverage_min` | float | `0.0` | Re-transcribe when the transcript's segment durations cover less than this share of the audio (0.0--1.0). `0.0` turns the gate off. Active only with a failover model set. |
| `transcription_speech_coverage_min` | float | `0.0` | The same gate measured against the diarizer's speech duration instead of the whole audio, so music, ads and silence do not count as dropped speech. Runs after diarization; a no-op when diarization is off or empty. Prefer it to `transcription_coverage_min` when diarization runs. |
| `transcription_coverage_failover_model` | string | `None` | Model that re-transcribes when either gate fires. `None` means no failover. |
| `transcription_coverage_failover_provider` | string | `None` | Provider that re-transcribes. `None` means the primary provider; `moss` fails over to the MOSS model. |
| `enforce_model_governance` | bool | `false` | When true, every active model, including the failover model, must be a registry-sanctioned option, or config validation raises `UnsanctionedModelError`. |

### Reprocessing scope

These choose which stored episodes a run processes again. See [Corpus reprocessing](../guides/CORPUS_REPROCESSING.md).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `reprocess_source` | `whisper_transcription` or `direct_download` | `None` | Process again only the episodes whose stored `transcript_source` is this value, whatever `skip_existing` says. |
| `reprocess_episode_ids` | list of strings | `[]` | Process again exactly these episodes, named by episode id or RSS guid, whatever `skip_existing` says. |
| `reprocess_existing_only` | bool | `false` | Keep only episodes already on disk: new feed items are dropped, and `max_episodes`, `episode_offset`, `episode_since` and `episode_until` are ignored. Audio is still fetched from the feed, so an episode the feed no longer lists cannot be diarized again. |
| `profile_overrides_feed_pins` | bool | `false` | The run's profile applies to every feed, over a `profile:` in the feeds spec. Set by `POST /api/jobs` when the request names a profile. |

### Transcription, naming and summary extras

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `audio_dedup_enabled` | bool | `true` | Refuse to transcribe audio whose exact bytes the corpus already transcribed under another guid. |
| `dgx_whisper_punctuation_prompt` | `on_retry`, `always`, `off` | `on_retry` | When the self-hosted Whisper server gets a punctuated first prompt. `on_retry` transcribes again with it only when the result has no punctuation, and keeps the better of the two. |
| `dgx_whisper_sniff_gate_min_entities` | int | `5` | Named entities the first, quick transcript must hold before the deep transcription runs. Below it the quick one is kept. |
| `speaker_resolution_llm` | bool | `true` | After diarization, ask the LLM which of the names the metadata states each voice is. It can only match a stated name. Does nothing on a profile without an LLM. |
| `gemini_context_cache_enabled` | bool | `false` | Use Gemini's explicit context cache for the transcript, so an episode's LLM stages share it. `cache_transcript_prefix` does not drive Gemini. |
| `summary_max_workers_cpu`, `summary_max_workers_gpu` | int | 4 and 2 (1 in tests) | Episodes summarized in parallel on CPU and on GPU. Lower values use less memory. |
| `vector_embedding_endpoint` | string | `None` | Base URL of a remote embedding server, such as Ollama. |

### Run metrics files

| Field | Default | Purpose |
| --- | --- | --- |
| `metrics_output` | `<output_dir>/metrics.json` | Where the run's metrics are written. An empty string turns the file off. |
| `jsonl_metrics_path` | `<output_dir>/run.jsonl` | Where the JSONL metrics are written when `jsonl_metrics_enabled` is on. |

### Audio archive backend

| Field | Default | Purpose |
| --- | --- | --- |
| `audio_storage_backend` | `"local"` | Where the raw-audio archive lives: `local` (filesystem) or `remote` (object storage via rclone). |
| `audio_remote_rclone_remote` | `None` | rclone remote NAME (as in `rclone config`, e.g. `hetzner-box`, `s3-audio`). |
| `audio_remote_base_path` | `"podcast-audio-archive"` | Base path / bucket-prefix under the rclone remote. Sharded `sha256/aa/bb/<digest><ext>` key is appended. |
| `audio_remote_rclone_bin` | `"rclone"` | Path to the rclone binary. |
| `audio_cache_enabled` | `True` | Master switch for the audio cache. |
| `audio_cache_in_corpus` | `False` | When true, place the audio cache inside the corpus tree instead of `audio_cache_dir`. |
| `audio_cache_dir` | `None` | External audio-cache directory (used when `audio_cache_in_corpus=False`). |
| `corpus_media_link_mode` | `"copy"` | How persisted corpus `media/` audio is placed: `copy` (default), `hardlink`, `symlink`. |
| `audio_preprocessing_profile` | `None` | Preprocessing profile ID (from `preprocessing.profiles` registry). |
| `audio_evict_local_after_offload` | `False` | With `audio_storage_backend: remote`, delete each episode's local `media/` audio at the end of the run, only once the remote copy is confirmed present and its byte size matches. Never deletes audio that is not in the remote archive, and never touches transcripts, art or provenance. A sweep at the start of a run reclaims audio an interrupted run left behind. After eviction, `content.audio_relpath` in the metadata points at a missing file, so local playback of that episode fails until the audio is pulled back (`archive pull`). With a `local` backend nothing is evicted, because the local copy would be the only one. |

### Cloud-LLM structural guardrails

| Field | Default | Purpose |
| --- | --- | --- |
| `cloud_llm_structured_min_output_tokens` | `4096` | Floor (at least 512) for `max_output_tokens` on calls that ask for structured JSON. `cloud_structured_max_output_tokens` in `providers/common/output_tokens.py` applies it to a call that passes `structured=True`. Every `summarize()` method in this repository passes `structured=False`, so the floor does not apply to those summary calls. |
| `commercial_confidence_threshold` | `0.65` | Minimum confidence (0–1) for commercial-content detection. |

### Provider-uniform field patterns

Every LLM provider (OpenAI / Gemini / Anthropic / Mistral / DeepSeek /
Grok / Ollama) exposes the same field pattern; not every combination
is enumerated in the main tables:

- API/base: `<provider>_api_key`, `<provider>_api_base` (mostly for
  self-hosted / gateway routing).
- Task-scoped prompt overrides:
  `<provider>_speaker_{system,user}_prompt`, for speaker detection only, on `openai`, `deepseek`,
  `vllm`, `litellm`, `qwen` and `groq`. No setting selects the episode summary's prompt: the
  `<provider>_summary_{system,user}_prompt` fields and `summary_prompt` were removed, and a config
  that still sets one fails validation by name.
- Transcription: `<provider>_transcription_model` where the provider
  offers STT through that field (`openai`, `gemini`, `mistral`, and `groq`; the
  `vllm` and `litellm` fields of that name are unused). Deepgram uses
  `deepgram_model` and `deepgram_diarization_model` instead.
- The OpenAI-compatible providers `vllm`, `litellm`, `qwen` and `groq` follow the same pattern
  (`<provider>_api_base`, `_api_key`, `_api_key_env`, `_summary_model`, `_speaker_model`,
  `_cleaning_model`, `_temperature`, `_max_tokens`, `_extra_body`, ...); they are not columns of
  the matrix below, which covers eight providers. The `vllm` and `litellm` fields are listed in
  [vLLM and LiteLLM gateway providers](#vllm-and-litellm-gateway-providers).

Deprecated aliases and their canonical replacements are already
documented above in the "Deprecated fields" section.

### Provider × field-suffix support matrix

Which providers ship which field-suffix. Read the table as
`<provider>_<suffix>` — e.g. `anthropic_cleaning_model` exists, but
`deepgram_cleaning_model` doesn't (deepgram is STT-only, no LLM
tasks). "Y" means the field is defined on that provider.

|Suffix|anthropic|deepgram|deepseek|gemini|grok|mistral|ollama|openai|
|---|---|---|---|---|---|---|---|---|
|`_api_base`|Y|Y|Y|Y|Y|Y|Y|Y|
|`_api_key`|Y|Y|Y|Y|Y|Y||Y|
|`_api_key_env`||||||||Y|
|`_cleaning_model`|Y||Y|Y|Y|Y|Y|Y|
|`_cleaning_temperature`|Y||Y|Y|Y|Y|Y|Y|
|`_context_cache_enabled`||||Y|||||
|`_context_cache_ttl_seconds`||||Y|||||
|`_diarization_model`||Y|||||||
|`_extra_body`|||Y|||||Y|
|`_insight_model`||||||||Y|
|`_max_context_tokens`|Y|||Y|Y|Y|Y|Y|
|`_max_tokens`|Y||Y|Y|Y|Y|Y|Y|
|`_model`||Y|||||||
|`_num_ctx`|||||||Y||
|`_reduce_frequency_penalty`|||||||Y||
|`_reduce_temperature`|||||||Y||
|`_reduce_top_p`|||||||Y||
|`_retry_initial_delay_seconds`||||Y|||||
|`_retry_max_delay_seconds`||||Y|||||
|`_retry_max_retries`||||Y|||||
|`_speaker_model`|Y||Y|Y|Y|Y|Y|Y|
|`_speaker_system_prompt`|||Y|||||Y|
|`_speaker_user_prompt`|||Y|||||Y|
|`_summary_model`|Y||Y|Y|Y|Y|Y|Y|
|`_summary_seed`||||||||Y|
|`_temperature`|Y||Y|Y|Y|Y|Y|Y|
|`_timeout`|||Y||Y||Y||
|`_transcription_model`|Y|||Y||Y||Y|

### Validation constraints reference

Fields with numeric or length constraints enforced by pydantic (via
`Field(ge=…, le=…, …)`). Setting a value outside the range raises
`ValidationError` at Config-load time. Range meanings: `ge` = ≥,
`gt` = >, `le` = ≤, `lt` = <.

|Field|Constraints|
|---|---|
|`board_summary_max_tokens`|ge=50, le=4000|
|`circuit_breaker_cooldown_seconds`|ge=1, le=86400|
|`circuit_breaker_failure_threshold`|ge=1, le=100|
|`circuit_breaker_window_seconds`|ge=1, le=86400|
|`cloud_llm_structured_min_output_tokens`|ge=512|
|`commercial_confidence_threshold`|ge=0.0, le=1.0|
|`deepseek_timeout`|ge=30|
|`dgx_diarize_port`|ge=1, le=65535|
|`dgx_diarize_request_timeout_sec`|gt=0|
|`dgx_max_attempts`|ge=1|
|`dgx_ollama_port`|ge=1, le=65535|
|`dgx_request_timeout_sec`|gt=0|
|`dgx_timeout_per_audio_minute_sec`|ge=0|
|`dgx_whisper_port`|ge=1, le=65535|
|`diarization_min_segment_ms`|ge=0, le=60000|
|`episode_retry_delay_sec`|ge=0.0, le=120.0|
|`episode_retry_max`|ge=0, le=10|
|`gemini_context_cache_ttl_seconds`|ge=60, le=3600|
|`gemini_retry_initial_delay_seconds`|ge=0.0, le=120.0|
|`gemini_retry_max_delay_seconds`|ge=0.0, le=600.0|
|`gemini_retry_max_retries`|ge=0, le=15|
|`gi_evidence_extract_retries`|ge=0, le=5|
|`gi_insight_chunk_chars`|ge=0, le=200000|
|`gi_insight_dedupe_threshold`|ge=0.0, le=1.0|
|`gi_insight_temperature`|ge=0.0, le=2.0|
|`gi_max_insights`|ge=1, le=200|
|`gi_nli_entailment_min`|ge=0.0, le=1.0|
|`gi_qa_score_min`|ge=0.0, le=1.0|
|`gi_qa_window_chars`|ge=0, le=500000|
|`gi_qa_window_overlap_chars`|ge=0, le=100000|
|`gi_surface_default_limit`|ge=1, le=100|
|`gi_value_gate_min_tier`|ge=0, le=3|
|`gil_evidence_quote_bundle_chunk`|ge=1, le=100|
|`grok_timeout`|ge=30|
|`host_max_concurrent`|ge=0, le=64|
|`host_request_interval_ms`|ge=0, le=600000|
|`http_backoff_factor`|ge=0.0, le=10.0|
|`http_retry_total`|ge=0, le=20|
|`insight_cluster_threshold`|ge=0.0, le=1.0|
|`interim_index_checkpoint_every_episodes`|ge=0|
|`interim_topic_cluster_checkpoint_every_episodes`|ge=0|
|`kg_max_entities`|ge=1, le=50|
|`kg_max_topics`|ge=1, le=20|
|`llm_bundled_max_output_tokens`|ge=256|
|`llm_circuit_breaker_cooldown_seconds`|ge=1.0, le=3600.0|
|`llm_circuit_breaker_failure_threshold`|ge=1, le=100|
|`llm_circuit_breaker_window_seconds`|ge=1.0, le=3600.0|
|`llm_max_calls_per_episode`|ge=0, le=100000|
|`llm_max_calls_per_run`|ge=0, le=1000000|
|`llm_retry_initial_delay_seconds`|ge=0.0, le=600.0|
|`llm_retry_max_delay_seconds`|ge=0.0, le=1800.0|
|`llm_retry_max_retries`|ge=0, le=100|
|`merge_split_voices_threshold`|ge=0.0, le=1.0|
|`metadata_sec_per_1k_words`|gt=0|
|`moss_port`|gt=0|
|`moss_request_timeout_sec`|gt=0|
|`ollama_num_ctx`|ge=512|
|`resilience_on_open_max_wait_sec`|gt=0|
|`resilience_probe_interval_sec`|gt=0|
|`resilience_retries_before_trip`|ge=1|
|`rss_backoff_factor`|ge=0.0, le=10.0|
|`rss_retry_total`|ge=0, le=20|
|`speaker_detection_temperature`|ge=0.0, le=2.0|
|`speaker_name_min_talk_share`|ge=0.0, le=1.0|
|`storyline_summary_max_tokens`|ge=50, le=4000|
|`topic_cluster_threshold`|ge=0.0, le=1.0|
|`transcription_coverage_min`|ge=0.0, le=1.0|
|`transcription_park_after_failures`|ge=0|
|`transcription_speech_coverage_min`|ge=0.0, le=1.0|
|`translation_context_sentences`|ge=0, le=3|
|`translation_max_concurrency`|ge=1, le=32|
|`translation_max_sentence_words`|ge=0|
|`translation_max_unit_words`|ge=0|
|`vector_chunk_overlap_tokens`|ge=0, le=500|
|`vector_chunk_size_tokens`|ge=20, le=2000|
|`vector_upsert_batch_size`|ge=1, le=100000|
