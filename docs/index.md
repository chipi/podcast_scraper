# Podcast Scraper

**Download and process podcast transcripts with ease.**

Podcast Scraper is a Python tool that downloads transcripts for every episode in a podcast RSS feed. It understands Podcasting 2.0 transcript tags, resolves relative URLs, and can fall back to Whisper (or a cloud transcription provider) when episodes lack published transcripts. On top of the transcripts it writes summaries and metadata, can extract knowledge graphs, builds a hybrid search index, and serves a browser UI, the Workbench, over the corpus.

This repository is the open platform. Speaker detection and diarization, grounded insights, the identity ledger, ad cleaning and the advanced knowledge-graph passes are provided by an installed extension, not built in; without one those steps do nothing.

> **Important:** This project is intended for **personal, non-commercial use only**. All downloaded content must remain local and not be shared or redistributed. See [Legal Notice & Appropriate Use](LEGAL.md) for details.

---

## Key Features

- **Transcript downloads** — Published transcripts from RSS feeds, including Podcasting 2.0 transcript tags.
- **Transcription** — Local Whisper, a self-hosted Whisper server, OpenAI, Gemini, Mistral, Deepgram Nova-3, Groq or Moss, with an optional fallback chain and automatic chunking of oversized audio for API providers ([Audio Pipeline Guide](guides/AUDIO_PIPELINE_GUIDE.md)).
- **Audio preprocessing** — Smaller files, silence removed and loudness normalised before transcription.
- **Translation** — A non-English episode gets an English transcript; the original is kept as `<base>.<lang>.*` ([Multilingual ingest](architecture/MULTILINGUAL_ARC.md)).
- **Summarization** — Local models (`transformers` BART and LED, `summllama`) or an LLM provider (`summary_provider` in [Configuration](api/CONFIGURATION.md)).
- **Knowledge graph extraction** — Per-episode topic and entity graphs (`<episode>.kg.json`) and the `kg validate | inspect | export | entities | topics` commands ([RFC-055](rfc/RFC-055-knowledge-graph-layer-core.md)).
- **Metadata generation** — JSON or YAML metadata per episode.
- **Episode selection** — Newest or oldest first, a publish-date window (`--since`, `--until`), an offset and `max_episodes` for large back catalogues ([Configuration — Episode selection](api/CONFIGURATION.md#episode-selection-github-521)).
- **Multi-feed corpus** — Many shows in one run, from `feeds` in YAML, `--feeds-spec`, or repeatable `--rss`; each feed under `<output_dir>/feeds/<stable_id>/`, one search index for the corpus, and a corpus manifest and run summary ([RFC-063](rfc/RFC-063-multi-feed-corpus-append-resume.md)). `corpus-status --output-dir <corpus>` inspects a corpus offline.
- **Hybrid search** — Keyword (BM25) and dense-vector search fused by reciprocal rank fusion over one LanceDB index of transcript chunks, summary bullets, KG entities and KG topics ([RFC-090](rfc/RFC-090-hybrid-retrieval.md), [Semantic Search Guide](guides/SEMANTIC_SEARCH_GUIDE.md)).
- **Enrichment** — Typed, opt-in enrichers that write structured outputs; this package registers `topic_cooccurrence_corpus` and extensions add more ([Enrichment Layer Guide](guides/ENRICHMENT_LAYER_GUIDE.md)).
- **Database** — Postgres holds app state and the corpus; `db` commands manage the schema and import file stores and file corpora; a deployment serves the corpus from rows ([Database architecture](architecture/DATABASE.md)).
- **Corpus upgrades** — Ledgered migrations over files or over rows, each with a dry run, receipts and an undo; a change to corpus content is measured on a copy before it ships ([Corpus upgrade framework](guides/CORPUS_UPGRADE.md), [Corpus change method](guides/CORPUS_CHANGE_METHOD.md)).
- **Workbench** — Browser UI with Digest, Library, Search, Graph, Dashboard, Ops and Admin views; desktop only, 1024 px wide or more ([Server Guide](guides/SERVER_GUIDE.md), [UXS-001](uxs/UXS-001-workbench.md)).
- **Resumable runs** — Skip existing files (`--skip-existing`), resume a run (`--append`), and survive interruptions.
- **Operational hardening** — Separate HTTP retries for media and RSS, episode retries on transient errors, timeouts, `--fail-fast` / `--max-failures`, structured JSON logs, and a `failure_summary` in `run.json` ([Configuration — Download resilience](api/CONFIGURATION.md#download-resilience)).
- **Run tracking** — Per-episode stage timings, run summaries, episode index files and download-retry counts in `metrics.json`.
- **Live pipeline monitor** — `--monitor` shows a dashboard in a separate process and writes `.pipeline_status.json`; the `[monitor]` extra adds heap profiling (`--memray`) and flame graphs ([Live pipeline monitor](guides/LIVE_PIPELINE_MONITOR.md)).
- **Reproducibility** — Seed control, pinned model revisions and run manifests.
- **Security** — Path validation, a model allowlist, safetensors preferred, and `trust_remote_code=False`.
- **Apple Silicon** — MPS exclusive mode serialises GPU work to avoid memory contention (on by default).
- **Diagnostics** — `doctor` checks the environment and dependencies.
- **Service mode** — A non-interactive mode for process managers and schedulers ([Service API](api/SERVICE.md)).
- **Docker Compose stack** — The Workbench, the API, an on-demand pipeline runner and mock feeds in one stack ([Docker Compose guide](guides/DOCKER_COMPOSE_GUIDE.md)).

---

## Quick Start

### Installation

The [installation guide](guides/INSTALLATION_GUIDE.md) covers the requirements (Python 3.12 or
later, ffmpeg for local Whisper), the extras, the install steps and provider keys. To try the
whole platform in a browser instead, use the [Docker Compose guide](guides/DOCKER_COMPOSE_GUIDE.md).

### Basic Usage

```bash
# Download transcripts from a podcast
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --max-episodes 10 \
  --output-dir ./my_transcripts

# Optional: oldest-first or publish-date window — see CONFIGURATION.md (Episode selection)
# --episode-order oldest --max-episodes 50
# --since 2024-01-01 --until 2024-12-31

# Whisper is the default when transcripts are missing
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --whisper-model base.en

# Generate metadata and summaries
python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --generate-metadata \
  --generate-summaries
```

### Configuration File

```yaml
# config.yaml
rss: https://example.com/feed.xml
output_dir: ./transcripts
max_episodes: 50
# episode_order: newest  # or oldest — see docs/api/CONFIGURATION.md#episode-selection-github-521
# episode_since: "2024-01-01"
# episode_until: "2024-12-31"
transcribe_missing: true
whisper_model: base.en
generate_metadata: true
generate_summaries: true
workers: 4
skip_existing: true
```

**Example configs:**

- [config.example.json](https://github.com/chipi/podcast_scraper/blob/main/config/examples/config.example.json) — JSON format
- [config.example.yaml](https://github.com/chipi/podcast_scraper/blob/main/config/examples/config.example.yaml) — YAML format

---

## Documentation

### Getting Started

| Resource | Description |
| :--- | :--- |
| **[Quick Start](#quick-start)** | Installation, basic usage, and first commands |
| **[Configuration Guide](api/CONFIGURATION.md)** | Complete configuration options and examples |
| **[CLI Reference](api/CLI.md)** | Command-line interface documentation |
| **[Python API](api/REFERENCE.md)** | Public API for programmatic usage |
| **[Legal Notice](LEGAL.md)** | Important usage restrictions and fair use |

### User Guides

| Guide | Description |
| :--- | :--- |
| **[Service Mode](api/SERVICE.md)** | Running as daemon or service (systemd, supervisor, cron) |
| **[ML Provider Reference](guides/ML_PROVIDER_REFERENCE.md)** | ML implementation details, models, and tuning |
| **[Troubleshooting](guides/TROUBLESHOOTING.md)** | Common issues and solutions |
| **[Glossary](guides/GLOSSARY.md)** | Key terms and concepts |

### For Developers

| Resource | Description |
| :--- | :--- |
| **[Quick Reference](guides/QUICK_REFERENCE.md)** | One-page cheat sheet for common commands |
| **[Architecture Overview](architecture/ARCHITECTURE.md)** | High-level system design and module responsibilities |
| **[Testing Strategy](architecture/TESTING_STRATEGY.md)** | Test coverage, quality assurance, and testing guidelines |
| **[Testing Guide](guides/TESTING_GUIDE.md)** | Detailed test execution, fixtures, and coverage information |
| **[CI/CD Overview](ci/index.md)** | CI/CD pipeline documentation |
| **[Engineering Process](guides/ENGINEERING_PROCESS.md)** | **The "Triad of Truth": PRDs, RFCs, and ADRs** |
| **[Development Guide](guides/DEVELOPMENT_GUIDE.md)** | Development environment setup and tooling |
| **[Dependencies Guide](guides/DEPENDENCIES_GUIDE.md)** | Third-party dependencies, rationale, and management |
| **[API Boundaries](api/BOUNDARIES.md)** | API design principles and stability guarantees |
| **[API Migration Guide](api/MIGRATION_GUIDE.md)** | Upgrading between versions |
| **[API Versioning](api/VERSIONING.md)** | Versioning strategy and compatibility |

### Provider System (v2.4.0+)

| Guide | Description |
| :--- | :--- |
| **[ML Model Comparison Guide](guides/ML_MODEL_COMPARISON_GUIDE.md)** | **Compare ML models: Whisper, spaCy, Transformers (BART/LED)** |
| **[Provider Configuration Quick Reference](guides/PROVIDER_CONFIGURATION_QUICK_REFERENCE.md)** | **Quick guide for configuring providers via CLI, config files, and programmatically** |
| **[Provider Implementation Guide](guides/PROVIDER_IMPLEMENTATION_GUIDE.md)** | Complete guide for implementing new providers |
| **[Protocol Extension Guide](guides/PROTOCOL_EXTENSION_GUIDE.md)** | Extending protocols and adding new methods to providers |

---

## Legal & Fair Use

This project is intended for **personal, non-commercial use only**. All downloaded content must remain local to your device and must not be shared, uploaded, or redistributed.

**You are responsible for ensuring compliance with:**

- Copyright law
- RSS feed terms of service
- Podcast platform policies

This software is provided for educational and personal-use purposes only. It is not intended to power a public dataset, index, or any commercial service without explicit permission from rights holders.

[Read full legal notice →](LEGAL.md)

---

## License

MIT License — See [LICENSE](https://github.com/chipi/podcast_scraper/blob/main/LICENSE) for details.

**Important:** The MIT license applies only to the source code. It does not grant any rights to redistribute third-party podcast content.

---

## Quick Links

- **Repository:** [github.com/chipi/podcast_scraper](https://github.com/chipi/podcast_scraper)
- **Issues:** [Report bugs or request features](https://github.com/chipi/podcast_scraper/issues)
- **Documentation:** [chipi.github.io/podcast_scraper](https://chipi.github.io/podcast_scraper/)
