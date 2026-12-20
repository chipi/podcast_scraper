# Podcast Scraper

Podcast Scraper turns podcast RSS feeds into a searchable corpus. It downloads the published
transcript of each episode, or transcribes the audio when there is none, then writes summaries,
metadata and knowledge graphs, builds a hybrid search index, and serves the corpus in a browser
UI, the Workbench, and over HTTP.

This repository is the open platform. Speaker detection and diarization, grounded insights, the
identity ledger, ad cleaning and the advanced knowledge-graph passes come from an [installed
extension](guides/INSTALLATION_GUIDE.md#extensions-and-a-public-only-install); without one those
steps do nothing.

> **Personal, non-commercial use only.** Downloaded content stays local and is not shared or
> redistributed. See the [Legal Notice](LEGAL.md).

## Start here

Install from a clone ([installation guide](guides/INSTALLATION_GUIDE.md)), then process the three
newest episodes of a feed:

```bash
python -m podcast_scraper.cli <feed-url> --max-episodes 3 --output-dir output
```

To try the whole platform in a browser without a Python install, use the [Docker Compose
guide](guides/DOCKER_COMPOSE_GUIDE.md).

## Pages by task

| I want to | Read |
| :--- | :--- |
| Install and run the pipeline | [Installation guide](guides/INSTALLATION_GUIDE.md), [Docker Compose guide](guides/DOCKER_COMPOSE_GUIDE.md) |
| Look up a command or a setting | [CLI reference](api/CLI.md), [Configuration](api/CONFIGURATION.md), [Quick reference](guides/QUICK_REFERENCE.md) |
| Use the Python or HTTP API | [Python API](api/REFERENCE.md), [HTTP API](api/HTTP_API.md), [Service mode](api/SERVICE.md) |
| Serve a corpus in the Workbench | [Server guide](guides/SERVER_GUIDE.md) |
| Choose and configure providers | [ML provider reference](guides/ML_PROVIDER_REFERENCE.md), [Provider configuration](guides/PROVIDER_CONFIGURATION_QUICK_REFERENCE.md), [ML model comparison](guides/ML_MODEL_COMPARISON_GUIDE.md) |
| Upgrade a corpus or change what it serves | [Corpus upgrade framework](guides/CORPUS_UPGRADE.md), [Corpus change method](guides/CORPUS_CHANGE_METHOD.md) |
| Understand the design | [Architecture](architecture/ARCHITECTURE.md), [Database architecture](architecture/DATABASE.md), [Decision records](adr/index.md), [Design proposals](rfc/index.md) |
| Fix a problem | [Troubleshooting](guides/TROUBLESHOOTING.md), [Glossary](guides/GLOSSARY.md) |
| Contribute | [Development guide](guides/DEVELOPMENT_GUIDE.md), [Testing guide](guides/TESTING_GUIDE.md), [CI/CD](ci/index.md), [Engineering process](guides/ENGINEERING_PROCESS.md) |
| Extend it | [Provider implementation guide](guides/PROVIDER_IMPLEMENTATION_GUIDE.md), [Protocol extension guide](guides/PROTOCOL_EXTENSION_GUIDE.md), [API boundaries](api/BOUNDARIES.md), [API versioning](api/VERSIONING.md), [API migration guide](api/MIGRATION_GUIDE.md) |

## Features

- **Transcript downloads:** published transcripts from RSS feeds, including Podcasting 2.0
  transcript tags.
- **Transcription:** local Whisper, a self-hosted Whisper server, or a cloud provider (OpenAI,
  Gemini, Mistral, Deepgram Nova-3, Groq, or Moss, a speech-to-text service that also returns
  speaker labels), with an optional fallback chain and automatic chunking of oversized audio for
  API providers ([Audio pipeline guide](guides/AUDIO_PIPELINE_GUIDE.md)).
- **Audio preprocessing:** smaller files, silence removed and loudness normalised before
  transcription.
- **Translation:** a non-English episode gets an English transcript; the original is kept as
  `<base>.<lang>.*` ([Multilingual ingest](architecture/MULTILINGUAL_ARC.md)).
- **Summarization:** local models (the `transformers` summarisers BART and LED, or `summllama`, a
  Llama model tuned for summaries) or an LLM provider (`summary_provider` in
  [Configuration](api/CONFIGURATION.md)).
- **Knowledge graph extraction:** per-episode topic and entity graphs (`<episode>.kg.json`) and
  the `kg validate | inspect | export | entities | topics` commands
  ([RFC-055](rfc/RFC-055-knowledge-graph-layer-core.md)).
- **Metadata generation:** JSON or YAML metadata per episode.
- **Episode selection:** newest or oldest first, a publish-date window (`--since`, `--until`), an
  offset and `max_episodes` for large back catalogues ([Configuration, episode
  selection](api/CONFIGURATION.md#episode-selection-github-521)).
- **Multi-feed corpus:** many shows in one run, from `feeds` in YAML, `--feeds-spec`, or a
  repeated `--rss`; each feed under `<output_dir>/feeds/<stable_id>/`, one search index for the
  corpus, and a corpus manifest and run summary
  ([RFC-063](rfc/RFC-063-multi-feed-corpus-append-resume.md)). `corpus-status --output-dir
  <corpus>` inspects a corpus offline.
- **Hybrid search:** keyword (BM25) and dense-vector search fused by reciprocal rank fusion over
  one LanceDB index of transcript chunks, summary bullets, KG entities and KG topics
  ([RFC-090](rfc/RFC-090-hybrid-retrieval.md), [Semantic search guide](guides/SEMANTIC_SEARCH_GUIDE.md)).
- **Enrichment:** typed, opt-in enrichers that write structured outputs; this package registers
  `topic_cooccurrence_corpus` and extensions add more ([Enrichment layer
  guide](guides/ENRICHMENT_LAYER_GUIDE.md)).
- **Database:** Postgres holds app state and the corpus; `db` commands manage the schema and
  import file stores and file corpora; a deployment serves the corpus from rows ([Database
  architecture](architecture/DATABASE.md)).
- **Corpus upgrades:** ledgered migrations over files or over rows, each with a dry run, receipts
  and an undo; a change to corpus content is measured on a copy before it ships ([Corpus upgrade
  framework](guides/CORPUS_UPGRADE.md), [Corpus change method](guides/CORPUS_CHANGE_METHOD.md)).
- **Workbench:** a browser UI with Digest, Library, Search, Graph, Dashboard, Ops and Admin
  views; desktop only, 1024 px wide or more ([Server guide](guides/SERVER_GUIDE.md),
  [UXS-001](uxs/UXS-001-workbench.md)).
- **Resumable runs:** skip existing files (`--skip-existing`), resume a run (`--append`), and
  survive interruptions.
- **Operational hardening:** separate HTTP retries for media and RSS, episode retries on
  transient errors, timeouts, `--fail-fast` / `--max-failures`, structured JSON logs, and a
  `failure_summary` in `run.json` ([Configuration, download
  resilience](api/CONFIGURATION.md#download-resilience)).
- **Run tracking:** per-episode stage timings, run summaries, episode index files and
  download-retry counts in `metrics.json`.
- **Live pipeline monitor:** `--monitor` shows a dashboard in a separate process and writes
  `.pipeline_status.json`; the `[monitor]` extra adds heap profiling (`--memray`) and flame
  graphs ([Live pipeline monitor](guides/LIVE_PIPELINE_MONITOR.md)).
- **Reproducibility:** seed control, pinned model revisions and run manifests.
- **Security:** path validation, a model allowlist, safetensors preferred, and
  `trust_remote_code=False`.
- **Apple Silicon:** an exclusive mode for MPS (Metal Performance Shaders, the Apple GPU backend)
  serialises GPU work to avoid memory contention; on by default.
- **Diagnostics:** `doctor` checks the environment and dependencies.
- **Service mode:** a non-interactive mode for process managers and schedulers ([Service
  API](api/SERVICE.md)).
- **Docker Compose stack:** the Workbench, the API, an on-demand pipeline runner and mock feeds in
  one stack ([Docker Compose guide](guides/DOCKER_COMPOSE_GUIDE.md)).

## License

MIT License: see [LICENSE](https://github.com/chipi/podcast_scraper/blob/main/LICENSE). The
license covers the source code only; it grants no right to redistribute podcast content.

Source: [github.com/chipi/podcast_scraper](https://github.com/chipi/podcast_scraper). Bugs and
requests: [issues](https://github.com/chipi/podcast_scraper/issues).
