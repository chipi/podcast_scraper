# Podcast Scraper

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Personal Use Only](https://img.shields.io/badge/Use-Personal%20Only-orange)](docs/LEGAL.md)
[![codecov](https://codecov.io/gh/chipi/podcast_scraper/branch/main/graph/badge.svg)](https://codecov.io/gh/chipi/podcast_scraper)
[![Snyk Security](https://snyk.io/test/github/chipi/podcast_scraper/badge.svg)](https://snyk.io/test/github/chipi/podcast_scraper)

Podcast Scraper turns podcast feeds into a searchable corpus. It downloads each episode's
transcript from the RSS feed, transcribes the episodes that have none, writes summaries and
metadata, extracts a knowledge graph (KG: the topics and entities each episode discusses),
indexes everything for search, and serves it in the **Workbench**, a browser UI for whoever runs
the corpus. It runs on local models (Whisper, transformers, a local Ollama or vLLM server) or on
cloud APIs (OpenAI, Gemini, Anthropic, Mistral, DeepSeek, Grok, Groq, Qwen, Deepgram, or any
model behind a LiteLLM gateway).

It is for developers who want to build on podcast content: run the pipeline, query the corpus
from Python or HTTP, or add stages of their own.

This repository is the open platform: the pipeline, the corpus and its database, search, the
Workbench, and the **extension seams**, the points where an installed Python package adds
pipeline stages, routes and commands ([ADR-176](docs/adr/ADR-176-extension-seams-for-the-split.md)).
Speaker detection and diarization, grounded insights (insights tied to the transcript quotes
that support them), the identity ledger, ad cleaning and the advanced KG passes come from an
installed extension; without one, each of those steps does nothing.

> **Personal use only.** Downloaded content stays local and is not redistributed. See the
> [Legal Notice](docs/LEGAL.md).

## Try it in five steps

<a id="quickest-start-docker-compose"></a>

The Docker Compose stack runs the Workbench, the API and an on-demand pipeline runner, with
bundled mock feeds. It needs Docker and `make`; no Python, no Node and no provider keys.

1. Clone the repository:

   ```bash
   git clone https://github.com/chipi/podcast_scraper.git && cd podcast_scraper
   ```

2. Build the images:

   ```bash
   make stack-test-build
   ```

3. Start the stack:

   ```bash
   make stack-test-up
   ```

4. Open <http://127.0.0.1:8090>. The Workbench loads.

5. Run a first job:
   1. Click **Configuration** in the status bar.
   2. Under **Feeds**, add the bundled feed `http://mock-feeds/p01_fast_with_transcript.xml`.
   3. Under **Job Configuration → Profile**, choose `airgapped_thin` (local models, no cloud
      calls), then click **Save**.
   4. Open **Dashboard → Pipeline** and click **Run**.

   The **Library**, **Digest**, **Search** and **Graph** tabs fill in as the job runs.

To stop the stack and keep the corpus, run `make stack-test-down`. The
[Docker Compose guide](docs/guides/DOCKER_COMPOSE_GUIDE.md) covers cloud providers, the services
and troubleshooting.

## Run it from Python

To script runs or work on the code, install the package and use the CLI:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e ".[ml,llm,search]"
python -m podcast_scraper.cli https://example.com/feed.xml \
  --profile airgapped_thin --output-dir output --max-episodes 3 --no-vector-search
```

Replace `https://example.com/feed.xml` with a real feed URL. `airgapped_thin` uses local models
only, so the run needs no keys; it writes transcripts and metadata under `output/`. The search
index is built from the corpus database, so `--no-vector-search` skips it on a machine without
one.

The [installation guide](docs/guides/INSTALLATION_GUIDE.md) explains each step, the extras, the
provider keys, the output layout and other installers. To serve a corpus in the Workbench, see
the [Server Guide](docs/guides/SERVER_GUIDE.md).

## What it does

- **Transcripts:** published transcripts from RSS (including Podcasting 2.0 transcript tags),
  else transcription by local Whisper or a cloud provider.
  [Audio Pipeline Guide](docs/guides/AUDIO_PIPELINE_GUIDE.md)
- **Translation:** non-English episodes get an English transcript beside the original.
  [Multilingual ingest](docs/architecture/MULTILINGUAL_ARC.md)
- **Summaries and metadata:** per-episode summaries from local models or an LLM provider, and
  JSON or YAML metadata. [Configuration](docs/api/CONFIGURATION.md)
- **Knowledge graph:** per-episode topics and entities (`<episode>.kg.json`) and the `kg`
  command. [Knowledge Graph Guide](docs/guides/KNOWLEDGE_GRAPH_GUIDE.md)
- **Search:** hybrid keyword and semantic search over transcripts, summaries, entities and
  topics, in one LanceDB index. [Semantic Search Guide](docs/guides/SEMANTIC_SEARCH_GUIDE.md)
- **Many feeds, one corpus:** one run over many shows, with a corpus manifest and run summary.
  [Multi-feed corpus artifacts](docs/api/CORPUS_MULTI_FEED_ARTIFACTS.md)
- **Database:** Postgres holds app state and the corpus; a deployment serves the corpus from it.
  [Database architecture](docs/architecture/DATABASE.md)
- **Corpus upgrades:** migrations carry a corpus across releases, with a dry run, receipts and
  an undo. [Corpus upgrade framework](docs/guides/CORPUS_UPGRADE.md)
- **Enrichment:** opt-in enrichers that add structured signals to the corpus.
  [Enrichment Layer Guide](docs/guides/ENRICHMENT_LAYER_GUIDE.md)
- **Workbench:** Digest, Library, Search, Graph, Dashboard, Ops and Admin views over a corpus.
  [Workbench README](web/workbench/README.md)

The [documentation home](https://chipi.github.io/podcast_scraper/) lists every feature in detail.

## Documentation

| You want to | Read |
| --- | --- |
| Install and run the pipeline | [Installation guide](docs/guides/INSTALLATION_GUIDE.md) |
| Run the whole stack in Docker | [Docker Compose guide](docs/guides/DOCKER_COMPOSE_GUIDE.md) |
| Look up a command or a setting | [CLI reference](docs/api/CLI.md), [Configuration](docs/api/CONFIGURATION.md) |
| Use the Python API or the HTTP API | [Python API](docs/api/REFERENCE.md), [HTTP API](docs/api/HTTP_API.md) |
| Serve a corpus in the Workbench | [Server Guide](docs/guides/SERVER_GUIDE.md) |
| Understand the design | [Architecture](docs/architecture/ARCHITECTURE.md), [Database architecture](docs/architecture/DATABASE.md), [Decision records](docs/adr/index.md) |
| Fix a problem | [Troubleshooting](docs/guides/TROUBLESHOOTING.md) |
| Contribute | [Contributing](CONTRIBUTING.md), [Development Guide](docs/guides/DEVELOPMENT_GUIDE.md), [Repository layout](docs/guides/POLYGLOT_REPO_GUIDE.md) |
| Everything else | [Documentation site](https://chipi.github.io/podcast_scraper/) |

## License

MIT License: see [LICENSE](LICENSE). The license covers the source code only, not podcast
content downloaded with it. See the [Legal Notice](docs/LEGAL.md).

## About

The project began as a personal learning project in AI-assisted coding and in edge and cloud AI
and ML.
