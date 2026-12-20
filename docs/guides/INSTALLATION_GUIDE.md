# Install and run the pipeline

This guide installs the Python package from a clone and runs the pipeline from the command line.
It is for developers and for anyone who scripts runs without the browser. At the end you have a
working install and a first corpus on disk. To try the whole platform in a browser without a
Python install, use the [Docker Compose guide](DOCKER_COMPOSE_GUIDE.md) instead.

## Before you start

- **Python 3.12 or later** (`requires-python = ">=3.12"` in `pyproject.toml`). Check with
  `python3 --version`.
- **ffmpeg**, for local Whisper transcription only: `brew install ffmpeg` (macOS),
  `apt install ffmpeg` (Debian, Ubuntu), or a build from [ffmpeg.org](https://ffmpeg.org/download.html).
  Cloud transcription does not need it.
- **Graphviz**, only to regenerate the architecture diagrams (`make visualize`, also run by
  `make release-docs-prep`): `brew install graphviz` or `apt install graphviz`.

## Extensions and a public-only install

An **installed extension** is a separate Python package that adds pipeline stages, subcommands,
corpus migrations and server routes through this package's extension seams
([ADR-168](../adr/ADR-168-installed-extensions.md),
[ADR-174](../adr/ADR-174-extension-corpus-migrations.md),
[ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)). A **public-only install** is this
package with no extension installed. It ingests, transcribes, summarises, builds the knowledge
graph and the search index, and serves them. Speaker detection and diarization, grounded
insights, the identity ledger, ad cleaning and topic clustering come from an extension; on a
public-only install those steps do nothing.

## Choose the extras

The core install (`pip install -e .`) is the pipeline framework only. Models and provider SDKs
come with extras:

| You want | Install | What it adds |
| --- | --- | --- |
| Cloud APIs | `pip install -e ".[llm]"` | The OpenAI, Gemini, Anthropic, Mistral and Deepgram SDKs, and `httpx` |
| Local models | `pip install -e ".[ml]"` | Whisper, spaCy, torch, transformers, sentence-transformers |
| Corpus search | `pip install -e ".[search]"` | torch, sentence-transformers and LanceDB, to build the `search/` index |
| Both, with search | `pip install -e ".[ml,llm,search]"` | All of the above |
| The Workbench API | `pip install -e ".[dev]"` | FastAPI and uvicorn for `serve` |
| Monitor profiling | `pip install -e ".[monitor]"` | `py-spy` and `memray` for `--monitor` / `--memray`; `--monitor` alone does not need it |
| Development | `pip install -e ".[dev,ml,llm]"` | What `make init` installs |

`[ml]` does not include LanceDB; add `[search]` to build a search index.

## Install

1. Clone the repository and check out the newest release:

   ```bash
   git clone https://github.com/chipi/podcast_scraper.git
   cd podcast_scraper
   git checkout "$(git tag --sort=-v:refname | head -1)"
   ```

   To work on unreleased changes, stay on `main` instead.

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Upgrade the build tools. An editable install of a `pyproject.toml` project needs a current
   `setuptools`:

   ```bash
   pip install --upgrade pip setuptools wheel
   ```

4. Install with the extras you chose:

   ```bash
   pip install -e ".[ml,llm,search]"
   ```

5. Check the install:

   ```bash
   python -m podcast_scraper.cli --help
   ```

   The command prints the CLI's usage. `python -m podcast_scraper.cli doctor` checks the
   environment and the optional dependencies.

Other installers work from the same clone: `pipx install -e ".[llm]"` installs the CLI in an
isolated environment, and `uv venv && uv pip install -e ".[llm]"` replaces steps 2 to 4.

## Set provider keys

Cloud providers read their keys from the environment or from a `.env` file at the repository
root:

```bash
cp config/examples/.env.example .env
```

Then set the keys for the providers you use, for example `OPENAI_API_KEY`, `GEMINI_API_KEY` or
`DEEPGRAM_API_KEY` (for `--transcription-provider deepgram`). `config/examples/.env.example`
lists every variable with its default, including `LOG_LEVEL`, `OUTPUT_DIR` and `CACHE_DIR`.

Local models need no keys.

## Run the pipeline

<a id="typical-run-profile-operator-config--feed-list"></a>

### A typical run: profile, operator config and feed list

Most runs combine three inputs: a packaged **profile** (defaults), your own **operator config**
(overrides) and a **feed list**. The CLI merges them; you do not merge YAML by hand.

1. Write a small operator config, `my_operator.yaml`:

   ```yaml
   output_dir: output
   max_episodes: 3
   vector_search: false   # the search index needs the corpus database; see "Build a search index"
   ```

2. Copy the example feed list and replace its `example.com` URLs with the feeds you want:

   ```bash
   cp config/examples/feeds.spec.example.yaml my_feeds.yaml
   ```

3. Run the pipeline with the local-only profile:

   ```bash
   python -m podcast_scraper.cli \
     --profile airgapped_thin \
     --config my_operator.yaml \
     --feeds-spec my_feeds.yaml
   ```

   `airgapped_thin` runs local models only, so it needs `[ml]` and no keys. When the run
   finishes, `output/` holds the transcripts, metadata and run files ([What a run
   writes](#what-a-run-writes)).

What each flag does, the other profiles and the ways to give the feed list are in the [CLI
reference](../api/CLI.md#typical-run-profile-operator-config--feed-list). A config file can also
hold the feed URLs itself (`rss`, `rss_urls` or `feeds`); then `--config` alone is enough.
`config/examples/config.example.yaml` lists every operator option with comments. It also sets
speaker and grounded-insight (GI) keys, which do nothing without an installed extension.

### Single-feed runs from the command line

Replace `https://example.com/feed.xml` with a feed URL.

```bash
# Download published transcripts; transcribe missing ones with local Whisper
python -m podcast_scraper.cli https://example.com/feed.xml

# Only download published transcripts
python -m podcast_scraper.cli https://example.com/feed.xml --no-transcribe-missing

# Transcripts, summaries and metadata with local models
python -m podcast_scraper.cli https://example.com/feed.xml \
  --generate-metadata --generate-summaries

# The same with OpenAI (needs OPENAI_API_KEY); use gemini for Gemini
python -m podcast_scraper.cli https://example.com/feed.xml \
  --transcription-provider openai --summary-provider openai \
  --generate-metadata --generate-summaries
```

Every flag is in the [CLI reference](../api/CLI.md); every config key is in
[Configuration](../api/CONFIGURATION.md).

## What a run writes

A run writes transcripts under `transcripts/`, per-episode metadata and knowledge graphs under
`metadata/`, the search index under `search/`, and run tracking files (`run.json`, `index.json`,
`metrics.json`) under `--output-dir`. The full layout, including a multi-feed corpus, is in the
[CLI reference](../api/CLI.md#output-layout).

## Browse the corpus in the Workbench

The Workbench is a Node app under `web/workbench/`, served by the Python API. Its install is
separate from the package's ([Repository layout](POLYGLOT_REPO_GUIDE.md)).

1. Install the API extra and build the UI once:

   ```bash
   pip install -e ".[dev]"
   (cd web/workbench && npm install && npm run build)
   ```

2. Start the server on the run's output directory:

   ```bash
   python -m podcast_scraper.cli serve --output-dir output
   ```

   The app's own routes (`/api/app/*`) keep their state in Postgres: set
   `PODCAST_DATABASE_URL` first, or run `make serve-api`, which starts a local dev database.

3. Open <http://127.0.0.1:8000>, enter the same directory as the corpus path in the status bar,
   and click **List**. The graph artifacts the server finds there are listed.

The interactive OpenAPI page is at `/docs`. For development, `make serve SERVE_OUTPUT_DIR=output`
runs the API and the Vite dev server together, with hot reload. `make test-ui` runs the
Workbench's unit tests and `make test-ui-e2e` its browser tests. Search and index statistics need
the `[search]` extra as well. Details: [Server Guide](SERVER_GUIDE.md),
[Workbench README](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md).

## Build a search index

The search index is built from the corpus rows in Postgres, not from the files. A run with
`vector_search` on, or `python -m podcast_scraper.cli index`, needs
`PODCAST_DATABASE_PIPELINE_RW_URL`, and stops with `NoCorpusDatabase` without it. A corpus held
only as files is imported first with `db import-corpus`; the
[Semantic Search Guide](SEMANTIC_SEARCH_GUIDE.md) gives the commands.

**Offline.** The index build calls the embedder with `allow_download=False`, so the embedding model must
already be in the Hugging Face cache. Before an offline run, run `make preload-ml-models`
without `SKIP_GIL=1` (that flag also skips the embedding models). If you set `HF_HUB_CACHE`, use
the same value when preloading and when running. See the
[Semantic Search Guide](SEMANTIC_SEARCH_GUIDE.md).

## Deepgram transcription

`[llm]` includes `deepgram-sdk`:

```bash
export DEEPGRAM_API_KEY=...
python -m podcast_scraper.cli --transcription-provider deepgram https://example.com/feed.xml
```

Speaker diarization is not part of this install: the diarization stage comes from an installed
extension, and without one the speaker stage does nothing. See the
[Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md).

## Run the pipeline in a single container

To run the pipeline as a service started by an external scheduler (cron, systemd), build the
pipeline image and mount a config and an output directory:

```bash
docker build --build-arg INSTALL_EXTRAS=llm -f docker/pipeline/Dockerfile -t podcast-scraper:llm .
docker run -v ./config.yaml:/app/config.yaml -v ./output:/app/output \
  -e OPENAI_API_KEY=... podcast-scraper:llm
```

`INSTALL_EXTRAS=ml` builds the image with local models. The
[Docker Service guide](DOCKER_SERVICE_GUIDE.md) covers this style, and the
[Docker Variants guide](DOCKER_VARIANTS_GUIDE.md) compares the images.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'podcast_scraper'` | Activate the virtual environment, install with `pip install -e ".[…]"`, and run `python -m podcast_scraper.cli` with the environment's `python`. |
| `editable mode currently requires a setuptools-based build` | Run `pip install --upgrade pip setuptools wheel`, then install again. |
| Python older than 3.12 | Create the environment with a newer interpreter: `python3.12 -m venv .venv`. |

More in the [Troubleshooting guide](TROUBLESHOOTING.md).
