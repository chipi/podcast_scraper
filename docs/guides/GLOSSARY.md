# Glossary

Key terms and concepts used throughout the podcast_scraper codebase and documentation.

---

## Architecture Terms

### Provider

A modular implementation of a specific capability (transcription, speaker detection,
summarization). Providers implement protocols and can be swapped without changing
calling code.

**Examples:** `MLProvider` (local Whisper and transformer summaries), `OpenAIProvider`,
`TailnetDgxWhisperTranscriptionProvider`

**See:** [Provider Implementation Guide](PROVIDER_IMPLEMENTATION_GUIDE.md)

### Protocol

A Python `typing.Protocol` that defines the interface a provider must implement.
Enables duck typing and dependency injection.

**Examples:** `TranscriptionProvider` (`transcription/base.py`) and `SummarizationProvider`
(`summarization/base.py`). The `SpeakerDetector` protocol belongs to the installed extension.

**See:** [Protocol Extension Guide](PROTOCOL_EXTENSION_GUIDE.md)

### Pipeline

The orchestrated sequence of operations that processes podcast episodes: RSS parsing → speaker
detection (extension) → transcript download or transcription → diarization and naming
(extension) → translation → summarization → grounded insights (extension) → knowledge graph →
bridge (extension) → feed finalize. The numbered steps are in
[Pipeline and workflow](PIPELINE_AND_WORKFLOW.md).

**Entry point:** `run_pipeline()` in `src/podcast_scraper/workflow/orchestration.py`, re-exported
from `podcast_scraper`

### Extension

An installed Python package that adds stages to the pipeline and routes to the server through the
extension seam ([ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)). Speaker detection,
diarization, the ad cut, grounded insights and the bridge come from an extension. This repository
runs without one; each missing stage then answers a plain default.

### Stage hook

A function slot in `podcast_scraper.stage_hooks` that an extension fills (for example
`adfree_base`, `episode_insights`, `screenplay`). The first owner that sets a hook answers it;
without one the hook returns its default (unchanged text, `None`, or an empty list).

### Diarization

Assigning anonymous voice labels (`SPEAKER_00`, `SPEAKER_01`, …) to stretches of the audio, so a
transcript can say who spoke. Naming those voices (host, guest, a name) is a separate step. Both
come from the extension, except the native speaker labels that Deepgram and Moss return in the
transcription call.

### Screenplay

A transcript formatted as speaker-labelled turns (`screenplay: true`). It is built from diarized
labels, from a provider's native labels, or, as a fallback, by rotating speakers on silence gaps
(`screenplay_gap`).

### Ad-free transcript

The transcript with sponsor reads and ad breaks cut (`<base>.adfree.txt`), written by the
extension's ad cut. Character offsets in grounded insights and quotes are positions in this text.

### Turns

The speaker-turns artifact `<base>.turns.json`: one record per stretch of one speaker, with
offsets into the transcript text.

### Grounded insight (GI)

A takeaway extracted from an episode with the verbatim quotes that support it (`gi.json`). See the
[GI ontology](../architecture/gi/ontology.md).

### Knowledge graph (KG)

Per-episode topics, people, organizations and objects with their links (`*.kg.json`). See the
[Knowledge Graph Guide](KNOWLEDGE_GRAPH_GUIDE.md).

### Bridge

`<base>.bridge.json`: the per-episode join table of canonical identifiers (`person:`, `topic:`,
`org:`) that lets the KG and GI artifacts refer to the same people
([ADR-086](../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md)).

### Translation unit and ledger

A unit is a group of sentences inside one speaker turn, translated in one call. `<base>.translation.json` is the
ledger: one record per unit (status `ok` or `failed`, the model and prompt that produced it) and
the episode's status (`translated`, `pending`, `failed` or `skipped`). English replaces
`<base>.txt` only when every unit succeeded. See [Multilingual Arc](../architecture/MULTILINGUAL_ARC.md).

### Config

Pydantic model that holds all configuration options. Can be loaded from CLI arguments,
YAML/JSON files, or environment variables.

**See:** [Configuration Guide](../api/CONFIGURATION.md)

---

## Testing Terms

### Critical Path

The minimal set of tests that verify core functionality. Used for fast CI feedback.
Marked with `@pytest.mark.critical_path`.

**See:** [Critical Path Testing Guide](CRITICAL_PATH_TESTING_GUIDE.md)

### E2E Test

End-to-end test that exercises the full system with real HTTP calls and actual ML
models. Uses the E2E test server for mocking external APIs.

**Marker:** `@pytest.mark.e2e`

**See:** [E2E Testing Guide](E2E_TESTING_GUIDE.md)

### E2E Server

A FastAPI test server (`tests/e2e/e2e_server.py`) that mocks external APIs (OpenAI,
RSS feeds) for E2E testing without hitting real endpoints.

### Integration Test

Test that verifies component interactions with mocked external dependencies. Uses
real internal code but mocks network, filesystem, and ML models.

**Marker:** `@pytest.mark.integration`

**See:** [Integration Testing Guide](INTEGRATION_TESTING_GUIDE.md)

### Unit Test

Test that verifies a single function or class in isolation. All dependencies are
mocked. Fast and deterministic.

**Marker:** `@pytest.mark.unit`

**See:** [Unit Testing Guide](UNIT_TESTING_GUIDE.md)

### Serial Marker

`@pytest.mark.serial` - Forces test to run sequentially (not in parallel). Used for
tests that consume significant memory or have shared state.

### Test Fixture

Pytest fixture that provides test data or setup. Defined in `conftest.py` files.

**Examples:** `sample_episode`, `mock_config`, `temp_output_dir`

---

## ML Terms

### Model Preloading

Process of downloading and caching ML models before running tests. Prevents network
calls during test execution.

**Command:** `make preload-ml-models`

**See:** [RFC-028](../rfc/RFC-028-ml-model-preloading-and-caching.md)

### Whisper

OpenAI's open speech-to-text model, used for transcription when a feed does not provide a usable
transcript. Two paths run it. The local path (`transcription_provider: whisper`) loads an
`openai-whisper` model named by `whisper_model` (default `base.en`; sizes `tiny` to `large`). The
self-hosted GPU path (`tailnet_dgx_whisper`) calls a faster-whisper-server whose model is
`dgx_whisper_model` (default `Systran/faster-whisper-large-v3`).

### spaCy

NLP library used for Named Entity Recognition (NER). The speaker stage the extension provides uses
it to find host and guest names, and the KG prompt can be seeded with its person and organization
candidates.

**Model:** `ner_model`, default `en_core_web_trf` (`config.py`, `PROD_DEFAULT_NER_MODEL`). The
smaller `en_core_web_sm` is the test default (`TEST_DEFAULT_NER_MODEL` in `config_constants.py`).

### BART / LED

Transformer models used for summarization.

- **BART:** `facebook/bart-large-cnn` - Short document summarization
- **LED:** `allenai/led-base-16384` - Long document summarization

---

## CI/CD Terms

### Two-Tier Testing

CI strategy where PRs run fast critical-path tests, and main branch runs full test
suite.

**See:** [CI/CD](../ci/index.md)

### Path Filtering

GitHub Actions feature that only triggers workflows when specific files change.
Reduces unnecessary CI runs.

### Pre-commit Hook

Git hook that runs checks (formatting, linting) before allowing commits.

**Config:** `.pre-commit-config.yaml`

---

## File/Directory Terms

### `.test_outputs/`

Directory where test-generated files are written. Gitignored.

### `.build/`

Directory for build artifacts (docs site, distributions, coverage reports). Gitignored.

### `.cache/`

ML model cache directory within the project. Alternative to `~/.cache/`.

### `conftest.py`

Pytest configuration file containing fixtures and hooks. Can exist at multiple levels
(root, per-directory).

---

## Configuration Terms

### RSS Feed

XML feed that lists podcast episodes with metadata and media URLs. Ingestion in this repo:
[RSS and feed ingestion guide](RSS_GUIDE.md).

### Podcast 2.0 Transcript Tag

RSS extension that provides transcript URLs directly in the feed XML. Discovery is described in
[RSS_GUIDE](RSS_GUIDE.md) and download behavior in [RFC-003: Transcript downloads](../rfc/RFC-003-transcript-downloads.md).

### Output Directory

Where podcast_scraper writes downloaded transcripts, metadata, and summaries.

**CLI:** `--output-dir`

**Config:** `output_dir`

### Skip Existing

Option to skip processing episodes that already have output files.

**CLI:** `--skip-existing`

**Config:** `skip_existing: true`

---

## Code Style Terms

### Black

Python code formatter. Enforces consistent style.

**Line length:** 100 characters

### isort

Python import sorter. Groups and orders imports.

### flake8

Python linter for style and error checking.

### mypy

Static type checker for Python.

### markdownlint

Linter for Markdown files. Config in `.markdownlint.json`.

---

## Related Documentation

- [Architecture](../architecture/ARCHITECTURE.md) - System design overview
- [Development Guide](DEVELOPMENT_GUIDE.md) - Development workflow
- [Testing Guide](TESTING_GUIDE.md) - Test execution reference
