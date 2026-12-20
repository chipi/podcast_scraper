# Troubleshooting Guide

Common issues and solutions for podcast_scraper development and usage.

---

## Quick Diagnosis

| Symptom | Likely Cause | Solution |
| ------- | ------------ | -------- |
| Tests skip with "model not cached" | ML models not preloaded | `make preload-ml-models` |
| `ModuleNotFoundError: transformers` | Missing ML dependencies | `pip install -e ".[ml]"` |
| Whisper fails silently | ffmpeg not installed | Install ffmpeg (see below) |
| `make visualize` fails / "cannot find dot" | Graphviz not installed | Install Graphviz (see below) |
| CI fails but local passes | Different Python/dependency versions | `make ci` locally |
| Memory errors in tests | ML models loading repeatedly | Use `@pytest.mark.serial` |
| Import errors after pull | Dependencies changed | `pip install -e ".[dev,ml]"` |
| Tests hang with `-s` flag | tqdm + parallel execution deadlock | Use `-v` instead, or `-n 0` |
| Oversized audio with an API provider | 25 MB request cap | API providers split oversized audio with the **AudioChunker** (#286); see [Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md) |
| No speakers, no diarization, no `gi.json`, or `no command named 'gi'` | Those stages come from an installed extension, which is not installed | Expected on a public-only install; see [Speaker, diarization and GI steps do nothing](#speaker-diarization-and-gi-steps-do-nothing) |
| Deepgram config validation error | Missing API key | Set `DEEPGRAM_API_KEY` or `--deepgram-api-key` |
| Pipeline hangs on transcription | No timeout configured | Set `transcription_timeout` in config |
| Pipeline hangs on summarization | No timeout configured | Set `summarization_timeout` in config |
| Need structured logs | Default logging format | Use `--json-logs` flag |
| Want to stop on first failure | Default continues on errors | Use `--fail-fast` flag |
| Want to limit failures | Default has no limit | Use `--max-failures N` flag |
| E2E phase of `test-fast` / `ci-fast` sits at high % a long time | Often Whisper / ML tests (not frozen); was xdist tail on one worker | See [E2E Testing Guide — E2E progress](E2E_TESTING_GUIDE.md#make-test-fast--make-ci-fast-and-e2e-progress); Makefile runs `ml_models` E2E sequentially |
| Unsure if environment is ready | Python, ffmpeg, cache, or models missing | Run `python -m podcast_scraper.cli doctor` (see below) |
| Workbench shows the API as healthy (no offline **Files** flow) but the API is down | Something else answered `/api/health` on port 8000 (proxy “healthy”) | Stop the other process or use the offline flow from a clean profile; E2E tests abort `/api/health` for determinism |
| `make test-ui-e2e` / Playwright “Executable doesn't exist” | Playwright browsers not installed | `cd web/workbench && npx playwright install firefox` |
| `make serve` / Vite “port already in use” | Another dev server on 5173 or 5174 | Stop the other process; Playwright E2E uses **5174** by config |
| CI lint step "Content code changed under a change record" red, or `make gates-changed` prints `FAIL change-record` | A content-code path changed with no open change record listing it | Open a record from `docs/wip/changes/TEMPLATE.md`; see [Corpus change method](CORPUS_CHANGE_METHOD.md#the-change-gate-the-procedure-is-enforced-not-remembered) |
| `NoCorpusDatabase` / `DatabaseNotConfigured` | The command needs a database URL and none is set | Set `PODCAST_DATABASE_PIPELINE_RW_URL` (index build, import) or `PODCAST_DATABASE_URL` (app state) |
| `upgrade run --database` exits 3, 4, 5 or 6 | 3: the outcome hook refused (not the first pending migration, applied set or code digest differs from the measured one). 4: the plan differs from the measured plan and no accept file covers it. 5: applied, but the row scoreboard's deltas are not the measured ones. 6: committed, an after-commit surface failed | Read the message; 5 names the undo, 6 is repaired with `upgrade surfaces --migration ID`; see [Corpus upgrade](CORPUS_UPGRADE.md#migrations-on-rows) |
| A migration's corpus-lease heartbeat fails and is retried | Another session of the migrating database role is open, so the lease beat cannot run | Close the other migrator session; a failed beat is logged and retried, and only a lapse past the lease's TTL aborts the run |
| `index-two-tier` exits 5 | The index write lock is held by another build or the pipeline's index update | Wait for it to finish, then run again |

---

## test-fast / ci-fast E2E progress near the end

**Symptom:** During the E2E step, pytest’s progress bar stays around 70–90% for a long time.

**Common cause:** Critical-path E2E includes **`@pytest.mark.ml_models`** tests (Whisper, spaCy, Transformers). With pytest-xdist, those often finish last on one worker, so most dots complete early and the bar barely moves while that worker runs (minutes on CPU). That is usually not a deadlock.

**What the Makefile does:** `make test-fast` / `make ci-fast` run E2E in two passes: **non-`ml_models`** in parallel, then **`ml_models`** with **`-n 1`**, so the second pass advances one test at a time. Details: [E2E Testing Guide — E2E progress](E2E_TESTING_GUIDE.md#make-test-fast--make-ci-fast-and-e2e-progress).

**If it still feels stuck:** Ensure models are cached (`make preload-ml-models`) so tests fail fast instead of downloading. Run the ML E2E slice alone with `-v` to see the current test:

```bash
E2E_TEST_MODE=fast .venv/bin/python -m pytest tests/e2e/ -m 'e2e and critical_path and ml_models' -n 1 -v --allow-hosts=127.0.0.1,localhost
```

**Alternative:** Run the test phase without parallelism (slow but reliable):

```bash
make format-check lint type security
E2E_TEST_MODE=fast $(PYTHON) -m pytest -m 'not nightly and ((not integration and not e2e) or (integration and critical_path) or (e2e and critical_path))' -n 0 --cov=podcast_scraper --cov-report=term-missing --disable-socket --allow-hosts=127.0.0.1,localhost --durations=20
```

**Can we delay shutdown so workers have time to finish?**
pytest-xdist does not expose a “grace period” or “wait N seconds before teardown”. The stall is inside xdist’s master–worker coordination; we can’t inject a delay from outside. So we cannot “delay by a few seconds” in xdist itself.

**Does changing the scheduler (e.g. `--dist loadfile`) fix it?**
No. Using a different distribution (e.g. by file instead of by test) is not a fundamental solution. The run can still get stuck, often at a different point (e.g. later in the run). The only reliable workarounds are fewer workers (e.g. 2), no parallelism (`-n 0`), or a timeout cap.

**Bounded run** – If you need parallelism and it still hangs, cap the run so it exits instead of hanging forever (Linux/macOS with `timeout` or `gtimeout`):

```bash
timeout 900 make test-fast   # Linux: exit after 15 min
gtimeout 900 make test-fast # macOS (brew install coreutils)
```

---

## Doctor command (Issue #379, #429)

The **`doctor`** subcommand runs environment and dependency checks so you can fix issues before running the pipeline. Use it after a fresh install, when switching machines, or when you see errors about ffmpeg, Python, or ML models.

### How to run

```bash
# Standard checks (Python, ffmpeg, permissions, cache, ML imports)
python -m podcast_scraper.cli doctor

# Also check network connectivity
python -m podcast_scraper.cli doctor --check-network

# Also try loading default Whisper and summarizer models once (slow; validates "can load each model")
python -m podcast_scraper.cli doctor --check-models
```

### What it checks

| Check | Purpose |
| ----- | ------- |
| **Python version** | Must be 3.12 or higher (same as `requires-python` in pyproject.toml). |
| **ffmpeg** | Required for audio processing and Whisper. Must be on PATH and runnable. |
| **Write permissions** | Creates a test file under `~/.podcast_scraper_test` to ensure the process can write. |
| **Model cache directory** | Verifies the Whisper/Transformers cache dir exists and is writable (e.g. `.cache/whisper` or `~/.cache/huggingface/hub`). |
| **ML dependencies** | Imports PyTorch, Transformers, Whisper, spaCy and prints versions (does not load models by default). |
| **Network** (optional, `--check-network`) | Opens a connection to confirm outbound connectivity. |
| **Model load** (optional, `--check-models`) | Loads the default Whisper model and default summarizer model once. Slow; use to confirm models download and load correctly. |

### Exit codes

- **0** – All checks passed.
- **1** – One or more checks failed. Fix the reported issues and run doctor again.

### When to use

- **After install** – Confirm Python 3.12+, ffmpeg, and (if using ML) cache and dependencies.
- **Before a long run** – Catch missing ffmpeg or a read-only cache early.
- **After "model not cached" or import errors** – Run `doctor` then `doctor --check-models` to verify models load.
- **When debugging CI or another machine** – Run doctor in that environment and share the output.

## Exit codes and partial failures (Issue #429)

The pipeline exits **0** when the run completes, even if some episodes failed (e.g. 404 audio, timeout). Exit **1** only for run-level failure (bad config, missing ffmpeg, unhandled exception). So `echo $?` after a run does not tell you whether every episode succeeded—only that the run finished.

**To see per-episode results:**

- Open `output_dir/run_<suffix>/index.json`: each episode has `status` (`ok` / `failed` / `skipped`) and on failure `error_type`, `error_message`, `error_stage`.
- Or use `run.json` in the same directory; it links to `index.json` via `index_file`.

**Flags:**

- `--fail-fast`: Stop after the first episode failure (run still exits 0 when it finishes).
- `--max-failures N`: Stop after N episode failures (run still exits 0 when it finishes).

See [Development Guide - CLI exit codes](DEVELOPMENT_GUIDE.md#cli-exit-codes-issue-429) for the full policy.

## ML Dependencies

### "Model not cached" Test Skips

**Symptom:** Tests skip with messages like "Whisper model not cached" or
"spaCy model not available".

**Solution:**

```bash
# Preload all ML models (requires network)
make preload-ml-models

# Verify models are cached (project-local cache)
ls -la .cache/whisper/          # Whisper models (tiny.en.pt, etc.)
ls -la .cache/huggingface/hub/  # Transformers models (bart, led)
python -c "import spacy; spacy.load('en_core_web_sm')"
```

**Note:** Models are cached in the project-local `.cache/` directory, not `~/.cache/`.
See `.cache/README.md` for cache structure details.

**Backup/Restore:** If you need to backup or restore your cache (e.g., when switching machines or after cleanup):

```bash
# Backup cache
make backup-cache

# Restore cache (interactive)
make restore-cache
```

See `.cache/README.md` for detailed backup/restore instructions.

### Whisper Model Download Fails

**Symptom:** Network errors when loading Whisper models.

**Solution:**

```bash
# Preload models using make target (recommended)
make preload-ml-models

# Or download model manually
python -c "import whisper; whisper.load_model('tiny.en')"

# Check project-local cache
ls .cache/whisper/

# Use smaller model for testing
python3 -m podcast_scraper.cli feed.xml --whisper-model tiny
```

### transformers/torch Import Errors

**Symptom:** `ModuleNotFoundError: No module named 'transformers'`

**Solution:**

```bash

# Install ML dependencies

pip install -e ".[ml]"

# Or for development

pip install -e ".[dev,ml]"
```

### Memory Issues with ML Models

**Symptom:** Tests crash with memory errors, or system becomes unresponsive.

**Causes:**

- Multiple tests loading same models in parallel
- Large models (LED, BART) consuming GPU/CPU memory
- GPU memory contention when both Whisper and summarization use MPS simultaneously
- Too many parallel workers for available RAM

**MPS Memory Contention (Apple Silicon):**

If you're experiencing crashes or memory errors on Apple Silicon when both Whisper and summarization use MPS:

```bash
# Enable MPS exclusive mode (default, but verify it's enabled)
export MPS_EXCLUSIVE=1

# Or in config file
# mps_exclusive: true
```

This serializes GPU work so transcription completes before summarization starts, preventing both models from competing for GPU memory. I/O operations (downloads, parsing) remain parallel.

**Memory estimates per test type:**

| Test Type | Per Worker | 8 Workers | Recommended RAM |
| --------- | ---------- | --------- | --------------- |
| Unit | ~100 MB | ~1 GB | 4 GB |
| Integration | ~1-2 GB | ~8-16 GB | 16 GB |
| E2E | ~1.5-3 GB | ~12-24 GB | 32 GB |

**Solutions:**

```bash
# Reduce parallel workers (default is 8)
PYTEST_WORKERS=4 make test-integration

# Set smaller batch sizes
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
```

**Parallelism configuration:**

The Makefile uses a memory-aware calculation that considers both available RAM and CPU:

- **Memory-aware**: Calculates workers based on available memory and memory per worker
  - Unit tests: ~100 MB per worker
  - Integration tests: ~1.5 GB per worker (ML models)
  - E2E tests: ~2 GB per worker (full pipeline)
- **CPU-based limit**: Reserves 2 cores for system, caps at 8 workers
- **Platform-aware**: More conservative on macOS (reduces workers by 1)
- **System reserve**: Reserves 4 GB for system operations
- Override with `PYTEST_WORKERS=N` environment variable

The calculation uses `scripts/tools/calculate_test_workers.py` which automatically
selects the optimal number of workers based on your system's available resources.

**Memory analysis script:**

```bash
# Analyze memory usage during tests
python scripts/tools/analyze_test_memory.py --test-target test-unit

# With limited workers
python scripts/tools/analyze_test_memory.py --test-target test-integration --max-workers 4
```

---

## Whisper / Transcription

### ffmpeg Not Found

**Symptom:** Whisper transcription fails silently or with "ffmpeg not found".

**Solution:**

```bash

# macOS

brew install ffmpeg

# Ubuntu/Debian

sudo apt install ffmpeg

# Verify installation

ffmpeg -version
```

### Graphviz (dot) Not Found

**Symptom:** `make visualize` or `make deps-graph` fails with "cannot find 'dot'" or similar.

**Cause:** Architecture dependency graphs are generated by [pydeps](https://github.com/thebjorn/pydeps), which requires the [Graphviz](https://graphviz.org/) `dot` binary.

**Solution:**

```bash
# macOS
brew install graphviz

# Ubuntu/Debian
sudo apt install graphviz

# Verify installation
dot -V
```

**Note:** Diagrams are not generated in CI; you must run `make visualize` locally and commit `docs/architecture/diagrams/*.svg`. CI runs `make visualize` and fails if diagrams are stale. See [Architecture visualizations](../architecture/diagrams/README.md) and the [Release checklist](DEVELOPMENT_GUIDE.md#release-checklist).

### Large Audio with API Transcription Providers

**Symptom:** An episode's audio is larger than an API provider accepts (OpenAI's upload cap is 25 MB).

**Cause:** Each API provider has a request size or duration cap.

**Solution:** Nothing to do by default: the pipeline splits oversized audio into chunks (`AudioChunker`, `utils/audio_payload_limits.py`) and joins the transcripts. Enabling audio preprocessing (`--enable-preprocessing`) shrinks the file first. Local Whisper has no upload cap. Details: [Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md).

### Ollama Provider Issues

#### "Ollama server is not running"

**Symptom:** Error message: "Ollama server is not running. Please start it with: ollama serve"

**Solution:**

```bash
# Start Ollama server (keep terminal open)
ollama serve

# Verify server is running
curl http://localhost:11434/api/tags

# In another terminal, test
ollama list
```

#### `ollama list` Hangs

**Symptom:** Command hangs with no output.

**Cause:** Ollama server is not running.

**Solution:**

```bash
# 1. Start Ollama server in separate terminal
ollama serve

# 2. Keep that terminal open, then in another terminal:
ollama list

# 3. If still hangs, check if server is responding
curl http://localhost:11434/api/tags
```

#### "Model 'llama3.3:latest' is not available"

**Symptom:** Error: "Model 'X' is not available in Ollama. Install it with: ollama pull X"

**Solution:**

```bash
# Pull the required model
ollama pull llama3.3:latest

# Verify it's available
ollama list

# Test the model
ollama run llama3.3:latest "Test"
```

#### Ollama Process Won't Die

**Symptom:** Can't kill Ollama process.

**Solution:**

```bash
# Kill by name
pkill ollama

# Or force kill
killall ollama

# Or find and kill manually
ps aux | grep ollama
kill <PID>

# If running as service (macOS)
brew services stop ollama
```

#### Slow Performance with Ollama

**Symptom:** Ollama inference is very slow.

**Solutions:**

1. **Use smaller model:**

   ```bash
   ollama pull llama3.1:8b       # Smallest, fastest (6GB+ RAM)
   # OR
   ollama pull llama3.2:latest   # Medium size (8GB+ RAM)
   ```

2. **Increase timeout:**

   ```yaml
   ollama_timeout: 600  # 10 minutes for slow models
   ```

3. **Check hardware:**
   - CPU-only inference is slow
   - Consider GPU acceleration if available
   - Use model size appropriate for your RAM

See [Ollama Provider Guide](OLLAMA_PROVIDER_GUIDE.md) for detailed troubleshooting.

---

## Test Failures

### Tests Pass Locally but Fail in CI

**Common causes:**

1. **Different Python version** - CI uses Python 3.12+
2. **Missing dependencies** - CI installs fresh each time
3. **Network calls** - CI blocks external network in unit tests
4. **File paths** - Hardcoded paths that don't exist in CI

**Debug steps:**

```bash

# Run full CI suite locally

make ci

# Run with same isolation as CI

make test-unit  # Network blocked for unit tests

# Check Python version

python --version
```

## Flaky Tests

**Symptom:** Tests pass sometimes, fail other times.

**Common causes:**

- Race conditions in parallel execution
- Shared state between tests
- Network timeouts

**Solutions:**

```bash

# Run serially to identify race conditions

pytest tests/integration/ -x -v --no-header

# Check for shared fixtures

grep -r "scope=" tests/conftest.py

# Add serial marker for problematic tests
# @pytest.mark.serial

```

### Test Hangs with `-s` Flag

**Symptom:** Tests hang indefinitely when using `-s` (no capture) with parallel execution.

**Root cause:** The `-s` flag disables pytest's output capturing. When combined with
pytest-xdist parallel execution (`-n auto`), this causes deadlocks because:

1. Multiple worker processes write to stdout/stderr simultaneously
2. No buffering means writes can interleave and block
3. Long-running progress bars in ML paths compete for terminal control
4. Terminal locking causes processes to wait indefinitely

**Historical note:** an earlier `InterceptedTqdm` / `_TqdmProgress`
scaffold and a `TQDM_DISABLE=1` setting in `tests/conftest.py` used to
guard against this. Both were removed once Whisper progress emission
was refactored (grep the tree: no `tqdm`, `InterceptedTqdm`,
`_TqdmProgress`, or `TQDM_DISABLE` remain). The workarounds below still
apply to any future stdout-interleaving hang under `-s`.

**Workarounds:**

```bash
# Use -v instead of -s (provides verbose output without hang)
pytest tests/unit/ -v

# Disable parallelism when using -s
pytest tests/unit/ -s -n 0

# Use sequential Makefile targets
make test-unit-sequential

# Use --tb=short for better error output
pytest tests/unit/ --tb=short

# For debugging, use --pdb instead
pytest tests/unit/ --pdb
```

---

## CI/CD Issues

### Pre-commit Hooks Failing

**Symptom:** Commits rejected by pre-commit hooks.

**Solution:**

```bash

# Run formatters

make format

# Fix markdown

make fix-md

# Run all checks

make lint
```

The hook also runs gitleaks, the `.env` guard, the identifier deny-list and the **corpus change
gate**. The gate refuses with `corpus change gate: content code staged without a ready change
record` when a staged content-code path (a migration, for example) has no open record listing it
with steps 1 to 5 done. Open a record from `docs/wip/changes/TEMPLATE.md` and list the path in it;
`python3 scripts/hooks/corpus_change_gate_hook.py --staged` prints which path and why. See
[Corpus change method](CORPUS_CHANGE_METHOD.md).

## Documentation Build Fails

**Symptom:** `mkdocs build` fails with import errors.

**Solution:**

```bash

# Install docs dependencies

pip install mkdocs mkdocs-material pymdown-extensions mkdocstrings mkdocstrings-python

# For API docs that import the package

pip install -e ".[ml]"
```

## Coverage Below Threshold

**Symptom:** CI fails with "Coverage below 70%".

**Solution:**

```bash

# Check current coverage

make test-unit
open htmlcov/index.html

# Identify uncovered code

coverage report --show-missing
```

---

## Development Environment

### Virtual Environment Issues

**Symptom:** Wrong Python version or packages not found.

**Solution:**

```bash

# Create fresh venv

rm -rf .venv
python3.12 -m venv .venv
source .venv/bin/activate

# Reinstall everything

make init
```

## Import Errors After Git Pull

**Symptom:** `ImportError` or `ModuleNotFoundError` after pulling changes.

**Solution:**

```bash

# Reinstall package in editable mode

pip install -e ".[dev,ml]"

# Or use make target

make init
```

## mypy Type Errors

**Symptom:** `make type` fails with type errors.

**Common fixes:**

```bash

# Update type stubs

pip install --upgrade types-requests types-PyYAML

# Check specific file

mypy src/podcast_scraper/your_file.py --show-error-codes
```

---

## Runtime Issues

### Configuration Not Loading

**Symptom:** CLI ignores config file settings.

**Debug steps:**

```bash

# Validate config file

python -c "import yaml; yaml.safe_load(open('config.yaml'))"

# Check for typos in keys

cat config.yaml

# Use verbose mode

python3 -m podcast_scraper.cli --config config.yaml -v
```

## Output Directory Errors

**Symptom:** "Permission denied" or "Directory not found".

**Solution:**

```bash

# Check directory exists and is writable

ls -la /path/to/output/
mkdir -p /path/to/output/

# Use absolute path

python3 -m podcast_scraper.cli feed.xml --output-dir /absolute/path/
```

## RSS Feed Parsing Errors

**Symptom:** "Invalid feed" or no episodes found.

**Debug steps:**

```bash

# Check feed is accessible

curl -I "https://example.com/feed.xml"

# Validate RSS format

python -c "import feedparser; print(feedparser.parse('https://example.com/feed.xml'))"
```

---

## Speaker, diarization and GI steps do nothing

**Symptom:** A run writes transcripts, summaries and metadata but no speaker names, no diarized screenplay, no ad-free transcript and no `gi.json`; `python -m podcast_scraper.cli gi` answers `no command named 'gi'; an installed extension may provide it`.

**Cause:** This repository registers no built-in stages for speaker detection and diarization, grounded insights (GIL), the identity ledger, the advanced KG passes, ad cleaning or audio sync (`src/podcast_scraper/builtin_stage_hooks.py`). An installed extension provides them through `Extension.pipeline_hooks`; without one each hook answers its plain default, so the settings that drive them (`diarize`, `speaker_detector_provider`, `generate_gi`, ...) are accepted and have no effect.

**Solution:** Install the extension that provides those stages. Summaries, metadata, KG extraction, the search index and the Workbench work without it.

---

## Getting Help

If your issue isn't covered here:

1. **Run doctor** to capture environment state:

   ```bash
   python -m podcast_scraper.cli doctor --check-network > doctor_output.txt 2>&1
   # Optionally include model load check (slow):
   python -m podcast_scraper.cli doctor --check-models >> doctor_output.txt 2>&1
   ```

   Attach `doctor_output.txt` when opening an issue.

2. **Search existing issues:**
   [GitHub Issues](https://github.com/chipi/podcast_scraper/issues)

3. **Check logs:**

   ```bash
   # Enable debug logging
   export LOG_LEVEL=DEBUG
   python3 -m podcast_scraper.cli ...
   ```

4. **Open a new issue** with:
   - Python version (`python --version`)
   - OS and version
   - Full error message/traceback
   - Steps to reproduce
   - Doctor output if relevant (see step 1)

---

## Related Documentation

- [Testing Guide](TESTING_GUIDE.md) - Test execution and debugging
- [Development Guide](DEVELOPMENT_GUIDE.md) - Environment setup
- [CI/CD](../ci/index.md) - Pipeline configuration
- [Dependencies Guide](DEPENDENCIES_GUIDE.md) - Package management
