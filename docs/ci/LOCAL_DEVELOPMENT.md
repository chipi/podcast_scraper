# Local Development & Debugging

This document covers local development setup, pre-commit hooks, and debugging CI failures.

For the workflows and what triggers them, see the [Overview](OVERVIEW.md).

---

## Exit Codes in CI

The CLI returns standard exit codes that CI/CD pipelines can use:

- **Exit code 0**: Success (pipeline completed successfully)
- **Exit code 1**: Error (validation, configuration, or pipeline failure)

GitHub Actions workflows automatically handle exit codes - a non-zero exit code will fail the job. For detailed exit code semantics and usage examples, see the [CLI Reference - Exit Codes](../api/CLI.md#exit-codes-issue-379).

## Local Development

### Automatic Pre-commit Checks

**Prevent linting failures before they reach CI!**

Install the git pre-commit hook to automatically check your code before every commit:

```bash
# One-time setup
make install-hooks
```

The hook runs:

- **Black** formatting check (staged `.py` files only)
- **isort** import sorting check (staged `.py` files only)
- **flake8** linting (staged `.py` files only)
- **markdownlint** (if installed; staged `.md` files only)
- **mypy** on the **entire** repo (`mypy .`), with `PYTHONPATH` including the repo root -- same as CI `make type`. Any error fails the commit, not only errors in staged files.
- **JSON and YAML validation** (staged files), the test-infrastructure validation, and **actionlint** on staged workflow files.
- **Secret checks**: a secret-pattern scan over every staged file, **gitleaks** on the staged index, a guard against a tracked `.env`, and the identifier deny-list.
- **Corpus change gate**: staged content code (a migration, for example) needs an open change record with steps 1 to 5 done. The hook refuses with "content code staged without a ready change record"; see the [Corpus change method](../guides/CORPUS_CHANGE_METHOD.md).
- **120-second watchdog timeout** (RFC-074): if any check hangs (e.g. `black --check` stuck on APFS lock contention), the hook kills the process group and exits with an error instead of hanging indefinitely.
- **Process group cleanup**: on exit (normal, interrupt, or timeout), the hook sends `kill -- -$$` to terminate all child processes.

**If any check fails, the commit is blocked** until you fix the issues.

### Skip Hook (Not Recommended)

```bash
# Skip pre-commit checks for a specific commit (not recommended)
git commit --no-verify -m "your message"
```

If the hook fails on formatting, auto-fix and commit again:

```bash
make format
git commit -m "your message"
```

### Changed-files gates

```bash
make gates-changed            # gates for what changed vs origin/main
make gates-changed STAGED=1   # the staged files only
make gates-changed SINCE=<ref>
```

It checks only the changed files (Black, isort, flake8, mypy, docstrings, the tests naming a
changed module, markdownlint, `make docs`, viewer tests and type check, actionlint) and ends with
`GATES: PASS` or `GATES: FAIL`. It includes the change-record check, so a content-code change with
no open record fails here as it would in CI, and the record-stamp check when a record changed.
`make ci-local` runs this repository's Python suites the way CI does (`SUITES=unit|integration|e2e|all`)
and ends with `CI-LOCAL: PASS` or `CI-LOCAL: FAIL`.

### Local CI targets

```bash
# Run full CI suite (matches GitHub Actions Python application + Stack test sequence)
# - Runs unit + critical path integration + critical path e2e tests
# - Plus: test-ui (Vitest), test-ui-e2e (Playwright), build-viewer
# - Plus: stack-test-ml-ci (full Docker stack + ml pipeline + always-teardown)
# - Full local parity with the two-workflow GitHub Actions chain
# - ~20-30 min. Run before merge for changes that touch pipeline/Docker/routes.
make ci

# Fast CI checks (quick feedback during development)
# - Skips cleanup, Playwright, coverage, and stack-test (Docker)
# - Runs unit + critical path integration + critical path e2e (no coverage)
# - Plus: test-ui (Vitest), build-viewer (catches vue-tsc strict errors)
# - ~6-10 min. Use for quick validation during development.
make ci-fast

# Viewer-iteration CI checks (Playwright + viewer build, no Python e2e)
# - test-fast-no-py-e2e + test-ui + test-ui-e2e (Playwright, Chrome)
# - ~8-12 min. Use for viewer-heavy PRs where Python e2e is unaffected.
make ci-ui-fast

# Complete CI suite (all tests including slow/ml_models)
# - Cleans cache first (clean-all)
# - Runs all tests: unit + integration + e2e (all slow/fast variants)
# - Plus: test-ui, test-ui-e2e, build-viewer (now aligned with _ci_body)
# - Use for complete validation before releases
make ci-clean

# One-shot stack-test variants (Docker compose + Playwright)
# - stack-test-ml: airgapped/whisper-tiny pipeline; no API keys; ~5-10 min
# - stack-test-cloud-thin: cloud_thin profile (LLM); needs .env keys; ~15-20 min
# - stack-test-ml-ci: same as stack-test-ml but always tears down; used by `make ci`
make stack-test-ml
make stack-test-cloud-thin

# After any stack-test work: tear the stack down and kill this repository's
# orphan build and Playwright processes
make stack-test-reap

# Standalone viewer production bundle check
# - vue-tsc -b && vite build inside web/workbench
# - Catches strict TypeScript regressions that vitest/playwright skip
# - Already wired into every ci* target above
make build-viewer

# Individual checks (same as CI)
make format-check  # Black & isort
make lint          # flake8
make lint-markdown # markdownlint
make type          # mypy
make security      # bandit & pip-audit
make complexity    # radon cyclomatic complexity
make deadcode      # vulture dead code detection
make docstrings    # interrogate docstring coverage
make spelling      # codespell spell checking
make quality       # all quality checks (complexity, deadcode, docstrings, spelling)
make test-unit     # pytest with coverage (parallel, unit tests only)
make test-integration      # All integration tests (parallel, with re-runs)
make test-e2e             # All E2E tests (parallel, with re-runs, network guard)
make docs          # mkdocs build
make build         # package build

# For debugging: use pytest directly with -n 0 for sequential execution
```

- **`make gates-changed`**: Checks what you changed, including the change record; run it first.
- **`make ci-fast`**: Quick feedback and the default gate before pushing (unit + fast integration + fast e2e, no coverage).
- **`make ci`**: Full local parity with the GitHub Actions chain, including the Docker stack test; run it before merge for changes that touch the pipeline, Docker or routes.
- **`make ci-clean`**: Complete validation with all tests including slow/ml_models tests (unit + integration + e2e, all variants), use before releases

## Local CI Validation Flow

```mermaid
graph TD
    A[Local Development] --> B{git commit}

    B --> C[Pre-commit Hook]
    C --> C1[format-check]
    C --> C2[lint]
    C --> C3[lint-markdown]
    C --> C4[type]

    C1 & C2 & C3 & C4 --> D{Hook Pass?}
    D -->|No| E[Commit Blocked]
    E --> F[make format to fix]
    F --> A

    D -->|Yes| G[Commit Created]
    G --> H[git push]

    H --> I{make ci}
    I --> J[All CI Checks]
    J --> K{CI Pass?}
    K -->|Yes| L[PR Ready]
    K -->|No| M[Fix Issues]
    M --> A

    style L fill:#90EE90
    style E fill:#FFB6C6
    style M fill:#FFB6C6
    style G fill:#87CEEB
```

## Benefits

### Prevention

- **Pre-commit hooks:** Catch issues before they're committed
- **Local CI validation:** `make ci` runs full suite before push
- **Auto-fix formatting:** `make format` fixes issues automatically

### Speed

- **Parallel execution:** All independent jobs run simultaneously
- **Caching:** Pip cache for faster dependency installation
- **Early feedback:** Fast lint job without ML dependencies

### Reliability

- **Reproducible:** Same checks run locally via `make ci`
- **Isolated:** Jobs don't depend on each other (except docs deploy)
- **Clean environment:** Each job starts fresh, post-cleanup prevents cache pollution

### Security

- **Multi-layered:** CodeQL + bandit + safety
- **Continuous:** Weekly scheduled scans
- **Early detection:** Security checks on every PR

### Documentation

- **Validated:** Docs build checked on every PR
- **Automated:** Deployment on merge to main
- **Complete:** Code + architecture + API reference

### Developer Experience

- **Fast feedback:** Lint results in 2-3 minutes
- **Local parity:** `make ci` runs same checks as GitHub
- **Quick iteration:** `make ci-fast` for rapid development feedback
- **Clear errors:** Strict mode for docs and type checking

---

## Process Safety for ML Workloads (RFC-074)

ML model loading (spaCy, Transformers, Whisper) triggers heavy filesystem
I/O that can cause macOS APFS kernel lock contention. Processes can enter
uninterruptible wait (`UE` state) where `kill -9` has no effect. Repeated
`make` invocations amplify this into a pileup that can crash the system.

### Diagnostic commands

```bash
make check-zombie      # Detect unkillable (UE state) Python processes
make check-spotlight   # Verify Spotlight indexing is disabled (macOS)
make cleanup-processes # Kill leftover Python/test processes
```

Run `make check-zombie` after any session where processes appeared stuck.
If it reports UE processes, reboot is the only option -- then run Disk
Utility First Aid on the boot volume.

### What the build system does automatically

- `cleanup-processes` runs as a prerequisite to every `ci` and `ci-fast`
  invocation
- No ML library imports happen at Makefile parse time (so `make help`
  completes in under 1 second with zero Python processes)
- Pytest runs with offline HF enforced via `tests/conftest.py`
  (`HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`); the `make ci` cache probe
  passes those variables only for its inline Python check. Preload and
  `make hf-hub-smoke-test` unset them so Hub downloads are not blocked
- The pre-commit hook has a 120-second watchdog timeout and kills its
  process group on exit

### Recommended system settings (macOS)

Disable Spotlight indexing on ML cache directories to reduce APFS lock
contention:

```bash
# Option A: Disable Spotlight entirely
sudo mdutil -a -i off

# Option B: Exclude specific directories in System Settings > Spotlight > Privacy
# ~/.cache/huggingface
# ~/.cache/whisper
# .venv/
```

### Cursor session hook

A `sessionStart` hook in `.cursor/hooks.json` runs `make check-zombie`
logic at the start of every Cursor chat session. If UE processes are
detected, the agent warns you immediately before doing any work that
could make the situation worse.

### Recovery runbook

Full recovery steps: [RFC-074 Recovery Runbook](../rfc/RFC-074-process-safety-ml-workloads-macos.md#recovery-runbook).

---

## Monitoring & Debugging

### Viewing Workflow Results

1. **GitHub Actions Tab:** [View all runs](https://github.com/chipi/podcast_scraper/actions)
2. **PR Checks:** Status checks appear on pull requests
3. **Branch Protection:** Can require specific jobs to pass before merge

### Common Issues & Solutions

| Issue | Cause | Solution |
| ----- | ----- | -------- |
| Test timeout | Large ML models download | Already handled by disk space management |
| Lint failures | Formatting issues | Run `make format` locally before push |
| Docs build failure | Broken links or invalid syntax | Run `make docs` locally, check `mkdocs build` output |
| CodeQL alerts | Security vulnerabilities | Review in Security tab, address findings |
| Out of disk space | ML model caches | Cleanup is automatic, check disk usage logs |

### Debugging Failed Runs

```bash
# Reproduce lint failures locally
make format-check lint lint-markdown type security

# Reproduce a change-record failure ("Content code changed under a change record")
make gates-changed

# Reproduce test failures locally
make test

# Reproduce E2E test failures locally
make test-e2e           # All E2E tests
make test-e2e-fast      # Critical path E2E tests only
make test-e2e-sequential  # All E2E tests, one at a time (clearer output for debugging)

# Reproduce docs failures locally
make docs

# Run everything (matches full CI)
make ci
```

### E2E Tests

```bash
# Run all E2E tests (with network guard)
make test-e2e

# Run critical path E2E tests only (faster feedback)
make test-e2e-fast

# Run all E2E tests sequentially (useful for debugging)
make test-e2e-sequential
```

**Network guard:**

- All RSS and audio must be served from local E2E HTTP server
- Tests fail hard if a real URL is hit

**Test Markers:**

- `e2e`: All E2E tests
- `slow`: Slow tests (Whisper, ML models)
- `ml_models`: Tests requiring ML dependencies

See [E2E Testing Guide](../guides/E2E_TESTING_GUIDE.md) for detailed E2E test documentation.

---
