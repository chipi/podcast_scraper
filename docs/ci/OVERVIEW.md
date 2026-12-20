# CI/CD Overview

This document covers the architecture, optimization strategies, and high-level concepts of the CI/CD pipeline.

For detailed workflow documentation, see Workflows.
For local development setup, see [Local Development](LOCAL_DEVELOPMENT.md).

---

## Overview

The Podcast Scraper project uses GitHub Actions for continuous integration and deployment. The CI/CD
pipeline consists of **eleven workflows** that automate testing, code quality checks, security
scanning, Docker validation, documentation deployment, secret scanning, release drafting and
metrics collection.

### Workflows Summary

| Workflow                  | File                 | Purpose                                                                                         | Trigger                                                                                   |
| ------------------------- | -------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| **Python Application**    | `python-app.yml`     | Main CI pipeline with testing, linting, and builds                                              | Push/PR to `main`, release and batch branches (path-filtered), manual                     |
| **Stack test**            | `stack-test.yml`     | Docker stack integration gate; publishes images from `main` and `release/*`                     | After Python application succeeds (`workflow_run`), manual                                |
| **Documentation Deploy**  | `docs.yml`           | Build and deploy MkDocs documentation to GitHub Pages                                           | Push to `main`, PR with doc changes (build only), manual                                  |
| **CodeQL Security**       | `codeql.yml`         | Security vulnerability scanning                                                                 | Push/PR to `main` (only when code/workflow files change), scheduled weekly                |
| **Docker Build & Test**   | `docker.yml`         | Build and test Docker images                                                                    | Push/PR paths per `docker.yml` (pipeline image, py)                                       |
| **Snyk Security Scan**    | `snyk.yml`           | Dependency and Docker image vulnerability scanning                                              | Push/PR to `main`, scheduled weekly (Mondays), manual                                     |
| **Secret Scan**           | `secret-scan.yml`    | gitleaks over the PR's commits and the identifier deny-list                                     | Pull request, manual                                                                      |
| **Migration guard**       | migration-guard.yml  | Sentinel: a schema or format change must add a migration or say why not                         | Pull request touching a schema, format or migration file                                  |
| **CI Gate (advisory)**    | `ci-gate.yml`        | One GREEN / RED / INCOMPLETE verdict over every check on a commit; blocks nothing               | After Python application, Stack test, CodeQL and Docker complete (`workflow_run`)         |
| **Release**               | `release.yml`        | Runs ci-fast, builds release notes, creates a draft GitHub Release                              | Manual dispatch only (`version` input)                                                    |
| **Nightly Comprehensive** | `nightly.yml`        | Full test suite with comprehensive metrics collection                                           | Scheduled daily (01:43 UTC), manual                                                       |

---

## Complete Pipeline Visualization

```mermaid
graph TB
    subgraph "Trigger Events"
        T1[Push to main]
        T2[Pull Request to main]
        T3[Schedule]
        T4[Manual Dispatch]
    end

    subgraph "Python Application Workflow"
        P1[Lint Job]
        P2[Test Job]
        P3[Docs Build Job]
        P4[Build Package Job]
    end

    subgraph "Docs Workflow"
        D1[Build Docs]
        D2[Deploy to Pages]
    end

    subgraph "CodeQL Workflow"
        C1[Security Analysis]
    end

    subgraph "Docker Workflow"
        DOCK1[Build Docker Image]
        DOCK2[Test Docker Image]
    end

    subgraph "Snyk Workflow"
        SNYK1[Dependencies Scan]
        SNYK2[Docker Scan]
    end

    T1 --> P1 & P2 & P3 & P4
    T2 --> P1 & P2 & P3 & P4
    T1 --> D1 --> D2
    T1 --> C1
    T1 --> DOCK1 --> DOCK2
    T1 --> SNYK1 & SNYK2

    style P1 fill:#e1f5e1
    style D1 fill:#e1e5ff
    style C1 fill:#ffe1e1
    style DOCK1 fill:#fff4e1
    style SNYK1 fill:#ffe1f5

```

### Workflow Trigger Conditions

Each workflow only runs when specific files are modified:

**`python-app.yml` Workflow:**

- **Branches:** `main`, `release/2.4` to `release/2.6`, `feat/*-release` and the long-lived batch branches named in the workflow's `on:` block, plus manual dispatch
- `**.py` (any Python file) and `**.j2`
- `tests/**` (any test file)
- `pyproject.toml`, `Makefile`
- `docker/pipeline/Dockerfile`, `docker/api/**`, `docker/workbench/**`, `docker/observability/**`, `.dockerignore`
- `web/workbench/**`, `compose/**`, `config/profiles/**` and the acceptance configs
- `.github/workflows/**` (every workflow, so the lint job validates them)
- **On push only:** `src/podcast_scraper/upgrade/outcomes/**` and `docs/wip/changes/**`, so a commit that only rebuilds an outcome or edits a change record still runs the landing test

**`docker.yml` Workflow:**

- **Push to main / PR:** `docker/pipeline/Dockerfile`, `.dockerignore`, `pyproject.toml`, `**.py`

**`snyk.yml` Workflow:**

- `**.py`
- `pyproject.toml`
- `docker/pipeline/Dockerfile`
- `.dockerignore`

**`codeql.yml` Workflow:**

- `**.py`
- `.github/workflows/**`
- For false-positive dismissal policy, see [`CODEQL_DISMISSALS.md`](CODEQL_DISMISSALS.md)

**`docs.yml` Workflow:**

- **Push to main:** builds and deploys to GitHub Pages
- **Pull request:** builds the site (without deploying) when files that are part of the MkDocs site change

`python-app.yml` is the main CI pipeline: it ensures code quality, runs tests, builds documentation, and validates the package.

### Two-Tier Testing Strategy

The workflow uses a **two-tier testing strategy** optimized for speed and coverage:

1. **Pull Requests:** Fast critical path tests only (quick feedback, ~10-15 min)
2. **Push to Main:** Full test suite only (complete validation, no redundant fast tests)

### Pull Request Execution Flow

On pull requests, jobs run in parallel for fast feedback:

```mermaid

graph LR
    A[PR Opened/Updated] --> B[Lint Job]
    A --> C[test-unit Job]
    A --> D[test-integration-fast Job<br/>Critical Path]
    A --> E[test-e2e-fast Job<br/>Critical Path]
    A --> F[Docs Job]
    A --> G[Build Job]

    B --> H[[ok] All Complete]
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H

    style B fill:#90EE90
    style C fill:#90EE90
    style D fill:#FFE4B5
    style E fill:#FFE4B5
    style F fill:#90EE90
    style G fill:#90EE90

```

### What the Lint Job Checks

The lint job installs no ML packages and runs: Black and isort, Flake8, markdownlint, Mypy, actionlint
over every workflow, the test policy (`make check-test-policy`), and the corpus change-record check.

The change-record step ("Content code changed under a change record") runs
`scripts/hooks/corpus_change_gate_hook.py --diff <base>` over a checkout of depth 2. The base is
the pull request's base (the merge commit's first parent), the commit before a push, or, for a
manual dispatch or a new branch's first push, the merge base with the default branch; the step
fails when there is none. It fails when a content-code path changed with no open change record
listing it. See the [Corpus change method](../guides/CORPUS_CHANGE_METHOD.md); `make gates-changed`
reproduces it locally.

### Push to Main Execution Flow

On push to main branch, separate test jobs run in parallel:

```mermaid

graph LR
    A[Push to Main] --> B[Lint Job]
    A --> C[test-unit Job]
    A --> D[test-integration Job]
    A --> E[test-e2e Job]
    A --> F[Docs Job]
    A --> G[Build Job]

    B --> H[All Complete]
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H

    style B fill:#90EE90
    style C fill:#90EE90
    style D fill:#90EE90
    style E fill:#FFE4B5
    style F fill:#90EE90
    style G fill:#90EE90

```

## Parallel Execution Summary

### Workflow Independence

All workflows run independently and in parallel when triggered:

- **Python Application Workflow** (PRs: lint, unit, fast integration, fast E2E, docs, build and
  the viewer and security jobs; Main: the same with full integration and full E2E. The header
  comment of `python-app.yml` lists every job and its segment)

- **Documentation Deployment Workflow** (sequential: build → deploy)
- **CodeQL Workflow** (matrix: Python + Actions analysis in parallel)
- **Docker Workflow** (single job: build → test → validate)
- **Snyk Workflow** (3 jobs: dependencies scan, Docker scan, monitor - run based on trigger type)

### Parallel Workflow Execution

Each workflow is independent and can run simultaneously:

- Python app workflow doesn't wait for Docker
- Docker workflow doesn't wait for Snyk
- CodeQL runs independently of other workflows
- Documentation workflow runs independently

This maximizes parallelism and reduces total CI time.

### Parallel Execution Details

#### Completely Parallel

**Within Python Application Workflow - Pull Requests:**

```text
├── Lint Job (1-2 min)
├── test-unit (2-5 min) - All unit tests
├── test-integration-fast (5-8 min) - Critical path only
├── test-e2e-fast (8-12 min) - Critical path only
├── Docs Job (2-3 min)
└── Build Job (1-2 min)
```

**Within Python Application Workflow - Push to Main:**

```text
├── Lint Job (1-2 min)
├── test-unit Job (2-5 min) - No ML deps, fast
├── preload-ml-models (2-5 min) - Preloads ML models for full suite
├── test-integration (5-10 min) - Full suite, includes re-runs, ML deps, needs preload-ml-models
├── test-e2e (20-30 min) - Full suite, includes re-runs, ML deps, network guard, needs preload-ml-models
├── Docs Job (2-3 min)
└── Build Job (1-2 min)
```

The full job set is larger (security-quality, test-corpus-version-compat, test-intent-cap,
viewer-unit, viewer-e2e, test-acceptance-fixtures, coverage-unified); the header comment of
`python-app.yml` maps the five segments they run in.

**Within CodeQL Workflow:**

```text
├── Python Analysis
└── Actions Analysis
```

- All three workflows (Python app, docs, CodeQL) trigger independently
- They run in parallel when triggered by the same event

#### Sequential

**Documentation Workflow:**

```text
Build Job → Deploy Job
```

## Performance Optimizations

### 1. Pip Caching

All workflows use pip caching to speed up dependency installation:

```yaml
- uses: actions/setup-python@v7
  with:
    python-version-file: .python-version
    cache: "pip"
    cache-dependency-path: pyproject.toml
```

### 2. Dependency Strategy

Each job installs only what it needs:

```mermaid
graph TD
    A[Dependency Strategy] --> B[Lint: dev only]
    A --> C[Test: dev + ml]
    A --> D[Docs: docs + ml]
    A --> E[Build: build tools only]

    B --> F[Fast: 2-3 min]
    C --> G[Slow: 10-15 min]
    D --> H[Medium: 3-5 min]
    E --> I[Fast: 2-3 min]
```

### 3. Disk Space Management

The test job proactively frees ~30GB of disk space before installing ML dependencies:

```bash
sudo rm -rf /usr/share/dotnet
sudo rm -rf /usr/local/lib/android
sudo rm -rf /opt/ghc
# ... more cleanup
```

### 4. Cache Cleanup

After the tests, the large model caches are removed:

```bash
rm -rf ~/.cache/huggingface
rm -rf ~/.cache/torch
rm -rf ~/.cache/whisper
```

## Workflow Triggers Matrix

| Workflow | Push to main | PR to main | Schedule | Manual | Doc Changes | Code Changes |
| -------- | ------------ | ---------- | -------- | ------ | ----------- | ------------ |
| **Python Application** | (code only) | (code only) | No | | No | Yes |
| **Documentation Deploy** | (deploy) | (build only) | No | Yes | | (API docs) |
| **CodeQL Security** | (code only) | (code only) | Weekly | No | | Yes |

---

## Path-Based Optimization Strategy

### Strategy Overview

All workflows implement **intelligent path-based filtering** to ensure CI/CD runs only when necessary. This optimization dramatically reduces unnecessary CI runs, saves compute resources, and provides faster feedback.

### Decision Matrix

When you change files, here's what runs:

| Files Changed | Python App | Docs Deploy | CodeQL | Reasoning |
| ------------- | ---------- | ----------- | ------ | --------- |
| **Only `docs/`** | Skip | Run | Skip | Docs changes don't require code validation |
| **Only `.py` files** | Run | Run | Run | Code changes need full validation + API docs rebuild |
| **Only `README.md`** | Skip | Run | Skip | README is included in docs site |
| **`pyproject.toml`** | Run | Skip | Skip | Config changes affect dependencies/build |
| **`docker/pipeline/Dockerfile`** | Run | Skip | Skip | Docker builds depend on package validation |
| **`.github/workflows/`** | (if python-app.yml) | (if docs.yml) | Run | Workflow changes need validation |
| **Mixed changes** | Run | Run | Run | Any match triggers the workflow |

### Benefits

**Time Savings:**

- Docs-only change: ~18 minutes saved (only 3-5 min for docs vs. 20+ min for everything)
- README-only change: ~18 minutes saved
- Config-only change: ~5 minutes saved (skips docs and CodeQL)

**Resource Savings:**

- ~70% fewer runner minutes for documentation updates
- ~30GB less disk space operations per docs-only change
- Reduced ML dependency installations

**Developer Experience:**

- Faster feedback loop for documentation updates
- Clear separation: code changes = full CI, docs changes = docs only
- No wasted time waiting for unrelated checks

### Examples

#### Example 1: Documentation Update

```bash
# You change only: docs/api/REFERENCE.md
git commit -m "Update API documentation"
```

- `docs.yml` runs (3-5 min)
- `python-app.yml` skipped
- `codeql.yml` skipped

**Total CI time:** ~3-5 minutes (vs. 20+ minutes before)

#### Example 2: Python Code Change

```bash
# You change: downloader.py
git commit -m "Fix download retry logic"
```

- `python-app.yml` runs (lint, test, docs, build)
- `docs.yml` runs (API docs need rebuild)
- `codeql.yml` runs (security scan on code)

**Total CI time:** ~15-20 minutes (all workflows needed)

#### Example 3: Mixed Changes

```bash
# You change: docs/index.md AND service.py
git commit -m "Update docs and fix service"
```

- All workflows run (code changed = full validation needed)

**Total CI time:** ~15-20 minutes (appropriate for code changes)

## Minimal Docs CI/CD Validation

The system now passes the "minimal docs CI/CD" requirement:

**When changing ONLY documentation files:**

- Docs build and deploy (required)
- NO Python linting
- NO Python testing
- NO security scanning
- NO package building

**Status:** **VALIDATED - Optimization complete**

---

## CI/CD Evolution Highlights

### Key Improvements Over Time

1. **Path-Based Workflow Filtering**  NEW
   - Intelligent path filtering prevents unnecessary workflow runs
   - Docs-only changes skip Python testing, linting, and security scanning
   - Saves ~18 minutes per docs-only commit
   - ~70% reduction in runner minutes for documentation updates

2. **Parallel Job Execution**
   - Separated lint, unit tests, integration tests, docs, and build into independent parallel jobs
   - Reduced total CI time from ~20 minutes sequential to ~15 minutes parallel (limited by slowest job)
   - Unit tests run fast (2-3 min) without ML dependencies, integration tests run in parallel (10-15 min)

3. **Smart Dependency Management**
   - Lint job runs without ML dependencies for fast feedback (2-3 min)
   - Unit test job runs without ML dependencies for fast feedback (2-3 min)
   - Integration test job includes full ML stack for complete validation
   - Optional extras in `pyproject.toml`: `[dev]`, `[ml]`, `[llm]`; docs builds also use `docs/requirements.txt` and `.[ml]` when mkdocstrings needs ML imports

4. **ML Dependency Import Verification**
   - Automatic check that unit tests can import modules without ML dependencies
   - Prevents modules from importing ML deps at top level (which would break CI)
   - Script: `scripts/tools/check_unit_test_imports.py`
   - Runs before unit tests in CI, catches issues early

5. **3-Tier Testing Policy Enforcement**
   - Validates the ML/AI boundary policy across the entire test corpus
   - Catches `pytest.importorskip()` in unit tests, `*_AVAILABLE` skip guards,
     `@pytest.mark.ml_models` in integration tests, and empty test files
   - Script: `scripts/tools/check_test_policy.py` (pass `--fix-hint` for remediation)
   - Runs in both `make ci` and `make ci-fast`

6. **Comprehensive Security Scanning**
   - CodeQL for static analysis (Python + Actions)
   - Snyk for dependency and Docker image scanning
   - Scheduled weekly scans for newly discovered vulnerabilities
   - Bandit & pip-audit in lint job for immediate feedback
   - Multiple layers of security validation

7. **CodeQL False-Positive Dismissal Process**
   - Some CodeQL alerts are false positives because CodeQL cannot model
     cross-function sanitisation patterns used in this codebase
   - Each known false-positive pattern is catalogued as a numbered **alert type**
     in [`CODEQL_DISMISSALS.md`](CODEQL_DISMISSALS.md)
   - That file contains the full registry (types, rationale, dismissed-alert
     inventory) and the step-by-step process for classifying and dismissing
     new alerts

8. **Documentation as Code**
   - Docs build validated on every PR
   - Automatic deployment to GitHub Pages on merge
   - API documentation auto-generated from docstrings

9. **Resource Optimization**
   - Pip caching reduces dependency install time
   - Proactive disk space management
   - Post-test cache cleanup

10. **Developer Experience**
    - Fast lint feedback (~2-3 min)
    - Clear separation of concerns (lint vs test)
    - `make ci` command to run full CI suite locally

---

## Future Enhancements

### Planned Enhancements

1. **AI Experiment Pipeline CI/CD** (See PRD-007)
   - Layer A: Fast smoke tests on every push/PR
   - Layer B: Full evaluation pipeline (nightly/on-demand)
   - Integration with experiment runner
   - Automated regression detection

2. **Environment Variable Management**
   - `.env` file support via `python-dotenv`
   - Environment-specific configurations
   - Secure API key management

### Potential Improvements

1. **Test Sharding**
   - Split test suite across multiple jobs for faster execution
   - Parallel test execution could reduce test time (if needed, but sequential is simpler)

2. **Artifact Caching**
   - Cache built wheels for dependencies
   - Cache ML models between runs

3. **Container-based Testing**
   - Run tests in Docker for better reproducibility
   - Pre-built images with ML dependencies

4. **Performance Benchmarking**
   - Track execution time trends
   - Automated performance regression detection

5. **Release Automation**
   - Automated version bumping
   - Automated changelog generation
   - PyPI publishing on tag creation

---

## Testing Path Filtering

After merging the path filtering optimization, validate it works correctly:

### Test 1: Documentation-Only Change

```bash
# Edit a docs file
echo "Test update" >> docs/CI_CD.md
git add docs/CI_CD.md
git commit -m "docs: test path filtering"
git push
```

### Test 2: Python Change

```bash
# Edit a Python file
echo "# Test comment" >> downloader.py
git add downloader.py
git commit -m "feat: test python path filtering"
git push
```

### Test 3: Dockerfile Change

```bash
# Edit docker/pipeline/Dockerfile
echo "# Test comment" >> docker/pipeline/Dockerfile
git add docker/pipeline/Dockerfile
git commit -m "chore: test docker path filtering"
git push
```

### Test 4: README Change

```bash
# Edit README
echo "Test update" >> README.md
git add README.md
git commit -m "docs: test readme path filtering"
git push
```

## Related Documentation

- **[Contributing Guide](https://github.com/chipi/podcast_scraper/blob/main/CONTRIBUTING.md)** - Development workflow
- **[Architecture](../architecture/ARCHITECTURE.md)** - System design and module boundaries
- **[Testing Strategy](../architecture/TESTING_STRATEGY.md)** - Test coverage and quality standards
- **[Testing Guide](../guides/TESTING_GUIDE.md)** - Test execution commands
- **[Development Guide](../guides/DEVELOPMENT_GUIDE.md)** - Implementation instructions
- **[CodeQL Dismissals](CODEQL_DISMISSALS.md)** - False-positive dismissal log and policy

---
