# CI/CD overview

This page explains how the CI/CD pipeline is put together: which workflows exist, what triggers
each, how they depend on each other and what runs for a given change. The workflow files under
`.github/workflows/` are the source of truth; each one's header comment maps its jobs. For running
the same checks on your machine, see [Local Development](LOCAL_DEVELOPMENT.md).

---

## Overview

The project uses GitHub Actions. The pipeline consists of **eleven workflows** that automate
testing, code quality checks, security scanning, Docker validation, documentation deployment,
secret scanning, release drafting and metrics collection.

### Workflows summary

| Workflow                  | File                  | Purpose                                                                                         | Trigger                                                                                   |
| ------------------------- | --------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| **Python Application**    | `python-app.yml`      | Main CI pipeline with testing, linting, and builds                                              | Push to the branches under its `on.push.branches`, PR (path-filtered), manual             |
| **Stack test**            | `stack-test.yml`      | Docker stack integration gate; publishes images from `main` and `hotfix/**`                     | After Python application completes (`workflow_run`), manual                               |
| **Documentation Deploy**  | `docs.yml`            | Build and deploy MkDocs documentation to GitHub Pages                                           | Push to `main`, PR with doc changes (build only), manual                                  |
| **CodeQL Security**       | `codeql.yml`          | Security vulnerability scanning                                                                 | Push/PR when Python or workflow files change, scheduled weekly                            |
| **Docker Build & Test**   | `docker.yml`          | Build and test Docker images                                                                    | Push/PR when the pipeline image's inputs or Python files change, manual                   |
| **Snyk Security Scan**    | `snyk.yml`            | Dependency and Docker image vulnerability scanning                                              | Push to `main` and `release/*`, PR when dependency or image files change, weekly, manual  |
| **Secret Scan**           | `secret-scan.yml`     | gitleaks over the PR's commits and the identifier deny-list                                     | Pull request, manual                                                                      |
| **Migration guard**       | `migration-guard.yml` | Sentinel: a schema or format change must add a migration or say why not                         | Pull request touching a schema, format or migration file                                  |
| **CI Gate (advisory)**    | `ci-gate.yml`         | One GREEN / RED / INCOMPLETE verdict over every check on a commit; blocks nothing               | After Python application, Stack test, CodeQL and Docker complete (`workflow_run`)         |
| **Release**               | `release.yml`         | Runs ci-fast, builds release notes, creates a draft GitHub Release                              | Manual dispatch only (`version` input)                                                    |
| **Nightly Comprehensive** | `nightly.yml`         | Full test suite with comprehensive metrics collection                                           | Scheduled daily (01:43 UTC), manual                                                       |

---

## How the workflows depend on each other

Most workflows start on their own trigger. Two start only when others finish:

```mermaid
graph LR
    E[Push or pull request] --> PA[Python application]
    E --> CQ[CodeQL]
    E --> DK[Docker Build & Test]
    E --> DOCS[Documentation]
    E --> SN[Snyk]
    E --> SS[Secret Scan]
    E --> MG[Migration guard]
    PA -- workflow_run --> ST[Stack test]
    PA -- workflow_run --> GATE[CI Gate]
    ST -- workflow_run --> GATE
    CQ -- workflow_run --> GATE
    DK -- workflow_run --> GATE
```

- **Stack test** runs after Python application completes on `main`, a `release/*` branch or a
  `hotfix/**` branch.
- **Publishing** follows a green stack test on a push to `main` or `hotfix/**` in this repository, or
  a manual run on one of them. `main` publishes the `:main` and `:sha-<short>` tags; a hotfix branch
  publishes `:sha-<short>` only, so it never moves `:main`. A `release/*` branch and a pull request
  publish nothing.
- **CI Gate** runs after any of Python application, Stack test, CodeQL and Docker completes, and
  reports one verdict for the commit. It is advisory: it blocks nothing.
- The rest are independent of each other and run in parallel when the same event triggers them.
- **Release** and **Nightly** run only by hand or on their schedule.

### Workflow trigger conditions

**`python-app.yml` Workflow:**

- **Branches:** `main`, `release/*`, `hotfix/**` (which runs the same push suite as `main`) and the others listed under `on.push.branches` in `python-app.yml`, plus manual dispatch
- `**.py` (any Python file) and `**.j2`
- `tests/**` (any test file)
- `pyproject.toml`, `Makefile`
- `docker/pipeline/Dockerfile`, `docker/api/**`, `docker/workbench/**`, `docker/observability/**`, `.dockerignore`
- `web/workbench/**`, `compose/**`, `config/profiles/**` and the acceptance configs
- `.github/workflows/**` (every workflow, so the lint job validates them)
- **On push only:** the shipped outcomes (`src/podcast_scraper/upgrade/outcomes/**`) and the change records ([Corpus change method](../guides/CORPUS_CHANGE_METHOD.md#the-change-gate-the-procedure-is-enforced-not-remembered)), so a commit that only rebuilds an outcome or edits a change record still runs the landing test

**`docker.yml` Workflow:**

- `docker/pipeline/Dockerfile`, `.dockerignore`, `pyproject.toml`, `**.py`, `.github/workflows/docker.yml`

**`snyk.yml` Workflow:**

- **Push:** every push to `main` and `release/*`
- **Pull request:** `pyproject.toml`, `docker/pipeline/Dockerfile`, `.dockerignore`,
  `.github/workflows/snyk.yml`, `web/workbench/package.json`, `web/workbench/package-lock.json`

**`codeql.yml` Workflow:**

- `**.py`
- `.github/workflows/**`
- For false-positive dismissal policy, see [`CODEQL_DISMISSALS.md`](CODEQL_DISMISSALS.md)

**`docs.yml` Workflow:**

- **Push to main:** builds and deploys to GitHub Pages when a file of the site changes (the
  `docs/` pages, `mkdocs.yml`, `README.md`, `AGENTS.md`, `llms.txt`, or any `**.py` file, since
  the API reference is generated from docstrings)
- **Pull request:** builds the site (without deploying) on the same kind of change

`python-app.yml` is the main CI pipeline: it ensures code quality, runs tests, builds documentation, and validates the package.

### Two-tier testing strategy

The workflow uses a **two-tier testing strategy** optimized for speed and coverage:

1. **Pull Requests:** Fast critical path tests only (quick feedback, ~10-15 min)
2. **Push to a listed branch:** Full test suite only (complete validation, no redundant fast tests)

### Pull request execution flow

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

### What the lint job checks

The lint job installs no ML packages and runs: Black and isort, Flake8, markdownlint, Mypy, actionlint
over every workflow, the test policy (`make check-test-policy`), and the corpus change-record check.

The change-record step ("Content code changed under a change record") runs
`scripts/hooks/corpus_change_gate_hook.py --diff <base>` over a checkout of depth 2. The base is
the pull request's base (the merge commit's first parent), the commit before a push, or, for a
manual dispatch or a new branch's first push, the merge base with the default branch; the step
fails when there is none. It fails when a content-code path changed with no open change record
listing it. See the [Corpus change method](../guides/CORPUS_CHANGE_METHOD.md); `make gates-changed`
reproduces it locally.

### Push execution flow

On a push to a listed branch, separate test jobs run in parallel:

```mermaid

graph LR
    A[Push] --> B[Lint Job]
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

### Jobs inside Python application

**Pull request:**

```text
├── Lint Job (1-2 min)
├── test-unit (2-5 min) - All unit tests
├── test-integration-fast (5-8 min) - Critical path only
├── test-e2e-fast (8-12 min) - Critical path only
├── Docs Job (2-3 min)
└── Build Job (1-2 min)
```

**Push:**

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

**Within CodeQL:** Python and Actions analysis run in parallel (a matrix).

**Documentation:** build, then deploy.

## Performance optimizations

### 1. Pip caching

All workflows use pip caching to speed up dependency installation:

```yaml
- uses: actions/setup-python@v7
  with:
    python-version-file: .python-version
    cache: "pip"
    cache-dependency-path: pyproject.toml
```

### 2. Dependency strategy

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

### 3. Disk space management

The test job proactively frees ~30GB of disk space before installing ML dependencies:

```bash
sudo rm -rf /usr/share/dotnet
sudo rm -rf /usr/local/lib/android
sudo rm -rf /opt/ghc
# ... more cleanup
```

### 4. Cache cleanup

After the tests, the large model caches are removed:

```bash
rm -rf ~/.cache/huggingface
rm -rf ~/.cache/torch
rm -rf ~/.cache/whisper
```

---

## What runs for a change

The path filters above decide which workflows run. For the common cases:

| Files changed | Python application | Documentation | CodeQL | Docker |
| ------------- | ------------------ | ------------- | ------ | ------ |
| **Only `docs/` pages** | No (except a change record, on push) | Yes | No | No |
| **Only `README.md`** | No | Yes | No | No |
| **Any `.py` file** | Yes | Yes (API reference) | Yes | Yes |
| **`pyproject.toml`** | Yes | No | No | Yes |
| **`docker/pipeline/Dockerfile`** | Yes | No | No | Yes |
| **`.github/workflows/`** | Yes (every workflow) | No | Yes | Only for `docker.yml` |

**A docs-only change** builds and deploys the site and runs nothing else: no Python linting,
tests, security scanning or package build.

## Guards beyond the tests

- **Unit-test imports without ML packages:** `scripts/tools/check_unit_test_imports.py` checks
  that unit tests import modules without the ML dependencies, so a module that imports one at top
  level fails before the unit tests run.
- **The test policy:** `scripts/tools/check_test_policy.py` (`make check-test-policy`) enforces the
  ML boundary across the tests: `pytest.importorskip()` in unit tests, `*_AVAILABLE` skip guards,
  `@pytest.mark.ml_models` in integration tests, and empty test files. Pass `--fix-hint` for a
  remediation. It runs in both `make ci` and `make ci-fast`.
- **Security scanning:** CodeQL (Python and Actions), Snyk (dependencies and the Docker image),
  weekly scheduled scans, and Bandit and pip-audit in `security-quality`.
- **CodeQL false positives:** each known pattern is catalogued as a numbered alert type in
  [`CODEQL_DISMISSALS.md`](CODEQL_DISMISSALS.md), with the process for dismissing a new alert.
- **Documentation as code:** the site is built strictly on every relevant change and deployed on
  merge; the API reference is generated from docstrings.

`make ci` runs the full suite locally.

## Related documentation

- **[Contributing Guide](https://github.com/chipi/podcast_scraper/blob/main/CONTRIBUTING.md)** - Development workflow
- **[Architecture](../architecture/ARCHITECTURE.md)** - System design and module boundaries
- **[Testing Strategy](../architecture/TESTING_STRATEGY.md)** - Test coverage and quality standards
- **[Testing Guide](../guides/TESTING_GUIDE.md)** - Test execution commands
- **[Development Guide](../guides/DEVELOPMENT_GUIDE.md)** - Implementation instructions
- **[CodeQL Dismissals](CODEQL_DISMISSALS.md)** - False-positive dismissal log and policy
