# CI/CD Documentation

These pages document the CI/CD pipeline: its workflows, running the same checks locally, and the
metrics dashboards. The workflow files under `.github/workflows/` are the source of truth; each
one's header comment maps its jobs.

## Pages

| Document | Description |
| --------- | ------------- |
| [Overview](OVERVIEW.md) | The eleven workflows, their triggers and dependencies, and what runs for a change |
| [Local Development](LOCAL_DEVELOPMENT.md) | Pre-commit hooks, local CI validation, and debugging |
| [Resource Usage](RESOURCE_USAGE.md) | Resource usage strategy and limits |
| [Snyk Setup](SNYK_SETUP.md) | Security scanning setup and configuration |
| [Test dashboard](METRICS.md) | GitHub Pages unified dashboard (CI + Nightly); see also [Code quality trends](CODE_QUALITY_TRENDS.md) |

## Key Features

- **Path-based triggers:** a workflow runs only when files it covers change.
- **Parallel execution:** jobs run simultaneously for faster feedback.
- **Two-tier testing:** fast critical-path tests on pull requests, the full suite on a push.
- **Security scanning:** CodeQL, Snyk, Dependabot and Bandit.
- **Unified metrics:** one dashboard for CI and Nightly metrics.
- **Local validation:** `make ci` runs the full CI suite locally.

## Getting Started

1. **New to the pipeline?** Start with the [Overview](OVERVIEW.md).
2. **Setting up locally?** See [Local Development](LOCAL_DEVELOPMENT.md) for pre-commit hooks and
   validation.
3. **Viewing metrics?** See the [Test dashboard](METRICS.md) and [Code quality
   trends](CODE_QUALITY_TRENDS.md).

## Related Documentation

- [Testing Strategy](../architecture/TESTING_STRATEGY.md) - Overall testing approach
- [Development Guide](../guides/DEVELOPMENT_GUIDE.md) - Development environment setup
- [Git Worktree Guide](../guides/GIT_WORKTREE_GUIDE.md) - Development workflow with worktrees
