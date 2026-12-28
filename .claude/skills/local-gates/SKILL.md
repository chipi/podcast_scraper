---
name: local-gates
description: Run the local checks that match what changed, and only those, each ending PASS or FAIL — black/isort/flake8/mypy/bandit/docstrings and the tests that name a changed module for Python, markdownlint with the repo config and the strict docs build for Markdown, codespell for src and docs, vitest-related and vue-tsc for the viewer (workflows are not checked locally; CI's lint job runs actionlint). Use when about to commit or push, or asked to "run the gates", "lint what I changed", "check this before pushing", or "is this ready".
---

# local-gates

```bash
make gates-changed                    # vs origin/main: committed + staged + unstaged + untracked
make gates-changed STAGED=1           # only what the next commit holds
make gates-changed SINCE=<ref>        # vs another base
```

`scripts/tools/gates_changed.sh` does the work. Each gate prints `PASS <gate>` / `FAIL <gate>`;
the last line is `GATES: PASS` or `GATES: FAIL`, and so is the exit code. It only checks: to
rewrite files, `make format`. Set `TMPDIR` to a scratch directory first: the pytest gate refuses an
unset `TMPDIR` or one under `/tmp`, and writes its temp trees to a fresh `$TMPDIR/gates-changed-pytest.XXXXXX`, removed afterwards.

| Changed | Gates |
| --- | --- |
| `*.py` (not under `web/`, `infra/`) | black `--check`, isort `--check-only`, flake8, mypy, bandit (the `make security-bandit` flags) |
| `src/**/*.py` | + `make docstrings` |
| `tests/**/*.py` | + `check_test_policy.py` (CI's lint job: no `importorskip` in a unit test, the tier rules) |
| `*.py` | + pytest on the changed test files and every `tests/**/test_*.py` that names a changed module (dotted path or file stem) |
| anything | + pytest on the whole-tree guards (`WHOLE_TREE_TESTS` in the script: 39 files that scan src, docs, config, fixtures or the git index; ~15 s), whatever changed |
| `*.md` | markdownlint with `.markdownlint.json` |
| `docs/**`, `mkdocs.yml` | `make docs` (strict) |
| `web/workbench/{src,e2e}` | `vitest related --run`, vue-tsc (app config) |
| `.github/workflows/*.yml` | none: only CI's lint job checks them (`actionlint`, not installed here) |
| `src/**`, `docs/**` (not `.json`, `.xml`, `.lock`, `.patch`, `.mp3`, `.whl`, `.pyc`) | codespell with `.codespellrc`, as CI's `make spelling` |

`NODE_OPTIONS` is unset inside the script: an inherited `--require` shim path makes every node
step die with MODULE_NOT_FOUND (see the top of the Makefile).

## When it is not enough

- **The pytest gate is a name match, not coverage.** A test reaching a module through another one
  is missed. The whole-tree guards always run, since no changed module names them (two went red
  unseen on batch-3/public, 2026-12-13); a new test that scans the tree goes in `WHOLE_TREE_TESTS`. The whole suite (`.venv/bin/python -m pytest tests/unit tests/integration -n 6`,
  ~6 min, ~21k tests) runs once at the end of an arc, before pushing, not after every edit.
- **No viewer e2e** (Playwright) here: `make test-ui-e2e` when the change is under
  `web/workbench/`.
- **CI runs slower than a laptop.** A test that takes seconds locally can hit a CI timeout (a
  vitest file ran ~50x slower on the shared runner, 2026-10-16). After pushing, watch it with the
  `ci-watch` skill.

## Checked (2026-10-17)

- Over `75304e525~1..HEAD` (103 files: Python, Markdown, docs, player TS, a workflow): 11 gates,
  `GATES: PASS` in 5 min (192 test files matched).
- Over only a Makefile and a shell hook: no gate applies, which it says. Since 2026-12-13 the
  whole-tree guards run even then.

## Also

`make validate-files FILES=…` (formats in place, then runs the tests `find_impacted_tests.py`
maps) now fails on flake8/mypy errors instead of printing them and passing. That finder cannot
map most `server/` modules (`No modules found`), which is why `gates-changed` matches names
instead.
