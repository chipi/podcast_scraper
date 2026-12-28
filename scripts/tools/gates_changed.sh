#!/usr/bin/env bash
# The local gates for what changed, and only those: `make gates-changed` (skill: local-gates).
#
#   scripts/tools/gates_changed.sh                 # vs origin/main: committed + staged + unstaged + untracked
#   scripts/tools/gates_changed.sh --staged        # only what is staged (what the next commit holds)
#   scripts/tools/gates_changed.sh --since <ref>   # vs another base
#
# Each gate prints `PASS <gate>` or `FAIL <gate>`; the last line is `GATES: PASS` or `GATES: FAIL`
# and the exit code says the same. Checks only, never rewrites a file (`make format` does that).
#
# Not the full suite: Python tests here are the changed test files, the tests that NAME a changed
# module (its dotted path or file stem), and the whole-tree guards (WHOLE_TREE_TESTS), always. That
# misses a test reaching the module through another one; the whole suite (`pytest tests/unit
# tests/integration -n 6`, ~6 min) is the gate at the end of an arc.
set -uo pipefail
unset NODE_OPTIONS  # see the top of the Makefile: an inherited shim path breaks every node step

cd "$(git rev-parse --show-toplevel)" || exit 2
# This checkout's code for every gate and every process a test starts, not the worktree the
# shared venv's editable install points at.
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
CHANGE_GATE_TEST=tests/unit/podcast_scraper/quality/test_change_gate.py
# Tests whose verdict depends on the whole tree (or a whole directory of it: src, docs, config,
# tests/fixtures, the git index), not on a module they name: run whatever changed. Two went red on
# batch-3/public unseen because no changed module named them (ADR-170's names guard, and the
# served-read guard after a new migration, 2026-12-13). ~15 s with -n 4. A new guard of this kind
# goes here.
WHOLE_TREE_TESTS=(
  tests/guardrails/test_import_path_shadowing.py
  tests/integration/config/test_gateway_topology_notes.py
  tests/integration/providers/ml/test_gate_model_rides_the_route.py
  tests/integration/providers/ml/test_grounding_registry_drift.py
  tests/integration/test_public_fixture_corpus.py
  tests/unit/infra/test_otel_resource_release.py
  tests/unit/podcast_scraper/db/test_db_inventory.py
  tests/unit/podcast_scraper/db/test_db_session_state_policy.py
  tests/unit/podcast_scraper/db/test_no_read_bypasses_served.py
  tests/unit/podcast_scraper/gi/test_chunked_extraction.py
  tests/unit/podcast_scraper/kg/test_kg_as_v3.py
  tests/unit/podcast_scraper/obs/test_attribution_is_structural.py
  tests/unit/podcast_scraper/prompts/test_jinja_prompt_templates_parse.py
  tests/unit/podcast_scraper/prompts/test_summarization_prompt_transcripts.py
  tests/unit/podcast_scraper/providers/test_profile_models_are_known.py
  tests/unit/podcast_scraper/search/test_search_index_dir.py
  tests/unit/podcast_scraper/server/test_blocking_routes_run_in_threadpool.py
  tests/unit/podcast_scraper/server/test_cache_invalidation_contract.py
  tests/unit/podcast_scraper/test_config_evidence_provider_resolution.py
  tests/unit/podcast_scraper/test_every_llm_profile_declares_a_ladder.py
  tests/unit/podcast_scraper/test_every_profile_validates.py
  tests/unit/podcast_scraper/test_name_readers_receive_the_feed_language.py
  tests/unit/podcast_scraper/test_no_transcription_failover.py
  tests/unit/podcast_scraper/test_packaged_data_files_present.py
  tests/unit/podcast_scraper/test_profiles_construct_and_route.py
  tests/unit/podcast_scraper/test_reasoning_models_declare_thinking_off.py
  tests/unit/podcast_scraper/test_routing_equivalence.py
  tests/unit/podcast_scraper/utils/test_corpus_walk.py
  tests/unit/podcast_scraper/workflow/test_processing_manifest.py
  tests/unit/scripts/check/test_language_reader_lint_sees_every_shape.py
  tests/unit/scripts/tools/test_check_test_policy_integration_marker.py
  tests/unit/scripts/tools/test_doc_number_collisions.py
  tests/unit/test_fixture_docs_match_disk.py
  tests/unit/test_fixture_index_is_built_in_one_place.py
  tests/unit/test_no_home_paths_in_fixtures.py
  tests/unit/test_public_names_no_private_package.py
  tests/unit/test_python_version.py
  tests/unit/test_research_scripts_location.py
  tests/unit/workflow/test_bumped_metrics_are_exported.py
)

mode=since
base=origin/main
case "${1:-}" in
  --staged) mode=staged ;;
  --since) base="${2:?--since needs a ref}" ;;
  "") ;;
  *) echo "usage: $0 [--staged | --since <ref>]"; exit 2 ;;
esac

if [ "$mode" = staged ]; then
  files=$(git diff --cached --name-only --diff-filter=d)
else
  files=$( { git diff --name-only --diff-filter=d "$(git merge-base "$base" HEAD)"; \
             git diff --name-only --diff-filter=d; git diff --cached --name-only --diff-filter=d; \
             git ls-files --others --exclude-standard; } | sort -u)
fi
files=$(printf '%s\n' "$files" | while read -r f; do [ -n "$f" ] && [ -f "$f" ] && echo "$f"; done)
if [ -z "$files" ]; then
  if [ "$mode" = staged ]; then echo "nothing staged"; else echo "nothing changed vs $base"; fi
  echo "GATES: PASS"
  exit 0
fi

failed=()
ran=0
gate() {  # gate <name> <command...>
  local name=$1; shift
  ran=$((ran + 1))
  echo "--> $name"
  if "$@"; then echo "PASS $name"; else echo "FAIL $name"; failed+=("$name"); fi
}
pick() { printf '%s\n' "$files" | grep -E "$1" || true; }

py=$(pick '\.py$' | grep -vE '^(web|infra)/' || true)
src_py=$(printf '%s\n' "$py" | grep -E '^src/' || true)
md=$(pick '\.md$' | grep -vE '(^|/)node_modules/|/vendor/' || true)
docs=$(pick '^(docs/|mkdocs\.yml$)')
viewer=$(pick '^web/workbench/(src|e2e)/.*\.(ts|vue|tsx|js)$')
workflows=$(pick '^\.github/workflows/.*\.ya?ml$')

if [ -n "$py" ]; then
  # shellcheck disable=SC2086
  gate black "$PY" -m black --check --quiet $py
  # shellcheck disable=SC2086
  gate isort "$PY" -m isort --check-only --quiet $py
  # shellcheck disable=SC2086
  gate flake8 "$PY" -m flake8 --config .flake8 $py
  # Tests too: CI's `make type` runs mypy over the whole tree, so a test-only error is red there.
  # Not pyproject's mypy exclude: a file named on the command line is checked even when excluded,
  # and `mypy .` skips those (scripts/ alone: 18 errors in 7 files that CI never sees).
  mypy_py=$(printf '%s\n' "$py" | grep -vE '^(scripts|tools|apps|eval-data|\.venv|\.venv-dev)/' || true)
  if [ -n "$mypy_py" ]; then
    # This checkout's src/ and root, as `make type` (PYTHONPATH=$PWD, and `.` names src/): a
    # worktree's .venv is often shared, and its editable install points at another checkout.
    # shellcheck disable=SC2086
    gate mypy env MYPYPATH="$PWD/src" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
      "$PY" -m mypy --config-file pyproject.toml $mypy_py
  fi
  # Content code changed with no open change record listing it: the edit hook does not see a
  # script that writes the file, so it is checked here and in CI's lint job too (2026-12-19).
  if [ -n "$src_py" ]; then
    # shellcheck disable=SC2086
    gate change-record python3 scripts/hooks/corpus_change_gate_hook.py \
      --base "$(git merge-base "$base" HEAD)" --files $src_py
  fi
  # The flags of `make security-bandit`, which CI runs over the whole tree. On a release branch, the
  # whole tree too (about 27 s): branches merge there without this gate, and a B608 in a file none of
  # them changed here surfaced only in PR CI (post-batch3 plan item 46). GATES_FULL_SECURITY=1 forces it.
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)
  if [ "${GATES_FULL_SECURITY:-0}" = 1 ] \
    || [[ "$branch" =~ ^(release/|rc/|rehearsal/|batch-[0-9]+/|feat/.*-release$) ]]; then
    gate "bandit (whole tree)" make --no-print-directory security-bandit
  else
    # shellcheck disable=SC2086
    gate bandit "$PY" -m bandit -q --skip B113,B108,B110,B310 --severity-level medium $py
  fi
fi
if [ -n "$src_py" ]; then
  gate docstrings make --no-print-directory docstrings
fi
if printf '%s\n' "$py" | grep -qE '^tests/'; then
  # CI's lint job runs it (`make check-test-policy`); a unit test's importorskip was red there only.
  gate test-policy "$PY" scripts/tools/check_test_policy.py --fix-hint
fi
tests=""
if [ -n "$py" ]; then
  tests=$(printf '%s\n' "$py" | grep -E '^tests/.*test_[^/]*\.py$' || true)
  for f in $src_py; do
    mod=${f#src/}; mod=${mod%.py}; mod=${mod%/__init__}; mod=${mod//\//.}
    stem=$(basename "${f%.py}")
    [ "$stem" = "__init__" ] && stem=$(basename "$(dirname "$f")")
    tests="$tests"$'\n'$(git grep -lE "${mod//./\\.}|\\b${stem}\\b" -- 'tests/**/test_*.py' 2>/dev/null || true)
  done
  # A registered migration's outcome carries a digest of its import closure, nearly all of src/:
  # any src change can make it stale, and the test that says so names no module (a9bc8d3b4 went
  # red in CI on it, 2026-12-03).
  if [ -n "$src_py" ]; then
    echo "    src changed: + $CHANGE_GATE_TEST (registered migrations' outcome digests)"
    tests="$tests"$'\n'"$CHANGE_GATE_TEST"
  fi
fi
echo "    + ${#WHOLE_TREE_TESTS[@]} whole-tree guards, whatever changed"
tests="$tests"$'\n'$(printf '%s\n' "${WHOLE_TREE_TESTS[@]}")
tests=$(printf '%s\n' "$tests" | sed '/^$/d' | sort -u)
if [ -n "$tests" ]; then
  echo "    $(printf '%s\n' "$tests" | wc -l | tr -d ' ') test file(s): changed, naming a changed module, or whole-tree"
  # Tests of app state assert on a Postgres; without its URL they fail as if the change broke
  # them. This checkout's test database (make test-db-up) is used when it is running.
  if [ -z "${PODCAST_TEST_DATABASE_URL:-}" ]; then
    if db_url=$(bash scripts/tools/test_db.sh url 2>/dev/null); then
      export PODCAST_TEST_DATABASE_URL="$db_url"
      echo "    test database: this checkout's (make test-db-up)"
    else
      echo "    test database: none running; tests that need it fail (make test-db-up)"
    fi
  fi
  # pytest's temp trees go under TMPDIR, never /tmp: with TMPDIR unset its default pytest-of-<user>
  # trees filled the X3's /tmp tmpfs to 100% of its inodes on 2026-12-28 (batch-5 row 0q).
  case "${TMPDIR:-}" in
    "" | /tmp | /tmp/*)
      echo "    pytest: TMPDIR is unset or under /tmp; set it to a scratch directory and run again"
      ran=$((ran + 1)); echo "FAIL pytest"; failed+=(pytest) ;;
    *)
      # One directory per run: pytest empties --basetemp when it starts, so two runs sharing one
      # would delete each other's live temp trees.
      basetemp=$(mktemp -d "$TMPDIR/gates-changed-pytest.XXXXXX")
      # shellcheck disable=SC2086
      gate pytest "$PY" -m pytest -q -n 4 -p no:cacheprovider --basetemp="$basetemp" $tests
      rm -rf "$basetemp" ;;
  esac
fi
if [ -n "$md" ]; then
  # With lint-markdown's ignores (docs/wip, fixtures, ...), as CI and the commit hook: a docs/wip edit
  # failed here only (post-batch3 plan item 39).
  gate markdownlint make --no-print-directory lint-markdown-files MD_FILES="${md//$'\n'/ }"
  # Each record stamp a commit adds: zoned, and no later than that commit (2026-12-14). Staged
  # stamps are checked by the commit hook against the clock.
  if [ "$mode" = since ] && printf '%s\n' $md | grep -q '^docs/changes/'; then
    gate record-stamps python3 scripts/hooks/corpus_change_gate_hook.py \
      --range "$(git merge-base "$base" HEAD)..HEAD"
  fi
fi
if [ -n "$docs" ]; then
  gate docs make --no-print-directory docs
fi
# CI's `make spelling` reads src/ and docs/ with .codespellrc; a name it rejected passed every
# other local gate (public #2783, 2026-12-19). Same scope, same skips, changed files only.
spell=$(pick '^(src|docs)/' | grep -vE '\.(pyc|patch|json|xml|lock|mp3|whl)$' || true)
if [ -n "$spell" ]; then
  CODESPELL=.venv/bin/codespell
  [ -x "$CODESPELL" ] || CODESPELL=codespell
  # shellcheck disable=SC2086
  gate codespell "$CODESPELL" $spell
fi
if [ -n "$viewer" ]; then
  rel=$(printf '%s\n' "$viewer" | sed 's#^web/workbench/##')
  # shellcheck disable=SC2086
  gate "viewer vitest (related)" bash -c "cd web/workbench && node_modules/.bin/vitest related --run ${rel//$'\n'/ }"
  gate "viewer vue-tsc" bash -c "cd web/workbench && node_modules/.bin/vue-tsc --noEmit -p tsconfig.app.json"
  # shellcheck disable=SC2086
  gate "viewer eslint" bash -c "cd web/workbench && node_modules/.bin/eslint ${rel//$'\n'/ }"
fi
if [ -n "$workflows" ] && command -v actionlint >/dev/null; then
  # shellcheck disable=SC2086
  gate actionlint actionlint $workflows
fi

echo
echo "$(printf '%s\n' "$files" | wc -l | tr -d ' ') changed file(s), $ran gate(s)"
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed: ${failed[*]}"
  echo "GATES: FAIL"
  exit 1
fi
[ "$ran" -gt 0 ] || echo "no gate applies to these files (none of: py, md, docs, src or docs spelling, web src, workflows)"
echo "GATES: PASS"
