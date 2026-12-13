#!/usr/bin/env bash
# run_mutants80.sh: each 0080 mutant in place of the module, both 0080 test files, KILLED/SURVIVED per mutant.
# The original is restored from a backup after every mutant and checked by sha256 at the end.
S=/home/marko/.cache/claude-tmp/claude-1000/-work-closelistening-ingestion/c7059843-390b-47f6-9169-6a053b13ed9f/scratchpad
P=$S/pub-0069n
M=$P/src/podcast_scraper/upgrade/migrations/m0080_host_names_guarded.py
B=$S/rowsmig/m0080.orig.py
D=$S/rowsmig/mutants80
cp "$M" "$B"
want=$(sha256sum "$B" | cut -d' ' -f1)
restore() { cp "$B" "$M"; }
trap restore EXIT INT TERM
cd "$P" || exit 2
"$P/.venv/bin/python" "$P/docs/wip/changes/0080_host_names_guarded/make_mutants80.py" "$B" "$D" || exit 2
killed=0; survived=0
for f in "$D"/m*.py; do
  cp "$f" "$M"
  env PYTHONPATH="$P/src" PODCAST_TEST_DATABASE_URL=postgresql://podcast:podcast@127.0.0.1:32784/postgres \
    "$P/.venv/bin/python" -m pytest tests/unit/podcast_scraper/upgrade/test_m0080_host_names_guarded.py \
    tests/integration/upgrade/test_m0080_host_names_guarded.py -q -x -p no:cacheprovider \
    --basetemp=/tmp/claude-1000/bt/mu80 > "$D/$(basename "$f" .py).log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then echo "SURVIVED $(basename "$f" .py)"; survived=$((survived+1));
  else echo "KILLED   $(basename "$f" .py) ($(grep -m1 -oE '^FAILED [^ ]+' "$D/$(basename "$f" .py).log" | sed 's/.*:://'))"; killed=$((killed+1)); fi
  restore
done
got=$(sha256sum "$M" | cut -d' ' -f1)
echo "MUTANTS killed=$killed survived=$survived restored=$([ "$got" = "$want" ] && echo ok || echo MISMATCH)"
