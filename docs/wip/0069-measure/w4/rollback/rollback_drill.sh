#!/usr/bin/env bash
# rollback_drill.sh: run-sheet §3.13's undo, its two commands as written, with the previous release
# (Common fc4ac74, Public 9c5d66e), on a TEMPLATE copy of c_mv_b (ingestion test server, never
# prod) carrying batch 3 with W4 (an identity build and a projections build with Common 891c3b7).
# "${CUT[@]}" (prod's docker compose) is replaced by the previous release's code on PYTHONPATH and
# the clone's URLs; --output-dir is a scratch copy of the rehearsal's feeds spec dir (the identity
# build reads feeds.spec.yaml from the corpus root).
set -u
S=/home/marko/.cache/claude-tmp/claude-1000/-work-closelistening-ingestion/c7059843-390b-47f6-9169-6a053b13ed9f/scratchpad
PY=$S/pub-0069n/.venv/bin/python
DB=c_mv_w4r
U=postgresql://podcast:podcast@127.0.0.1:32784/$DB
O=$S/w4/rollback
UNDO=$S/pub-0069n/docs/wip/0069-measure
OUT=$O/output
rm -rf "$O" && mkdir -p "$O" && cp -r "$S/rehearsal/spec" "$OUT"
export PODCAST_DATABASE_URL=$U PODCAST_DATABASE_RO_URL=$U PODCAST_DATABASE_CORPUS_RO_URL=$U
export PODCAST_DATABASE_PIPELINE_RW_URL=$U PODCAST_DATABASE_MIGRATOR_URL=$U
export PODCAST_CORPUS_SERVED_FROM_ROWS=1
new() { PYTHONPATH=$S/pub-0069n/src:$S/common-w4r/src PODCAST_SCRAPER_ROOT=$S/pub-0069n "$PY" "$@"; }
old() { PYTHONPATH=$S/pub-prev/src:$S/common-prev/src PODCAST_SCRAPER_ROOT=$S/pub-prev "$PY" "$@"; }
builds() {
  psql "$U" -At -c "select 'identity '||build_id||' '||state||' '||rule_version from corpus.identity_builds order by build_id" \
    -c "select 'projections '||build_id||' '||state||' identity_build_id='||coalesce(inputs->>'identity_build_id','-') from corpus.projection_builds order by build_id"
}
echo "new common $(git -C $S/common-w4r rev-parse --short HEAD); old common $(git -C $S/common-prev rev-parse --short HEAD), old public $(git -C $S/pub-prev rev-parse --short HEAD)"
echo "== 0 before"; builds
new "$UNDO/undo.py" "$U" "$OUT" baseline "$O/1_baseline.json" || exit 1
echo "== 1 batch 3 + W4: identity build, then projections"
new "$UNDO/undo.py" "$U" "$OUT" build "$O/2_w4.json" || exit 2
new -m podcast_scraper.cli db build-projections || exit 3
builds
echo "== 2 the undo, previous release: step 1 (enrich --only insight_density)"
old -m podcast_scraper.cli enrich --output-dir "$OUT" --only insight_density; echo "ENRICH_EXIT=$?"
builds
echo "== 2 the undo, previous release: step 2 (db build-projections)"
old -m podcast_scraper.cli db build-projections; echo "PROJECTIONS_EXIT=$?"
builds
echo "== 3 the maps"
new "$UNDO/undo.py" "$U" "$OUT" baseline "$O/3_after_undo.json" || exit 4
echo "W4 against baseline:"; new "$UNDO/undo_compare.py" "$O/1_baseline.json" "$O/2_w4.json" | head -1
echo "after undo against W4:"; new "$UNDO/undo_compare.py" "$O/2_w4.json" "$O/3_after_undo.json" | head -1
echo "after undo against baseline:"; new "$UNDO/undo_compare.py" "$O/1_baseline.json" "$O/3_after_undo.json"
echo ROLLBACK_DRILL_DONE
