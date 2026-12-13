#!/usr/bin/env bash
# rollback_drill3.sh: run-sheet §3.13's undo with the previous release's IMAGE
# (ghcr.io/chipi/closelistening-common-api:sha-fc4ac74, Public 9c5d66e inside) on the dev engine
# (docker --context dev; never the production socket), against a TEMPLATE copy of c_mv_b carrying
# batch 3 with W4. The script is identity_rebuild.py at Public 3dade125f, mounted read-only.
# Prod runs it through `docker compose … run --rm corpus-cutover` (no compose file here); this is
# the same image, entrypoint (/secrets-shim.sh), mount and arguments with `docker run`, the
# database reached through the test server's network namespace.
set -u
S=/home/marko/.cache/claude-tmp/claude-1000/-work-closelistening-ingestion/c7059843-390b-47f6-9169-6a053b13ed9f/scratchpad
PY=$S/pub-0069n/.venv/bin/python
DB=c_mv_w4e
U=postgresql://podcast:podcast@127.0.0.1:32784/$DB
UC=postgresql://podcast:podcast@127.0.0.1:5432/$DB
IMG=ghcr.io/chipi/closelistening-common-api:sha-fc4ac74
NET=container:podcast-scraper-test-db-wt-b3walk
O=$S/w4/rollback3
UNDO=$S/pub-0069n/docs/wip/0069-measure
R=$S/w4/rb3
OUT=$O/output
rm -rf "$O" && mkdir -p "$O" && cp -r "$S/rehearsal/spec" "$OUT" && chmod -R a+rX "$OUT"
export PODCAST_DATABASE_URL=$U PODCAST_DATABASE_RO_URL=$U PODCAST_DATABASE_CORPUS_RO_URL=$U
export PODCAST_DATABASE_PIPELINE_RW_URL=$U PODCAST_DATABASE_MIGRATOR_URL=$U
export PODCAST_CORPUS_SERVED_FROM_ROWS=1
new() { PYTHONPATH=$S/pub-0069n/src:$S/common-w4r/src PODCAST_SCRAPER_ROOT=$S/pub-0069n "$PY" "$@"; }
img() {
  docker --context dev run --rm --network "$NET" \
    -e PODCAST_DATABASE_URL="$UC" -e PODCAST_DATABASE_RO_URL="$UC" \
    -e PODCAST_DATABASE_CORPUS_RO_URL="$UC" -e PODCAST_DATABASE_PIPELINE_RW_URL="$UC" \
    -e PODCAST_DATABASE_MIGRATOR_URL="$UC" -e PODCAST_DB_APPLICATION_NAME=corpus-cutover \
    "$@"
}
builds() {
  psql "$U" -At -c "select 'identity '||build_id||' '||state from corpus.identity_builds order by build_id" \
    -c "select 'projections '||build_id||' '||state||' identity_build_id='||coalesce(inputs->>'identity_build_id','-') from corpus.projection_builds order by build_id"
}
echo "image $(docker --context dev image inspect $IMG --format '{{index .Config.Labels "org.opencontainers.image.revision"}} public={{index .Config.Labels "closelistening.public-ref"}} {{index .RepoDigests 0}}')"
echo "script sha256 $(sha256sum $R/identity_rebuild.py | cut -d' ' -f1)"
echo "== 0 before"; builds
new "$UNDO/undo.py" "$U" "$OUT" baseline "$O/1_baseline.json" || exit 1
echo "== 1 batch 3 + W4: identity build, then projections"
new "$UNDO/undo.py" "$U" "$OUT" build "$O/2_w4.json" || exit 2
new -m podcast_scraper.cli db build-projections > "$O/w4_projections.log" 2>&1 || exit 3
builds
echo "== 2a guard: the script without PODCAST_CORPUS_SERVED_FROM_ROWS"
img -v "$R/identity_rebuild.py:/app/rollback/identity_rebuild.py:ro" -v "$OUT:/app/output" \
  "$IMG" python /app/rollback/identity_rebuild.py /app/output; echo "GUARD_EXIT=$?"
builds
echo "== 2b step 1: identity_rebuild.py in the previous release's image"
img -e PODCAST_CORPUS_SERVED_FROM_ROWS=1 \
  -v "$R/identity_rebuild.py:/app/rollback/identity_rebuild.py:ro" -v "$OUT:/app/output" \
  "$IMG" python /app/rollback/identity_rebuild.py /app/output; echo "REBUILD_EXIT=$?"
builds
echo "== 2c step 2: db build-projections in the previous release's image"
img -e PODCAST_CORPUS_SERVED_FROM_ROWS=1 -v "$OUT:/app/output" \
  "$IMG" python -m podcast_scraper.cli db build-projections; echo "PROJECTIONS_EXIT=$?"
builds
echo "== 3 the maps"
new "$UNDO/undo.py" "$U" "$OUT" baseline "$O/3_after.json" || exit 4
echo "W4 against baseline:"; new "$UNDO/undo_compare.py" "$O/1_baseline.json" "$O/2_w4.json" | head -1
echo "after undo against W4:"; new "$UNDO/undo_compare.py" "$O/2_w4.json" "$O/3_after.json" | head -1
echo "after undo against baseline:"; new "$UNDO/undo_compare.py" "$O/1_baseline.json" "$O/3_after.json"
echo ROLLBACK_DRILL3_DONE
