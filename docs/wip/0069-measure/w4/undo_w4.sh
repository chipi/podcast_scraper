#!/usr/bin/env bash
# undo_w4.sh: W4's undo proof on a TEMPLATE copy of c_mv_b (ingestion test server, never prod).
# 1 baseline map; 2 build + commit with batch-3 code (Common 891c3b7, W4, + Public batch-3);
# 3 build + commit with the previous release (Common main fc4ac74 + its PUBLIC_REF 9c5d66e);
# 4 compare 3 to 1; 5 the previous release's served map on rows, with a /2 ledger file beside it.
set -u
S=/home/marko/.cache/claude-tmp/claude-1000/-work-closelistening-ingestion/c7059843-390b-47f6-9169-6a053b13ed9f/scratchpad
PY=$S/pub-0069n/.venv/bin/python
DB=c_mv_w4u
U=postgresql://podcast:podcast@127.0.0.1:32784/$DB
O=$S/w4/undo
UNDO=$S/pub-0069n/docs/wip/0069-measure
mkdir -p "$O"
export PODCAST_DATABASE_URL=$U PODCAST_DATABASE_RO_URL=$U PODCAST_DATABASE_CORPUS_RO_URL=$U
export PODCAST_DATABASE_PIPELINE_RW_URL=$U PODCAST_DATABASE_MIGRATOR_URL=$U
export PODCAST_CORPUS_SERVED_FROM_ROWS=1
new() { PYTHONPATH=$S/pub-0069n/src:$S/common-w4r/src PODCAST_SCRAPER_ROOT=$S/pub-0069n "$PY" "$@"; }
old() { PYTHONPATH=$S/pub-prev/src:$S/common-prev/src PODCAST_SCRAPER_ROOT=$S/pub-prev "$PY" "$@"; }
echo "new common $(git -C $S/common-w4r rev-parse --short HEAD), old common $(git -C $S/common-prev rev-parse --short HEAD), old public $(git -C $S/pub-prev rev-parse --short HEAD)"
new "$UNDO/undo.py" "$U" "$S/rehearsal/spec" baseline "$O/1_baseline.json" || exit 1
new "$UNDO/undo.py" "$U" "$S/rehearsal/spec" build "$O/2_w4.json" || exit 2
new "$UNDO/undo_compare.py" "$O/1_baseline.json" "$O/2_w4.json" | head -1
old "$UNDO/undo.py" "$U" "$S/rehearsal/spec" build "$O/3_previous.json" || exit 3
echo "previous release vs baseline:"
new "$UNDO/undo_compare.py" "$O/1_baseline.json" "$O/3_previous.json"
echo "served check, previous release:"
old "$S/w4/served_check.py" "$O/1_baseline.json" "$O/5_served_previous.json" || exit 5
echo "served check, W4 code (same file, for contrast):"
new "$S/w4/served_check.py" "$O/1_baseline.json" "$O/5_served_w4.json" || exit 6
echo UNDO_W4_DONE
