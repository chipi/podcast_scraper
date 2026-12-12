#!/usr/bin/env bash
# 0075 §7 on c0075_meas, a TEMPLATE copy of the chain clone c0073_dry (0072, 0073, 0074 applied;
# never prod): census before, apply, census after, a second apply (refused), undo, census again.
# Run from the worktree root.
set -u
D=docs/wip/changes/0075_insight_voice_flags
DB=c0075_meas
URL=postgresql+psycopg://podcast:podcast@127.0.0.1:32784/$DB
export PGPASSWORD=podcast PGOPTIONS='-c max_parallel_workers_per_gather=0'
census() { psql -h 127.0.0.1 -p 32784 -U podcast -d $DB -X -q -f $D/census.sql; }
echo "== census before"; census
echo "== apply, second apply, undo"
PYTHONPATH=src .venv/bin/python $D/run_0075.py "$URL" apply
echo "== census after apply"; census
PYTHONPATH=src .venv/bin/python $D/run_0075.py "$URL" again
PYTHONPATH=src .venv/bin/python $D/run_0075.py "$URL" undo
echo "== census after undo"; census
