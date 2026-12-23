"""Run Eval's loop pipeline (eval-data 28d40492, projects/asr_loops) unchanged against
rhx_clone_rebuild4 as corpus_ro.

The scripts open their own engine on rhx0081q, with a password read from the dev container's
environment. This runner does not edit them. Instead it answers their `docker inspect` with a
placeholder and hands every `create_engine` the read-only engine from ro38 (the URL they build is
ignored). No password is read.

    ASR_LOOPS_OUT=<dir> python run_eval28.py EVAL_ROOT
"""

import os
import runpy
import subprocess
import sys
import types

import ro38
import sqlalchemy

ROOT = os.path.abspath(sys.argv[1])
HERE = os.path.join(ROOT, "projects", "asr_loops")
OUT = os.environ["ASR_LOOPS_OUT"]

_real_run = subprocess.run


def _run(argv, *a, **kw):
    if argv[:2] == ["docker", "--context"] and "inspect" in argv:
        return types.SimpleNamespace(stdout="POSTGRES_PASSWORD=unused\n", returncode=0)
    return _real_run(argv, *a, **kw)


_engine = sqlalchemy.create_engine(ro38.url())
with _engine.connect() as c:
    if c.execute(sqlalchemy.text("SELECT current_database()")).scalar_one() != ro38.DB:
        raise SystemExit("wrong database")
setattr(subprocess, "run", _run)
setattr(sqlalchemy, "create_engine", lambda *a, **kw: _engine)
sys.path[:0] = [HERE, ROOT]

for script, argv in [
    ("scan.py", []),
    ("looprate15.py", []),
    ("final.py", []),
    ("gi_overlap.py", [os.path.join(OUT, "final_ids.json")]),
]:
    print(f"== {script}", flush=True)
    sys.argv = [os.path.join(HERE, script), *argv]
    runpy.run_path(sys.argv[0], run_name="__main__")
