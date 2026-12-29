"""RFC-145 Testing, "a real chain": three processes exec'ing each other through ``exec_next``.

The second runs the real index link (``reindex.run_chain_link``, its build faked) and execs with
the index write lock held; the third runs the real derive link (its work faked) and must hold the
inherited lock: a fourth process's non-blocking ``flock`` on the file is refused while it runs, and
succeeds once it exits. The process id stays the same across both execs.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

import podcast_scraper

pytestmark = [pytest.mark.unit]

_FIRST = """
import os, sys
from pathlib import Path
from podcast_scraper import config
from podcast_scraper.workflow import chain

corpus = Path(sys.argv[1])
chain.LINK_MODULES[chain.LINK_INDEX] = "chain_second"
cfg = config.Config(rss="https://example.com/feed.xml", output_dir=str(corpus))
handoff = chain.new_chain(
    corpus, config_dump=cfg.model_dump(mode="json"), delta=None, origin=chain.ORIGIN_PIPELINE
)
chain.begin_step(handoff, chain.LINK_PIPELINE)
chain.end_step(handoff, chain.LINK_PIPELINE, status="succeeded", rc=0)
print("pid", os.getpid(), flush=True)
chain.exec_next(handoff, chain.LINK_INDEX)
"""

_SECOND = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
from podcast_scraper.search import indexer, reindex
from podcast_scraper.workflow import chain

chain.LINK_MODULES[chain.LINK_DERIVE] = "chain_third"
indexer.index_corpus = lambda *a, **k: SimpleNamespace(errors=[], lock_gave_up=False)
print("pid", os.getpid(), flush=True)
sys.exit(reindex.run_chain_link(Path(sys.argv[2])))
"""

_THIRD = """
import os, sys
from pathlib import Path
from podcast_scraper import stage_hooks
from podcast_scraper.workflow import derive

def themes(corpus, *, threshold):
    print("derive running", flush=True)
    sys.stdin.readline()

derive._build_themes = themes
stage_hooks.corpus_indexed = lambda corpus: True
print("pid", os.getpid(), flush=True)
sys.exit(derive.run_chain_link(Path(sys.argv[2])))
"""


def _flock_refused(path: Path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def test_the_derive_link_holds_the_lock_the_index_link_passed_it(tmp_path: Path) -> None:
    mods = tmp_path / "mods"
    mods.mkdir()
    for name, body in (("chain_first", _FIRST), ("chain_second", _SECOND), ("chain_third", _THIRD)):
        (mods / f"{name}.py").write_text(textwrap.dedent(body), encoding="utf-8")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    package_root = str(Path(podcast_scraper.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(mods), package_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    proc = subprocess.Popen(
        [sys.executable, str(mods / "chain_first.py"), str(corpus)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    killer = threading.Timer(120, proc.kill)
    killer.start()
    try:
        assert proc.stdin is not None and proc.stdout is not None
        lines = [proc.stdout.readline().strip() for _ in range(4)]
        pids = {line for line in lines if line.startswith("pid ")}
        assert len(pids) == 1 and pids == {f"pid {proc.pid}"}, lines
        assert lines[-1] == "derive running", lines
        lock = corpus / "search" / ".index-write.lock"
        assert _flock_refused(lock)
        proc.stdin.write("go\n")
        proc.stdin.flush()
        assert proc.wait(60) == 0
    finally:
        killer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert not _flock_refused(lock)
    assert not list((corpus / ".podcast_scraper" / "chain").iterdir())
