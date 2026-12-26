"""Common's extensions for a run from a Common checkout, as 0080's clone re-measure found them.

``load(common)`` writes Common's entry-point shim (``scripts/run_tests.py`` ``entry_point_shims``)
into a temporary directory and puts it and Common's ``src`` on ``sys.path``, so
``podcast_scraper.extensions.load_extensions`` finds Common's extensions as an installed Common
would. Nothing is installed; the directory is removed at exit.
"""

import atexit
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List


def load(common: str) -> List[str]:
    root = Path(common).resolve()
    sys.path.insert(0, str(root / "scripts"))
    from run_tests import entry_point_shims

    dest = Path(tempfile.mkdtemp(prefix="shim0081-"))
    atexit.register(shutil.rmtree, dest, True)
    for p in [*entry_point_shims([root], dest), root / "src"]:
        sys.path.insert(0, str(p))
    from podcast_scraper.extensions import load_extensions

    return [e.name for e in load_extensions()]
