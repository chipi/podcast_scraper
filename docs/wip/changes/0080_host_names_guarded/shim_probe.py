"""shim_probe.py <common checkout>: writes Common's entry-point shim (scripts/run_tests.py
entry_point_shims) into a temp dir, puts it and Common's src on sys.path, and prints what
podcast_scraper.extensions.load_extensions finds. Installs nothing; the temp dir is removed."""

import sys
import tempfile
from importlib import metadata
from pathlib import Path

common = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(common / "scripts"))
from run_tests import entry_point_shims  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    dests = entry_point_shims([common], Path(d))
    for p in [*dests, common / "src"]:
        sys.path.insert(0, str(p))
    print("shim dirs:", len(dests))
    print(
        "entry points:",
        [ep.name for ep in metadata.entry_points(group="podcast_scraper.extensions")],
    )
    from podcast_scraper.extensions import load_extensions

    exts = load_extensions()
    print("extensions:", [e.name for e in exts])
