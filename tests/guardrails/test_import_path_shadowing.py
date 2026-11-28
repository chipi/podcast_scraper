"""No directory on ``sys.path`` but ``src`` may hold a name ``src`` ships as a top-level package.

THE BLINDNESS THIS GUARDS. ``tests/unit`` holds a ``podcast_obs`` test package, named after the
real one. Eight test modules put ``tests/unit`` at ``sys.path[0]``
when they were collected (a "run from within the package directory" shim whose ``PROJECT_ROOT``
was one level short). The first ``import podcast_obs`` after that found the test package, so
``routes/ops.py``'s ``from podcast_obs.aggregate import ...`` raised ``ModuleNotFoundError`` and
``test_news_never_served_guard`` failed. It failed only in a run where nothing had imported the
real ``podcast_obs`` before that route did, so it depended on test order.

Collection runs every module's top level before any test, so this check sees each insert made
by a module collected in the same process, whichever order the tests then run in.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"


def _shipped() -> set[str]:
    return {
        p.name if p.is_dir() else p.stem
        for p in SRC.iterdir()
        if (p.is_dir() and (p / "__init__.py").exists()) or p.suffix == ".py"
    }


def test_no_repo_directory_on_sys_path_shadows_a_shipped_package() -> None:
    shipped = _shipped()
    clashes = []
    for entry in sys.path:
        try:
            path = Path(entry or ".").resolve()
        except OSError:
            continue
        if path == SRC or REPO not in (path, *path.parents) or not path.is_dir():
            continue
        for name in shipped:
            # A directory without __init__.py is a namespace portion, which the import system
            # uses only when no entry holds a regular package or module of that name.
            if (path / name / "__init__.py").exists() or (path / f"{name}.py").exists():
                clashes.append(f"{path.relative_to(REPO)}/{name}")
    assert not clashes, (
        "a sys.path entry other than src holds a package src ships, so a first import of it can "
        "load the wrong one: "
        + ", ".join(sorted(set(clashes)))
        + ". Imports come from src via pytest's pythonpath; drop the sys.path.insert."
    )
