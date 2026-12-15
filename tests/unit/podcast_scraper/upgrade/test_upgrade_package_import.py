"""A registered migration module runs with ``python -m`` without runpy's RuntimeWarning.

Prod runs 0077's reply-snapshot maker as ``python -m podcast_scraper.upgrade.migrations.m0077_…``
(the run-sheet, §3.9). The lock's rehearsal showed that once a migration is registered, importing
the ``podcast_scraper.upgrade`` package imported the registry and so the migration module before
runpy ran it, and runpy warned "found in sys.modules after import of package". 0068 is registered
today, so it stands in for every registered module."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[4] / "src"


def test_a_registered_migration_runs_as_a_module_without_a_runtime_warning() -> None:
    env = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    done = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "podcast_scraper.upgrade.migrations.m0068_summaries_from_stored_replies",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert "found in sys.modules" not in done.stderr, done.stderr[-2000:]
    assert done.returncode == 0, done.stderr[-2000:]


def _run(*args: str) -> "subprocess.CompletedProcess[str]":
    env = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    return subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_importing_the_package_imports_no_migration() -> None:
    """What keeps every migration, registered or not, runnable with ``-m``: the package's import
    reaches no migration module, so none is in ``sys.modules`` before runpy runs it."""
    done = _run(
        "-c",
        "import sys, podcast_scraper.upgrade; "
        "print(sorted(m for m in sys.modules if m.startswith('podcast_scraper.upgrade.')))",
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"


def test_0077s_snapshot_maker_runs_as_a_module_without_a_runtime_warning() -> None:
    done = _run("-m", "podcast_scraper.upgrade.migrations.m0077_summaries_from_unparsed_replies",
                "--help")  # fmt: skip
    assert "found in sys.modules" not in done.stderr, done.stderr[-2000:]
    assert done.returncode == 0, done.stderr[-2000:]
    assert "--replies" in done.stdout


def test_the_names_mypy_sees_are_the_names_the_package_resolves() -> None:
    """The ``TYPE_CHECKING`` imports (what mypy and IDEs read), ``_NAMES`` (what runs) and
    ``__all__`` name the same eight."""
    import ast

    import podcast_scraper.upgrade as upgrade

    tree = ast.parse((SRC / "podcast_scraper" / "upgrade" / "__init__.py").read_text("utf-8"))
    typed = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING"
        for imp in node.body
        if isinstance(imp, ast.ImportFrom)
        for alias in imp.names
    }
    assert typed == set(upgrade._NAMES) == set(upgrade.__all__)


def test_the_package_still_offers_its_names() -> None:
    import podcast_scraper.upgrade as upgrade

    assert callable(upgrade.get_migrations)
    assert upgrade.UpgradeRunner.__name__ == "UpgradeRunner"
    assert set(upgrade.__all__) <= set(dir(upgrade))
