"""Managed corpus upgrade-path framework (#862).

A small, ordered, idempotent migration runner for moving a deployed corpus across
releases (the first concrete step being the 2.6 → 2.7 FAISS → LanceDB migration,
#858). Two design rules make it forward-compatible with a future database backend
replacing files-on-disk:

1. **Storage-agnostic state.** *Where* the current version and the applied-migration
   ledger live is behind the ``StateStore`` protocol (``state.py``). Today that is
   JSON on disk (``FilesystemStateStore``); introducing a DB means adding one
   ``DbStateStore`` that reads/writes a ``schema_migrations`` table — the runner and
   CLI never change.
2. **Opaque migration steps.** A ``Migration`` (``migration.py``) exposes
   ``apply`` / ``verify`` / ``plan`` and nothing about storage. A step may rewrite
   files today and target a DB tomorrow; the runner only sequences them and records
   the ledger.

The runner is ledger-driven (Rails/Django-style): a migration runs unless its id is
already recorded, so it is safe to re-run and maps directly onto a DB migrations
table when that day comes.
"""

from __future__ import annotations

import importlib
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .migration import Migration, MigrationContext, MigrationResult
    from .registry import get_migrations
    from .runner import UpgradeRunner, UpgradeStatus
    from .state import FilesystemStateStore, StateStore

# Resolved on first use (PEP 562), not at import: the registry imports every registered migration,
# and a migration module run with ``python -m`` (0077's snapshot maker on prod) was then already
# imported when runpy ran it, which warns and runs the module twice.
_NAMES = {
    "Migration": ".migration",
    "MigrationContext": ".migration",
    "MigrationResult": ".migration",
    "get_migrations": ".registry",
    "UpgradeRunner": ".runner",
    "UpgradeStatus": ".runner",
    "FilesystemStateStore": ".state",
    "StateStore": ".state",
}


def __getattr__(name: str) -> Any:
    module = _NAMES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_NAMES})


__all__ = [
    "Migration",
    "MigrationContext",
    "MigrationResult",
    "StateStore",
    "FilesystemStateStore",
    "UpgradeRunner",
    "UpgradeStatus",
    "get_migrations",
]
