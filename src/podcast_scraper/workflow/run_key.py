"""The key of the run this process is running: what a writer names its run by.

A run's ``ingestion_runs`` row is keyed by ``orchestration._run_key``: its ``--run-id``, else its
run directory's name. A writer deep in a stage has ``cfg`` but not the run directory, and passing
``cfg.run_id`` alone named no run when none was given, so its row found no run and was not written
(batch 3 item 46; the interface agreed with ingestion, 2026-12-12). The run binds its key at its
start (``orchestration._begin_run``) and clears it at its end; :func:`run_key_of` is the key a
writer passes. One run at a time per process, as the show sidecar's binding assumes.
"""

from __future__ import annotations

from typing import Any, Optional

_BOUND: list[Optional[str]] = [None]


def bind_run(run_key: Optional[str]) -> None:
    """Bind the running run's key (``orchestration._run_key``), or clear it with ``None``."""
    _BOUND[0] = run_key


def bound_run_key() -> Optional[str]:
    """The bound run's key (its ``--run-id`` folded in), for a writer handed no ``cfg``."""
    return _BOUND[0]


def run_key_of(cfg: Any) -> Optional[str]:
    """The run key a writer passes: ``--run-id`` when given, else the bound run's; ``None``
    outside a run (a batch's own records, a CLI tool)."""
    return getattr(cfg, "run_id", None) or _BOUND[0]
