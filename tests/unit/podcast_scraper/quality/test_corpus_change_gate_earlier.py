"""The change gate asks the clone's files ledger only for the files migrations before this one."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

_spec = importlib.util.spec_from_file_location(
    "corpus_change_gate",
    Path(__file__).resolve().parents[4] / "scripts" / "measure" / "corpus_change_gate.py",
)
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


class _M:
    def __init__(self, mid: str, kind: str = "files") -> None:
        self.id = mid
        self.kind = kind


def test_a_rows_migration_is_never_asked_of_the_files_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 0055 runs on rows and records in the rows store (upgrade/rows.py), never in a clone's files
    # ledger; the files runner skips it, so asking for it refused 0056-0061 forever.
    registry = [_M("0054_a"), _M("0055_r", kind="rows"), _M("0056_b"), _M("0057_c")]
    monkeypatch.setattr(gate, "get_migrations", lambda: registry)
    assert gate.missing_earlier(registry[3], {"0054_a", "0056_b"}) == []
    assert gate.missing_earlier(registry[3], {"0054_a"}) == ["0056_b"]
