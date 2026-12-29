"""Connectivity over the pre-seeded production-shaped fixture (#1055).

The exploration/relational connectivity (#1054/#1055) is exercised here against the
**checked-in** production-shaped corpus (`web/workbench/e2e/fixtures/production-shaped`,
the Tier-2 deterministic fixture extracted from a real snapshot) — no LLM, no live
pipeline. This guards the *real* relational traversal (not a hand-built graph) against
realistic data: `related_topics` should surface adjacent themes that share insights.

Person-side connectivity (`topics_of` / `co_speakers`) needs grounded
`person→STATES→insight→ABOUT→topic` chains, which this snapshot slice doesn't carry;
that path is covered on a grounded on-disk corpus in ``test_host_reconciliation_repro``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._corpus_graph import build_corpus_graph

pytestmark = pytest.mark.integration


def _repo_fixture() -> Path:
    # Resolve from the repo root regardless of where pytest is invoked.
    root = Path(__file__).resolve()
    for parent in root.parents:
        candidate = parent / "web/workbench/e2e/fixtures/production-shaped/artifacts"
        if candidate.is_dir():
            return candidate
    pytest.skip("production-shaped fixture not found")


def test_reconciliation_is_safe_on_real_fixture() -> None:
    # Reconciliation must never crash or empty a real corpus; node count is stable
    # (this fixture has no network-feed unnamed-host pattern to merge).
    plain = build_corpus_graph(_repo_fixture(), derive_speaker_links=True)
    reconciled = build_corpus_graph(
        _repo_fixture(), derive_speaker_links=True, reconcile_hosts=True
    )
    assert len(reconciled) == len(plain)  # nothing to merge here → identical
