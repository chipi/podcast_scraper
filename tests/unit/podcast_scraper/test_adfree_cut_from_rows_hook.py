"""The ``adfree_cut_from_rows`` stage hook: Common's ad cut reached from rows, read-only (0082). The
cut is private (ADR-170), so a rows migration that re-cuts a served ad-free document asks the hook
and refuses when no owner answers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterator, List

import pytest

from podcast_scraper import stage_hooks
from podcast_scraper.stage_hooks import PipelineHooks

ROWS = [SimpleNamespace(seq=0, text="Ann: Hi.", start_ms=0, end_ms=900, voice_id="S0")]


def _owners(monkeypatch: pytest.MonkeyPatch, owners: List[PipelineHooks]) -> None:
    def _all() -> Iterator[PipelineHooks]:
        yield from owners

    monkeypatch.setattr(stage_hooks, "_all", _all)


def test_without_an_owner_there_is_no_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    _owners(monkeypatch, [PipelineHooks(name="bare")])
    assert stage_hooks.provides_adfree_cut_from_rows() is False
    assert stage_hooks.adfree_cut_from_rows(ROWS) is None


def test_the_first_owner_that_sets_it_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Any] = []

    def cut(rows: Any) -> Any:
        seen.append(list(rows))
        return [0], {"excised_ranges": []}

    def later(rows: Any) -> Any:
        raise AssertionError("only the first owner answers")

    _owners(
        monkeypatch,
        [
            PipelineHooks(name="bare"),
            PipelineHooks(name="owner", adfree_cut_from_rows=cut),
            PipelineHooks(name="later", adfree_cut_from_rows=later),
        ],
    )
    assert stage_hooks.provides_adfree_cut_from_rows() is True
    assert stage_hooks.adfree_cut_from_rows(ROWS) == ([0], {"excised_ranges": []})
    assert seen == [ROWS]
