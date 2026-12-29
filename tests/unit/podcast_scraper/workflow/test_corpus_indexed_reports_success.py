"""RFC-145 Decision 1: ``stage_hooks.corpus_indexed`` says whether everything it ran succeeded.

The chain's derive link skips the themes and ``corpus_indexed`` on an empty delta, so it may
advance the fingerprint manifest only when they all succeeded; otherwise a hook that failed on a
night with changes would be skipped on every empty night after. A hook reports a failure by
returning ``False``; ``None`` (what every hook returned before) still counts as success. The
projections build counts as failed when it fails or another build holds its lease, since both
leave its output for a next run that an empty delta would skip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import patch

import pytest

from podcast_scraper import builtin_stage_hooks, stage_hooks
from podcast_scraper.db import projections
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.stage_hooks import PipelineHooks

pytestmark = pytest.mark.unit


def _run(results: List[Optional[bool]], outcome: str, tmp_path: Path) -> tuple[bool, List[str]]:
    ran: List[str] = []

    def hook(name: str, result: Optional[bool]) -> Any:
        def call(_root: Path) -> Optional[bool]:
            ran.append(name)
            return result

        return call

    exts = [
        Extension(
            name=f"e{i}",
            pipeline_hooks=PipelineHooks(name=f"e{i}", corpus_indexed=(hook(f"e{i}", r),)),
        )
        for i, r in enumerate(results)
    ]

    def build() -> str:
        ran.append("projections")
        return outcome

    with (
        patch.object(builtin_stage_hooks, "BUILTIN", PipelineHooks(name="builtin")),
        patch.object(projections, "after_batch", build),
        use_extensions(exts),
    ):
        ok = stage_hooks.corpus_indexed(tmp_path)
    return ok, ran


@pytest.mark.parametrize("outcome", ["published", "unchanged", "not_configured"])
def test_hooks_that_return_none_or_true_succeed(tmp_path: Path, outcome: str) -> None:
    assert _run([None, True], outcome, tmp_path) == (True, ["e0", "e1", "projections"])


def test_a_hook_that_returns_false_fails_and_the_rest_still_run(tmp_path: Path) -> None:
    assert _run([False, None], "published", tmp_path) == (False, ["e0", "e1", "projections"])


@pytest.mark.parametrize("outcome", ["failed", "lease_refused"])
def test_a_projections_build_that_did_not_publish_fails(tmp_path: Path, outcome: str) -> None:
    assert _run([None], outcome, tmp_path)[0] is False
