"""A full rows build hands the sweep its live keys as ``LiveKeys`` (8 bytes a key, not a set of
tuples), and they are every vector key the build stored, so the sweep deletes nothing live."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]
pytest.importorskip("lancedb")

from podcast_scraper.search import two_tier_rows  # noqa: E402
from tests.integration.search.test_two_tier_rows import (  # noqa: E402,F401
    _build,
    _corpus,
    _Embed,
    _vectors,
    engine,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401


def test_a_full_build_sweeps_with_live_keys_that_hold_every_stored_vector(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    seen: List[Any] = []
    sweep = two_tier_rows._sweep_vectors

    def recording(engine: Engine, model_id: str, live: Any, started: Any) -> int:
        seen.append(live)
        return sweep(engine, model_id, live, started)

    monkeypatch.setattr(two_tier_rows, "_sweep_vectors", recording)
    stats = _build(engine, root, lance, _Embed())
    assert len(seen) == 1
    live = seen[0]
    assert isinstance(live, two_tier_rows.LiveKeys)
    stored = _vectors(engine)
    assert stored, "the build stored no vector; the case is vacuous"
    missing = sorted(k for k in stored if k not in live)
    assert not missing, missing[:8]
    assert len(live) >= len(stored)
    assert stats.stale_vectors_deleted == 0
