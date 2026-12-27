"""Rung 3 for a payload the fingerprint does not hash (0095's ``grounding_confidence``): forget the
named items' ``index_fingerprints``, and the next incremental build re-indexes exactly them.

Each case imports two episodes with one insight each, builds a temporary LanceDB with a fake
embedder, changes both insights' stored values, and checks what the next build writes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
from sqlalchemy import select, update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper.db.schema import content_items, index_fingerprints, insights  # noqa: E402
from podcast_scraper.search import two_tier_rows  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from tests.integration.search.test_two_tier_rows import (  # noqa: E402
    _build,
    _corpus,
    _DIM,
    _Embed,
    _with_hooks,
    engine,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401
from tests.unit.podcast_scraper.search.test_rows_source import _add_insight  # noqa: E402

__all__ = ["engine"]


def _insight_rows(conn: Any, item_id: int, **context: Any) -> list:
    found = conn.execute(
        select(insights.c.natural_id, insights.c.text).where(insights.c.item_id == item_id)
    ).all()
    return [
        (
            f"insight:{context['scope_tag']}:{nid}",
            text,
            {
                "doc_type": "insight",
                "episode_id": context["episode_id"],
                "source_id": nid,
                "grounded": True,
            },
        )
        for nid, text in found
    ]


def _items(engine: Engine) -> Dict[str, int]:
    with engine.connect() as c:
        return {
            str(n): int(i)
            for n, i in c.execute(select(content_items.c.natural_id, content_items.c.item_id))
        }


def _two_insights(engine: Engine) -> Dict[str, str]:
    """One insight per item, both at 0.9; returns item natural id -> insight natural id."""
    out = {}
    with engine.begin() as c:
        for natural_id, item_id in sorted(_items(engine).items()):
            nid = f"insight:{natural_id}"
            _add_insight(c, item_id, nid, 0.9)
            out[natural_id] = nid
    return out


def _lower_all(engine: Engine, value: float) -> None:
    with engine.begin() as c:
        c.execute(update(insights).values(grounding_confidence=value))


def _insight_table(lance: Path) -> Dict[str, dict]:
    table = LanceDBBackend(str(lance), embed_dim=_DIM).db.open_table("insights")
    return {r["id"]: r for r in table.to_arrow().to_pylist()}


def _confidence(lance: Path, insight: str) -> float:
    return float(
        next(r["confidence"] for i, r in _insight_table(lance).items() if i.endswith(insight))
    )


def _fingerprinted(engine: Engine) -> set:
    with engine.connect() as c:
        return set(c.execute(select(index_fingerprints.c.object_id)).scalars())


def test_a_forgotten_item_is_reindexed_with_its_new_value_and_the_other_is_byte_equal(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    pairs = _two_insights(engine)
    named, other = sorted(pairs)
    with _with_hooks(_insight_rows):
        _build(engine, root, lance, _Embed())
        before = _insight_table(lance)
        _lower_all(engine, 0.85)
        forgotten = two_tier_rows.forget_item_fingerprints(
            engine, {named}, model_id=two_tier_rows.DEFAULT_MODEL
        )
        embed = _Embed()
        _build(engine, root, lance, embed)
    after = _insight_table(lance)
    assert forgotten == 1
    assert embed.texts == []
    assert _confidence(lance, pairs[named]) == pytest.approx(0.85)
    assert _confidence(lance, pairs[other]) == pytest.approx(0.9)
    other_ids = {i for i in before if i.endswith(pairs[other])}
    assert other_ids and all(after[i] == before[i] for i in other_ids)
    assert _fingerprinted(engine) == set(pairs)


def test_a_second_run_writes_the_same_rows(engine: Engine, tmp_path: Path) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    pairs = _two_insights(engine)
    named = sorted(pairs)[0]
    with _with_hooks(_insight_rows):
        _build(engine, root, lance, _Embed())
        _lower_all(engine, 0.85)
        two_tier_rows.forget_item_fingerprints(
            engine, {named}, model_id=two_tier_rows.DEFAULT_MODEL
        )
        _build(engine, root, lance, _Embed())
        once = _insight_table(lance)
        two_tier_rows.forget_item_fingerprints(
            engine, {named}, model_id=two_tier_rows.DEFAULT_MODEL
        )
        embed = _Embed()
        _build(engine, root, lance, embed)
    assert embed.texts == []
    assert _insight_table(lance) == once


def test_without_forgetting_the_build_keeps_the_old_value(engine: Engine, tmp_path: Path) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    pairs = _two_insights(engine)
    with _with_hooks(_insight_rows):
        _build(engine, root, lance, _Embed())
        _lower_all(engine, 0.85)
        _build(engine, root, lance, _Embed())
    assert [_confidence(lance, i) for i in pairs.values()] == pytest.approx([0.9, 0.9])


def test_a_name_that_is_no_item_is_refused_and_nothing_is_forgotten(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    pairs = _two_insights(engine)
    with _with_hooks(_insight_rows):
        _build(engine, root, lance, _Embed())
    held = _fingerprinted(engine)
    with pytest.raises(ValueError, match="no-such-item"):
        two_tier_rows.forget_item_fingerprints(
            engine, {sorted(pairs)[0], "no-such-item"}, model_id=two_tier_rows.DEFAULT_MODEL
        )
    assert _fingerprinted(engine) == held
