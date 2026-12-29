"""Batch 5 row 39: an index build creates only the indices that are missing, never rebuilds them.

``create_indices`` rebuilt every tier's FTS and IVF index (``replace=True``) on every build. On
prod's tables that took +1,552 MiB native in 10 s on a night that re-indexed nothing (ing39, run 3),
and the nightly's 2560m cap killed it. ``compact`` (``optimize``) already folds new rows into the
existing indices: LanceDB 0.41 documents it, and the tests below check it. So an index is created
only when it is missing, or for a tier the build replaced wholesale (``rebuild``). A vector index
trained on N rows is retrained only by an explicit ``index --retrain-indices``; at 2N rows the
build says so and still creates nothing, since a retrain inside the nightly costs what the rebuild
did.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from podcast_scraper.search.backend import InsightDocument, SearchQuery, SegmentDocument

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

lancedb = pytest.importorskip("lancedb")

from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402

FLOOR = LanceDBBackend._MIN_VECTOR_INDEX_ROWS


def _emb(i: int) -> List[float]:
    return [((i * k) % 97) / 97.0 for k in (1, 3, 7, 11)]


def _seg(i: int, text: str = "") -> SegmentDocument:
    return SegmentDocument(
        id=f"s{i}",
        text=text or f"row {i}",
        show_id="A",
        episode_id=f"ep{i // 50}",
        start_time=0.0,
        end_time=1.0,
        embedding=_emb(i),
    )


def _backend(tmp_path: Path, rows: int) -> LanceDBBackend:
    b = LanceDBBackend(str(tmp_path / "lance"), embed_dim=4)
    b.upsert_segments([_seg(i) for i in range(rows)])
    b.upsert_insight(
        InsightDocument(
            id="insight:1",
            text="an insight",
            show_id="A",
            episode_id="ep0",
            entity_type="claim",
            confidence=0.9,
            derived=False,
            embedding=_emb(1),
        )
    )
    return b


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, str]]:
    """Every index creation, as ``(tier, "fts" | "vector")``, through any backend."""
    monkeypatch.delenv("PODCAST_SEARCH_EXACT_VECTORS", raising=False)
    made: List[Tuple[str, str]] = []
    real_open = LanceDBBackend._open_if_exists

    class _Spy:
        def __init__(self, table: Any, tier: str) -> None:
            self._table, self._tier = table, tier

        def __getattr__(self, name: str) -> Any:
            return getattr(self._table, name)

        def create_fts_index(self, *a: Any, **k: Any) -> Any:
            made.append((self._tier, "fts"))
            return self._table.create_fts_index(*a, **k)

        def create_index(self, *a: Any, **k: Any) -> Any:
            made.append((self._tier, "vector"))
            return self._table.create_index(*a, **k)

    def spying_open(self: LanceDBBackend, tier: str) -> Any:
        table = real_open(self, tier)
        return _Spy(table, tier) if table is not None else None

    monkeypatch.setattr(LanceDBBackend, "_open_if_exists", spying_open)
    return made


def _coverage(b: LanceDBBackend) -> dict:
    return {
        c["index"]: c["unindexed_rows"]
        for c in b.index_coverage()
        if c["table"] == b.TABLES["segment"] and c["present"]
    }


def test_a_build_with_nothing_changed_creates_no_index(tmp_path, calls) -> None:
    b = _backend(tmp_path, FLOOR + 44)
    b.create_indices()
    assert ("segment", "fts") in calls and ("segment", "vector") in calls
    calls.clear()
    b.compact()
    b.create_indices()
    assert calls == []


def test_new_rows_are_folded_into_the_indices_by_compact_not_rebuilt(tmp_path, calls) -> None:
    n = FLOOR + 44
    b = _backend(tmp_path, n)
    b.create_indices()
    calls.clear()
    b.upsert_segments([_seg(n + 1, "zyxwvutsrq quibblesome")])
    assert _coverage(b) == {"vector": 1, "fts": 1}
    b.compact()
    b.create_indices()
    assert calls == []
    assert _coverage(b) == {"vector": 0, "fts": 0}
    bm25 = b.search_bm25(SearchQuery(text="quibblesome", embedding=[], tier="segment"))
    assert [r.doc_id for r in bm25][:1] == [f"s{n + 1}"]
    vec = b.search_vector(SearchQuery(text="", embedding=_emb(n + 1), k=10, tier="segment"))
    assert f"s{n + 1}" in [r.doc_id for r in vec]


def test_a_missing_index_is_created_and_only_that_one(tmp_path, calls) -> None:
    b = _backend(tmp_path, 10)
    b.create_indices()
    assert sorted(calls) == [("insight", "fts"), ("segment", "fts")]
    calls.clear()
    b.upsert_segments([_seg(i) for i in range(10, FLOOR + 44)])
    b.create_indices()
    assert calls == [("segment", "vector")]


def test_a_tier_in_rebuild_is_recreated_and_no_other(tmp_path, calls) -> None:
    b = _backend(tmp_path, FLOOR + 44)
    b.create_indices()
    calls.clear()
    b.create_indices(rebuild=frozenset({"segment"}))
    assert sorted(calls) == [("segment", "fts"), ("segment", "vector")]


def test_the_rows_a_vector_index_was_trained_on_are_recorded(tmp_path, calls) -> None:
    n = FLOOR + 44
    b = _backend(tmp_path, n)
    b.write_index_meta("m")
    b.create_indices()
    meta = b.read_index_meta() or {}
    assert meta["vector_trained_rows"] == {"segment": n}
    assert meta["embedding_model"] == "m"
    b.write_index_meta("m")
    assert (b.read_index_meta() or {})["vector_trained_rows"] == {"segment": n}


def test_at_twice_the_trained_rows_the_build_warns_and_creates_nothing(
    tmp_path, calls, caplog
) -> None:
    n = FLOOR + 44
    b = _backend(tmp_path, n)
    b.write_index_meta("m")
    b.create_indices()
    calls.clear()
    b.upsert_segments([_seg(i) for i in range(n, 2 * n - 1)])
    with caplog.at_level(logging.WARNING):
        b.compact()
        b.create_indices()
    assert calls == []
    assert not [r for r in caplog.records if "retrain" in r.getMessage()]
    b.upsert_segments([_seg(2 * n - 1)])
    with caplog.at_level(logging.WARNING):
        b.compact()
        b.create_indices()
    assert calls == []
    lines = [r.getMessage() for r in caplog.records if "retrain" in r.getMessage()]
    assert len(lines) == 1
    assert "segment" in lines[0] and str(n) in lines[0] and str(2 * n) in lines[0]
    assert "--retrain-indices" in lines[0]


def test_an_index_with_no_trained_rows_on_record_takes_its_rows_now(tmp_path, calls) -> None:
    n = FLOOR + 44
    b = _backend(tmp_path, n)
    b.create_indices()
    b.write_index_meta("m")
    meta_path = Path(b.path) / b.INDEX_META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("vector_trained_rows", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    calls.clear()
    b.create_indices()
    assert calls == []
    assert (b.read_index_meta() or {})["vector_trained_rows"] == {"segment": n}


def test_a_full_retrain_recreates_every_index_and_records_the_rows(tmp_path, calls) -> None:
    n = FLOOR + 44
    b = _backend(tmp_path, n)
    b.write_index_meta("m")
    b.create_indices()
    b.upsert_segments([_seg(i) for i in range(n, 2 * n)])
    calls.clear()
    b.create_indices(rebuild=frozenset(b.DENSE_TIERS + b.KEYWORD_ONLY_TIERS))
    assert sorted(calls) == [("insight", "fts"), ("segment", "fts"), ("segment", "vector")]
    assert (b.read_index_meta() or {})["vector_trained_rows"] == {"segment": 2 * n}


def test_recording_the_rows_keeps_the_rest_of_the_meta(tmp_path, calls) -> None:
    """``index --retrain-indices`` opens the index with no build behind it: what it records must
    not restate the model, dim or schema version as its own (an old schema would read current)."""
    n = FLOOR + 44
    b = _backend(tmp_path, n)
    b.write_index_meta("m")
    meta_path = Path(b.path) / b.INDEX_META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({"schema_version": 1, "embed_dim": 4})
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    other = LanceDBBackend(b.path, embed_dim=384)
    other.create_indices()
    after = other.read_index_meta() or {}
    assert after["schema_version"] == 1 and after["embed_dim"] == 4
    assert after["embedding_model"] == "m" and after["vector_trained_rows"] == {"segment": n}
